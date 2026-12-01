//! The app half of the GenAI node: its step graph drawn INSIDE the node,
//! its panel, and a run from the click to a take on disk.
//!
//! The `genai` crate owns what a pipeline is and how it runs; this module
//! decides WHEN, and what the user sees on the way. A run is a small state
//! machine, one at a time across the app:
//!
//! 1. **Capture** — the node's inputs are rendered at the playhead through
//!    the GraphBake loop (a one-frame `BakeSink::Capture`), read back, taken
//!    to Rec.709, shrunk to `REF_MP` and encoded as sRGB PNG. No second
//!    render path: a capture IS a one-frame bake of the input.
//! 2. **Plan + quote** — `genai::run::plan` keys every step and finds what
//!    is cached; if anything is billed, the price is asked of the service on
//!    a thread. Nothing has been sent yet.
//! 3. **Confirm** — the panel shows the price (and the balance, on
//!    credits). Only a click on "pay & run" spends anything, and the relay
//!    refuses a job priced above what was shown. A run with nothing billed
//!    (all cached, or ComfyUI only) goes straight through.
//! 4. **Run** — `genai::run::start` on its own thread; events are drained
//!    once a redraw. The take lands as an UNDO STEP (one generation is one
//!    user action — unlike a tracker's per-frame poll) and the node loads it
//!    into its reader slot.
//!
//! Keys, the route (credits or your own key) and the ComfyUI address are
//! machine state (`genai::config`): never in a setup, never in prefs.

use crate::{innards, theme, Gfx};

/// Words that mention money, and the words a build without the `commerce`
/// feature says instead. A macro so the first never reaches that binary.
#[cfg(feature = "commerce")]
macro_rules! priced {
    ($money:expr, $plain:expr) => {
        $money
    };
}
#[cfg(not(feature = "commerce"))]
macro_rules! priced {
    ($money:expr, $plain:expr) => {
        $plain
    };
}
pub(crate) use priced;
use egui::{Color32, Pos2, Stroke, Ui, Vec2};
use engine::graph::{GenAiParams, NodeKind};
use genai::catalog::{self, Task};
use genai::config::{self, Config, Origin, Route};
use genai::pipeline::{Op, Opts, Pipeline};
use genai::run::{self, Clip, Event, Inputs, Plan, Png, StepState};
use genai::service::Quote;
#[cfg(any(feature = "commerce", test))]
use genai::service;
use std::collections::BTreeMap;
use std::sync::mpsc::Receiver;

/// Panel footprint: two tiles wide (steps | run), two tall.
pub const TILES: usize = 2;
pub const TILE_ROWS: usize = 2;
/// Largest reference we send, in megapixels (see `genai::image::shrink`).
pub const REF_MP: f32 = 2.0;
/// A clip's short side, at most, in pixels: what the video models we call
/// work at, and the floor Kling asks for.
pub const CLIP_SHORT: u32 = 720;

/// A capture "port" is the node input it renders, plus these flags: CLIP
/// renders it over the run's RANGE (a clip Input) rather than at the
/// playhead, MATTE takes it as coverage. Flags ride in the port so the
/// bake loop's hand-off (`Runs::take_capture`, field borrows only) can
/// convert a frame without looking at the node.
pub const CLIP: usize = 0x100;
pub const MATTE: usize = 0x200;
/// The port's low byte is a STEP index, not a node input: a `Shape` step
/// (a Spline drawn inside), rendered from a stand-in node the capture
/// puts in the comp for as long as it takes (`shape_stand_in`).
pub const SHAPE: usize = 0x400;

/// Ids of the stand-in nodes a run's Shape captures (and the dive's view
/// of one) put in the comp: far above any real id, so they are found and
/// removed by id alone. `SHAPE_IDS + step`; the dive's view uses the top.
pub const SHAPE_IDS: u64 = u64::MAX - 0x1000;

/// The capture port of node input `input`, read as a still or a clip.
pub fn capture_port(input: usize, matte: bool, clip: bool) -> usize {
    input | if clip { CLIP } else { 0 } | if matte { MATTE } else { 0 }
}

/// The node input a capture port renders.
fn input_of_port(port: usize) -> usize {
    port & 0xff
}

/// Can this build send a clip? It must encode an mp4 (a release build's
/// FFmpeg decodes only) and play the video take back.
pub fn clip_ok() -> bool {
    #[cfg(feature = "movie")]
    {
        video_ok() && engine::movie::can_encode_mp4()
    }
    #[cfg(not(feature = "movie"))]
    {
        false
    }
}

const NO_CLIP: &str = "this build cannot send a clip: it needs --features app/movie and an FFmpeg with an encoder";

/// Can this build play a video take? Only a build that decodes movies
/// (`--features app/movie`) offers a video step: one it cannot play back
/// would bill for a clip and show nothing (the `SUPPORTED_EXTS` rule).
pub fn video_ok() -> bool {
    engine::decode::is_supported(std::path::Path::new("take.mp4"))
}

/// Is this model one this build may offer?
fn offered(m: &catalog::RemoteModel) -> bool {
    if m.task.reads_video() {
        clip_ok()
    } else {
        !m.task.is_video() || video_ok()
    }
}

/// The models this build adds as one-model nodes (`editor::node_catalog`).
pub fn offered_models() -> impl Iterator<Item = &'static catalog::RemoteModel> {
    // A text model makes no picture: it is a step (`step_entries`), never
    // a node.
    catalog::CATALOG.iter().filter(|m| offered(m) && !m.task.is_text())
}

const NO_VIDEO: &str = "this build cannot play a video take: build with --features app/movie";

fn params(kind: &NodeKind) -> Option<&GenAiParams> {
    match kind {
        NodeKind::GenAi(p) => Some(p),
        _ => None,
    }
}

fn params_mut(kind: &mut NodeKind) -> Option<&mut GenAiParams> {
    match kind {
        NodeKind::GenAi(p) => Some(p),
        _ => None,
    }
}

// ------------------------------------------------------------ the dive

/// A GenAI Pipeline's steps are opened like a Noise's field graph: Enter
/// on the node dives into an ordinary node graph whose nodes are
/// `NodeKind::GenAiStep`s, one per step, wired like any other graph. The
/// steps live on the owner as a `genai::Pipeline`; these two functions are
/// the round trip (the Particles/SDF pattern). Step index + 1 is the node
/// id going in; coming out, steps are re-indexed by id order.
pub fn to_editor(pl: &Pipeline) -> crate::editor::EditorGraph {
    let mut g = crate::editor::EditorGraph::default();
    // Pipelines drawn inside the node face (before the dive) kept their
    // positions in the face's [-1, 1] square; spread those out.
    let face = pl.steps.iter().all(|s| s.at[0].abs() <= 1.0 && s.at[1].abs() <= 1.0);
    let k = if face { 260.0 } else { 1.0 };
    for (i, s) in pl.steps.iter().enumerate() {
        let id = i as u64 + 1;
        let pos = egui::pos2(s.at[0] * k, s.at[1] * k);
        // A Shape is the comp node it carries (a Spline, keys and all), so
        // its own panel and viewer gizmo edit it in here.
        let node = match &s.op {
            Op::Shape { node, .. } | Op::Comp { node, .. } => {
                let mut n = match &s.op {
                    Op::Comp { .. } => comp_node(node),
                    _ => shape_node(node),
                };
                n.pos = pos;
                n
            }
            op => crate::editor::ENode::new(NodeKind::GenAiStep(op.clone()), pos),
        };
        g.nodes.insert(id, node);
    }
    for (to, s) in pl.steps.iter().enumerate() {
        for (port, src) in s.inputs.iter().enumerate() {
            if let Some(from) = src {
                g.edges.push((to as u64 + 1, port, *from as u64 + 1));
            }
        }
    }
    g.next_id = pl.steps.len() as u64 + 1;
    // Each prompt group's bubble holds its members: grown (never shrunk)
    // over any that stand outside it, so membership survives the trip
    // whatever made it.
    for (i, s) in pl.steps.iter().enumerate() {
        let Op::Group { members, .. } = &s.op else { continue };
        let on: Vec<egui::Pos2> = members.iter().filter_map(|m| g.nodes.get(&(*m as u64 + 1)).map(|n| n.pos)).collect();
        bubble_fit(&mut g, i as u64 + 1, &on);
    }
    g
}

/// Where a prompt group's bubble hangs from its node (the node is its
/// tab, with the inputs): the bubble's top-left corner, from the node.
const BUBBLE_AT: Vec2 = Vec2::new(-70.0, 62.0);
/// Room kept between a member and the bubble's edge when it is fitted.
const BUBBLE_PAD: f32 = 90.0;
/// The smallest a bubble may be dragged.
pub(crate) const BUBBLE_MIN: [f32; 2] = [220.0, 150.0];

/// A prompt group's bubble in graph space: node `pos`, the op's `size`.
pub(crate) fn bubble_rect(pos: Pos2, size: [f32; 2]) -> egui::Rect {
    egui::Rect::from_min_size(pos + BUBBLE_AT, Vec2::new(size[0].max(BUBBLE_MIN[0]), size[1].max(BUBBLE_MIN[1])))
}

/// Every prompt group in `g`: (its node, its bubble).
pub(crate) fn bubbles(g: &crate::editor::EditorGraph) -> Vec<(u64, egui::Rect)> {
    g.nodes
        .iter()
        .filter_map(|(id, n)| match &n.kind {
            NodeKind::GenAiStep(Op::Group { size, .. }) => Some((*id, bubble_rect(n.pos, *size))),
            _ => None,
        })
        .collect()
}

/// The nodes standing inside prompt group `id`'s bubble (never itself).
pub(crate) fn bubble_members(g: &crate::editor::EditorGraph, id: u64) -> Vec<u64> {
    let Some(r) = bubbles(g).into_iter().find(|b| b.0 == id).map(|b| b.1) else { return vec![] };
    g.nodes.iter().filter(|(k, n)| **k != id && r.contains(n.pos)).map(|(k, _)| *k).collect()
}

/// Grow (and, when it must, shift) group `id`'s bubble so every point of
/// `over` is inside it with room to spare.
pub(crate) fn bubble_fit(g: &mut crate::editor::EditorGraph, id: u64, over: &[Pos2]) {
    let Some(n) = g.nodes.get_mut(&id) else { return };
    let NodeKind::GenAiStep(Op::Group { size, .. }) = &mut n.kind else { return };
    let mut r = bubble_rect(n.pos, *size);
    for p in over {
        r = r.union(egui::Rect::from_center_size(*p, Vec2::splat(2.0 * BUBBLE_PAD)));
    }
    n.pos = r.min - BUBBLE_AT;
    *size = [r.width(), r.height()];
}

/// A speech bubble's outline around `r`: a rounded rectangle with the
/// tail of the Prompt node's glyph on its lower-left. Closed, clockwise
/// from the top-left corner; `round` and `tail` in the same units as `r`.
pub(crate) fn bubble_outline(r: egui::Rect, round: f32, tail: f32) -> Vec<Pos2> {
    let round = round.min(r.width() * 0.5).min(r.height() * 0.5);
    let mut pts = Vec::with_capacity(40);
    let corner = |pts: &mut Vec<Pos2>, c: Pos2, a0: f32| {
        for k in 0..=8 {
            let a = a0 + k as f32 / 8.0 * std::f32::consts::FRAC_PI_2;
            pts.push(c + Vec2::angled(a) * round);
        }
    };
    use std::f32::consts::PI;
    corner(&mut pts, Pos2::new(r.left() + round, r.top() + round), PI);
    corner(&mut pts, Pos2::new(r.right() - round, r.top() + round), 1.5 * PI);
    corner(&mut pts, Pos2::new(r.right() - round, r.bottom() - round), 0.0);
    // Along the bottom, right to left: the tail before the last corner.
    let x = r.left() + round;
    pts.push(Pos2::new(x + tail * 1.6, r.bottom()));
    pts.push(Pos2::new(x + tail * 0.1, r.bottom() + tail));
    pts.push(Pos2::new(x + tail * 0.6, r.bottom()));
    corner(&mut pts, Pos2::new(r.left() + round, r.bottom() - round), 0.5 * PI);
    pts
}

/// The other direction: the dive's graph back into steps. Anything that is
/// not a step is dropped, and so is a wire into a port the step lacks or of
/// the wrong pipe (`Op::accepts`, the pipeline's one wiring rule).
pub fn from_editor(g: &crate::editor::EditorGraph) -> Vec<genai::Step> {
    let ids: Vec<u64> = g.nodes.iter().filter(|(_, n)| is_step(&n.kind)).map(|(id, _)| *id).collect();
    let index = |id: u64| ids.iter().position(|&x| x == id);
    // A wire's real source: through any converter the editor spliced in
    // (a Spline is a matte, a step's port a picture) and any dot, to the
    // step above it. Those in-between nodes are not steps and are dropped.
    let source = |mut id: u64| -> Option<usize> {
        for _ in 0..16 {
            if let Some(i) = index(id) {
                return Some(i);
            }
            id = g.input_of(id, 0)?;
        }
        None
    };
    let mut steps: Vec<genai::Step> = ids
        .iter()
        .map(|id| {
            let n = &g.nodes[id];
            let op = match &n.kind {
                NodeKind::GenAiStep(op) => op.clone(),
                // A matte drawn in here, carried whole.
                NodeKind::Spline(_) => Op::Shape { node: serde_json::to_value(n).unwrap_or_default(), clip: false },
                // A comp node working on a picture, the same.
                k => Op::Comp {
                    kind: comp_name(k).unwrap_or("Transform").into(),
                    node: serde_json::to_value(n).unwrap_or_default(),
                    clip: false,
                    inputs: k.input_count().min(16),
                },
            };
            genai::Step { at: [n.pos.x, n.pos.y], inputs: vec![None; op.ports().len()], op }
        })
        .collect();
    // A prompt group is its bubble: the steps standing inside it are
    // its members.
    for (i, id) in ids.iter().enumerate() {
        if !matches!(steps[i].op, Op::Group { .. }) {
            continue;
        }
        let on: Vec<usize> = bubble_members(g, *id).into_iter().filter_map(index).collect();
        if let Op::Group { members, .. } = &mut steps[i].op {
            *members = on;
            members.sort_unstable();
        }
    }
    let edges: Vec<(usize, usize, usize)> = g
        .edges
        .iter()
        .filter_map(|&(dst, port, src)| Some((index(dst)?, port, source(src)?)))
        .collect();
    // An Input wired into a video port is a clip (see `genai_dive_show`).
    for &(to, port, from) in &edges {
        let video = !matches!(steps[to].op, Op::Comp { .. })
            && matches!(steps[to].op.ports().get(port), Some((genai::Pipe::Video, _)));
        if let (true, Op::Input { clip, .. }) = (video, &mut steps[from].op) {
            *clip = true;
        }
    }
    // A Shape or a comp node wired into a video port is rendered as a
    // clip, and so is everything of the kind above it.
    loop {
        let mut changed = false;
        for &(to, port, from) in &edges {
            let wants = match &steps[to].op {
                Op::Comp { clip, .. } => *clip,
                op => matches!(op.ports().get(port), Some((genai::Pipe::Video, _))),
            };
            if let (true, Op::Shape { clip, .. } | Op::Comp { clip, .. }) = (wants, &mut steps[from].op) {
                changed |= !*clip;
                *clip = true;
            }
        }
        if !changed {
            break;
        }
    }
    for (to, port, from) in edges {
        let Some(pipe) = steps[from].op.output() else { continue };
        if steps[to].op.accepts(port, pipe) {
            steps[to].inputs[port] = Some(from);
        }
    }
    steps
}

/// Is this dive node a pipeline step? A step proper, or a comp node the
/// pipeline carries as a `Shape` (a Spline).
pub(crate) fn is_step(kind: &NodeKind) -> bool {
    matches!(kind, NodeKind::GenAiStep(_) | NodeKind::Spline(_)) || comp_name(kind).is_some()
}

/// May this comp node sit inside a pipeline, between its inputs and its
/// models (`Op::Comp`)? Everything may, except the kinds that cannot work
/// as the stand-ins a run renders them through:
///
/// - **a file or a job of its own**, kept by the app under the node's id
///   (a Load, a Bake, a Render, a Blender, the trackers and solvers, the
///   neural nodes that render on a click, a Paint's strokes): a stand-in
///   has another id and would have none of it;
/// - **a GenAI node** (models are steps in here) and text;
/// - **more than one output**, or a 3D scene (lowered whole-graph);
/// - **a graph of its own inside** (Noise, 2dini, SDF, Particles, a
///   subwob): a dive within this dive has no picture to show yet;
/// - **a link to another node by id** (Uncrop's Crop, a loop's ends).
pub(crate) fn comp_ok(kind: &NodeKind) -> bool {
    use NodeKind as K;
    if kind.reader_slot().is_some() || kind.output_count() != 1 || !kind.models().is_empty() {
        return false;
    }
    !matches!(
        kind,
        K::Read { .. }
            | K::GraphBake { .. }
            | K::Write(_)
            | K::Blender(_)
            | K::CorridorKey(_)
            | K::Sammie(_)
            | K::Paint(_)
            | K::Cryptomatte(_)
            | K::ChannelSelect(_)
            | K::Stabilize(_)
            | K::CamTrack(_)
            | K::Tracker(_)
            | K::PlanarTrack(_)
            | K::Flow(_)
            | K::Rifetime(_)
            | K::FrameFix(_)
            | K::Upscale(_)
            | K::HdrCnn(_)
            | K::SeedVr(_)
            | K::Depth(_)
            | K::LtxHdr(_)
            | K::GenAi(_)
            | K::GenAiStep(_)
            | K::Prompt(_)
            | K::Camera3D(_)
            | K::Card3D(_)
            | K::Scene3D(_)
            | K::Render3D(_)
            | K::Env(_)
            | K::Splat(_)
            | K::Model3D(_)
            | K::Lamp3D(_)
            | K::NeonRender(_)
            | K::Starfield(_)
            | K::Breakout(_)
            | K::Recombine(_)
            | K::Extract(_)
            | K::Noise(_)
            | K::Geo(_)
            | K::Sdf(_)
            | K::Particles(_)
            | K::Custom { .. }
            | K::Field(_)
            | K::GeoNode(_)
            | K::SdfNode(_)
            | K::ParticleNode(_)
            | K::RotoNode(_)
            | K::Uncrop(_)
            | K::LoopIn
            | K::LoopOut(_)
            | K::Dot { .. }
            // A Spline is a step too, but its own kind (`Op::Shape`).
            | K::Spline(_)
    )
}

pub(crate) fn comp_name(kind: &NodeKind) -> Option<&'static str> {
    comp_ok(kind).then(|| kind.name())
}

/// The comp node an `Op::Comp` carries; a Transform that does nothing when
/// the JSON is not one this build reads.
pub(crate) fn comp_node(node: &serde_json::Value) -> crate::editor::ENode {
    serde_json::from_value::<crate::editor::ENode>(node.clone())
        .ok()
        .filter(|n| comp_name(&n.kind).is_some())
        .unwrap_or_else(|| crate::editor::ENode::new(NodeKind::Transform(Default::default()), egui::Pos2::ZERO))
}

/// Does step `i` carry a matte (a Spline, a matte input, or comp nodes
/// below one)? Its capture takes coverage, not a picture.
pub(crate) fn step_is_matte(steps: &[genai::Step], i: usize) -> bool {
    fn go(steps: &[genai::Step], i: usize, depth: usize) -> bool {
        match steps.get(i).map(|s| &s.op) {
            Some(Op::Shape { .. }) => true,
            Some(Op::Input { matte, .. }) => *matte,
            Some(Op::Comp { node, .. }) if depth < 64 => {
                let kind = comp_node(node).kind;
                // A matte by kind (a key, a matte op), or a node that
                // carries whatever pipe it is given, below a matte.
                kind.output_kind() == engine::graph::PortKind::Mask
                    || (kind.input_count() > 0
                        && kind.follows_pipe(0)
                        && steps[i].inputs.first().copied().flatten().is_some_and(|j| go(steps, j, depth + 1)))
            }
            _ => false,
        }
    }
    go(steps, i, 0)
}

/// What viewing model step `i` shows while it has made nothing: the
/// picture on its first wired image port (an Input's plate, a comp node's
/// or Spline's stand-in), the image it would work on. None for a step with
/// no picture wired (text to image) or one fed by another model (the node's
/// reader holds one file at a time: it shows the take, as before).
pub(crate) fn unmade_view(
    comp: &mut crate::editor::EditorGraph,
    owner: u64,
    steps: &[genai::Step],
    i: usize,
    fmt: Option<(u32, u32)>,
) -> Option<u64> {
    let s = steps.get(i)?;
    let ports = s.op.ports();
    let j = s.inputs.iter().enumerate().find_map(|(p, from)| {
        matches!(ports.get(p), Some((genai::Pipe::Image | genai::Pipe::Video, _))).then_some(*from).flatten()
    })?;
    if matches!(steps.get(j)?.op, Op::Generate { .. } | Op::Comfy { .. } | Op::Result { .. }) {
        return None;
    }
    stand_in(comp, owner, steps, j, fmt)
}

/// Put the comp nodes step `i` needs into `comp` (the graph the pipeline
/// node `owner` lives in) as STAND-INS, wired as the steps are: a Shape, a
/// Comp and every such step above it, an Input standing for whatever is
/// wired into that input of `owner`. Returns the node to render for step
/// `i`. Ids are `SHAPE_IDS + step`, so they are found and removed by id.
pub(crate) fn stand_in(
    comp: &mut crate::editor::EditorGraph,
    owner: u64,
    steps: &[genai::Step],
    i: usize,
    fmt: Option<(u32, u32)>,
) -> Option<u64> {
    let id = SHAPE_IDS + i as u64;
    // Far off the canvas for the moment it exists.
    let park = egui::pos2(1.0e7, 1.0e7 + i as f32 * 100.0);
    match &steps.get(i)?.op {
        Op::Input { input, .. } => comp.input_of(owner, *input),
        // A model's result: the pipeline node itself, whose reader the
        // caller points at that result's file (`genai_dive_show` for the
        // view, `genai_capture_next` for a run).
        Op::Generate { .. } | Op::Comfy { .. } | Op::Result { .. } => Some(owner),
        Op::Shape { node, .. } => {
            let mut n = shape_node(node);
            if let NodeKind::Spline(sp) = &mut n.kind {
                sp.format = sp.format.or(fmt);
            }
            n.pos = park;
            comp.nodes.insert(id, n);
            Some(id)
        }
        Op::Comp { node, .. } => {
            let mut n = comp_node(node);
            n.pos = park;
            if !comp.nodes.contains_key(&id) {
                comp.nodes.insert(id, n);
                for (port, src) in steps[i].inputs.clone().into_iter().enumerate() {
                    if let Some(src) = src.and_then(|j| stand_in(comp, owner, steps, j, fmt)) {
                        comp.edges.push((id, port, src));
                    }
                }
            }
            Some(id)
        }
        _ => None,
    }
}

/// The comp node a `Shape` step carries; an empty Spline when the JSON is
/// not one this build reads.
pub(crate) fn shape_node(node: &serde_json::Value) -> crate::editor::ENode {
    serde_json::from_value::<crate::editor::ENode>(node.clone())
        .ok()
        .filter(|n| matches!(n.kind, NodeKind::Spline(_)))
        .unwrap_or_else(|| crate::editor::ENode::new(NodeKind::Spline(Default::default()), egui::Pos2::ZERO))
}

/// The step nodes the dive's add menu offers: a prompt, a template, one
/// node per model (no model menu, the same rule as the comp), ComfyUI, Output.
/// Models come group by group ([`step_group`]), so each submenu is one run.
pub fn step_entries() -> Vec<(&'static str, Op)> {
    // No inputs: each of the node's inputs is already in here as its own
    // Input step (add one on the node's bar, or in its panel).
    let mut v = vec![Op::Prompt { text: String::new() }];
    v.push(Op::Group { text: String::new(), members: vec![], size: genai::pipeline::default_bubble() });
    v.push(Op::Template { text: "{a}".into() });
    for group in catalog::MENU_GROUPS {
        v.extend(
            catalog::CATALOG
                .iter()
                .filter(|m| offered(m) && m.task.menu_group() == group)
                .map(|m| Op::Generate { model: m.id.into(), seed: 1, opts: Opts::default() }),
        );
    }
    v.push(Op::Comfy { workflow: String::new(), seed: 1, commercial: false });
    v.push(Op::Output);
    v.into_iter().map(|op| (op.name(), op)).collect()
}

/// The submenu a step sits in: a model's, by what it does. Everything else
/// stays at the top of the step menu.
pub fn step_group(op: &Op) -> Option<&'static str> {
    match op {
        Op::Generate { model, .. } => catalog::get(model).map(|m| m.task.menu_group()),
        _ => None,
    }
}

/// A step node's properties, inside the dive. `v` is the OWNER's view.
pub fn step_panel(ui: &mut Ui, node: u64, op: &mut Op, v: &View) -> Option<Action> {
    let id = move |what: &str| egui::Id::new(("genai-step", node, what.to_string()));
    let _ = op_fields(ui, &id, op, v, false);
    ui.add_space(4.0);
    // A model runs from its own node: its inputs are rendered, the steps
    // above it run (or are found cached), and its result is what viewing
    // it shows — ready for the next model to read.
    let me = v.step_ids.iter().position(|x| *x == node);
    // A prompt group runs every model on its backdrop, as one run, and
    // shows what each made.
    if let (Op::Group { .. }, Some(me)) = (&*op, me) {
        let n = v.sheet.len();
        if n == 0 {
            ui.colored_label(theme::warn(), small("no model on the backdrop yet: drag model nodes onto it"));
            return None;
        }
        let names: Vec<String> = Vec::new();
        let r = run_ui(
            ui,
            v,
            &names,
            &format!("all {n} models"),
            || Action::PrepareGroup(me),
            || Action::CancelStep(me),
            || Action::DismissStep(me),
        );
        return r.or_else(|| contact_sheet(ui, node, v));
    }
    let runs = matches!(op, Op::Generate { .. } | Op::Comfy { .. }) && op.output() != Some(genai::Pipe::Text);
    let (true, Some(me)) = (runs, me) else {
        if matches!(op, Op::Generate { .. }) {
            ui.weak(small("a text step runs with the model that reads it"));
        }
        return None;
    };
    let idle = matches!(v.state, ViewState::Idle | ViewState::Failed(_) | ViewState::Done(_));
    if !idle && v.to_step != Some(me) {
        // Another run is being prepared (one at a time: they share the
        // capture): say whose, and let it be stopped. Once it is paid and
        // running, this one can start beside it.
        let mut act = None;
        ui.horizontal(|ui| {
            ui.weak(small(match v.to_step {
                Some(_) => priced!(
                    "another step is being prepared: pay & run it (or cancel), then run this one beside it",
                    "another step is being prepared: cancel it, or run this one once it is going"
                ),
                None => "the whole pipeline is being prepared",
            }));
            if ui.small_button("cancel").clicked() {
                act = Some(Action::Cancel);
            }
        });
        return act;
    }
    if let Err(e) = &v.bill {
        if matches!(op, Op::Generate { .. }) {
            ui.colored_label(theme::warn(), small(e));
        }
    }
    let r = run_ui(
        ui,
        v,
        &[],
        "this step",
        || Action::PrepareStep(me),
        || Action::CancelStep(me),
        || Action::DismissStep(me),
    );
    ui.weak(small("view the node to see its result; the pipeline node's own run makes the take"));
    r.or_else(|| gallery(ui, node, v))
}

/// A prompt group's contact sheet: one picture per model on the backdrop
/// (the result picked in that model's gallery), under its name. Click one
/// to look at that model; "pop out" makes a Load of it in the outer graph.
fn contact_sheet(ui: &mut Ui, node: u64, v: &View) -> Option<Action> {
    ui.separator();
    let made = v.sheet.iter().filter(|s| s.2.is_some()).count();
    let mut big = BigGallery::load(ui, node);
    ui.horizontal(|ui| {
        ui.label(small(format!("contact sheet: {made} of {} models have a result", v.sheet.len())));
        let b = ui.add_enabled(made > 0, egui::Button::new(small("gallery")).small());
        crate::widgets::note_rect(ui, big_gallery_id(node), b.rect);
        if b.on_hover_text("the results, large or as a contact sheet, in a window of their own").clicked() {
            big.open = true;
        }
    });
    let pics: Vec<Pic> = v
        .sheet
        .iter()
        .filter_map(|(step, name, shot)| shot.as_ref().map(|s| Pic { shot: s, caption: name.clone(), step: Some(*step) }))
        .collect();
    let mut act = big_gallery(ui, node, &mut big, &pics);
    big.store(ui, node);
    let size = egui::vec2(112.0, 63.0);
    ui.horizontal_wrapped(|ui| {
        for (step, name, shot) in &v.sheet {
            ui.vertical(|ui| {
                ui.set_width(size.x);
                let tex = shot.as_ref().filter(|s| s.here).and_then(|s| hist::thumb(ui.ctx(), &s.path, false));
                let r = match tex {
                    Some(tex) => ui.add(egui::Button::image(egui::Image::new(&tex).fit_to_exact_size(size))),
                    None => ui.add_sized(
                        size,
                        egui::Button::new(small(match shot {
                            Some(s) if !s.here => "file missing",
                            Some(_) => "…",
                            None => "not run yet",
                        })),
                    ),
                };
                crate::widgets::note_rect(ui, egui::Id::new(("genai-sheet", node, *step)), r.rect);
                if r.on_hover_text("look at this model's node").clicked() {
                    act = Some(Action::ViewStep(*step));
                }
                ui.add(egui::Label::new(small(name.as_str())).truncate());
                if let Some(s) = shot {
                    let b = ui.add_enabled(s.here, egui::Button::new(small("pop out")).small());
                    if b.on_hover_text(POP_OUT).clicked() {
                        act = Some(Action::MadeToLoad(s.k));
                    }
                }
            });
        }
    });
    act
}

const POP_OUT: &str = "a Result node of this picture, in here beside the model.\ncopy it and paste it in the comp outside for a Load of the same file";

/// Where the big gallery of `node`'s results is, and how it shows them.
#[derive(Clone, Copy, Default)]
struct BigGallery {
    open: bool,
    /// A contact sheet rather than one large picture.
    sheet: bool,
    /// The picture the large view is on.
    at: usize,
}

/// The id a suite aims at: the "gallery" button of `node`'s panel.
pub fn big_gallery_id(node: u64) -> egui::Id {
    egui::Id::new(("genai-big-gallery", node))
}

/// Set (to the time) every frame a big gallery is up: Left / Right move
/// through its pictures then, not the playhead.
pub(crate) fn gallery_keys_id() -> egui::Id {
    egui::Id::new("genai-big-gallery-keys")
}

impl BigGallery {
    fn load(ui: &Ui, node: u64) -> Self {
        ui.data(|d| d.get_temp(big_gallery_id(node))).unwrap_or_default()
    }
    fn store(self, ui: &Ui, node: u64) {
        ui.data_mut(|d| d.insert_temp(big_gallery_id(node), self));
    }
}

/// One picture in the big gallery.
struct Pic<'a> {
    shot: &'a Shot,
    caption: String,
    /// A prompt group's sheet: the model step it belongs to.
    step: Option<usize>,
}

/// The big gallery: a window of a node's results, either ONE LARGE
/// picture with a strip to move through (Left / Right too) or a CONTACT
/// SHEET of them all. Click one to select it; "use this" makes it the
/// step's result, "pop out" makes a Result node of it.
fn big_gallery(ui: &mut Ui, node: u64, st: &mut BigGallery, pics: &[Pic]) -> Option<Action> {
    if !st.open || pics.is_empty() {
        st.open = false;
        return None;
    }
    st.at = st.at.min(pics.len() - 1);
    let mut act = None;
    let mut open = true;
    let ctx = ui.ctx().clone();
    // Left / Right are this window's while it is up (the frame-step keys,
    // so a remap carries).
    let (back, fwd) = ctx.input(|i| {
        (
            crate::keymap::pressed_or_repeat(i, crate::keymap::Act::StepBack),
            crate::keymap::pressed_or_repeat(i, crate::keymap::Act::StepForward),
        )
    });
    if back && st.at > 0 {
        st.at -= 1;
    }
    if fwd && st.at + 1 < pics.len() {
        st.at += 1;
    }
    let now = ctx.input(|i| i.time);
    ctx.data_mut(|d| d.insert_temp(gallery_keys_id(), now));
    let fit = |tex: &egui::TextureHandle, max: Vec2| {
        let s = tex.size_vec2();
        let k = (max.x / s.x.max(1.0)).min(max.y / s.y.max(1.0));
        s * k
    };
    let pick_buttons = |ui: &mut Ui, p: &Pic, act: &mut Option<Action>| {
        match p.step {
            Some(step) => {
                if ui.button(small("view this model")).clicked() {
                    *act = Some(Action::ViewStep(step));
                }
            }
            None => {
                let b = ui.add_enabled(!p.shot.picked, egui::Button::new(small(if p.shot.picked { "in use" } else { "use this" })));
                if b.on_hover_text("make this the step's result").clicked() {
                    *act = Some(Action::PickMade(p.shot.k));
                }
            }
        }
        if ui.add_enabled(p.shot.here, egui::Button::new(small("pop out"))).on_hover_text(POP_OUT).clicked() {
            *act = Some(Action::MadeToLoad(p.shot.k));
        }
    };
    egui::Window::new("results")
        .id(egui::Id::new(("genai-big-gallery-win", node)))
        .open(&mut open)
        .default_size([900.0, 620.0])
        .min_size([420.0, 320.0])
        .collapsible(false)
        .show(&ctx, |ui| {
            ui.horizontal(|ui| {
                if ui.selectable_label(!st.sheet, small("large")).clicked() {
                    st.sheet = false;
                }
                if ui.selectable_label(st.sheet, small("contact sheet")).clicked() {
                    st.sheet = true;
                }
                ui.weak(small(format!("{} of {}  ·  left / right to move", st.at + 1, pics.len())));
            });
            ui.add_space(4.0);
            if st.sheet {
                egui::ScrollArea::vertical().id_salt(("genai-big-sheet", node)).auto_shrink([false, false]).show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        for (i, p) in pics.iter().enumerate() {
                            ui.vertical(|ui| {
                                let cell = egui::vec2(240.0, 135.0);
                                ui.set_width(cell.x);
                                let (rect, r) = ui.allocate_exact_size(cell, egui::Sense::click());
                                ui.painter().rect_filled(rect, 3.0, theme::well());
                                match hist::thumb(ui.ctx(), &p.shot.path, true).filter(|_| p.shot.here) {
                                    Some(tex) => {
                                        let sz = fit(&tex, cell);
                                        egui::Image::new(&tex).paint_at(ui, egui::Rect::from_center_size(rect.center(), sz));
                                    }
                                    None => {
                                        ui.painter().text(
                                            rect.center(),
                                            egui::Align2::CENTER_CENTER,
                                            if p.shot.here { "…" } else { "file missing" },
                                            egui::FontId::proportional(11.0),
                                            theme::text_weak(),
                                        );
                                    }
                                }
                                if i == st.at || p.shot.picked && p.step.is_none() {
                                    let w = if i == st.at { 2.0 } else { 1.0 };
                                    ui.painter().rect_stroke(rect, 3.0, Stroke::new(w, theme::selection()), egui::StrokeKind::Outside);
                                }
                                if r.clicked() {
                                    st.at = i;
                                }
                                if r.double_clicked() {
                                    st.sheet = false;
                                }
                                ui.add(egui::Label::new(small(p.caption.as_str())).truncate());
                                ui.horizontal(|ui| pick_buttons(ui, p, &mut act));
                            });
                        }
                    });
                });
            } else {
                let p = &pics[st.at];
                let strip_h = 78.0;
                let room = (ui.available_size() - egui::vec2(0.0, strip_h + 34.0)).max(egui::vec2(200.0, 120.0));
                ui.horizontal(|ui| {
                    let side = 26.0;
                    if ui.add_enabled(st.at > 0, egui::Button::new("<").min_size(egui::vec2(side, room.y))).clicked() {
                        st.at -= 1;
                    }
                    let area = egui::vec2(room.x - 2.0 * side - 16.0, room.y);
                    let (rect, _) = ui.allocate_exact_size(area, egui::Sense::hover());
                    ui.painter().rect_filled(rect, 3.0, theme::well());
                    let p = &pics[st.at];
                    // The large picture; the sheet-size one while it decodes.
                    let tex = hist::picture(ui.ctx(), &p.shot.path).or_else(|| hist::thumb(ui.ctx(), &p.shot.path, true));
                    match tex.filter(|_| p.shot.here) {
                        Some(tex) => {
                            let sz = fit(&tex, area);
                            egui::Image::new(&tex).paint_at(ui, egui::Rect::from_center_size(rect.center(), sz));
                        }
                        None => {
                            ui.painter().text(
                                rect.center(),
                                egui::Align2::CENTER_CENTER,
                                if p.shot.here { "…" } else { "file missing" },
                                egui::FontId::proportional(13.0),
                                theme::text_weak(),
                            );
                        }
                    }
                    if ui.add_enabled(st.at + 1 < pics.len(), egui::Button::new(">").min_size(egui::vec2(side, room.y))).clicked() {
                        st.at += 1;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(small(p.caption.as_str()));
                    pick_buttons(ui, p, &mut act);
                });
                egui::ScrollArea::horizontal().id_salt(("genai-big-strip", node)).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        for (i, p) in pics.iter().enumerate() {
                            let cell = egui::vec2(96.0, 54.0);
                            let (rect, r) = ui.allocate_exact_size(cell, egui::Sense::click());
                            ui.painter().rect_filled(rect, 2.0, theme::well());
                            if let Some(tex) = hist::thumb(ui.ctx(), &p.shot.path, false).filter(|_| p.shot.here) {
                                let sz = fit(&tex, cell);
                                egui::Image::new(&tex).paint_at(ui, egui::Rect::from_center_size(rect.center(), sz));
                            }
                            if i == st.at {
                                ui.painter().rect_stroke(rect, 2.0, Stroke::new(2.0, theme::selection()), egui::StrokeKind::Inside);
                                r.scroll_to_me(None);
                            }
                            if r.on_hover_text(p.caption.as_str()).clicked() {
                                st.at = i;
                            }
                        }
                    });
                });
            }
        });
    st.open = open;
    act
}

/// A model step's gallery: every result it has made, newest first, as
/// pictures. Click one to make it the step's result (what viewing the
/// step shows and what a comp node below it works on); "pop out" makes a
/// Load of it beside the pipeline node, so two results of one step can be
/// used at once.
fn gallery(ui: &mut Ui, node: u64, v: &View) -> Option<Action> {
    if v.gallery.is_empty() {
        return None;
    }
    ui.separator();
    let now = hist::now();
    let mut big = BigGallery::load(ui, node);
    ui.horizontal(|ui| {
        ui.label(small(format!("results ({}): click to pick", v.gallery.len())));
        let b = ui.add(egui::Button::new(small("gallery")).small());
        crate::widgets::note_rect(ui, big_gallery_id(node), b.rect);
        if b.on_hover_text("the results, large or as a contact sheet, in a window of their own").clicked() {
            big.open = true;
        }
    });
    let pics: Vec<Pic> = v
        .gallery
        .iter()
        .rev()
        .map(|s| {
            let cost = cost_note(s.usd);
            Pic { shot: s, caption: format!("{}{cost}", hist::ago(s.when, now)), step: None }
        })
        .collect();
    let mut act = big_gallery(ui, node, &mut big, &pics);
    big.store(ui, node);
    egui::ScrollArea::horizontal().id_salt(("genai-gallery", node)).show(ui, |ui| {
        ui.horizontal(|ui| {
            for s in v.gallery.iter().rev() {
                ui.vertical(|ui| {
                    let size = egui::vec2(96.0, 54.0);
                    let r = match hist::thumb(ui.ctx(), &s.path, false).filter(|_| s.here) {
                        Some(tex) => ui.add(
                            egui::Button::image(egui::Image::new(&tex).fit_to_exact_size(size)).selected(s.picked),
                        ),
                        None => ui.add_sized(
                            size,
                            egui::Button::selectable(s.picked, small(if s.here { "…" } else { "file missing" })),
                        ),
                    };
                    crate::widgets::note_rect(ui, egui::Id::new(("genai-shot", node, s.k)), r.rect);
                    if s.picked {
                        ui.painter().rect_stroke(r.rect, 2.0, Stroke::new(2.0, theme::selection()), egui::StrokeKind::Outside);
                    }
                    let cost = cost_note(s.usd);
                    if r.on_hover_text(format!("{}{cost}\nclick: use this as the step's result", hist::ago(s.when, now))).clicked() {
                        act = Some(Action::PickMade(s.k));
                    }
                    let b = ui.add_enabled(s.here, egui::Button::new(small("pop out")).small());
                    crate::widgets::note_rect(ui, egui::Id::new(("genai-shot-out", node, s.k)), b.rect);
                    if b.on_hover_text(POP_OUT).clicked() {
                        act = Some(Action::MadeToLoad(s.k));
                    }
                });
            }
        });
    });
    act
}

/// What a clip pasted into a graph should be THERE: a Result node pasted
/// outside a GenAI network becomes a Load of the same file, and a Load of
/// a result's file pasted into one becomes a Result node.
pub(crate) fn convert_pasted(graph: &mut crate::editor::EditorGraph, ids: &[u64], in_genai: bool, next_read_slot: &mut usize) {
    let dir = config::results_dir();
    for id in ids {
        let Some(n) = graph.nodes.get_mut(id) else { continue };
        match (&n.kind, in_genai) {
            (NodeKind::GenAiStep(Op::Result { key, file, .. }), false) => {
                let path = dir.join(key).join(file).to_string_lossy().into_owned();
                n.kind = NodeKind::read(*next_read_slot, &path);
                *next_read_slot += 1;
                n.tv = crate::editor::new_read_tv(&n.kind);
            }
            (NodeKind::Read { path, .. }, true) => {
                let rel = std::path::Path::new(path).strip_prefix(&dir).ok().map(|p| p.to_path_buf());
                let parts: Option<(String, String)> = rel.and_then(|p| {
                    let mut c = p.components();
                    let key = c.next()?.as_os_str().to_str()?.to_string();
                    let file = c.next()?.as_os_str().to_str()?.to_string();
                    c.next().is_none().then_some((key, file))
                });
                if let Some((key, file)) = parts {
                    n.kind = NodeKind::GenAiStep(Op::Result { key, file, tick: 0 });
                    n.tv = false;
                }
            }
            _ => {}
        }
    }
}

// ------------------------------------------------------------ graph marks

/// A four-point sparkle over the node's disc.
pub fn glyph(painter: &egui::Painter, c: Pos2, r: f32, fill: Color32, stroke: Stroke) {
    painter.circle(c, r * 0.9, fill, stroke);
    let ink = theme::node_ink();
    let (tip, waist) = (r * 0.72, r * 0.2);
    for k in 0..4 {
        let a = k as f32 * std::f32::consts::FRAC_PI_2 - std::f32::consts::FRAC_PI_2;
        let d = Vec2::angled(a);
        let s = Vec2::angled(a + std::f32::consts::FRAC_PI_4) * waist;
        let s2 = Vec2::angled(a - std::f32::consts::FRAC_PI_4) * waist;
        // Each arm is a convex kite; four of them make the star.
        painter.add(egui::Shape::convex_polygon(vec![c, c + s2, c + d * tip, c + s], ink, Stroke::NONE));
    }
}

/// A prompt inside a pipeline: a speech bubble, wider than the disc, with
/// the words themselves written in it once it is big enough to read (and
/// three rules for lines of text when it is not, or when it is empty).
pub fn prompt_glyph(painter: &egui::Painter, c: Pos2, r: f32, fill: Color32, stroke: Stroke, text: &str) {
    let card = egui::Rect::from_center_size(c, Vec2::new(r * 2.5, r * 1.6));
    // The tail first, so the card's outline covers its root.
    let tail = vec![
        Pos2::new(card.left() + r * 0.35, card.bottom() - 1.0),
        Pos2::new(card.left() + r * 0.2, card.bottom() + r * 0.42),
        Pos2::new(card.left() + r * 0.85, card.bottom() - 1.0),
    ];
    painter.add(egui::Shape::convex_polygon(tail, fill, stroke));
    painter.rect(card, r * 0.3, fill, stroke, egui::StrokeKind::Middle);
    let ink = theme::node_ink();
    let inner = card.shrink2(Vec2::new(r * 0.22, r * 0.16));
    let words = text.trim();
    let size = r * 0.34;
    if !words.is_empty() && size >= 7.0 {
        // The words, wrapped, clipped to the bubble (text bleeds otherwise).
        let galley = painter.layout(
            words.chars().take(120).collect(),
            egui::FontId::proportional(size.min(13.0)),
            ink,
            inner.width(),
        );
        painter.with_clip_rect(inner).galley(inner.min, galley, ink);
        return;
    }
    let rule = Stroke::new(stroke.width.max(1.0), ink);
    let widths: [f32; 3] = if words.is_empty() { [0.3, 0.0, 0.0] } else { [1.0, 1.0, 0.55] };
    for (k, w) in widths.into_iter().enumerate().filter(|(_, w)| *w > 0.0) {
        let y = inner.top() + inner.height() * (0.2 + 0.3 * k as f32);
        painter.line_segment([Pos2::new(inner.left(), y), Pos2::new(inner.left() + inner.width() * w, y)], rule);
    }
}

/// Does running this node's pipeline spend money? (A model step on a
/// remote service. Cached steps still count: whether they are cached is a
/// hash of the reference, which the graph does not render every frame.)
#[cfg(feature = "commerce")]
pub fn spends(p: &GenAiParams) -> bool {
    p.pipeline.steps.iter().any(|s| s.op.is_remote())
}

/// The money badge: a `$` off the node's lower-left corner (a GenAI node
/// never declares weights, so the weights badge never wants that corner).
/// Manifesto 8's rule, for a new currency: a node that bills when you press
/// it says so where you can see it.
#[cfg(feature = "commerce")]
pub fn money_badge(painter: &egui::Painter, sp: Pos2, r: f32) {
    let br = (r * 0.4).clamp(3.5, 6.0);
    let c = sp + Vec2::new(-r * 0.95 - 4.0, r * 0.95 + 4.0);
    painter.circle(c, br, theme::cost_money(), Stroke::new((br * 0.25).max(1.0), theme::node_outline()));
    if br >= 4.5 {
        painter.text(
            c,
            egui::Align2::CENTER_CENTER,
            "$",
            egui::FontId::proportional(br * 1.5),
            theme::node_outline(),
        );
    }
}

/// " · $0.04" for a result's caption; nothing without `commerce`.
pub(crate) fn cost_note(usd: Option<f64>) -> String {
    #[cfg(feature = "commerce")]
    return usd.map(|u| format!(" · {}", service::usd(u))).unwrap_or_default();
    #[cfg(not(feature = "commerce"))]
    {
        let _ = usd;
        String::new()
    }
}

// ------------------------------------------------------------ run state

/// Every GenAI run in the app. One at a time: a second click while one is
/// going says so rather than queueing money.
pub struct Runs {
    pub cfg: Config,
    /// Ask the service for a quote before anything billed is sent. The
    /// `commerce` feature; without it there is no quote, and a run that
    /// would send something stops at a plain "Run this on fal?" instead.
    /// `--test-genai` turns it on to walk the quote stages.
    quotes: bool,
    /// The run being PREPARED (capturing, pricing, waiting for pay & run)
    /// — one at a time: they share the capture bake — or the last one
    /// that ended, until dismissed.
    pub run: Option<Run>,
    /// Runs that are paid and going: each on its own thread, any number
    /// at once (another model, another node). One that ends goes back to
    /// `run` when that is free, else waits here to be dismissed.
    pub background: Vec<Run>,
    /// Captures handed over by the bake loop: (node, port, working-space
    /// RGBA, w, h). Written from inside `step_graph_bake`, where only field
    /// borrows are available, and consumed at `finish_graph_bake`.
    pub captured: Vec<(u64, usize, Vec<f32>, u32, u32)>,
    /// A clip capture's frames as they come off the bake loop, already
    /// Rec.709, shrunk to `CLIP_SHORT` and 8-bit sRGB RGB (a 2K float
    /// frame kept per tick would be gigabytes): (node, port, rgb, w, h).
    pub clip_frames: Vec<(u64, usize, Vec<u8>, u32, u32)>,
    /// Each take's stages (`genai::history::load_stages`), by its key, read
    /// once: what the dive shows when a step is viewed.
    stages: std::collections::HashMap<String, Vec<(String, String)>>,
    /// The open pipeline's node format, read as the dive was entered (the
    /// comp cannot change while inside): what a Spline drawn in there is
    /// rendered at, so it lines up with the plate.
    pub dive_fmt: Option<(u32, u32)>,
    /// The model step viewed in the open pipeline has made nothing of its
    /// own to show (`genai_dive_show`): the viewer shows the picture it
    /// reads instead (`unmade_view`), never the pipeline node's own
    /// passthrough, which is whatever is on the node's FIRST input.
    pub dive_unmade: bool,
    /// Per GenAI node, each step's (name, cache key) as its LAST run
    /// planned them (a whole run or one step's): what viewing a step
    /// inside shows, before any take's own stages.
    step_keys: std::collections::HashMap<u64, Vec<(String, String)>>,
    /// A capture is waiting for the rig to take in a model's result it
    /// just pointed the node's reader at (a comp node after a model).
    pending_load: bool,
    /// Nodes whose reader holds a step's VIDEO result (not the take), and
    /// the tick it plays from (`GenAiParams::shown_tick`).
    shown: std::collections::HashMap<u64, i64>,
    /// The node whose reader a capture pointed at a model's result: put
    /// back on its take when the capture is over.
    reader_moved: Option<u64>,
    account: Account,
}

impl Runs {
    /// See `GenAiParams::shown_tick`.
    pub fn shown_tick(&self, node: u64) -> Option<i64> {
        self.shown.get(&node).copied()
    }

    /// The bake loop's hand-off for one captured frame (field borrows only:
    /// it runs inside `step_graph_bake`). A still is kept as float for the
    /// PNG; a clip frame is converted on the spot.
    pub fn take_capture(&mut self, working: engine::color::Colorspace, node: u64, port: usize, mut px: Vec<f32>, w: u32, h: u32) {
        if port & CLIP == 0 {
            self.captured.push((node, port, px, w, h));
            return;
        }
        let picture = port & MATTE == 0;
        if picture {
            to_rec709(&mut px, working);
        } else {
            // Coverage rides every channel of a matte; take red, as grey.
            for p in px.chunks_exact_mut(4) {
                p[1] = p[0];
                p[2] = p[0];
            }
        }
        let (rgb, cw, ch) = clip_frame(&px, w, h, picture);
        self.clip_frames.push((node, port, rgb, cw, ch));
    }
}

/// One clip frame: box-averaged down until its short side is at most
/// `CLIP_SHORT` (exactly, not by a whole factor: a 2K plate must come out
/// at 720, not 540, or Kling refuses it), sides even (4:2:0 needs them),
/// encoded to 8-bit RGB — sRGB for a picture, straight coverage for a matte.
fn clip_frame(rgba: &[f32], w: u32, h: u32, picture: bool) -> (Vec<u8>, u32, u32) {
    let scale = (CLIP_SHORT as f64 / w.min(h).max(1) as f64).min(1.0);
    let even = |v: f64| ((v / 2.0).floor() as u32).max(1) * 2;
    let (ow, oh) = (even(w as f64 * scale).min(w & !1).max(2), even(h as f64 * scale).min(h & !1).max(2));
    let (sx, sy) = (w as f64 / ow as f64, h as f64 / oh as f64);
    let mut out = Vec::with_capacity((ow * oh * 3) as usize);
    for y in 0..oh {
        let (y0, y1) = ((y as f64 * sy) as u32, (((y + 1) as f64 * sy).ceil() as u32).clamp(1, h));
        for x in 0..ow {
            let (x0, x1) = ((x as f64 * sx) as u32, (((x + 1) as f64 * sx).ceil() as u32).clamp(1, w));
            let mut acc = [0f32; 3];
            let mut n = 0f32;
            for yy in y0..y1.max(y0 + 1).min(h) {
                for xx in x0..x1.max(x0 + 1).min(w) {
                    let k = ((yy * w + xx) * 4) as usize;
                    for c in 0..3 {
                        acc[c] += rgba[k + c];
                    }
                    n += 1.0;
                }
            }
            for a in acc {
                let v = (a / n.max(1.0)).clamp(0.0, 1.0);
                let v = if picture { genai::image::srgb_encode(v) } else { v };
                out.push((v * 255.0 + 0.5) as u8);
            }
        }
    }
    (out, ow, oh)
}

#[cfg_attr(not(feature = "commerce"), allow(dead_code))]
enum Account {
    Unknown,
    Fetching(Receiver<Result<(String, f64), String>>),
    Known(Result<(String, f64), String>),
}

impl Default for Runs {
    fn default() -> Self {
        Self {
            cfg: Config::load(),
            quotes: cfg!(feature = "commerce"),
            run: None,
            background: vec![],
            captured: vec![],
            clip_frames: vec![],
            stages: Default::default(),
            dive_fmt: None,
            dive_unmade: false,
            step_keys: Default::default(),
            pending_load: false,
            shown: Default::default(),
            reader_moved: None,
            account: Account::Unknown,
        }
    }
}

pub struct Run {
    pub node: u64,
    /// The pipeline as it was when the run was asked for: a quote is for
    /// THIS, and an edit since makes it stale.
    pub pipeline: Pipeline,
    pub tick: i64,
    pub phase: Phase,
    pub steps: BTreeMap<usize, StepState>,
    /// The node's fan-out when the run was asked for; an edit since makes
    /// the quote stale, like an edit to the pipeline.
    pub vary: genai::Vary,
    /// The batch's other variants, planned beside `pipeline` (which is
    /// variant one): each lands its own take. A variant at another frame
    /// carries that frame's inputs.
    pub more: Vec<(Pipeline, Plan, Option<Inputs>)>,
    /// A batch over frames: the ports captured at each frame, the frames
    /// still to capture, and the inputs of those already done.
    pub ports: Vec<usize>,
    pub ticks: Vec<i64>,
    pub frames: Vec<Inputs>,
    /// Variant one when it is not `pipeline` itself: a prompt list runs
    /// its first prompt in place of the node's own. `pipeline` stays what
    /// the node holds, for the staleness check.
    pub lead: Option<Pipeline>,
    /// What the run's text steps wrote (an enhanced prompt, a
    /// description), per step: the words the next step was really sent.
    pub texts: BTreeMap<usize, String>,
    /// A run of ONE STEP, from inside the pipeline: `pipeline`'s Output
    /// reads this step, and what lands is that step's result to look at
    /// (`Runs::step_keys`), never a take.
    pub to_step: Option<usize>,
    /// Per step, its name and the cache key the plan gave it: where each
    /// step's result is, for the dive to show.
    pub keys: Vec<(String, String)>,
    /// Model results the captures were rendered FROM (comp nodes after a
    /// model): (step, the cache key of the result used). The plan must
    /// give those steps the same keys, or the picture sent is stale.
    pub used: Vec<(usize, String)>,
    /// When the run was asked for, and when each step last changed
    /// state: the progress the graph and the panel show.
    pub t0: web_time::Instant,
    pub since: BTreeMap<usize, web_time::Instant>,
    /// A PROMPT GROUP's run: the group node's step, and the pipelines of
    /// its other models (`pipeline` is the first's), run in the same go.
    pub group: Option<usize>,
    pub rest: Vec<Pipeline>,
    /// `keys`, for each of `rest`'s plans.
    pub keys_more: Vec<Vec<(String, String)>>,
}

pub enum Phase {
    /// Rendering the node's inputs; `todo` = ports still to render.
    Capturing { inputs: Inputs, todo: Vec<usize> },
    Quoting { plan: Plan, inputs: Inputs, rx: Receiver<Result<Quote, String>> },
    /// Waiting for "pay & run".
    Ready { plan: Plan, inputs: Inputs, quote: Result<Quote, String> },
    Running { job: run::Job },
    Failed(String),
    Done(String),
}

impl Run {
    pub(crate) fn active(&self) -> bool {
        !matches!(self.phase, Phase::Failed(_) | Phase::Done(_))
    }
}

/// What the panel needs to know, snapshotted before the node borrow.
pub struct View {
    pub route: Route,
    /// How a billed step would be paid, in words; `Err` = it cannot be.
    pub bill: Result<String, String>,
    pub fal: Option<Origin>,
    pub relay: Option<Origin>,
    pub comfy_url: String,
    pub state: ViewState,
    pub steps: BTreeMap<usize, StepState>,
    /// Another node's run is going.
    pub busy_elsewhere: bool,
    /// Per node input, whether something is wired into it, for the hints.
    pub wired: Vec<bool>,
    /// A step's panel: every result that step has made, oldest first.
    pub gallery: Vec<Shot>,
    /// A prompt group's panel: per model on its backdrop, its step, its
    /// name and the result picked in its gallery (if it has made one).
    pub sheet: Vec<(usize, String, Option<Shot>)>,
    /// The take on screen is at another frame rate than the comp's, and a
    /// retime below the node conforms it: (the take's fps, it is RIFE).
    pub conform: Option<(f32, bool)>,
    /// Seconds each step has been in its state, and the run in all.
    pub elapsed: BTreeMap<usize, f32>,
    pub run_secs: f32,
    /// The run going is of ONE step (its index), not the whole pipeline.
    pub to_step: Option<usize>,
    /// Inside the pipeline: the dive's node ids in step order.
    pub step_ids: Vec<u64>,
    /// The picked take's file is not on this machine.
    pub take_missing: bool,
    /// The comp's frame rate, for a clip's frame count.
    pub fps: f32,
    /// What the run's text steps wrote, per step.
    pub texts: BTreeMap<usize, String>,
    /// The local LTX's install and weights, for a step on this machine.
    pub local: LocalView,
}

/// Where the local LTX (`genai::local`) stands, for its model panel.
#[derive(Default)]
pub struct LocalView {
    pub installed: bool,
    pub weights: bool,
    /// The install job's last line, or how it ended.
    pub install: Option<Result<String, String>>,
    /// The weights fetch: its last line and progress, or how it ended.
    pub fetch: Option<Result<(String, usize, usize), String>>,
}

/// A local model's install / fetch click, left for the host by
/// `op_fields` (whose callers have no action to return it through).
#[derive(Clone, Copy)]
enum LocalAct {
    Install,
    Fetch,
}

fn local_act_id() -> egui::Id {
    egui::Id::new("genai-local-act")
}

/// The install / fetch click a panel drew this frame, as an action.
pub fn take_local_act(ui: &Ui) -> Option<Action> {
    let a = ui.data(|d| d.get_temp::<LocalAct>(local_act_id()))?;
    ui.data_mut(|d| d.remove::<LocalAct>(local_act_id()));
    Some(match a {
        LocalAct::Install => Action::LocalInstall,
        LocalAct::Fetch => Action::LocalFetch,
    })
}

/// The local LTX's rows: installed or not, weights or not, and the two
/// buttons that change that. Nothing installs or downloads without a click.
fn local_rows(ui: &mut Ui, l: &LocalView) {
    let act = |ui: &Ui, a: LocalAct| ui.data_mut(|d| d.insert_temp(local_act_id(), a));
    let dir = genai::local::install_dir();
    ui.horizontal(|ui| {
        let busy = matches!(l.install, Some(Ok(_)));
        if l.installed {
            ui.weak(small(format!("LTX-2 installed in {}", dir.display())));
        } else {
            ui.colored_label(theme::warn(), small("LTX-2 is not installed"));
        }
        if !busy && ui.small_button(if l.installed { "reinstall…" } else { "install…" })
            .on_hover_text("fetch the pinned LTX-2 checkout and build its Python environment (a few GB, with the NVFP4 kernels: CUDA, a few minutes)")
            .clicked()
        {
            act(ui, LocalAct::Install);
        }
    });
    match &l.install {
        Some(Ok(line)) => {
            ui.weak(small(format!("installing: {line}")));
        }
        Some(Err(e)) => {
            ui.colored_label(theme::error(), small(format!("install failed: {e}")));
        }
        None => {}
    }
    ui.horizontal(|ui| {
        let busy = matches!(l.fetch, Some(Ok(_)));
        if l.weights {
            ui.weak(small("LTX-2.5 weights ready"));
        } else {
            ui.colored_label(
                theme::warn(),
                small(format!("LTX-2.5 weights: {:.0} GB to fetch", genai::local::weights_bytes() as f64 / 1e9)),
            );
        }
        if !busy && !l.weights && l.installed && ui.small_button("fetch weights…")
            .on_hover_text(format!(
                "download the NVFP4 distilled transformer, the Gemma text encoder, the VAEs and the upscaler into {}. \
                 The repository is gated: accept the licence at {} and log in (hf auth login) first",
                genai::local::models_dir().display(),
                genai::local::MODEL_PAGE
            ))
            .clicked()
        {
            act(ui, LocalAct::Fetch);
        }
    });
    match &l.fetch {
        Some(Ok((line, a, b))) => {
            ui.weak(small(format!("fetching {a}/{b}: {line}")));
        }
        Some(Err(e)) => {
            ui.colored_label(theme::error(), small(format!("fetch failed: {e}")));
        }
        None => {}
    }
}

/// One result in a model step's gallery.
pub struct Shot {
    /// Its index in `Pipeline::made`.
    pub k: usize,
    pub path: std::path::PathBuf,
    pub picked: bool,
    pub when: u64,
    pub usd: Option<f64>,
    /// Its file is on this machine.
    pub here: bool,
}

pub enum ViewState {
    Idle,
    Capturing,
    Quoting,
    /// `what`: the steps that will be billed, by name.
    #[cfg_attr(not(feature = "commerce"), allow(dead_code))]
    Ready { quote: Result<Quote, String>, billed: usize, stale: bool, what: Vec<String> },
    Running,
    Failed(String),
    Done(String),
}

/// What the panel asks for; applied after the node borrow.
pub enum Action {
    Prepare,
    Confirm,
    Cancel,
    Dismiss,
    /// The picked take changed (picked, forgotten): reload the reader.
    Show,
    /// Make a Load node of take `take`; `wire` feeds it into the node's
    /// image input (the history's "load" and "feed").
    TakeToLoad { take: usize, wire: bool },
    #[cfg_attr(not(feature = "commerce"), allow(dead_code))]
    SetRoute(Route),
    SaveKey(Key, String),
    ForgetKey(Key),
    SaveComfy(String),
    Refresh,
    /// Remove node input `k` (and its Input step); the wires after it
    /// move down one, so it needs the graph.
    RemoveInput(usize),
    /// Run ONE step (its index), from inside the pipeline: its inputs
    /// are captured and everything above it run or found cached.
    PrepareStep(usize),
    /// A step's gallery: show this result (`Pipeline::made[k]`) on the
    /// step, and make a Load of it beside the node ("pop out").
    PickMade(usize),
    MadeToLoad(usize),
    /// Swap the conform Speed below the node for a Rifetime at the same
    /// rate (real in-between frames; it renders on a click).
    ConformRife,
    /// Run every model of a prompt group (the group node's step index).
    PrepareGroup(usize),
    /// Look at a step (its index) inside the pipeline: view and select it.
    ViewStep(usize),
    /// Cancel / dismiss the run of ONE step (several can be going).
    CancelStep(usize),
    DismissStep(usize),
    /// The local LTX: install its checkout, fetch its weights.
    LocalInstall,
    LocalFetch,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Key {
    Fal,
    Relay,
}

#[path = "genaihist.rs"]
pub(crate) mod hist;
#[path = "genaitmpl.rs"]
pub(crate) mod tmpl;
#[path = "genaivary.rs"]
pub(crate) mod varyui;
#[path = "genaiapp.rs"]
pub(crate) mod appui;

// ------------------------------------------------------------ panel

fn small(t: impl Into<String>) -> egui::RichText {
    egui::RichText::new(t.into()).small()
}

/// "12 s", "1:05".
fn clock(secs: f32) -> String {
    let s = secs.max(0.0) as u32;
    if s >= 60 {
        format!("{}:{:02}", s / 60, s % 60)
    } else {
        format!("{s} s")
    }
}

fn state_words(s: &StepState) -> String {
    match s {
        StepState::Cached => priced!("cached — not billed", "cached").into(),
        StepState::Sending => "sending".into(),
        StepState::Queued(Some(n)) => format!("queued, {n} ahead"),
        StepState::Queued(None) => "queued".into(),
        StepState::Running => "running".into(),
        StepState::Fetching => "fetching the result".into(),
        StepState::Done => "done".into(),
    }
}

/// The node's properties: steps on the left, billing + run + takes right.
pub fn panel(ui: &mut Ui, node: u64, p: &mut GenAiParams, v: &View) -> Option<Action> {
    let mut act = None;
    ui.columns(2, |cols| {
        if p.model.is_some() {
            model_column(&mut cols[0], node, p, v);
        } else if p.app.on {
            // App mode: the form, and nothing else of the pipeline.
            appui::form(&mut cols[0], node, p);
        } else {
            if let Some(a) = inputs_row(&mut cols[0], node, p, v) {
                act = Some(a);
            }
            pipeline_column(&mut cols[0], p, v);
            cols[0].horizontal(|ui| {
                tmpl::menu(ui, node, p);
                appui::author(ui, node, p);
            });
        }
        if let Some(a) = run_column(&mut cols[1], node, p, v) {
            act = Some(a);
        }
    });
    act
}

/// A one-model node's left column: its inputs, then the model's own
/// fields. No step list, no model menu: the node IS the model.
fn model_column(ui: &mut Ui, node: u64, p: &mut GenAiParams, v: &View) {
    let pl = &mut p.pipeline;
    let Some(g) = pl.model_step() else {
        ui.colored_label(theme::error(), small("this node's pipeline has lost its model step"));
        return;
    };
    for i in 0..pl.steps.len() {
        if i == g || matches!(pl.steps[i].op, Op::Output) {
            continue;
        }
        // An Input the model does not read is the node's first image,
        // kept only to pass through: nothing to say about it here.
        if matches!(pl.steps[i].op, Op::Input { .. }) && !pl.steps.iter().any(|s| s.inputs.contains(&Some(i))) {
            continue;
        }
        let id = move |what: &str| egui::Id::new(("genai", node, i, what.to_string()));
        // The model fixes whether an input is a clip: its port says.
        let was = match pl.steps[i].op {
            Op::Input { clip, .. } => Some(clip),
            _ => None,
        };
        op_fields(ui, &id, &mut pl.steps[i].op, v, false);
        if let (Some(was), Op::Input { clip, .. }) = (was, &mut pl.steps[i].op) {
            *clip = was;
        }
        ui.add_space(2.0);
    }
    let id = move |what: &str| egui::Id::new(("genai", node, g, what.to_string()));
    op_fields(ui, &id, &mut pl.steps[g].op, v, false);
}

/// The node's inputs as its bar has them, pictures then mattes, each with
/// a × (not the last picture: it is what an unloaded node passes through),
/// and a + for each kind. Each is an Input node inside, made and removed
/// with it.
fn inputs_row(ui: &mut Ui, node: u64, p: &mut GenAiParams, v: &View) -> Option<Action> {
    let mut act = None;
    let pl = &mut p.pipeline;
    let images = pl.ins.iter().filter(|k| **k == genai::InKind::Image).count();
    ui.horizontal_wrapped(|ui| {
        ui.label(small("inputs"));
        for kind in [genai::InKind::Image, genai::InKind::Matte] {
            for k in (0..pl.ins.len()).filter(|&k| pl.ins[k] == kind) {
                let i = pl.input_step(k);
                let name = i.map(|i| pl.steps[i].op.label()).unwrap_or_default();
                let wired = v.wired.get(k).copied().unwrap_or(false);
                let t = if wired { small(name) } else { small(name).weak() };
                ui.label(t).on_hover_text(if wired { "wired" } else { "nothing wired into it yet" });
                let can = !(kind == genai::InKind::Image && images <= 1);
                let r = ui.add_enabled(can, egui::Button::new(small("×")).small());
                crate::widgets::note_rect(ui, egui::Id::new(("genai-input-x", node, k)), r.rect);
                if r.on_hover_text("remove this input (and its Input node inside)").clicked() {
                    act = Some(Action::RemoveInput(k));
                }
            }
        }
        for (kind, what) in [(genai::InKind::Image, "+ image"), (genai::InKind::Matte, "+ matte")] {
            let r = ui.small_button(small(what));
            crate::widgets::note_rect(ui, egui::Id::new(("genai-input-add", node, what)), r.rect);
            if r.on_hover_text("another input on the node's bar, with its own Input node inside").clicked() {
                pl.add_input(kind);
            }
        }
    });
    act
}

/// A GenAI Pipeline's left column: what its steps are, in run order, and
/// how to open them. The steps themselves are edited inside (Enter).
fn pipeline_column(ui: &mut Ui, p: &GenAiParams, v: &View) {
    let pl = &p.pipeline;
    ui.label(small("steps (Enter opens them, like a Noise)"));
    match pl.output().map(|o| pl.plan(o)) {
        Some(Ok(order)) => {
            for i in order {
                let s = &pl.steps[i];
                let state = v.steps.get(&i).map(state_words).unwrap_or_default();
                ui.horizontal(|ui| {
                    ui.label(small(s.op.name()));
                    if let Op::Prompt { text } = &s.op {
                        ui.weak(small(text.chars().take(40).collect::<String>()));
                    }
                    if !state.is_empty() {
                        ui.weak(small(state));
                    }
                });
            }
        }
        Some(Err(e)) => {
            ui.colored_label(theme::warn(), small(e));
        }
        None => {
            ui.colored_label(theme::warn(), small("no Output step: open the pipeline and add one"));
        }
    }
}

/// The ports a model step has, by name, with "(optional)" on the ones
/// that may be left unwired.
fn op_ports(m: &catalog::RemoteModel, opts: &Opts) -> Vec<String> {
    let base = genai::pipeline::task_ports(m.task);
    let mut v: Vec<String> = base
        .iter()
        .map(|(pipe, name)| match pipe {
            genai::Pipe::Video => format!("{name} (a clip)"),
            _ => name.to_string(),
        })
        .collect();
    v.extend(m.extra_ports(opts.refs).iter().map(|n| format!("{n} (optional)")));
    v
}

/// What a model IS, in plain lines, for its info button: what it does,
/// what it takes and gives back, who made it available and on what terms.
fn model_info(m: &catalog::RemoteModel, ports: &[String]) -> Vec<String> {
    let gives = if m.task.is_text() {
        "text (words for another step's prompt)"
    } else if m.task.is_3d() {
        "a 3D capture (lands as a Splat node)"
    } else if m.task.is_video() {
        "a video clip"
    } else if m.task.is_data() {
        "a data picture (depth or normals, not colour)"
    } else {
        "a still picture"
    };
    let mut v = vec![
        format!("{}: {}", m.label, m.about),
        format!("kind: {}", m.task.label()),
        format!("takes: {}", if ports.is_empty() { "nothing".to_string() } else { ports.join(", ") }),
        format!("gives back: {gives}"),
        priced!(
            format!("runs at: {} ({})", m.endpoint, "paid per run: get the price first"),
            format!("runs at: {}", m.endpoint)
        ),
        format!("licence: {}", m.licence),
    ];
    v.push(
        if m.commercial {
            "commercial use: yes".to_string()
        } else {
            "commercial use: NO (tagged downstream; a Render warns)".to_string()
        },
    );
    v
}

/// One step's fields. `pick_model` offers the model menu on a model step
/// (the free-form pipeline); a one-model node passes false. Returns the
/// model picked from that menu, if one was.
fn op_fields(ui: &mut Ui, id: &dyn Fn(&str) -> egui::Id, op: &mut Op, v: &View, pick_model: bool) -> Option<&'static str> {
    let mut model_change: Option<&'static str> = None;
    match op {
        Op::Result { key, file, .. } => {
            let path = config::results_dir().join(&*key).join(&*file);
            match hist::thumb(ui.ctx(), &path, true).filter(|_| path.exists()) {
                Some(tex) => {
                    let w = ui.available_width().min(320.0);
                    let sz = tex.size_vec2();
                    ui.add(egui::Image::new(&tex).fit_to_exact_size(egui::vec2(w, w * sz.y / sz.x.max(1.0))));
                }
                None if !path.exists() => {
                    ui.colored_label(theme::warn(), small("this result's file is not on this machine"));
                }
                None => {}
            }
            ui.label(small("a result popped out of a model's gallery: wire it like any picture in here"));
            ui.weak(small("copy it and paste it in the comp outside for a Load of the same file"));
        }
        Op::Prompt { text } => {
            ui.add(
                egui::TextEdit::multiline(text)
                    .id(id("prompt"))
                    .hint_text("describe the picture, or the change")
                    .desired_rows(6)
                    .desired_width(f32::INFINITY),
            );
        }
        Op::Input { input, matte, clip, seconds, .. } => {
            let what = if *matte { "matte" } else { "image" };
            let wired = v.wired.get(*input).copied().unwrap_or(false);
            if *clip {
                ui.label(small(format!("the node's {what} input over a range from the playhead, sent as an mp4")));
            } else if *matte {
                ui.label(small("the node's matte input at the playhead: white = where to work"));
            } else {
                ui.label(small("the node's image input, rendered at the playhead when you run"));
            }
            if clip_ok() || *clip {
                ui.horizontal(|ui| {
                    ui.checkbox(clip, small("clip"))
                        .on_hover_text("send this input over a range of frames, for a video model");
                    if *clip {
                        ui.label(small("length"));
                        ui.add(egui::DragValue::new(seconds).range(0.5..=30.0).speed(0.05).suffix(" s"));
                    }
                });
            }
            if *clip {
                ui.weak(small(format!(
                    "{:.0} frames at the comp's rate, up to {CLIP_SHORT} px on the short side",
                    (*seconds * v.fps).round()
                )));
                if !clip_ok() {
                    ui.colored_label(theme::error(), small(NO_CLIP));
                }
            } else if !*matte {
                ui.weak(small(format!(
                    "sent as sRGB at up to {REF_MP} MP: values above 1.0 come back clipped"
                )));
            } else {
                ui.weak(small("wire a Roto, Paint or Sammie into it"));
            }
            if !wired {
                ui.colored_label(theme::warn(), small(format!("nothing is wired into this {what} input")));
            }
        }
        Op::Shape { .. } => {
            ui.label(small("a matte drawn inside the pipeline: open it (Enter) to edit the Spline"));
        }
        Op::Comp { .. } => {
            ui.label(small("a comp node inside the pipeline: open it (Enter) to edit it"));
        }
        Op::Group { text, members, .. } => {
            ui.label(small("the group's prompt: every model on this backdrop gets it"));
            ui.add(
                egui::TextEdit::multiline(text)
                    .id(id("group-prompt"))
                    .hint_text("describe the picture, or the change (or wire a prompt into the group)")
                    .desired_rows(4)
                    .desired_width(f32::INFINITY),
            );
            ui.weak(small(format!(
                "{} node(s) in the bubble (drag nodes in or out; drag its corner to resize). Wire pictures into image 1 and image 2 and a matte into mask: each model \
                 takes them in order on the inputs it has, and ignores the ones it has no input for. \
                 A wire you make to a model yourself wins.",
                members.len()
            )));
        }
        Op::PromptIn | Op::Reference | Op::Matte | Op::Second | Op::ClipIn { .. } | Op::MatteClip => {
            ui.colored_label(theme::warn(), small("a step from an older build: step out and back in to update it"));
        }
        Op::Output => {
            ui.label(small("the node's picture: wire the step whose result you want"));
            ui.weak(small("stretched over the node's input format, so an edit lines up with its plate"));
        }
        Op::Generate { model, seed, opts } => {
            let cur = catalog::get(model);
            if !pick_model {
                // The model's name, and an info button: what it is, what
                // it takes, what it gives back, its licence.
                let open_id = id("info-open");
                let mut open = ui.data(|d| d.get_temp::<bool>(open_id)).unwrap_or(false);
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(cur.map(|m| m.label).unwrap_or("unknown model")).strong());
                    if let Some(m) = cur {
                        let r = ui.add(egui::Button::selectable(open, small("info")));
                        crate::widgets::note_rect(ui, id("info"), r.rect);
                        if r.on_hover_text(model_info(m, &op_ports(m, opts)).join("\n")).clicked() {
                            open = !open;
                        }
                    }
                });
                ui.data_mut(|d| d.insert_temp(open_id, open));
                if let (true, Some(m)) = (open, cur) {
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        for line in model_info(m, &op_ports(m, opts)) {
                            ui.add(egui::Label::new(small(line)).wrap());
                        }
                    });
                }
            } else {
                egui::ComboBox::from_id_salt(id("model"))
                    .width(ui.available_width())
                    .selected_text(small(cur.map(|m| m.label).unwrap_or("unknown model")))
                    .show_ui(ui, |ui| {
                        for t in Task::ALL {
                            ui.label(small(t.label()).weak());
                            for m in catalog::for_task(t).filter(|m| offered(m)) {
                                if ui.add(egui::Button::selectable(cur.is_some_and(|c| c.id == m.id), m.label)).clicked() {
                                    model_change = Some(m.id);
                                }
                            }
                        }
                    });
            }
            match cur {
                Some(m) => {
                    ui.weak(small(m.about));
                    let lic = small(format!("licence: {}", m.licence));
                    if m.commercial {
                        ui.weak(lic);
                    } else {
                        ui.colored_label(theme::cost_nc(), lic);
                        ui.colored_label(theme::cost_nc(), small("non-commercial: tagged downstream, and a Render warns"));
                    }
                    ui.horizontal(|ui| {
                        ui.add_sized([crate::widgets::LABEL_W, 16.0], egui::Label::new(small("seed")));
                        ui.add(egui::DragValue::new(seed).update_while_editing(false).speed(1.0));
                        if ui.small_button("new seed").on_hover_text(priced!("a variation: a new request, billed again", "a variation: a new request")).clicked() {
                            *seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345) % 1_000_000;
                        }
                    });
                    if m.service == catalog::Service::Local {
                        local_rows(ui, &v.local);
                    }
                    if !m.dialect.sends_seed() {
                        ui.weak(small("this model takes no seed: a new one asks for a variation"));
                    }
                    match m.task {
                        Task::TextToImage => {
                            let (lo, hi) = m.dialect.mp_range();
                            let (lo, hi) = (lo.max(0.25), hi.min(2.0).max(lo.max(0.25)));
                            opts.megapixels = opts.megapixels.clamp(lo, hi);
                            crate::widgets::plain_slider(ui, "megapixels", &mut opts.megapixels, lo, hi, false);
                            ui.weak(small("at the comp's aspect"));
                        }
                        Task::ImageToVideo | Task::TextToVideo => {
                            if let Some((min_seconds, max_seconds, top_res)) = m.dialect.video_range() {
                                let mut secs = opts.seconds.clamp(min_seconds, max_seconds) as f32;
                                crate::widgets::plain_slider(ui, "seconds", &mut secs, min_seconds as f32, max_seconds as f32, false);
                                opts.seconds = secs.round() as u32;
                                ui.horizontal(|ui| {
                                    ui.add_sized([crate::widgets::LABEL_W, 16.0], egui::Label::new(small("size")));
                                    for r in [480u32, 720, 1080].into_iter().filter(|&r| r <= top_res) {
                                        if ui.add(egui::Button::selectable(opts.res == r, small(format!("{r}p")))).clicked() {
                                            opts.res = r;
                                        }
                                    }
                                });
                                if m.service == catalog::Service::Local {
                                    ui.weak(small("on this GPU, free; no audio; plays from the frame it was made at"));
                                } else {
                                    ui.weak(small(priced!(
                                        "billed per second; no audio; plays from the frame it was made at",
                                        "no audio; plays from the frame it was made at"
                                    )));
                                }
                            }
                            if !video_ok() {
                                ui.colored_label(theme::error(), small(NO_VIDEO));
                            }
                        }
                        Task::Outpaint => {
                            if let Some((lo, hi)) = m.dialect.scale_range() {
                                opts.scale = opts.scale.clamp(lo, hi);
                                crate::widgets::plain_slider(ui, "canvas x", &mut opts.scale, lo, hi, false);
                            }
                            ui.weak(small("the picture stays in the middle; the node takes the new canvas as its format"));
                        }
                        Task::Upscale | Task::VideoUpscale => match m.dialect.scale_range() {
                            Some((lo, hi)) => {
                                opts.scale = opts.scale.clamp(lo, hi);
                                crate::widgets::plain_slider(ui, "scale", &mut opts.scale, lo, hi, false);
                                ui.weak(small("the node takes the result's size as its format"));
                            }
                            None => {
                                ui.weak(small("the model picks the size; the node takes it as its format"));
                            }
                        },
                        _ => {}
                    }
                    // The model's own settings (`Dialect::params`): each is
                    // a request field, kept in `extra` when not the default.
                    let params = m.dialect.params();
                    if !params.is_empty() {
                        ui.horizontal_wrapped(|ui| {
                            for p in params {
                                let cur = opts.param(p);
                                let onoff = p.choices.len() == 2 && p.choices[0].0 == "off";
                                if onoff {
                                    let mut on = cur == 1;
                                    if ui.checkbox(&mut on, small(p.label)).changed() {
                                        opts.set_param(p, usize::from(on));
                                    }
                                    continue;
                                }
                                ui.label(small(p.label));
                                egui::ComboBox::from_id_salt(id(p.key))
                                    .width(74.0)
                                    .selected_text(small(p.choices[cur].0))
                                    .show_ui(ui, |ui| {
                                        for (k, c) in p.choices.iter().enumerate() {
                                            if ui.add(egui::Button::selectable(k == cur, small(c.0))).clicked() {
                                                opts.set_param(p, k);
                                            }
                                        }
                                    });
                            }
                        });
                    }
                    ui.horizontal(|ui| {
                        ui.add_sized([crate::widgets::LABEL_W, 16.0], egui::Label::new(small("extra")))
                            .on_hover_text("a JSON object merged over the request, for fields this build does not model");
                        ui.add(
                            egui::TextEdit::singleline(&mut opts.extra)
                                .id(id("extra"))
                                .hint_text("{\"guidance_scale\": 3.5}")
                                .desired_width(f32::INFINITY),
                        );
                    });
                    if !opts.extra.trim().is_empty()
                        && serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(&opts.extra).is_err()
                    {
                        ui.colored_label(theme::error(), small("extra is not a JSON object"));
                    }
                }
                None => {
                    ui.colored_label(theme::error(), small(format!("this build does not know \"{model}\"")));
                }
            }
        }
        Op::Template { text } => {
            ui.label(small("text with variables, filled when you run"));
            ui.add(
                egui::TextEdit::multiline(text)
                    .id(id("template"))
                    .desired_rows(3)
                    .desired_width(f32::INFINITY)
                    .hint_text("{a}, in the style of {b}"),
            );
            ui.weak(small("{a} and {b} are the texts wired into its two inputs, {frame} the frame"));
        }
        Op::Comfy { workflow, seed, commercial } => {
            ui.label(small(format!("a local ComfyUI at {}", v.comfy_url)));
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(workflow)
                        .id(id("wf"))
                        .hint_text("workflow_api.json")
                        .desired_width(ui.available_width() - 60.0),
                );
                if ui.small_button("browse…").clicked() {
                    if let Some(f) = crate::filedialog::FileDialog::new().add_filter("ComfyUI API workflow", &["json"]).pick_file() {
                        *workflow = f.to_string_lossy().into_owned();
                    }
                }
            });
            ui.weak(small("export with \"Save (API format)\"; mark inputs {{prompt}} {{seed}} {{image}} {{mask}} {{width}} {{height}}"));
            ui.horizontal(|ui| {
                ui.add_sized([crate::widgets::LABEL_W, 16.0], egui::Label::new(small("seed")));
                ui.add(egui::DragValue::new(seed).update_while_editing(false).speed(1.0));
            });
            ui.checkbox(commercial, small("its models are free for commercial use (my word)"));
        }
    }
    model_change
}

/// The run's own controls and state: the button, the capture and the
/// quote as they come, pay & run, the steps as they go, how it ended.
/// Shared by the pipeline node's panel and a step's inside it (`label`
/// and `prepare` say which run the button starts).
fn run_ui(
    ui: &mut Ui,
    v: &View,
    names: &[String],
    what: &str,
    prepare: impl Fn() -> Action,
    cancel: impl Fn() -> Action,
    _dismiss: impl Fn() -> Action,
) -> Option<Action> {
    // Two steps, and it always says which one you are on: (1) GET THE
    // PRICE, which is free and sends nothing to a model; (2) PAY & RUN,
    // which is the request and the charge. `what` = "this step" / "the
    // pipeline".
    //
    // Without `commerce` there is neither: one button, and a confirm
    // naming the models before anything is sent.
    let mut act = None;
    #[cfg(feature = "commerce")]
    let step = |ui: &mut Ui, n: u8, on: bool, text: &str| {
        let t = small(format!("{n}  {text}"));
        ui.label(if on { t.strong() } else { t.weak() });
    };
    match &v.state {
        ViewState::Idle | ViewState::Failed(_) | ViewState::Done(_) => {
            if let ViewState::Failed(e) = &v.state {
                ui.colored_label(theme::error(), small(format!("failed: {e}")));
            }
            if let ViewState::Done(s) = &v.state {
                ui.colored_label(theme::selection(), small(format!("done: {s}")));
            }
            #[cfg(feature = "commerce")]
            step(ui, 1, true, "get the price: free, nothing is sent to a model yet");
            let busy = v.busy_elsewhere;
            let label = priced!(format!("get price for {what}"), format!("run {what}"));
            let b = ui.add_enabled(!busy, egui::Button::new(label));
            let b = if busy {
                b.on_disabled_hover_text(priced!(
                    "another GenAI run is being priced: finish or cancel that one first",
                    "another GenAI run is being prepared: finish or cancel that one first"
                ))
            } else {
                b.on_hover_text(priced!(
                    "renders the inputs it needs at the playhead and asks the service what it will cost. \
                     Free. Nothing is sent to a model and nothing is charged until you press pay & run.",
                    "renders the inputs it needs at the playhead and sends the request to the service"
                ))
            };
            if b.clicked() {
                act = Some(prepare());
            }
            #[cfg(feature = "commerce")]
            step(ui, 2, false, "pay & run: appears here with the price");
        }
        ViewState::Capturing | ViewState::Quoting => {
            ui.horizontal(|ui| {
                ui.spinner();
                let doing = if matches!(v.state, ViewState::Capturing) { "rendering the inputs" } else { "asking the service" };
                let line = priced!(
                    format!("1  getting the price (free): {doing}… {}", clock(v.run_secs)),
                    format!("{doing}… {}", clock(v.run_secs))
                );
                ui.label(small(line).strong());
            });
            #[cfg(feature = "commerce")]
            step(ui, 2, false, "pay & run: next");
            if ui.small_button("cancel").clicked() {
                act = Some(cancel());
            }
        }
        #[cfg(not(feature = "commerce"))]
        ViewState::Ready { stale, what: models, .. } => {
            ui.weak(small("waiting for your ok"));
            let r = egui::Modal::new(egui::Id::new("genai-confirm-run")).show(ui.ctx(), |ui| {
                ui.set_max_width(320.0);
                ui.heading("Run this on fal?");
                ui.add_space(6.0);
                ui.label(models.join(", "));
                if *stale {
                    ui.add_space(4.0);
                    ui.colored_label(theme::warn(), "the network changed since you pressed run");
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    let go = ui.button(if *stale { "start again" } else { "Run" });
                    crate::widgets::note_rect(ui, egui::Id::new("genai-confirm-go"), go.rect);
                    if go.clicked() {
                        act = Some(if *stale { prepare() } else { Action::Confirm });
                    }
                    let no = ui.button("Cancel");
                    crate::widgets::note_rect(ui, egui::Id::new("genai-confirm-cancel"), no.rect);
                    if no.clicked() {
                        act = Some(cancel());
                    }
                });
            });
            if act.is_none() && r.should_close() {
                act = Some(cancel());
            }
        }
        #[cfg(feature = "commerce")]
        ViewState::Ready { quote, billed, stale, what: billed_for } => {
            step(ui, 1, false, "price received");
            let price = match quote {
                Ok(q) => match q.total() {
                    Some(t) if q.exact() => Some(service::usd(t)),
                    Some(t) => Some(format!("≈ {}", service::usd(t))),
                    None => None,
                },
                Err(_) => None,
            };
            let calls = if *billed == 1 { "1 billed request".to_string() } else { format!("{billed} billed requests") };
            let for_what = if billed_for.is_empty() { String::new() } else { format!(": {}", billed_for.join(", ")) };
            ui.label(small(format!("2  {} · {calls}{for_what}", price.as_deref().unwrap_or("price unknown"))).strong());
            match quote {
                Ok(q) => {
                    let unpriced = q.items.iter().filter(|p| p.is_none()).count();
                    if unpriced > 0 {
                        ui.colored_label(
                            theme::warn(),
                            small(format!("{unpriced} request(s) have no price from the service: running bills what it bills")),
                        );
                    }
                    if let Some(b) = q.balance_usd.filter(|_| cfg!(feature = "commerce")) {
                        ui.weak(small(format!("balance {}", service::usd(b))));
                    }
                }
                Err(e) => {
                    ui.colored_label(theme::warn(), small(format!("no price: {e}")));
                }
            }
            if *stale {
                ui.colored_label(theme::warn(), small("the network changed since this price, so it no longer applies"));
            }
            ui.horizontal(|ui| {
                // A price for something since changed cannot be paid: the
                // one thing to do is ask again, so that is the button.
                if *stale {
                    let b = ui.add(egui::Button::new(egui::RichText::new("get price again").strong()));
                    if b.on_hover_text("free: nothing is sent to a model, nothing is charged").clicked() {
                        act = Some(prepare());
                    }
                    if ui.small_button("cancel").clicked() {
                        act = Some(cancel());
                    }
                    return;
                }
                let label = match &price {
                    Some(p) => format!("pay {p} & run"),
                    None => "run without a price".to_string(),
                };
                let b = ui.add_enabled(!*stale, egui::Button::new(egui::RichText::new(label).strong()));
                if b
                    .on_hover_text("THIS sends the request to the service and charges it. Nothing has been sent or charged so far.")
                    .clicked()
                {
                    act = Some(Action::Confirm);
                }
                if ui.small_button("cancel").on_hover_text("nothing was sent, nothing is charged").clicked() {
                    act = Some(cancel());
                }
            });
            ui.weak(small("nothing has been sent or charged yet"));
        }
        ViewState::Running => {
            ui.label(small(priced!("2  sent: running at the service", "sent: running at the service")).strong());
            for (i, s) in &v.steps {
                let name = names.get(*i).cloned().unwrap_or_default();
                let going = !matches!(s, StepState::Done | StepState::Cached);
                ui.horizontal(|ui| {
                    if going {
                        ui.spinner();
                    }
                    let secs = v.elapsed.get(i).filter(|_| going).map(|t| format!(" · {}", clock(*t))).unwrap_or_default();
                    let sep = if name.is_empty() { "" } else { ": " };
                    ui.label(small(format!("{name}{sep}{}{secs}", state_words(s))));
                });
            }
            ui.weak(small(format!("{} in all", clock(v.run_secs))));
            if ui.small_button("cancel").on_hover_text("stops waiting and cancels the remote job").clicked() {
                act = Some(cancel());
            }
        }
    }
    // What the text steps wrote: the prompt the model was really sent.
    for (i, words) in &v.texts {
        let name = names.get(*i).cloned().unwrap_or_default();
        let short: String = words.chars().take(160).collect();
        let more = if words.chars().count() > 160 { "…" } else { "" };
        ui.add(egui::Label::new(small(format!("{name}: {short}{more}")).weak()).wrap())
            .on_hover_text(words.as_str());
    }
    act
}

fn run_column(ui: &mut Ui, node: u64, p: &mut GenAiParams, v: &View) -> Option<Action> {
    let mut act = None;
    // --- who pays
    // Wobble credits are the `commerce` feature; without it the one route
    // is the user's own key, and there is nothing to pick.
    #[cfg(feature = "commerce")]
    {
    ui.horizontal(|ui| {
        ui.label(small("bill"));
        if ui.add(egui::Button::selectable(v.route == Route::Relay, small("wobble credits"))).clicked() && v.route != Route::Relay {
            act = Some(Action::SetRoute(Route::Relay));
        }
        if ui.add(egui::Button::selectable(v.route == Route::Own, small("my fal key"))).clicked() && v.route != Route::Own {
            act = Some(Action::SetRoute(Route::Own));
        }
    });
    }
    match &v.bill {
        Ok(s) => {
            ui.horizontal(|ui| {
                ui.weak(small(s));
                if v.route == Route::Relay && ui.small_button("refresh").clicked() {
                    act = Some(Action::Refresh);
                }
            });
        }
        Err(e) => {
            ui.colored_label(theme::warn(), small(e));
        }
    }
    // A GLOBAL id (not scoped to the column), so the fit test can open it.
    let kid = egui::Id::new(("genai-keys", node));
    let keys = egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), kid, false);
    keys.show_header(ui, |ui| {
        ui.label(small("keys…"));
    })
    .body(|ui| {
        if let Some(a) = key_row(ui, "fal key", Key::Fal, v.fal) {
            act = Some(a);
        }
        if cfg!(feature = "commerce") {
            if let Some(a) = key_row(ui, "relay token", Key::Relay, v.relay) {
                act = Some(a);
            }
        }
        let cid = egui::Id::new("genai-comfy-url");
        let mut url = ui.data_mut(|d| d.get_temp::<String>(cid)).unwrap_or_else(|| v.comfy_url.clone());
        ui.horizontal(|ui| {
            ui.add_sized([60.0, 16.0], egui::Label::new(small("ComfyUI")));
            // Button first from the right, so the field takes exactly
            // what is left and the row never runs past the tile.
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("save").clicked() {
                    act = Some(Action::SaveComfy(url.clone()));
                }
                ui.add(egui::TextEdit::singleline(&mut url).desired_width(ui.available_width()));
            });
        });
        ui.data_mut(|d| d.insert_temp(cid, url));
        ui.weak(small(format!("kept in {}, readable only by you — never in a setup", config::config_path().display())));
    });
    ui.separator();

    // --- fan-out: the other models a run also goes through
    varyui::row(ui, node, p);

    // --- the run
    let names: Vec<String> = p.pipeline.steps.iter().map(|s| s.op.label()).collect();
    if let Some(a) = run_ui(ui, v, &names, "the pipeline", || Action::Prepare, || Action::Cancel, || Action::Dismiss) {
        act = Some(a);
    }
    ui.separator();

    // --- takes: the node's history (genaihist.rs)
    if let Some(a) = hist::takes(ui, node, p, v) {
        act = Some(a);
    }
    // The model's own frame rate, and what is done about it.
    if let Some((fps, rife)) = v.conform {
        ui.horizontal_wrapped(|ui| {
            if rife {
                ui.weak(small(format!("the take is {fps:.0} fps: the Rifetime below conforms it (render it there)")));
            } else {
                ui.weak(small(format!("the take is {fps:.0} fps: the Speed node below conforms it (frames are skipped or held)")));
                let r = ui.small_button("use RIFE");
                crate::widgets::note_rect(ui, egui::Id::new(("genai-conform-rife", node)), r.rect);
                if r.on_hover_text("swap it for a Rifetime at the same rate: real in-between frames, rendered on a click").clicked() {
                    act = Some(Action::ConformRife);
                }
            }
        });
    }
    if !p.commercial() {
        ui.colored_label(theme::cost_nc(), small("non-commercial pixels: tagged downstream"));
    }
    act
}

/// A secret: masked when set, a password field when not.
fn key_row(ui: &mut Ui, label: &str, which: Key, origin: Option<Origin>) -> Option<Action> {
    let mut act = None;
    let id = egui::Id::new(("genai-key-edit", which == Key::Fal));
    ui.horizontal(|ui| {
        ui.add_sized([60.0, 16.0], egui::Label::new(small(label)));
        match origin {
            Some(Origin::Env(var)) => {
                ui.weak(small(format!("from {var}")));
            }
            Some(_) => {
                ui.weak(small("saved"));
                if ui.small_button("forget").clicked() {
                    act = Some(Action::ForgetKey(which));
                }
            }
            None => {
                let mut s = ui.data_mut(|d| d.get_temp::<String>(id)).unwrap_or_default();
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("save").clicked() && !s.trim().is_empty() {
                        act = Some(Action::SaveKey(which, s.trim().to_string()));
                        s.clear();
                    }
                    ui.add(egui::TextEdit::singleline(&mut s).password(true).desired_width(ui.available_width()));
                });
                ui.data_mut(|d| d.insert_temp(id, s));
            }
        }
    });
    act
}

// ------------------------------------------------------------ the app side

/// Working-space RGBA -> linear Rec.709, the space `genai::image` encodes
/// from.
/// The text on `node`'s prompt port: a String node wired in, through Dots.
/// Bring every GenAI node in `g` written before the input bar to this
/// shape (`Pipeline::normalize`), moving its wires with it: the old fixed
/// inputs were image 0, matte 1, prompt 2, second picture 3. The prompt
/// input is gone — the text of a Prompt node wired there is copied into
/// the pipeline's Prompt steps that were reading it (or, on a one-model
/// node, its typed prompt), and the wire dropped. The second picture's
/// wire moves to the image input it became. Returns how many nodes moved.
pub fn migrate_inputs(g: &mut crate::editor::EditorGraph) -> usize {
    let ids: Vec<u64> = g
        .nodes
        .iter()
        .filter(|(_, n)| matches!(&n.kind, NodeKind::GenAi(p) if p.pipeline.ins.is_empty()))
        .map(|(id, _)| *id)
        .collect();
    for &id in &ids {
        let text = wired_prompt(g, id);
        let second = g.input_of(id, 3);
        let Some(p) = g.node_mut(id).and_then(|n| params_mut(&mut n.kind)) else { continue };
        let one_model = p.model.is_some();
        // Which steps read the old port, before they stop saying so.
        let readers: Vec<usize> = p
            .pipeline
            .steps
            .iter()
            .enumerate()
            .filter(|(_, s)| matches!(s.op, Op::PromptIn))
            .map(|(i, _)| i)
            .collect();
        let legacy = p.pipeline.normalize().unwrap_or_default();
        if let Some(t) = &text {
            for (i, s) in p.pipeline.steps.iter_mut().enumerate() {
                // A one-model node read the wire IN PLACE of its typed
                // prompt (the run swapped them).
                if readers.contains(&i) || one_model {
                    if let Op::Prompt { text } = &mut s.op {
                        *text = t.clone();
                    }
                }
            }
        }
        let to = match (legacy.second, second) {
            (Some(k), _) => Some(k),
            // Wired but never read: keep the wire, on an input of its own.
            (None, Some(_)) => Some(p.pipeline.add_input(genai::InKind::Image)),
            (None, None) => None,
        };
        g.edges.retain(|(d, i, _)| !(*d == id && *i == 2));
        match to {
            Some(k) => {
                for e in g.edges.iter_mut().filter(|(d, i, _)| *d == id && *i == 3) {
                    e.1 = k;
                }
            }
            None => g.edges.retain(|(d, i, _)| !(*d == id && *i == 3)),
        }
        g.hidden_wires.retain(|(d, i)| !(*d == id && *i >= 2));
        g.edge_out.remove(&(id, 2));
        if let Some(o) = g.edge_out.remove(&(id, 3)) {
            if let Some(k) = to {
                g.edge_out.insert((id, k), o);
            }
        }
    }
    ids.len()
}

/// The label of the retime a video take's wrong frame rate is fixed with
/// (`conform_node`): how it is found again.
pub const CONFORM: &str = "conform fps";

/// The conform retime below GenAI node `node`, if it has one: a Speed (or
/// the Rifetime it was switched to) reading the node, wearing [`CONFORM`].
pub fn conform_of(g: &crate::editor::EditorGraph, node: u64) -> Option<u64> {
    g.nodes
        .iter()
        .find(|(id, n)| {
            n.ui_label == CONFORM
                && matches!(n.kind, NodeKind::Speed(_) | NodeKind::Rifetime(_))
                && g.input_of(**id, 0) == Some(node)
        })
        .map(|(id, _)| *id)
}

/// A model handed back a clip at its own frame rate: `rate` take frames
/// for every comp frame (30 fps in a 24 fps comp = 1.25). Left alone it
/// plays long and drifts off the plate, so it is fixed IN THE GRAPH, where
/// it can be seen and changed: a Speed node below the GenAI node, anchored
/// on the frame the take starts at, everything that read the node now
/// reading it. One already there is updated, never doubled; at a rate of 1
/// it is set to do nothing. Returns the retime, if there is one.
pub fn conform_node(g: &mut crate::editor::EditorGraph, node: u64, rate: f32, tick: i64) -> Option<u64> {
    let have = conform_of(g, node);
    if let Some(c) = have {
        match g.node_mut(c).map(|n| &mut n.kind) {
            Some(NodeKind::Speed(p)) => (p.speed, p.anchor) = (rate, tick as f32),
            Some(NodeKind::Rifetime(p)) => p.speed = rate,
            _ => {}
        }
        return have;
    }
    if (rate - 1.0).abs() < 0.005 {
        return None;
    }
    let at = g.node(node)?.pos + egui::vec2(0.0, 120.0);
    let kind = NodeKind::Speed(engine::graph::SpeedParams { speed: rate, anchor: tick as f32, ..Default::default() });
    let id = g.add(kind, at);
    if let Some(n) = g.node_mut(id) {
        n.ui_label = CONFORM.into();
    }
    for e in g.edges.iter_mut().filter(|e| e.2 == node) {
        e.2 = id;
    }
    g.edges.push((id, 0, node));
    // What was on screen stays on screen, conformed.
    for v in [&mut g.view, &mut g.view_b] {
        if *v == Some(node) {
            *v = Some(id);
        }
    }
    Some(id)
}

/// Remove input `k` of GenAI node `node` (its Input step goes with it),
/// moving the wires of the inputs after it down one. Refused for the
/// last image (`Pipeline::remove_input`).
pub fn remove_input(g: &mut crate::editor::EditorGraph, node: u64, k: usize) -> bool {
    let Some(p) = g.node_mut(node).and_then(|n| params_mut(&mut n.kind)) else { return false };
    if !p.pipeline.remove_input(k) {
        return false;
    }
    g.edges.retain(|(d, i, _)| !(*d == node && *i == k));
    for e in g.edges.iter_mut().filter(|(d, i, _)| *d == node && *i > k) {
        e.1 -= 1;
    }
    let hidden: Vec<(u64, usize)> = g.hidden_wires.iter().copied().filter(|(d, _)| *d == node).collect();
    for (d, i) in hidden {
        g.hidden_wires.remove(&(d, i));
        if i > k {
            g.hidden_wires.insert((d, i - 1));
        }
    }
    let outs: Vec<((u64, usize), u32)> =
        g.edge_out.iter().filter(|((d, _), _)| *d == node).map(|(a, b)| (*a, *b)).collect();
    for ((d, i), o) in outs {
        g.edge_out.remove(&(d, i));
        if i > k {
            g.edge_out.insert((d, i - 1), o);
        } else if i < k {
            g.edge_out.insert((d, i), o);
        }
    }
    true
}

/// LEGACY: the text on a GenAI node's old prompt port (input 2), the
/// Prompt node wired there through any dots — what the setup migration
/// copies into the pipeline's Prompt steps.
pub(crate) fn wired_prompt(g: &crate::editor::EditorGraph, node: u64) -> Option<String> {
    let mut src = g.input_of(node, 2)?;
    for _ in 0..64 {
        match &g.node(src)?.kind {
            NodeKind::Prompt(p) => return Some(p.text.clone()),
            NodeKind::Dot { .. } => src = g.input_of(src, 0)?,
            _ => return None,
        }
    }
    None
}

/// A clip capture's frames, encoded to an mp4 for the run.
fn encode_clip(frames: Vec<(Vec<u8>, u32, u32)>, fps: f32) -> Result<Clip, String> {
    let Some((w, h)) = frames.first().map(|f| (f.1, f.2)) else {
        return Err("the input did not render".into());
    };
    if frames.iter().any(|f| (f.1, f.2) != (w, h)) {
        return Err("the input changed size mid-clip".into());
    }
    let n = frames.len() as u32;
    #[cfg(feature = "movie")]
    {
        let path = std::env::temp_dir().join(format!("wobble-genai-clip-{}.mp4", std::process::id()));
        let px: Vec<Vec<u8>> = frames.into_iter().map(|f| f.0).collect();
        // Keyed on the frames: the encoder never writes the same file
        // twice, and a key on its bytes re-billed every re-capture.
        let key = genai::run::frames_key(&px, w, h, fps);
        let r = engine::movie::encode_mp4(&path, &px, w, h, fps)
            .map_err(|e| format!("encoding the clip: {e:#}"))
            .and_then(|_| std::fs::read(&path).map_err(|e| format!("reading the clip back: {e}")));
        let _ = std::fs::remove_file(&path);
        r.map(|bytes| Clip { bytes, w, h, frames: n, fps, key })
    }
    #[cfg(not(feature = "movie"))]
    {
        let _ = (n, fps);
        Err(NO_CLIP.into())
    }
}

fn to_rec709(rgba: &mut [f32], working: engine::color::Colorspace) {
    let t = engine::color::Transform::new(working, engine::color::Colorspace::LINEAR_REC709);
    if t.is_identity() {
        return;
    }
    for px in rgba.chunks_exact_mut(4) {
        let c = t.apply([px[0], px[1], px[2]]);
        px[..3].copy_from_slice(&c);
    }
}

impl Gfx {
    pub(crate) fn genai_view(&self, node: u64) -> View {
        self.genai_view_of(node, None)
    }

    /// The run a panel is about: `node`'s, and for a step's panel
    /// (`step` = its index) that step's own. The one being prepared
    /// first, then one going, then the last that ended.
    fn genai_run_for(&self, node: u64, step: Option<usize>) -> Option<&Run> {
        let g = &self.jobs.genai;
        let fits = |r: &&Run| r.node == node && step.is_none_or(|s| r.to_step == Some(s) || r.group == Some(s));
        g.run
            .as_ref()
            .filter(|r| r.active())
            .filter(fits)
            .or_else(|| g.background.iter().rev().filter(|r| r.active()).find(fits))
            .or_else(|| g.run.as_ref().filter(fits))
            .or_else(|| g.background.iter().rev().find(fits))
            // A step with no run of its own still sees one being PREPARED
            // on its node (it has to wait for that).
            .or_else(|| g.run.as_ref().filter(|r| r.active() && r.node == node && step.is_some()))
    }

    /// Take that run out (to cancel or dismiss it).
    fn genai_take_run(&mut self, node: u64, step: Option<usize>, ended_only: bool) -> Option<Run> {
        let fits = |r: &Run| {
            r.node == node && step.is_none_or(|s| r.to_step == Some(s) || r.group == Some(s)) && !(ended_only && r.active())
        };
        let g = &mut self.jobs.genai;
        if g.run.as_ref().is_some_and(|r| fits(r) && (r.active() || ended_only)) {
            return g.run.take();
        }
        if let Some(k) = g.background.iter().rposition(|r| fits(r) && (r.active() || ended_only)) {
            return Some(g.background.remove(k));
        }
        if g.run.as_ref().is_some_and(fits) {
            return g.run.take();
        }
        g.background.iter().rposition(fits).map(|k| g.background.remove(k))
    }

    /// The local LTX's state, only when the pipeline has a local step
    /// (the checks touch the disk). Inside a dive the steps are the graph's
    /// own nodes, and the owner is not in it.
    fn genai_local_view(&self, node: u64) -> LocalView {
        let is_local = |op: &Op| {
            matches!(op, Op::Generate { model, .. }
                if catalog::get(model).is_some_and(|m| m.service == catalog::Service::Local))
        };
        let local = match self.egraph.node(node).map(|n| &n.kind) {
            Some(NodeKind::GenAi(p)) => p.pipeline.steps.iter().any(|s| is_local(&s.op)),
            _ => self.egraph.nodes.values().any(|n| matches!(&n.kind, NodeKind::GenAiStep(op) if is_local(op))),
        };
        if !local {
            return LocalView::default();
        }
        let j = &self.jobs.ltxhdr;
        LocalView {
            installed: genai::local::installed(&genai::local::install_dir()),
            weights: genai::local::weights_ready(&genai::local::models_dir()),
            install: j.install.as_ref().and_then(|i| match &i.result {
                None => Some(Ok(i.log.last().cloned().unwrap_or_default())),
                Some(Err(e)) => Some(Err(e.clone())),
                Some(Ok(())) => None,
            }),
            fetch: j.local_fetch.as_ref().and_then(|f| match &f.result {
                None => Some(Ok((f.log.last().cloned().unwrap_or_default(), f.progress.0, f.progress.1))),
                Some(Err(e)) => Some(Err(e.clone())),
                Some(Ok(())) => None,
            }),
        }
    }

    pub(crate) fn genai_view_of(&self, node: u64, step: Option<usize>) -> View {
        let cfg = &self.jobs.genai.cfg;
        let bill = match cfg.route {
            #[cfg(not(feature = "commerce"))]
            Route::Relay => Err("not available in this build".to_string()),
            #[cfg(feature = "commerce")]
            Route::Relay => match (&cfg.relay_token, &self.jobs.genai.account) {
                (None, _) => Err("no wobble account on this machine: add a relay token under keys…".to_string()),
                (Some(_), Account::Known(Ok((who, bal)))) => {
                    Ok(format!("wobble credits · {who} · {}", service::usd(*bal)))
                }
                (Some(_), Account::Known(Err(e))) => Err(format!("relay: {e}")),
                (Some(_), _) => Ok("wobble credits".to_string()),
            },
            Route::Own => match &cfg.fal_key {
                Some((k, _)) => Ok(format!("fal, your key {}", config::masked(k))),
                None => Err("no fal key on this machine: set FAL_KEY or add one under keys…".to_string()),
            },
        };
        let mine = self.genai_run_for(node, step);
        let state = match mine.map(|r| &r.phase) {
            None => ViewState::Idle,
            Some(Phase::Capturing { .. }) => ViewState::Capturing,
            Some(Phase::Quoting { .. }) => ViewState::Quoting,
            Some(Phase::Ready { plan, quote, .. }) => {
                let r = mine.unwrap();
                let stale = self.genai_runnable_to(node, r.to_step).is_none_or(|p| p.steps != r.pipeline.steps)
                    || (r.to_step.is_none()
                        && self.genai_params(node).is_none_or(|p| p.vary != r.vary));
                let billed = plan.billed(&r.pipeline).len()
                    + r.more.iter().map(|(p, plan, _)| plan.billed(p).len()).sum::<usize>();
                #[cfg_attr(feature = "commerce", allow(unused_mut))]
                let mut what: Vec<String> = plan.billed(&r.pipeline).iter().filter_map(|i| r.pipeline.steps.get(*i)).map(|s| s.op.name().to_string()).collect();
                // The confirm names every model the run will call.
                #[cfg(not(feature = "commerce"))]
                for (p, plan, _) in &r.more {
                    for name in plan.billed(p).iter().filter_map(|i| p.steps.get(*i)).map(|s| s.op.name().to_string()) {
                        if !what.contains(&name) {
                            what.push(name);
                        }
                    }
                }
                ViewState::Ready { quote: quote.clone(), billed, stale, what }
            }
            Some(Phase::Running { .. }) => ViewState::Running,
            Some(Phase::Failed(e)) => ViewState::Failed(e.clone()),
            Some(Phase::Done(s)) => ViewState::Done(s.clone()),
        };
        let take_missing = self
            .egraph
            .node(node)
            .and_then(|n| params(&n.kind))
            .and_then(|p| p.pipeline.picked())
            .is_some_and(|t| !t.path(&config::results_dir()).exists());
        View {
            route: cfg.route,
            bill,
            fal: cfg.fal_key.as_ref().map(|k| k.1),
            relay: cfg.relay_token.as_ref().map(|k| k.1),
            comfy_url: cfg.comfy_url.clone(),
            state,
            steps: mine.map(|r| r.steps.clone()).unwrap_or_default(),
            texts: mine.map(|r| r.texts.clone()).unwrap_or_default(),
            local: self.genai_local_view(node),
            // Only a run being PREPARED blocks another (the capture is
            // shared); paid ones go on beside it.
            busy_elsewhere: self.jobs.genai.run.as_ref().is_some_and(|r| r.node != node && r.active()),
            wired: self.genai_wired(&self.egraph, node),
            gallery: vec![],
            sheet: vec![],
            conform: conform_of(&self.egraph, node).and_then(|c| {
                let fps = self.loaded.get(&node).and_then(|l| l.movie_fps)? as f32;
                ((fps - self.fps).abs() > 0.01)
                    .then(|| (fps, matches!(self.egraph.node(c).map(|n| &n.kind), Some(NodeKind::Rifetime(_)))))
            }),
            elapsed: mine.map(|r| r.since.iter().map(|(i, t)| (*i, t.elapsed().as_secs_f32())).collect()).unwrap_or_default(),
            run_secs: mine.map_or(0.0, |r| r.t0.elapsed().as_secs_f32()),
            to_step: mine.and_then(|r| r.to_step),
            step_ids: vec![],
            take_missing,
            fps: self.fps,
        }
    }

    pub(crate) fn genai_action(&mut self, node: u64, a: Action) {
        match a {
            Action::Prepare => self.genai_prepare(node, None),
            Action::PrepareStep(i) => self.genai_prepare(node, Some(i)),
            Action::PrepareGroup(g) => self.genai_prepare_group(node, g),
            // Handled by the caller, which has the dive's graph open.
            Action::ViewStep(_) => {}
            Action::RemoveInput(k) => {
                if remove_input(&mut self.egraph, node, k) {
                    self.playback_dirty = true;
                }
            }
            Action::Confirm => self.genai_confirm(node),
            Action::Cancel | Action::CancelStep(_) => {
                let step = match a {
                    Action::CancelStep(i) => Some(i),
                    _ => None,
                };
                if let Some(r) = self.genai_take_run(node, step, false).filter(|r| r.active()) {
                    if let Phase::Running { job } = &r.phase {
                        job.cancel();
                    }
                    if matches!(r.phase, Phase::Capturing { .. }) {
                        // The capture is a one-frame bake: drop it.
                        self.graph_bake = None;
                        self.jobs.genai.captured.clear();
                    }
                    // A running job's thread sees the cancel and cancels
                    // the remote request; nobody is listening for its end.
                }
            }
            Action::Dismiss | Action::DismissStep(_) => {
                let step = match a {
                    Action::DismissStep(i) => Some(i),
                    _ => None,
                };
                let _ = self.genai_take_run(node, step, true);
            }
            Action::Show => {
                self.genai_show(node);
                self.genai_conform(node);
            }
            Action::PickMade(k) => {
                if let Some(p) = self.genai_params_anywhere(node) {
                    p.pipeline.pick_made(k);
                    self.playback_dirty = true;
                }
            }
            Action::MadeToLoad(k) => {
                let made = self.genai_params(node).and_then(|p| p.pipeline.made.get(k)).map(|m| m.path(&config::results_dir()));
                if let Some(path) = made {
                    // Staggered by how many Loads of this node's results
                    // are already out.
                    let dir = config::results_dir();
                    let out = self
                        .egraph
                        .nodes
                        .values()
                        .filter(|n| matches!(&n.kind, NodeKind::Read { path, .. } if std::path::Path::new(path).starts_with(&dir)))
                        .count();
                    self.genai_file_to_load(node, &path, out);
                }
            }
            Action::ConformRife => {
                if let Some(c) = conform_of(&self.egraph, node) {
                    let rate = match self.egraph.node(c).map(|n| &n.kind) {
                        Some(NodeKind::Speed(p)) => Some(p.speed),
                        _ => None,
                    };
                    if let Some(rate) = rate {
                        let slot = self.next_read_slot;
                        self.next_read_slot += 1;
                        if let Some(n) = self.egraph.node_mut(c) {
                            n.kind = NodeKind::Rifetime(engine::graph::RifetimeParams {
                                speed: rate,
                                ..engine::graph::RifetimeParams::new(slot)
                            });
                        }
                        self.selected = vec![c];
                        self.playback_dirty = true;
                    }
                }
            }
            Action::TakeToLoad { take, wire } => self.genai_take_to_load(node, take, wire),
            Action::SetRoute(route) => {
                let _ = config::update(|f| f.route = route);
                self.genai_reload_config();
            }
            Action::SaveKey(k, v) => {
                let r = config::update(|f| match k {
                    Key::Fal => f.fal_key = Some(v),
                    Key::Relay => f.relay_token = Some(v),
                });
                if let Err(e) = r {
                    self.render_status = Some(format!("could not save the key: {e:#}"));
                }
                self.genai_reload_config();
            }
            Action::ForgetKey(k) => {
                let _ = config::update(|f| match k {
                    Key::Fal => f.fal_key = None,
                    Key::Relay => f.relay_token = None,
                });
                self.genai_reload_config();
            }
            Action::SaveComfy(url) => {
                let url = url.trim().to_string();
                let _ = config::update(|f| f.comfy_url = (!url.is_empty()).then_some(url));
                self.genai_reload_config();
            }
            Action::Refresh => self.jobs.genai.account = Account::Unknown,
            Action::LocalInstall => self.ltxhdr_install(),
            Action::LocalFetch => self.genai_local_fetch(),
        }
    }

    fn genai_reload_config(&mut self) {
        self.jobs.genai.cfg = Config::load();
        self.jobs.genai.account = Account::Unknown;
    }

    /// A run that ended before it began, for the panel that asked: mid-run
    /// (the run already exists) it stays that run's, so a step's panel
    /// still finds it.
    fn genai_fail(&mut self, node: u64, pipeline: Pipeline, msg: impl Into<String>) {
        let (to, group) =
            self.jobs.genai.run.as_ref().filter(|r| r.node == node).map_or((None, None), |r| (r.to_step, r.group));
        self.genai_fail_at(node, pipeline, to, group, msg);
    }

    /// `genai_fail` for a run being started: it is step `to`'s (or group
    /// `group`'s), or the step's panel never shows why its click did
    /// nothing.
    fn genai_fail_at(&mut self, node: u64, pipeline: Pipeline, to: Option<usize>, group: Option<usize>, msg: impl Into<String>) {
        self.jobs.genai.run = Some(Run {
            node,
            pipeline,
            tick: self.timeline_pos as i64,
            phase: Phase::Failed(msg.into()),
            steps: BTreeMap::new(),
            vary: Default::default(),
            more: vec![],
            ports: vec![],
            ticks: vec![],
            frames: vec![],
            lead: None,
            texts: BTreeMap::new(),
            to_step: to,
            keys: vec![],
            used: vec![],
            t0: web_time::Instant::now(),
            since: BTreeMap::new(),
            group,
            rest: vec![],
            keys_more: vec![],
        });
    }

    fn genai_prepare(&mut self, node: u64, to: Option<usize>) {
        self.genai_prepare_many(node, to, None, vec![]);
    }

    /// Every model of prompt group `g` (the group node's step index), as
    /// ONE run: one capture, one price, one pay & run. Each model is run
    /// as a step of its own would be (Output reading it in the run's
    /// copy), and each lands in its own gallery.
    fn genai_prepare_group(&mut self, node: u64, g: usize) {
        let Some(base) = self.genai_runnable(node) else {
            self.render_status = Some("this node has no pipeline to run".into());
            return;
        };
        let models: Vec<usize> = base
            .group_models(g)
            .into_iter()
            .filter(|&m| base.steps[m].op.output().is_some_and(|p| p != genai::Pipe::Text))
            .collect();
        let Some((&first, rest)) = models.split_first() else {
            return self.genai_fail_at(node, base, None, Some(g), "the group has no model in it: drag model nodes onto its backdrop");
        };
        let rest: Vec<Pipeline> = rest.iter().filter_map(|&m| self.genai_runnable_to(node, Some(m))).collect();
        self.genai_prepare_many(node, Some(first), Some(g), rest);
    }

    /// `rest`: more pipelines to run in the same go (a prompt group's
    /// other models), captured, priced and paid together with the first.
    fn genai_prepare_many(&mut self, node: u64, to: Option<usize>, group: Option<usize>, rest: Vec<Pipeline>) {
        // A run that is paid and going leaves the front (as `genai_poll`
        // does), so this one can be prepared beside it.
        if self.jobs.genai.run.as_ref().is_some_and(|r| matches!(r.phase, Phase::Running { .. })) {
            let r = self.jobs.genai.run.take().unwrap();
            self.jobs.genai.background.push(r);
        }
        // A price that is waiting to be paid has sent nothing: asking
        // again (the network changed under it) replaces it.
        if self.jobs.genai.run.as_ref().is_some_and(|r| r.node == node && matches!(r.phase, Phase::Ready { .. })) {
            self.jobs.genai.run = None;
        }
        // One run is PREPARED at a time; and the same one is not started
        // twice while it is going.
        if self.jobs.genai.run.as_ref().is_some_and(|r| r.active())
            || self.jobs.genai.background.iter().any(|r| r.active() && r.node == node && r.to_step == to)
        {
            return;
        }
        // Its last ended run makes way.
        self.jobs.genai.background.retain(|r| r.active() || !(r.node == node && r.to_step == to));
        let Some(pl) = self.genai_runnable_to(node, to) else {
            match self.genai_runnable(node) {
                Some(base) => {
                    let msg = if base.output().is_none() {
                        "the pipeline has no Output step"
                    } else {
                        "this step makes nothing an Output can take, so it cannot run on its own"
                    };
                    return self.genai_fail_at(node, base, to, group, msg);
                }
                None => {
                    self.render_status = Some("this node has no pipeline to run".into());
                    return;
                }
            }
        };
        // Everything that can be said without rendering or sending, first.
        let Some(out) = pl.output() else {
            return self.genai_fail_at(node, pl, to, group, "the pipeline has no Output step");
        };
        if let Err(e) = pl.plan(out) {
            return self.genai_fail_at(node, pl, to, group, e);
        }
        let video_step = pl.plan(out).unwrap().into_iter().any(|i| {
            matches!(&pl.steps[i].op, Op::Generate { model, .. }
                if catalog::get(model).is_some_and(|m| m.task.is_video()))
        });
        if video_step && !video_ok() {
            return self.genai_fail_at(node, pl, to, group, NO_VIDEO);
        }
        if pl.plan(out).unwrap().iter().any(|&i| pl.steps[i].op.is_remote()) {
            if let Err(e) = self.jobs.genai.cfg.can_bill() {
                return self.genai_fail_at(node, pl, to, group, e);
            }
        }
        // What has to be rendered, over every pipeline of the run (a
        // group's models read the same inputs: each is captured once).
        let mut todo = vec![];
        let mut used: Vec<(usize, String)> = vec![];
        let mut refused: Option<String> = None;
        'all: for one in std::iter::once(&pl).chain(rest.iter()) {
            if let Some(Err(e)) = one.output().map(|o| one.plan(o)) {
                refused = Some(e);
                break;
            }
            let reads = one.reads();
            if (reads.iter().any(|r| r.1) || one.shapes().iter().any(|r| r.1)) && !clip_ok() {
                refused = Some(NO_CLIP.into());
                break;
            }
            for (input, clip) in reads {
                let matte = one.in_kind(input) == genai::InKind::Matte;
                if self.egraph.input_of(node, input).is_none() {
                    let what = if matte { "matte" } else { "image" };
                    refused = Some(format!("the pipeline reads the node's {what} input {}: wire one in", input + 1));
                    break 'all;
                }
                let port = capture_port(input, matte, clip);
                if !todo.contains(&port) {
                    todo.push(port);
                }
            }
            // Mattes and comp nodes inside: rendered from stand-ins, by step.
            for (step, clip) in one.shapes() {
                // A comp node below a model works on that model's last
                // result: it must have one (run the model first).
                let above = one.models_above(step);
                if above.len() > 1 {
                    refused = Some("a comp node inside can work on one model's result at a time, for now".into());
                    break 'all;
                }
                if let Some(&a) = above.first() {
                    let name = one.steps[a].op.name();
                    match self.genai_step_result(node, a, &one.steps[a].op) {
                        Some((key, _)) => {
                            if !used.iter().any(|u| u.0 == a) {
                                used.push((a, key));
                            }
                        }
                        None => {
                            let what = one.steps[step].op.name();
                            refused = Some(if matches!(one.steps[a].op, Op::Result { .. }) {
                                format!("{what} works on a Result node whose file is not on this machine")
                            } else {
                                format!(
                                    "{what} works on {name}'s result, and it has none yet: run {name} first, from its own node inside"
                                )
                            });
                            break 'all;
                        }
                    }
                }
                let matte = if step_is_matte(&one.steps, step) { MATTE } else { 0 };
                let port = (step & 0xff) | SHAPE | matte | if clip { CLIP } else { 0 };
                if !todo.contains(&port) {
                    todo.push(port);
                }
            }
        }
        if let Some(e) = refused {
            return self.genai_fail_at(node, pl, to, group, e);
        }
        if !todo.is_empty() {
            if let Some(up) = self.genai_unrun_upstream(node) {
                return self.genai_fail_at(node, pl, to, group, format!("{up} upstream has no take yet: run it first"));
            }
        }
        if !todo.is_empty() && self.graph_bake.is_some() {
            return self.genai_fail_at(node, pl, to, group, "a bake is running: wait for it, then run");
        }
        let Some(comp) = self.comp.output_size() else {
            return self.genai_fail_at(node, pl, to, group, "nothing is rendering yet");
        };
        let vary = self.egraph.node(node).and_then(|n| params(&n.kind)).map(|p| p.vary.clone()).unwrap_or_default();
        // One step, once: a fan-out or a batch is the whole pipeline's.
        let vary = if to.is_some() { Default::default() } else { vary };
        // A batch over frames captures the inputs at each; with nothing to
        // capture a frame changes nothing, so the list is not walked.
        let mut ticks = match vary.ticks() {
            Ok(t) if !todo.is_empty() => t,
            Ok(_) => vec![],
            Err(e) => return self.genai_fail_at(node, pl, to, group, format!("frames: {e}")),
        };
        let runs = vary.count(&pl) * ticks.len().max(1);
        if runs > genai::vary::MAX_RUNS {
            return self.genai_fail_at(
                node,
                pl,
                to,
                group,
                format!("{runs} runs in one go is more than {}: shorten a list", genai::vary::MAX_RUNS),
            );
        }
        let tick = if ticks.is_empty() { self.timeline_pos as i64 } else { ticks.remove(0) };
        let ports = todo.clone();
        self.jobs.genai.captured.clear();
        self.jobs.genai.clip_frames.clear();
        self.jobs.genai.run = Some(Run {
            node,
            pipeline: pl,
            tick,
            phase: Phase::Capturing { inputs: Inputs { comp, tick, ..Default::default() }, todo },
            steps: BTreeMap::new(),
            vary,
            more: vec![],
            ports,
            ticks,
            frames: vec![],
            lead: None,
            texts: BTreeMap::new(),
            to_step: to,
            keys: vec![],
            used,
            t0: web_time::Instant::now(),
            since: BTreeMap::new(),
            group,
            rest,
            keys_more: vec![],
        });
        self.genai_capture_next();
    }

    /// Render the next input the run needs, or move on to the plan.
    fn genai_capture_next(&mut self) {
        let Some(r) = &self.jobs.genai.run else { return };
        let Phase::Capturing { todo, .. } = &r.phase else { return };
        let (node, tick, next, pl) = (r.node, r.tick, todo.first().copied(), r.pipeline.clone());
        match next {
            Some(port) => {
                // A comp node below a model: the node's reader must hold
                // that model's result before the chain is rendered. Point
                // it there and come back when the rig has taken it in.
                if port & SHAPE != 0 {
                    if let Some(&a) = pl.models_above(input_of_port(port)).first() {
                        let path = self
                            .genai_step_result(node, a, &pl.steps[a].op)
                            .map(|(_, p)| p.to_string_lossy().into_owned());
                        let Some(path) = path else {
                            return self.genai_fail(node, pl, "a model's result went missing mid-run");
                        };
                        if self.loaded.get(&node).map(|l| l.path.as_str()) != Some(path.as_str()) {
                            // A video result plays from where it was made.
                            match self.genai_step_tick(node, a, &pl.steps[a].op).filter(|_| genai::pipeline::is_video_file(&path)) {
                                Some(t) => self.jobs.genai.shown.insert(node, t),
                                None => self.jobs.genai.shown.remove(&node),
                            };
                            self.load_read(node, &path);
                            self.jobs.genai.pending_load = true;
                            self.jobs.genai.reader_moved = Some(node);
                            return;
                        }
                    }
                }
                let input = if port & SHAPE != 0 {
                    self.shape_stand_in(node, &pl, input_of_port(port))
                } else {
                    self.egraph.input_of(node, input_of_port(port))
                };
                let Some(input) = input else {
                    return self.genai_fail(node, pl, "an input was unwired mid-run");
                };
                let frames = if port & CLIP != 0 { self.genai_clip_frames(&pl) } else { 1 };
                if let Err(e) = self.start_capture(node, input, port, tick, frames) {
                    self.genai_fail(node, pl, e);
                }
            }
            None => self.genai_next_frame(),
        }
    }

    /// Where step `i` of `node`'s pipeline last left its result, if it is
    /// still on disk and still that step (`name`): (cache key, file).
    fn genai_step_result(&self, node: u64, i: usize, op: &Op) -> Option<(String, std::path::PathBuf)> {
        // A popped-out result is its own file.
        if let Op::Result { key, file, .. } = op {
            let path = config::results_dir().join(key).join(file);
            return path.exists().then(|| (key.clone(), path));
        }
        let name = op.name();
        let m = self.genai_made_of(node, i).filter(|m| m.name == name)?;
        let path = m.path(&config::results_dir());
        path.exists().then(|| (m.key.clone(), path))
    }

    /// "Pop out" inside the open pipeline of `owner`: result `k` of its
    /// gallery becomes a Result node in the dive, beside node `by` (the
    /// model or group whose panel asked). False when it could not be made.
    pub(crate) fn genai_pop_out(&mut self, owner: u64, by: u64, k: usize) -> bool {
        let made = self
            .dive
            .last()
            .and_then(|d| d.graph.node(owner))
            .and_then(|n| params(&n.kind))
            .and_then(|p| p.pipeline.made.get(k))
            .cloned();
        let Some(m) = made else { return false };
        if !m.path(&config::results_dir()).exists() {
            self.render_status = Some("that result's file is not on this machine".into());
            return true;
        }
        let pos = self.egraph.node(by).map(|n| n.pos).unwrap_or(egui::Pos2::ZERO);
        // Staggered by how many are already out.
        let out = self.egraph.nodes.values().filter(|n| matches!(n.kind, NodeKind::GenAiStep(Op::Result { .. }))).count();
        let at = pos + egui::vec2(190.0 + 150.0 * (out % 4) as f32, 110.0 * (out / 4) as f32);
        let id = self.egraph.add(NodeKind::GenAiStep(Op::Result { key: m.key, file: m.file, tick: m.tick }), at);
        self.selected = vec![id];
        self.playback_dirty = true;
        true
    }

    /// Where step `i`'s VIDEO result plays from: the tick it was made at.
    fn genai_step_tick(&self, node: u64, i: usize, op: &Op) -> Option<i64> {
        match op {
            Op::Result { tick, .. } => Some(*tick),
            _ => self.genai_made_of(node, i).map(|m| m.tick),
        }
    }

    /// The result of step `i` of `node`'s pipeline that is PICKED in its
    /// gallery (`Pipeline::made`, kept with the node): what viewing the
    /// step shows and what a comp node below it works on.
    fn genai_made_of(&self, node: u64, i: usize) -> Option<&genai::Made> {
        let p = self.genai_params(node)?;
        // Inside its open pipeline the steps are the dive's, live; the
        // gallery is still the node's, matched by index and name.
        let all: Vec<&genai::Made> = p.pipeline.made.iter().filter(|m| m.step == i).collect();
        all.iter().copied().find(|m| m.picked).or_else(|| all.last().copied())
    }

    /// Put step `step`'s Spline in the comp as a stand-in node the capture
    /// bake can render, at the pipeline node's format. In `undo_last` too,
    /// so its few frames in the graph are not an undo step. Returns its
    /// id; `genai_drop_stand_ins` takes it out again.
    fn shape_stand_in(&mut self, node: u64, pl: &Pipeline, step: usize) -> Option<u64> {
        if !matches!(pl.steps.get(step)?.op, Op::Shape { .. } | Op::Comp { .. }) {
            return None;
        }
        let fmt = self.node_resolution_full(node, &mut std::collections::HashSet::new());
        let id = stand_in(&mut self.egraph, node, &pl.steps, step, fmt)?;
        for (k, n) in self.egraph.nodes.range(SHAPE_IDS..) {
            self.undo_last.nodes.insert(*k, n.clone());
        }
        let edges: Vec<_> = self.egraph.edges.iter().filter(|e| e.0 >= SHAPE_IDS).copied().collect();
        self.undo_last.edges.retain(|e| e.0 < SHAPE_IDS);
        self.undo_last.edges.extend(edges);
        Some(id)
    }

    /// Take every Shape stand-in back out of the comp.
    pub(crate) fn genai_drop_stand_ins(&mut self) {
        if self.egraph.nodes.keys().next_back().is_some_and(|id| *id >= SHAPE_IDS) {
            self.egraph.nodes.retain(|id, _| *id < SHAPE_IDS);
            self.egraph.edges.retain(|e| e.0 < SHAPE_IDS);
            self.undo_last.nodes.retain(|id, _| *id < SHAPE_IDS);
            self.undo_last.edges.retain(|e| e.0 < SHAPE_IDS);
        }
    }

    /// One frame's inputs are in: capture the next frame of a batch, or
    /// move on to the plan.
    fn genai_next_frame(&mut self) {
        let Some(r) = self.jobs.genai.run.as_mut() else { return };
        if r.ticks.is_empty() {
            return self.genai_plan();
        }
        let Phase::Capturing { inputs, todo } = &mut r.phase else { return };
        let next = r.ticks.remove(0);
        let fresh = Inputs { comp: inputs.comp, tick: next, ..Default::default() };
        r.frames.push(std::mem::replace(inputs, fresh));
        *todo = r.ports.clone();
        r.tick = next;
        self.genai_capture_next();
    }

    /// How many frames a run's clips are: its length at the comp's rate.
    fn genai_clip_frames(&self, pl: &Pipeline) -> u64 {
        ((pl.clip_seconds() * self.fps.max(1.0)).round() as u64).max(1)
    }

    /// A bake of `input` over `frames` ticks from `tick`, whose pixels land
    /// in `genai.captured` (one frame) or `genai.clip_frames` (a clip)
    /// instead of a file (`BakeSink::Capture`).
    fn start_capture(&mut self, node: u64, input: u64, port: usize, tick: i64, frames: u64) -> Result<(), String> {
        // At the input's OWN size, not the viewer's: a plate cropped or
        // reformatted on the way in is sent that size.
        self.comp.output_size().ok_or("nothing is rendering yet")?;
        let (w, h) = self.bake_format(input).ok_or("nothing is rendering yet")?;
        let key = self.subtree_key_at(input, (w, h)).ok_or("the input is not renderable yet")?;
        let tick = tick.max(0) as u64;
        let pb = self.playback.as_mut().ok_or("load a sequence first")?;
        self.playing = false;
        pb.player.seek(tick);
        let info = engine::decode::ImageInfo { width: w, height: h };
        let readback = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("genai-capture"),
            size: info.staging_bytes(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        self.load_errors.remove(&node);
        self.graph_bake = Some(crate::SubtreeBake {
            node,
            input,
            key,
            dir: std::env::temp_dir(),
            from: tick,
            len: tick + frames.max(1),
            next: tick,
            readback,
            info,
            sink: crate::BakeSink::Capture { port },
        });
        Ok(())
    }

    /// The bake loop finished a capture: encode what it left and go on.
    pub(crate) fn genai_capture_finished(&mut self, node: u64) {
        self.genai_drop_stand_ins();
        let working = self.egraph.working;
        let got = std::mem::take(&mut self.jobs.genai.captured);
        let Some(r) = self.jobs.genai.run.as_mut().filter(|r| r.node == node) else { return };
        let Phase::Capturing { inputs, todo } = &mut r.phase else { return };
        let Some(port) = todo.first().copied() else { return };
        if port & CLIP != 0 {
            let frames: Vec<(Vec<u8>, u32, u32)> = std::mem::take(&mut self.jobs.genai.clip_frames)
                .into_iter()
                .filter(|c| c.0 == node && c.1 == port)
                .map(|c| (c.2, c.3, c.4))
                .collect();
            match encode_clip(frames, self.fps) {
                Ok(clip) => {
                    if port & SHAPE != 0 {
                        inputs.shape_clips.insert(input_of_port(port), clip);
                    } else {
                        inputs.clips.insert(input_of_port(port), clip);
                    }
                    todo.remove(0);
                    self.genai_capture_next();
                }
                Err(e) => r.phase = Phase::Failed(e),
            }
            return;
        }
        let Some((_, _, mut px, w, h)) = got.into_iter().find(|c| c.0 == node && c.1 == port) else {
            r.phase = Phase::Failed("the input did not render".into());
            return;
        };
        let png = if port & MATTE == 0 {
            to_rec709(&mut px, working);
            // An upscaler's reference goes up whole (to a point): shrunk,
            // it would hand back the plate it started with.
            let cap = r.pipeline.reference_mp(REF_MP);
            let (small, sw, sh) = genai::image::shrink_rgba(&px, w, h, cap);
            genai::image::png_srgb_rgb(&small, sw, sh).map(|b| Png { bytes: b, w: sw, h: sh })
        } else {
            // Coverage rides every channel of a matte; take red.
            let cov: Vec<f32> = px.chunks_exact(4).map(|p| p[0]).collect();
            let (small, sw, sh) = genai::image::shrink_mono(&cov, w, h, REF_MP);
            genai::image::png_matte(&small, sw, sh).map(|b| Png { bytes: b, w: sw, h: sh })
        };
        match png {
            Ok(png) => {
                if port & SHAPE != 0 {
                    inputs.shapes.insert(input_of_port(port), png);
                } else {
                    inputs.pics.insert(input_of_port(port), png);
                }
                todo.remove(0);
                self.genai_capture_next();
            }
            Err(e) => r.phase = Phase::Failed(format!("encoding the input: {e:#}")),
        }
    }

    /// Key the steps, find the cache, and either ask the price or — with
    /// nothing billed — run straight away.
    fn genai_plan(&mut self) {
        let Some(r) = self.jobs.genai.run.as_mut() else { return };
        let Phase::Capturing { inputs, .. } = std::mem::replace(&mut r.phase, Phase::Failed(String::new())) else {
            return;
        };
        let dir = config::results_dir();
        // A batch over frames: the first frame's inputs are the run's own
        // (the quote and the staleness check read them), the rest ride
        // with their variants.
        let mut frames = std::mem::take(&mut r.frames);
        frames.push(inputs);
        let inputs = frames.remove(0);
        // A prompt group's run is its models, one pipeline each; any
        // other is the pipeline and its fan-out.
        let pipes = if r.rest.is_empty() {
            r.vary.expand(&r.pipeline)
        } else {
            std::iter::once(r.pipeline.clone()).chain(r.rest.iter().cloned()).collect()
        };
        r.lead = pipes.first().filter(|p| p.steps != r.pipeline.steps).cloned();
        let lead = r.lead.clone().unwrap_or_else(|| r.pipeline.clone());
        let plan = match run::plan(&lead, &inputs, &dir) {
            Ok(p) => p,
            Err(e) => {
                r.phase = Phase::Failed(e);
                return;
            }
        };
        r.keys = lead.steps.iter().zip(&plan.keys).map(|(s, k)| (s.op.name().to_string(), k.clone())).collect();
        // A comp node was rendered from a model's last result: that must
        // still be the result the model would make now, or what is sent
        // is a picture of something since changed.
        if let Some((a, _)) = r.used.iter().find(|(a, key)| plan.keys.get(*a) != Some(key)) {
            let name = lead.steps.get(*a).map(|s| s.op.name()).unwrap_or("a model");
            r.phase = Phase::Failed(format!("{name} changed since it was run: run it again first, from its own node inside"));
            return;
        }
        // The fan-out's other variants: the same inputs, planned the same
        // way. One that cannot be planned stops the lot before a quote.
        r.more.clear();
        for (fi, ins) in std::iter::once(&inputs).chain(frames.iter()).enumerate() {
            for (vi, v) in pipes.iter().enumerate() {
                if fi == 0 && vi == 0 {
                    // The lead, planned above.
                    continue;
                }
                match run::plan(v, ins, &dir) {
                    Ok(p) => r.more.push((v.clone(), p, (fi > 0).then(|| ins.clone()))),
                    Err(e) => {
                        r.phase = Phase::Failed(format!("run {}: {e}", fi * pipes.len() + vi + 1));
                        return;
                    }
                }
            }
        }
        r.keys_more = r
            .more
            .iter()
            .map(|(p, plan, _)| p.steps.iter().zip(&plan.keys).map(|(s, k)| (s.op.name().to_string(), k.clone())).collect())
            .collect();
        let mut all = vec![(lead.clone(), plan.clone())];
        all.extend(r.more.iter().map(|(p, plan, _)| (p.clone(), plan.clone())));
        if all.iter().all(|(p, plan)| plan.billed(p).is_empty()) {
            let mut variants = vec![run::Variant { pipeline: lead, plan, approved: vec![], inputs: None }];
            variants.extend(r.more.iter().cloned().map(|(pipeline, plan, inputs)| run::Variant {
                pipeline,
                plan,
                approved: vec![],
                inputs,
            }));
            let job = run::start_many(variants, inputs, run::Services::from_config(&self.jobs.genai.cfg), dir);
            r.phase = Phase::Running { job };
            return;
        }
        if !self.jobs.genai.quotes {
            // Nothing to ask the service: straight to the confirm.
            r.phase = Phase::Ready { plan, inputs, quote: Ok(Quote { items: vec![], balance_usd: None }) };
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let ins = inputs.clone();
        let cfg = self.jobs.genai.cfg.clone();
        let spawned = std::thread::Builder::new().name("genai-quote".into()).spawn(move || {
            let q = run::service_for(&cfg).and_then(|svc| {
                run::quote_many(&all, &ins, svc.as_ref(), &genai::http::Http::new()).map_err(|e| format!("{e:#}"))
            });
            let _ = tx.send(q);
        });
        r.phase = match spawned {
            Ok(_) => Phase::Quoting { plan, inputs, rx },
            Err(_) => Phase::Failed("running a pipeline needs the desktop app".into()),
        };
    }

    fn genai_confirm(&mut self, node: u64) {
        let to = self.jobs.genai.run.as_ref().filter(|r| r.node == node).and_then(|r| r.to_step);
        let current = self.genai_runnable_to(node, to).map(|p| p.steps);
        let vary_now = self.egraph.node(node).and_then(|n| params(&n.kind)).map(|p| p.vary.clone());
        let vary_now = if to.is_some() { Some(Default::default()) } else { vary_now };
        let Some(r) = self.jobs.genai.run.as_mut().filter(|r| r.node == node) else { return };
        if current.as_ref() != Some(&r.pipeline.steps) || vary_now.as_ref() != Some(&r.vary) {
            return; // stale: the panel says so and disables the button
        }
        let Phase::Ready { plan, inputs, quote } = std::mem::replace(&mut r.phase, Phase::Failed(String::new())) else {
            return;
        };
        // What was shown is what may be charged, per billed step.
        // The quote's items run variant by variant, billed step by billed
        // step (`run::quote_many`): cut it back apart the same way.
        let mut prices = quote.as_ref().ok().map(|q| q.items.iter());
        let mut approve = |p: &Pipeline, plan: &Plan| -> run::Approved {
            plan.billed(p)
                .into_iter()
                .filter_map(|i| {
                    let price = prices.as_mut()?.next()?.as_ref()?;
                    Some((i, price.usd + 1e-6))
                })
                .collect()
        };
        let mut variants = vec![];
        let lead = r.lead.clone().unwrap_or_else(|| r.pipeline.clone());
        let approved = approve(&lead, &plan);
        variants.push(run::Variant { pipeline: lead, plan, approved, inputs: None });
        for (p, plan, inputs) in r.more.clone() {
            let approved = approve(&p, &plan);
            variants.push(run::Variant { pipeline: p, plan, approved, inputs });
        }
        let job = run::start_many(
            variants,
            inputs,
            run::Services::from_config(&self.jobs.genai.cfg),
            config::results_dir(),
        );
        r.phase = Phase::Running { job };
    }

    /// Once a redraw: quotes landing, run progress, the account balance.
    pub(crate) fn genai_poll(&mut self) {
        // A capture that ended any other way (failed, cancelled, its bake
        // aborted) must not leave its stand-in in the comp.
        if !self.jobs.genai.run.as_ref().is_some_and(|r| matches!(r.phase, Phase::Capturing { .. })) {
            self.genai_drop_stand_ins();
            // And the node's reader goes back to its take (inside its
            // pipeline, `genai_dive_show` decides what it holds).
            if let Some(n) = self.jobs.genai.reader_moved.take() {
                if self.egraph.node(n).is_some() && self.dive.is_empty() {
                    self.genai_show(n);
                }
            }
        }
        // The relay balance, fetched once per config change.
        #[cfg(feature = "commerce")]
        if self.jobs.genai.cfg.route == Route::Relay && self.jobs.genai.cfg.relay_token.is_some() {
            match &self.jobs.genai.account {
                Account::Unknown => {
                    let (tx, rx) = std::sync::mpsc::channel();
                    let (base, tok) = (self.jobs.genai.cfg.relay_url.clone(), self.jobs.genai.cfg.relay_token.clone().unwrap().0);
                    let ok = std::thread::Builder::new()
                        .name("genai-account".into())
                        .spawn(move || {
                            let r = genai::relay::Relay::new(&base, tok)
                                .me(&genai::http::Http::new())
                                .map(|a| (a.account, a.balance_usd))
                                .map_err(|e| format!("{e:#}"));
                            let _ = tx.send(r);
                        })
                        .is_ok();
                    self.jobs.genai.account = if ok { Account::Fetching(rx) } else { Account::Known(Err("no network here".into())) };
                }
                Account::Fetching(rx) => {
                    if let Ok(r) = rx.try_recv() {
                        self.jobs.genai.account = Account::Known(r);
                    }
                }
                Account::Known(_) => {}
            }
        }
        // A capture waiting on the rig (`pending_load`): go on once it has
        // been rebuilt with the model's result in the node's reader.
        if self.jobs.genai.pending_load {
            let capturing = self.jobs.genai.run.as_ref().is_some_and(|r| matches!(r.phase, Phase::Capturing { .. }));
            if !capturing {
                self.jobs.genai.pending_load = false;
            } else if !self.playback_dirty {
                self.jobs.genai.pending_load = false;
                self.genai_capture_next();
                return;
            } else {
                return;
            }
        }
        // A run that is paid and going leaves the front, so another can be
        // prepared beside it.
        if self.jobs.genai.run.as_ref().is_some_and(|r| matches!(r.phase, Phase::Running { .. })) {
            let r = self.jobs.genai.run.take().unwrap();
            self.jobs.genai.background.push(r);
        }
        for mut r in std::mem::take(&mut self.jobs.genai.background) {
            if r.active() {
                self.genai_poll_running(&mut r);
            }
            // One that ended shows where a single run always has (the
            // front), when that is free.
            if !r.active() && self.jobs.genai.run.is_none() {
                self.jobs.genai.run = Some(r);
            } else {
                self.jobs.genai.background.push(r);
            }
        }
        // Ended runs nobody dismissed do not pile up.
        let ended = self.jobs.genai.background.iter().filter(|r| !r.active()).count();
        if ended > 8 {
            let mut drop = ended - 8;
            self.jobs.genai.background.retain(|r| {
                let go = !r.active() && drop > 0;
                drop -= usize::from(go);
                !go
            });
        }
        let Some(r) = self.jobs.genai.run.as_mut() else { return };
        let node = r.node;
        // A capture whose bake died (the input stopped rendering, the rig
        // was rebuilt) leaves no bake and nothing captured.
        if matches!(r.phase, Phase::Capturing { .. })
            && self.graph_bake.is_none()
            && self.jobs.genai.captured.is_empty()
            && self.jobs.genai.clip_frames.is_empty()
        {
            let why = self.load_errors.get(&node).cloned().unwrap_or_else(|| "the input did not render".into());
            r.phase = Phase::Failed(why);
            return;
        }
        if let Phase::Quoting { rx, .. } = &mut r.phase {
            if let Ok(q) = rx.try_recv() {
                let Phase::Quoting { plan, inputs, .. } = std::mem::replace(&mut r.phase, Phase::Failed(String::new())) else {
                    unreachable!()
                };
                r.phase = Phase::Ready { plan, inputs, quote: q };
            }
        }
    }

    /// One going run's events: its steps' states, its takes as they land,
    /// how it ended.
    fn genai_poll_running(&mut self, r: &mut Run) {
        let node = r.node;
        let mut landed = vec![];
        match &mut r.phase {
            Phase::Running { job } => {
                let mut end = None;
                while let Ok(ev) = job.rx.try_recv() {
                    match ev {
                        Event::Step(i, s) => {
                            // Timed from when it left the queue, not from
                            // every poll that says the same thing.
                            if r.steps.get(&i).map(std::mem::discriminant) != Some(std::mem::discriminant(&s)) {
                                r.since.insert(i, web_time::Instant::now());
                            }
                            r.steps.insert(i, s);
                        }
                        Event::Text(i, words) => {
                            r.texts.insert(i, words);
                        }
                        // One of a fan-out's takes: it lands now, the
                        // run goes on, and the next variant's steps start
                        // from a clean slate.
                        Event::Take(t) => {
                            // A step's or a group's run lands results in
                            // galleries, never takes.
                            if r.to_step.is_none() {
                                landed.push(t);
                            }
                            r.steps.clear();
                            r.since.clear();
                        }
                        Event::Done(t) => end = Some(Ok(t)),
                        Event::Failed(e) => end = Some(Err(e)),
                    }
                }
                match end {
                    Some(Ok(t)) => {
                        // What it cost, said either way: a charge, or
                        // that there was nothing new to pay for.
                        #[cfg(feature = "commerce")]
                        let spent = match t.usd {
                            Some(u) => format!(", {} charged", service::usd(u)),
                            None => ", free (nothing new to pay for)".to_string(),
                        };
                        #[cfg(not(feature = "commerce"))]
                        let spent = "";
                        let n = 1 + r.more.len();
                        // Where every step's result is now: what viewing
                        // a step inside shows.
                        // Merged: another run of this node may have
                        // ended meanwhile with other steps' keys.
                        let keys = self.jobs.genai.step_keys.entry(node).or_default();
                        if keys.len() < r.keys.len() {
                            keys.resize(r.keys.len(), Default::default());
                        }
                        for (k, new) in r.keys.iter().enumerate().filter(|(_, n)| !n.1.is_empty()) {
                            keys[k] = new.clone();
                        }
                        // And into each model step's gallery, kept with the
                        // node: every result it has made, this one picked.
                        let dir = config::results_dir();
                        let lead = r.lead.as_ref().unwrap_or(&r.pipeline);
                        let made: Vec<genai::Made> = std::iter::once(&r.keys)
                            .chain(r.keys_more.iter().filter(|_| r.to_step.is_some()))
                            .flat_map(|keys| keys.iter().enumerate())
                            .filter(|(k, n)| {
                                !n.1.is_empty() && matches!(lead.steps.get(*k).map(|s| &s.op), Some(Op::Generate { .. } | Op::Comfy { .. }))
                            })
                            .filter_map(|(k, (name, key))| {
                                let m = run::cached(&dir, key)?;
                                Some(genai::Made {
                                    step: k,
                                    name: name.clone(),
                                    key: key.clone(),
                                    file: m.file,
                                    tick: r.tick,
                                    when: hist::now(),
                                    usd: m.usd,
                                    picked: true,
                                })
                            })
                            .collect();
                        if let Some(p) = self.genai_params_anywhere(node) {
                            for m in made {
                                p.pipeline.record_made(m);
                            }
                        }
                        if r.group.is_some() {
                            r.phase = Phase::Done(format!("{n} models ran: their results are in the contact sheet"));
                        } else if r.to_step.is_some() {
                            // One step's run: its result to look at (and
                            // to feed onward, cached), never a take.
                            r.phase = Phase::Done(format!("step ran{spent}: view it to see the result"));
                        } else {
                            r.phase = Phase::Done(if n > 1 {
                                format!("{n} takes landed")
                            } else {
                                format!("take landed{spent}")
                            });
                            landed.push(t);
                        }
                    }
                    Some(Err(e)) => r.phase = Phase::Failed(e),
                    None => {}
                }
            }
            _ => {}
        }
        for t in landed {
            // An undo step, on purpose: one generation, one user action.
            // Running an unchanged pipeline again is a cache hit with the
            // same key: pick the take it already made, never a duplicate.
            // The node may be in a graph a dive parked (its run landed
            // while you were inside its pipeline): the take goes THERE, or it
            // would be written to whatever the dive's graph calls `node` and
            // lost on the way out.
            if let Some(p) = self.genai_params_anywhere(node) {
                let pl = &mut p.pipeline;
                match pl.takes.iter().position(|x| x.key == t.key && x.file == t.file) {
                    Some(k) => pl.take = k,
                    None => {
                        pl.takes.push(t);
                        pl.take = pl.takes.len() - 1;
                    }
                }
            }
            self.genai_show(node);
            // A video at another frame rate than the comp's is retimed, in
            // the graph, in the same undo step.
            self.genai_conform(node);
            // A 3D take is nothing this node can draw: it lands as a Splat
            // node beside it, in the same undo step.
            let k = self.egraph.node(node).and_then(|n| params(&n.kind)).map(|p| p.pipeline.take);
            if let Some(k) = k {
                self.genai_take_to_splat(node, k);
            }
            // The relay balance moved.
            if matches!(self.jobs.genai.cfg.route, Route::Relay) {
                self.jobs.genai.account = Account::Unknown;
            }
        }
    }

    /// GenAI node `node`'s params, in the open graph or, when a dive has
    /// parked the comp, in the graph that holds it (innermost first).
    fn genai_params_anywhere(&mut self, node: u64) -> Option<&mut GenAiParams> {
        if self.egraph.node(node).is_some_and(|n| matches!(n.kind, NodeKind::GenAi(_))) {
            return self.egraph.node_mut(node).and_then(|n| params_mut(&mut n.kind));
        }
        self.dive
            .iter_mut()
            .rev()
            .find_map(|d| d.graph.node_mut(node).and_then(|n| params_mut(&mut n.kind)))
    }

    /// The pipeline a run of `node` would walk: the node's own, brought to
    /// this build's shape (a pipeline the setup migration did not reach —
    /// a pasted one — still runs). Staleness compares against this.
    pub(crate) fn genai_runnable(&self, node: u64) -> Option<Pipeline> {
        // The node whose pipeline is OPEN: its steps are the dive's, live,
        // and its wiring the parked comp's.
        let open = self.dive.last().filter(|d| {
            d.kind == crate::DiveKind::GenAi && d.from == Some(node) && self.egraph.node(node).and_then(|n| params(&n.kind)).is_none()
        });
        let (mut pl, wired) = match open {
            Some(d) => {
                let mut pl = d.graph.node(node).and_then(|n| params(&n.kind))?.pipeline.clone();
                pl.steps = from_editor(&self.egraph);
                pl.sync_inputs();
                (pl, self.genai_wired(&d.graph, node))
            }
            None => {
                let p = self.egraph.node(node).and_then(|n| params(&n.kind))?;
                (p.pipeline.clone(), self.genai_wired(&self.egraph, node))
            }
        };
        pl.normalize();
        // A prompt group's inputs, wired into its models.
        let mut pl = pl.expand_groups();
        // An optional reference whose node input has nothing wired is not
        // asked for.
        pl.drop_unfed_optional(&wired);
        Some(pl)
    }

    /// `genai_runnable`, as a run of step `to` alone would walk it: Output
    /// reads that step (so the plan, the captures, the quote and the cache
    /// are the ordinary ones, stopping there). `None` when the step makes
    /// nothing Output can take (text).
    pub(crate) fn genai_runnable_to(&self, node: u64, to: Option<usize>) -> Option<Pipeline> {
        let mut pl = self.genai_runnable(node)?;
        if let Some(i) = to {
            let out = pl.output()?;
            if i == out {
                return Some(pl);
            }
            pl.steps[out].inputs = vec![None];
            if !pl.connect(i, out, 0) {
                return None;
            }
        }
        Some(pl)
    }

    /// What the graph draws a turning ring on: the node (in the OPEN
    /// graph) a GenAI job is working at, with what it is doing and for
    /// how long. In the comp that is the pipeline node; inside its
    /// pipeline, the step being run (and each step as its turn comes).
    pub(crate) fn genai_busy(&self) -> std::collections::HashMap<u64, (String, f32)> {
        let mut out = std::collections::HashMap::new();
        let g = &self.jobs.genai;
        for r in g.run.iter().chain(g.background.iter()).filter(|r| r.active()) {
            self.genai_busy_of(r, &mut out);
        }
        out
    }

    fn genai_busy_of(&self, r: &Run, out: &mut std::collections::HashMap<u64, (String, f32)>) {
        let all = r.t0.elapsed().as_secs_f32();
        let phase = match &r.phase {
            Phase::Capturing { .. } => Some("rendering inputs"),
            Phase::Quoting { .. } => Some("pricing"),
            Phase::Ready { .. } => None,
            _ => Some("running"),
        };
        let going: Vec<(usize, String, f32)> = r
            .steps
            .iter()
            .filter(|(_, s)| !matches!(s, StepState::Done | StepState::Cached))
            .map(|(i, s)| (*i, state_words(s), r.since.get(i).map_or(all, |t| t.elapsed().as_secs_f32())))
            .collect();
        let inside = self.dive.last().is_some_and(|d| d.kind == crate::DiveKind::GenAi && d.from == Some(r.node))
            && self.egraph.node(r.node).and_then(|n| params(&n.kind)).is_none();
        if inside {
            let ids: Vec<u64> = self.egraph.nodes.iter().filter(|(_, n)| is_step(&n.kind)).map(|(id, _)| *id).collect();
            for (i, words, secs) in &going {
                if let Some(id) = ids.get(*i) {
                    out.insert(*id, (words.clone(), *secs));
                }
            }
            // Before any step reports: the step (or Output) being run.
            if going.is_empty() {
                let target = r.to_step.or_else(|| r.pipeline.output());
                if let (Some(words), Some(id)) = (phase, target.and_then(|i| ids.get(i))) {
                    out.insert(*id, (words.to_string(), all));
                }
            }
        } else if self.egraph.node(r.node).is_some() {
            let words = match going.first() {
                Some((i, w, _)) => {
                    let name = r.pipeline.steps.get(*i).map(|s| s.op.label()).unwrap_or_default();
                    Some(format!("{name}: {w}"))
                }
                None => phase.map(String::from),
            };
            if let Some(words) = words {
                out.insert(r.node, (words, all));
            }
        }
    }

    /// The picked take is a video at its own frame rate: conform it to
    /// the comp's with a retime below the node (`conform_node`).
    pub(crate) fn genai_conform(&mut self, node: u64) {
        let Some(tick) = self
            .egraph
            .node(node)
            .and_then(|n| params(&n.kind))
            .and_then(|p| p.pipeline.picked())
            .filter(|t| t.is_video())
            .map(|t| t.tick)
        else {
            return;
        };
        let Some(fps) = self.loaded.get(&node).and_then(|l| l.movie_fps) else { return };
        let rate = fps as f32 / self.fps.max(1.0);
        if conform_node(&mut self.egraph, node, rate, tick).is_some() {
            self.playback_dirty = true;
        }
    }

    /// GenAI node `node`'s params, in the open graph or the comp a dive
    /// parked.
    fn genai_params(&self, node: u64) -> Option<&GenAiParams> {
        self.egraph
            .node(node)
            .and_then(|n| params(&n.kind))
            .or_else(|| self.dive.iter().rev().find_map(|d| d.graph.node(node).and_then(|n| params(&n.kind))))
    }

    /// Run `f` with the COMP as the open graph. Inside a GenAI pipeline
    /// the open graph is its steps, but a run is the comp's business (its
    /// inputs are rendered there, its stand-ins live there): the parked
    /// comp — with the live steps written into the pipeline node — and its
    /// undo baseline are swapped in for the call, and back after.
    pub(crate) fn genai_in_comp<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        let inside = self.dive.last().is_some_and(|d| {
            d.kind == crate::DiveKind::GenAi
                && d.from.is_some_and(|o| self.egraph.node(o).and_then(|n| params(&n.kind)).is_none())
        });
        if !inside {
            return f(self);
        }
        let steps = from_editor(&self.egraph);
        let swap = |me: &mut Self| {
            let d = me.dive.last_mut().unwrap();
            std::mem::swap(&mut me.egraph, &mut d.graph);
            std::mem::swap(&mut me.undo_last, &mut d.undo_last);
        };
        if let Some(d) = self.dive.last_mut() {
            if let Some(p) = d.from.and_then(|o| d.graph.node_mut(o)).and_then(|n| params_mut(&mut n.kind)) {
                if p.pipeline.steps != steps {
                    p.pipeline.steps = steps;
                    p.pipeline.sync_inputs();
                }
            }
        }
        swap(self);
        let r = f(self);
        swap(self);
        r
    }

    /// Per input of `node` in `g`, whether something is wired into it.
    fn genai_wired(&self, g: &crate::editor::EditorGraph, node: u64) -> Vec<bool> {
        let n = g.node(node).map_or(0, |n| n.kind.input_count());
        (0..n).map(|i| g.input_of(node, i).is_some()).collect()
    }

    /// A one-model node upstream of `node`'s image or matte that has no take
    /// yet: it would pass its own input through, and the capture would send
    /// the raw plate instead of that model's result. Its name, if there is
    /// one. (Bypassed nodes pass through on purpose and are skipped.)
    fn genai_unrun_upstream(&self, node: u64) -> Option<String> {
        let n = self.egraph.node(node).map_or(0, |n| n.kind.input_count());
        let mut todo: Vec<u64> = (0..n).filter_map(|i| self.egraph.input_of(node, i)).collect();
        let mut seen = std::collections::BTreeSet::new();
        while let Some(n) = todo.pop() {
            if !seen.insert(n) {
                continue;
            }
            let Some(en) = self.egraph.node(n) else { continue };
            if let NodeKind::GenAi(p) = &en.kind {
                if !en.disabled && p.pipeline.picked().is_none() {
                    return Some(crate::editor::display_label(en));
                }
                if p.pipeline.picked().is_some() {
                    continue; // its take is what renders; above it is not read
                }
            }
            todo.extend(self.egraph.edges.iter().filter(|e| e.0 == n).map(|e| e.2));
        }
        None
    }

    /// The view a step inside a GenAI Pipeline's dive shows: its owner's,
    /// with the owner's wiring read off the graph the dive parked.
    pub(crate) fn genai_step_view(&self, sel: u64) -> View {
        let Some((owner, g)) = self
            .dive
            .last()
            .filter(|d| d.kind == crate::DiveKind::GenAi)
            .and_then(|d| Some((d.from?, &d.graph)))
        else {
            return self.genai_view(0);
        };
        let step_ids: Vec<u64> = self.egraph.nodes.iter().filter(|(_, n)| is_step(&n.kind)).map(|(id, _)| *id).collect();
        // The selected step's OWN run (several can be going at once).
        let me = step_ids.iter().position(|x| *x == sel);
        // Its gallery, off the node (which keeps it with the setup).
        let dir = config::results_dir();
        let name = self.egraph.node(sel).and_then(|n| match &n.kind {
            NodeKind::GenAiStep(op) => Some(op.name()),
            _ => None,
        });
        let picked = me.and_then(|i| self.genai_made_of(owner, i)).map(|m| m.key.clone());
        let gallery: Vec<Shot> = match (me, g.node(owner).and_then(|n| params(&n.kind))) {
            (Some(i), Some(p)) => p
                .pipeline
                .made
                .iter()
                .enumerate()
                .filter(|(_, m)| m.step == i && Some(m.name.as_str()) == name)
                .map(|(k, m)| {
                    let path = m.path(&dir);
                    Shot { k, here: path.exists(), path, picked: Some(&m.key) == picked.as_ref(), when: m.when, usd: m.usd }
                })
                .collect(),
            _ => vec![],
        };
        // A prompt group: its models and what each last made.
        let sheet = match (me, self.egraph.node(sel).map(|n| &n.kind)) {
            (Some(i), Some(NodeKind::GenAiStep(Op::Group { .. }))) => {
                let live = Pipeline { steps: from_editor(&self.egraph), takes: vec![], take: 0, ins: vec![], made: vec![] };
                live.group_models(i)
                    .into_iter()
                    .map(|m| {
                        let name = live.steps[m].op.name();
                        let shot = self.genai_made_of(owner, m).filter(|x| x.name == name).map(|x| {
                            let path = x.path(&dir);
                            let k = g
                                .node(owner)
                                .and_then(|n| params(&n.kind))
                                .and_then(|p| p.pipeline.made.iter().position(|y| y.step == m && y.key == x.key))
                                .unwrap_or(0);
                            Shot { k, here: path.exists(), path, picked: true, when: x.when, usd: x.usd }
                        });
                        (m, name.to_string(), shot)
                    })
                    .collect()
            }
            _ => vec![],
        };
        View { wired: self.genai_wired(g, owner), step_ids, gallery, sheet, ..self.genai_view_of(owner, me) }
    }

    /// Point the node's reader at its picked take (or at nothing).
    pub(crate) fn genai_show(&mut self, node: u64) {
        // The take's own placement again.
        if self.jobs.genai.shown.remove(&node).is_some() {
            self.playback_dirty = true;
        }
        let want = self
            .egraph
            .node(node)
            .and_then(|n| params(&n.kind))
            .and_then(|p| p.pipeline.picked())
            .map(|t| t.path(&config::results_dir()));
        // A video take in a build that cannot decode one is not loaded: the
        // panel says why, and the node passes its input through.
        let want = want.filter(|p| !genai::pipeline::is_video_file(&p.to_string_lossy()) || video_ok());
        // A 3D take is a Splat node's to show (`hist::genai_take_to_splat`).
        let want = want.filter(|p| !genai::pipeline::is_splat_file(&p.to_string_lossy()));
        match want {
            Some(path) if path.exists() => {
                let s = path.to_string_lossy().into_owned();
                if self.loaded.get(&node).map(|l| l.path.as_str()) != Some(s.as_str()) {
                    self.load_read(node, &s);
                    self.playback_dirty = true;
                }
            }
            _ => {
                if self.loaded.remove(&node).is_some() {
                    self.playback_dirty = true;
                }
            }
        }
    }

    /// Inside a GenAI Pipeline, viewing a step shows what THAT step made in
    /// the take on screen (its cached result, `history::load_stages`): the
    /// owner's reader is pointed at that file while the dive is open, and
    /// `genai_show` points it back at the take on the way out. An Input
    /// step shows the node's wired input (`render_preview`); a step the
    /// take did not run, or one changed since, shows the take. Called once
    /// a redraw; does nothing outside a GenAI dive.
    pub(crate) fn genai_dive_show(&mut self) {
        if !self.dive.last().is_some_and(|d| d.kind == crate::DiveKind::GenAi) {
            self.jobs.genai.dive_unmade = false;
            return;
        }
        // An Input wired into a model's VIDEO port is read as a clip: it
        // switches itself, rather than the wire being quietly dropped
        // for being a still ("needs its video input wired", with the
        // wire right there). Never switched back: the checkbox does that.
        let clips: Vec<u64> = self
            .egraph
            .edges
            .iter()
            .filter(|(dst, port, _)| {
                matches!(self.egraph.node(*dst).map(|n| &n.kind),
                    Some(NodeKind::GenAiStep(op)) if matches!(op.ports().get(*port), Some((genai::Pipe::Video, _))))
            })
            .map(|e| e.2)
            .collect();
        for id in clips {
            if let Some(NodeKind::GenAiStep(Op::Input { clip, .. })) = self.egraph.node_mut(id).map(|n| &mut n.kind) {
                if !*clip {
                    *clip = true;
                }
            }
        }
        // A model with a growing list of reference ports (Seedance's
        // reference, the multi-picture image edits) always shows one free:
        // `refs` follows the wires.
        let wires: Vec<(u64, usize)> = self.egraph.edges.iter().map(|e| (e.0, e.1)).collect();
        for (id, n) in self.egraph.nodes.iter_mut() {
            let NodeKind::GenAiStep(Op::Generate { model, opts, .. }) = &mut n.kind else { continue };
            let Some(m) = catalog::get(model) else { continue };
            if !m.grows_refs() {
                continue;
            }
            let base = genai::pipeline::task_ports(m.task).len();
            let top = wires.iter().filter(|w| w.0 == *id).map(|w| w.1 + 1).max().unwrap_or(0);
            let refs = top.saturating_sub(base).min(m.max_refs());
            if opts.refs != refs {
                opts.refs = refs;
            }
        }
        let Some(d) = self.dive.last().filter(|d| d.kind == crate::DiveKind::GenAi) else { return };
        let Some(owner) = d.from else { return };
        // No take yet is fine: a step run inside has results of its own.
        let take = d.graph.node(owner).and_then(|n| params(&n.kind)).and_then(|p| p.pipeline.picked()).cloned();
        let dir = config::results_dir();
        let playable = |p: &std::path::Path| {
            let s = p.to_string_lossy();
            p.exists()
                && !genai::pipeline::is_splat_file(&s)
                && (!genai::pipeline::is_video_file(&s) || video_ok())
                && engine::decode::is_supported(p)
        };
        let ids: Vec<u64> = self
            .egraph
            .nodes
            .iter()
            .filter(|(_, n)| is_step(&n.kind))
            .map(|(id, _)| *id)
            .collect();
        let viewed = self.egraph.active_view().and_then(|v| {
            let i = ids.iter().position(|&x| x == v)?;
            match &self.egraph.node(v)?.kind {
                NodeKind::GenAiStep(op @ (Op::Generate { .. } | Op::Comfy { .. } | Op::Result { .. })) => Some((i, op.clone())),
                // A comp node below a model shows that model's result
                // through itself: the reader holds the model's.
                k if comp_ok(k) => {
                    let pl = Pipeline { steps: from_editor(&self.egraph), takes: vec![], take: 0, ins: vec![], made: vec![] };
                    let a = *pl.models_above(i).first()?;
                    Some((a, pl.steps[a].op.clone()))
                }
                _ => None,
            }
        });
        let ran = viewed.as_ref().and_then(|(i, op)| {
            self.genai_step_result(owner, *i, op).map(|(_, p)| p).filter(|p| playable(p)).map(|p| (p, *i))
        });
        // A step's VIDEO plays from the tick it was made at.
        let tick = ran.as_ref().and_then(|(p, i)| {
            let op = &viewed.as_ref()?.1;
            genai::pipeline::is_video_file(&p.to_string_lossy()).then(|| self.genai_step_tick(owner, *i, op)).flatten()
        });
        if self.jobs.genai.shown.get(&owner).copied() != tick {
            match tick {
                Some(t) => self.jobs.genai.shown.insert(owner, t),
                None => self.jobs.genai.shown.remove(&owner),
            };
            self.playback_dirty = true;
        }
        let ran = ran.map(|(p, _)| p);
        // A model step viewed for itself (not through a comp node below).
        let model_viewed = self
            .egraph
            .active_view()
            .and_then(|v| self.egraph.node(v))
            .is_some_and(|n| matches!(n.kind, NodeKind::GenAiStep(Op::Generate { .. } | Op::Comfy { .. })));
        let stage = ran.or_else(|| viewed.and_then(|(i, op)| {
            let name = op.name();
            let take = take.as_ref()?;
            if !self.jobs.genai.stages.contains_key(&take.key) {
                let got = genai::history::load_stages(&dir, &take.key)?;
                self.jobs.genai.stages.insert(take.key.clone(), got);
            }
            let (n, key) = self.jobs.genai.stages.get(&take.key)?.get(i)?;
            if n != name || key.is_empty() {
                return None;
            }
            let m = run::cached(&dir, key)?;
            Some(dir.join(key).join(m.file)).filter(|p| playable(p))
        }));
        let unmade = model_viewed && stage.is_none();
        if self.jobs.genai.dive_unmade != unmade {
            self.jobs.genai.dive_unmade = unmade;
            self.playback_dirty = true;
        }
        let want = stage.or_else(|| take.as_ref().map(|t| t.path(&dir)).filter(|p| playable(p)));
        let want = want.map(|p| p.to_string_lossy().into_owned());
        if self.loaded.get(&owner).map(|l| &l.path) != want.as_ref() {
            match want {
                Some(path) => self.load_read(owner, &path),
                None => {
                    self.loaded.remove(&owner);
                    self.playback_dirty = true;
                }
            }
        }
    }

    /// Every GenAI node shows its picked take: after a setup load, an undo,
    /// a paste — anything that swapped the graph under the readers.
    pub(crate) fn genai_adopt(&mut self) {
        let ids: Vec<u64> = self
            .egraph
            .nodes
            .iter()
            .filter(|(_, n)| matches!(n.kind, NodeKind::GenAi(_)))
            .map(|(id, _)| *id)
            .collect();
        for id in ids {
            self.genai_show(id);
        }
    }
}

// ------------------------------------------------------------ --test-genai, live

/// The most a live test may be quoted, in USD, before it refuses to pay.
const LIVE_CAP_USD: f64 = 1.0;

impl crate::Gfx {
    /// `WOBBLE_TEST_GENAI_LIVE=1 wobble <a clip of 2 s or more> --test-genai`:
    /// the whole workflow against the REAL fal, on the key in
    /// `~/.wobble/genai.json` (or `FAL_KEY`), for a few cents:
    ///
    /// 1. a plate into a GenAI Pipeline's image input;
    /// 2. inside, Wan 2.7 video edit run FROM ITS OWN NODE on two seconds
    ///    of it (quote, cap check, pay & run);
    /// 3. while that is going, FLUX schnell (a still) quoted, paid and
    ///    run beside it: two runs at once;
    /// 4. both results on disk and viewable inside;
    /// 5. the pipeline's own run (Wan cached: free) lands a video take,
    ///    loaded in the node's reader;
    /// 6. outside, the node's output is that take, not the plate, and a
    ///    node downstream of it gets the same picture.
    ///
    /// Results stay in `$TMPDIR/wobble-test-genai-live` to be looked at.
    fn drive_test_genai_live(&mut self, t: &mut TestGenai) {
        let fail = |m: String| -> ! {
            println!("GENAI LIVE FAIL: {m}");
            std::process::exit(1);
        };
        // Every run's state, said once each time it changes: the log of a
        // live run is how a failure is read afterwards.
        let states: Vec<String> = self
            .jobs
            .genai
            .run
            .iter()
            .chain(self.jobs.genai.background.iter())
            .map(|r| {
                let steps: Vec<String> = r.steps.iter().map(|(i, s)| format!("{i}:{}", state_words(s))).collect();
                let phase = match &r.phase {
                    Phase::Capturing { .. } => "capturing".to_string(),
                    Phase::Quoting { .. } => "quoting".into(),
                    Phase::Ready { .. } => "ready".into(),
                    Phase::Running { .. } => "running".into(),
                    Phase::Failed(e) => format!("FAILED {e}"),
                    Phase::Done(w) => format!("done ({w})"),
                };
                format!("[step {:?} {phase} {}]", r.to_step, steps.join(", "))
            })
            .collect();
        {
            static LAST: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
            let now = states.join(" ");
            let mut last = LAST.lock().unwrap();
            if *last != now {
                println!("GENAI LIVE: +{:.0} s stage {} {now}", t.t0.elapsed().as_secs_f32(), t.stage);
                *last = now;
            }
        }
        if t.t0.elapsed().as_secs() > 1200 {
            fail(format!("timeout at stage {}: {}", t.stage, states.join(" ")));
        }
        let all_ended = |me: &Self| !me.jobs.genai.run.iter().chain(me.jobs.genai.background.iter()).any(|r| r.active());
        let step_of = |me: &Self, model: &str| -> usize {
            me.egraph
                .nodes
                .iter()
                .filter(|(_, n)| is_step(&n.kind))
                .position(|(_, n)| matches!(&n.kind, NodeKind::GenAiStep(Op::Generate { model: m, .. }) if m == model))
                .unwrap_or_else(|| fail(format!("no {model} step inside")))
        };
        let probe = |me: &mut Self, t: &mut TestGenai| -> Option<f32> {
            if me.force_display || me.eval_tick() != me.timeline_pos || t.since.elapsed().as_millis() < 400 {
                return None;
            }
            let v = me.probe_output_box(900, 500, 64, 64, 0)?;
            t.since = web_time::Instant::now();
            match t.last.replace(v) {
                Some(p) if (p - v).abs() < 1e-5 => {
                    t.last = None;
                    Some(v)
                }
                _ => None,
            }
        };
        let next = |t: &mut TestGenai, s: u32| {
            t.stage = s;
            t.since = web_time::Instant::now();
            t.last = None;
        };
        // Quoted, under the cap: pay. Anything else stops the test.
        let pay = |me: &mut Self, owner: u64, what: &str| -> Option<f64> {
            match me.jobs.genai.run.as_ref().map(|r| &r.phase) {
                Some(Phase::Failed(e)) => fail(format!("{what}: {e}")),
                Some(Phase::Ready { quote, .. }) => {
                    let usd = match quote {
                        Ok(q) => q.total().unwrap_or_else(|| fail(format!("{what}: the quote has no total ({q:?})"))),
                        Err(e) => fail(format!("{what}: no price: {e}")),
                    };
                    if usd > LIVE_CAP_USD {
                        fail(format!("{what} is quoted ${usd:.2}, over the test's ${LIVE_CAP_USD:.2} cap: not paid"));
                    }
                    me.genai_in_comp(|g| g.genai_action(owner, Action::Confirm));
                    Some(usd)
                }
                _ => None,
            }
        };
        match t.stage {
            0 if self.playback.is_some() && self.displayed_total >= 2 => {
                if !clip_ok() {
                    fail(NO_CLIP.into());
                }
                let dir = std::env::temp_dir().join("wobble-test-genai-live");
                std::env::set_var("WOBBLE_GENAI_DIR", dir.join("results"));
                self.jobs.genai = Runs::default();
                if let Err(e) = self.jobs.genai.cfg.can_bill() {
                    fail(format!("no way to pay: {e}"));
                }
                let read = self
                    .egraph
                    .nodes
                    .iter()
                    .find(|(_, n)| matches!(n.kind, NodeKind::Read { .. }))
                    .map(|(id, _)| *id)
                    .unwrap_or_else(|| fail("no Load in the default graph".into()));
                let slot = self.next_read_slot;
                self.next_read_slot += 1;
                let mut p = GenAiParams::new(slot);
                // prompt + image (two seconds, as a clip) -> Wan 2.7 edit ->
                // Output; and, beside it, a prompt -> FLUX schnell.
                let mut pl = Pipeline::bare(vec![genai::InKind::Image, genai::InKind::Matte]);
                let img = pl.input_step(0).unwrap();
                if let Op::Input { clip, seconds, .. } = &mut pl.steps[img].op {
                    (*clip, *seconds) = (true, 2.0);
                }
                let ask = pl.push(Op::Prompt { text: "make the fabric deep blue".into() }, [-300.0, 0.0]);
                let wan = pl.push(
                    Op::Generate { model: "fal/wan-2.7-video-edit".into(), seed: 1, opts: Opts::default() },
                    [0.0, 150.0],
                );
                let out = pl.push(Op::Output, [0.0, 320.0]);
                let ask2 = pl.push(Op::Prompt { text: "a small red paper boat on a grey table".into() }, [400.0, 0.0]);
                let still = pl.push(
                    Op::Generate {
                        model: "fal/flux-schnell".into(),
                        // A seed of its own each time: really SUBMITTED
                        // beside Wan, never found cached ($0.003).
                        seed: (std::process::id() % 100_000).max(2),
                        opts: Opts { megapixels: 0.25, ..Opts::default() },
                    },
                    [400.0, 150.0],
                );
                if !(pl.connect(ask, wan, 0) && pl.connect(img, wan, 1) && pl.connect(wan, out, 0) && pl.connect(ask2, still, 0)) {
                    fail("the live pipeline would not wire".into());
                }
                p.pipeline = pl;
                let g = self.egraph.add(NodeKind::GenAi(p), egui::pos2(360.0, 200.0));
                self.egraph.connect(g, 0, read);
                self.egraph.view = Some(read);
                // Always the shot's first frame: the same clip every run,
                // so a second live run finds Wan's result cached.
                self.playing = false;
                let first = self.script_range().0;
                self.seek_to(first);
                t.node = g;
                t.pipe = g;
                next(t, 1);
            }
            // The plate at the playhead, before anything is made.
            1 => {
                if let Some(v) = probe(self, t) {
                    t.before = Some(v);
                    self.egraph.view = Some(t.pipe);
                    self.dive_into(t.pipe).unwrap_or_else(|e| fail(format!("the pipeline would not open: {e}")));
                    let (owner, i) = (t.pipe, step_of(self, "fal/wan-2.7-video-edit"));
                    self.genai_in_comp(|g| g.genai_action(owner, Action::PrepareStep(i)));
                    next(t, 2);
                }
            }
            // `WOBBLE_TEST_GENAI_LIVE=dry`: no payment. Capture the clip
            // twice and compare what it keys as — a clip that keys
            // differently each time is paid for each time.
            2 if std::env::var("WOBBLE_TEST_GENAI_LIVE").as_deref() == Ok("dry") => {
                static FIRST: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
                let key = match self.jobs.genai.run.as_ref().map(|r| &r.phase) {
                    Some(Phase::Failed(e)) => fail(format!("dry: {e}")),
                    Some(Phase::Ready { plan, .. }) => Some(plan.keys[plan.target].clone()),
                    // Found cached from an earlier live run: the clip keyed
                    // the same ACROSS runs, which is the whole point.
                    Some(Phase::Done(_)) => {
                        println!("GENAI LIVE DRY PASS: the clip keys as it did in an earlier run (Wan's result was found cached)");
                        std::process::exit(0);
                    }
                    _ => None,
                };
                if let Some(key) = key {
                    let (owner, i) = (t.pipe, step_of(self, "fal/wan-2.7-video-edit"));
                    let mut first = FIRST.lock().unwrap();
                    match first.as_ref() {
                        None => {
                            *first = Some(key);
                            drop(first);
                            self.genai_in_comp(|g| g.genai_action(owner, Action::CancelStep(i)));
                            self.genai_in_comp(|g| g.genai_action(owner, Action::PrepareStep(i)));
                        }
                        Some(a) if *a == key => {
                            println!("GENAI LIVE DRY PASS: the same clip captured twice keys the same ({key})");
                            std::process::exit(0);
                        }
                        Some(a) => fail(format!("the same clip captured twice keys differently: {a} then {key}")),
                    }
                }
            }
            // Wan: captured, quoted, paid from its own node. (Or found
            // cached from an earlier live run in the same results folder:
            // free, and the rest of the workflow is still exercised.)
            2 => {
                if matches!(self.jobs.genai.run.as_ref().map(|r| &r.phase), Some(Phase::Done(_))) {
                    println!("GENAI LIVE: Wan 2.7 video edit was cached from an earlier live run (free)");
                    t.kept = Some(vec![]);
                    next(t, 3);
                } else if let Some(usd) = pay(self, t.pipe, "Wan 2.7 video edit") {
                    println!("GENAI LIVE: Wan 2.7 video edit quoted ${usd:.3}, paid, running");
                    next(t, 3);
                }
            }
            // Wan was cached: nothing to run beside. The still on its own.
            3 if t.kept.is_some() => {
                let (owner, i) = (t.pipe, step_of(self, "fal/flux-schnell"));
                let wan = step_of(self, "fal/wan-2.7-video-edit");
                self.genai_in_comp(|g| g.genai_action(owner, Action::DismissStep(wan)));
                self.genai_in_comp(|g| g.genai_action(owner, Action::PrepareStep(i)));
                next(t, 4);
            }
            // A still beside it, as soon as Wan has left the front.
            3 => {
                let wan_going = self.jobs.genai.background.iter().any(|r| r.active());
                if self.jobs.genai.run.is_none() && wan_going {
                    let (owner, i) = (t.pipe, step_of(self, "fal/flux-schnell"));
                    self.genai_in_comp(|g| g.genai_action(owner, Action::PrepareStep(i)));
                    if self.jobs.genai.run.is_none() {
                        fail("a second run would not start while Wan was running".into());
                    }
                    next(t, 4);
                } else if !wan_going && all_ended(self) {
                    fail(format!("Wan ended before a second run could be started beside it ({})", self.genai_state_words()));
                }
            }
            4 => {
                let wan_going = self.jobs.genai.background.iter().any(|r| r.active() && r.to_step != self.jobs.genai.run.as_ref().and_then(|f| f.to_step));
                // Already made by an earlier live run: found cached, free,
                // and it still went through BESIDE Wan.
                if matches!(self.jobs.genai.run.as_ref().map(|r| &r.phase), Some(Phase::Done(_))) {
                    println!("GENAI LIVE: FLUX schnell was cached (free) and ran beside Wan (Wan still going: {wan_going})");
                    next(t, 5);
                } else if let Some(usd) = pay(self, t.pipe, "FLUX schnell") {
                    let both = self.jobs.genai.run.iter().chain(self.jobs.genai.background.iter()).filter(|r| r.active()).count();
                    println!("GENAI LIVE: FLUX schnell quoted ${usd:.3}, paid; {both} run(s) going at once");
                    if both < 2 && t.kept.is_none() {
                        fail(format!("{both} run(s) going after paying for the second: they are not side by side"));
                    }
                    next(t, 5);
                }
            }
            // Both end; each left its result where the dive can show it.
            5 if all_ended(self) => {
                let g = &self.jobs.genai;
                for r in g.run.iter().chain(g.background.iter()) {
                    match &r.phase {
                        Phase::Failed(e) => fail(format!("a live run failed: {e}")),
                        Phase::Done(w) => println!("GENAI LIVE: step {:?} ended: {w} ({:.0} s)", r.to_step, r.t0.elapsed().as_secs_f32()),
                        _ => {}
                    }
                }
                for (model, name) in [("fal/wan-2.7-video-edit", "Wan 2.7 video edit"), ("fal/flux-schnell", "FLUX.1 [schnell]")] {
                    let i = step_of(self, model);
                    match self.genai_step_result(t.pipe, i, &Op::Generate { model: model.into(), seed: 1, opts: Opts::default() }) {
                        Some((_, path)) => println!("GENAI LIVE: {name} result: {}", path.display()),
                        None => fail(format!("{name} ran and left no result to view")),
                    }
                }
                let owner = t.pipe;
                self.jobs.genai.background.clear();
                self.genai_in_comp(|g| g.genai_action(owner, Action::Dismiss));
                // The pipeline's own run: Wan is cached, so it is free and
                // goes straight through to a take.
                self.genai_in_comp(|g| g.genai_action(owner, Action::Prepare));
                next(t, 6);
            }
            6 => match self.jobs.genai.run.as_ref().map(|r| &r.phase) {
                Some(Phase::Failed(e)) => fail(format!("the pipeline's own run failed: {e}")),
                Some(Phase::Ready { .. }) => fail("the pipeline's run asked to pay again for a result it already has".into()),
                Some(Phase::Done(w)) if all_ended(self) => {
                    println!("GENAI LIVE: the pipeline's run ended: {w}");
                    let owner = t.pipe;
                    self.genai_in_comp(|g| g.genai_action(owner, Action::Dismiss));
                    self.dive_out().unwrap_or_else(|e| fail(format!("the pipeline would not close: {e}")));
                    let p = self.egraph.node(t.pipe).and_then(|n| params(&n.kind)).cloned().unwrap();
                    let Some(take) = p.pipeline.picked() else { fail("no take landed on the node".into()) };
                    if !take.is_video() {
                        fail(format!("the take is {}, not a video", take.file));
                    }
                    let path = take.path(&config::results_dir());
                    if self.loaded.get(&t.pipe).map(|l| l.path.clone()) != Some(path.to_string_lossy().into_owned()) {
                        fail(format!("the take is not loaded in the node's reader ({:?})", self.loaded.get(&t.pipe).map(|l| &l.path)));
                    }
                    println!("GENAI LIVE: take {} loaded, {} frames", path.display(), self.loaded[&t.pipe].seq.frames.len());
                    // A model that answers at its own frame rate (Wan: 30
                    // fps) is conformed by a retime below the node.
                    let fps = self.loaded[&t.pipe].movie_fps.unwrap_or(self.fps as f64) as f32;
                    let conform = conform_of(&self.egraph, t.pipe).and_then(|c| match self.egraph.node(c).map(|n| &n.kind) {
                        Some(NodeKind::Speed(p)) => Some((p.speed, p.anchor)),
                        _ => None,
                    });
                    if (fps - self.fps).abs() > 0.01 {
                        match conform {
                            Some((speed, anchor)) if (speed - fps / self.fps).abs() < 1e-3 && anchor == take.tick as f32 => {
                                let range = self.range_of(conform_of(&self.egraph, t.pipe).unwrap()).0;
                                println!(
                                    "GENAI LIVE: the take is {fps} fps in a {} fps comp: a Speed at {speed:.3} below the node conforms it; node range {:?}, conformed {range:?}",
                                    self.fps,
                                    self.range_of(t.pipe).0
                                );
                            }
                            other => fail(format!("a {fps} fps take in a {} fps comp was not conformed (retime: {other:?})", self.fps)),
                        }
                    }
                    // Out to the outer graph: a node downstream of it.
                    let after = NodeKind::Mult(engine::graph::MultParams { value: [1.0; 3], ..Default::default() });
                    let m = self.egraph.add(after, egui::pos2(360.0, 400.0));
                    self.egraph.connect(m, 0, t.pipe);
                    self.egraph.view_b = None;
                    self.egraph.view = Some(t.pipe);
                    t.node = m;
                    self.playback_dirty = true;
                    next(t, 7);
                }
                _ => {}
            },
            // The node's output is the take (not the plate)...
            7 => {
                if let Some(v) = probe(self, t) {
                    let plate = t.before.unwrap_or(0.0);
                    if (v - plate).abs() < 0.01 * plate.abs().max(0.05) {
                        fail(format!("the node still shows the plate ({v:.4} against {plate:.4}): the take is not what it outputs"));
                    }
                    t.kept = None;
                    t.before = Some(v);
                    println!("GENAI LIVE: the node's output reads {v:.4} (the plate read {plate:.4})");
                    self.egraph.view = Some(t.node);
                    next(t, 8);
                }
            }
            // ...and the node below it in the outer graph gets the same.
            8 => {
                if let Some(v) = probe(self, t) {
                    let node = t.before.unwrap_or(0.0);
                    if (v - node).abs() > 1e-3 {
                        fail(format!("a node downstream reads {v:.4}, the GenAI node {node:.4}: the take is not passed on"));
                    }
                    println!(
                        "GENAI LIVE PASS: a plate went into a GenAI network, Wan 2.7 video edit ran from its own node \
                         on two seconds of it while FLUX schnell ran beside it, both results were kept, the \
                         pipeline's run landed the video as a take without paying twice, the take is loaded in \
                         the node, and the node downstream in the outer graph reads the same picture ({v:.4})"
                    );
                    std::process::exit(0);
                }
            }
            _ => {}
        }
    }
}

// ------------------------------------------------------------ --test-genai

/// A stand-in fal on localhost for `--test-genai`: the queue dance, a
/// pricing row, and a flat sRGB-128 grey card as the result. Counts the
/// submits, which is how the suite proves nothing was sent before "pay &
/// run" and nothing at all on a cached re-run.
pub mod fake {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    pub struct Fal {
        pub url: String,
        pub submits: Arc<AtomicUsize>,
        /// Requests to the OTHER model a fan-out names (FLUX dev), counted
        /// apart so the single-run stages' counts stay what they were.
        pub fanned: Arc<AtomicUsize>,
    }

    impl Fal {
        pub fn submits(&self) -> usize {
            self.submits.load(Ordering::SeqCst)
        }
        pub fn fanned(&self) -> usize {
            self.fanned.load(Ordering::SeqCst)
        }
    }

    /// The grey card's code value, and what it decodes to.
    pub const GREY: u8 = 128;

    pub fn start() -> std::io::Result<Fal> {
        let l = TcpListener::bind("127.0.0.1:0")?;
        let url = format!("http://127.0.0.1:{}", l.local_addr()?.port());
        let submits = Arc::new(AtomicUsize::new(0));
        let fanned = Arc::new(AtomicUsize::new(0));
        let (base, n, nf) = (url.clone(), submits.clone(), fanned.clone());
        let lin = genai::image::srgb_decode(GREY as f32 / 255.0);
        let png = genai::image::png_srgb_rgb(&vec![lin; 64 * 36 * 4], 64, 36).unwrap_or_default();
        std::thread::spawn(move || {
            for c in l.incoming().flatten() {
                let (base, n, nf, png) = (base.clone(), n.clone(), nf.clone(), png.clone());
                std::thread::spawn(move || {
                    let mut conn = c;
                    let mut r = BufReader::new(conn.try_clone().unwrap());
                    let mut first = String::new();
                    let _ = r.read_line(&mut first);
                    let mut len = 0usize;
                    loop {
                        let mut line = String::new();
                        if r.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
                            break;
                        }
                        if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                            len = v.trim().parse().unwrap_or(0);
                        }
                    }
                    let mut body = vec![0u8; len];
                    let _ = r.read_exact(&mut body);
                    let mut it = first.split_whitespace();
                    let (m, p) = (it.next().unwrap_or(""), it.next().unwrap_or(""));
                    let json = |v: serde_json::Value| ("application/json", serde_json::to_vec(&v).unwrap());
                    let (ct, out) = match (m, p) {
                        ("POST", p @ ("/fal-ai/flux/schnell" | "/fal-ai/flux/dev")) => {
                            // A batch's other seeds count with the fan-out.
                            // Parsed, not searched: key order differs when a
                            // dependency turns on serde_json's preserve_order
                            // (a movie build does), and "seed":1 ends the object.
                            let own_seed = serde_json::from_slice::<serde_json::Value>(&body)
                                .is_ok_and(|v| v["seed"] == 1);
                            if p.ends_with("dev") || !own_seed { &nf } else { &n }.fetch_add(1, Ordering::SeqCst);
                            json(serde_json::json!({
                                "request_id": "r1",
                                "status_url": format!("{base}/fal-ai/flux/requests/r1/status"),
                                "response_url": format!("{base}/fal-ai/flux/requests/r1"),
                                "cancel_url": format!("{base}/fal-ai/flux/requests/r1/cancel"),
                                "queue_position": 0,
                            }))
                        }
                        ("GET", p) if p.ends_with("/status") => json(serde_json::json!({
                            "status": "COMPLETED", "request_id": "r1",
                            "response_url": format!("{base}/fal-ai/flux/requests/r1"),
                            "logs": [], "metrics": {"inference_time": 0.4},
                        })),
                        ("GET", "/fal-ai/flux/requests/r1") => json(serde_json::json!({
                            "images": [{"url": format!("{base}/cdn/grey.png")}],
                            "has_nsfw_concepts": [false],
                        })),
                        ("GET", "/cdn/grey.png") => ("image/png", png),
                        ("GET", p) if p.starts_with("/v1/models/pricing") => json(serde_json::json!({
                            "prices": [{"endpoint_id": "fal-ai/flux/schnell", "unit_price": 0.003,
                                        "unit": "megapixels", "currency": "USD"}],
                            "next_cursor": null, "has_more": false,
                        })),
                        _ => json(serde_json::json!({"detail": "no route"})),
                    };
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        out.len()
                    );
                    let _ = conn.write_all(head.as_bytes());
                    let _ = conn.write_all(&out);
                });
            }
        });
        Ok(Fal { url, submits, fanned })
    }
}

/// `--test-genai`'s stages that run with quotes off: stop at the confirm,
/// cancel, ask again, confirm, land.
const DIRECT: u32 = 100;
const DIRECT_CANCELLED: u32 = 101;
const DIRECT_AGAIN: u32 = 102;
const DIRECT_SENT: u32 = 103;

/// `--test-genai`'s state.
pub struct TestGenai {
    stage: u32,
    t0: web_time::Instant,
    since: web_time::Instant,
    node: u64,
    /// The free-form pipeline node, once a one-model node takes `node`.
    pipe: u64,
    /// The plate through the node before anything is generated.
    before: Option<f32>,
    /// A probe waiting for a second one that agrees.
    last: Option<f32>,
    fake: Option<fake::Fal>,
    /// The pipeline's steps, set aside while a stage borrows the node.
    kept: Option<Vec<genai::Step>>,
}

impl Default for TestGenai {
    fn default() -> Self {
        let now = web_time::Instant::now();
        Self { stage: 0, t0: now, since: now, node: 0, pipe: 0, before: None, last: None, fake: None, kept: None }
    }
}

impl Gfx {
    /// `--test-genai`: a GenAI node end to end in the live app, offline.
    ///
    /// Local: Reference -> Output. Nothing is billed, so a click runs it
    /// straight through: the input is captured by a one-frame bake at the
    /// playhead, shrunk, sent through sRGB into the results directory, the
    /// take lands as the node's reader, and the picture through the node is
    /// the plate again (within the 8-bit round trip; above 1.0 clips).
    ///
    /// Remote, against `fake::Fal`: Prompt -> FLUX schnell -> Output on
    /// "my fal key". The click stops at a QUOTE from the pricing API with
    /// nothing submitted; "pay & run" submits exactly once; the grey card
    /// the server returned is what the node shows, in the working space;
    /// and a second run of the unchanged pipeline is a cache hit that sends
    /// nothing and adds no take. Waits are wall-clock.
    pub(crate) fn drive_test_genai(&mut self) {
        let Some(mut t) = self.test.genai.take() else { return };
        let fail = |m: String| -> ! {
            println!("GENAI TEST FAIL: {m}");
            std::process::exit(1);
        };
        // The quote stages run in every build; the `DIRECT` ones run as a
        // build without `commerce` does.
        self.jobs.genai.quotes = !(DIRECT..=DIRECT_SENT).contains(&t.stage);
        // The LIVE end-to-end run (`WOBBLE_TEST_GENAI_LIVE=1`): the real
        // fal, the user's own key, real money (cents). Opt-in by name.
        if std::env::var_os("WOBBLE_TEST_GENAI_LIVE").is_some() {
            self.drive_test_genai_live(&mut t);
            self.test.genai = Some(t);
            return;
        }
        if t.t0.elapsed().as_secs() > 120 {
            fail(format!("timeout at stage {} (run: {})", t.stage, self.genai_state_words()));
        }
        let wait = |t: &TestGenai, ms: u64| t.since.elapsed().as_millis() as u64 >= ms;
        // A reading two probes agree on, 150 ms apart, with the playhead
        // landed: the rig rebuild and the upload have both happened.
        let stable = |me: &mut Self, t: &mut TestGenai| -> Option<f32> {
            if me.force_display || me.eval_tick() != me.timeline_pos || !wait(t, 150) {
                return None;
            }
            let v = me.probe_output_box(900, 500, 32, 32, 1)?;
            t.since = web_time::Instant::now();
            match t.last.replace(v) {
                Some(p) if (p - v).abs() < 1e-5 => {
                    t.last = None;
                    Some(v)
                }
                _ => None,
            }
        };
        let next = |t: &mut TestGenai, s: u32| {
            t.stage = s;
            t.since = web_time::Instant::now();
            t.last = None;
        };
        let pipeline = |me: &mut Self, node: u64, f: &dyn Fn(&mut Pipeline)| {
            if let Some(p) = me.egraph.node_mut(node).and_then(|n| params_mut(&mut n.kind)) {
                f(&mut p.pipeline);
            }
        };
        match t.stage {
            0 if self.playback.is_some() && self.displayed_total >= 2 => {
                // Hermetic: our own results dir and config, a stand-in fal,
                // and my-key billing — never the user's files or account.
                let dir = std::env::temp_dir().join(format!("wobble-test-genai-{}", std::process::id()));
                let _ = std::fs::remove_dir_all(&dir);
                let fake = fake::start().unwrap_or_else(|e| fail(format!("fake fal: {e}")));
                std::env::set_var("WOBBLE_GENAI_DIR", dir.join("results"));
                std::env::set_var("WOBBLE_GENAI_CONFIG", dir.join("genai.json"));
                std::env::set_var("WOBBLE_FAL_URL", &fake.url);
                std::env::set_var("FAL_KEY", "test-key");
                std::env::set_var("WOBBLE_GENAI_ROUTE", "own");
                std::env::remove_var("WOBBLE_RELAY_TOKEN");
                self.jobs.genai = Runs::default();
                t.fake = Some(fake);
                let read = self
                    .egraph
                    .nodes
                    .iter()
                    .find(|(_, n)| matches!(n.kind, NodeKind::Read { .. }))
                    .map(|(id, _)| *id)
                    .unwrap_or_else(|| fail("no Read in the default graph".into()));
                let slot = self.next_read_slot;
                self.next_read_slot += 1;
                let mut p = GenAiParams::new(slot);
                // Reference -> Output: nothing remote.
                p.pipeline = Pipeline::bare(vec![genai::InKind::Image, genai::InKind::Matte]);
                let r = p.pipeline.input_step(0).unwrap();
                let o = p.pipeline.push(Op::Output, [0.0, 0.5]);
                p.pipeline.connect(r, o, 0);
                let g = self.egraph.add(NodeKind::GenAi(p), egui::pos2(360.0, 200.0));
                self.egraph.connect(g, 0, read);
                self.egraph.view = Some(g);
                // The transport runs under test: hold one frame, or the
                // plate changes under the probe (and under the capture).
                self.playing = false;
                t.node = g;
                next(&mut t, 1);
            }
            1 => {
                if let Some(v) = stable(self, &mut t) {
                    t.before = Some(v);
                    self.genai_action(t.node, Action::Prepare);
                    next(&mut t, 2);
                }
            }
            2 => match self.jobs.genai.run.as_ref().map(|r| &r.phase) {
                Some(Phase::Failed(e)) => fail(format!("the local run failed: {e}")),
                Some(Phase::Done(_)) => {
                    let takes = self.egraph.node(t.node).and_then(|n| params(&n.kind)).map(|p| p.pipeline.takes.len());
                    if takes != Some(1) {
                        fail(format!("expected one take, have {takes:?}"));
                    }
                    if !self.loaded.contains_key(&t.node) {
                        fail("the take did not load into the node's reader".into());
                    }
                    next(&mut t, 3);
                }
                _ => {}
            },
            3 => {
                if let Some(v) = stable(self, &mut t) {
                    let want = t.before.unwrap().clamp(0.0, 1.0);
                    if (v - want).abs() > 0.02 + 0.03 * want {
                        fail(format!("the round trip moved the picture: plate {want:.4}, take {v:.4}"));
                    }
                    // Now the remote pipeline.
                    self.genai_action(t.node, Action::Dismiss);
                    // The prompt lives inside: the node has no prompt input.
                    pipeline(self, t.node, &|pl| {
                        pl.steps = Pipeline::default().steps;
                        pl.steps[0].op = Op::Prompt { text: "an 18% grey card".into() };
                    });
                    if self.egraph.node(t.node).is_some_and(|n| {
                        (0..n.kind.input_count()).any(|i| n.kind.input_kind(i) == engine::graph::PortKind::Text)
                    }) {
                        fail("the node still has a prompt input".into());
                    }
                    // First, on a node of its own, the run without a quote.
                    let slot = self.next_read_slot;
                    self.next_read_slot += 1;
                    let mut p = GenAiParams::new(slot);
                    p.pipeline.steps[0].op = Op::Prompt { text: "no quote first".into() };
                    let g = self.egraph.add(NodeKind::GenAi(p), egui::pos2(360.0, 400.0));
                    self.jobs.genai.quotes = false;
                    self.genai_action(g, Action::Prepare);
                    t.pipe = g;
                    next(&mut t, DIRECT);
                }
            }
            DIRECT | DIRECT_AGAIN => match self.jobs.genai.run.as_ref().map(|r| &r.phase) {
                Some(Phase::Failed(e)) => fail(format!("the run without a quote failed: {e}")),
                Some(Phase::Quoting { .. }) => fail("a run without quotes asked for one".into()),
                Some(Phase::Running { .. } | Phase::Done(_)) => fail("a run went without its confirm".into()),
                Some(Phase::Ready { .. }) => {
                    let submits = t.fake.as_ref().unwrap().submits();
                    if submits != 0 {
                        fail(format!("{submits} request(s) submitted before the confirm"));
                    }
                    if t.stage == DIRECT {
                        self.genai_action(t.pipe, Action::Cancel);
                        next(&mut t, DIRECT_CANCELLED);
                    } else {
                        self.genai_action(t.pipe, Action::Confirm);
                        next(&mut t, DIRECT_SENT);
                    }
                }
                _ => {}
            },
            DIRECT_CANCELLED if wait(&t, 300) => {
                if self.jobs.genai.run.is_some() {
                    fail("cancelling the confirm left a run behind".into());
                }
                let submits = t.fake.as_ref().unwrap().submits();
                if submits != 0 {
                    fail(format!("cancelling the confirm still sent {submits} request(s)"));
                }
                self.genai_action(t.pipe, Action::Prepare);
                next(&mut t, DIRECT_AGAIN);
            }
            DIRECT_SENT => match self.jobs.genai.run.as_ref().map(|r| &r.phase) {
                Some(Phase::Failed(e)) => fail(format!("the confirmed run failed: {e}")),
                Some(Phase::Done(_)) => {
                    let fake = t.fake.as_ref().unwrap();
                    if fake.submits() != 1 {
                        fail(format!("the confirmed run submitted {} requests, expected one", fake.submits()));
                    }
                    fake.submits.store(0, std::sync::atomic::Ordering::SeqCst);
                    let g = t.pipe;
                    self.genai_action(g, Action::Dismiss);
                    t.pipe = 0;
                    self.jobs.genai.quotes = true;
                    self.genai_action(t.node, Action::Prepare);
                    next(&mut t, 4);
                }
                _ => {}
            },
            4 => match self.jobs.genai.run.as_ref().map(|r| &r.phase) {
                Some(Phase::Failed(e)) => fail(format!("the remote prepare failed: {e}")),
                Some(Phase::Ready { quote, .. }) => {
                    let submits = t.fake.as_ref().unwrap().submits();
                    if submits != 0 {
                        fail(format!("{submits} request(s) submitted before pay & run"));
                    }
                    let total = quote.as_ref().ok().and_then(|q| q.total());
                    if total.is_none_or(|u| (u - 0.003).abs() > 1e-9) {
                        fail(format!("the quote is {quote:?}, expected $0.003 for one megapixel"));
                    }
                    self.genai_action(t.node, Action::Confirm);
                    next(&mut t, 5);
                }
                _ => {}
            },
            5 => match self.jobs.genai.run.as_ref().map(|r| &r.phase) {
                Some(Phase::Failed(e)) => fail(format!("the remote run failed: {e}")),
                Some(Phase::Done(_)) => {
                    let submits = t.fake.as_ref().unwrap().submits();
                    if submits != 1 {
                        fail(format!("pay & run submitted {submits} requests, expected one"));
                    }
                    next(&mut t, 6);
                }
                _ => {}
            },
            6 => {
                if let Some(v) = stable(self, &mut t) {
                    let want = genai::image::srgb_decode(fake::GREY as f32 / 255.0);
                    if (v - want).abs() > 0.01 {
                        fail(format!("the grey card reads {v:.4} through the node, expected {want:.4}"));
                    }
                    if engine::cost::licence_of(&self.egraph.node(t.node).unwrap().kind)
                        != engine::cost::Licence::Permissive
                    {
                        fail("a schnell take is tagged non-commercial".into());
                    }
                    // The take keeps the words that made it: on itself, in
                    // its meta.json, and inside the PNG.
                    let take = self.egraph.node(t.node).and_then(|n| params(&n.kind)).and_then(|p| p.pipeline.picked().cloned());
                    let dir = genai::config::results_dir();
                    match take {
                        Some(tk) => {
                            let meta = genai::run::cached(&dir, &tk.key);
                            let inside = std::fs::read(tk.path(&dir)).map(|b| genai::image::png_text(&b)).unwrap_or_default();
                            if tk.prompt != "an 18% grey card"
                                || meta.and_then(|m| m.prompt).as_deref() != Some("an 18% grey card")
                                || !inside.iter().any(|(k, v)| k == "Description" && v == "an 18% grey card")
                            {
                                fail(format!("the take lost its prompt: take {:?}, in the file {inside:?}", tk.prompt));
                            }
                        }
                        None => fail("no take landed".into()),
                    }
                    self.genai_action(t.node, Action::Dismiss);
                    self.genai_action(t.node, Action::Prepare);
                    next(&mut t, 7);
                }
            }
            7 => match self.jobs.genai.run.as_ref().map(|r| &r.phase) {
                Some(Phase::Failed(e)) => fail(format!("the cached re-run failed: {e}")),
                Some(Phase::Ready { .. }) => fail("an unchanged pipeline asked to be paid for again".into()),
                Some(Phase::Done(_)) => {
                    let submits = t.fake.as_ref().unwrap().submits();
                    let takes = self.egraph.node(t.node).and_then(|n| params(&n.kind)).map(|p| p.pipeline.takes.len());
                    if submits != 1 {
                        fail(format!("the cached re-run sent {} request(s)", submits - 1));
                    }
                    if takes != Some(2) {
                        fail(format!("the cached re-run changed the takes: {takes:?}, expected 2"));
                    }
                    // An upscaler feeding Output makes the node the size of
                    // its take (the fake's 64x36 card); any other model
                    // leaves it its input's format. Asked of the pipeline as
                    // it stands, so swapping the model and back is the test.
                    let res = |me: &Self| me.node_resolution_full(t.node, &mut Default::default());
                    let plain = res(self);
                    let swap = |me: &mut Self, id: &str| {
                        if let Some(p) = me.egraph.node_mut(t.node).and_then(|n| params_mut(&mut n.kind)) {
                            let g = p.pipeline.model_step().unwrap_or_else(|| fail("no model step".into()));
                            p.pipeline.set_model(g, id);
                            let out = p.pipeline.output().unwrap();
                            p.pipeline.connect(g, out, 0);
                        }
                    };
                    let kept = self.egraph.node(t.node).and_then(|n| params(&n.kind)).map(|p| p.pipeline.steps.clone());
                    swap(self, "fal/esrgan");
                    let up = res(self);
                    if let (Some(p), Some(steps)) =
                        (self.egraph.node_mut(t.node).and_then(|n| params_mut(&mut n.kind)), kept)
                    {
                        p.pipeline.steps = steps;
                    }
                    if up != Some((64, 36)) || plain == up || res(self) != plain {
                        fail(format!("an upscaler's node is {up:?} (its take is 64x36); without one it is {plain:?}"));
                    }
                    // Fan-out: the same pipeline through FLUX dev as well.
                    self.genai_action(t.node, Action::Dismiss);
                    if let Some(p) = self.egraph.node_mut(t.node).and_then(|n| params_mut(&mut n.kind)) {
                        p.vary.models = vec!["fal/flux-dev".into()];
                    }
                    self.genai_action(t.node, Action::Prepare);
                    next(&mut t, 70);
                }
                _ => {}
            },
            70 => match self.jobs.genai.run.as_ref().map(|r| &r.phase) {
                Some(Phase::Failed(e)) => fail(format!("the fan-out failed before its quote: {e}")),
                Some(Phase::Done(_)) => fail("a fan-out to a model that never ran was not asked to be paid for".into()),
                Some(Phase::Ready { .. }) => {
                    // schnell's take is cached: the one billed call is dev's.
                    match self.genai_view(t.node).state {
                        ViewState::Ready { billed: 1, stale: false, .. } => {}
                        ViewState::Ready { billed, stale, .. } => {
                            fail(format!("the fan-out quotes {billed} billed call(s) (stale: {stale}), expected 1"))
                        }
                        _ => unreachable!(),
                    }
                    if t.fake.as_ref().unwrap().fanned() != 0 {
                        fail("the fan-out sent a request before pay & run".into());
                    }
                    self.genai_action(t.node, Action::Confirm);
                    next(&mut t, 71);
                }
                _ => {}
            },
            71 => match self.jobs.genai.run.as_ref().map(|r| &r.phase) {
                Some(Phase::Failed(e)) => fail(format!("the fan-out's run failed: {e}")),
                Some(Phase::Done(_)) => {
                    let fake = t.fake.as_ref().unwrap();
                    let (submits, fanned) = (fake.submits(), fake.fanned());
                    let takes = self.egraph.node(t.node).and_then(|n| params(&n.kind)).map(|p| p.pipeline.takes.len());
                    if (submits, fanned, takes) != (1, 1, Some(3)) {
                        fail(format!(
                            "the fan-out sent {} schnell and {fanned} dev request(s) and left {takes:?} takes; \
                             expected 0, 1 and 3",
                            submits - 1
                        ));
                    }
                    // FLUX dev is research-only: its take is on screen.
                    let lic = |me: &Self| engine::cost::licence_of(&me.egraph.node(t.node).unwrap().kind);
                    if lic(self) != engine::cost::Licence::NonCommercial {
                        fail("a FLUX dev take from the fan-out is not tagged non-commercial".into());
                    }
                    // Back to one run, and to the schnell take.
                    if let Some(p) = self.egraph.node_mut(t.node).and_then(|n| params_mut(&mut n.kind)) {
                        p.vary.models.clear();
                        p.pipeline.take = 1;
                    }
                    self.genai_show(t.node);
                    if lic(self) != engine::cost::Licence::Permissive {
                        fail("the node stayed tagged after the fan-out was cleared and schnell's take picked".into());
                    }
                    // Batch: one more seed. The authored seed's take is
                    // cached, so one call is billed.
                    self.genai_action(t.node, Action::Dismiss);
                    if let Some(p) = self.egraph.node_mut(t.node).and_then(|n| params_mut(&mut n.kind)) {
                        p.vary.seeds = 1;
                    }
                    self.genai_action(t.node, Action::Prepare);
                    next(&mut t, 72);
                }
                _ => {}
            },
            72 => match self.jobs.genai.run.as_ref().map(|r| &r.phase) {
                Some(Phase::Failed(e)) => fail(format!("the seed batch failed before its quote: {e}")),
                Some(Phase::Ready { .. }) => {
                    if !matches!(self.genai_view(t.node).state, ViewState::Ready { billed: 1, stale: false, .. }) {
                        fail("a batch of one more seed does not quote exactly one billed call".into());
                    }
                    self.genai_action(t.node, Action::Confirm);
                    next(&mut t, 73);
                }
                _ => {}
            },
            73 => match self.jobs.genai.run.as_ref().map(|r| &r.phase) {
                Some(Phase::Failed(e)) => fail(format!("the seed batch's run failed: {e}")),
                Some(Phase::Done(_)) => {
                    let fake = t.fake.as_ref().unwrap();
                    let (submits, other) = (fake.submits(), fake.fanned());
                    let takes = self.egraph.node(t.node).and_then(|n| params(&n.kind)).map(|p| p.pipeline.takes.len());
                    if (submits, other, takes) != (1, 2, Some(4)) {
                        fail(format!(
                            "the seed batch left {submits} + {other} request(s) and {takes:?} takes; expected 1 + 2 and 4"
                        ));
                    }
                    // Batch over FRAMES, on a local pipeline (nothing
                    // billed): Reference -> Output at this frame and the
                    // next. Two captures, two takes, no request.
                    self.genai_action(t.node, Action::Dismiss);
                    let at = self.timeline_pos as i64;
                    if let Some(p) = self.egraph.node_mut(t.node).and_then(|n| params_mut(&mut n.kind)) {
                        t.kept = Some(p.pipeline.steps.clone());
                        let mut local = Pipeline::bare(vec![genai::InKind::Image, genai::InKind::Matte]);
                        let r = local.input_step(0).unwrap();
                        let o = local.push(Op::Output, [0.0, 0.5]);
                        local.connect(r, o, 0);
                        p.pipeline.steps = local.steps;
                        p.vary = genai::Vary { frames: format!("{at}-{}", at + 1), ..Default::default() };
                    }
                    self.genai_action(t.node, Action::Prepare);
                    next(&mut t, 74);
                }
                _ => {}
            },
            74 => match self.jobs.genai.run.as_ref().map(|r| &r.phase) {
                Some(Phase::Failed(e)) => fail(format!("the frame batch failed: {e}")),
                Some(Phase::Ready { .. }) => fail("a local frame batch asked to be paid for".into()),
                Some(Phase::Done(words)) => {
                    if !words.contains("2 takes") {
                        fail(format!("a batch over two frames ended with \"{words}\""));
                    }
                    let fake = t.fake.as_ref().unwrap();
                    if (fake.submits(), fake.fanned()) != (1, 2) {
                        fail("a local frame batch sent a request".into());
                    }
                    // The second frame's take was captured at ITS frame.
                    let at = self.timeline_pos as i64;
                    let ticks: Vec<i64> = self
                        .egraph
                        .node(t.node)
                        .and_then(|n| params(&n.kind))
                        .map(|p| p.pipeline.takes.iter().map(|x| x.tick).collect())
                        .unwrap_or_default();
                    if self.jobs.genai.run.as_ref().map(|r| r.tick) != Some(at + 1) {
                        fail(format!("the frame batch's last capture was not at frame {} (takes at {ticks:?})", at + 1));
                    }
                    // Back to the remote pipeline, one run, schnell's take.
                    let kept = t.kept.take();
                    if let (Some(p), Some(steps)) =
                        (self.egraph.node_mut(t.node).and_then(|n| params_mut(&mut n.kind)), kept)
                    {
                        p.pipeline.steps = steps;
                        p.vary = Default::default();
                        p.pipeline.take = 1;
                    }
                    self.genai_show(t.node);
                    // One-model nodes, made the way the add menu makes them.
                    self.genai_action(t.node, Action::Dismiss);
                    let entry = |label: &str| {
                        crate::editor::node_catalog()
                            .into_iter()
                            .find(|e| e.label == label)
                            .unwrap_or_else(|| fail(format!("no \"{label}\" in the add menu")))
                    };
                    let mut slot = || {
                        self.next_read_slot += 1;
                        self.next_read_slot - 1
                    };
                    let (s1, s2) = (slot(), slot());
                    let mut flux = (entry("FLUX.1 [schnell]").make)(s1);
                    let kontext = (entry("FLUX.1 Kontext [pro]").make)(s2);
                    // The same words as the pipeline's prompt, typed in.
                    if let Some(p) = params_mut(&mut flux) {
                        for s in &mut p.pipeline.steps {
                            if let Op::Prompt { text } = &mut s.op {
                                *text = "an 18% grey card".into();
                            }
                        }
                    }
                    if crate::editor::node_label(&flux) != "FLUX.1 [schnell]" || innards::provider(&flux).is_some() {
                        fail("a one-model node is not called by its model, or still has steps inside".into());
                    }
                    let m = self.egraph.add(flux, egui::pos2(360.0, 360.0));
                    let k = self.egraph.add(kontext, egui::pos2(360.0, 480.0));
                    self.egraph.connect(k, 0, m);
                    // A chain whose upstream model never ran must not send
                    // the raw plate in its place.
                    self.genai_action(k, Action::Prepare);
                    match self.jobs.genai.run.as_ref().map(|r| &r.phase) {
                        Some(Phase::Failed(e)) if e.contains("no take yet") => {}
                        _ => fail(format!(
                            "a model downstream of an un-run one was let through ({})",
                            self.genai_state_words()
                        )),
                    }
                    self.genai_action(k, Action::Dismiss);
                    // The same prompt, model, seed and size: the same request
                    // as the pipeline's, so a cache hit.
                    self.genai_action(m, Action::Prepare);
                    t.pipe = t.node;
                    t.node = m;
                    next(&mut t, 8);
                }
                _ => {}
            },
            8 => match self.jobs.genai.run.as_ref().map(|r| &r.phase) {
                Some(Phase::Failed(e)) => fail(format!("the one-model node's run failed: {e}")),
                Some(Phase::Ready { .. }) => fail("a one-model node re-billed a request the pipeline already made".into()),
                Some(Phase::Done(_)) => {
                    let submits = t.fake.as_ref().unwrap().submits();
                    let takes = self.egraph.node(t.node).and_then(|n| params(&n.kind)).map(|p| p.pipeline.takes.len());
                    if submits != 1 || takes != Some(1) {
                        fail(format!("the one-model node sent {} request(s) and has {takes:?} take(s)", submits - 1));
                    }
                    // The pipeline opens like a Noise: its steps are nodes.
                    let before = self.egraph.node(t.pipe).and_then(|n| params(&n.kind)).cloned().unwrap();
                    self.dive_into(t.pipe).unwrap_or_else(|e| fail(format!("the pipeline would not open: {e}")));
                    let steps = self.egraph.nodes.values().filter(|n| matches!(n.kind, NodeKind::GenAiStep(_))).count();
                    if steps != before.pipeline.steps.len() || !self.dive.last().is_some_and(|d| d.kind == crate::DiveKind::GenAi) {
                        fail(format!("the dive shows {steps} step node(s) for {} steps", before.pipeline.steps.len()));
                    }
                    // The node's inputs are in here already, one node each;
                    // the menu offers none.
                    let menu = crate::editor::node_catalog();
                    if menu.iter().any(|e| {
                        e.cat == crate::editor::NodeCat::GenAiStep
                            && matches!((e.make)(0), NodeKind::GenAiStep(Op::Input { .. } | Op::Reference | Op::Matte))
                    }) {
                        fail("the dive's menu offers an input step".into());
                    }
                    let image_in = self
                        .egraph
                        .nodes
                        .iter()
                        .find(|(_, n)| matches!(n.kind, NodeKind::GenAiStep(Op::Input { input: 0, .. })))
                        .map(|(id, _)| *id)
                        .unwrap_or_else(|| fail("no Input node for the node's image inside".into()));
                    let prompt = menu
                        .iter()
                        .find(|e| e.cat == crate::editor::NodeCat::GenAiStep && e.label == "Prompt")
                        .unwrap_or_else(|| fail("no Prompt step in the dive's menu".into()));
                    self.egraph.add((prompt.make)(0), egui::pos2(0.0, -400.0));
                    // Viewing the Input step shows what the node's image
                    // input carries, not the node's take.
                    let saved = self.egraph.view.replace(image_in);
                    let shown = self.render_preview(self.timeline_pos).and_then(|g| g.view);
                    let wired = self.dive.last().and_then(|d| d.graph.input_of(t.pipe, 0));
                    if shown.is_none() || shown != wired {
                        fail(format!("viewing the Input step shows {shown:?}, not the node's input {wired:?}"));
                    }
                    self.egraph.view = saved;
                    // An Input removed in here comes back: it IS the
                    // node's input.
                    self.egraph.remove(image_in);
                    self.dive_out().unwrap_or_else(|e| fail(format!("the pipeline would not close: {e}")));
                    let after = self.egraph.node(t.pipe).and_then(|n| params(&n.kind)).cloned().unwrap();
                    if after.pipeline.steps.len() != before.pipeline.steps.len() + 1
                        || !after.pipeline.steps.iter().any(|s| matches!(&s.op, Op::Prompt { text } if text.is_empty()))
                    {
                        fail("a step added inside did not come back out as a step".into());
                    }
                    if (0..after.pipeline.ins.len()).any(|k| after.pipeline.input_step(k).is_none()) {
                        fail("an input lost its Input step inside".into());
                    }
                    if after.pipeline.takes != before.pipeline.takes {
                        fail("opening and closing the pipeline changed its takes".into());
                    }
                    // A model runs from its own node, inside: step back in
                    // and run schnell there. It was run before, so it is a
                    // cache hit: free, and straight through.
                    self.dive_into(t.pipe).unwrap_or_else(|e| fail(format!("the pipeline would not reopen: {e}")));
                    let step = self
                        .egraph
                        .nodes
                        .iter()
                        .filter(|(_, n)| is_step(&n.kind))
                        .position(|(_, n)| matches!(&n.kind, NodeKind::GenAiStep(Op::Generate { model, .. }) if model == "fal/flux-schnell"))
                        .unwrap_or_else(|| fail("no schnell step inside".into()));
                    let owner = t.pipe;
                    self.genai_in_comp(|me| me.genai_action(owner, Action::Dismiss));
                    // A step's run refused before it starts (here: nothing
                    // to bill with) says so on the STEP's panel, not only
                    // the pipeline's: the click must never look dead.
                    let cfg = self.jobs.genai.cfg.clone();
                    self.jobs.genai.cfg.route = Route::Own;
                    self.jobs.genai.cfg.fal_key = None;
                    self.genai_in_comp(|me| me.genai_action(owner, Action::PrepareStep(step)));
                    self.jobs.genai.cfg = cfg;
                    match self.genai_view_of(owner, Some(step)).state {
                        ViewState::Failed(e) if e.contains("fal key") => {}
                        _ => fail("a step's refused run showed nothing on the step's own panel".into()),
                    }
                    self.genai_in_comp(|me| me.genai_action(owner, Action::DismissStep(step)));
                    self.genai_in_comp(|me| me.genai_action(owner, Action::PrepareStep(step)));
                    // And the whole pipeline BESIDE it: two runs at once.
                    self.genai_in_comp(|me| me.genai_action(owner, Action::Prepare));
                    let g = &self.jobs.genai;
                    let going = g.run.iter().chain(g.background.iter()).filter(|r| r.active()).count();
                    if going != 2 {
                        fail(format!("{going} run(s) going after starting a step and the pipeline together; expected 2"));
                    }
                    next(&mut t, 85);
                }
                _ => {}
            },
            85 if self.jobs.genai.run.iter().chain(self.jobs.genai.background.iter()).any(|r| r.active()) => {
                if matches!(self.jobs.genai.run.as_ref().map(|r| &r.phase), Some(Phase::Ready { .. })) {
                    fail("a cached run asked to be paid for when run beside another".into());
                }
            }
            85 => match self.jobs.genai.run.as_ref().map(|r| &r.phase) {
                Some(Phase::Failed(e)) => fail(format!("the step's own run failed: {e}")),
                Some(Phase::Ready { .. }) => fail("a cached step asked to be paid for when run from its node".into()),
                Some(Phase::Done(_)) => {
                    // Both ended, each as itself: the step's left a result
                    // to view, the pipeline's a take.
                    let ends: Vec<String> = self
                        .jobs
                        .genai
                        .run
                        .iter()
                        .chain(self.jobs.genai.background.iter())
                        .map(|r| match &r.phase {
                            Phase::Done(w) => w.clone(),
                            Phase::Failed(e) => fail(format!("one of two runs at once failed: {e}")),
                            _ => String::new(),
                        })
                        .collect();
                    if ends.len() != 2 || !ends.iter().any(|w| w.contains("step ran")) || !ends.iter().any(|w| w.contains("take landed")) {
                        fail(format!("two runs at once ended as {ends:?}"));
                    }
                    let owner = t.pipe;
                    self.genai_in_comp(|me| me.genai_action(owner, Action::Dismiss));
                    self.jobs.genai.background.clear();
                    if !self.dive.last().is_some_and(|d| d.kind == crate::DiveKind::GenAi) {
                        fail("running a step threw you out of the pipeline".into());
                    }
                    if self.egraph.nodes.keys().any(|id| *id >= SHAPE_IDS) {
                        fail("a stand-in was left in the pipeline's graph".into());
                    }
                    let takes_in = |me: &Self| me.dive.last().and_then(|d| d.graph.node(t.pipe)).and_then(|n| params(&n.kind)).map(|p| p.pipeline.takes.len());
                    let before = takes_in(self);
                    let made = self
                        .dive
                        .last()
                        .and_then(|d| d.graph.node(t.pipe))
                        .and_then(|n| params(&n.kind))
                        .map(|p| p.pipeline.made.iter().filter(|m| m.name == "FLUX.1 [schnell]" && m.picked).count());
                    if made != Some(1) {
                        fail(format!("the step's result is not in its gallery, picked ({made:?})"));
                    }
                    // "Pop out": a Result node of it, IN HERE (the click's
                    // route), which a paste outside turns into a Load.
                    let k = self
                        .dive
                        .last()
                        .and_then(|d| d.graph.node(t.pipe))
                        .and_then(|n| params(&n.kind))
                        .and_then(|p| p.pipeline.made.iter().position(|m| m.name == "FLUX.1 [schnell]"))
                        .unwrap();
                    let loads = |me: &Self| {
                        me.dive.last().map_or(0, |d| d.graph.nodes.values().filter(|n| matches!(n.kind, NodeKind::Read { .. })).count())
                    };
                    let had = loads(self);
                    let owner = t.pipe;
                    let by = self.egraph.nodes.iter().find(|(_, n)| matches!(&n.kind, NodeKind::GenAiStep(Op::Generate { .. }))).map(|(id, _)| *id).unwrap();
                    if !self.genai_pop_out(owner, by, k) {
                        fail("pop out did nothing".into());
                    }
                    let popped: Vec<u64> = self
                        .egraph
                        .nodes
                        .iter()
                        .filter(|(_, n)| matches!(n.kind, NodeKind::GenAiStep(Op::Result { .. })))
                        .map(|(id, _)| *id)
                        .collect();
                    if popped.len() != 1 || self.selected != popped {
                        fail("pop out did not make one selected Result node inside the pipeline".into());
                    }
                    if loads(self) != had {
                        fail("pop out put a Load in the outer graph".into());
                    }
                    // Its file is the model's result, and it plans free.
                    let live = Pipeline { steps: from_editor(&self.egraph), takes: vec![], take: 0, ins: vec![], made: vec![] };
                    let ri = live.steps.iter().position(|s| matches!(s.op, Op::Result { .. })).unwrap();
                    if self.genai_step_result(owner, ri, &live.steps[ri].op).is_none() {
                        fail("a popped-out Result node has no file".into());
                    }
                    // Copied outside it is a Load of the same file.
                    let mut outer = crate::editor::EditorGraph::default();
                    let rid = outer.add(self.egraph.node(popped[0]).unwrap().kind.clone(), egui::Pos2::ZERO);
                    convert_pasted(&mut outer, &[rid], false, &mut 900);
                    let want = self.genai_step_result(owner, ri, &live.steps[ri].op).map(|(_, p)| p.to_string_lossy().into_owned());
                    if !matches!(&outer.node(rid).unwrap().kind, NodeKind::Read { path, .. } if Some(path) == want.as_ref()) {
                        fail("a Result node pasted outside is not a Load of its file".into());
                    }
                    // And back in, a Result again.
                    convert_pasted(&mut outer, &[rid], true, &mut 900);
                    if !matches!(outer.node(rid).unwrap().kind, NodeKind::GenAiStep(Op::Result { .. })) {
                        fail("a Load of a result pasted inside is not a Result node".into());
                    }
                    // Out of the way of the stages below.
                    self.egraph.remove(popped[0]);
                    self.selected.clear();
                    let submits = t.fake.as_ref().unwrap().submits();
                    if submits != 1 {
                        fail(format!("a step's cached run sent {} request(s)", submits - 1));
                    }
                    let owner = t.pipe;
                    self.genai_in_comp(|me| me.genai_action(owner, Action::Dismiss));
                    t.before = before.map(|n| n as f32);
                    // A comp node AFTER the model works on its result: a
                    // Mult at a half, viewed in here, is half the grey card.
                    let schnell = self
                        .egraph
                        .nodes
                        .iter()
                        .find(|(_, n)| matches!(&n.kind, NodeKind::GenAiStep(Op::Generate { model, .. }) if model == "fal/flux-schnell"))
                        .map(|(id, _)| *id)
                        .unwrap();
                    let half = NodeKind::Mult(engine::graph::MultParams { value: [0.5; 3], ..Default::default() });
                    let m = self.egraph.add(half, egui::pos2(300.0, 300.0));
                    self.egraph.connect(m, 0, schnell);
                    self.egraph.view = Some(m);
                    t.node = m;
                    next(&mut t, 86);
                }
                _ => {}
            },
            86 => {
                if let Some(v) = stable(self, &mut t) {
                    let want = genai::image::srgb_decode(fake::GREY as f32 / 255.0) * 0.5;
                    if (v - want).abs() > 0.01 {
                        fail(format!("a Mult after the model reads {v:.4} inside, expected {want:.4} (half its result)"));
                    }
                    // And the pipeline's own run sends it: Output reads the
                    // Mult, the model is cached, nothing is billed.
                    let out = self
                        .egraph
                        .nodes
                        .iter()
                        .find(|(_, n)| matches!(n.kind, NodeKind::GenAiStep(Op::Output)))
                        .map(|(id, _)| *id)
                        .unwrap();
                    self.egraph.edges.retain(|e| e.0 != out);
                    self.egraph.connect(out, 0, t.node);
                    let owner = t.pipe;
                    self.genai_in_comp(|me| me.genai_action(owner, Action::Prepare));
                    next(&mut t, 87);
                }
            }
            87 => match self.jobs.genai.run.as_ref().map(|r| &r.phase) {
                Some(Phase::Failed(e)) => fail(format!("a run through a comp node after a model failed: {e}")),
                Some(Phase::Ready { .. }) => fail("a comp node after a cached model asked to be paid for".into()),
                Some(Phase::Done(_)) => {
                    let submits = t.fake.as_ref().unwrap().submits();
                    if submits != 1 {
                        fail(format!("a comp node after a model sent {} request(s)", submits - 1));
                    }
                    // A PROMPT GROUP: schnell on a backdrop with a group
                    // node carrying the same words, its own prompt wire
                    // cut. The group feeds it, so it is the request it
                    // always was: cached, free, straight through.
                    let owner = t.pipe;
                    self.genai_in_comp(|me| me.genai_action(owner, Action::Dismiss));
                    let schnell = self
                        .egraph
                        .nodes
                        .iter()
                        .find(|(_, n)| matches!(&n.kind, NodeKind::GenAiStep(Op::Generate { model, .. }) if model == "fal/flux-schnell"))
                        .map(|(id, _)| *id)
                        .unwrap();
                    self.egraph.edges.retain(|e| !(e.0 == schnell && e.1 == 0));
                    let head = Op::Group { text: "an 18% grey card".into(), members: vec![], size: genai::pipeline::default_bubble() };
                    // Far from every other node, so only what is fitted
                    // into its bubble is in it.
                    let gnode = self.egraph.add(NodeKind::GenAiStep(head), egui::pos2(-5000.0, 300.0));
                    // And a second model on the backdrop that has never
                    // run (FLUX dev): the two go as ONE run, one price.
                    let dev = Op::Generate { model: "fal/flux-dev".into(), seed: 4242, opts: Opts::default() };
                    let dnode = self.egraph.add(NodeKind::GenAiStep(dev), egui::pos2(-300.0, 500.0));
                    let at = egui::pos2(-4900.0, 450.0);
                    self.egraph.node_mut(schnell).unwrap().pos = at;
                    self.egraph.node_mut(dnode).unwrap().pos = at + egui::vec2(160.0, 0.0);
                    if bubble_members(&self.egraph, gnode).len() != 2 {
                        fail("two models placed in a prompt group's bubble are not its members".into());
                    }
                    let g = self.egraph.nodes.iter().filter(|(_, n)| is_step(&n.kind)).position(|(id, _)| *id == gnode).unwrap();
                    self.genai_in_comp(|me| me.genai_action(owner, Action::PrepareGroup(g)));
                    next(&mut t, 88);
                }
                _ => {}
            },
            88 => match self.jobs.genai.run.as_ref().map(|r| &r.phase) {
                Some(Phase::Failed(e)) => fail(format!("a prompt group's run failed: {e}")),
                // One price for the group: only the model that has never
                // run is billed. Pay it, once.
                Some(Phase::Ready { plan, .. }) => {
                    let r = self.jobs.genai.run.as_ref().unwrap();
                    let billed = plan.billed(&r.pipeline).len() + r.more.iter().map(|(p, plan, _)| plan.billed(p).len()).sum::<usize>();
                    if (billed, r.more.len()) != (1, 1) {
                        fail(format!("a group of a cached and a new model bills {billed} request(s) over {} extra run(s); expected 1 and 1", r.more.len()));
                    }
                    let owner = t.pipe;
                    self.genai_in_comp(|me| me.genai_action(owner, Action::Confirm));
                    if matches!(self.jobs.genai.run.as_ref().map(|r| &r.phase), Some(Phase::Ready { .. })) {
                        fail("pay & run on a prompt group did nothing".into());
                    }
                }
                Some(Phase::Done(words)) if !self.jobs.genai.background.iter().any(|r| r.active()) => {
                    if !words.contains("2 models ran") {
                        fail(format!("a prompt group's run ended with \"{words}\""));
                    }
                    let fake = t.fake.as_ref().unwrap();
                    if (fake.submits(), fake.fanned()) != (1, 3) {
                        fail(format!(
                            "a prompt group left {} + {} request(s); expected 1 + 3 (schnell cached, dev sent once)",
                            fake.submits(),
                            fake.fanned()
                        ));
                    }
                    // Each model's result is in ITS gallery.
                    let made = |me: &Self, name: &str| {
                        me.dive
                            .last()
                            .and_then(|d| d.graph.node(t.pipe))
                            .and_then(|n| params(&n.kind))
                            .map_or(0, |p| p.pipeline.made.iter().filter(|m| m.name == name && m.picked).count())
                    };
                    if (made(self, "FLUX.1 [schnell]"), made(self, "FLUX.1 [dev]")) != (1, 1) {
                        fail("a prompt group's results are not in its models' galleries".into());
                    }
                    let before = t.before.map(|n| n as usize);
                    let owner = t.pipe;
                    self.genai_in_comp(|me| me.genai_action(owner, Action::Dismiss));
                    self.dive_out().unwrap_or_else(|e| fail(format!("the pipeline would not close: {e}")));
                    let after = self.egraph.node(t.pipe).and_then(|n| params(&n.kind)).map(|p| p.pipeline.takes.len());
                    // The step's own run made none; the pipeline's made one.
                    if after != before.map(|n| n + 1) {
                        fail(format!("takes went {before:?} -> {after:?}; expected one more, from the pipeline's run"));
                    }
                    if self.egraph.nodes.keys().any(|id| *id >= SHAPE_IDS) {
                        fail("a stand-in was left in the comp".into());
                    }
                    if clip_ok() {
                        // A clip model: the plate as the clip AND the matte
                        // (any picture is a matte), half a second of it.
                        let entry = crate::editor::node_catalog()
                            .into_iter()
                            .find(|e| e.label == "LTX 2.3 video inpaint")
                            .unwrap_or_else(|| fail("no LTX 2.3 video inpaint in the add menu".into()));
                        self.next_read_slot += 1;
                        let mut kind = (entry.make)(self.next_read_slot - 1);
                        if let Some(p) = params_mut(&mut kind) {
                            p.pipeline.set_clip_seconds(0.5);
                            for s in &mut p.pipeline.steps {
                                if let Op::Prompt { text } = &mut s.op {
                                    *text = "empty street".into();
                                }
                            }
                        }
                        let read = self.egraph.input_of(t.pipe, 0).unwrap();
                        let v = self.egraph.add(kind, egui::pos2(360.0, 600.0));
                        self.egraph.connect(v, 0, read);
                        self.egraph.connect(v, 1, read);
                        self.timeline_pos = 0;
                        self.genai_action(v, Action::Prepare);
                        t.node = v;
                        next(&mut t, 9);
                        self.test.genai = Some(t);
                        return;
                    }
                    println!(
                        "GENAI TEST PASS: a local pipeline captured the plate at the playhead and \
                         played it back through the node within the 8-bit round trip; a fal \
                         pipeline with its prompt inside (no prompt input) stopped at a $0.003 quote with nothing sent, submitted exactly \
                         once on pay & run, showed the returned grey card in the working space (its prompt kept on the take, in meta.json and inside the PNG), \
                         and a re-run of the unchanged pipeline was a cache hit that sent nothing; \
                         one-model nodes from the add menu are named for their model, refuse to \
                         run below an un-run model, and key a typed prompt as the same request; \
                         the pipeline opens as a graph of step nodes with one Input per node input \
                         (none in the menu, a removed one restored), and a step added there comes \
                         back out as a step; a model step run from its own node inside \
                         is a cache hit that lands no take, a Mult after it works on its result, \
                         and a prompt group feeds the model on its backdrop the same request"
                    );
                    std::process::exit(0);
                }
                _ => {}
            },
            9 => match self.jobs.genai.run.as_ref().map(|r| &r.phase) {
                Some(Phase::Failed(e)) => fail(format!("the clip run failed before the quote: {e}")),
                Some(Phase::Ready { inputs, .. }) => {
                    let (Some(c), Some(m)) = (inputs.clips.get(&0), inputs.clips.get(&1)) else {
                        fail("the clip run captured no clip or no matte clip".into())
                    };
                    let want = (0.5 * self.fps).round() as u32;
                    if c.frames != want || m.frames != want || (c.w, c.h) != (m.w, m.h) {
                        fail(format!("clip {}x{} x{}, matte {}x{} x{}, expected {want} frames each, same size",
                            c.w, c.h, c.frames, m.w, m.h, m.frames));
                    }
                    if c.w.min(c.h) > CLIP_SHORT || c.w % 2 != 0 || c.h % 2 != 0 {
                        fail(format!("the clip is {}x{}: over {CLIP_SHORT} px short side, or odd", c.w, c.h));
                    }
                    #[cfg(feature = "movie")]
                    {
                        let f = std::env::temp_dir().join(format!("wobble-test-genai-clip-{}.mp4", std::process::id()));
                        let _ = std::fs::write(&f, &c.bytes);
                        let n = engine::decode::ExrDecoder::frame_count(&engine::movie::MovieDecoder::default(), &f);
                        let _ = std::fs::remove_file(&f);
                        if n.as_ref().ok() != Some(&(want as u64)) {
                            fail(format!("the clip's mp4 decodes to {n:?} frames, expected {want}"));
                        }
                    }
                    let submits = t.fake.as_ref().unwrap().submits();
                    if submits != 1 {
                        fail(format!("the clip run submitted {} request(s) before pay & run", submits - 1));
                    }
                    println!(
                        "GENAI TEST PASS: local, remote, cached, one-model, dive and run-a-step-inside stages as before; \
                         an LTX video inpaint node captured {want} frames of the plate and of its \
                         matte from the playhead, encoded them as a {}x{} mp4 that decodes back \
                         to {want} frames, and stopped at the quote with nothing sent",
                        c.w, c.h
                    );
                    std::process::exit(0);
                }
                _ => {}
            },
            _ => {}
        }
        self.test.genai = Some(t);
    }

    pub(crate) fn genai_state_words(&self) -> String {
        match self.jobs.genai.run.as_ref().map(|r| &r.phase) {
            None if self.jobs.genai.background.iter().any(|r| r.active()) => "running".into(),
            None => "none".into(),
            Some(Phase::Capturing { todo, .. }) => format!("capturing {todo:?}, bake {}", self.graph_bake.is_some()),
            Some(Phase::Quoting { .. }) => "quoting".into(),
            Some(Phase::Ready { .. }) => "ready".into(),
            Some(Phase::Running { .. }) => "running".into(),
            Some(Phase::Failed(e)) => format!("failed: {e}"),
            Some(Phase::Done(s)) => format!("done: {s}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn kind() -> NodeKind {
        NodeKind::GenAi(GenAiParams::new(0))
    }

    #[test]
    fn a_2k_clip_frame_comes_out_at_720_and_even() {
        let px = vec![0.18f32; 2048 * 1080 * 4];
        let (rgb, w, h) = super::clip_frame(&px, 2048, 1080, true);
        assert_eq!((w, h), (1364, 720));
        assert_eq!(rgb.len(), (w * h * 3) as usize);
        let want = (genai::image::srgb_encode(0.18) * 255.0 + 0.5) as u8;
        assert!(rgb.iter().all(|&v| v == want));
        // Smaller than the cap: kept, cut to even.
        let (_, w, h) = super::clip_frame(&vec![0.5; 513 * 289 * 4], 513, 289, false);
        assert_eq!((w, h), (512, 288));
    }

    #[test]
    fn the_dive_round_trips_the_pipeline() {
        let NodeKind::GenAi(p) = kind() else { unreachable!() };
        let g = to_editor(&p.pipeline);
        // prompt, generate, output, the image and matte Inputs, two
        // wires, spread out of the face.
        assert_eq!(g.nodes.len(), 5);
        assert_eq!(g.edges.len(), 2);
        assert!(g.nodes.values().any(|n| n.pos.x.abs() > 1.5 || n.pos.y.abs() > 1.5));
        let back = from_editor(&g);
        assert_eq!(back.len(), 5);
        for (a, b) in back.iter().zip(&p.pipeline.steps) {
            assert_eq!((&a.op, &a.inputs), (&b.op, &b.inputs));
        }
        // Graph positions survive a second trip untouched.
        let mut pl = p.pipeline.clone();
        pl.steps = back.clone();
        assert_eq!(from_editor(&to_editor(&pl)), back);
    }

    #[test]
    fn coming_out_drops_a_wire_of_the_wrong_pipe() {
        let NodeKind::GenAi(p) = kind() else { unreachable!() };
        let mut g = to_editor(&p.pipeline);
        // Ids are step + 1: the prompt's text into Output's image port.
        g.edges.retain(|e| e.0 != 3);
        g.edges.push((3, 0, 1));
        let back = from_editor(&g);
        assert_eq!(back[2].inputs, vec![None]);
    }

    #[test]
    fn an_old_setup_s_prompt_and_second_picture_move_onto_the_bar() {
        use crate::editor::EditorGraph;
        // Old fixed inputs: image 0, matte 1, prompt 2, second 3.
        let old = r#"{"steps":[
            {"op":{"op":"prompt_in"},"at":[0,0]},
            {"op":{"op":"reference"},"at":[0,0]},
            {"op":{"op":"second"},"at":[0,0]},
            {"op":{"op":"generate","model":"fal/nano-banana-pro-edit-ref","seed":1},"at":[0,0],"inputs":[0,1,2]},
            {"op":{"op":"output"},"at":[0,0],"inputs":[3]}]}"#;
        let pl: Pipeline = serde_json::from_str(old).unwrap();
        let mut g = EditorGraph::default();
        let gen = g.add(NodeKind::GenAi(GenAiParams { pipeline: pl, ..GenAiParams::new(0) }), egui::pos2(0.0, 0.0));
        let (img, sec) = (g.add(NodeKind::Mask, egui::pos2(0.0, 0.0)), g.add(NodeKind::Mask, egui::pos2(0.0, 0.0)));
        let text = g.add(NodeKind::Prompt(engine::graph::PromptParams { text: "at dusk".into() }), egui::pos2(0.0, 0.0));
        g.edges.extend([(gen, 0, img), (gen, 2, text), (gen, 3, sec)]);
        assert_eq!(migrate_inputs(&mut g), 1);
        let NodeKind::GenAi(p) = &g.node(gen).unwrap().kind else { unreachable!() };
        assert_eq!(p.pipeline.ins, vec![genai::InKind::Image, genai::InKind::Matte, genai::InKind::Image]);
        assert_eq!(g.input_of(gen, 0), Some(img));
        assert_eq!(g.input_of(gen, 2), Some(sec), "the second picture's wire moved to its input");
        assert_eq!(g.edges.iter().filter(|e| e.0 == gen).count(), 2, "the prompt wire is gone");
        assert!(matches!(&p.pipeline.steps[0].op, Op::Prompt { text } if text == "at dusk"), "its text moved inside");
        assert!((0..3).all(|k| g.node(gen).unwrap().kind.input_kind(k) != engine::graph::PortKind::Text));
        assert_eq!(migrate_inputs(&mut g), 0, "once");
        // Removing the matte slides the second picture's wire down.
        assert!(remove_input(&mut g, gen, 1));
        assert_eq!(g.input_of(gen, 1), Some(sec));
        // Two pictures: the first can go; then the last one cannot.
        assert!(remove_input(&mut g, gen, 0));
        assert_eq!(g.input_of(gen, 0), Some(sec));
        assert!(!remove_input(&mut g, gen, 0), "the last picture stays");
    }

    #[test]
    fn a_prompt_group_is_its_bubble_and_survives_the_dive() {
        // Two models and a group node on one backdrop; a third model off it.
        let mut pl = Pipeline::bare(vec![genai::InKind::Image, genai::InKind::Matte]);
        let gen = |pl: &mut Pipeline, id: &str| pl.push(Op::Generate { model: id.into(), seed: 1, opts: Opts::default() }, [0.0, 0.0]);
        let (a, b, c) = (gen(&mut pl, "fal/flux-kontext-pro"), gen(&mut pl, "fal/flux-schnell"), gen(&mut pl, "fal/esrgan"));
        // The models start far apart, none of them in the bubble.
        for (k, i) in [a, b, c].into_iter().enumerate() {
            pl.steps[i].at = [3000.0 + 900.0 * k as f32, 2000.0];
        }
        let grp = pl.push(
            Op::Group { text: "at dusk".into(), members: vec![a, b], size: genai::pipeline::default_bubble() },
            [0.0, 0.0],
        );
        let img = pl.input_step(0).unwrap();
        assert!(pl.connect(img, grp, 1));
        // In: no backdrop; the bubble has grown over its two members.
        let g = to_editor(&pl);
        let id = |i: usize| i as u64 + 1;
        assert!(g.groups.is_empty(), "a prompt group is not a backdrop");
        let mut on = bubble_members(&g, id(grp));
        on.sort_unstable();
        assert_eq!(on, vec![id(a), id(b)]);
        // Out: the same membership, read back off the bubble.
        let back = from_editor(&g);
        assert!(matches!(&back[grp].op, Op::Group { members, .. } if *members == vec![a, b]));
        // A model dragged into the bubble joins; one dragged out leaves.
        let mut g2 = g.clone();
        let inside = g2.node(id(b)).unwrap().pos + egui::vec2(0.0, 40.0);
        g2.node_mut(id(c)).unwrap().pos = inside;
        g2.node_mut(id(a)).unwrap().pos = egui::pos2(-9000.0, -9000.0);
        let back = from_editor(&g2);
        // The outline is the Prompt node's bubble: closed, with a tail
        // hanging below the box.
        let r = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(400.0, 300.0));
        let pts = bubble_outline(r, 30.0, 40.0);
        assert!(pts.iter().any(|p| p.y > r.bottom() + 30.0), "it has a tail");
        assert!(pts.iter().all(|p| r.expand2(egui::vec2(0.5, 41.0)).contains(*p)));
        assert!(matches!(&back[grp].op, Op::Group { members, .. } if *members == vec![b, c]));
        // And a run walks the group's inputs into its models.
        let run = Pipeline { steps: back, ..pl.clone() }.expand_groups();
        assert_eq!(run.steps[b].inputs.len(), 1);
        assert!(run.steps[b].inputs[0].is_some(), "the group's prompt reached the text-to-image model");
        assert_eq!(run.steps[c].inputs, vec![Some(img)], "the group's picture reached the upscaler");
        assert_eq!(run.steps[a].inputs, vec![None, None], "off the backdrop, out of the group");
    }

    #[test]
    fn a_take_at_another_frame_rate_gets_one_retime_below_the_node() {
        use crate::editor::EditorGraph;
        let mut g = EditorGraph::default();
        let gen = g.add(kind(), egui::pos2(0.0, 0.0));
        let below = g.add(NodeKind::Mask, egui::pos2(0.0, 300.0));
        g.edges.push((below, 0, gen));
        g.view = Some(gen);
        // 24 fps back in a 24 fps comp: nothing to fix, nothing added.
        assert_eq!(conform_node(&mut g, gen, 1.0, 1231), None);
        // 30 fps in a 24 fps comp: a Speed at 1.25, anchored where the
        // take starts, between the node and what read it.
        let c = conform_node(&mut g, gen, 1.25, 1231).unwrap();
        assert!(matches!(&g.node(c).unwrap().kind, NodeKind::Speed(p) if p.speed == 1.25 && p.anchor == 1231.0));
        assert_eq!((g.input_of(c, 0), g.input_of(below, 0), g.view), (Some(gen), Some(c), Some(c)));
        assert_eq!(crate::ranges::time_shift(&g.node(c).unwrap().kind, (1231, 1380)), Some((1231, 1350)), "150 frames at 30 fps are 120 at 24");
        // The next take updates it; it is never doubled.
        assert_eq!(conform_node(&mut g, gen, 1.25, 1001), Some(c));
        assert!(matches!(&g.node(c).unwrap().kind, NodeKind::Speed(p) if p.anchor == 1001.0));
        assert_eq!(g.nodes.len(), 3);
        // A take at the comp's rate sets it to do nothing.
        conform_node(&mut g, gen, 1.0, 1001);
        assert!(matches!(&g.node(c).unwrap().kind, NodeKind::Speed(p) if p.speed == 1.0));
    }

    #[test]
    fn every_step_kind_is_in_the_dive_menu_and_no_model_twice() {
        let e = step_entries();
        for want in ["Prompt", "Text Template", "ComfyUI", "Output"] {
            assert!(e.iter().any(|(l, _)| *l == want), "{want}");
        }
        // The node's inputs are inside already, one each: never offered.
        assert!(!e.iter().any(|(_, op)| matches!(
            op,
            Op::Input { .. } | Op::PromptIn | Op::Reference | Op::Matte | Op::Second | Op::ClipIn { .. } | Op::MatteClip
        )));
        let mut labels: Vec<_> = e.iter().map(|(l, _)| *l).collect();
        labels.sort();
        labels.dedup();
        assert_eq!(labels.len(), e.len());
        // The menu draws a submenu per RUN of a group: a group split in two
        // would show up as two submenus of the same name.
        let mut runs: Vec<&str> = e.iter().filter_map(|(_, op)| step_group(op)).collect();
        runs.dedup();
        let mut unique = runs.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(runs.len(), unique.len(), "{runs:?}");
    }

    fn view(state: ViewState) -> View {
        View {
            route: Route::Relay,
            bill: Ok("wobble credits · tester · $12.50".into()),
            fal: None,
            relay: Some(Origin::File),
            comfy_url: config::COMFY_URL.into(),
            state,
            steps: BTreeMap::new(),
            busy_elsewhere: false,
            wired: vec![true, false],
            gallery: vec![],
            sheet: vec![],
            conform: None,
            elapsed: BTreeMap::new(),
            run_secs: 0.0,
            to_step: None,
            step_ids: vec![],
            take_missing: true,
            fps: 24.0,
            texts: BTreeMap::new(),
            local: LocalView::default(),
        }
    }

    /// Without `commerce`, the confirm is what starts a run: its Run
    /// confirms, its Cancel cancels, and showing it does neither.
    #[cfg(not(feature = "commerce"))]
    #[test]
    fn the_confirm_runs_or_cancels_on_a_click() {
        let v = view(ViewState::Ready {
            quote: Ok(Quote { items: vec![], balance_usd: None }),
            billed: 1,
            stale: false,
            what: vec!["FLUX.1 [dev]".into()],
        });
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0));
        let frame = |ctx: &egui::Context, events: Vec<egui::Event>| {
            let raw = egui::RawInput { screen_rect: Some(screen), events, ..Default::default() };
            let mut act = None;
            let _ = ctx.run_ui(raw, |ui| {
                act = run_ui(ui, &v, &[], "the pipeline", || Action::Prepare, || Action::Cancel, || Action::Dismiss);
            });
            act
        };
        for (id, confirms) in [("genai-confirm-go", true), ("genai-confirm-cancel", false)] {
            let ctx = egui::Context::default();
            for _ in 0..3 {
                assert!(frame(&ctx, vec![]).is_none(), "the confirm acted by itself");
            }
            let (r, _) = crate::widgets::noted_rect(&ctx, egui::Id::new(id)).expect("the confirm was not drawn");
            let pos = r.center();
            let button = |pressed| egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: Default::default(),
            };
            let mut got = frame(&ctx, vec![egui::Event::PointerMoved(pos)]);
            got = got.or(frame(&ctx, vec![button(true)]));
            got = got.or(frame(&ctx, vec![button(false)]));
            assert!(
                if confirms { matches!(got, Some(Action::Confirm)) } else { matches!(got, Some(Action::Cancel)) },
                "{id} did the wrong thing"
            );
        }
    }

    /// The panel must FIT its tiles (CLAUDE.md: a row pushed into the
    /// tile's scroll area cannot be clicked). Measured at its worst: the
    /// tallest step (a text-to-image model tagged non-commercial, with its
    /// size slider and extra field), a quote waiting to be paid, a
    /// missing-take warning and five takes — with the keys section shut,
    /// and again with it OPEN, because opening it must not push "pay & run"
    /// off the tile.
    #[test]
    fn the_panel_fits_the_tiles_it_asks_for() {
        let span = |n: usize| crate::widgets::TILE * n as f32 + crate::widgets::TILE_GAP * (n as f32 - 1.0);
        let (w, hgt) = (span(TILES) - 14.0, span(TILE_ROWS) - 14.0 - 22.0);
        // The free-form pipeline, and the busiest one-model node (prompt,
        // image AND matte inputs).
        for (keys_open, model) in [(false, None), (true, None), (false, Some("fal/gpt-image-2-inpaint"))] {
            let mut p = match model {
                Some(id) => GenAiParams::for_model(0, id),
                None => GenAiParams::new(0),
            };
            if model.is_none() {
                p.pipeline.set_model(1, "fal/flux-dev");
            }
            for k in 0..5 {
                p.pipeline.takes.push(genai::Take {
                    key: format!("k{k}"),
                    file: "result.png".into(),
                    tick: 1001,
                    commercial: k % 2 == 0,
                    usd: Some(0.025),
                    label: "flux dev: a moth on a lamp at night, rain".into(),
                    when: 0,
                    data: false,
                    // Long enough to wrap: the prompt readout must not
                    // push the panel off its tiles.
                    prompt: "a moth on a lamp at night, rain on the glass, ".repeat(8),
                });
            }
            let quote = Ok(Quote {
                items: vec![Some(service::Price { usd: 0.025, exact: true, note: "per image".into() })],
                balance_usd: Some(12.5),
            });
            let v = view(ViewState::Ready { quote, billed: 1, stale: true, what: vec!["FLUX.1 [dev]".into()] });
            let over = std::cell::Cell::new(0.0f32);
            let wide = std::cell::Cell::new(0.0f32);
            let shot = crate::snapshot::shoot(w, hgt, |ui| {
                // Select the model step, and open (or not) the keys.
                innards::select(ui.ctx(), 1, 1);
                let id = egui::Id::new(("genai-keys", 1u64));
                let mut st = egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, false);
                st.set_open(keys_open);
                st.store(ui.ctx());
                let out = egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                    let _ = panel(ui, 1, &mut p, &v);
                });
                over.set(out.content_size.y - out.inner_rect.height());
                wide.set(out.content_size.x - out.inner_rect.width());
            });
            shot.save(match (keys_open, model) {
                (_, Some(_)) => "genai-panel-model",
                (true, _) => "genai-panel-keys",
                _ => "genai-panel",
            });
            assert!(
                over.get() <= 0.5,
                "the panel (keys open: {keys_open}) overflows its tiles by {}pt",
                over.get()
            );
            assert!(wide.get() <= 0.5, "the panel overflows sideways by {}pt", wide.get());
        }
    }

    /// The panel as it really draws, text and all, to
    /// `target/genai-panel-gpu.png`: `cargo test -p app genai_panel_render
    /// -- --ignored`.
    /// `genai_model_panel_render` draws the one-model panels with the most
    /// settings (Seedance 2.5 reference, Wan 2.7 edit) to
    /// `target/genai-model-<n>.png`.
    #[test]
    #[ignore]
    fn genai_model_panel_render() {
        let span = |n: usize| crate::widgets::TILE * n as f32 + crate::widgets::TILE_GAP * (n as f32 - 1.0);
        for (k, id) in ["fal/seedance-2.5-reference", "fal/wan-2.7-video-edit"].into_iter().enumerate() {
            let mut p = GenAiParams::for_model(0, id);
            let v = view(ViewState::Idle);
            let name: &'static str = if k == 0 { "genai-model-0" } else { "genai-model-1" };
            let out = crate::uishot::render(name, span(TILES), span(TILE_ROWS), 2.0, 4, |ui, _| {
                let _ = panel(ui, 1, &mut p, &v);
            });
            println!("{:?}", out.map(|p| p.display().to_string()));
        }
    }

    /// `genai_step_panel_render` draws a model step's panel inside the
    /// pipeline in its three run states (idle, priced, running), with a
    /// gallery, to `target/genai-step-<n>.png`.
    #[test]
    #[ignore]
    fn genai_step_panel_render() {
        let span = |n: usize| crate::widgets::TILE * n as f32 + crate::widgets::TILE_GAP * (n as f32 - 1.0);
        let quote = Ok(Quote {
            items: vec![Some(service::Price { usd: 0.2, exact: true, note: "2 s".into() })],
            balance_usd: None,
        });
        let states = [
            ViewState::Idle,
            ViewState::Ready { quote, billed: 1, stale: false, what: vec!["Wan 2.7 video edit".into()] },
            ViewState::Running,
        ];
        for (k, state) in states.into_iter().enumerate() {
            let mut v = view(state);
            v.step_ids = vec![7];
            v.to_step = Some(0);
            v.steps.insert(0, StepState::Running);
            v.elapsed.insert(0, 72.0);
            v.run_secs = 80.0;
            v.gallery = (0..3)
                .map(|k| Shot { k, path: format!("/nowhere/{k}/result.png").into(), picked: k == 2, when: 0, usd: Some(0.2), here: false })
                .collect();
            let mut op = Op::Generate { model: "fal/wan-2.7-video-edit".into(), seed: 1, opts: Opts::default() };
            let name: &'static str = ["genai-step-0", "genai-step-1", "genai-step-2"][k];
            let out = crate::uishot::render(name, span(1), span(3), 2.0, 4, |ui, _| {
                let _ = step_panel(ui, 7, &mut op, &v);
            });
            println!("{:?}", out.map(|p| p.display().to_string()));
        }
    }

    #[test]
    #[ignore]
    fn genai_panel_render() {
        let span = |n: usize| crate::widgets::TILE * n as f32 + crate::widgets::TILE_GAP * (n as f32 - 1.0);
        let mut p = GenAiParams::new(0);
        p.pipeline.set_model(1, "fal/flux-dev");
        if let Op::Prompt { text } = &mut p.pipeline.steps[0].op {
            *text = "a moth on a lamp at night, rain on the glass".into();
        }
        for (k, c) in [(0, true), (1, false)] {
            p.pipeline.takes.push(genai::Take {
                key: format!("k{k}"),
                file: "result.png".into(),
                tick: 1001,
                commercial: c,
                usd: Some(0.025),
                label: "flux dev: a moth on a lamp".into(),
                when: 0,
                data: false,
                prompt: String::new(),
            });
        }
        let quote = Ok(Quote {
            items: vec![Some(service::Price { usd: 0.025, exact: true, note: "per image".into() })],
            balance_usd: Some(12.5),
        });
        let v = view(ViewState::Ready { quote, billed: 1, stale: false, what: vec!["FLUX.1 [dev]".into()] });
        let out = crate::uishot::render("genai-panel-gpu", span(TILES), span(TILE_ROWS), 2.0, 4, |ui, _| {
            innards::select(ui.ctx(), 1, 1);
            let _ = panel(ui, 1, &mut p, &v);
        });
        match out {
            Some(path) => println!("wrote {}", path.display()),
            None => println!("SKIP: no GPU adapter"),
        }
    }
}
