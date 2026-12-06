//! Particles' app half: the owner's panel and presets, the panel of every
//! node inside its graph, the round trip between a `ParticleGraph` and the
//! editor graph a dive swaps in, the glyph and the demo comp. The params,
//! the graph and the simulation are `engine::nodes::particles` /
//! `engine::particlegpu`.
//!
//! The owner's numbers are `particles.<name>` on `Channel::Custom` (the
//! Plasma precedent). The numbers INSIDE the graph are authored data, not
//! channels: a dive drops inner curves (as an SDF's does), so offering a
//! key dot there would be a promise the dive breaks.

use crate::anim::{self, Channel};
use crate::editor::{self, EditorGraph};
use crate::rgbslider::RgbSpec;
use crate::widgets::{self, HudSlider, RowCtx};
use egui::{Color32, Painter, Pos2, Stroke};
use engine::color::{primaries_matrix, Colorspace, Primaries};
use engine::graph::{NodeKind, PNode, ParticlesParams};
use engine::nodes::particles::{
    EmitParams, EmitShape, Force, ForceKind, KillShape, ParticleGraph, RenderBlend, RenderMode, RenderParams, AUTHORED_CENTRE, FieldMode, MAX_RAMP, PARTICLE_INPUTS, PREFIX, PRESETS,
};

pub const TILES: usize = 2;

pub fn chan(name: &str) -> Channel {
    Channel::Custom(anim::intern(&format!("{PREFIX}{name}")))
}

/// The owner's numbers, then its graph's Sliders, all `particles.<name>`.
pub fn dyn_channels(p: &ParticlesParams) -> Vec<Channel> {
    let mut v: Vec<Channel> = ParticlesParams::names().iter().map(|n| chan(n)).collect();
    v.extend(p.slider_names().iter().map(|n| chan(n)));
    v
}

/// The comp's last frame, kept by the app: how far an animated Slider is
/// sampled (with the playhead and the curve's last key), so the samples —
/// and the sim's hash — do not move frame to frame.
pub static COMP_END: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);

/// Sample every keyed Slider channel a frame each from the sim's origin
/// into `p.samples`, for the step kernel to read per frame. Done where the
/// engine graph is built (the TimeRemap precedent): a sim cannot ask for
/// a curve at a frame it is simulating. The end is rounded up to 256
/// frames so a playhead past the comp re-samples rarely.
pub fn sample_sliders(p: &mut ParticlesParams, anim: &std::collections::BTreeMap<Channel, anim::AnimCurve>, t: Option<f32>) {
    p.samples.clear();
    let names = p.slider_names();
    if names.is_empty() {
        return;
    }
    let origin = p.origin();
    for name in names {
        let Some(c) = anim.get(&chan(&name)).filter(|c| !c.keys.is_empty() || c.noise.is_some()) else { continue };
        let last_key = c.keys.iter().map(|k| k.frame as i64).max().unwrap_or(origin);
        let want = COMP_END
            .load(std::sync::atomic::Ordering::Relaxed)
            .max(t.map_or(0, |t| t.ceil() as i64))
            .max(last_key)
            .max(origin + 1);
        let end = origin + ((want - origin) + 255) / 256 * 256;
        let n = (end - origin + 1).clamp(1, engine::nodes::particles::MAX_ANIM_FRAMES as i64);
        let now = p.get(&name).unwrap_or(0.0);
        let v: Vec<f32> = (0..n).map(|k| c.eval_at((origin + k) as f32).unwrap_or(now)).collect();
        p.samples.insert(name, v);
    }
}

pub fn get(p: &ParticlesParams, ch: Channel) -> Option<f32> {
    match ch {
        Channel::Custom(i) => p.get(anim::interned(i).strip_prefix(PREFIX)?),
        _ => None,
    }
}

pub fn set(p: &mut ParticlesParams, ch: Channel, v: f32) {
    if let Channel::Custom(i) = ch {
        if let Some(n) = anim::interned(i).strip_prefix(PREFIX) {
            p.set(n, v);
        }
    }
}

/// A particle graph as the node editor holds it: every node a
/// `NodeKind::ParticleNode`, so selection, wiring and undo work unchanged.
pub fn to_editor(f: &ParticleGraph) -> EditorGraph {
    let mut g = EditorGraph::default();
    for (i, (id, node)) in f.nodes.iter().enumerate() {
        let p = f.layout.get(id).copied().unwrap_or([120.0 * i as f32, 60.0 * i as f32]);
        g.nodes.insert(*id, editor::ENode::new(NodeKind::ParticleNode(node.clone()), egui::pos2(p[0], p[1])));
    }
    for ((dst, port), src) in &f.edges {
        g.edges.push((*dst, *port, *src));
    }
    g.next_id = f.next_id.max(f.nodes.keys().copied().max().unwrap_or(0) + 1);
    g
}

/// The other direction: anything that is not a particle node is dropped.
pub fn from_editor(g: &EditorGraph) -> ParticleGraph {
    let mut f = ParticleGraph::default();
    for (id, n) in &g.nodes {
        if let NodeKind::ParticleNode(k) = &n.kind {
            f.nodes.insert(*id, k.clone());
            f.layout.insert(*id, [n.pos.x, n.pos.y]);
        }
    }
    for (dst, port, src) in &g.edges {
        if f.nodes.contains_key(dst) && f.nodes.contains_key(src) {
            f.edges.insert((*dst, *port), *src);
        }
    }
    f.next_id = g.next_id;
    f
}

/// Per Particles node: which of its read image inputs reach a filter stage
/// upstream (and so read black), as last stamped by `stamp_inputs`.
static BLOCKED: std::sync::Mutex<Vec<(u64, [bool; PARTICLE_INPUTS])>> = std::sync::Mutex::new(Vec::new());

/// Stamp `p.input_key` (a hash of the AUTHORED nodes upstream of the
/// inputs its graph reads — params and curves, never values at a frame)
/// and note which of those inputs pass through a filter stage. Called
/// where the engine graph is built. Editing upstream re-simulates;
/// playing never does (the sim reads the inputs' frame on screen).
pub fn stamp_inputs(g: &EditorGraph, id: u64, p: &mut ParticlesParams) {
    use std::hash::{Hash, Hasher};
    let (sim, look) = p.inputs_read();
    let mut blocked = [false; PARTICLE_INPUTS];
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for k in 0..PARTICLE_INPUTS {
        if !(sim[k] || look[k]) {
            continue;
        }
        let Some(&(_, _, src)) = g.edges.iter().find(|(d, port, _)| *d == id && *port == k) else { continue };
        k.hash(&mut h);
        let mut stack = vec![src];
        let mut seen = std::collections::BTreeSet::new();
        while let Some(n) = stack.pop() {
            if !seen.insert(n) || seen.len() > 4096 {
                continue;
            }
            let Some(node) = g.nodes.get(&n) else { continue };
            n.hash(&mut h);
            serde_json::to_string(node).unwrap_or_default().hash(&mut h);
            // A Bake is where the upstream stops mattering (its frames
            // are files); anything else that takes a pass of its own
            // cannot be rendered before the sim.
            if matches!(node.kind, NodeKind::GraphBake { .. }) {
                continue;
            }
            if engine::cost::speed_of(&node.kind) != engine::cost::Speed::Fast {
                blocked[k] = true;
            }
            for (d, port, s) in &g.edges {
                if *d == n {
                    port.hash(&mut h);
                    stack.push(*s);
                }
            }
        }
    }
    p.input_key = if sim.iter().chain(&look).any(|b| *b) { h.finish() } else { 0 };
    if let Ok(mut b) = BLOCKED.lock() {
        b.retain(|(n, _)| *n != id);
        if blocked.iter().any(|x| *x) {
            b.push((id, blocked));
        }
    }
}

fn blocked_inputs(id: u64) -> [bool; PARTICLE_INPUTS] {
    BLOCKED.lock().ok().and_then(|b| b.iter().find(|(n, _)| *n == id).map(|(_, x)| *x)).unwrap_or_default()
}

/// A row picking one of the four image inputs.
fn input_row(ui: &mut egui::Ui, label: &str, k: &mut u32) {
    ui.horizontal(|ui| {
        ui.add_sized([widgets::LABEL_W, 16.0], egui::Label::new(egui::RichText::new(label).small()));
        for i in 0..PARTICLE_INPUTS as u32 {
            ui.selectable_value(k, i, egui::RichText::new(format!("{}", i + 1)).small());
        }
    });
}

/// The owner's full-resolution format: its own size, or the canvas when
/// it inherits.
pub fn format_of(p: &ParticlesParams) -> (u32, u32) {
    if p.inherit { widgets::inherit_canvas() } else { p.size }
}

/// The middle of the owner's format: where fresh nodes and presets go.
pub fn centre_of(p: &ParticlesParams) -> [f32; 2] {
    let (w, h) = format_of(p);
    [w as f32 * 0.5, h as f32 * 0.5]
}

/// A preset (authored on 1920x1080) moved to the middle of the owner's
/// format.
pub fn placed(p: &ParticlesParams, mut g: ParticleGraph) -> ParticleGraph {
    let c = centre_of(p);
    g.shift([c[0] - AUTHORED_CENTRE[0], c[1] - AUTHORED_CENTRE[1]]);
    g
}

/// The owner's panel: format, timing, quality, presets.
pub fn panel(ui: &mut egui::Ui, rcx: &mut RowCtx, p: &mut ParticlesParams) -> Option<HudSlider> {
    let node = rcx.node;
    let mut h: Option<HudSlider> = None;
    let mut take = |got: Option<HudSlider>| {
        if got.is_some() {
            h = got;
        }
    };
    macro_rules! row {
        ($label:expr, $field:expr, $lo:expr, $hi:expr, $name:expr) => {
            take(widgets::slider(ui, rcx, $label, &mut $field, $lo, $hi, &[chan($name)]))
        };
    }
    widgets::gen_format_row(ui, ("particles-format", node), &mut p.size, &mut p.inherit);
    ui.horizontal_wrapped(|ui| {
        ui.add_sized([widgets::LABEL_W, 16.0], egui::Label::new(egui::RichText::new("preset").small()));
        for pre in &PRESETS {
            if ui.small_button(pre.name).on_hover_text(pre.hint).clicked() {
                p.graph = placed(p, (pre.build)());
            }
        }
    });
    row!("start", p.start, 0.0, 2000.0, "start");
    row!("preroll", p.preroll, 0.0, 1000.0, "preroll");
    // What an emitter or force edit costs here: the sim replays from its
    // origin (or the nearest checkpoint) up to the playhead.
    let origin = p.start.floor() as i64 - p.preroll.max(0.0).floor() as i64;
    let replay = (rcx.t as i64 - origin).max(0);
    ui.weak(format!("edits replay {replay} frame{} (start - preroll to the playhead)", if replay == 1 { "" } else { "s" }));
    row!("substeps", p.substeps, 1.0, 8.0, "substeps");
    row!("quality", p.quality, 0.1, 8.0, "quality");
    row!("seed", p.seed, 0.0, 100.0, "seed");
    row!("alpha", p.alpha, 0.0, 20.0, "alpha");
    // The graph's Sliders: this node's channels, so they key here.
    let sliders = p.slider_names();
    if !sliders.is_empty() {
        ui.separator();
    }
    for name in sliders {
        let mut v = p.get(&name).unwrap_or(0.0);
        let before = v;
        let hi = (v.abs() * 2.0).max(4.0);
        take(widgets::slider(ui, rcx, &name, &mut v, -hi, hi, &[chan(&name)]));
        if v != before {
            p.set(&name, v);
        }
    }
    let (sim, look) = p.inputs_read();
    if sim.iter().chain(&look).any(|b| *b) {
        let used: Vec<String> =
            (0..PARTICLE_INPUTS).filter(|k| sim[*k] || look[*k]).map(|k| format!("{}", k + 1)).collect();
        ui.colored_label(crate::theme::cost_slow(), format!("reads image input {}: slow — bake it", used.join(", ")));
        ui.weak("each input is rendered in a pass of its own every frame it simulates;");
        ui.weak("the sim reads it at the frame on screen, so an animated input plays");
        ui.weak("differently from a jump: put a Bake before the input (or below this node)");
        let blocked = blocked_inputs(node);
        for k in 0..PARTICLE_INPUTS {
            if blocked[k] {
                ui.colored_label(
                    crate::theme::cost_slow(),
                    format!("input {} passes through a filter: it reads black — put a Bake before this input", k + 1),
                );
            }
        }
    }
    let c = p.compile(1.0);
    ui.weak(format!(
        "{} slots · {} draw{} · open it (↩) to edit the emitters, forces and renders",
        c.slots,
        c.renders.len(),
        if c.renders.len() == 1 { "" } else { "s" }
    ));
    ui.weak("simulated on the GPU from `start - preroll` (a new node starts on the");
    ui.weak("comp's first frame): the farther the playhead is past it, the longer");
    ui.weak("an emitter or force edit takes to re-simulate · scrubbing restores the");
    ui.weak("nearest checkpoint (every 8 frames) and steps forward · quality");
    ui.weak("multiplies every rate and divides the light, so it is not an exposure ·");
    ui.weak("alpha 1 = the light is its own matte (sits over a background), 0 = adds");
    h
}

fn shape_row(ui: &mut egui::Ui, id: u64, s: &mut EmitShape) {
    ui.horizontal(|ui| {
        ui.add_sized([widgets::LABEL_W, 16.0], egui::Label::new(egui::RichText::new("shape").small()));
        egui::ComboBox::from_id_salt(("pemit-shape", id)).selected_text(s.name()).show_ui(ui, |ui| {
            for k in EmitShape::ALL {
                ui.selectable_value(s, k, k.name());
            }
        });
    });
}

fn kind_row(ui: &mut egui::Ui, id: u64, s: &mut ForceKind) {
    ui.horizontal(|ui| {
        ui.add_sized([widgets::LABEL_W, 16.0], egui::Label::new(egui::RichText::new("force").small()));
        egui::ComboBox::from_id_salt(("pforce-kind", id)).selected_text(s.name()).show_ui(ui, |ui| {
            for k in ForceKind::ALL {
                ui.selectable_value(s, k, k.name());
            }
        });
    });
}

/// One node INSIDE a particle graph.
pub fn node_panel(ui: &mut egui::Ui, rcx: &mut RowCtx, node: u64, n: &mut PNode, working: Colorspace) {
    macro_rules! row {
        ($label:expr, $field:expr, $lo:expr, $hi:expr) => {
            let _ = widgets::slider(ui, rcx, $label, &mut $field, $lo, $hi, &[]);
        };
    }
    macro_rules! xy {
        ($label:expr, $v:expr) => {{
            let [x, y] = &mut $v;
            let _ = widgets::drags(ui, rcx, $label, &mut [x, y], 1.0, (-4096.0, 8192.0), &[]);
        }};
    }
    match n {
        PNode::Emit(e) => emit_panel(ui, rcx, node, e),
        PNode::Force(f) => {
            let mut k = f.kind();
            kind_row(ui, node, &mut k);
            if k != f.kind() {
                *f = f.convert(k);
            }
            const REACH: [&str; 2] = [
                "full strength at the centre, fading to NOTHING at the reach:",
                "a particle farther out feels none of it · reach 0 = everywhere, full strength",
            ];
            match f {
                Force::Gravity(f) => {
                    row!("strength", f.strength, -2.0, 2.0);
                    row!("direction °", f.direction, -180.0, 180.0);
                    ui.weak("a constant pull, px a frame a frame; -90 is down");
                }
                Force::Radial(f) => {
                    row!("strength", f.strength, -2.0, 2.0);
                    xy!("centre", f.center);
                    row!("reach px", f.reach, 0.0, 4000.0);
                    ui.checkbox(&mut f.pull, egui::RichText::new("pull in instead").small());
                    ui.weak("pushes away from the centre (negative strength, or the tick, pulls in)");
                    for l in REACH {
                        ui.weak(l);
                    }
                }
                Force::Vortex(f) => {
                    row!("strength", f.strength, -2.0, 2.0);
                    xy!("centre", f.center);
                    row!("reach px", f.reach, 0.0, 4000.0);
                    ui.checkbox(&mut f.clockwise, egui::RichText::new("clockwise").small());
                    ui.weak("spins round the centre, counter-clockwise for a positive strength");
                    for l in REACH {
                        ui.weak(l);
                    }
                }
                Force::Drag(f) => {
                    row!("drag", f.strength, 0.0, 1.0);
                    ui.weak("the share of its speed a particle loses each frame");
                }
                Force::Turbulence(f) => {
                    row!("strength", f.strength, 0.0, 20.0);
                    row!("scale px", f.scale, 4.0, 2000.0);
                    row!("speed", f.speed, 0.0, 0.5);
                    row!("follow", f.follow, 0.0, 1.0);
                    row!("seed", f.seed, 0.0, 100.0);
                    ui.weak("curl noise: swirls that neither gather nor spread · follow 1 carries");
                    ui.weak("particles along (px a frame), 0 pushes them (px a frame a frame)");
                }
                Force::FieldLines(f) => {
                    row!("speed", f.strength, -10.0, 10.0);
                    row!("follow", f.follow, 0.0, 1.0);
                    xy!("centre", f.center);
                    row!("radius px", f.radius, 1.0, 4000.0);
                    row!("pairs", f.pairs, 0.0, 256.0);
                    row!("regions", f.regions, 1.0, 64.0);
                    row!("cluster", f.cluster, 0.0, 1.0);
                    row!("region size", f.region_size, 0.0, 1.5);
                    row!("span", f.span, 0.01, 1.5);
                    row!("span ±", f.span_var, 0.0, 1.0);
                    row!("depth", f.depth, 0.0, 0.5);
                    row!("open", f.open, 0.0, 1.0);
                    row!("foot px", f.foot, 0.0, 60.0);
                    row!("strands", f.strands, 0.0, 64.0);
                    row!("fan °", f.fan, 0.0, 180.0);
                    row!("fill", f.fill, 0.0, 1.0);
                    row!("sphere", f.sphere, 0.0, 1.0);
                    ui.checkbox(&mut f.own_pair, egui::RichText::new("each line feels only its own pair").small())
                        .on_hover_text("clean arcs and straight rays however crowded the ring; off, every pole pulls and the lines tangle");
                    row!("seed", f.seed, 0.0, 100.0);
                    ui.checkbox(&mut f.both_ways, egui::RichText::new("flow both ways along a line").small());
                    ui.weak("± pole pairs just under a ring; particles ride the field between");
                    ui.weak("them — loops — and off the unpaired ones (open) — streamers · foot > 0");
                    ui.weak("re-homes every birth onto a pole, so loops are rooted bundles: strands");
                    ui.weak("lines a pole (0 = a haze), leaving within fan° of the line to its");
                    ui.weak("partner (taller loops as it widens) · fill puts flat pairs on the face");
                    ui.weak("sphere 0 keeps every pole on the ring (flat, side-on); 1 spreads them");
                    ui.weak("over a sphere seen from the front — give the Render the same disc and");
                    ui.weak("tick its \"hide what is behind the disc\"");
                }
                Force::Field(f) => {
                    input_row(ui, "input", &mut f.input);
                    ui.horizontal(|ui| {
                        ui.add_sized([widgets::LABEL_W, 16.0], egui::Label::new(egui::RichText::new("read as").small()));
                        for m in FieldMode::ALL {
                            ui.selectable_value(&mut f.mode, m, egui::RichText::new(m.name()).small());
                        }
                    });
                    row!("strength", f.strength, -10.0, 10.0);
                    row!("follow", f.follow, 0.0, 1.0);
                    ui.weak("particles ride an image input: velocity reads (r, g) as pixels a frame");
                    ui.weak("(x right, y down — wire a Flow node's vectors straight in); potential");
                    ui.weak("reads r and flows round its contours (its curl, per 100 px), so it");
                    ui.weak("neither gathers nor spreads · follow 1 carries, 0 pushes");
                }
                Force::Attractor(f) => {
                    row!("strength", f.strength, -2.0, 2.0);
                    xy!("centre", f.center);
                    row!("core px", f.core, 1.0, 2000.0);
                    row!("reach px", f.reach, 0.0, 4000.0);
                    ui.checkbox(&mut f.push, egui::RichText::new("push away instead").small());
                    ui.weak("point gravity: pulls toward the centre at full strength (px a frame");
                    ui.weak("a frame) inside the core, weakening as 1/distance² beyond it, so");
                    ui.weak("particles fall in and swing round · reach 0 = everywhere; put a Kill");
                    ui.weak("at the centre to swallow what arrives");
                }
                Force::Kill(f) => {
                    ui.horizontal(|ui| {
                        ui.add_sized([widgets::LABEL_W, 16.0], egui::Label::new(egui::RichText::new("kill").small()));
                        egui::ComboBox::from_id_salt(("pkill-shape", node))
                            .selected_text(f.shape.name())
                            .show_ui(ui, |ui| {
                                for k in KillShape::ALL {
                                    ui.selectable_value(&mut f.shape, k, k.name());
                                }
                            });
                    });
                    match f.shape {
                        KillShape::Circle => {
                            xy!("centre", f.center);
                            row!("radius px", f.radius, 0.0, 4000.0);
                            ui.checkbox(&mut f.invert, egui::RichText::new("kill outside instead").small());
                            ui.weak("kills every particle inside the circle");
                        }
                        KillShape::Box => {
                            xy!("centre", f.center);
                            let [x, y] = &mut f.size;
                            let _ = widgets::drags(ui, rcx, "size", &mut [x, y], 1.0, (0.0, 8192.0), &[]);
                            ui.checkbox(&mut f.invert, egui::RichText::new("kill outside instead").small());
                            ui.weak("kills every particle inside the box (not turned)");
                        }
                        KillShape::Frame => {
                            ui.checkbox(&mut f.invert, egui::RichText::new("kill inside instead").small());
                            ui.weak("kills what leaves the node's format, so nothing flies back in");
                        }
                        KillShape::Age => {
                            row!("age", f.age, 0.0, 1000.0);
                            ui.weak("kills a particle once it is this many frames old, wherever it is");
                        }
                    }
                }
            }
            if ui.small_button("reset to this kind's defaults").clicked() {
                *f = Force::of(k);
            }
        }
        PNode::Merge => {
            ui.weak("joins two streams: the forces after it act on both");
        }
        PNode::Render(r) => render_panel(ui, rcx, r, working),
        PNode::Slider { name, value } => {
            ui.horizontal(|ui| {
                ui.add_sized([widgets::LABEL_W, 16.0], egui::Label::new(egui::RichText::new("name").small()));
                ui.add(egui::TextEdit::singleline(name).desired_width(140.0));
            });
            row!("value", *value, -10.0, 10.0);
            let shown = engine::nodes::particles::slider_name(name).to_string();
            ui.weak(format!("the Particles node's channel particles.{shown}: key it on that node's panel"));
            ui.weak("wire it into a value socket (add one on any emitter, force or render)");
            ui.weak("animated, a force or emitter number is read per frame: no re-simulation as it plays");
        }
    }
    sockets_row(ui, node, n);
}

/// A node's value sockets: add one for a parameter a Slider should drive,
/// or take one away (its place stays, so the other wires hold).
fn sockets_row(ui: &mut egui::Ui, node: u64, n: &mut PNode) {
    let params = n.params();
    if params.is_empty() {
        return;
    }
    ui.horizontal_wrapped(|ui| {
        ui.add_sized([widgets::LABEL_W, 16.0], egui::Label::new(egui::RichText::new("sockets").small()));
        let free: Vec<&str> = params.iter().copied().filter(|p| !n.sockets().iter().any(|s| s == p)).collect();
        if !free.is_empty() {
            let mut pick: Option<&str> = None;
            egui::ComboBox::from_id_salt(("psockets", node)).selected_text("+ drive with a slider").show_ui(ui, |ui| {
                for p in &free {
                    if ui.selectable_label(false, *p).clicked() {
                        pick = Some(p);
                    }
                }
            });
            if let Some(p) = pick {
                n.expose(p);
            }
        }
        let shown: Vec<String> = n.sockets().iter().filter(|s| !s.is_empty()).cloned().collect();
        for s in shown {
            if ui.small_button(format!("x {s}")).on_hover_text("take this socket away").clicked() {
                n.unexpose(&s);
            }
        }
    });
}

fn emit_panel(ui: &mut egui::Ui, rcx: &mut RowCtx, node: u64, e: &mut EmitParams) {
    macro_rules! row {
        ($label:expr, $field:expr, $lo:expr, $hi:expr) => {
            let _ = widgets::slider(ui, rcx, $label, &mut $field, $lo, $hi, &[]);
        };
    }
    shape_row(ui, node, &mut e.shape);
    if e.shape != EmitShape::FromImage {
        let [x, y] = &mut e.center;
        let _ = widgets::drags(ui, rcx, "centre", &mut [x, y], 1.0, (-4096.0, 8192.0), &[]);
    }
    match e.shape {
        EmitShape::FromImage => {
            input_row(ui, "input", &mut e.input);
            ui.weak("born anywhere in the format, as often as that image input is bright");
            ui.weak("there (its luminance): black never, white always");
        }
        EmitShape::Point => {}
        EmitShape::Line => {
            row!("length px", e.size[0], 0.0, 4000.0);
        }
        EmitShape::Ring | EmitShape::Disc => {
            row!("radius px", e.size[0], 0.0, 4000.0);
        }
        EmitShape::Box => {
            let [x, y] = &mut e.size;
            let _ = widgets::drags(ui, rcx, "size", &mut [x, y], 1.0, (0.0, 8192.0), &[]);
        }
    }
    if matches!(e.shape, EmitShape::Line | EmitShape::Box) {
        row!("angle °", e.angle, -180.0, 180.0);
    }
    ui.horizontal(|ui| {
        ui.add_sized([widgets::LABEL_W, 16.0], egui::Label::new(egui::RichText::new("emit").small()));
        let mut burst = e.burst > 0.0;
        if ui.selectable_label(!burst, egui::RichText::new("continuous").small()).clicked() {
            burst = false;
        }
        if ui.selectable_label(burst, egui::RichText::new("burst").small()).clicked() {
            burst = true;
        }
        if burst != (e.burst > 0.0) {
            e.burst = if burst { 500.0 } else { 0.0 };
        }
    });
    if e.burst > 0.0 {
        row!("count", e.burst, 1.0, 50_000.0);
        row!("at frame", e.burst_at, -500.0, 2000.0);
        row!("every", e.burst_every, 0.0, 500.0);
        ui.weak("count particles all born on one frame, that many frames after the");
        ui.weak("node's start, then again every so many frames (0 = once)");
    } else {
        row!("rate", e.rate, 0.0, 50_000.0);
    }
    row!("life", e.life, 1.0, 1000.0);
    row!("life ±", e.life_var, 0.0, 1.0);
    row!("speed", e.speed, -50.0, 50.0);
    row!("speed ±", e.speed_var, 0.0, 1.0);
    row!("direction °", e.direction, -180.0, 180.0);
    row!("spread °", e.spread, 0.0, 360.0);
    row!("normal", e.normal, 0.0, 1.0);
    row!("spots", e.spots, 0.0, 64.0);
    row!("spot size", e.spot_size, 0.0, 0.5);
    row!("clump", e.clump, 0.0, 1.0);
    row!("seed", e.seed, 0.0, 100.0);
    ui.weak("every number is pixels of the node's format and frames: rate is");
    ui.weak("particles a frame, life frames, speed px a frame");
    ui.weak("angle turns a line or box shape (0 = flat, 90 = upright); direction");
    ui.weak("and spread aim the launch (0 = right, 90 = up; spread is the cone)");
    ui.weak("normal: 0 launches along direction, 1 straight out of the shape (out");
    ui.weak("of a ring or disc, up off a line or box), between leans one way");
    ui.weak("spots: births gather into this many hot spots along the shape (0 =");
    ui.weak("spread evenly) · spot size: how wide each one is, as a share of the");
    ui.weak("shape · clump: the share of births that go to the spots (1 = all,");
    ui.weak("0.5 = half; the rest stay even)");
}

fn render_panel(ui: &mut egui::Ui, rcx: &mut RowCtx, r: &mut RenderParams, working: Colorspace) {
    macro_rules! row {
        ($label:expr, $field:expr, $lo:expr, $hi:expr) => {
            let _ = widgets::slider(ui, rcx, $label, &mut $field, $lo, $hi, &[]);
        };
    }
    let spec = || {
        RgbSpec::scale(0.0, 4.0, working.primaries.luma_weights())
            .with_display(primaries_matrix(working.primaries, Primaries::Rec709))
    };
    // Not channels (see the module docs), so the bare slider: ganged, and
    // the slider's own modifier ungangs it for a drag.
    if r.ramp.is_empty() {
        for (label, v) in [("colour", &mut r.color), ("at death", &mut r.color_end)] {
            ui.horizontal(|ui| {
                ui.add_sized([widgets::LABEL_W, 16.0], egui::Label::new(egui::RichText::new(label).small()));
                let mut gang = true;
                crate::rgbslider::show(ui, ("prender", rcx.node, label), v, &mut gang, spec(), None, rcx.hud_live);
            });
        }
        if ui.small_button("colour ramp over life").on_hover_text("more than two colours: stops from birth (0) to death (1)").clicked() {
            let (a, b) = (r.color, r.color_end);
            r.ramp = vec![[0.0, a[0], a[1], a[2]], [1.0, b[0], b[1], b[2]]];
        }
    } else {
        ramp_rows(ui, rcx, r, &spec);
    }
    ui.horizontal(|ui| {
        ui.add_sized([widgets::LABEL_W, 16.0], egui::Label::new(egui::RichText::new("draw as").small()));
        ui.selectable_value(&mut r.mode, RenderMode::Streak, egui::RichText::new("streaks").small());
        ui.selectable_value(&mut r.mode, RenderMode::Sprite, egui::RichText::new("dots").small());
    });
    ui.horizontal(|ui| {
        ui.add_sized([widgets::LABEL_W, 16.0], egui::Label::new(egui::RichText::new("blend").small()));
        ui.selectable_value(&mut r.blend, RenderBlend::Add, egui::RichText::new("add (light)").small());
        ui.selectable_value(&mut r.blend, RenderBlend::Over, egui::RichText::new("over (solid)").small())
            .on_hover_text("premultiplied over: drawn in slot order, NOT depth-sorted, so which particle ends up on top is arbitrary");
    });
    row!("brightness", r.brightness, 0.0, 10.0);
    if r.blend == RenderBlend::Over {
        row!("opacity", r.opacity, 0.0, 1.0);
    }
    if r.mode == RenderMode::Streak {
        row!("streak px", r.streak, 0.0, 64.0);
        row!("stretch", r.stretch, 0.0, 10.0);
        row!("width px", r.width, 0.3, 16.0);
    } else {
        row!("size px", r.width, 0.3, 256.0);
    }
    row!("fade in", r.fade_in, 0.0, 1.0);
    row!("fade out", r.fade_out, 0.0, 1.0);
    row!("vary", r.vary, 0.0, 1.0);
    ui.horizontal(|ui| {
        ui.add_sized([widgets::LABEL_W, 16.0], egui::Label::new(egui::RichText::new("colour from").small()));
        ui.selectable_value(&mut r.color_from, None, egui::RichText::new("off").small());
        for i in 0..PARTICLE_INPUTS as u32 {
            ui.selectable_value(&mut r.color_from, Some(i), egui::RichText::new(format!("input {}", i + 1)).small())
                .on_hover_text("multiply each particle's colour by this image input where the particle is now");
        }
    });
    for (name, v) in [("size", &mut r.size_life), ("bright", &mut r.bright_life)] {
        for (k, at) in ["birth", "1/3", "2/3", "death"].iter().enumerate() {
            row!(&format!("{name} {at}"), v[k], 0.0, 4.0);
        }
    }
    ui.checkbox(&mut r.occlude, egui::RichText::new("hide what is behind the disc").small())
        .on_hover_text("for Field Lines on a sphere: particles on the far side, inside the disc's outline, are not drawn");
    if r.occlude {
        let [x, y] = &mut r.disc_center;
        let _ = widgets::drags(ui, rcx, "disc centre", &mut [x, y], 1.0, (-4096.0, 8192.0), &[]);
        row!("disc radius", r.disc_radius, 0.0, 4000.0);
    }
    if r.blend == RenderBlend::Over {
        ui.weak("over: solid particles, each hiding what was drawn before it; not");
        ui.weak("depth-sorted (slot order), so overlaps are arbitrary");
    }
    ui.weak("streaks of light, added up: length = streak + stretch x speed;");
    ui.weak("the colour runs from birth to death (or along the ramp) and fades");
    ui.weak("in and out over those shares of a life · size and bright multiply");
    ui.weak("the streak and its light at birth, a third, two thirds and death");
}

/// A Render's colour ramp: a stop a row (position, colour, remove), and
/// add / back-to-two-colours buttons.
fn ramp_rows(ui: &mut egui::Ui, rcx: &mut RowCtx, r: &mut RenderParams, spec: &dyn Fn() -> RgbSpec) {
    let mut drop = None;
    let count = r.ramp.len();
    for (i, st) in r.ramp.iter_mut().enumerate() {
        ui.horizontal(|ui| {
            ui.add_sized(
                [widgets::LABEL_W * 0.5, 16.0],
                egui::DragValue::new(&mut st[0]).speed(widgets::rated(ui, 0.002)).range(0.0..=1.0).update_while_editing(false),
            )
            .on_hover_text("where in the life this stop sits: 0 = birth, 1 = death");
            let mut c = [st[1], st[2], st[3]];
            let mut gang = true;
            crate::rgbslider::show(ui, ("pramp", rcx.node, i), &mut c, &mut gang, spec(), None, rcx.hud_live);
            [st[1], st[2], st[3]] = c;
            if count > 2 && ui.small_button("-").on_hover_text("remove this stop").clicked() {
                drop = Some(i);
            }
        });
    }
    if let Some(i) = drop {
        r.ramp.remove(i);
    }
    ui.horizontal(|ui| {
        if r.ramp.len() < MAX_RAMP && ui.small_button("+ stop").clicked() {
            // Halfway into the widest gap, in the colour already there.
            let mut s = r.ramp.clone();
            s.sort_by(|a, b| a[0].total_cmp(&b[0]));
            let (i, _) = s.windows(2).enumerate().map(|(i, w)| (i, w[1][0] - w[0][0])).fold((0, -1.0), |a, b| if b.1 > a.1 { b } else { a });
            let (a, b) = (s[i], s[(i + 1).min(s.len() - 1)]);
            r.ramp.push([0, 1, 2, 3].map(|k| (a[k] + b[k]) * 0.5));
        }
        if ui.small_button("two colours").on_hover_text("back to birth -> death").clicked() {
            let mut s = r.ramp.clone();
            s.sort_by(|a, b| a[0].total_cmp(&b[0]));
            if let (Some(a), Some(b)) = (s.first(), s.last()) {
                r.color = [a[1], a[2], a[3]];
                r.color_end = [b[1], b[2], b[3]];
            }
            r.ramp.clear();
        }
    });
}

/// The graph glyph: a spray of dots off a source.
pub fn glyph(painter: &Painter, c: Pos2, r: f32, fill: Color32, stroke: Stroke) {
    let src = Pos2::new(c.x - r * 0.45, c.y + r * 0.45);
    painter.circle(src, r * 0.22, fill, stroke);
    let dots = [(0.1, -0.15, 0.13), (0.45, -0.05, 0.1), (0.25, -0.5, 0.11), (0.6, -0.45, 0.08), (-0.1, -0.6, 0.09)];
    for (dx, dy, s) in dots {
        painter.circle_filled(Pos2::new(c.x + dx * r, c.y + dy * r), r * s, fill);
    }
}

/// The demo comp (`examples/particles_corona.wbl`): the Plasma node's
/// corona rebuilt from the parts — a Particles node on the corona preset
/// (loops riding a field off pole pairs on the limb, streamers off the
/// unpaired ones), a black Planet-sized disc over it, and a Glow.
#[cfg(test)]
pub fn demo() -> EditorGraph {
    use engine::graph::{BlendOp, GlowParams};
    let mut comp = EditorGraph::default();
    let p = ParticlesParams {
        graph: PRESETS.iter().find(|x| x.name == "corona").map(|x| (x.build)()).unwrap(),
        preroll: 150.0,
        ..Default::default()
    };
    let parts = comp.add(NodeKind::Particles(p), egui::pos2(60.0, 40.0));
    let disc = engine::graph::PlasmaParams {
        count: 0.0,
        body: 0.0,
        eclipse: true,
        ..Default::default()
    };
    let moon = comp.add(NodeKind::Plasma(disc), egui::pos2(260.0, 40.0));
    let over = comp.add(NodeKind::Blend { op: BlendOp::Over, mix: 1.0, gain: [1.0, 1.0] }, egui::pos2(160.0, 180.0));
    comp.edges.push((over, 0, moon));
    comp.edges.push((over, 1, parts));
    let glow = comp.add(
        NodeKind::Glow(GlowParams { size: 40.0, threshold: 0.0, knee: 0.0, intensity: 0.5, ..Default::default() }),
        egui::pos2(160.0, 300.0),
    );
    comp.edges.push((glow, 0, over));
    comp.view = Some(glow);
    comp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_channel_reads_back_what_it_set() {
        let mut p = ParticlesParams::default();
        for (i, ch) in dyn_channels(&p.clone()).into_iter().enumerate() {
            let v = 0.5 + i as f32;
            set(&mut p, ch, v);
            assert_eq!(get(&p, ch), Some(v));
        }
    }

    /// A keyed Slider is sampled a frame each from the sim's origin, out
    /// past the comp's end, and the samples do not move with the playhead
    /// (so the sim does not re-simulate as it plays); it is a channel of
    /// the owner, read and written by name.
    #[test]
    fn a_keyed_slider_is_sampled_from_the_origin() {
        use engine::nodes::particles::Force;
        let mut g = (PRESETS[0].build)();
        let gid = *g.nodes.iter().find(|(_, n)| matches!(n, PNode::Force(Force::Gravity(_)))).unwrap().0;
        g.nodes.get_mut(&gid).unwrap().expose("strength");
        let s = g.next_id;
        g.next_id += 1;
        g.nodes.insert(s, PNode::Slider { name: "pull".into(), value: 0.1 });
        g.edges.insert((gid, 1), s);
        let mut p = ParticlesParams { graph: g, start: 1.0, preroll: 10.0, ..Default::default() };
        assert!(dyn_channels(&p).contains(&chan("pull")));
        set(&mut p, chan("pull"), 0.4);
        assert_eq!(get(&p, chan("pull")), Some(0.4));
        let mut anim = std::collections::BTreeMap::new();
        let mut c = anim::AnimCurve::default();
        c.set_key(1u64, 0.0);
        c.set_key(50u64, 1.0);
        anim.insert(chan("pull"), c);
        COMP_END.store(100, std::sync::atomic::Ordering::Relaxed);
        sample_sliders(&mut p, &anim, Some(20.0));
        let sm = p.samples["pull"].clone();
        assert_eq!(p.origin(), -9);
        assert!(sm.len() >= 110, "origin to past the comp end: {}", sm.len());
        assert_eq!(sm[(1 - p.origin()) as usize], 0.0);
        assert_eq!(sm[(50 - p.origin()) as usize], 1.0);
        let h = p.compile(1.0).sim_hash;
        assert!(!p.compile(1.0).anim.is_empty());
        sample_sliders(&mut p, &anim, Some(70.0));
        assert_eq!(p.samples["pull"], sm, "the playhead does not move the samples");
        assert_eq!(p.compile(1.0).sim_hash, h);
        // An unkeyed Slider is just its value.
        sample_sliders(&mut p, &Default::default(), Some(20.0));
        assert!(p.samples.is_empty() && p.compile(1.0).anim.is_empty());
    }

    /// The inputs' key follows the AUTHORED upstream (an edit moves it, a
    /// frame does not) and is 0 when nothing reads an input; a filter
    /// upstream marks that input blocked.
    #[test]
    fn the_input_key_follows_the_authored_upstream() {
        use engine::nodes::particles::{EmitParams, EmitShape};
        let mut inner = ParticleGraph { next_id: 1, ..Default::default() };
        inner.nodes.insert(1, PNode::Emit(EmitParams { shape: EmitShape::FromImage, input: 0, ..Default::default() }));
        let p = ParticlesParams { graph: inner, ..Default::default() };
        let mut g = EditorGraph::default();
        let parts = g.add(NodeKind::Particles(p.clone()), egui::pos2(0.0, 0.0));
        let blank = g.add(NodeKind::Blank(Default::default()), egui::pos2(0.0, -100.0));
        g.edges.push((parts, 0, blank));
        let key = |g: &EditorGraph| {
            let mut q = p.clone();
            stamp_inputs(g, parts, &mut q);
            q.input_key
        };
        let k0 = key(&g);
        assert_ne!(k0, 0);
        assert_eq!(key(&g), k0, "stable");
        if let Some(NodeKind::Blank(b)) = g.node_mut(blank).map(|n| &mut n.kind) {
            b.color = [1.0, 0.0, 0.0, 1.0];
        }
        assert_ne!(key(&g), k0, "an upstream edit moves it");
        assert_eq!(blocked_inputs(parts), [false; PARTICLE_INPUTS]);
        let blur = g.add(NodeKind::Blur(Default::default()), egui::pos2(0.0, -50.0));
        g.edges.retain(|e| e.0 != parts);
        g.edges.push((parts, 0, blur));
        g.edges.push((blur, 0, blank));
        key(&g);
        assert!(blocked_inputs(parts)[0], "a filter upstream: reads black");
        // Nothing reads an input: no key.
        let mut q = ParticlesParams::default();
        stamp_inputs(&g, parts, &mut q);
        assert_eq!(q.input_key, 0);
    }

    #[test]
    fn the_dive_round_trip_keeps_the_graph() {
        for pre in PRESETS {
            let g = (pre.build)();
            let back = from_editor(&to_editor(&g));
            assert_eq!(back.nodes, g.nodes, "{}", pre.name);
            assert_eq!(back.edges, g.edges, "{}", pre.name);
            assert_eq!(back.layout, g.layout, "{}", pre.name);
        }
    }

    /// `examples/particles_corona.wbl` is regenerated here: it loads
    /// through the app's own path and compiles to a plan reading one
    /// particle layer.
    #[test]
    fn corona_demo_is_written_loads_and_compiles() {
        let g = demo();
        let empty_dirs: Vec<std::path::PathBuf> = Vec::new();
        let huds: Vec<widgets::HudSlider> = Vec::new();
        let activated: Vec<u64> = Vec::new();
        let pins: Vec<u64> = Vec::new();
        let layouts: Vec<crate::PropLayout> = Vec::new();
        let s = crate::SetupSave {
            version: 4,
            fps: 24.0,
            pinned_dirs: &empty_dirs,
            graph: std::borrow::Cow::Borrowed(&g),
            canvas: None,
            range: Some((1, 240)),
            handles: (0, 0),
            play_range: None,
            view_range: None,
            loop_span: crate::LoopSpan::InOut,
            panel: Some((1, 1)),
            huds: &huds,
            activated: &activated,
            pinned_gizmos: &pins,
            prop_layouts: &layouts,
            patch_tiles: Vec::new(),
            chan_sets: &[],
        };
        let json = serde_json::to_string_pretty(&s).unwrap();
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/particles_corona.wbl");
        if std::fs::read_to_string(&path).ok().as_deref() != Some(json.as_str()) {
            std::fs::write(&path, &json).unwrap();
        }
        let mut val: serde_json::Value = serde_json::from_str(&json).unwrap();
        crate::migrate_setup_json(&mut val);
        let l: crate::SetupLoad = serde_json::from_value(val).unwrap();
        let eg = l.graph.to_engine_graph();
        let parts: Vec<&ParticlesParams> = eg
            .nodes
            .values()
            .filter_map(|k| if let NodeKind::Particles(p) = k { Some(p) } else { None })
            .collect();
        assert_eq!(parts.len(), 1);
        assert!(parts[0].compile(1.0).slots > 0, "the graph survived the save");
        let plan = engine::codegen::generate(&eg);
        let layers = plan
            .main
            .sources
            .iter()
            .chain(plan.blurs.iter().flat_map(|b| b.2.sources.iter()))
            .filter(|s| matches!(s, engine::codegen::SourceBinding::Particles(_)))
            .count();
        assert_eq!(layers, 1, "one particle layer read");
    }
}
