//! Procedural noise FIELDS — a second kind of graph, and a genuinely
//! different data type from the images the rest of this engine moves.
//!
//! An image port carries pixels that have already been decided. A **field**
//! port carries a *function*: `f(p, seed) -> f32`, callable at any coordinate
//! the consumer likes. That distinction is the whole paradigm, and it is
//! forced by what the user asked for — a node's parameters driven by other
//! noise. If an fBm's scale is itself a field, and a Warp above it rewrites
//! the coordinates its input is sampled at, then a node cannot be evaluated
//! once and cached: the same node may be called twice in one pixel at two
//! different coordinates. So every field node compiles to its own WGSL
//! function and consumers CALL it. Data flows down the picture but the
//! coordinate and the seed flow UP the graph.
//!
//! Consequences worth knowing before editing this file:
//!
//!  - No recursion. WGSL has none, so the graph must be a DAG; [`compile`]
//!    refuses a cycle rather than emitting a shader that will not build.
//!  - Params stay uniforms, like everywhere else in this engine: a whole
//!    sub-graph's numbers live in one contiguous block reserved by the
//!    owning `Noise` node, so dragging a value never recompiles. Only
//!    rewiring does.
//!  - Nothing is rasterised on the way. A field is pointwise, so the entire
//!    sub-graph collapses into the fused pass with no intermediate texture
//!    and no bandwidth — which is what makes a deep noise graph affordable.

use crate::graph::NodeId;
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Stock graphs the Noise panel loads.
pub mod presets;
/// The field evaluated ON A SPHERE (a Noise's latlong projection).
pub mod sphere;

/// Octave cap for fBm, shared with the shader text (`__FBM_MAX__`).
pub const FBM_MAX_OCTAVES: u32 = 8;

/// A noise graph: field nodes, how they are wired, and which one is the
/// result.
///
/// Deliberately NOT the comp `Graph`. It carries none of that type's
/// baggage (readers, time bases, colour spaces, resolutions) because a field
/// has none of those things, and unlike the comp graph it is DATA — it
/// serializes into the setup as part of the node that owns it. The editor
/// still edits it through the ordinary node editor by holding the same nodes
/// as `NodeKind::Field`; this is what that editing session is saved as.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(from = "FieldGraphWire"))]
pub struct FieldGraph {
    pub nodes: BTreeMap<NodeId, FieldNode>,
    /// (consumer, socket) -> producer.
    #[cfg_attr(feature = "serde", serde(with = "edge_map"))]
    pub edges: BTreeMap<(NodeId, usize), NodeId>,
    /// The node whose value the graph is. `None` falls back to whatever
    /// nothing else consumes.
    pub out: Option<NodeId>,
    /// Where each node sits on the canvas. The compiler ignores this
    /// entirely — it is the editor's business — but it is authored state,
    /// so it belongs with the graph rather than in a side table that a
    /// saved setup would lose.
    pub layout: BTreeMap<NodeId, [f32; 2]>,
    /// Highest id ever handed out, so a re-opened graph does not reuse one.
    pub next_id: NodeId,
    /// Bypassed nodes: one that transforms or combines hands its input 0
    /// on, a generator is 0 (see [`FieldNode::bypass`]). Structural.
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "std::collections::BTreeSet::is_empty"))]
    pub disabled: std::collections::BTreeSet<NodeId>,
    /// Nodes whose controls stay on the owning Noise's panel outside the
    /// graph. The compiler ignores it, like `layout`.
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "std::collections::BTreeSet::is_empty"))]
    pub keep_open: std::collections::BTreeSet<NodeId>,
    /// Which socket layout the graph was saved with ([`FIELD_GRAPH_VERSION`]).
    /// A graph read from a file without one is version 0 and is migrated as
    /// it loads; a graph made in code is always the current one.
    pub version: u32,
}

/// The current socket layout. 1: a Warp's `amount` is socket 2 in both modes
/// (an Offset warp's `y` moved to 3).
pub const FIELD_GRAPH_VERSION: u32 = 1;

impl Default for FieldGraph {
    fn default() -> Self {
        FieldGraph {
            nodes: BTreeMap::new(),
            edges: BTreeMap::new(),
            out: None,
            layout: BTreeMap::new(),
            next_id: 0,
            disabled: Default::default(),
            keep_open: Default::default(),
            version: FIELD_GRAPH_VERSION,
        }
    }
}

/// What a saved graph reads as before it is migrated: a missing version is
/// 0, the layout from before versions existed.
#[cfg(feature = "serde")]
#[derive(serde::Deserialize, Default)]
#[serde(default)]
struct FieldGraphWire {
    nodes: BTreeMap<NodeId, FieldNode>,
    #[serde(with = "edge_map")]
    edges: BTreeMap<(NodeId, usize), NodeId>,
    out: Option<NodeId>,
    layout: BTreeMap<NodeId, [f32; 2]>,
    next_id: NodeId,
    disabled: std::collections::BTreeSet<NodeId>,
    keep_open: std::collections::BTreeSet<NodeId>,
    version: u32,
}

#[cfg(feature = "serde")]
impl From<FieldGraphWire> for FieldGraph {
    fn from(w: FieldGraphWire) -> Self {
        let mut g = FieldGraph {
            nodes: w.nodes,
            edges: w.edges,
            out: w.out,
            layout: w.layout,
            next_id: w.next_id,
            disabled: w.disabled,
            keep_open: w.keep_open,
            version: w.version,
        };
        g.migrate();
        g
    }
}

/// What a bypassed field node evaluates to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bypass {
    /// Whatever input 0 is (its literal when unwired).
    Input,
    Zero,
    One,
}

impl FieldGraph {
    /// Bring a graph saved with an older socket layout up to
    /// [`FIELD_GRAPH_VERSION`]. Idempotent.
    pub fn migrate(&mut self) {
        if self.version < 1 {
            // Offset warps had (x 1, y 2, amount 3); amount is 2 now.
            let warps: Vec<NodeId> = self
                .nodes
                .iter()
                .filter(|(_, n)| matches!(n, FieldNode::Warp { mode: WarpMode::Offset, .. }))
                .map(|(id, _)| *id)
                .collect();
            for id in warps {
                let y = self.edges.remove(&(id, 2));
                let amt = self.edges.remove(&(id, 3));
                if let Some(s) = y {
                    self.edges.insert((id, WARP_Y), s);
                }
                if let Some(s) = amt {
                    self.edges.insert((id, WARP_AMOUNT), s);
                }
            }
        }
        self.version = FIELD_GRAPH_VERSION;
    }

    /// What the graph EXPOSES to the node that owns it: every Slider and
    /// Input, by name, in id order. Sliders become widgets on the owner's
    /// panel and channels; Inputs become channels only. Two nodes with one
    /// name share a channel — set writes both — which is the predictable
    /// reading of a duplicate rather than an error nobody sees.
    pub fn exposed(&self) -> Vec<(String, bool)> {
        let mut out: Vec<(String, bool)> = Vec::new();
        for n in self.nodes.values() {
            let (name, is_input) = match n {
                FieldNode::Const { name, .. } => (name, false),
                FieldNode::Input { name, .. } => (name, true),
                _ => continue,
            };
            let name = if name.is_empty() { "slider".to_string() } else { name.clone() };
            if !out.iter().any(|(n, _)| *n == name) {
                out.push((name, is_input));
            }
        }
        out
    }
    /// The value behind an exposed name (the first node carrying it).
    pub fn exposed_value(&self, name: &str) -> Option<f32> {
        self.nodes.values().find_map(|n| match n {
            FieldNode::Const { value, name: nm } | FieldNode::Input { value, name: nm }
                if exposed_name(nm) == name =>
            {
                Some(*value)
            }
            _ => None,
        })
    }
    /// Write an exposed value into EVERY node carrying the name.
    pub fn set_exposed(&mut self, name: &str, v: f32) -> bool {
        let mut hit = false;
        for n in self.nodes.values_mut() {
            if let FieldNode::Const { value, name: nm } | FieldNode::Input { value, name: nm } = n {
                if exposed_name(nm) == name {
                    *value = v;
                    hit = true;
                }
            }
        }
        hit
    }
    pub fn input_of(&self, node: NodeId, port: usize) -> Option<NodeId> {
        self.edges.get(&(node, port)).copied().filter(|s| self.nodes.contains_key(s))
    }
    /// The Output nodes, in the order they are the owner's outputs: by id,
    /// so moving one on the canvas rewires nothing and output 0 is the first
    /// one made.
    pub fn outputs(&self) -> Vec<NodeId> {
        self.nodes.iter().filter(|(_, n)| matches!(n, FieldNode::Output)).map(|(id, _)| *id).collect()
    }
    /// How many outputs the owning Noise has: at least one.
    pub fn output_count(&self) -> usize {
        self.nodes.values().filter(|n| matches!(n, FieldNode::Output)).count().max(1)
    }
    /// This graph evaluating to `id` alone, every other Output removed.
    pub fn only_output(&self, id: NodeId) -> FieldGraph {
        let mut g = self.clone();
        g.nodes.retain(|k, n| *k == id || !matches!(n, FieldNode::Output));
        let FieldGraph { nodes, edges, .. } = &mut g;
        edges.retain(|(d, _), s| nodes.contains_key(d) && nodes.contains_key(s));
        g.out = Some(id);
        g
    }
    /// An inner node's channel by its owner-side name
    /// (`geo::inner_channel`, the 2dini's convention).
    pub fn inner_value(&self, name: &str) -> Option<f32> {
        let (n, i) = crate::geo::parse_inner(name)?;
        self.nodes.get(&n)?.literal(i)
    }
    /// Set it; false when the name is not an inner channel or the node is gone.
    pub fn set_inner(&mut self, name: &str, v: f32) -> bool {
        let Some((n, i)) = crate::geo::parse_inner(name) else { return false };
        self.nodes.get_mut(&n).is_some_and(|k| k.set_literal(i, v))
    }
    /// The node the graph evaluates to.
    pub fn output(&self) -> Option<NodeId> {
        // An explicit Output node is the answer whenever there is one: it is
        // what the author SAID the graph evaluates to, where the viewer
        // marker only says what they are looking at right now.
        if let Some(id) =
            self.nodes.iter().find(|(_, n)| matches!(n, FieldNode::Output)).map(|(id, _)| *id)
        {
            return Some(id);
        }
        self.out.filter(|id| self.nodes.contains_key(id)).or_else(|| {
            let consumed: std::collections::HashSet<NodeId> =
                self.edges.values().copied().collect();
            self.nodes.keys().copied().filter(|id| !consumed.contains(id)).last()
        })
    }
}

/// A `(consumer, socket) -> producer` map on the wire. JSON keys are
/// strings, so a tuple-keyed map cannot be written as an object: it goes
/// as a list of pairs. A setup written before this (whose noise graphs had
/// no edges yet) holds an empty object, which reads back as no edges.
#[cfg(feature = "serde")]
pub mod edge_map {
    use super::NodeId;
    use std::collections::BTreeMap;

    pub fn serialize<S: serde::Serializer>(
        m: &BTreeMap<(NodeId, usize), NodeId>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        let v: Vec<((NodeId, usize), NodeId)> = m.iter().map(|(k, v)| (*k, *v)).collect();
        serde::Serialize::serialize(&v, s)
    }

    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        d: D,
    ) -> Result<BTreeMap<(NodeId, usize), NodeId>, D::Error> {
        #[derive(serde::Deserialize)]
        #[serde(untagged)]
        enum Wire {
            List(Vec<((NodeId, usize), NodeId)>),
            Legacy(BTreeMap<String, serde::de::IgnoredAny>),
            Other(serde::de::IgnoredAny),
        }
        // The legacy form is the EMPTY object a tuple-keyed map wrote (a
        // non-empty one could never be written). Anything else is a mistake
        // to report, not to read as "no wires": a script that guessed the
        // shape got silence and a graph with nothing connected.
        match serde::Deserialize::deserialize(d)? {
            Wire::List(v) => Ok(v.into_iter().collect()),
            Wire::Legacy(m) if m.is_empty() => Ok(BTreeMap::new()),
            _ => Err(serde::de::Error::custom(
                "edges must be a list of [[consumer, input], producer], \
                 e.g. [[[2, 0], 1]] wires node 1 into input 0 of node 2",
            )),
        }
    }
}

/// An unnamed slider still needs a handle to be reached by.
fn exposed_name(n: &str) -> &str {
    if n.is_empty() { "slider" } else { n }
}

/// Which coordinate a `Coord` node hands out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CoordKind {
    #[default]
    X,
    Y,
    /// Distance from the centre of the format, in the same units as x/y.
    Radius,
    /// Angle about the centre, -1..1.
    Angle,
}

impl CoordKind {
    pub const ALL: [CoordKind; 4] =
        [CoordKind::X, CoordKind::Y, CoordKind::Radius, CoordKind::Angle];
    pub fn name(self) -> &'static str {
        match self {
            CoordKind::X => "x",
            CoordKind::Y => "y",
            CoordKind::Radius => "radius",
            CoordKind::Angle => "angle",
        }
    }
}

/// How a fractal sum folds its octaves. The same three the image-side fBm
/// has, and the same code path in the shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FieldFbmMode {
    #[default]
    Fbm,
    Turbulence,
    Ridged,
}

impl FieldFbmMode {
    pub const ALL: [FieldFbmMode; 3] =
        [FieldFbmMode::Fbm, FieldFbmMode::Turbulence, FieldFbmMode::Ridged];
    pub fn name(self) -> &'static str {
        match self {
            FieldFbmMode::Fbm => "fbm",
            FieldFbmMode::Turbulence => "turbulence",
            FieldFbmMode::Ridged => "ridged",
        }
    }
    fn code(self) -> f32 {
        match self {
            FieldFbmMode::Fbm => 0.0,
            FieldFbmMode::Turbulence => 1.0,
            FieldFbmMode::Ridged => 2.0,
        }
    }
}

/// What a Voronoi node reports about the cell a point lands in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum VoronoiMode {
    /// Distance to the nearest feature point.
    #[default]
    F1,
    /// Distance to the second nearest.
    F2,
    /// F2 - F1: bright walls along the cell borders.
    Ridges,
    /// A flat random value per cell.
    Cell,
}

impl VoronoiMode {
    pub const ALL: [VoronoiMode; 4] =
        [VoronoiMode::F1, VoronoiMode::F2, VoronoiMode::Ridges, VoronoiMode::Cell];
    pub fn name(self) -> &'static str {
        match self {
            VoronoiMode::F1 => "f1",
            VoronoiMode::F2 => "f2",
            VoronoiMode::Ridges => "f2 - f1",
            VoronoiMode::Cell => "cell id",
        }
    }
    fn code(self) -> f32 {
        match self {
            VoronoiMode::F1 => 0.0,
            VoronoiMode::F2 => 1.0,
            VoronoiMode::Ridges => 2.0,
            VoronoiMode::Cell => 3.0,
        }
    }
}

/// What a Math node does with `a` and `b` (and `k`, for the smooth ones).
///
/// Unary ops read `a` alone. `Step` is 1 where `a >= b` (b the edge);
/// `Smoothstep` ramps 0..1 across `b - k/2 .. b + k/2` (b the edge, k its
/// width, so k 0 is a step); `SmoothMin` / `SmoothMax` blend min and max
/// over a band `k` wide (Quilez's polynomial). `Pow` keeps the sign of `a`:
/// -0.5 ^ 2 is -0.25, so a signed field raised to a power stays signed.
/// Angles are radians.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum MathOp {
    #[default]
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
    Pow,
    Sin,
    Cos,
    Abs,
    Fract,
    Floor,
    Mod,
    Step,
    Smoothstep,
    Sign,
    OneMinus,
    SmoothMin,
    SmoothMax,
}

impl MathOp {
    pub const ALL: [MathOp; 19] = [
        MathOp::Add,
        MathOp::Sub,
        MathOp::Mul,
        MathOp::Div,
        MathOp::Min,
        MathOp::Max,
        MathOp::Pow,
        MathOp::Sin,
        MathOp::Cos,
        MathOp::Abs,
        MathOp::Fract,
        MathOp::Floor,
        MathOp::Mod,
        MathOp::Step,
        MathOp::Smoothstep,
        MathOp::Sign,
        MathOp::OneMinus,
        MathOp::SmoothMin,
        MathOp::SmoothMax,
    ];
    pub fn name(self) -> &'static str {
        match self {
            MathOp::Add => "add",
            MathOp::Sub => "subtract",
            MathOp::Mul => "multiply",
            MathOp::Div => "divide",
            MathOp::Min => "min",
            MathOp::Max => "max",
            MathOp::Pow => "power",
            MathOp::Sin => "sin",
            MathOp::Cos => "cos",
            MathOp::Abs => "abs",
            MathOp::Fract => "fract",
            MathOp::Floor => "floor",
            MathOp::Mod => "modulo",
            MathOp::Step => "step",
            MathOp::Smoothstep => "smoothstep",
            MathOp::Sign => "sign",
            MathOp::OneMinus => "one minus",
            MathOp::SmoothMin => "smooth min",
            MathOp::SmoothMax => "smooth max",
        }
    }
    /// Reads `a` only.
    pub fn unary(self) -> bool {
        matches!(
            self,
            MathOp::Sin | MathOp::Cos | MathOp::Abs | MathOp::Fract | MathOp::Floor | MathOp::Sign | MathOp::OneMinus
        )
    }
    /// Reads `k` as well.
    pub fn uses_k(self) -> bool {
        matches!(self, MathOp::Smoothstep | MathOp::SmoothMin | MathOp::SmoothMax)
    }
    fn code(self) -> f32 {
        self as u32 as f32
    }
}

/// A shape drawn in field space, as a mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ShapeKind {
    /// An ellipse: the two sizes are its radii.
    #[default]
    Ellipse,
    /// A rectangle: the two sizes are its half-extents.
    Box,
}

impl ShapeKind {
    pub const ALL: [ShapeKind; 2] = [ShapeKind::Ellipse, ShapeKind::Box];
    pub fn name(self) -> &'static str {
        match self {
            ShapeKind::Ellipse => "ellipse",
            ShapeKind::Box => "box",
        }
    }
    fn code(self) -> f32 {
        match self {
            ShapeKind::Ellipse => 0.0,
            ShapeKind::Box => 1.0,
        }
    }
}

/// Which axis a Gradient differentiates along.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Axis {
    #[default]
    X,
    Y,
}

impl Axis {
    pub const ALL: [Axis; 2] = [Axis::X, Axis::Y];
    pub fn name(self) -> &'static str {
        match self {
            Axis::X => "x",
            Axis::Y => "y",
        }
    }
}

/// How a Warp displaces the coordinates it hands upstream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum WarpMode {
    /// Two driver fields, straight into x and y.
    #[default]
    Offset,
    /// One driver field read as a POTENTIAL: the offset is its curl,
    /// (dF/dy, -dF/dx), which is divergence-free — so the warp swirls the
    /// domain without pooling or tearing it.
    Curl,
}

impl WarpMode {
    pub const ALL: [WarpMode; 2] = [WarpMode::Offset, WarpMode::Curl];
    pub fn name(self) -> &'static str {
        match self {
            WarpMode::Offset => "offset",
            WarpMode::Curl => "curl",
        }
    }
}

/// What a Transform field node does to the coordinate it hands upstream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum XformMode {
    /// The source turned about the centre by `angle` degrees.
    #[default]
    Rotate,
    /// The source scaled about the centre (2 = twice as big).
    Scale,
    /// The source's x laid round the centre (one turn = `spokes` units of
    /// x) and its y out along the radius: stripes become rings or spokes.
    Polar,
    /// The inverse: a picture made round the centre unrolled into a strip.
    Cartesian,
    /// The source's cell from the centre, `period` big, repeated.
    Tile,
    /// The same, every other cell mirrored, so the repeat has no seam.
    Mirror,
}

impl XformMode {
    pub const ALL: [XformMode; 6] = [
        XformMode::Rotate,
        XformMode::Scale,
        XformMode::Polar,
        XformMode::Cartesian,
        XformMode::Tile,
        XformMode::Mirror,
    ];
    pub fn name(self) -> &'static str {
        match self {
            XformMode::Rotate => "rotate",
            XformMode::Scale => "scale",
            XformMode::Polar => "polar",
            XformMode::Cartesian => "cartesian",
            XformMode::Tile => "tile",
            XformMode::Mirror => "mirror",
        }
    }
    /// The mode's own sockets (3, 4).
    pub fn params(self) -> &'static [&'static str] {
        match self {
            XformMode::Rotate => &["angle"],
            XformMode::Scale => &["scale x", "scale y"],
            XformMode::Polar | XformMode::Cartesian => &["spokes", "radius"],
            XformMode::Tile | XformMode::Mirror => &["period x", "period y"],
        }
    }
    fn code(self) -> f32 {
        self as u32 as f32
    }
}

/// `nzf_xform` in the shader: the point a Transform's source is read at.
pub fn xform_cpu(p: [f32; 2], c: [f32; 2], a: f32, b: f32, mode: XformMode) -> [f32; 2] {
    let d = [p[0] - c[0], p[1] - c[1]];
    let tau = std::f32::consts::TAU;
    let g = |x: f32| if x.abs() < 1e-5 { 1e-5f32.copysign(x) } else { x };
    match mode {
        XformMode::Rotate => {
            let (sn, cs) = a.to_radians().sin_cos();
            [c[0] + cs * d[0] + sn * d[1], c[1] - sn * d[0] + cs * d[1]]
        }
        XformMode::Scale => [c[0] + d[0] / g(a), c[1] + d[1] / g(b)],
        XformMode::Polar => {
            let th = d[1].atan2(d[0]) / tau + 0.5;
            [th * a, (d[0] * d[0] + d[1] * d[1]).sqrt() * b]
        }
        XformMode::Cartesian => {
            let th = (p[0] / g(a) - 0.5) * tau;
            let r = p[1] / g(b);
            [c[0] + r * th.cos(), c[1] + r * th.sin()]
        }
        XformMode::Tile | XformMode::Mirror => {
            let per = [a.abs().max(1e-5), b.abs().max(1e-5)];
            let f = |i: usize| {
                let t = d[i] / per[i];
                let u = if mode == XformMode::Tile {
                    t - t.floor()
                } else {
                    let h = t * 0.5;
                    1.0 - ((h - h.floor()) * 2.0 - 1.0).abs()
                };
                c[i] + u * per[i]
            };
            [f(0), f(1)]
        }
    }
}

/// One node of a noise graph.
///
/// Every numeric field here is a LITERAL that an input can override: wire a
/// field into `scale` and the literal stops being read. That is what "an
/// fBm whose parameters are themselves noise" means in practice, and it is
/// why the input list and the params below run in step ([`FieldNode::inputs`]).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FieldNode {
    /// The coordinate itself — where a graph that depends on WHERE it is
    /// starts. Normalized so 0..1 spans the format's width.
    Coord { kind: CoordKind, scale: f32 },
    /// The slider. Named, because its name is how it appears OUTSIDE the
    /// graph: every Slider becomes a widget on the owning Noise node's panel
    /// and a channel the patch bay can drive.
    Const {
        value: f32,
        #[cfg_attr(feature = "serde", serde(default))]
        name: String,
    },
    /// A data input: a nodule on the owning Noise node with NO widget. The
    /// value arrives from outside — a cable in the comp's link mode — and
    /// the node hands it into the graph. A Slider without the slider.
    Input {
        name: String,
        #[cfg_attr(feature = "serde", serde(default))]
        value: f32,
    },
    Fbm {
        mode: FieldFbmMode,
        scale: [f32; 2],
        offset: [f32; 2],
        lacunarity: f32,
        gain: f32,
        seed: f32,
        /// Multiplier on the Noise node's global speed. 0 freezes THIS
        /// generator while the rest of the graph keeps moving; 2 runs it at
        /// double. Not drivable, like `octaves`: it is a rate, and a rate
        /// that varies per pixel is not a rate.
        speed: f32,
        /// NOT drivable: it is the loop bound. A per-pixel octave count
        /// costs the worst case anyway and quantises into visible bands.
        octaves: u32,
        /// Uniform scale: multiplies BOTH `scale` axes, so the noise can be
        /// sized in one move without losing its aspect. Socket 7 (appended,
        /// so every older wire and channel keeps its index); 1 for a setup
        /// from before it.
        #[cfg_attr(feature = "serde", serde(default = "one_f32"))]
        uniform: f32,
    },
    Voronoi {
        mode: VoronoiMode,
        scale: [f32; 2],
        /// 0 = a regular lattice, 1 = fully scattered feature points.
        jitter: f32,
        seed: f32,
        /// Multiplier on the Noise node's global speed; see `Fbm::speed`.
        speed: f32,
    },
    Math {
        op: MathOp,
        a: f32,
        b: f32,
        /// The smooth ops' width (socket 2, appended); 0.1 for a setup from
        /// before it.
        #[cfg_attr(feature = "serde", serde(default = "tenth_f32"))]
        k: f32,
    },
    Mix { a: f32, b: f32, t: f32 },
    Remap { in_lo: f32, in_hi: f32, out_lo: f32, out_hi: f32, clamp: bool },
    /// Rewrites the coordinate its source is evaluated at — the domain warp
    /// that makes a noise graph worth having.
    Warp { mode: WarpMode, amount: f32 },
    /// Shifts the seed handed to everything above it, so one sub-graph can
    /// be reused as several uncorrelated ones.
    Seed { shift: f32 },
    /// Rewrites the coordinate its source is sampled at, like a Warp but by
    /// a rule: rotate, scale, polar <-> cartesian, tile, mirror. Sockets
    /// are field 0, centre x 1, centre y 2, then the mode's own one or two
    /// (3, 4) — each mode keeps its own numbers, so flipping it loses none.
    Xform {
        mode: XformMode,
        center: [f32; 2],
        /// Degrees.
        angle: f32,
        scale: [f32; 2],
        /// (spokes, radius scale) for polar and cartesian.
        polar: [f32; 2],
        period: [f32; 2],
    },
    /// Finite-difference derivative of its input.
    Gradient { axis: Axis, step: f32 },
    /// A roto drawn IN the field graph: a closed spline, 1 inside and 0
    /// outside, feathered per point. The same outline machinery as the comp
    /// Spline (`spline_polyline`), but its points live in FIELD space — x is
    /// 0..1 across the width, y in the same units — so it is read wherever
    /// the graph asks: a Warp above it bends the roto's edge, and its offset
    /// and feather are sockets like any other. Points are edited in the
    /// viewer while inside the Noise node.
    Spline {
        points: Vec<crate::graph::SplinePoint>,
        mode: crate::graph::SplineMode,
        /// Multiplies every point's own feather.
        feather: f32,
        offset: [f32; 2],
    },
    /// A mask drawn IN the field graph: 1 inside the shape, 0 outside,
    /// feathered across the edge.
    ///
    /// The other Mask node reads a matte from the comp; this one needs
    /// nothing from outside, so a region can be defined where it is used.
    /// Every one of its numbers is drivable like any other socket, so the
    /// shape can be moved, resized or softened by another field — a circle
    /// whose radius is itself noise is a perfectly good mask.
    Shape { kind: ShapeKind, center: [f32; 2], size: [f32; 2], feather: f32 },
    /// The MASK wired into the owning Noise node, as a field.
    ///
    /// This is the one thing in a field graph that comes from outside it: a
    /// spline, a key, any matte in the comp, read as a number per pixel. Mix
    /// something through it and the field changes only where the mask is —
    /// finer noise inside a shape, say.
    ///
    /// Sampled at the PIXEL, not at the field coordinate: the mask is a
    /// region of the picture, so a Warp further up the graph moves the noise
    /// through it rather than dragging it along. Unwired it reads 1, the
    /// same convention every other matte input here follows.
    MaskIn,
    /// What the graph evaluates to. A marker, not a transform: it passes its
    /// input straight through.
    ///
    /// The viewer marker inside a dive is a PREVIEW — you move it around to
    /// look at things — whereas this is structural. Keeping the two apart
    /// means parking the viewer on an intermediate node to inspect it cannot
    /// silently change what the Noise node renders.
    Output,
}

#[cfg(feature = "serde")]
fn one_f32() -> f32 {
    1.0
}

#[cfg(feature = "serde")]
fn tenth_f32() -> f32 {
    0.1
}

impl Default for FieldNode {
    fn default() -> Self {
        FieldNode::Fbm {
            mode: FieldFbmMode::Fbm,
            scale: [0.25, 0.25],
            offset: [0.0, 0.0],
            lacunarity: 2.0,
            gain: 0.5,
            seed: 0.0,
            octaves: 5,
            speed: 1.0,
            uniform: 1.0,
        }
    }
}

/// An input socket: its label, and the uniform component holding the
/// literal it overrides.
pub struct FieldInput {
    pub name: &'static str,
    /// Offset of the literal within the node's own uniform block, in floats.
    pub slot: usize,
}

const fn fi(name: &'static str, slot: usize) -> FieldInput {
    FieldInput { name, slot }
}

/// A Warp's `amount` socket, in BOTH modes.
pub const WARP_AMOUNT: usize = 2;
/// An Offset Warp's `y` socket (Curl has none).
pub const WARP_Y: usize = 3;

impl FieldNode {
    pub fn name(&self) -> &'static str {
        match self {
            FieldNode::Coord { .. } => "Coord",
            // A Const IS the slider: a keyframeable number that wires into any
            // socket by an ordinary edge. That is the one way a float gets
            // driven in a field graph — no second cable system.
            FieldNode::Const { .. } => "Slider",
            FieldNode::Input { .. } => "Input",
            FieldNode::Fbm { .. } => "fBm",
            FieldNode::Voronoi { .. } => "Voronoi",
            FieldNode::Math { .. } => "Math",
            FieldNode::Mix { .. } => "Mix",
            FieldNode::Remap { .. } => "Remap",
            FieldNode::Warp { .. } => "Warp",
            FieldNode::Seed { .. } => "Seed",
            FieldNode::Xform { .. } => "Transform",
            FieldNode::Gradient { .. } => "Gradient",
            FieldNode::Output => "Output",
            FieldNode::MaskIn => "Mask",
            FieldNode::Shape { .. } => "Shape",
            FieldNode::Spline { .. } => "Roto",
        }
    }

    /// Sockets, in order. Index 0 of a node that HAS a source (Warp, Seed,
    /// Gradient) is that source — the field being transformed — and carries
    /// no literal, so its `slot` is unused.
    pub fn inputs(&self) -> Vec<FieldInput> {
        match self {
            FieldNode::Coord { .. }
            | FieldNode::Const { .. }
            | FieldNode::Input { .. }
            | FieldNode::MaskIn => Vec::new(),
            FieldNode::Fbm { .. } => vec![
                fi("scale x", 0),
                fi("scale y", 1),
                fi("offset x", 2),
                fi("offset y", 3),
                fi("lacunarity", 4),
                fi("gain", 5),
                fi("seed", 6),
                fi("scale", 10),
                // Coordinates: wired, they replace the pixel's x / y where
                // the noise is sampled. No literal (slot 11 is unused).
                fi("x", 11),
                fi("y", 11),
            ],
            FieldNode::Voronoi { .. } => vec![
                fi("scale x", 0),
                fi("scale y", 1),
                fi("jitter", 2),
                fi("seed", 3),
                fi("x", 6),
                fi("y", 7),
            ],
            // Header 0 is the outline's counts; the literals live in header
            // 1 (lanes 4..6), points and feathers after.
            FieldNode::Spline { .. } => {
                vec![fi("offset x", 4), fi("offset y", 5), fi("feather", 6)]
            }
            FieldNode::Shape { .. } => vec![
                fi("centre x", 0),
                fi("centre y", 1),
                fi("size x", 2),
                fi("size y", 3),
                fi("feather", 4),
            ],
            FieldNode::Math { .. } => vec![fi("a", 0), fi("b", 1), fi("k", 3)],
            FieldNode::Mix { .. } => vec![fi("a", 0), fi("b", 1), fi("t", 2)],
            FieldNode::Remap { .. } => vec![fi("field", 0)],
            // The SAME index means the same thing in both modes (amount is
            // socket 2 either way), so flipping the mode keeps every wire
            // and key: Offset only appends `y`. Graphs saved before this
            // order are migrated on load (`FieldGraph::version`).
            FieldNode::Warp { mode, .. } => match mode {
                WarpMode::Offset => {
                    vec![fi("field", 0), fi("x", 1), fi("amount", 3), fi("y", 2)]
                }
                WarpMode::Curl => vec![fi("field", 0), fi("potential", 1), fi("amount", 3)],
            },
            FieldNode::Seed { .. } => vec![fi("field", 0), fi("shift", 1)],
            FieldNode::Xform { mode, .. } => {
                let mut v = vec![fi("field", 0), fi("centre x", 0), fi("centre y", 1)];
                for (i, n) in mode.params().iter().enumerate() {
                    v.push(fi(n, 2 + i));
                }
                v
            }
            FieldNode::Gradient { .. } => vec![fi("field", 0)],
            FieldNode::Output => vec![fi("field", 0)],
        }
    }

    /// The literal behind socket `i` — the number an unwired socket reads.
    /// This is what animation and the patch bay drive: a keyed or cabled
    /// field param is this literal changing over time, exactly as a comp
    /// node's param would. Sockets that carry a FIELD rather than a number
    /// (a Warp's source) have none.
    pub fn literal(&self, i: usize) -> Option<f32> {
        Some(match (self, i) {
            // No socket, but a channel: the slider's own value.
            (FieldNode::Const { value, .. }, 0) => *value,
            (FieldNode::Input { value, .. }, 0) => *value,
            (FieldNode::Fbm { scale, .. }, 0) => scale[0],
            (FieldNode::Fbm { scale, .. }, 1) => scale[1],
            (FieldNode::Fbm { offset, .. }, 2) => offset[0],
            (FieldNode::Fbm { offset, .. }, 3) => offset[1],
            (FieldNode::Fbm { lacunarity, .. }, 4) => *lacunarity,
            (FieldNode::Fbm { gain, .. }, 5) => *gain,
            (FieldNode::Fbm { seed, .. }, 6) => *seed,
            (FieldNode::Fbm { uniform, .. }, 7) => *uniform,
            (FieldNode::Voronoi { scale, .. }, 0) => scale[0],
            (FieldNode::Voronoi { scale, .. }, 1) => scale[1],
            (FieldNode::Voronoi { jitter, .. }, 2) => *jitter,
            (FieldNode::Voronoi { seed, .. }, 3) => *seed,
            (FieldNode::Shape { center, .. }, 0) => center[0],
            (FieldNode::Shape { center, .. }, 1) => center[1],
            (FieldNode::Shape { size, .. }, 2) => size[0],
            (FieldNode::Shape { size, .. }, 3) => size[1],
            (FieldNode::Shape { feather, .. }, 4) => *feather,
            (FieldNode::Math { a, .. }, 0) => *a,
            (FieldNode::Math { b, .. }, 1) => *b,
            (FieldNode::Math { k, .. }, 2) => *k,
            (FieldNode::Mix { a, .. }, 0) => *a,
            (FieldNode::Mix { b, .. }, 1) => *b,
            (FieldNode::Mix { t, .. }, 2) => *t,
            (FieldNode::Warp { amount, .. }, WARP_AMOUNT) => *amount,
            (FieldNode::Seed { shift }, 1) => *shift,
            (FieldNode::Xform { center, .. }, 1) => center[0],
            (FieldNode::Xform { center, .. }, 2) => center[1],
            (FieldNode::Xform { mode: XformMode::Rotate, angle, .. }, 3) => *angle,
            (FieldNode::Xform { mode: XformMode::Scale, scale, .. }, i @ 3..=4) => scale[i - 3],
            (FieldNode::Xform { mode: XformMode::Polar | XformMode::Cartesian, polar, .. }, i @ 3..=4) => polar[i - 3],
            (FieldNode::Xform { mode: XformMode::Tile | XformMode::Mirror, period, .. }, i @ 3..=4) => period[i - 3],
            _ => return None,
        })
    }

    /// Write the literal behind socket `i`; false if there is none.
    pub fn set_literal(&mut self, i: usize, v: f32) -> bool {
        let slot: &mut f32 = match (self, i) {
            (FieldNode::Const { value, .. }, 0) => value,
            (FieldNode::Input { value, .. }, 0) => value,
            (FieldNode::Fbm { scale, .. }, 0) => &mut scale[0],
            (FieldNode::Fbm { scale, .. }, 1) => &mut scale[1],
            (FieldNode::Fbm { offset, .. }, 2) => &mut offset[0],
            (FieldNode::Fbm { offset, .. }, 3) => &mut offset[1],
            (FieldNode::Fbm { lacunarity, .. }, 4) => lacunarity,
            (FieldNode::Fbm { gain, .. }, 5) => gain,
            (FieldNode::Fbm { seed, .. }, 6) => seed,
            (FieldNode::Fbm { uniform, .. }, 7) => uniform,
            (FieldNode::Voronoi { scale, .. }, 0) => &mut scale[0],
            (FieldNode::Voronoi { scale, .. }, 1) => &mut scale[1],
            (FieldNode::Voronoi { jitter, .. }, 2) => jitter,
            (FieldNode::Voronoi { seed, .. }, 3) => seed,
            (FieldNode::Shape { center, .. }, 0) => &mut center[0],
            (FieldNode::Shape { center, .. }, 1) => &mut center[1],
            (FieldNode::Shape { size, .. }, 2) => &mut size[0],
            (FieldNode::Shape { size, .. }, 3) => &mut size[1],
            (FieldNode::Shape { feather, .. }, 4) => feather,
            (FieldNode::Math { a, .. }, 0) => a,
            (FieldNode::Math { b, .. }, 1) => b,
            (FieldNode::Math { k, .. }, 2) => k,
            (FieldNode::Mix { a, .. }, 0) => a,
            (FieldNode::Mix { b, .. }, 1) => b,
            (FieldNode::Mix { t, .. }, 2) => t,
            (FieldNode::Warp { amount, .. }, WARP_AMOUNT) => amount,
            (FieldNode::Seed { shift }, 1) => shift,
            (FieldNode::Xform { center, .. }, 1) => &mut center[0],
            (FieldNode::Xform { center, .. }, 2) => &mut center[1],
            (FieldNode::Xform { mode: XformMode::Rotate, angle, .. }, 3) => angle,
            (FieldNode::Xform { mode: XformMode::Scale, scale, .. }, i @ 3..=4) => &mut scale[i - 3],
            (FieldNode::Xform { mode: XformMode::Polar | XformMode::Cartesian, polar, .. }, i @ 3..=4) => &mut polar[i - 3],
            (FieldNode::Xform { mode: XformMode::Tile | XformMode::Mirror, period, .. }, i @ 3..=4) => &mut period[i - 3],
            _ => return false,
        };
        *slot = v;
        true
    }

    /// How many animatable channels the node has: one per socket, plus the
    /// slider's own value, which has no socket to sit behind.
    pub fn channel_count(&self) -> usize {
        match self {
            FieldNode::Const { .. } | FieldNode::Input { .. } => 1,
            _ => self.inputs().len(),
        }
    }

    /// What socket `i` reads with nothing wired: its literal, or silence
    /// where it is the field being transformed.
    pub fn unwired(&self, i: usize) -> f32 {
        if i == 0 && self.has_source() { 0.0 } else { self.literal(i).unwrap_or(0.0) }
    }

    /// vec4s this node needs in the shared uniform block.
    pub fn slots(&self) -> usize {
        match self {
            // fBm's seven drivable params plus its octave count fill two
            // vec4s exactly, so its mode needs a third lane of its own.
            FieldNode::Fbm { .. } => 3,
            FieldNode::Voronoi { .. } | FieldNode::Warp { .. } | FieldNode::Shape { .. } | FieldNode::Xform { .. } => 2,
            // Two headers, then the subdivided outline: points 2 per vec4,
            // feathers 4 per vec4. The COUNT is topology (it moves the slot
            // span); everything else in here is a uniform.
            FieldNode::Spline { points, .. } => {
                let n = crate::codegen::spline_samples(points.len());
                2 + n.div_ceil(2) + n.div_ceil(4)
            }
            _ => 1,
        }
    }

    /// Whether this kind reads a field on input 0 (rather than a literal).
    fn has_source(&self) -> bool {
        matches!(
            self,
            FieldNode::Warp { .. }
                | FieldNode::Seed { .. }
                | FieldNode::Gradient { .. }
                | FieldNode::Remap { .. }
                | FieldNode::Xform { .. }
                | FieldNode::Output
        )
    }

    /// What the node is while disabled. A generator's input 0 is one of its
    /// NUMBERS (an fBm's scale), not a picture to hand on, so it goes silent.
    pub fn bypass(&self) -> Bypass {
        match self {
            FieldNode::Remap { .. }
            | FieldNode::Warp { .. }
            | FieldNode::Seed { .. }
            | FieldNode::Xform { .. }
            | FieldNode::Gradient { .. }
            | FieldNode::Output
            | FieldNode::Math { .. }
            | FieldNode::Mix { .. } => Bypass::Input,
            // No matte reads 1, the same as an unwired one.
            FieldNode::MaskIn => Bypass::One,
            FieldNode::Coord { .. }
            | FieldNode::Const { .. }
            | FieldNode::Input { .. }
            | FieldNode::Fbm { .. }
            | FieldNode::Voronoi { .. }
            | FieldNode::Spline { .. }
            | FieldNode::Shape { .. } => Bypass::Zero,
        }
    }

    /// The node's own numbers, written into `v` at `base` (float index).
    pub fn pack(&self, base: usize, v: &mut [f32]) {
        let put = |v: &mut [f32], i: usize, x: f32| {
            if base + i < v.len() {
                v[base + i] = x;
            }
        };
        match *self {
            FieldNode::Coord { kind, scale } => {
                put(v, 0, scale);
                put(
                    v,
                    1,
                    match kind {
                        CoordKind::X => 0.0,
                        CoordKind::Y => 1.0,
                        CoordKind::Radius => 2.0,
                        CoordKind::Angle => 3.0,
                    },
                );
            }
            FieldNode::Const { value, .. } | FieldNode::Input { value, .. } => put(v, 0, value),
            FieldNode::Fbm {
                mode,
                scale,
                offset,
                lacunarity,
                gain,
                seed,
                octaves,
                speed,
                uniform,
            } => {
                put(v, 0, scale[0]);
                put(v, 1, scale[1]);
                put(v, 2, offset[0]);
                put(v, 3, offset[1]);
                put(v, 4, lacunarity);
                put(v, 5, gain);
                put(v, 6, seed);
                put(v, 7, octaves.clamp(1, FBM_MAX_OCTAVES) as f32);
                // The mode is a uniform, not topology: switching fold is a
                // param edit, the same as it is on the image-side fBm.
                put(v, 8, mode.code());
                put(v, 9, speed);
                put(v, 10, uniform);
            }
            FieldNode::Voronoi { mode, scale, jitter, seed, speed } => {
                put(v, 0, scale[0]);
                put(v, 1, scale[1]);
                put(v, 2, jitter);
                put(v, 3, seed);
                put(v, 4, mode.code());
                put(v, 5, speed);
            }
            FieldNode::Math { op, a, b, k } => {
                put(v, 0, a);
                put(v, 1, b);
                put(v, 2, op.code());
                put(v, 3, k);
            }
            FieldNode::Mix { a, b, t } => {
                put(v, 0, a);
                put(v, 1, b);
                put(v, 2, t);
            }
            FieldNode::Remap { in_lo, in_hi, out_lo, out_hi, clamp } => {
                put(v, 0, in_lo);
                put(v, 1, in_hi);
                put(v, 2, out_lo);
                put(v, 3, out_hi);
                let _ = clamp;
            }
            FieldNode::Warp { mode, amount } => {
                put(v, 0, 0.0);
                put(v, 1, 0.0);
                put(v, 2, 0.0);
                put(v, 3, amount);
                put(v, 4, if mode == WarpMode::Curl { 1.0 } else { 0.0 });
            }
            FieldNode::Seed { shift } => {
                put(v, 0, 0.0);
                put(v, 1, shift);
            }
            FieldNode::Xform { mode, center, .. } => {
                put(v, 0, center[0]);
                put(v, 1, center[1]);
                put(v, 2, self.literal(3).unwrap_or(0.0));
                put(v, 3, self.literal(4).unwrap_or(0.0));
                put(v, 4, mode.code());
            }
            FieldNode::Gradient { step, .. } => put(v, 0, step.max(1e-4)),
            FieldNode::Spline { ref points, mode, feather, offset } => {
                let sp = crate::graph::SplineParams {
                    points: points.clone(),
                    mode,
                    ..Default::default()
                };
                // Field space already, no pixel scale: expand is 0 and the
                // transform identity, so this is pure subdivision.
                let poly = crate::codegen::spline_polyline(&sp, [1.0, 1.0]);
                let n = poly.len();
                let foff = 2 + n.div_ceil(2); // vec4s from base to the feathers
                put(v, 0, n as f32);
                put(v, 1, foff as f32);
                put(v, 4, offset[0]);
                put(v, 5, offset[1]);
                put(v, 6, feather);
                for (i, (pt, fe)) in poly.iter().enumerate() {
                    put(v, 8 + i * 2, pt[0]);
                    put(v, 8 + i * 2 + 1, pt[1]);
                    put(v, foff * 4 + i, *fe);
                }
            }
            FieldNode::Shape { kind, center, size, feather } => {
                put(v, 0, center[0]);
                put(v, 1, center[1]);
                put(v, 2, size[0]);
                put(v, 3, size[1]);
                put(v, 4, feather);
                put(v, 5, kind.code());
            }
            // Nothing to pack: markers and inputs carry no numbers.
            FieldNode::Output | FieldNode::MaskIn => {}
        }
    }

    /// Structure that must force a recompile: everything the emitted code
    /// branches on, and nothing the uniform carries.
    pub fn topo_tag(&self) -> u64 {
        match self {
            FieldNode::Coord { kind, .. } => 1 + (*kind as u64) * 16,
            FieldNode::Const { .. } | FieldNode::Input { .. } => 2,
            FieldNode::Fbm { .. } => 3,
            FieldNode::Voronoi { .. } => 4,
            FieldNode::Math { .. } => 5,
            FieldNode::Mix { .. } => 6,
            // The clamp is a branch in the emitted code.
            FieldNode::Remap { clamp, .. } => 7 + (*clamp as u64) * 16,
            // The two warp modes read a different number of inputs.
            FieldNode::Warp { mode, .. } => 8 + (*mode as u64) * 16,
            FieldNode::Seed { .. } => 9,
            // The mode decides how many sockets are read.
            FieldNode::Xform { mode, .. } => 15 + (*mode as u64) * 16,
            FieldNode::Gradient { axis, .. } => 10 + (*axis as u64) * 16,
            FieldNode::Output => 11,
            FieldNode::MaskIn => 12,
            FieldNode::Shape { .. } => 13,
            // The subdivided count sets the slot span, like the comp Spline.
            FieldNode::Spline { points, .. } => {
                14 + (crate::codegen::spline_samples(points.len()) as u64) * 16
            }
        }
    }
}

/// Where each field node's uniform block starts, in vec4s from the owning
/// Noise node's base, and the total the Noise node must reserve.
///
/// Sorted by node id so the compiler and the packer agree without having to
/// pass a layout between them.
pub fn slot_map(g: &FieldGraph) -> (BTreeMap<NodeId, usize>, usize) {
    let mut map = BTreeMap::new();
    let mut at = 0usize;
    for (id, f) in &g.nodes {
        map.insert(*id, at);
        at += f.slots();
    }
    (map, at)
}

/// Pack a whole sub-graph's numbers into the block reserved at `base`.
pub fn pack(g: &FieldGraph, base: usize, v: &mut [f32]) {
    let (map, _) = slot_map(g);
    for (id, off) in &map {
        if let Some(f) = g.nodes.get(id) {
            f.pack(base + off * 4, v);
        }
    }
}

/// Everything about a sub-graph that changes the emitted code: kinds, the
/// wiring, and the node ids the layout is keyed on.
pub fn topo_tag(g: &FieldGraph) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    let mut mix = |x: u64| {
        h ^= x;
        h = h.wrapping_mul(0x100000001b3);
    };
    for (id, f) in &g.nodes {
        mix(*id);
        // The octave count is a loop BOUND, not a branch, so it stays out of
        // the tag: turning octaves up is a param edit.
        mix(f.topo_tag());
    }
    for ((dst, port), src) in &g.edges {
        mix(*dst ^ (*port as u64) << 32);
        mix(*src);
    }
    mix(g.out.unwrap_or(u64::MAX));
    for id in &g.disabled {
        mix(0xD15A_B1ED ^ *id);
    }
    h
}

/// The shared WGSL every noise graph calls into. Appended once, ahead of the
/// per-node functions.
///
/// The gradient noise itself is NOT redefined here: it reuses `fbm_noise` /
/// `fbm_core` from the main prelude, so a field fBm and the image-side fBm
/// are the same noise and match pixel for pixel.
pub const FIELD_WGSL: &str = r#"
// A feature point inside cell `c`, scattered by `jit`.
fn nzf_cell(c: vec2f, jit: f32, seed: u32, t: f32) -> vec2f {
    let h = fbm_hash(bitcast<u32>(i32(c.x)) ^ fbm_hash(bitcast<u32>(i32(c.y)) ^ seed));
    let rx = f32(h & 0xffffu) / 65535.0;
    let ry = f32((h >> 16u) & 0xffffu) / 65535.0;
    var o = (vec2f(rx, ry) - vec2f(0.5)) * clamp(jit, 0.0, 1.0);
    // Cellular noise is 2D, so it has no third axis to evolve along the way
    // fBm does. Instead each feature point ORBITS inside its own cell: the
    // pattern boils in place rather than sliding past.
    if (t != 0.0) {
        let sn = sin(t);
        let cs = cos(t);
        o = vec2f(cs * o.x - sn * o.y, sn * o.x + cs * o.y);
    }
    return c + vec2f(0.5) + o;
}
// A flat random value for the cell a point lands in.
fn nzf_cell_value(c: vec2f, seed: u32) -> f32 {
    let h = fbm_hash(bitcast<u32>(i32(c.x)) ^ fbm_hash(bitcast<u32>(i32(c.y)) ^ (seed + 7919u)));
    return f32(h & 0xffffffu) / 16777215.0;
}
// Worley / cellular: the 3x3 neighbourhood is enough while the jitter stays
// inside the cell, which is what clamping it to 0..1 guarantees.
fn nzf_voronoi(p: vec2f, jit: f32, seed: u32, mode: f32, t: f32) -> f32 {
    let base = floor(p);
    var f1 = 1e9;
    var f2 = 1e9;
    var best = vec2f(0.0);
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            let c = base + vec2f(f32(i), f32(j));
            let d = distance(p, nzf_cell(c, jit, seed, t));
            if (d < f1) {
                f2 = f1;
                f1 = d;
                best = c;
            } else if (d < f2) {
                f2 = d;
            }
        }
    }
    if (mode == 1.0) { return clamp(f2, 0.0, 1.0); }
    if (mode == 2.0) { return clamp(f2 - f1, 0.0, 1.0); }
    if (mode == 3.0) { return nzf_cell_value(best, seed); }
    return clamp(f1, 0.0, 1.0);
}
// A shape as a mask: signed distance in field units, feathered to
// coverage. Feather 0 is a hard edge, which is why the half-width is
// floored rather than the smoothstep being skipped.
fn nzf_shape(p: vec2f, c: vec2f, sz: vec2f, feather: f32, kind: f32) -> f32 {
    let s = max(abs(sz), vec2f(1e-5));
    var d: f32;
    if (kind == 1.0) {
        let q = abs(p - c) - s;
        d = length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0);
    } else {
        // An ellipse has no closed-form distance; scaling the unit-circle
        // one by the smaller radius is the usual approximation and is
        // exact for a circle.
        let q = (p - c) / s;
        d = (length(q) - 1.0) * min(s.x, s.y);
    }
    let h = max(feather * 0.5, 1e-5);
    return 1.0 - smoothstep(-h, h, d);
}
// A closed outline as a mask, in FIELD units: the comp Spline's walk without
// its pixel scale. Header 0 = (count, vec4 offset of the feathers); header 1
// = (offset x, offset y, feather scale); points 2 per vec4 from base+2.
fn nzf_spt(base: u32, i: u32) -> vec2f {
    let v = P.v[base + 2u + (i >> 1u)];
    return select(v.xy, v.zw, (i & 1u) == 1u);
}
fn nzf_sfeather(base: u32, i: u32) -> f32 {
    let q = P.v[base + u32(P.v[base].y) + (i >> 2u)];
    let k = i & 3u;
    if (k == 0u) { return q.x; }
    if (k == 1u) { return q.y; }
    if (k == 2u) { return q.z; }
    return q.w;
}
fn nzf_spline(p0: vec2f, base: u32, off: vec2f, fscale: f32) -> f32 {
    let n = u32(P.v[base].x);
    if (n < 3u) { return 0.0; }
    let p = p0 - off;
    var d = 1e20;
    var feath = 0.0;
    var sgn = 1.0;
    var j = n - 1u;
    for (var i = 0u; i < n; i = i + 1u) {
        let a = nzf_spt(base, j);
        let b = nzf_spt(base, i);
        let e = a - b;
        let w = p - b;
        let t = clamp(dot(w, e) / max(dot(e, e), 1e-12), 0.0, 1.0);
        let bq = w - e * t;
        let dd = dot(bq, bq);
        if (dd < d) {
            d = dd;
            feath = mix(nzf_sfeather(base, i), nzf_sfeather(base, j), t);
        }
        // Winding, so the outline's inside is inside whichever way it was
        // drawn.
        // Each comparison PARENTHESISED: inside a `vec3<bool>(...)`
        // constructor WGSL reads a bare `p.y < a.y` as the start of a
        // template list and fails to parse. The comp's spline_mask has the
        // same parentheses for the same reason.
        let c = vec3<bool>((p.y >= b.y), (p.y < a.y), (e.x * w.y > e.y * w.x));
        if (all(c) || !any(c)) { sgn = -sgn; }
        j = i;
    }
    let dist = sqrt(d) * sgn;             // negative inside
    let h = max(feath * fscale * 0.5, 1e-6);
    return 1.0 - smoothstep(-h, h, dist);
}
// `xform_cpu`: the point a Transform's source is read at. Codes are
// `XformMode as u32`.
fn nzf_xform(p: vec2f, c: vec2f, a: f32, b: f32, mode: f32) -> vec2f {
    let d = p - c;
    if (mode == 0.0) {
        let r = radians(a);
        let cs = cos(r);
        let sn = sin(r);
        return c + vec2f(cs * d.x + sn * d.y, -sn * d.x + cs * d.y);
    }
    let ga = select(a, select(-1e-5, 1e-5, a >= 0.0), abs(a) < 1e-5);
    let gb = select(b, select(-1e-5, 1e-5, b >= 0.0), abs(b) < 1e-5);
    if (mode == 1.0) { return c + d / vec2f(ga, gb); }
    if (mode == 2.0) {
        return vec2f((atan2(d.y, d.x) * 0.15915494 + 0.5) * a, length(d) * b);
    }
    if (mode == 3.0) {
        let th = (p.x / ga - 0.5) * 6.28318531;
        return c + vec2f(cos(th), sin(th)) * (p.y / gb);
    }
    let per = max(abs(vec2f(a, b)), vec2f(1e-5));
    let t = d / per;
    if (mode == 4.0) { return c + (t - floor(t)) * per; }
    let h = t * 0.5;
    return c + (vec2f(1.0) - abs((h - floor(h)) * 2.0 - vec2f(1.0))) * per;
}
// Codes are `MathOp as u32`. The op is a uniform, so the branch is the
// same for every pixel.
fn nzf_math(a: f32, b: f32, k: f32, op: f32) -> f32 {
    if (op < 6.5) {
        if (op == 1.0) { return a - b; }
        if (op == 2.0) { return a * b; }
        if (op == 3.0) { return a / select(b, 1e-5, abs(b) < 1e-5); }
        if (op == 4.0) { return min(a, b); }
        if (op == 5.0) { return max(a, b); }
        if (op == 6.0) { return select(1.0, -1.0, a < 0.0) * pow(abs(a), b); }
        return a + b;
    }
    if (op == 7.0) { return sin(a); }
    if (op == 8.0) { return cos(a); }
    if (op == 9.0) { return abs(a); }
    if (op == 10.0) { return a - floor(a); }
    if (op == 11.0) { return floor(a); }
    if (op == 12.0) {
        let d = select(b, 1e-5, abs(b) < 1e-5);
        return a - d * floor(a / d);
    }
    if (op == 13.0) { return select(0.0, 1.0, a >= b); }
    if (op == 14.0) {
        let h = max(abs(k) * 0.5, 1e-6);
        let t = clamp((a - b + h) / (2.0 * h), 0.0, 1.0);
        return t * t * (3.0 - 2.0 * t);
    }
    if (op == 15.0) { return sign(a); }
    if (op == 16.0) { return 1.0 - a; }
    let kk = max(k, 1e-6);
    if (op == 17.0) {
        let h = max(kk - abs(a - b), 0.0) / kk;
        return min(a, b) - h * h * kk * 0.25;
    }
    let h = max(kk - abs(a - b), 0.0) / kk;
    return max(a, b) + h * h * kk * 0.25;
}
"#;

/// Compile a noise sub-graph into WGSL functions.
///
/// Returns the name of the entry point — the function for the sub-graph's
/// output node — with every function it depends on inserted into `fns`
/// (a BTreeMap keyed by name, emitted in dependency order because a
/// definition is written only after the ones it calls).
///
/// `None` means there is nothing to draw: no output node, or a cycle. WGSL
/// cannot express recursion, so a cycle has to be refused HERE rather than
/// handed to naga as a shader that will not compile.
pub fn compile(
    owner: NodeId,
    g: &FieldGraph,
    base: usize,
    // WGSL expression for the graph's animation phase: the owning node's
    // speed times the tick. Passed in rather than read from a known slot, so
    // this module needs to know nothing about the Noise node's own layout.
    phase: &str,
    fns: &mut Vec<(String, String)>,
) -> Option<String> {
    compile_in(owner, g, base, phase, None, fns)
}

/// [`compile`], with the space the field lives in: `None` is the flat
/// picture (`p: vec2f`); `Some(scale)`, a WGSL expression for the owner's
/// scale, is the sphere (`p: vec3f`, see [`sphere`]). Every function of one
/// graph takes the same kind of point.
pub fn compile_in(
    owner: NodeId,
    g: &FieldGraph,
    base: usize,
    phase: &str,
    sphere: Option<&str>,
    fns: &mut Vec<(String, String)>,
) -> Option<String> {
    let space = match sphere {
        Some(s) => Space::Sphere(s),
        None => Space::Flat,
    };
    compile_space(owner, g, base, phase, space, fns)
}

/// The space a graph's functions take their point in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space<'a> {
    /// The flat picture, `p: vec2f`.
    Flat,
    /// A latlong's sphere, `p: vec3f`; the WGSL expression is the owner's
    /// scale (what a drawn node unwraps the point with).
    Sphere(&'a str),
    /// A position pass, `p: vec3f`: the generators are 3D, a drawn node
    /// reads the point's x and y, a curl turns in the xy plane.
    Volume,
}

impl Space<'_> {
    pub fn is_3d(self) -> bool {
        !matches!(self, Space::Flat)
    }
}

/// [`compile_in`] in any [`Space`].
pub fn compile_space(
    owner: NodeId,
    g: &FieldGraph,
    base: usize,
    phase: &str,
    space: Space,
    fns: &mut Vec<(String, String)>,
) -> Option<String> {
    let out = g.output()?;
    let (map, _) = slot_map(g);
    let mut done: BTreeMap<NodeId, String> = BTreeMap::new();
    let mut stack = Vec::new();
    if space.is_3d() {
        fns.push(("nzs_helpers".into(), sphere::SPHERE_WGSL.replace("__FBM_MAX__", &FBM_MAX_OCTAVES.to_string())));
    }
    emit(owner, g, base, phase, space, out, &map, fns, &mut done, &mut stack)
}

#[allow(clippy::too_many_arguments)]
fn emit(
    owner: NodeId,
    g: &FieldGraph,
    base: usize,
    phase: &str,
    space: Space,
    node: NodeId,
    map: &BTreeMap<NodeId, usize>,
    fns: &mut Vec<(String, String)>,
    done: &mut BTreeMap<NodeId, String>,
    stack: &mut Vec<NodeId>,
) -> Option<String> {
    if let Some(name) = done.get(&node) {
        return Some(name.clone());
    }
    if stack.contains(&node) {
        return None; // a cycle: no recursion in WGSL, so refuse it
    }
    let Some(f) = g.nodes.get(&node) else { return None };
    let off = *map.get(&node)?;
    let b = base + off;
    stack.push(node);

    // Resolve every input first: a driver's function must be DEFINED before
    // the function that calls it, which is what pushing them into `fns`
    // ahead of this one guarantees.
    let ins = f.inputs();
    let mut driver: Vec<Option<String>> = Vec::with_capacity(ins.len());
    for (i, _) in ins.iter().enumerate() {
        driver.push(match g.input_of(node, i) {
            Some(src) => Some(emit(owner, g, base, phase, space, src, map, fns, done, stack)?),
            None => None,
        });
    }
    stack.pop();

    // A literal reads the uniform lane its socket overrides.
    let lit = |slot: usize| format!("P.v[{}u].{}", b + slot / 4, "xyzw".as_bytes()[slot % 4] as char);
    // The value of input `i` at coordinate `q`: the driver's call, or the
    // literal the socket stands for. Input 0 of a transforming node is the
    // FIELD it transforms, not a number — unwired, it is silence.
    let src_port = f.has_source();
    let arg = |i: usize, q: &str| -> String {
        match (&driver[i], ins.get(i)) {
            (Some(name), _) => format!("{name}({q}, sd, m)"),
            (None, _) if src_port && i == 0 => "0.0".into(),
            (None, Some(inp)) => lit(inp.slot),
            (None, None) => "0.0".into(),
        }
    };

    let name = format!("nz{owner}_{node}");
    let mut body = String::new();
    let vec = if space.is_3d() { "vec3f" } else { "vec2f" };
    let sphere = space.is_3d().then_some(());
    writeln!(body, "fn {name}(p: {vec}, sd: f32, m: f32) -> f32 {{").unwrap();
    if g.disabled.contains(&node) {
        let v = match f.bypass() {
            Bypass::Input => arg(0, "p"),
            Bypass::Zero => "0.0".into(),
            Bypass::One => "1.0".into(),
        };
        writeln!(body, "    return {v};\n}}").unwrap();
        fns.push((name.clone(), body));
        done.insert(node, name.clone());
        return Some(name);
    }
    // What is DRAWN on the picture (a Coord, a Shape, a Roto) stays on the
    // picture: the flat point this sphere point unwraps to.
    let drawn = matches!(f, FieldNode::Coord { .. } | FieldNode::Shape { .. } | FieldNode::Spline { .. });
    let flat = match space {
        Space::Sphere(scale) if drawn => {
            writeln!(body, "    let pf = nzs_flat(p, {scale});").unwrap();
            "pf"
        }
        Space::Volume if drawn => "p.xy",
        _ => "p",
    };
    // The point a generator samples at: the pixel's, or the x / y its
    // coordinate sockets are wired to (read at the pixel's point).
    let coord_in = |body: &mut String, xi: usize, yi: usize| -> &'static str {
        if driver[xi].is_none() && driver[yi].is_none() {
            return "p";
        }
        let x = driver[xi].as_ref().map_or("p.x".to_string(), |n| format!("{n}(p, sd, m)"));
        let y = driver[yi].as_ref().map_or("p.y".to_string(), |n| format!("{n}(p, sd, m)"));
        let z = if space.is_3d() { ", p.z" } else { "" };
        writeln!(body, "    let pc = {vec}({x}, {y}{z});").unwrap();
        "pc"
    };
    match f {
        FieldNode::Coord { .. } => {
            writeln!(body, "    let s = max({}, 1e-6);", lit(0)).unwrap();
            writeln!(body, "    let k = {};", lit(1)).unwrap();
            writeln!(body, "    let c = {flat} - vec2f(0.5);").unwrap();
            writeln!(body, "    if (k == 1.0) {{ return {flat}.y * s; }}").unwrap();
            writeln!(body, "    if (k == 2.0) {{ return length(c) * s; }}").unwrap();
            writeln!(
                body,
                "    if (k == 3.0) {{ return atan2(c.y, c.x) / 3.14159265 * s; }}"
            )
            .unwrap();
            writeln!(body, "    return {flat}.x * s;").unwrap();
        }
        FieldNode::Const { .. } | FieldNode::Input { .. } => {
            writeln!(body, "    return {};", lit(0)).unwrap();
        }
        FieldNode::Fbm { .. } => {
            writeln!(body, "    let su = {};", arg(7, "p")).unwrap();
            writeln!(body, "    let sx = max(abs({} * su), 1e-5);", arg(0, "p")).unwrap();
            writeln!(body, "    let sy = max(abs({} * su), 1e-5);", arg(1, "p")).unwrap();
            writeln!(body, "    let ox = {};", arg(2, "p")).unwrap();
            writeln!(body, "    let oy = {};", arg(3, "p")).unwrap();
            writeln!(body, "    let lac = {};", arg(4, "p")).unwrap();
            writeln!(body, "    let gn = {};", arg(5, "p")).unwrap();
            writeln!(body, "    let sdv = {} + sd;", arg(6, "p")).unwrap();
            let p = coord_in(&mut body, 8, 9);
            if sphere.is_some() {
                // All three axes are the surface's, so the evolution is a
                // FOURTH. Scale x sizes the features round the axis, scale
                // y along it.
                writeln!(
                    body,
                    "    return nzs_fbm(vec3f(({p}.x + ox) / sx, ({p}.y + oy) / sy, {p}.z / sx), ({phase}) * P.v[{}u].y, u32(P.v[{}u].w), lac, gn, u32(max(sdv, 0.0)), P.v[{}u].x);",
                    b + 2,
                    b + 1,
                    b + 2
                )
                .unwrap();
            } else {
                // The z axis IS the evolution: the same third dimension the
                // image-side fBm calls `evolve`.
                writeln!(
                    body,
                    "    let q = vec3f(({p}.x + ox) / sx, ({p}.y + oy) / sy, ({phase}) * P.v[{}u].y);",
                    b + 2
                )
                .unwrap();
                writeln!(
                    body,
                    "    return fbm_core(q, u32(P.v[{}u].w), lac, gn, u32(max(sdv, 0.0)), P.v[{}u].x);",
                    b + 1,
                    b + 2
                )
                .unwrap();
            }
        }
        FieldNode::Voronoi { .. } => {
            writeln!(body, "    let sx = max(abs({}), 1e-5);", arg(0, "p")).unwrap();
            writeln!(body, "    let sy = max(abs({}), 1e-5);", arg(1, "p")).unwrap();
            writeln!(body, "    let jit = {};", arg(2, "p")).unwrap();
            writeln!(body, "    let sdv = {} + sd;", arg(3, "p")).unwrap();
            let pc = coord_in(&mut body, 4, 5);
            let (f, q) = if sphere.is_some() {
                ("nzs_voronoi", format!("vec3f({pc}.x / sx, {pc}.y / sy, {pc}.z / sx)"))
            } else {
                ("nzf_voronoi", format!("vec2f({pc}.x / sx, {pc}.y / sy)"))
            };
            writeln!(
                body,
                "    return {f}({q}, jit, u32(max(sdv, 0.0)), P.v[{}u].x, ({phase}) * P.v[{}u].y);",
                b + 1,
                b + 1
            )
            .unwrap();
        }
        FieldNode::Math { .. } => {
            writeln!(
                body,
                "    return nzf_math({}, {}, {}, {});",
                arg(0, "p"),
                arg(1, "p"),
                arg(2, "p"),
                lit(2)
            )
            .unwrap();
        }
        FieldNode::Mix { .. } => {
            writeln!(
                body,
                "    return mix({}, {}, clamp({}, 0.0, 1.0));",
                arg(0, "p"),
                arg(1, "p"),
                arg(2, "p")
            )
            .unwrap();
        }
        FieldNode::Remap { clamp, .. } => {
            writeln!(body, "    let x = {};", arg(0, "p")).unwrap();
            writeln!(body, "    let a = {};", lit(0)).unwrap();
            writeln!(body, "    let bb = {};", lit(1)).unwrap();
            writeln!(body, "    let c = {};", lit(2)).unwrap();
            writeln!(body, "    let d = {};", lit(3)).unwrap();
            writeln!(body, "    let t = (x - a) / select(bb - a, 1e-5, abs(bb - a) < 1e-5);")
                .unwrap();
            if *clamp {
                writeln!(body, "    return mix(c, d, clamp(t, 0.0, 1.0));").unwrap();
            } else {
                writeln!(body, "    return mix(c, d, t);").unwrap();
            }
        }
        FieldNode::Warp { mode, .. } => {
            // The drivers are read at the ORIGINAL coordinate; only the
            // source is moved. Reading them at the warped coordinate would
            // be a feedback loop with no fixed point.
            writeln!(body, "    let amt = {};", arg(WARP_AMOUNT, "p")).unwrap();
            match mode {
                WarpMode::Offset => {
                    writeln!(body, "    let dx = {};", arg(1, "p")).unwrap();
                    writeln!(body, "    let dy = {};", arg(WARP_Y, "p")).unwrap();
                    if sphere.is_some() {
                        // Two drivers cannot push in three dimensions: the
                        // third is the first at a moved seed.
                        let dz = match &driver[1] {
                            Some(n) => format!("{n}(p, sd + {:.1}, m)", sphere::DZ_SEED),
                            None => "dx".into(),
                        };
                        writeln!(body, "    let q = p + vec3f(dx, dy, {dz}) * amt;").unwrap();
                    } else {
                        writeln!(body, "    let q = p + vec2f(dx, dy) * amt;").unwrap();
                    }
                }
                WarpMode::Curl => {
                    // Curl of a scalar potential: (dF/dy, -dF/dx), which is
                    // divergence-free, so the domain swirls instead of
                    // pooling. Central differences, one texel-ish apart.
                    let pot = |q: &str| match &driver[1] {
                        Some(n) => format!("{n}({q}, sd, m)"),
                        None => lit(ins[1].slot),
                    };
                    writeln!(body, "    let e = 1.0 / 512.0;").unwrap();
                    if sphere.is_some() {
                        // The surface curl: the gradient turned a quarter
                        // round the normal — no axis in it, so no pole.
                        for (i, ax) in ["e, 0.0, 0.0", "0.0, e, 0.0", "0.0, 0.0, e"].iter().enumerate() {
                            let hi = pot(&format!("p + vec3f({ax})"));
                            let lo = pot(&format!("p - vec3f({ax})"));
                            writeln!(body, "    let g{i} = ({hi} - {lo}) / (2.0 * e);").unwrap();
                        }
                        if space == Space::Volume {
                            // A position pass has no surface: turn in xy.
                            writeln!(body, "    let q = p + vec3f(g1, -g0, 0.0) * amt;").unwrap();
                        } else {
                            writeln!(
                                body,
                                "    let q = p + cross(vec3f(g0, g1, g2), nzs_dir(p)) * amt;"
                            )
                            .unwrap();
                        }
                    } else {
                        writeln!(body, "    let px1 = {};", pot("p + vec2f(e, 0.0)")).unwrap();
                        writeln!(body, "    let px0 = {};", pot("p - vec2f(e, 0.0)")).unwrap();
                        writeln!(body, "    let py1 = {};", pot("p + vec2f(0.0, e)")).unwrap();
                        writeln!(body, "    let py0 = {};", pot("p - vec2f(0.0, e)")).unwrap();
                        writeln!(
                            body,
                            "    let q = p + vec2f((py1 - py0), -(px1 - px0)) / (2.0 * e) * amt;"
                        )
                        .unwrap();
                    }
                }
            }
            match &driver[0] {
                Some(src) => writeln!(body, "    return {src}(q, sd, m);").unwrap(),
                None => writeln!(body, "    return 0.0;").unwrap(),
            }
        }
        FieldNode::Xform { mode, .. } => {
            let b2 = if mode.params().len() > 1 { arg(4, "p") } else { "0.0".into() };
            let q = format!(
                "nzf_xform({}, vec2f({}, {}), {}, {b2}, {})",
                if sphere.is_some() { "p.xy" } else { "p" },
                arg(1, "p"),
                arg(2, "p"),
                arg(3, "p"),
                lit(4)
            );
            // In 3D it turns the point's x and y and keeps its z.
            let q = if sphere.is_some() { format!("vec3f({q}, p.z)") } else { q };
            match &driver[0] {
                Some(src) => writeln!(body, "    return {src}({q}, sd, m);").unwrap(),
                None => writeln!(body, "    return 0.0;").unwrap(),
            }
        }
        FieldNode::Seed { .. } => {
            writeln!(body, "    let sh = {};", arg(1, "p")).unwrap();
            match &driver[0] {
                Some(src) => writeln!(body, "    return {src}(p, sd + sh, m);").unwrap(),
                None => writeln!(body, "    return 0.0;").unwrap(),
            }
        }
        FieldNode::MaskIn => {
            writeln!(body, "    return m;").unwrap();
        }
        FieldNode::Spline { .. } => {
            writeln!(
                body,
                "    return nzf_spline({flat}, {b}u, vec2f({}, {}), {});",
                arg(0, "p"),
                arg(1, "p"),
                arg(2, "p")
            )
            .unwrap();
        }
        FieldNode::Shape { .. } => {
            writeln!(
                body,
                "    return nzf_shape({flat}, vec2f({}, {}), vec2f({}, {}), {}, {});",
                arg(0, "p"),
                arg(1, "p"),
                arg(2, "p"),
                arg(3, "p"),
                arg(4, "p"),
                lit(5)
            )
            .unwrap();
        }
        FieldNode::Output => match &driver[0] {
            Some(src) => writeln!(body, "    return {src}(p, sd, m);").unwrap(),
            None => writeln!(body, "    return 0.0;").unwrap(),
        },
        FieldNode::Gradient { axis, .. } => {
            writeln!(body, "    let e = max({}, 1e-4);", lit(0)).unwrap();
            let d = match (axis, sphere.is_some()) {
                (Axis::X, false) => "vec2f(e, 0.0)",
                (Axis::Y, false) => "vec2f(0.0, e)",
                (Axis::X, true) => "vec3f(e, 0.0, 0.0)",
                (Axis::Y, true) => "vec3f(0.0, e, 0.0)",
            };
            match &driver[0] {
                Some(src) => {
                    writeln!(body, "    let a = {src}(p + {d}, sd, m);").unwrap();
                    writeln!(body, "    let b = {src}(p - {d}, sd, m);").unwrap();
                    writeln!(body, "    return (a - b) / (2.0 * e);").unwrap();
                }
                None => writeln!(body, "    return 0.0;").unwrap(),
            }
        }
    }
    writeln!(body, "}}").unwrap();
    fns.push((name.clone(), body));
    done.insert(node, name.clone());
    Some(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn g_with(
        nodes: Vec<(NodeId, FieldNode)>,
        edges: Vec<((NodeId, usize), NodeId)>,
    ) -> FieldGraph {
        let mut g = FieldGraph::default();
        for (id, f) in nodes {
            g.nodes.insert(id, f);
        }
        for (k, v) in edges {
            g.edges.insert(k, v);
        }
        g
    }

    #[test]
    fn a_driven_param_calls_its_driver_instead_of_reading_the_literal() {
        let g = g_with(
            vec![(1, FieldNode::Const { value: 3.0, name: String::new() }), (2, FieldNode::default())],
            // Const drives fBm's scale x (input 0).
            vec![((2, 0), 1)],
        );
        let mut fns = Vec::new();
        let entry = compile(9, &g, 0, "0.0", &mut fns).expect("compiles");
        assert_eq!(entry, "nz9_2");
        let src: String = fns.iter().map(|(_, b)| b.clone()).collect();
        assert!(src.contains("let sx = max(abs(nz9_1(p, sd, m) * su)"), "scale should CALL the driver:\n{src}");
        // The undriven ones still read their own uniform lanes.
        assert!(src.contains("let gn = P.v["), "an unwired socket reads its literal:\n{src}");
    }

    #[test]
    fn a_driver_is_defined_before_the_node_that_calls_it() {
        let g = g_with(
            vec![(5, FieldNode::Const { value: 1.0, name: String::new() }), (2, FieldNode::default())],
            vec![((2, 0), 5)],
        );
        let mut fns = Vec::new();
        compile(0, &g, 0, "0.0", &mut fns).unwrap();
        let names: Vec<&str> = fns.iter().map(|(n, _)| n.as_str()).collect();
        // WGSL wants the callee declared first, and the ids are deliberately
        // out of order so a sort would get this wrong.
        assert_eq!(names, vec!["nz0_5", "nz0_2"]);
    }

    #[test]
    fn a_node_used_twice_is_emitted_once() {
        // One noise driving both scale x and scale y.
        let g = g_with(
            vec![(1, FieldNode::default()), (2, FieldNode::default())],
            vec![((2, 0), 1), ((2, 1), 1)],
        );
        let mut fns = Vec::new();
        compile(0, &g, 0, "0.0", &mut fns).unwrap();
        assert_eq!(fns.len(), 2, "the shared driver should be one function");
        let src: String = fns.iter().map(|(_, b)| b.clone()).collect();
        assert_eq!(src.matches("nz0_1(p, sd, m)").count(), 2, "called at both sockets");
    }

    /// WGSL has no recursion, so a cycle cannot be compiled — it has to be
    /// refused here rather than handed to naga.
    #[test]
    fn a_cycle_is_refused() {
        let g = g_with(
            vec![(1, FieldNode::default()), (2, FieldNode::default())],
            vec![((2, 0), 1), ((1, 0), 2)],
        );
        let mut fns = Vec::new();
        assert!(compile(0, &g, 0, "0.0", &mut fns).is_none());
    }

    #[test]
    fn the_slot_map_gives_every_node_its_own_block() {
        let g = g_with(
            vec![
                (1, FieldNode::Const { value: 0.0, name: String::new() }),
                (2, FieldNode::default()),
                (3, FieldNode::Const { value: 0.0, name: String::new() }),
            ],
            vec![],
        );
        let (map, total) = slot_map(&g);
        assert_eq!(map[&1], 0);
        assert_eq!(map[&2], 1, "Const takes one vec4");
        assert_eq!(map[&3], 4, "fBm takes three: seven drivable params, octaves, mode");
        assert_eq!(total, 5);
    }

    /// A disabled node is bypassed, on the CPU and in the code: a Remap hands
    /// its input on, a Mix its first, a generator goes silent.
    #[test]
    fn a_disabled_node_is_bypassed() {
        let remap = FieldNode::Remap { in_lo: 0.0, in_hi: 1.0, out_lo: 10.0, out_hi: 20.0, clamp: true };
        let mut g = g_with(
            vec![
                (1, FieldNode::Const { value: 0.5, name: String::new() }),
                (2, remap),
                (3, FieldNode::Mix { a: 7.0, b: 9.0, t: 1.0 }),
                (4, FieldNode::Output),
            ],
            vec![((2, 0), 1), ((3, 1), 2), ((4, 0), 2)],
        );
        let both = |g: &FieldGraph| {
            let flat = eval_cpu(g, [0.3, 0.2], 0.0, 0.0, 1.0);
            let ball = sphere::eval_cpu(g, [0.1, 0.2, 0.3], 1.0, 0.0, 0.0, 1.0);
            assert_eq!(flat, ball);
            flat
        };
        assert_eq!(both(&g), 15.0);
        let on = topo_tag(&g);
        g.disabled.insert(2);
        assert_eq!(both(&g), 0.5, "the Remap hands its field on");
        assert_ne!(on, topo_tag(&g), "a bypass is compiled in");
        let mut fns = Vec::new();
        compile(9, &g, 0, "0.0", &mut fns).unwrap();
        let body = &fns.iter().find(|(n, _)| n == "nz9_2").unwrap().1;
        assert!(body.contains("return nz9_1(p, sd, m);"), "{body}");
        g.disabled.insert(1);
        assert_eq!(both(&g), 0.0, "a generator goes silent");
        g.edges.insert((4, 0), 3);
        g.disabled.insert(3);
        assert_eq!(both(&g), 7.0, "an unwired Mix hands on its own a");
    }

    #[test]
    fn rewiring_changes_the_tag_but_turning_a_knob_does_not() {
        let a = g_with(
            vec![(1, FieldNode::Const { value: 1.0, name: String::new() }), (2, FieldNode::default())],
            vec![((2, 0), 1)],
        );
        let mut b = a.clone();
        // A param edit: same shape, different number.
        if let Some(FieldNode::Const { value, .. }) = b.nodes.get_mut(&1) {
            *value = 99.0;
        }
        assert_eq!(topo_tag(&a), topo_tag(&b), "a knob must not recompile");
        let mut c = a.clone();
        c.edges.remove(&(2, 0));
        assert_ne!(topo_tag(&a), topo_tag(&c), "rewiring must recompile");
    }
}

// ---------------------------------------------------------------------------
// CPU evaluation
// ---------------------------------------------------------------------------
//
// The same field, evaluated on the CPU. This is not a convenience: the
// expression/patch system resolves a linked value ONCE per tick on the CPU,
// so a noise graph can only drive an ordinary parameter if it can be asked
// for a number here. Every function below mirrors its WGSL counterpart line
// for line — same hash, same fade, same per-mode normalisation — and
// `cpu_matches_the_gpu` in `engine/tests/field.rs` holds the two to each
// other so this cannot drift into a second, subtly different noise.

fn hash_u32(x: u32) -> u32 {
    let mut h = x;
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^= h >> 16;
    h
}

fn grad3(c: [f32; 3], seed: u32) -> [f32; 3] {
    let ix = (c[0] as i32) as u32;
    let iy = (c[1] as i32) as u32;
    let iz = (c[2] as i32) as u32;
    let mut h = hash_u32(ix ^ hash_u32(iy ^ hash_u32(iz ^ seed)));
    let a = (h & 0xffff) as f32 / 65535.0 * std::f32::consts::TAU;
    h = hash_u32(h);
    let z = (h & 0xffff) as f32 / 65535.0 * 2.0 - 1.0;
    let r = (1.0f32 - z * z).max(0.0).sqrt();
    [a.cos() * r, a.sin() * r, z]
}

/// Gradient (Perlin) noise with the quintic fade, roughly -1..1.
fn noise3(p: [f32; 3], seed: u32) -> f32 {
    let i = [p[0].floor(), p[1].floor(), p[2].floor()];
    let f = [p[0] - i[0], p[1] - i[1], p[2] - i[2]];
    let fade = |t: f32| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let u = [fade(f[0]), fade(f[1]), fade(f[2])];
    let mut acc = 0.0;
    for k in 0..8u32 {
        let c = [(k & 1) as f32, ((k >> 1) & 1) as f32, ((k >> 2) & 1) as f32];
        let g = grad3([i[0] + c[0], i[1] + c[1], i[2] + c[2]], seed);
        let d = [f[0] - c[0], f[1] - c[1], f[2] - c[2]];
        let w = [
            (1.0 - u[0]) * (1.0 - c[0]) + u[0] * c[0],
            (1.0 - u[1]) * (1.0 - c[1]) + u[1] * c[1],
            (1.0 - u[2]) * (1.0 - c[2]) + u[2] * c[2],
        ];
        acc += (g[0] * d[0] + g[1] * d[1] + g[2] * d[2]) * w[0] * w[1] * w[2];
    }
    acc * 1.6
}

/// The octave sum — `fbm_core` in the shader.
fn fbm_cpu(p: [f32; 3], oct: u32, lacunarity: f32, gain: f32, seed: u32, mode: f32) -> f32 {
    fbm_sum(oct, lacunarity, gain, seed, mode, |freq, seed| {
        noise3([p[0] * freq, p[1] * freq, p[2] * freq], seed)
    })
}

/// The sum itself, over whatever noise `at(frequency, seed)` answers.
fn fbm_sum(
    oct: u32,
    lacunarity: f32,
    gain: f32,
    seed: u32,
    mode: f32,
    at: impl Fn(f32, u32) -> f32,
) -> f32 {
    let oct = oct.clamp(1, FBM_MAX_OCTAVES);
    let (mut amp, mut freq) = (1.0f32, 1.0f32);
    let (mut sum, mut norm, mut norm2) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..oct {
        let n = at(freq, seed.wrapping_add(i * 8191));
        if mode == 1.0 {
            sum += n.abs() * amp;
        } else if mode == 2.0 {
            let r = 1.0 - n.abs();
            sum += r * r * amp;
        } else {
            sum += n * amp;
        }
        norm += amp;
        norm2 += amp * amp;
        amp *= gain;
        freq *= lacunarity;
    }
    if mode == 0.0 {
        let x = sum / norm2.sqrt().max(1e-6);
        return fbm_knee(0.5 + 0.5 * x * 1.3);
    }
    let t = sum / norm.max(1e-6);
    if mode == 1.0 {
        return fbm_knee(t * 2.0);
    }
    fbm_knee((t - 0.25) * 1.42)
}

/// `fbm_knee` in the shader: identity across 0.15..0.85, a rational roll-off
/// toward 0 and 1 beyond — C1, strictly increasing, never flat. A clamp
/// here left plateaus with no gradient, and a curl warp driven by one
/// stopped dead inside a sharp-edged patch.
pub fn fbm_knee(x: f32) -> f32 {
    let k = 0.15f32;
    if x > 1.0 - k {
        return 1.0 - k * k / (x - 1.0 + 2.0 * k);
    }
    if x < k {
        return k * k / (2.0 * k - x);
    }
    x
}

fn cell_point(c: [f32; 2], jit: f32, seed: u32, t: f32) -> [f32; 2] {
    let h = hash_u32((c[0] as i32) as u32 ^ hash_u32((c[1] as i32) as u32 ^ seed));
    let rx = (h & 0xffff) as f32 / 65535.0;
    let ry = ((h >> 16) & 0xffff) as f32 / 65535.0;
    let j = jit.clamp(0.0, 1.0);
    let (mut ox, mut oy) = ((rx - 0.5) * j, (ry - 0.5) * j);
    if t != 0.0 {
        let (sn, cs) = (t.sin(), t.cos());
        let r = (cs * ox - sn * oy, sn * ox + cs * oy);
        ox = r.0;
        oy = r.1;
    }
    [c[0] + 0.5 + ox, c[1] + 0.5 + oy]
}

fn voronoi_cpu(p: [f32; 2], jit: f32, seed: u32, mode: f32, t: f32) -> f32 {
    let base = [p[0].floor(), p[1].floor()];
    let (mut f1, mut f2) = (1e9f32, 1e9f32);
    let mut best = [0.0f32, 0.0];
    for j in -1..=1 {
        for i in -1..=1 {
            let c = [base[0] + i as f32, base[1] + j as f32];
            let q = cell_point(c, jit, seed, t);
            let d = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt();
            if d < f1 {
                f2 = f1;
                f1 = d;
                best = c;
            } else if d < f2 {
                f2 = d;
            }
        }
    }
    if mode == 1.0 {
        return f2.clamp(0.0, 1.0);
    }
    if mode == 2.0 {
        return (f2 - f1).clamp(0.0, 1.0);
    }
    if mode == 3.0 {
        let h = hash_u32(
            (best[0] as i32) as u32
                ^ hash_u32((best[1] as i32) as u32 ^ seed.wrapping_add(7919)),
        );
        return (h & 0x00ff_ffff) as f32 / 16777215.0;
    }
    f1.clamp(0.0, 1.0)
}

/// [`math_k_cpu`] with the default smooth width (a 2dini Math has no `k`).
pub(crate) fn math_cpu(a: f32, b: f32, op: MathOp) -> f32 {
    math_k_cpu(a, b, 0.1, op)
}

/// `nzf_math` in the shader.
pub(crate) fn math_k_cpu(a: f32, b: f32, k: f32, op: MathOp) -> f32 {
    match op {
        MathOp::Add => a + b,
        MathOp::Sub => a - b,
        MathOp::Mul => a * b,
        MathOp::Div => a / if b.abs() < 1e-5 { 1e-5 } else { b },
        MathOp::Min => a.min(b),
        MathOp::Max => a.max(b),
        MathOp::Pow => {
            let m = a.abs().powf(b);
            if a < 0.0 { -m } else { m }
        }
        MathOp::Sin => a.sin(),
        MathOp::Cos => a.cos(),
        MathOp::Abs => a.abs(),
        MathOp::Fract => a - a.floor(),
        MathOp::Floor => a.floor(),
        MathOp::Mod => {
            let d = if b.abs() < 1e-5 { 1e-5 } else { b };
            a - d * (a / d).floor()
        }
        MathOp::Step => {
            if a >= b { 1.0 } else { 0.0 }
        }
        MathOp::Smoothstep => {
            let h = (k.abs() * 0.5).max(1e-6);
            let t = ((a - b + h) / (2.0 * h)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        }
        // WGSL's sign: 0 at 0 (Rust's signum is 1 there).
        MathOp::Sign => {
            if a > 0.0 {
                1.0
            } else if a < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        MathOp::OneMinus => 1.0 - a,
        MathOp::SmoothMin | MathOp::SmoothMax => {
            let kk = k.max(1e-6);
            let h = (kk - (a - b).abs()).max(0.0) / kk;
            if op == MathOp::SmoothMin {
                a.min(b) - h * h * kk * 0.25
            } else {
                a.max(b) + h * h * kk * 0.25
            }
        }
    }
}

/// The value of the graph's output at `p`, with `seed` handed to the top.
///
/// `p` is in the same normalized field space the shader uses: 0..1 across
/// the width. Returns 0 for an empty graph or a cycle, exactly as the
/// compiled version renders black for one.
pub fn eval_cpu(g: &FieldGraph, p: [f32; 2], seed: f32, phase: f32, mask: f32) -> f32 {
    match g.output() {
        Some(out) => eval_node(g, out, p, seed, phase, mask, 0),
        None => 0.0,
    }
}

fn eval_node(
    g: &FieldGraph,
    node: NodeId,
    p: [f32; 2],
    sd: f32,
    phase: f32,
    mask: f32,
    depth: u32,
) -> f32 {
    // The shader refuses a cycle at compile time; here the guard is depth,
    // which also bounds the cost of a legitimately deep graph.
    if depth > 64 {
        return 0.0;
    }
    let Some(f) = g.nodes.get(&node) else { return 0.0 };
    if g.disabled.contains(&node) {
        return match f.bypass() {
            Bypass::Input => g
                .input_of(node, 0)
                .map(|src| eval_node(g, src, p, sd, phase, mask, depth + 1))
                .unwrap_or_else(|| f.unwired(0)),
            Bypass::Zero => 0.0,
            Bypass::One => 1.0,
        };
    }
    eval_one(f, p, sd, phase, mask, &mut |i, q, s| {
        g.input_of(node, i).map(|src| eval_node(g, src, q, s, phase, mask, depth + 1))
    })
}

/// ONE field node at `p`, with its inputs supplied by the caller:
/// `input(socket, at, seed)` is the wired source evaluated at that point
/// and seed, or None when the socket is unwired (its literal is read).
///
/// This is the whole of a field node's CPU meaning, with the graph walk
/// left outside — so a noise graph and a 2dini graph, which hold the same
/// nodes in different graphs, evaluate them with the same arithmetic and
/// cannot drift apart. The coordinate and seed flow UPSTREAM through
/// `input` exactly as in the shader: a Warp asks its source at the warped
/// point, a Seed at the shifted seed.
pub fn eval_one(
    f: &FieldNode,
    p: [f32; 2],
    sd: f32,
    phase: f32,
    mask: f32,
    input: &mut dyn FnMut(usize, [f32; 2], f32) -> Option<f32>,
) -> f32 {
    let src_port = f.has_source();
    // Input `i` at coordinate `q`: its driver, or the literal it overrides.
    macro_rules! arg {
        ($i:expr, $q:expr, $lit:expr) => {
            match input($i, $q, sd) {
                Some(v) => v,
                None if src_port && $i == 0 => 0.0,
                None => $lit,
            }
        };
    }
    match *f {
        FieldNode::Coord { kind, scale } => {
            let c = [p[0] - 0.5, p[1] - 0.5];
            match kind {
                CoordKind::X => p[0] * scale,
                CoordKind::Y => p[1] * scale,
                CoordKind::Radius => (c[0] * c[0] + c[1] * c[1]).sqrt() * scale,
                CoordKind::Angle => c[1].atan2(c[0]) / std::f32::consts::PI * scale,
            }
        }
        FieldNode::Const { value, .. } | FieldNode::Input { value, .. } => value,
        FieldNode::Fbm { mode, scale, offset, lacunarity, gain, seed, octaves, speed, uniform } => {
            let pc = [input(8, p, sd).unwrap_or(p[0]), input(9, p, sd).unwrap_or(p[1])];
            let su = arg!(7, p, uniform);
            let sx = (arg!(0, p, scale[0]) * su).abs().max(1e-5);
            let sy = (arg!(1, p, scale[1]) * su).abs().max(1e-5);
            let ox = arg!(2, p, offset[0]);
            let oy = arg!(3, p, offset[1]);
            let lac = arg!(4, p, lacunarity);
            let gn = arg!(5, p, gain);
            let sdv = arg!(6, p, seed) + sd;
            fbm_cpu(
                [(pc[0] + ox) / sx, (pc[1] + oy) / sy, phase * speed],
                octaves,
                lac,
                gn,
                sdv.max(0.0) as u32,
                mode.code(),
            )
        }
        FieldNode::Voronoi { mode, scale, jitter, seed, speed } => {
            let pc = [input(4, p, sd).unwrap_or(p[0]), input(5, p, sd).unwrap_or(p[1])];
            let sx = arg!(0, p, scale[0]).abs().max(1e-5);
            let sy = arg!(1, p, scale[1]).abs().max(1e-5);
            let jit = arg!(2, p, jitter);
            let sdv = arg!(3, p, seed) + sd;
            voronoi_cpu(
                [pc[0] / sx, pc[1] / sy],
                jit,
                sdv.max(0.0) as u32,
                mode.code(),
                phase * speed,
            )
        }
        FieldNode::Math { op, a, b, k } => math_k_cpu(arg!(0, p, a), arg!(1, p, b), arg!(2, p, k), op),
        FieldNode::Mix { a, b, t } => {
            let (x, y, k) = (arg!(0, p, a), arg!(1, p, b), arg!(2, p, t).clamp(0.0, 1.0));
            x + (y - x) * k
        }
        FieldNode::Remap { in_lo, in_hi, out_lo, out_hi, clamp } => {
            let x = arg!(0, p, in_lo);
            let d = in_hi - in_lo;
            let mut t = (x - in_lo) / if d.abs() < 1e-5 { 1e-5 } else { d };
            if clamp {
                t = t.clamp(0.0, 1.0);
            }
            out_lo + (out_hi - out_lo) * t
        }
        FieldNode::Warp { mode, amount } => {
            let amt = arg!(WARP_AMOUNT, p, amount);
            let q = match mode {
                WarpMode::Offset => {
                    [p[0] + arg!(1, p, 0.0) * amt, p[1] + arg!(WARP_Y, p, 0.0) * amt]
                }
                WarpMode::Curl => {
                    let e = 1.0 / 512.0;
                    let mut pot = |q: [f32; 2]| input(1, q, sd).unwrap_or(0.0);
                    let px1 = pot([p[0] + e, p[1]]);
                    let px0 = pot([p[0] - e, p[1]]);
                    let py1 = pot([p[0], p[1] + e]);
                    let py0 = pot([p[0], p[1] - e]);
                    [
                        p[0] + (py1 - py0) / (2.0 * e) * amt,
                        p[1] - (px1 - px0) / (2.0 * e) * amt,
                    ]
                }
            };
            input(0, q, sd).unwrap_or(0.0)
        }
        FieldNode::Seed { shift } => {
            let sh = arg!(1, p, shift);
            input(0, p, sd + sh).unwrap_or(0.0)
        }
        FieldNode::Xform { mode, .. } => {
            let c = [arg!(1, p, f.unwired(1)), arg!(2, p, f.unwired(2))];
            let a = arg!(3, p, f.unwired(3));
            let b = if mode.params().len() > 1 { arg!(4, p, f.unwired(4)) } else { 0.0 };
            input(0, xform_cpu(p, c, a, b, mode), sd).unwrap_or(0.0)
        }
        FieldNode::MaskIn => mask,
        FieldNode::Spline { ref points, mode, feather, offset } => {
            let sp = crate::graph::SplineParams {
                points: points.clone(),
                mode,
                ..Default::default()
            };
            let poly = crate::codegen::spline_polyline(&sp, [1.0, 1.0]);
            let n = poly.len();
            if n < 3 {
                return 0.0;
            }
            let q = [p[0] - arg!(0, p, offset[0]), p[1] - arg!(1, p, offset[1])];
            let fs = arg!(2, p, feather);
            let (mut d, mut fe, mut sgn) = (1e20f32, 0.0f32, 1.0f32);
            let mut j = n - 1;
            for i in 0..n {
                let (a, b) = (poly[j].0, poly[i].0);
                let e = [a[0] - b[0], a[1] - b[1]];
                let w = [q[0] - b[0], q[1] - b[1]];
                let ee = (e[0] * e[0] + e[1] * e[1]).max(1e-12);
                let t = ((w[0] * e[0] + w[1] * e[1]) / ee).clamp(0.0, 1.0);
                let bq = [w[0] - e[0] * t, w[1] - e[1] * t];
                let dd = bq[0] * bq[0] + bq[1] * bq[1];
                if dd < d {
                    d = dd;
                    fe = poly[i].1 + (poly[j].1 - poly[i].1) * t;
                }
                let c = [q[1] >= b[1], q[1] < a[1], e[0] * w[1] > e[1] * w[0]];
                if c.iter().all(|x| *x) || !c.iter().any(|x| *x) {
                    sgn = -sgn;
                }
                j = i;
            }
            let dist = d.sqrt() * sgn;
            let h = (fe * fs * 0.5).max(1e-6);
            let t = ((dist + h) / (2.0 * h)).clamp(0.0, 1.0);
            1.0 - t * t * (3.0 - 2.0 * t)
        }
        FieldNode::Shape { kind, center, size, feather } => {
            let c = [arg!(0, p, center[0]), arg!(1, p, center[1])];
            let sx = arg!(2, p, size[0]).abs().max(1e-5);
            let sy = arg!(3, p, size[1]).abs().max(1e-5);
            let f = arg!(4, p, feather);
            let d = match kind {
                ShapeKind::Box => {
                    let qx = (p[0] - c[0]).abs() - sx;
                    let qy = (p[1] - c[1]).abs() - sy;
                    (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt()
                        + qx.max(qy).min(0.0)
                }
                ShapeKind::Ellipse => {
                    let q = [(p[0] - c[0]) / sx, (p[1] - c[1]) / sy];
                    ((q[0] * q[0] + q[1] * q[1]).sqrt() - 1.0) * sx.min(sy)
                }
            };
            let h = (f * 0.5).max(1e-5);
            let t = ((d + h) / (2.0 * h)).clamp(0.0, 1.0);
            1.0 - t * t * (3.0 - 2.0 * t)
        }
        FieldNode::Output => input(0, p, sd).unwrap_or(0.0),
        FieldNode::Gradient { axis, step } => {
            let e = step.max(1e-4);
            let d = match axis {
                Axis::X => [e, 0.0],
                Axis::Y => [0.0, e],
            };
            match (input(0, [p[0] + d[0], p[1] + d[1]], sd), input(0, [p[0] - d[0], p[1] - d[1]], sd)) {
                (Some(a), Some(b)) => (a - b) / (2.0 * e),
                _ => 0.0,
            }
        }
    }
}

#[cfg(all(test, feature = "serde"))]
mod wire_tests {
    use super::*;

    /// A wired field graph has to survive a setup file: JSON cannot key an
    /// object by a tuple, so the edges go as pairs — and the empty object
    /// an older setup holds still reads.
    #[test]
    fn wired_graphs_round_trip_through_json() {
        let mut g = FieldGraph::default();
        g.nodes.insert(1, FieldNode::default());
        g.nodes.insert(2, FieldNode::Output);
        g.edges.insert((2, 0), 1);
        let j = serde_json::to_string(&g).unwrap();
        assert!(j.contains("[[2,0],1]"), "{j}");
        let back: FieldGraph = serde_json::from_str(&j).unwrap();
        assert_eq!(back, g);
        let legacy: FieldGraph =
            serde_json::from_str(r#"{"nodes":{},"edges":{},"out":null}"#).unwrap();
        assert!(legacy.edges.is_empty());

        let mut geo = crate::geo::GeoGraph::default();
        geo.nodes.insert(1, crate::geo::GeoNode::default());
        geo.nodes.insert(2, crate::geo::GeoNode::Output);
        geo.edges.insert((2, 0), 1);
        // A Noise node inside a drawing saves its own field graph.
        geo.nodes.insert(3, crate::geo::GeoNode::Noise { graph: g.clone(), scale: 1.0, seed: 0.0, speed: 0.0 });
        geo.edges.insert((1, 2), 3);
        let j = serde_json::to_string(&geo).unwrap();
        let back: crate::geo::GeoGraph = serde_json::from_str(&j).unwrap();
        assert_eq!(back, geo);
    }
}

#[cfg(test)]
mod uniform_scale_tests {
    use super::*;

    /// The fBm's uniform scale multiplies both axes: uniform 2 over scale
    /// (a, b) is the same field as scale (2a, 2b) — on the CPU, and driven
    /// through socket 7 like every other number.
    #[test]
    fn uniform_scale_multiplies_both_axes() {
        let one = |n: FieldNode| {
            let mut g = FieldGraph::default();
            g.nodes.insert(1, n);
            g.out = Some(1);
            g
        };
        let base = FieldNode::default();
        let FieldNode::Fbm { scale, .. } = base.clone() else { unreachable!() };
        let mut u = base.clone();
        assert!(u.set_literal(7, 2.0));
        assert_eq!(u.literal(7), Some(2.0));
        let mut s2 = base.clone();
        s2.set_literal(0, scale[0] * 2.0);
        s2.set_literal(1, scale[1] * 2.0);
        for p in [[0.13, 0.41], [0.9, 0.2], [0.5, 0.77]] {
            let a = eval_cpu(&one(u.clone()), p, 0.0, 0.0, 1.0);
            let b = eval_cpu(&one(s2.clone()), p, 0.0, 0.0, 1.0);
            assert!((a - b).abs() < 1e-5, "{a} vs {b} at {p:?}");
        }
        assert_eq!(base.inputs()[7].name, "scale");
        assert_eq!(base.inputs().len(), 8, "older sockets keep their index");
    }

    #[cfg(feature = "serde")]
    #[test]
    fn an_old_fbm_reads_uniform_one() {
        let mut v = serde_json::to_value(FieldNode::default()).unwrap();
        v["Fbm"].as_object_mut().unwrap().remove("uniform");
        let n: FieldNode = serde_json::from_value(v).unwrap();
        assert_eq!(n.literal(7), Some(1.0));
    }
}

#[cfg(test)]
mod warp_socket_tests {
    use super::*;

    fn by_name(n: &FieldNode, name: &str) -> usize {
        n.inputs().iter().position(|i| i.name == name).unwrap()
    }

    /// The graph a script builds: a Warp made in Offset mode, `amount` wired
    /// BY NAME to Shape * 0.05, then the mode flipped to Curl. The wire must
    /// still be the amount, so outside the shape nothing moves.
    pub(crate) fn curl_in_a_shape() -> FieldGraph {
        let mut g = FieldGraph::default();
        let fbm = |s: f32, seed: f32| {
            let mut f = FieldNode::default();
            f.set_literal(0, s);
            f.set_literal(1, s);
            f.set_literal(6, seed);
            f
        };
        g.nodes.insert(1, fbm(0.1, 0.0));
        g.nodes.insert(2, fbm(0.2, 3.0));
        g.nodes.insert(
            3,
            FieldNode::Shape { kind: ShapeKind::Ellipse, center: [0.5, 0.25], size: [0.12, 0.12], feather: 0.01 },
        );
        g.nodes.insert(4, FieldNode::Math { op: MathOp::Mul, a: 0.0, b: 0.05, k: 0.1 });
        let mut w = FieldNode::Warp { mode: WarpMode::Offset, amount: 0.0 };
        g.edges.insert((5, 0), 1);
        g.edges.insert((5, by_name(&w, "x")), 2);
        g.edges.insert((5, by_name(&w, "amount")), 4);
        g.edges.insert((4, 0), 3);
        if let FieldNode::Warp { mode, .. } = &mut w {
            *mode = WarpMode::Curl;
        }
        assert_eq!(by_name(&w, "potential"), 1);
        assert_eq!(by_name(&w, "amount"), WARP_AMOUNT);
        g.nodes.insert(5, w);
        g.out = Some(5);
        g
    }

    #[test]
    fn a_curl_amount_wired_in_offset_mode_survives_the_mode_flip() {
        let g = curl_in_a_shape();
        let plain = |p: [f32; 2]| {
            let mut s = g.clone();
            s.out = Some(1);
            eval_cpu(&s, p, 0.0, 0.0, 1.0)
        };
        // Outside the shape: exactly the source.
        for p in [[0.1, 0.1], [0.9, 0.4], [0.2, 0.45]] {
            assert_eq!(eval_cpu(&g, p, 0.0, 0.0, 1.0), plain(p), "{p:?} moved");
        }
        // Inside: moved.
        let moved = [[0.5, 0.25], [0.47, 0.22], [0.53, 0.27]]
            .iter()
            .filter(|p| (eval_cpu(&g, **p, 0.0, 0.0, 1.0) - plain(**p)).abs() > 1e-3)
            .count();
        assert!(moved >= 2, "the warp did nothing inside the shape");
    }

    #[test]
    fn both_warp_modes_put_amount_on_socket_two() {
        for mode in WarpMode::ALL {
            let mut w = FieldNode::Warp { mode, amount: 0.7 };
            assert_eq!(w.inputs()[WARP_AMOUNT].name, "amount");
            assert_eq!(w.literal(WARP_AMOUNT), Some(0.7));
            assert!(w.set_literal(WARP_AMOUNT, 0.1));
            assert_eq!(w.literal(WARP_AMOUNT), Some(0.1));
        }
        assert_eq!(FieldNode::Warp { mode: WarpMode::Offset, amount: 0.0 }.inputs()[WARP_Y].name, "y");
    }

    /// A graph saved before the layout change holds an Offset warp's y on
    /// socket 2 and its amount on 3; loading swaps them, and a Curl warp's
    /// amount (already on 2) is left alone.
    #[cfg(feature = "serde")]
    #[test]
    fn an_old_offset_warp_is_migrated_on_load() {
        let mut g = FieldGraph::default();
        g.nodes.insert(1, FieldNode::default());
        g.nodes.insert(2, FieldNode::Const { value: 0.1, name: "y".into() });
        g.nodes.insert(3, FieldNode::Const { value: 0.5, name: "amt".into() });
        g.nodes.insert(4, FieldNode::Warp { mode: WarpMode::Offset, amount: 1.0 });
        g.nodes.insert(5, FieldNode::Warp { mode: WarpMode::Curl, amount: 1.0 });
        g.edges.insert((4, 0), 1);
        g.edges.insert((4, 2), 2);
        g.edges.insert((4, 3), 3);
        g.edges.insert((5, 0), 4);
        g.edges.insert((5, 2), 3);
        let mut v = serde_json::to_value(&g).unwrap();
        v.as_object_mut().unwrap().remove("version");
        let back: FieldGraph = serde_json::from_value(v).unwrap();
        assert_eq!(back.version, FIELD_GRAPH_VERSION);
        assert_eq!(back.edges[&(4, WARP_Y)], 2);
        assert_eq!(back.edges[&(4, WARP_AMOUNT)], 3);
        assert_eq!(back.edges[&(5, 2)], 3);
        // A current graph round-trips untouched.
        let again: FieldGraph = serde_json::from_str(&serde_json::to_string(&back).unwrap()).unwrap();
        assert_eq!(again, back);
    }
}

#[cfg(test)]
mod knee_tests {
    use super::*;

    #[test]
    fn the_knee_is_c1_increasing_and_inside_the_range() {
        let d = |x: f32| (fbm_knee(x + 1e-3) - fbm_knee(x - 1e-3)) / 2e-3;
        for j in [0.15f32, 0.85] {
            assert!((fbm_knee(j - 1e-5) - fbm_knee(j + 1e-5)).abs() < 1e-4);
            assert!((d(j - 2e-3) - d(j + 2e-3)).abs() < 0.05, "slope jumps at {j}");
        }
        let mut last = f32::MIN;
        for i in -400..=800 {
            let y = fbm_knee(i as f32 / 200.0);
            assert!(y > 0.0 && y < 1.0, "{y} at {i}");
            assert!(y > last, "not increasing at {i}");
            last = y;
        }
        assert_eq!(fbm_knee(0.5), 0.5);
    }

    /// The egg: a high-gain fBm used to clip flat at 1.0, and a curl warp
    /// driven by it stopped dead there. Every sample now has a gradient.
    #[test]
    fn a_high_gain_fbm_has_no_flat_plateau() {
        let mut g = FieldGraph::default();
        let mut f = FieldNode::default();
        if let FieldNode::Fbm { octaves, gain, .. } = &mut f {
            *octaves = 7;
            *gain = 0.8;
        }
        g.nodes.insert(1, f);
        g.out = Some(1);
        let e = 1.0 / 512.0;
        let mut flat = 0;
        for j in 0..40 {
            for i in 0..80 {
                let p = [i as f32 / 80.0, j as f32 / 80.0];
                let v = |q: [f32; 2]| eval_cpu(&g, q, 0.0, 0.0, 1.0);
                let gx = v([p[0] + e, p[1]]) - v([p[0] - e, p[1]]);
                let gy = v([p[0], p[1] + e]) - v([p[0], p[1] - e]);
                if gx == 0.0 && gy == 0.0 {
                    flat += 1;
                }
            }
        }
        assert_eq!(flat, 0, "{flat} samples with no gradient");
    }
}

#[cfg(test)]
mod math_tests {
    use super::*;

    /// Sub with a = 1 and only b wired reads the literal 1 for a: 1 - ridged
    /// is dark lines on white, and a Pow after it keeps that.
    #[test]
    fn an_unwired_socket_reads_its_literal_beside_a_wired_one() {
        let mut g = FieldGraph::default();
        let mut ridged = FieldNode::default();
        if let FieldNode::Fbm { mode, .. } = &mut ridged {
            *mode = FieldFbmMode::Ridged;
        }
        g.nodes.insert(1, ridged);
        g.nodes.insert(2, FieldNode::Math { op: MathOp::Sub, a: 1.0, b: 0.0, k: 0.1 });
        g.nodes.insert(3, FieldNode::Math { op: MathOp::Pow, a: 0.0, b: 2.5, k: 0.1 });
        g.edges.insert((2, 1), 1);
        g.edges.insert((3, 0), 2);
        g.out = Some(3);
        for p in [[0.1, 0.2], [0.5, 0.33], [0.77, 0.05]] {
            let mut r = g.clone();
            r.out = Some(1);
            let v = eval_cpu(&r, p, 0.0, 0.0, 1.0);
            let want = (1.0 - v).powf(2.5);
            assert!((eval_cpu(&g, p, 0.0, 0.0, 1.0) - want).abs() < 1e-6);
        }
        let mut fns = Vec::new();
        compile(9, &g, 0, "0.0", &mut fns).unwrap();
        let body = &fns.iter().find(|(n, _)| n == "nz9_2").unwrap().1;
        assert!(body.contains("nzf_math(P.v["), "a reads its uniform lane: {body}");
    }

    #[test]
    fn the_math_ops_mean_what_they_say() {
        let m = |op, a, b| math_k_cpu(a, b, 0.2, op);
        assert_eq!(m(MathOp::Pow, -0.5, 2.0), -0.25, "pow keeps the sign");
        assert_eq!(m(MathOp::Pow, 0.5, 2.0), 0.25);
        assert_eq!(m(MathOp::Abs, -0.3, 9.0), 0.3);
        assert!((m(MathOp::Fract, -0.25, 0.0) - 0.75).abs() < 1e-6);
        assert_eq!(m(MathOp::Floor, -0.25, 0.0), -1.0);
        assert!((m(MathOp::Mod, -0.5, 2.0) - 1.5).abs() < 1e-6);
        assert_eq!(m(MathOp::Step, 0.5, 0.5), 1.0);
        assert_eq!(m(MathOp::Step, 0.49, 0.5), 0.0);
        assert_eq!(m(MathOp::Smoothstep, 0.5, 0.5), 0.5);
        assert_eq!(m(MathOp::Smoothstep, 0.61, 0.5), 1.0);
        assert_eq!(m(MathOp::Smoothstep, 0.39, 0.5), 0.0);
        assert_eq!(m(MathOp::Sign, 0.0, 0.0), 0.0);
        assert_eq!(m(MathOp::OneMinus, 0.25, 7.0), 0.75);
        assert_eq!(m(MathOp::SmoothMin, 0.0, 1.0), 0.0, "far apart it is min");
        assert!(m(MathOp::SmoothMin, 0.5, 0.5) < 0.5, "close it dips below");
        assert!(m(MathOp::SmoothMax, 0.5, 0.5) > 0.5);
        for op in MathOp::ALL {
            if op.unary() {
                assert_eq!(m(op, 0.3, 1.0), m(op, 0.3, -5.0), "{op:?} reads b");
            }
        }
    }

    #[test]
    fn math_k_is_an_appended_socket() {
        let mut n = FieldNode::Math { op: MathOp::SmoothMin, a: 0.0, b: 0.0, k: 0.3 };
        assert_eq!(n.inputs()[2].name, "k");
        assert_eq!(n.literal(2), Some(0.3));
        assert!(n.set_literal(2, 0.5));
        assert_eq!(n.inputs()[0].name, "a");
        assert_eq!(n.inputs()[1].name, "b");
    }

    #[cfg(feature = "serde")]
    #[test]
    fn an_old_math_reads_k_a_tenth() {
        let n: FieldNode = serde_json::from_str(r#"{"Math":{"op":"Mul","a":1.0,"b":2.0}}"#).unwrap();
        assert_eq!(n.literal(2), Some(0.1));
    }
}

#[cfg(test)]
mod coord_tests {
    use super::*;

    fn at(g: &FieldGraph, p: [f32; 2]) -> f32 {
        eval_cpu(g, p, 0.0, 0.0, 1.0)
    }

    /// fBm and Voronoi sample where their x / y sockets say: swapping the
    /// axes through Coord nodes is the field at the swapped point.
    #[test]
    fn coordinate_sockets_replace_the_pixel() {
        for gen in [
            FieldNode::default(),
            FieldNode::Voronoi { mode: VoronoiMode::F1, scale: [0.1, 0.1], jitter: 0.8, seed: 1.0, speed: 1.0 },
        ] {
            let (xi, yi) = match gen {
                FieldNode::Fbm { .. } => (8, 9),
                _ => (4, 5),
            };
            assert_eq!(gen.inputs()[xi].name, "x");
            assert_eq!(gen.inputs()[yi].name, "y");
            assert_eq!(gen.literal(xi), None);
            let mut g = FieldGraph::default();
            g.nodes.insert(1, gen.clone());
            g.out = Some(1);
            let plain = g.clone();
            g.nodes.insert(2, FieldNode::Coord { kind: CoordKind::Y, scale: 1.0 });
            g.nodes.insert(3, FieldNode::Coord { kind: CoordKind::X, scale: 1.0 });
            g.edges.insert((1, xi), 2);
            g.edges.insert((1, yi), 3);
            for p in [[0.1, 0.3], [0.7, 0.2], [0.45, 0.9]] {
                assert_eq!(at(&g, p), at(&plain, [p[1], p[0]]));
            }
        }
    }

    fn xf(mode: XformMode) -> FieldNode {
        FieldNode::Xform { mode, center: [0.3, 0.2], angle: 90.0, scale: [2.0, 0.5], polar: [3.0, 1.5], period: [0.2, 0.1] }
    }

    #[test]
    fn the_transforms_move_the_point_as_named() {
        let c = [0.3, 0.2];
        let near = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).abs() < 1e-5 && (a[1] - b[1]).abs() < 1e-5;
        // Rotate 90: the point a quarter turn back round the centre.
        assert!(near(xform_cpu([0.4, 0.2], c, 90.0, 0.0, XformMode::Rotate), [0.3, 0.1]));
        // Scale 2 about the centre reads half as far out.
        assert!(near(xform_cpu([0.5, 0.2], c, 2.0, 2.0, XformMode::Scale), [0.4, 0.2]));
        // Cartesian undoes polar.
        for p in [[0.41, 0.27], [0.2, 0.33], [0.35, 0.1]] {
            let pol = xform_cpu(p, c, 3.0, 1.5, XformMode::Polar);
            assert!(near(xform_cpu(pol, c, 3.0, 1.5, XformMode::Cartesian), p), "{p:?}");
        }
        // Tile repeats every period; mirror reflects across a cell edge.
        let t = |p| xform_cpu(p, c, 0.2, 0.1, XformMode::Tile);
        assert!(near(t([0.31, 0.25]), t([0.51, 0.45])));
        let m = |p| xform_cpu(p, c, 0.2, 0.1, XformMode::Mirror);
        assert!(near(m([0.5 - 0.03, 0.2]), m([0.5 + 0.03, 0.2])));
        assert!(near(m([0.33, 0.21]), [0.33, 0.21]));
    }

    #[test]
    fn each_mode_keeps_its_own_numbers() {
        let mut n = xf(XformMode::Rotate);
        assert_eq!(n.inputs().len(), 4);
        assert_eq!(n.literal(3), Some(90.0));
        if let FieldNode::Xform { mode, .. } = &mut n {
            *mode = XformMode::Scale;
        }
        assert_eq!(n.inputs().len(), 5);
        assert_eq!((n.literal(3), n.literal(4)), (Some(2.0), Some(0.5)));
        assert!(n.set_literal(4, 3.0));
        if let FieldNode::Xform { mode, .. } = &mut n {
            *mode = XformMode::Rotate;
        }
        assert_eq!(n.literal(3), Some(90.0));
    }
}
