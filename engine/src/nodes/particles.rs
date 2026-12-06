//! Particles: a general 2D particle system, simulated on the GPU.
//!
//! A Particles node OWNS a small graph of [`PNode`]s — the SDF node's
//! arrangement — and opens onto it (↩). Particle STREAMS flow along its
//! wires:
//!
//!  - **Emit** makes a stream: particles born on a point, a line, a ring, a
//!    disc or a box, at a rate, with a life, a speed and a direction.
//!  - **Force** acts on every stream that flows through it: gravity, a
//!    radial push or pull, a vortex, drag, curl-noise turbulence, FIELD
//!    LINES (particles ride the field of ± pole pairs, which is how the
//!    Plasma node's loops and streamers come back as a preset), and a kill
//!    region.
//!  - **Merge** joins two streams so the forces after it act on both.
//!  - **Render** draws the streams that reach it as streaks of light, added
//!    up in one layer the fused pass samples (`SourceBinding::Particles`).
//!
//! **What must stay true** (the GPU half is [`crate::particlegpu`]):
//!
//!  - **A frame is a pure function of the authored data and the frame
//!    number.** Births are scheduled by the frame (slot `i` of an emitter is
//!    reborn every `cap / rate` frames, offset by `i / rate`), every random
//!    number is a hash of (slot, generation, seed), and the simulation
//!    always starts empty at `start - preroll`. So the compositor may jump
//!    anywhere: it restores the nearest checkpoint at or before the frame
//!    and steps forward, and the pixels are the same as if it had played.
//!  - **The simulation runs in the node's FULL-RESOLUTION pixels.** Proxy
//!    scales the drawing only, so a proxy flip never re-simulates and never
//!    changes where a particle goes.
//!  - **Nothing here recompiles.** The emitters, forces and renders are
//!    records in a table the compute shader loops over; rewiring the inner
//!    graph changes the table, not the shader. The comp side is one texture
//!    read (`topo_tag` is a constant).
//!  - **Sim and look are hashed apart** ([`Compiled::sim_hash`] vs the
//!    render records): a colour or streak drag redraws the particles where
//!    they are; an emitter or force edit throws the checkpoints away.

use crate::codegen::Emit;
use crate::graph::NodeId;
use crate::nodes::NodeDef;
use std::collections::BTreeMap;

/// Topology tag: the whole comp side is one code path.
const TOPO: u64 = 0x9A27_1C1E;

/// Channel prefix for the owner's keyable numbers (`particles.<name>`).
pub const PREFIX: &str = "particles.";

/// Emitters, forces, renders and field charges one node may hold. The
/// table is fixed-size so the shader never changes.
pub const MAX_EMITTERS: usize = 32;
pub const MAX_FORCES: usize = 32;
pub const MAX_RENDERS: usize = 16;
pub const MAX_CHARGES: usize = 512;
/// Particle slots across every emitter of one node.
pub const MAX_SLOTS: u32 = 4_000_000;

/// vec4 layout of the simulation table ([`Compiled::sim`]).
pub const SIM_HEADER: usize = 2;
pub const EMIT_VEC4S: usize = 7;
pub const FORCE_VEC4S: usize = 4;
pub const EMIT_BASE: usize = SIM_HEADER;
pub const FORCE_BASE: usize = EMIT_BASE + EMIT_VEC4S * MAX_EMITTERS;
pub const CHARGE_BASE: usize = FORCE_BASE + FORCE_VEC4S * MAX_FORCES;
/// A charge is two vec4s: `(x, y, z, q)` and `(link, -, -, -)`.
pub const SIM_VEC4S: usize = CHARGE_BASE + 2 * MAX_CHARGES;
/// vec4s in one Render's uniform: 6 of look, 8 colour-ramp stops, the
/// size and brightness over life, (mode, blend, opacity, colour input + 1)
/// and the inputs' key (never read by the shader: it moves the hash).
pub const RENDER_VEC4S: usize = 18;
/// Image inputs on the owner node, which inner nodes pick by index.
pub const PARTICLE_INPUTS: usize = 4;
/// Stops a Render's colour ramp may hold.
pub const MAX_RAMP: usize = 8;

// ---------------------------------------------------------------------------
// The inner graph
// ---------------------------------------------------------------------------

/// The graph a Particles node owns. DATA: it serializes inside the node.
#[derive(Clone, Debug, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct ParticleGraph {
    pub nodes: BTreeMap<NodeId, PNode>,
    /// (consumer, socket) -> producer.
    #[cfg_attr(feature = "serde", serde(with = "crate::field::edge_map"))]
    pub edges: BTreeMap<(NodeId, usize), NodeId>,
    /// Canvas positions — the editor's business, but authored state.
    pub layout: BTreeMap<NodeId, [f32; 2]>,
    /// Highest id ever handed out.
    pub next_id: NodeId,
}

impl ParticleGraph {
    pub fn input_of(&self, node: NodeId, port: usize) -> Option<NodeId> {
        self.edges.get(&(node, port)).copied()
    }

    /// Move every centre by `d` px: a preset authored on 1920x1080 put
    /// where the node's own format has its middle.
    pub fn shift(&mut self, d: [f32; 2]) {
        for n in self.nodes.values_mut() {
            let mv = |c: &mut [f32; 2]| *c = [c[0] + d[0], c[1] + d[1]];
            match n {
                PNode::Emit(e) => mv(&mut e.center),
                PNode::Force(f) => {
                    if let Some(c) = f.center_mut() {
                        mv(c);
                    }
                }
                PNode::Render(r) => mv(&mut r.disc_center),
                PNode::Merge | PNode::Slider { .. } => {}
            }
        }
    }
}

/// Where the presets and the fresh defaults put their middle: the centre of
/// a 1920x1080 frame.
pub const AUTHORED_CENTRE: [f32; 2] = [960.0, 540.0];

/// Where an emitter's particles are born.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum EmitShape {
    #[default]
    Point,
    /// `size.x` long, turned by `angle`.
    Line,
    /// The edge of a circle `size.x` in radius.
    Ring,
    /// Anywhere inside a circle `size.x` in radius.
    Disc,
    /// Anywhere inside a `size` box, turned by `angle`.
    Box,
    /// Anywhere in the node's format, as often as the picture on image
    /// input `input` is bright there (its luminance, 0..1): up to 8 tries a
    /// birth, deterministic; a birth that finds nothing bright is skipped.
    FromImage,
}

impl EmitShape {
    pub const ALL: [EmitShape; 6] =
        [EmitShape::Point, EmitShape::Line, EmitShape::Ring, EmitShape::Disc, EmitShape::Box, EmitShape::FromImage];

    pub fn name(self) -> &'static str {
        match self {
            EmitShape::Point => "point",
            EmitShape::Line => "line",
            EmitShape::Ring => "ring",
            EmitShape::Disc => "disc",
            EmitShape::Box => "box",
            EmitShape::FromImage => "from image",
        }
    }

    fn code(self) -> f32 {
        self as u32 as f32
    }
}

/// An emitter. Positions and lengths are pixels of the node's format,
/// angles degrees (0 = right, 90 = up), times frames.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(default))]
pub struct EmitParams {
    pub shape: EmitShape,
    pub center: [f32; 2],
    pub size: [f32; 2],
    pub angle: f32,
    /// Particles born a frame (times the owner's `quality`).
    pub rate: f32,
    /// Frames a particle lives, and how much that varies (0..1).
    pub life: f32,
    pub life_var: f32,
    /// Launch speed, pixels a frame, and its variation (0..1).
    pub speed: f32,
    pub speed_var: f32,
    /// Launch direction and the cone about it, degrees.
    pub direction: f32,
    pub spread: f32,
    /// 0 = launch along `direction`; 1 = along the shape's outward normal
    /// (out of a ring, up off a line).
    pub normal: f32,
    /// Hot spots along the shape (0 = even), how wide each is (a fraction
    /// of the shape) and what share of the particles they take.
    pub spots: f32,
    pub spot_size: f32,
    pub clump: f32,
    pub seed: f32,
    /// Particles per burst (times `quality`); 0 = continuous, at `rate`.
    /// A burst is born whole on one frame: `burst_at` frames after the
    /// owner's `start`, then every `burst_every` frames (0 = once). Each
    /// burst is its own generation, so no two look alike.
    pub burst: f32,
    pub burst_at: f32,
    pub burst_every: f32,
    /// `EmitShape::FromImage`: which image input (0..3).
    pub input: u32,
    /// Parameters given a value socket, in socket order (after the
    /// stream inputs): a Slider wired there drives it. "" is a socket
    /// taken away, kept so the ones after it keep their wires.
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Vec::is_empty"))]
    pub sockets: Vec<String>,
}

impl Default for EmitParams {
    fn default() -> Self {
        Self {
            shape: EmitShape::Point,
            center: [960.0, 540.0],
            size: [300.0, 300.0],
            angle: 0.0,
            rate: 2000.0,
            life: 60.0,
            life_var: 0.3,
            speed: 4.0,
            speed_var: 0.5,
            direction: 90.0,
            spread: 360.0,
            normal: 0.0,
            spots: 0.0,
            spot_size: 0.05,
            clump: 1.0,
            seed: 0.0,
            burst: 0.0,
            burst_at: 0.0,
            burst_every: 0.0,
            input: 0,
            sockets: Vec::new(),
        }
    }
}

/// What a Force does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ForceKind {
    /// A constant pull along `direction`, `strength` px a frame a frame.
    #[default]
    Gravity,
    /// Away from `center` (negative strength, or `invert`, pulls in),
    /// fading linearly to nothing at `radius` — its REACH (0 = everywhere,
    /// at full strength).
    Radial,
    /// Round `center`, counter-clockwise for a positive strength
    /// (`invert`: clockwise); same reach as Radial.
    Vortex,
    /// Velocity lost a frame, as a fraction (`strength`).
    Drag,
    /// Curl noise: a swirling, divergence-free flow `scale` px across,
    /// evolving at `speed`. `follow` 1 carries particles along it (their
    /// own velocity untouched); 0 pushes them.
    Turbulence,
    /// The field of `pairs` ± poles sat just under a ring (`center`,
    /// `radius`). `follow` 1 locks a particle's velocity onto its field line
    /// at `strength` px a frame — loops between poles, streamers off the
    /// unpaired ones; 0 pushes along the line.
    FieldLines,
    /// Kill what is inside the circle (`invert`: outside it).
    Kill,
    /// Point gravity toward `center`: full `strength` inside a soft core
    /// `scale` px across, falling off as 1/r² beyond it; `radius` is the
    /// reach (0 = everywhere); `invert` pushes away. Appended after Kill:
    /// a kind's code is its discriminant.
    Attractor,
    /// Particles ride an image input: its (r, g) as a velocity (px a
    /// frame, times `strength`), or its r as a potential whose curl is the
    /// flow. `follow` carries or pushes, as Turbulence does.
    Field,
}

impl ForceKind {
    pub const ALL: [ForceKind; 9] = [
        ForceKind::Gravity,
        ForceKind::Radial,
        ForceKind::Vortex,
        ForceKind::Drag,
        ForceKind::Turbulence,
        ForceKind::FieldLines,
        ForceKind::Kill,
        ForceKind::Attractor,
        ForceKind::Field,
    ];

    pub fn name(self) -> &'static str {
        match self {
            ForceKind::Gravity => "gravity",
            ForceKind::Radial => "radial",
            ForceKind::Vortex => "vortex",
            ForceKind::Drag => "drag",
            ForceKind::Turbulence => "turbulence",
            ForceKind::FieldLines => "field lines",
            ForceKind::Kill => "kill",
            ForceKind::Attractor => "attractor",
            ForceKind::Field => "image field",
        }
    }

    fn code(self) -> f32 {
        self as u32 as f32
    }
}

/// The region a Kill force acts on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum KillShape {
    /// Inside the circle `center`, `radius` (`invert`: outside it).
    #[default]
    Circle,
    /// Inside the axis-aligned box `center`, `size` (`invert`: outside).
    Box,
    /// OUTSIDE the node's own format, 0..w x 0..h (`invert`: inside it):
    /// what leaves the canvas is gone.
    Frame,
    /// Once a particle is `age` frames old, wherever it is.
    Age,
}

impl KillShape {
    pub const ALL: [KillShape; 4] = [KillShape::Circle, KillShape::Box, KillShape::Frame, KillShape::Age];

    pub fn name(self) -> &'static str {
        match self {
            KillShape::Circle => "circle",
            KillShape::Box => "box",
            KillShape::Frame => "leaves the frame",
            KillShape::Age => "age",
        }
    }

    fn code(self) -> f32 {
        self as u32 as f32
    }
}

/// The flat record every force kind packs from: the GPU table's lanes,
/// and the shape forces were saved in before [`Force`] split them per
/// kind (so it still loads).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize), serde(default))]
struct Flat {
    kind: ForceKind,
    strength: f32,
    direction: f32,
    center: [f32; 2],
    radius: f32,
    /// Turbulence: feature size (px) and how fast it evolves. Attractor:
    /// `scale` is the soft core's radius (px).
    scale: f32,
    speed: f32,
    /// 0 = a push (acceleration), 1 = a carry (velocity), between = a mix.
    follow: f32,
    seed: f32,
    /// Radial: pull in instead of pushing out. Vortex: clockwise.
    /// Attractor: push away. Kill: kill outside the circle instead. (A sign
    /// flip on strength for the first three, so it composes with a
    /// negative strength.)
    invert: bool,
    /// Field lines: particles flow either way along their line, half each.
    both_ways: bool,
    /// Field lines: pole pairs, the regions they gather in and how hard
    /// (0 = anywhere on the ring), a region's width (radians).
    pairs: f32,
    regions: f32,
    cluster: f32,
    region_size: f32,
    /// Field lines: a pair's pole separation (radians on the ring) and
    /// how much it varies (0..1).
    span: f32,
    span_var: f32,
    /// Field lines: how deep under the ring the poles sit (fraction of
    /// the radius): deeper = rounder, taller loops.
    depth: f32,
    /// Field lines: share of pairs with no partner — open lines,
    /// streamers.
    open: f32,
    /// Field lines: re-home every newborn particle onto a pole, on a
    /// ring this many px round it (0 = leave births where the emitter put them).
    /// A particle born on a pole flows AWAY from it along its line, so
    /// the loops are bundles rooted at their footpoints.
    foot: f32,
    /// Field lines: with `foot`, how many lines leave each pole (0 = any
    /// direction, a haze). Many particles on the SAME line is what draws a
    /// crisp thread.
    strands: f32,
    /// Field lines: with `foot`, the cone (degrees) a pole's lines leave
    /// in, measured from the line to its partner, on the outward side. A
    /// lone pair's lines are circles through both poles, so this bounds
    /// the loop height: 90 = a semicircle, the tallest loop half the
    /// pair's separation.
    fan: f32,
    /// Field lines: share of pairs sat INSIDE the ring at any angle —
    /// loops across the face, as if seen from above.
    fill: f32,
    /// Field lines: with `foot`, a particle feels only the pole it was
    /// born on and that pole's partner, so its line is a clean arc (or a
    /// straight ray off an unpaired pole) however crowded the ring is.
    /// Off, every pole pulls on it and the lines tangle like a real field.
    own_pair: bool,
    /// Field lines: 0 = every pole on the ring (flat, side-on arches);
    /// 1 = poles all over a SPHERE of that radius, seen from the front.
    /// Particles then carry a depth: loops stand off the surface, lie
    /// foreshortened across the face, and a Render's `occlude` hides the
    /// ones behind the disc. (Plasma's `depth`.)
    sphere: f32,
    /// Kill: the region, a box's size (px) and the age (frames) for
    /// `KillShape::Age`.
    kill_shape: KillShape,
    size: [f32; 2],
    age: f32,
    /// Image Field: the input and how it is read.
    input: u32,
    field_mode: FieldMode,
}

impl Default for Flat {
    fn default() -> Self {
        Self {
            kind: ForceKind::Gravity,
            strength: 0.1,
            direction: -90.0,
            center: [960.0, 540.0],
            radius: 300.0,
            scale: 200.0,
            speed: 0.02,
            follow: 1.0,
            seed: 0.0,
            invert: false,
            both_ways: true,
            pairs: 24.0,
            regions: 6.0,
            cluster: 0.8,
            region_size: 0.3,
            span: 0.25,
            span_var: 0.6,
            depth: 0.04,
            open: 0.2,
            foot: 0.0,
            strands: 0.0,
            fan: 100.0,
            fill: 0.0,
            own_pair: false,
            sphere: 0.0,
            kill_shape: KillShape::Circle,
            size: [400.0, 300.0],
            age: 60.0,
            input: 0,
            field_mode: FieldMode::Velocity,
        }
    }
}

// ---------------------------------------------------------------------------
// Forces: one record per kind
// ---------------------------------------------------------------------------

/// Gravity: a constant pull along `direction` (degrees, -90 = down),
/// `strength` px a frame a frame.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(default))]
pub struct Gravity {
    pub strength: f32,
    pub direction: f32,
    /// Parameters given a value socket, in socket order (after the
    /// stream inputs): a Slider wired there drives it. "" is a socket
    /// taken away, kept so the ones after it keep their wires.
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Vec::is_empty"))]
    pub sockets: Vec<String>,
}

impl Default for Gravity {
    fn default() -> Self {
        Gravity { sockets: Vec::new(), strength: 0.1, direction: -90.0 }
    }
}

/// Radial: away from `center` (`pull`, or a negative strength, pulls in),
/// full strength at the centre fading to nothing at `reach` (0 =
/// everywhere, at full strength).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(default))]
pub struct Radial {
    pub strength: f32,
    pub center: [f32; 2],
    pub reach: f32,
    pub pull: bool,
    /// Parameters given a value socket, in socket order (after the
    /// stream inputs): a Slider wired there drives it. "" is a socket
    /// taken away, kept so the ones after it keep their wires.
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Vec::is_empty"))]
    pub sockets: Vec<String>,
}

impl Default for Radial {
    fn default() -> Self {
        Radial { sockets: Vec::new(), strength: 0.2, center: [960.0, 540.0], reach: 0.0, pull: false }
    }
}

/// Vortex: round `center`, counter-clockwise for a positive strength
/// (`clockwise` flips it); the same reach as Radial.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(default))]
pub struct Vortex {
    pub strength: f32,
    pub center: [f32; 2],
    pub reach: f32,
    pub clockwise: bool,
    /// Parameters given a value socket, in socket order (after the
    /// stream inputs): a Slider wired there drives it. "" is a socket
    /// taken away, kept so the ones after it keep their wires.
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Vec::is_empty"))]
    pub sockets: Vec<String>,
}

impl Default for Vortex {
    fn default() -> Self {
        Vortex { sockets: Vec::new(), strength: 0.2, center: [960.0, 540.0], reach: 0.0, clockwise: false }
    }
}

/// Drag: the share of its velocity a particle loses a frame.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(default))]
pub struct Drag {
    pub strength: f32,
    /// Parameters given a value socket, in socket order (after the
    /// stream inputs): a Slider wired there drives it. "" is a socket
    /// taken away, kept so the ones after it keep their wires.
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Vec::is_empty"))]
    pub sockets: Vec<String>,
}

impl Default for Drag {
    fn default() -> Self {
        Drag { sockets: Vec::new(), strength: 0.05 }
    }
}

/// Turbulence: curl noise, a swirling divergence-free flow `scale` px
/// across, evolving at `speed`. `follow` 1 carries particles along it
/// (px a frame, their own velocity untouched); 0 pushes them.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(default))]
pub struct Turbulence {
    pub strength: f32,
    pub scale: f32,
    pub speed: f32,
    pub follow: f32,
    pub seed: f32,
    /// Parameters given a value socket, in socket order (after the
    /// stream inputs): a Slider wired there drives it. "" is a socket
    /// taken away, kept so the ones after it keep their wires.
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Vec::is_empty"))]
    pub sockets: Vec<String>,
}

impl Default for Turbulence {
    fn default() -> Self {
        Turbulence { sockets: Vec::new(), strength: 2.0, scale: 200.0, speed: 0.02, follow: 1.0, seed: 0.0 }
    }
}

/// Attractor: point gravity toward `center` — full `strength` inside a
/// soft `core` (px), falling off as 1/r² beyond it; `reach` as Radial's;
/// `push` pushes away.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(default))]
pub struct Attractor {
    pub strength: f32,
    pub center: [f32; 2],
    pub core: f32,
    pub reach: f32,
    pub push: bool,
    /// Parameters given a value socket, in socket order (after the
    /// stream inputs): a Slider wired there drives it. "" is a socket
    /// taken away, kept so the ones after it keep their wires.
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Vec::is_empty"))]
    pub sockets: Vec<String>,
}

impl Default for Attractor {
    fn default() -> Self {
        Attractor { sockets: Vec::new(), strength: 0.5, center: [960.0, 540.0], core: 40.0, reach: 0.0, push: false }
    }
}

/// Kill: removes particles in a region (see [`KillShape`]); `invert`
/// swaps inside for outside.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(default))]
pub struct Kill {
    pub shape: KillShape,
    pub center: [f32; 2],
    /// Circle's radius, px.
    pub radius: f32,
    /// Box's size, px.
    pub size: [f32; 2],
    /// `KillShape::Age`: frames.
    pub age: f32,
    pub invert: bool,
    /// Parameters given a value socket, in socket order (after the
    /// stream inputs): a Slider wired there drives it. "" is a socket
    /// taken away, kept so the ones after it keep their wires.
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Vec::is_empty"))]
    pub sockets: Vec<String>,
}

impl Default for Kill {
    fn default() -> Self {
        Kill { sockets: Vec::new(), shape: KillShape::Circle, center: [960.0, 540.0], radius: 280.0, size: [400.0, 300.0], age: 60.0, invert: false }
    }
}

/// How an Image Field reads its picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FieldMode {
    /// (r, g) is the velocity, px a frame.
    #[default]
    Velocity,
    /// r is a potential; the flow is its curl (round its contours, never
    /// up or down them), so it neither gathers nor spreads.
    Potential,
}

impl FieldMode {
    pub const ALL: [FieldMode; 2] = [FieldMode::Velocity, FieldMode::Potential];

    pub fn name(self) -> &'static str {
        match self {
            FieldMode::Velocity => "velocity (r, g)",
            FieldMode::Potential => "potential (r): its curl",
        }
    }
}

/// Image Field: particles ride a picture on image input `input`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(default))]
pub struct FieldForce {
    pub strength: f32,
    pub follow: f32,
    pub input: u32,
    pub mode: FieldMode,
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Vec::is_empty"))]
    pub sockets: Vec<String>,
}

impl Default for FieldForce {
    fn default() -> Self {
        FieldForce { sockets: Vec::new(), strength: 1.0, follow: 1.0, input: 0, mode: FieldMode::Velocity }
    }
}

/// Field Lines: the field of `pairs` ± poles sat just under a ring
/// (`center`, `radius`). `follow` 1 locks a particle's velocity onto its
/// field line at `strength` px a frame — loops between poles, streamers
/// off the unpaired ones; 0 pushes along the line.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(default))]
pub struct FieldLinesParams {
    pub strength: f32,
    pub follow: f32,
    pub center: [f32; 2],
    pub radius: f32,
    pub seed: f32,
    /// Particles flow either way along their line, half each.
    pub both_ways: bool,
    /// Pole pairs, the regions they gather in and how hard (0 = anywhere
    /// on the ring), a region's width (radians).
    pub pairs: f32,
    pub regions: f32,
    pub cluster: f32,
    pub region_size: f32,
    /// A pair's pole separation (radians on the ring) and how much it
    /// varies (0..1).
    pub span: f32,
    pub span_var: f32,
    /// How deep under the ring the poles sit (fraction of the radius):
    /// deeper = rounder, taller loops.
    pub depth: f32,
    /// Share of pairs with no partner — open lines, streamers.
    pub open: f32,
    /// Re-home every newborn particle onto a pole, on a ring this many px
    /// round it (0 = leave births where the emitter put them). A particle
    /// born on a pole flows AWAY from it along its line, so the loops are
    /// bundles rooted at their footpoints.
    pub foot: f32,
    /// With `foot`, how many lines leave each pole (0 = any direction, a
    /// haze). Many particles on the SAME line is what draws a crisp thread.
    pub strands: f32,
    /// With `foot`, the cone (degrees) a pole's lines leave in, measured
    /// from the line to its partner, on the outward side. A lone pair's
    /// lines are circles through both poles, so this bounds the loop
    /// height: 90 = a semicircle, the tallest loop half the separation.
    pub fan: f32,
    /// Share of pairs sat INSIDE the ring at any angle — loops across the
    /// face, as if seen from above.
    pub fill: f32,
    /// With `foot`, a particle feels only the pole it was born on and
    /// that pole's partner, so its line is a clean arc (or a straight ray
    /// off an unpaired pole) however crowded the ring is. Off, every pole
    /// pulls on it and the lines tangle like a real field.
    pub own_pair: bool,
    /// 0 = every pole on the ring (flat, side-on arches); 1 = poles all
    /// over a SPHERE of that radius, seen from the front. Particles then
    /// carry a depth: loops stand off the surface, lie foreshortened
    /// across the face, and a Render's `occlude` hides the ones behind the
    /// disc. (Plasma's `depth`.)
    pub sphere: f32,
    /// Parameters given a value socket, in socket order (after the
    /// stream inputs): a Slider wired there drives it. "" is a socket
    /// taken away, kept so the ones after it keep their wires.
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Vec::is_empty"))]
    pub sockets: Vec<String>,
}

impl Default for FieldLinesParams {
    fn default() -> Self {
        FieldLinesParams {
            sockets: Vec::new(),
            strength: 1.5,
            follow: 1.0,
            center: [960.0, 540.0],
            radius: 300.0,
            seed: 0.0,
            both_ways: true,
            pairs: 24.0,
            regions: 6.0,
            cluster: 0.8,
            region_size: 0.3,
            span: 0.25,
            span_var: 0.6,
            depth: 0.04,
            open: 0.2,
            foot: 0.0,
            strands: 0.0,
            fan: 100.0,
            fill: 0.0,
            own_pair: false,
            sphere: 0.0,
        }
    }
}

macro_rules! force_enum {
    ($(#[$m:meta])* $vis:vis enum $name:ident) => {
        $(#[$m])*
        $vis enum $name {
            Gravity(Gravity),
            Radial(Radial),
            Vortex(Vortex),
            Drag(Drag),
            Turbulence(Turbulence),
            Attractor(Attractor),
            Kill(Kill),
            FieldLines(FieldLinesParams),
            Field(FieldForce),
        }
    };
}

force_enum! {
    /// A force: one record per kind, so each carries only the numbers it
    /// reads. Every variant packs into the same four-vec4 GPU record
    /// ([`Force::flat`]); a kind switch goes through [`Force::convert`].
    /// Loads the old flat shape (`{"kind": "Radial", "radius": ..}`) too.
    #[derive(Clone, Debug, PartialEq)]
    #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(from = "ForceDe"))]
    pub enum Force
}

#[cfg(feature = "serde")]
force_enum! {
    /// [`Force`]'s own shape, for the loader.
    #[derive(serde::Deserialize)]
    enum ForceTagged
}

/// What a saved force may look like: today's tagged record, or the flat
/// one-struct-for-every-kind shape it replaced.
#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(untagged)]
enum ForceDe {
    New(ForceTagged),
    Old(Flat),
}

#[cfg(feature = "serde")]
impl From<ForceDe> for Force {
    fn from(d: ForceDe) -> Force {
        match d {
            ForceDe::Old(f) => Force::from(f),
            ForceDe::New(t) => match t {
                ForceTagged::Gravity(x) => Force::Gravity(x),
                ForceTagged::Radial(x) => Force::Radial(x),
                ForceTagged::Vortex(x) => Force::Vortex(x),
                ForceTagged::Drag(x) => Force::Drag(x),
                ForceTagged::Turbulence(x) => Force::Turbulence(x),
                ForceTagged::Attractor(x) => Force::Attractor(x),
                ForceTagged::Kill(x) => Force::Kill(x),
                ForceTagged::FieldLines(x) => Force::FieldLines(x),
                ForceTagged::Field(x) => Force::Field(x),
            },
        }
    }
}

impl Default for Force {
    fn default() -> Self {
        Force::Gravity(Gravity::default())
    }
}

impl Force {
    /// A fresh force of `kind`, at its defaults.
    pub fn of(kind: ForceKind) -> Force {
        match kind {
            ForceKind::Gravity => Force::Gravity(Gravity::default()),
            ForceKind::Radial => Force::Radial(Radial::default()),
            ForceKind::Vortex => Force::Vortex(Vortex::default()),
            ForceKind::Drag => Force::Drag(Drag::default()),
            ForceKind::Turbulence => Force::Turbulence(Turbulence::default()),
            ForceKind::FieldLines => Force::FieldLines(FieldLinesParams::default()),
            ForceKind::Kill => Force::Kill(Kill::default()),
            ForceKind::Attractor => Force::Attractor(Attractor::default()),
            ForceKind::Field => Force::Field(FieldForce::default()),
        }
    }

    pub fn kind(&self) -> ForceKind {
        match self {
            Force::Gravity(_) => ForceKind::Gravity,
            Force::Radial(_) => ForceKind::Radial,
            Force::Vortex(_) => ForceKind::Vortex,
            Force::Drag(_) => ForceKind::Drag,
            Force::Turbulence(_) => ForceKind::Turbulence,
            Force::Attractor(_) => ForceKind::Attractor,
            Force::Kill(_) => ForceKind::Kill,
            Force::FieldLines(_) => ForceKind::FieldLines,
            Force::Field(_) => ForceKind::Field,
        }
    }

    pub fn sockets(&self) -> &Vec<String> {
        match self {
            Force::Gravity(x) => &x.sockets,
            Force::Radial(x) => &x.sockets,
            Force::Vortex(x) => &x.sockets,
            Force::Drag(x) => &x.sockets,
            Force::Turbulence(x) => &x.sockets,
            Force::Attractor(x) => &x.sockets,
            Force::Kill(x) => &x.sockets,
            Force::FieldLines(x) => &x.sockets,
            Force::Field(x) => &x.sockets,
        }
    }

    pub fn sockets_mut(&mut self) -> &mut Vec<String> {
        match self {
            Force::Gravity(x) => &mut x.sockets,
            Force::Radial(x) => &mut x.sockets,
            Force::Vortex(x) => &mut x.sockets,
            Force::Drag(x) => &mut x.sockets,
            Force::Turbulence(x) => &mut x.sockets,
            Force::Attractor(x) => &mut x.sockets,
            Force::Kill(x) => &mut x.sockets,
            Force::FieldLines(x) => &mut x.sockets,
            Force::Field(x) => &mut x.sockets,
        }
    }

    /// The strength, where the kind has one.
    pub fn strength(&self) -> Option<f32> {
        match self {
            Force::Gravity(x) => Some(x.strength),
            Force::Radial(x) => Some(x.strength),
            Force::Vortex(x) => Some(x.strength),
            Force::Drag(x) => Some(x.strength),
            Force::Turbulence(x) => Some(x.strength),
            Force::Attractor(x) => Some(x.strength),
            Force::FieldLines(x) => Some(x.strength),
            Force::Field(x) => Some(x.strength),
            Force::Kill(_) => None,
        }
    }

    pub fn strength_mut(&mut self) -> Option<&mut f32> {
        match self {
            Force::Gravity(x) => Some(&mut x.strength),
            Force::Radial(x) => Some(&mut x.strength),
            Force::Vortex(x) => Some(&mut x.strength),
            Force::Drag(x) => Some(&mut x.strength),
            Force::Turbulence(x) => Some(&mut x.strength),
            Force::Attractor(x) => Some(&mut x.strength),
            Force::FieldLines(x) => Some(&mut x.strength),
            Force::Field(x) => Some(&mut x.strength),
            Force::Kill(_) => None,
        }
    }

    /// The centre, where the kind has one.
    pub fn center_mut(&mut self) -> Option<&mut [f32; 2]> {
        match self {
            Force::Radial(x) => Some(&mut x.center),
            Force::Vortex(x) => Some(&mut x.center),
            Force::Attractor(x) => Some(&mut x.center),
            Force::Kill(x) => Some(&mut x.center),
            Force::FieldLines(x) => Some(&mut x.center),
            Force::Gravity(_) | Force::Drag(_) | Force::Turbulence(_) | Force::Field(_) => None,
        }
    }

    /// A reach (0 = everywhere), where the kind has one.
    fn reach_mut(&mut self) -> Option<&mut f32> {
        match self {
            Force::Radial(x) => Some(&mut x.reach),
            Force::Vortex(x) => Some(&mut x.reach),
            Force::Attractor(x) => Some(&mut x.reach),
            _ => None,
        }
    }

    /// This force as another kind: that kind's defaults, with the
    /// strength, centre and reach carried across where both have them.
    pub fn convert(&self, to: ForceKind) -> Force {
        if to == self.kind() {
            return self.clone();
        }
        let mut src = self.clone();
        let mut out = Force::of(to);
        // Strength only between kinds that mean the same thing by it: a
        // drag's share or a field's speed is not an acceleration.
        let accel = |k: ForceKind| matches!(k, ForceKind::Gravity | ForceKind::Radial | ForceKind::Vortex | ForceKind::Attractor);
        if accel(self.kind()) && accel(to) {
            if let (Some(a), Some(b)) = (src.strength(), out.strength_mut()) {
                *b = a;
            }
        }
        if let (Some(a), Some(b)) = (src.center_mut().copied(), out.center_mut()) {
            *b = a;
        }
        if let (Some(a), Some(b)) = (src.reach_mut().copied(), out.reach_mut()) {
            *b = a;
        }
        // Value sockets stay where they were (their wires with them); one
        // the new kind cannot drive goes dead.
        let params = PNode::Force(out.clone()).params();
        let mut socks: Vec<String> =
            self.sockets().iter().map(|s| if params.contains(&s.as_str()) { s.clone() } else { String::new() }).collect();
        while socks.last().is_some_and(|s| s.is_empty()) {
            socks.pop();
        }
        *out.sockets_mut() = socks;
        out
    }

    /// The flat record the GPU table is packed from (and the old on-disk
    /// shape): every kind lands its numbers in the lanes it always used.
    fn flat(&self) -> Flat {
        let mut f = Flat { kind: self.kind(), ..Default::default() };
        match self {
            Force::Gravity(x) => {
                f.strength = x.strength;
                f.direction = x.direction;
            }
            Force::Radial(x) => {
                (f.strength, f.center, f.radius, f.invert) = (x.strength, x.center, x.reach, x.pull);
            }
            Force::Vortex(x) => {
                (f.strength, f.center, f.radius, f.invert) = (x.strength, x.center, x.reach, x.clockwise);
            }
            Force::Drag(x) => f.strength = x.strength,
            Force::Turbulence(x) => {
                (f.strength, f.scale, f.speed, f.follow, f.seed) = (x.strength, x.scale, x.speed, x.follow, x.seed);
            }
            Force::Attractor(x) => {
                (f.strength, f.center, f.scale, f.radius, f.invert) = (x.strength, x.center, x.core, x.reach, x.push);
            }
            Force::Kill(x) => {
                (f.kill_shape, f.center, f.radius, f.size, f.age, f.invert) =
                    (x.shape, x.center, x.radius, x.size, x.age, x.invert);
            }
            Force::Field(x) => {
                (f.strength, f.follow, f.input, f.field_mode) = (x.strength, x.follow, x.input, x.mode);
            }
            Force::FieldLines(x) => {
                f.strength = x.strength;
                f.follow = x.follow;
                f.center = x.center;
                f.radius = x.radius;
                f.seed = x.seed;
                f.both_ways = x.both_ways;
                f.pairs = x.pairs;
                f.regions = x.regions;
                f.cluster = x.cluster;
                f.region_size = x.region_size;
                f.span = x.span;
                f.span_var = x.span_var;
                f.depth = x.depth;
                f.open = x.open;
                f.foot = x.foot;
                f.strands = x.strands;
                f.fan = x.fan;
                f.fill = x.fill;
                f.own_pair = x.own_pair;
                f.sphere = x.sphere;
            }
        }
        f
    }
}

/// The old flat shape, read into its kind's record.
impl From<Flat> for Force {
    fn from(f: Flat) -> Force {
        match f.kind {
            ForceKind::Gravity => Force::Gravity(Gravity {
                sockets: Vec::new(), strength: f.strength, direction: f.direction }),
            ForceKind::Radial => Force::Radial(Radial {
                sockets: Vec::new(), strength: f.strength, center: f.center, reach: f.radius, pull: f.invert }),
            ForceKind::Vortex => {
                Force::Vortex(Vortex {
                sockets: Vec::new(), strength: f.strength, center: f.center, reach: f.radius, clockwise: f.invert })
            }
            ForceKind::Drag => Force::Drag(Drag {
                sockets: Vec::new(), strength: f.strength }),
            ForceKind::Turbulence => Force::Turbulence(Turbulence {
                sockets: Vec::new(),
                strength: f.strength,
                scale: f.scale,
                speed: f.speed,
                follow: f.follow,
                seed: f.seed,
            }),
            ForceKind::Attractor => Force::Attractor(Attractor {
                sockets: Vec::new(),
                strength: f.strength,
                center: f.center,
                core: f.scale,
                reach: f.radius,
                push: f.invert,
            }),
            ForceKind::Kill => Force::Kill(Kill {
                sockets: Vec::new(),
                shape: f.kill_shape,
                center: f.center,
                radius: f.radius,
                size: f.size,
                age: f.age,
                invert: f.invert,
            }),
            ForceKind::Field => Force::Field(FieldForce {
                sockets: Vec::new(),
                strength: f.strength,
                follow: f.follow,
                input: f.input,
                mode: f.field_mode,
            }),
            ForceKind::FieldLines => Force::FieldLines(FieldLinesParams {
                sockets: Vec::new(),
                strength: f.strength,
                follow: f.follow,
                center: f.center,
                radius: f.radius,
                seed: f.seed,
                both_ways: f.both_ways,
                pairs: f.pairs,
                regions: f.regions,
                cluster: f.cluster,
                region_size: f.region_size,
                span: f.span,
                span_var: f.span_var,
                depth: f.depth,
                open: f.open,
                foot: f.foot,
                strands: f.strands,
                fan: f.fan,
                fill: f.fill,
                own_pair: f.own_pair,
                sphere: f.sphere,
            }),
        }
    }
}

/// What a Render draws a particle as.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RenderMode {
    /// A streak along its velocity: `streak` + `stretch` x speed long.
    #[default]
    Streak,
    /// A round soft dot `width` px across, whatever its speed.
    Sprite,
}

/// How a Render's particles combine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RenderBlend {
    /// Light, added up.
    #[default]
    Add,
    /// Premultiplied over, at `opacity`: solid particles that hide what is
    /// behind them. Drawn in slot order, NOT depth-sorted.
    Over,
}

/// How a stream is drawn.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(default))]
pub struct RenderParams {
    /// Colour at birth and at death, working space.
    pub color: [f32; 3],
    pub color_end: [f32; 3],
    /// Light per particle (divided by the owner's `quality`, so quality
    /// is not an exposure).
    pub brightness: f32,
    /// A particle's streak: length (px) plus `stretch` times its speed,
    /// and its width (px).
    pub streak: f32,
    pub stretch: f32,
    pub width: f32,
    /// Share of the life spent fading in and out.
    pub fade_in: f32,
    pub fade_out: f32,
    /// How much light varies line to line (0 = even): a few bright
    /// threads among many faint ones.
    pub vary: f32,
    /// Hide particles BEHIND a disc (negative depth, inside its outline):
    /// the star itself, for Field Lines on a sphere. Canvas pixels.
    pub occlude: bool,
    pub disc_center: [f32; 2],
    pub disc_radius: f32,
    /// Colour over life: stops `(t, r, g, b)`, t 0 = birth, 1 = death, up
    /// to `MAX_RAMP`. Empty = `color` -> `color_end`.
    pub ramp: Vec<[f32; 4]>,
    /// Size (width and streak) and brightness multipliers over life,
    /// sampled at t = 0, 1/3, 2/3, 1 and linear between.
    pub size_life: [f32; 4],
    pub bright_life: [f32; 4],
    pub mode: RenderMode,
    pub blend: RenderBlend,
    /// Over: a particle's coverage at the middle of it (0..1).
    pub opacity: f32,
    /// Multiply each particle's colour by an image input's picture where
    /// the particle is now (None = off).
    pub color_from: Option<u32>,
    /// Parameters given a value socket, in socket order (after the
    /// stream inputs): a Slider wired there drives it. "" is a socket
    /// taken away, kept so the ones after it keep their wires.
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Vec::is_empty"))]
    pub sockets: Vec<String>,
}

impl Default for RenderParams {
    fn default() -> Self {
        Self {
            color: [1.0, 0.8, 0.5],
            color_end: [1.0, 0.25, 0.05],
            brightness: 1.0,
            streak: 2.0,
            stretch: 1.0,
            width: 1.3,
            fade_in: 0.1,
            fade_out: 0.4,
            vary: 0.0,
            occlude: false,
            disc_center: [960.0, 540.0],
            disc_radius: 300.0,
            ramp: Vec::new(),
            size_life: [1.0; 4],
            bright_life: [1.0; 4],
            mode: RenderMode::Streak,
            blend: RenderBlend::Add,
            opacity: 1.0,
            color_from: None,
            sockets: Vec::new(),
        }
    }
}

/// One node of a particle graph.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PNode {
    Emit(EmitParams),
    Force(Force),
    Merge,
    Render(RenderParams),
    /// A number with a name: the owner's channel `particles.<name>`, keyed
    /// on the Particles panel. Wired into a value socket it drives that
    /// parameter; animated, a sim parameter is sampled per frame into the
    /// table the step kernel reads (no re-simulation per frame).
    Slider {
        #[cfg_attr(feature = "serde", serde(default))]
        name: String,
        #[cfg_attr(feature = "serde", serde(default))]
        value: f32,
    },
}

/// The name a Slider shows outside the graph ("slider" when unnamed).
pub fn slider_name(name: &str) -> &str {
    if name.trim().is_empty() { "slider" } else { name.trim() }
}

/// What each kind lets a socket drive: numbers that live in the node's own
/// table record (or, for a Render, in its look), so a sample a frame is
/// one record copy. Never a slot allocation (rate, life) or a field
/// line's pole layout.
const EMIT_PARAMS: &[&str] =
    &["centre x", "centre y", "size x", "size y", "angle", "speed", "speed var", "direction", "spread", "normal"];
const RENDER_PARAMS: &[&str] = &["brightness", "streak", "stretch", "width", "opacity", "fade in", "fade out", "vary"];

impl Default for PNode {
    fn default() -> Self {
        PNode::Emit(EmitParams::default())
    }
}

impl PNode {
    /// Every kind, freshly made — what the add menu and the tests walk.
    pub fn catalog() -> Vec<PNode> {
        let mut v = vec![PNode::Emit(EmitParams::default())];
        v.extend(ForceKind::ALL.iter().map(|k| PNode::Force(Force::of(*k))));
        v.push(PNode::Merge);
        v.push(PNode::Render(RenderParams::default()));
        v.push(PNode::Slider { name: String::new(), value: 1.0 });
        v
    }

    /// Stream inputs (the wires particles flow along), before any value
    /// socket.
    pub fn streams(&self) -> usize {
        match self {
            PNode::Emit(_) | PNode::Slider { .. } => 0,
            PNode::Force(_) | PNode::Render(_) => 1,
            PNode::Merge => 2,
        }
    }

    /// The parameters a value socket may drive.
    pub fn params(&self) -> &'static [&'static str] {
        match self {
            PNode::Emit(_) => EMIT_PARAMS,
            PNode::Render(_) => RENDER_PARAMS,
            PNode::Force(f) => match f {
                Force::Gravity(_) => &["strength", "direction"],
                Force::Radial(_) | Force::Vortex(_) => &["strength", "centre x", "centre y", "reach"],
                Force::Drag(_) => &["strength"],
                Force::Turbulence(_) => &["strength", "scale", "speed", "follow"],
                Force::Attractor(_) => &["strength", "centre x", "centre y", "core", "reach"],
                Force::Kill(_) => &["centre x", "centre y", "radius", "size x", "size y", "age"],
                Force::FieldLines(_) => &["speed", "follow"],
                Force::Field(_) => &["strength", "follow"],
            },
            PNode::Merge | PNode::Slider { .. } => &[],
        }
    }

    /// A drivable parameter by name.
    pub fn param_mut(&mut self, name: &str) -> Option<&mut f32> {
        Some(match (self, name) {
            (PNode::Emit(e), n) => match n {
                "centre x" => &mut e.center[0],
                "centre y" => &mut e.center[1],
                "size x" => &mut e.size[0],
                "size y" => &mut e.size[1],
                "angle" => &mut e.angle,
                "speed" => &mut e.speed,
                "speed var" => &mut e.speed_var,
                "direction" => &mut e.direction,
                "spread" => &mut e.spread,
                "normal" => &mut e.normal,
                _ => return None,
            },
            (PNode::Render(r), n) => match n {
                "brightness" => &mut r.brightness,
                "streak" => &mut r.streak,
                "stretch" => &mut r.stretch,
                "width" => &mut r.width,
                "opacity" => &mut r.opacity,
                "fade in" => &mut r.fade_in,
                "fade out" => &mut r.fade_out,
                "vary" => &mut r.vary,
                _ => return None,
            },
            (PNode::Force(f), n) => match (f, n) {
                (Force::Gravity(x), "strength") => &mut x.strength,
                (Force::Gravity(x), "direction") => &mut x.direction,
                (Force::Radial(x), "strength") => &mut x.strength,
                (Force::Radial(x), "centre x") => &mut x.center[0],
                (Force::Radial(x), "centre y") => &mut x.center[1],
                (Force::Radial(x), "reach") => &mut x.reach,
                (Force::Vortex(x), "strength") => &mut x.strength,
                (Force::Vortex(x), "centre x") => &mut x.center[0],
                (Force::Vortex(x), "centre y") => &mut x.center[1],
                (Force::Vortex(x), "reach") => &mut x.reach,
                (Force::Drag(x), "strength") => &mut x.strength,
                (Force::Turbulence(x), "strength") => &mut x.strength,
                (Force::Turbulence(x), "scale") => &mut x.scale,
                (Force::Turbulence(x), "speed") => &mut x.speed,
                (Force::Turbulence(x), "follow") => &mut x.follow,
                (Force::Attractor(x), "strength") => &mut x.strength,
                (Force::Attractor(x), "centre x") => &mut x.center[0],
                (Force::Attractor(x), "centre y") => &mut x.center[1],
                (Force::Attractor(x), "core") => &mut x.core,
                (Force::Attractor(x), "reach") => &mut x.reach,
                (Force::Kill(x), "centre x") => &mut x.center[0],
                (Force::Kill(x), "centre y") => &mut x.center[1],
                (Force::Kill(x), "radius") => &mut x.radius,
                (Force::Kill(x), "size x") => &mut x.size[0],
                (Force::Kill(x), "size y") => &mut x.size[1],
                (Force::Kill(x), "age") => &mut x.age,
                (Force::FieldLines(x), "speed") => &mut x.strength,
                (Force::FieldLines(x), "follow") => &mut x.follow,
                (Force::Field(x), "strength") => &mut x.strength,
                (Force::Field(x), "follow") => &mut x.follow,
                _ => return None,
            },
            (PNode::Merge | PNode::Slider { .. }, _) => return None,
        })
    }

    /// The value sockets, in order ("" = one taken away).
    pub fn sockets(&self) -> &[String] {
        match self {
            PNode::Emit(e) => &e.sockets,
            PNode::Render(r) => &r.sockets,
            PNode::Force(f) => f.sockets(),
            PNode::Merge | PNode::Slider { .. } => &[],
        }
    }

    pub fn sockets_mut(&mut self) -> Option<&mut Vec<String>> {
        match self {
            PNode::Emit(e) => Some(&mut e.sockets),
            PNode::Render(r) => Some(&mut r.sockets),
            PNode::Force(f) => Some(f.sockets_mut()),
            PNode::Merge | PNode::Slider { .. } => None,
        }
    }

    /// Give `param` a value socket (the first free one, else a new one at
    /// the end). False if it has one or is not drivable.
    pub fn expose(&mut self, param: &str) -> bool {
        if !self.params().contains(&param) || self.sockets().iter().any(|s| s == param) {
            return false;
        }
        let Some(v) = self.sockets_mut() else { return false };
        match v.iter_mut().find(|s| s.is_empty()) {
            Some(free) => *free = param.to_string(),
            None => v.push(param.to_string()),
        }
        true
    }

    /// Take `param`'s socket away. Its place stays (empty) unless it was
    /// the last, so the sockets after it keep their wires.
    pub fn unexpose(&mut self, param: &str) {
        if let Some(v) = self.sockets_mut() {
            for s in v.iter_mut() {
                if s == param {
                    s.clear();
                }
            }
            while v.last().is_some_and(|s| s.is_empty()) {
                v.pop();
            }
        }
    }

    /// The parameter a value socket at `port` drives.
    pub fn socket_param(&self, port: usize) -> Option<&'static str> {
        let k = port.checked_sub(self.streams())?;
        let name = self.sockets().get(k)?;
        self.params().iter().copied().find(|p| *p == name)
    }

    pub fn name(&self) -> &'static str {
        match self {
            PNode::Emit(_) => "Emit",
            PNode::Force(f) => match f.kind() {
                ForceKind::Gravity => "Gravity",
                ForceKind::Radial => "Radial",
                ForceKind::Vortex => "Vortex",
                ForceKind::Drag => "Drag",
                ForceKind::Turbulence => "Turbulence",
                ForceKind::FieldLines => "Field Lines",
                ForceKind::Kill => "Kill",
                ForceKind::Attractor => "Attractor",
                ForceKind::Field => "Image Field",
            },
            PNode::Merge => "Merge",
            PNode::Render(_) => "Render",
            PNode::Slider { .. } => "Slider",
        }
    }

    /// Socket names, in order: the streams, then a value socket for each
    /// exposed parameter ("-" for one taken away).
    pub fn inputs(&self) -> Vec<&'static str> {
        let mut v: Vec<&'static str> = match self {
            PNode::Emit(_) | PNode::Slider { .. } => vec![],
            PNode::Force(_) | PNode::Render(_) => vec!["particles"],
            PNode::Merge => vec!["a", "b"],
        };
        for k in 0..self.sockets().len() {
            v.push(self.socket_param(self.streams() + k).unwrap_or("-"));
        }
        v
    }

    /// A node just made: put whatever it is centred on at `c` (the middle
    /// of the owner's format), so it lands in the picture whatever size
    /// that is.
    pub fn seed_centre(&mut self, c: [f32; 2]) {
        match self {
            PNode::Emit(e) => e.center = c,
            PNode::Force(f) => {
                if let Some(x) = f.center_mut() {
                    *x = c;
                }
            }
            PNode::Render(r) => r.disc_center = c,
            PNode::Merge | PNode::Slider { .. } => {}
        }
    }

    pub fn topo_tag(&self) -> u64 {
        match self {
            PNode::Emit(_) => 0x51,
            PNode::Force(_) => 0x52,
            PNode::Merge => 0x53,
            PNode::Render(_) => 0x54,
            PNode::Slider { .. } => 0x55,
        }
    }
}

// ---------------------------------------------------------------------------
// The owner node
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(default))]
pub struct ParticlesParams {
    /// The node's format (see `inherit`).
    pub size: (u32, u32),
    pub inherit: bool,
    /// The tick being rendered, stamped per frame. TRANSIENT.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub time: f32,
    /// Salts every emitter's and force's own seed.
    pub seed: f32,
    /// The first frame, and how many frames are simulated before it so the
    /// picture is already full there.
    pub start: f32,
    pub preroll: f32,
    /// Simulation steps a frame (1..8): more for fast particles in tight
    /// forces.
    pub substeps: f32,
    /// Multiplies every rate and divides every Render's light: more
    /// particles, same exposure.
    pub quality: f32,
    /// How much of the light counts as alpha (0 = pure emission, added
    /// over whatever is under it; 1 = the light's own coverage, so it sits
    /// OVER a background like any other layer).
    pub alpha: f32,
    pub graph: ParticleGraph,
    /// Animated Sliders, sampled a frame each from the sim's origin
    /// (`start - preroll`), stamped by the app from the owner's curves.
    /// TRANSIENT. A sim parameter a sampled Slider drives reads its value
    /// per frame from these; past the end it holds the last.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub samples: BTreeMap<String, Vec<f32>>,
    /// A hash of the AUTHORED nodes upstream of the image inputs (params
    /// and curves, never values at a frame), stamped by the app. It joins
    /// the sim's hash, so an upstream edit re-simulates and playing never
    /// does; the sim reads the inputs' frame on screen. TRANSIENT.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub input_key: u64,
}

impl Default for ParticlesParams {
    fn default() -> Self {
        Self {
            size: (1920, 1080),
            inherit: false,
            time: 0.0,
            seed: 0.0,
            start: 1.0,
            preroll: 0.0,
            substeps: 1.0,
            quality: 1.0,
            alpha: 1.0,
            graph: ParticleGraph::default(),
            samples: BTreeMap::new(),
            input_key: 0,
        }
    }
}

const NAMES: &[&str] = &["seed", "start", "preroll", "substeps", "quality", "alpha"];

/// Fields a compile reads, clamped and finite.
fn fin(x: f32, lo: f32, hi: f32) -> f32 {
    if x.is_finite() { x.clamp(lo, hi) } else { lo }
}

/// A deterministic 0..1 for (thing, which number) — the CPU twin of the
/// shader's `rnd`, used to place field poles.
fn rnd(a: u32, k: u32) -> f32 {
    fn pcg(x: u32) -> u32 {
        let s = x.wrapping_mul(747796405).wrapping_add(2891336453);
        let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277803737);
        (w >> 22) ^ w
    }
    (pcg(a ^ pcg(k.wrapping_mul(0x9e3779b9).wrapping_add(0x85ebca6b))) >> 8) as f32 / 16777216.0
}

/// The inner graph boiled down to what the GPU reads.
#[derive(Clone, Debug, PartialEq)]
pub struct Compiled {
    /// The simulation table, `SIM_VEC4S` vec4s.
    pub sim: Vec<f32>,
    /// Hash of everything the simulation depends on (not the look).
    pub sim_hash: u64,
    /// One uniform per drawing Render, `RENDER_VEC4S` vec4s each.
    pub renders: Vec<[f32; RENDER_VEC4S * 4]>,
    /// Slots across every emitter.
    pub slots: u32,
    /// The frame the simulation starts empty at.
    pub origin: i64,
    pub substeps: u32,
    /// Animated records, a frame each (empty = nothing animates); the
    /// layout `animate` reads (see `compile_in`).
    pub anim: Vec<f32>,
    /// The proxy scale: canvas px a format px, how the image inputs map
    /// onto the sim (never part of `sim_hash`).
    pub proxy: f32,
}

impl ParticlesParams {
    pub fn names() -> &'static [&'static str] {
        NAMES
    }

    fn field(&mut self, name: &str) -> Option<&mut f32> {
        Some(match name {
            "seed" => &mut self.seed,
            "start" => &mut self.start,
            "preroll" => &mut self.preroll,
            "substeps" => &mut self.substeps,
            "quality" => &mut self.quality,
            "alpha" => &mut self.alpha,
            _ => return None,
        })
    }

    /// The graph's Sliders by name, in id order (one channel per name;
    /// two Sliders sharing a name share it). Never an owner name.
    pub fn slider_names(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for n in self.graph.nodes.values() {
            if let PNode::Slider { name, .. } = n {
                let nm = slider_name(name);
                if !NAMES.contains(&nm) && !out.iter().any(|o| o == nm) {
                    out.push(nm.to_string());
                }
            }
        }
        out
    }

    /// An owner number, or a Slider's value by its name.
    pub fn get(&self, name: &str) -> Option<f32> {
        if let Some(v) = self.clone().field(name).map(|v| *v) {
            return Some(v);
        }
        self.graph.nodes.values().find_map(|n| match n {
            PNode::Slider { name: nm, value } if slider_name(nm) == name => Some(*value),
            _ => None,
        })
    }

    /// Set an owner number, or every Slider carrying the name.
    pub fn set(&mut self, name: &str, v: f32) -> bool {
        if let Some(f) = self.field(name) {
            *f = v;
            return true;
        }
        let mut hit = false;
        for n in self.graph.nodes.values_mut() {
            if let PNode::Slider { name: nm, value } = n {
                if slider_name(nm) == name {
                    *value = v;
                    hit = true;
                }
            }
        }
        hit
    }

    /// Which image inputs the graph reads: (by the simulation — an Image
    /// Field or an emitter from an image; by a Render's colour). Only
    /// these are rendered, and only a read input makes the node slow.
    pub fn inputs_read(&self) -> ([bool; PARTICLE_INPUTS], [bool; PARTICLE_INPUTS]) {
        let (mut sim, mut look) = ([false; PARTICLE_INPUTS], [false; PARTICLE_INPUTS]);
        let at = |k: u32| (k as usize).min(PARTICLE_INPUTS - 1);
        for n in self.graph.nodes.values() {
            match n {
                PNode::Emit(e) if e.shape == EmitShape::FromImage => sim[at(e.input)] = true,
                PNode::Force(Force::Field(f)) => sim[at(f.input)] = true,
                PNode::Render(r) => {
                    if let Some(k) = r.color_from {
                        look[at(k)] = true;
                    }
                }
                _ => {}
            }
        }
        (sim, look)
    }

    /// The sim's origin frame (`start - preroll`): where samples begin.
    pub fn origin(&self) -> i64 {
        fin(self.start, -1e6, 1e6).floor() as i64 - fin(self.preroll, 0.0, 1e5).floor() as i64
    }

    /// The graph with every wired value socket resolved, and the sim
    /// records to animate: (node, [(param, slider name)]) for each node a
    /// SAMPLED Slider drives a sim parameter of. A sim parameter on a
    /// sampled Slider takes its first sample here (so the static table
    /// never moves with the playhead); a look parameter takes the Slider's
    /// value now, which the app sets per frame.
    fn resolved(&self) -> (ParticleGraph, BTreeMap<NodeId, Vec<(&'static str, String)>>) {
        let mut g = self.graph.clone();
        let mut anim: BTreeMap<NodeId, Vec<(&'static str, String)>> = BTreeMap::new();
        for ((dst, port), src) in &self.graph.edges {
            let Some(PNode::Slider { name, value }) = self.graph.nodes.get(src) else { continue };
            let Some(node) = g.nodes.get_mut(dst) else { continue };
            let Some(param) = node.socket_param(*port) else { continue };
            let name = slider_name(name).to_string();
            let look = matches!(node, PNode::Render(_));
            let sampled = self.samples.get(&name).filter(|s| !s.is_empty() && !look);
            let v = sampled.map_or(*value, |s| s[0]);
            if let Some(p) = node.param_mut(param) {
                *p = v;
            }
            if sampled.is_some() {
                anim.entry(*dst).or_default().push((param, name));
            }
        }
        (g, anim)
    }

    /// The frame being rendered, as a whole simulation step.
    pub fn frame(&self) -> i64 {
        if self.time.is_finite() { (self.time + 1e-4).floor() as i64 } else { 0 }
    }

    /// The emitter bits upstream of every node (cycles and dangling wires
    /// contribute nothing), and the emitters in table order.
    fn masks(&self) -> (BTreeMap<NodeId, u32>, Vec<NodeId>) {
        let g = &self.graph;
        let emitters: Vec<NodeId> = g
            .nodes
            .iter()
            .filter(|(_, n)| matches!(n, PNode::Emit(_)))
            .map(|(id, _)| *id)
            .take(MAX_EMITTERS)
            .collect();
        fn walk(
            g: &ParticleGraph,
            emitters: &[NodeId],
            id: NodeId,
            memo: &mut BTreeMap<NodeId, u32>,
            depth: usize,
        ) -> u32 {
            if let Some(m) = memo.get(&id) {
                return *m;
            }
            if depth > 256 {
                return 0;
            }
            let m = match g.nodes.get(&id) {
                Some(PNode::Emit(_)) => {
                    emitters.iter().position(|e| *e == id).map_or(0, |i| 1u32 << i)
                }
                Some(PNode::Force(_)) | Some(PNode::Render(_)) => g
                    .input_of(id, 0)
                    .map_or(0, |s| walk(g, emitters, s, memo, depth + 1)),
                Some(PNode::Slider { .. }) => 0,
                Some(PNode::Merge) => {
                    let a = g.input_of(id, 0).map_or(0, |s| walk(g, emitters, s, memo, depth + 1));
                    let b = g.input_of(id, 1).map_or(0, |s| walk(g, emitters, s, memo, depth + 1));
                    a | b
                }
                None => 0,
            };
            memo.insert(id, m);
            m
        }
        let mut memo = BTreeMap::new();
        for id in g.nodes.keys() {
            walk(g, &emitters, *id, &mut memo, 0);
        }
        (memo, emitters)
    }

    /// How far downstream of an emitter a node sits: forces apply in this
    /// order, so a chain Gravity -> Drag runs gravity first.
    fn depth_of(&self, id: NodeId) -> usize {
        let g = &self.graph;
        let mut best = 0;
        let mut stack = vec![(id, 0usize)];
        let mut seen = 0usize;
        while let Some((n, d)) = stack.pop() {
            seen += 1;
            if seen > 4096 || d > 256 {
                break;
            }
            best = best.max(d);
            // Stream inputs only: a value socket is not upstream flow.
            let streams = g.nodes.get(&n).map_or(0, |x| x.streams());
            for p in 0..streams {
                if let Some(s) = g.input_of(n, p) {
                    stack.push((s, d + 1));
                }
            }
        }
        best
    }

    /// Boil the graph down to the GPU's tables, the node's format its own
    /// `size`.
    pub fn compile(&self, proxy: f32) -> Compiled {
        self.compile_in(proxy, self.size)
    }

    /// The same in a full-resolution `format` (what an inheriting node
    /// resolved to): only a Frame kill reads it.
    pub fn compile_in(&self, proxy: f32, format: (u32, u32)) -> Compiled {
        let (masks, emitters) = self.masks();
        // Every value socket resolved (and which records animate).
        let (g, anim_wires) = self.resolved();
        let quality = fin(self.quality, 0.01, 64.0);
        let salt = fin(self.seed, -1e6, 1e6).floor() as i64 as u32;
        let substeps = fin(self.substeps, 1.0, 8.0).round() as u32;
        let origin = self.origin();
        let mut sim = vec![0.0f32; SIM_VEC4S * 4];
        let put = |sim: &mut Vec<f32>, vec4: usize, v: [f32; 4]| {
            sim[vec4 * 4..vec4 * 4 + 4].copy_from_slice(&v);
        };
        // Where each record went, to animate it: node -> (first vec4, how
        // to pack it again).
        let mut placed: BTreeMap<NodeId, (usize, Repack)> = BTreeMap::new();

        // Emitters: each owns a run of slots.
        let mut slots = 0u32;
        for (i, id) in emitters.iter().enumerate() {
            let Some(PNode::Emit(e)) = g.nodes.get(id) else { continue };
            let life = fin(e.life, 0.0, 1e5);
            let var = fin(e.life_var, 0.0, 1.0);
            let burst = (fin(e.burst, 0.0, 1e7) * quality).ceil();
            let every = fin(e.burst_every, 0.0, 1e6).round();
            // Burst: one block of `burst` slots per burst still alive, a
            // burst taking block (index mod blocks), so overlapping bursts
            // never steal each other's particles.
            let (rate, cap, bn) = if burst > 0.0 {
                let blocks = if every > 0.0 { (life * (1.0 + var) / every).ceil().clamp(1.0, 4096.0) } else { 1.0 };
                let room = (MAX_SLOTS - slots) as f32;
                let bn = burst.min(room);
                let blocks = blocks.min((room / bn.max(1.0)).floor()).max(if bn > 0.0 { 1.0 } else { 0.0 });
                (0.0, (bn * blocks) as u32, bn as u32)
            } else {
                let rate = fin(e.rate, 0.0, 1e7) * quality;
                let want = (rate * life * (1.0 + var)).ceil();
                (rate, (want.min((MAX_SLOTS - slots) as f32)).max(0.0) as u32, 0)
            };
            let period = if rate > 0.0 { (cap as f32 / rate).max(1e-3) } else { 1.0 };
            let first = fin(self.start, -1e6, 1e6).floor() + fin(e.burst_at, -1e5, 1e5).round();
            let seed = (fin(e.seed, -1e6, 1e6).floor() as i64 as u32)
                .wrapping_mul(7919)
                .wrapping_add(salt.wrapping_mul(104729))
                .wrapping_add(i as u32 * 31);
            let alloc = EmitAlloc { slots, cap, rate, period, bn, first, every, seed, format };
            let b = EMIT_BASE + i * EMIT_VEC4S;
            for (k, v) in emit_record(e, &alloc).iter().enumerate() {
                put(&mut sim, b + k, *v);
            }
            placed.insert(*id, (b, Repack::Emit(alloc)));
            slots += cap;
        }

        // Forces, in flow order.
        let mut forces: Vec<(usize, NodeId)> = g
            .nodes
            .iter()
            .filter(|(id, n)| matches!(n, PNode::Force(_)) && masks.get(id).copied().unwrap_or(0) != 0)
            .map(|(id, _)| (self.depth_of(*id), *id))
            .collect();
        forces.sort();
        forces.truncate(MAX_FORCES);
        let mut charges: Vec<[f32; 5]> = Vec::new();
        for (j, (_, id)) in forces.iter().enumerate() {
            let Some(PNode::Force(force)) = g.nodes.get(id) else { continue };
            let f = &force.flat();
            let seed = (fin(f.seed, -1e6, 1e6).floor() as i64 as u32)
                .wrapping_mul(7919)
                .wrapping_add(salt.wrapping_mul(104729));
            let c0 = charges.len();
            if f.kind == ForceKind::FieldLines {
                field_charges(f, seed, &mut charges);
            }
            let ctx = ForceCtx { mask: masks[id], seed, c0, charges: charges.len() - c0, format };
            let b = FORCE_BASE + j * FORCE_VEC4S;
            for (k, v) in force_record(f, &ctx).iter().enumerate() {
                put(&mut sim, b + k, *v);
            }
            placed.insert(*id, (b, Repack::Force(ctx)));
        }
        for (k, c) in charges.iter().enumerate() {
            put(&mut sim, CHARGE_BASE + 2 * k, [c[0], c[1], c[2], c[3]]);
            put(&mut sim, CHARGE_BASE + 2 * k + 1, [c[4], 0.0, 0.0, 0.0]);
        }

        // Animated records: each packed again for every sampled frame,
        // into one buffer the `animate` kernel copies from before a step.
        // Layout: (row vec4s, -, -, -), a head per record (table vec4,
        // count), then frames x row.
        let mut heads: Vec<(usize, usize, NodeId)> = Vec::new();
        for id in anim_wires.keys() {
            if let Some((b, rp)) = placed.get(id) {
                let n = match rp {
                    Repack::Emit(_) => EMIT_VEC4S,
                    Repack::Force(_) => FORCE_VEC4S,
                };
                heads.push((*b, n, *id));
            }
        }
        let frames = heads
            .iter()
            .flat_map(|(_, _, id)| anim_wires[id].iter().map(|(_, nm)| self.samples.get(nm).map_or(0, |s| s.len())))
            .max()
            .unwrap_or(0)
            .min(MAX_ANIM_FRAMES);
        let mut anim: Vec<f32> = Vec::new();
        if frames > 0 && !heads.is_empty() {
            let row: usize = heads.iter().map(|h| h.1).sum();
            anim.extend_from_slice(&[f32::from_bits(row as u32), 0.0, 0.0, 0.0]);
            for (b, n, _) in &heads {
                anim.extend_from_slice(&[f32::from_bits(*b as u32), f32::from_bits(*n as u32), 0.0, 0.0]);
            }
            for r in 0..frames {
                for (_, _, id) in &heads {
                    let mut node = g.nodes[id].clone();
                    for (param, nm) in &anim_wires[id] {
                        let sm = &self.samples[nm];
                        if let Some(p) = node.param_mut(param) {
                            *p = sm[r.min(sm.len() - 1)];
                        }
                    }
                    let rec: Vec<[f32; 4]> = match (&node, &placed[id].1) {
                        (PNode::Emit(e), Repack::Emit(a)) => emit_record(e, a).to_vec(),
                        (PNode::Force(f), Repack::Force(c)) => force_record(&f.flat(), c).to_vec(),
                        _ => Vec::new(),
                    };
                    for v in rec {
                        anim.extend_from_slice(&v);
                    }
                }
            }
        }
        let (nanim, nframes) = if anim.is_empty() { (0, 0) } else { (heads.len() as u32, frames as u32) };
        put(&mut sim, 0, [
            f32::from_bits(emitters.len() as u32),
            f32::from_bits(forces.len() as u32),
            f32::from_bits(slots),
            f32::from_bits(substeps),
        ]);
        put(&mut sim, 1, [origin as f32, 1.0 / substeps as f32, f32::from_bits(nanim), f32::from_bits(nframes)]);
        // The inputs' authored key, only when the sim reads an input.
        let key: u64 = if self.inputs_read().0.iter().any(|b| *b) { self.input_key } else { 0 };
        let sim_hash = crate::diskcache::content_hash(&[
            bytemuck::cast_slice(&sim),
            bytemuck::cast_slice(&anim),
            &key.to_le_bytes(),
        ]);

        // Renders that have something to draw.
        let look_key = self.inputs_read().1.iter().any(|b| *b);
        let mut renders = Vec::new();
        for (id, n) in &g.nodes {
            let PNode::Render(r) = n else { continue };
            let mask = masks.get(id).copied().unwrap_or(0);
            if mask == 0 || renders.len() >= MAX_RENDERS {
                continue;
            }
            // Add: light, so divided by quality (more particles, same
            // exposure). Over: plain colour times brightness; coverage is
            // `opacity`.
            let over = r.blend == RenderBlend::Over;
            let light = if over { fin(r.brightness, 0.0, 1e6) } else { fin(r.brightness, 0.0, 1e6) * 0.02 / quality };
            let mut u = [0.0f32; RENDER_VEC4S * 4];
            u[0] = 0.0; // canvas w/h: filled by the compositor
            u[1] = 0.0;
            u[2] = proxy;
            u[3] = f32::from_bits(mask);
            for c in 0..3 {
                u[4 + c] = fin(r.color[c], -1e6, 1e6) * light;
                u[8 + c] = fin(r.color_end[c], -1e6, 1e6) * light;
            }
            u[7] = light;
            u[11] = light;
            u[12] = fin(r.streak, 0.0, 1024.0) * proxy;
            u[13] = fin(r.stretch, 0.0, 100.0) * proxy;
            u[14] = (fin(r.width, 0.0, 256.0) * proxy).max(0.35);
            u[15] = fin(r.fade_in, 0.0, 1.0);
            u[16] = fin(r.fade_out, 0.0, 1.0);
            u[17] = f32::from_bits(slots);
            u[18] = fin(r.vary, 0.0, 1.0);
            u[19] = if r.occlude { 1.0 } else { 0.0 };
            u[20] = fin(r.disc_center[0], -1e6, 1e6) * proxy;
            u[21] = fin(r.disc_center[1], -1e6, 1e6) * proxy;
            u[22] = fin(r.disc_radius, 0.0, 1e6) * proxy;
            // The ramp, sorted by t, premultiplied by the light like the
            // two colours.
            let mut ramp: Vec<[f32; 4]> = r
                .ramp
                .iter()
                .take(MAX_RAMP)
                .map(|s| {
                    [fin(s[0], 0.0, 1.0), fin(s[1], -1e6, 1e6) * light, fin(s[2], -1e6, 1e6) * light, fin(s[3], -1e6, 1e6) * light]
                })
                .collect();
            ramp.sort_by(|a, b| a[0].total_cmp(&b[0]));
            u[23] = ramp.len() as f32;
            for (k, s) in ramp.iter().enumerate() {
                u[24 + 4 * k..28 + 4 * k].copy_from_slice(s);
            }
            for k in 0..4 {
                u[56 + k] = fin(r.size_life[k], 0.0, 64.0);
                u[60 + k] = fin(r.bright_life[k], 0.0, 1e3);
            }
            u[64] = if r.mode == RenderMode::Sprite { 1.0 } else { 0.0 };
            u[65] = if over { 1.0 } else { 0.0 };
            u[66] = fin(r.opacity, 0.0, 1.0);
            // The input it takes colour from, + 1 (0 = none); and the
            // inputs' authored key, so an upstream edit redraws.
            u[67] = r.color_from.map_or(0.0, |k| k.min(PARTICLE_INPUTS as u32 - 1) as f32 + 1.0);
            if look_key {
                u[68] = f32::from_bits(self.input_key as u32);
                u[69] = f32::from_bits((self.input_key >> 32) as u32);
            }
            renders.push(u);
        }
        Compiled { sim, sim_hash, renders, slots, origin, substeps, anim, proxy }
    }
}

/// Frames of animated records one node may hold (past the end the last
/// holds).
pub const MAX_ANIM_FRAMES: usize = 20_000;

/// An emitter's slot run and schedule: fixed by the static compile, so a
/// per-frame repack only moves what a socket can drive.
#[derive(Clone, Copy)]
struct EmitAlloc {
    slots: u32,
    cap: u32,
    rate: f32,
    period: f32,
    bn: u32,
    first: f32,
    every: f32,
    seed: u32,
    format: (u32, u32),
}

/// A force record's context that no socket drives.
#[derive(Clone, Copy)]
struct ForceCtx {
    mask: u32,
    seed: u32,
    c0: usize,
    charges: usize,
    format: (u32, u32),
}

/// How a placed record is packed again for a frame.
enum Repack {
    Emit(EmitAlloc),
    Force(ForceCtx),
}

fn deg(x: f32) -> f32 {
    fin(x, -1e5, 1e5).to_radians()
}

/// An emitter's table record.
fn emit_record(e: &EmitParams, a: &EmitAlloc) -> [[f32; 4]; EMIT_VEC4S] {
    // From an image: anywhere in the format, unturned (b+1 = (0, 0, w, h)).
    let img = e.shape == EmitShape::FromImage;
    let (centre, size, angle) = if img {
        ([0.0, 0.0], [a.format.0.max(1) as f32, a.format.1.max(1) as f32], 0.0)
    } else {
        (e.center, e.size, e.angle)
    };
    [
        [f32::from_bits(a.slots), f32::from_bits(a.cap), a.rate, a.period],
        [fin(centre[0], -1e6, 1e6), fin(centre[1], -1e6, 1e6), fin(size[0], 0.0, 1e6), fin(size[1], 0.0, 1e6)],
        [deg(angle), e.shape.code(), fin(e.life, 0.0, 1e5), fin(e.life_var, 0.0, 1.0)],
        [fin(e.speed, -1e5, 1e5), fin(e.speed_var, 0.0, 1.0), deg(e.direction), fin(e.spread, 0.0, 360.0).to_radians()],
        [fin(e.normal, 0.0, 1.0), fin(e.spots, 0.0, 4096.0).floor(), fin(e.spot_size, 0.0, 1.0), fin(e.clump, 0.0, 1.0)],
        [f32::from_bits(a.seed), f32::from_bits(a.bn), a.first, a.every],
        [e.input.min(PARTICLE_INPUTS as u32 - 1) as f32, 0.0, 0.0, 0.0],
    ]
}

/// A force's table record.
fn force_record(f: &Flat, c: &ForceCtx) -> [[f32; 4]; FORCE_VEC4S] {
    let field = f.kind == ForceKind::FieldLines;
    // Invert is a sign flip for the pushes that have a sign.
    let flip = f.invert && matches!(f.kind, ForceKind::Radial | ForceKind::Vortex | ForceKind::Attractor);
    let head = [
        f.kind.code(),
        f32::from_bits(c.mask),
        fin(f.strength, -1e5, 1e5) * if flip { -1.0 } else { 1.0 },
        fin(f.follow, 0.0, 1.0),
    ];
    if f.kind == ForceKind::Field {
        // b+1 = (input, potential?, -, -).
        return [
            head,
            [f.input.min(PARTICLE_INPUTS as u32 - 1) as f32, if f.field_mode == FieldMode::Potential { 1.0 } else { 0.0 }, 0.0, 0.0],
            [0.0, 0.0, 0.0, f32::from_bits(c.c0 as u32)],
            [f32::from_bits(0), 0.0, 0.0, 0.0],
        ];
    }
    if f.kind == ForceKind::Kill {
        // Kill's lanes: the region. b+1 = (centre, -, radius), b+2 = (box
        // size | age), b+3 = (-, invert, -, shape).
        let (w, h) = (c.format.0.max(1) as f32, c.format.1.max(1) as f32);
        let (centre, size) = match f.kill_shape {
            KillShape::Frame => ([w * 0.5, h * 0.5], [w, h]),
            KillShape::Age => (f.center, [fin(f.age, 0.0, 1e6), 0.0]),
            _ => (f.center, f.size),
        };
        return [
            head,
            [fin(centre[0], -1e6, 1e6), fin(centre[1], -1e6, 1e6), 0.0, fin(f.radius, 0.0, 1e6)],
            [fin(size[0], 0.0, 1e6), fin(size[1], 0.0, 1e6), 0.0, f32::from_bits(c.c0 as u32)],
            [f32::from_bits(0), if f.invert { 1.0 } else { 0.0 }, 0.0, f.kill_shape.code()],
        ];
    }
    [
        head,
        [
            fin(f.center[0], -1e6, 1e6),
            fin(f.center[1], -1e6, 1e6),
            if field {
                if f.own_pair { 1.0 } else { 0.0 }
            } else {
                deg(f.direction)
            },
            fin(f.radius, 0.0, 1e6),
        ],
        [
            if field { fin(f.strands, 0.0, 4096.0).floor() } else { fin(f.scale, 1.0, 1e6) },
            if field { fin(f.fan, 0.0, 180.0).to_radians() } else { fin(f.speed, -100.0, 100.0) },
            f32::from_bits(c.seed),
            f32::from_bits(c.c0 as u32),
        ],
        [
            f32::from_bits(c.charges as u32),
            if field {
                fin(f.sphere, 0.0, 1.0)
            } else if f.invert {
                1.0
            } else {
                0.0
            },
            if f.both_ways { 1.0 } else { 0.0 },
            if field { fin(f.foot, 0.0, 1e4) } else { 0.0 },
        ],
    ]
}

/// Place a Field Lines force's poles: `pairs` ± pairs under the ring,
/// gathered into regions, a share of them left unpaired (open lines).
fn field_charges(f: &Flat, seed: u32, out: &mut Vec<[f32; 5]>) {
    let pairs = fin(f.pairs, 0.0, 256.0).floor() as u32;
    let regions = fin(f.regions, 1.0, 256.0).floor() as u32;
    let r = fin(f.radius, 1.0, 1e6) * (1.0 - fin(f.depth, 0.0, 0.95));
    let (cx, cy) = (fin(f.center[0], -1e6, 1e6), fin(f.center[1], -1e6, 1e6));
    let sphere = fin(f.sphere, 0.0, 1.0);
    let tau = std::f32::consts::TAU;
    // A root on the unit sphere (y down the screen, z towards the eye): on
    // the limb ring when flat, anywhere at sphere 1. Plasma's `root`.
    let root = |a: u32, k: u32| -> [f32; 3] {
        let th = rnd(a, k) * tau;
        let z = (rnd(a, k + 1) * 2.0 - 1.0) * sphere;
        let rr = (1.0 - z * z).max(0.0).sqrt();
        [rr * th.cos(), -rr * th.sin(), z]
    };
    let norm = |v: [f32; 3]| -> [f32; 3] {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
        [v[0] / l, v[1] / l, v[2] / l]
    };
    let cross = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    };
    for p in 0..pairs {
        if out.len() + 2 > MAX_CHARGES {
            break;
        }
        let id = p.wrapping_mul(2654435761).wrapping_add(seed);
        let mut d = root(id, 30);
        if rnd(id, 2) < fin(f.cluster, 0.0, 1.0) {
            let reg = (rnd(id, 3) * regions as f32) as u32;
            let c = root(reg.wrapping_add(seed.wrapping_mul(31)), 20);
            // A blob about the region's centre: along the limb when flat.
            let g = (rnd(id, 5) + rnd(id, 6) - 1.0) * fin(f.region_size, 0.0, 6.3);
            let t = norm([-c[1], c[0], 0.0]);
            let gz = (rnd(id, 14) + rnd(id, 15) - 1.0) * fin(f.region_size, 0.0, 6.3) * sphere;
            let bz = cross(c, t);
            d = norm([
                c[0] * g.cos() + t[0] * g.sin() + bz[0] * gz,
                c[1] * g.cos() + t[1] * g.sin() + bz[1] * gz,
                c[2] * g.cos() + t[2] * g.sin() + bz[2] * gz,
            ]);
        }
        let sv = 1.0 + fin(f.span_var, 0.0, 1.0) * (rnd(id, 7) * 2.0 - 1.0);
        let half = fin(f.span, 0.0, 3.1) * 0.5 * sv.max(0.05);
        let q = if rnd(id, 8) < 0.5 { 1.0 } else { -1.0 };
        // The pair's axis: along the limb when flat, any way on a sphere.
        let mut t0 = [-d[1], d[0], 0.0];
        if t0[0].abs() + t0[1].abs() < 1e-4 {
            t0 = [1.0, 0.0, 0.0];
        }
        let t0 = norm(t0);
        let b0 = cross(d, t0);
        let chi = rnd(id, 16) * tau * sphere;
        let t = [0, 1, 2].map(|i| t0[i] * chi.cos() + b0[i] * chi.sin());
        let foot = |s: f32| -> [f32; 3] {
            let v = [0, 1, 2].map(|i| d[i] * half.cos() + t[i] * half.sin() * s);
            [cx + r * v[0], cy + r * v[1], r * v[2]]
        };
        let paired = rnd(id, 9) >= fin(f.open, 0.0, 1.0);
        // The link lane says where a pole's partner is in the table (+1 /
        // -1; doubled for a flat pair on the face; 0 = no partner).
        let (mut a, mut b, mut link) = (foot(-1.0), foot(1.0), 1.0);
        if paired && rnd(id, 10) < fin(f.fill, 0.0, 1.0) {
            let (pr, pa) = (r * 0.92 * rnd(id, 11).sqrt(), rnd(id, 12) * tau);
            let ax = rnd(id, 13) * tau;
            let (mx, my) = (cx + pr * pa.cos(), cy - pr * pa.sin());
            let dd = half * r;
            a = [mx - dd * ax.cos(), my - dd * ax.sin(), 0.0];
            b = [mx + dd * ax.cos(), my + dd * ax.sin(), 0.0];
            link = 2.0;
        }
        out.push([a[0], a[1], a[2], q, if paired { link } else { 0.0 }]);
        if paired {
            out.push([b[0], b[1], b[2], -q, -link]);
        }
    }
}

impl NodeDef for ParticlesParams {
    const NAME: &'static str = "Particles";
    /// Image inputs inner nodes read by index (an Image Field, an
    /// emitter "from image", a Render's colour).
    const INPUTS: usize = PARTICLE_INPUTS;
    const MASK_INPUT: Option<usize> = None;
    /// The alpha gain.
    const VEC4_SLOTS: usize = 1;

    fn topo_tag(&self) -> u64 {
        TOPO
    }

    fn pack(&self, v: &mut [f32]) {
        v[0] = fin(self.alpha, 0.0, 1e6);
    }

    fn emit(&self, e: &mut Emit) -> String {
        let slot = e.slot();
        let pos = e.pos().to_string();
        let t = e.particles_layer();
        let ink = e.fresh();
        e.line(format_args!("let {ink} = sample_px({t}, {pos});"));
        let out = e.fresh();
        e.line(format_args!(
            "let {out} = vec4f({ink}.rgb, clamp({ink}.a * P.v[{slot}u].x, 0.0, 1.0));"
        ));
        out
    }
}

// ---------------------------------------------------------------------------
// Presets
// ---------------------------------------------------------------------------

/// A graph builder: node ids from 1, laid out down the canvas.
struct Builder {
    g: ParticleGraph,
}

impl Builder {
    fn new() -> Self {
        Builder { g: ParticleGraph { next_id: 1, ..Default::default() } }
    }
    fn add(&mut self, n: PNode, at: [f32; 2]) -> NodeId {
        let id = self.g.next_id;
        self.g.next_id += 1;
        self.g.nodes.insert(id, n);
        self.g.layout.insert(id, at);
        id
    }
    fn wire(&mut self, from: NodeId, to: NodeId, port: usize) {
        self.g.edges.insert((to, port), from);
    }
    /// A chain: each node into the next's socket 0.
    fn chain(&mut self, nodes: Vec<PNode>, x: f32) -> Vec<NodeId> {
        let mut ids = Vec::new();
        for (i, n) in nodes.into_iter().enumerate() {
            let id = self.add(n, [x, i as f32 * 110.0]);
            if let Some(prev) = ids.last() {
                self.wire(*prev, id, 0);
            }
            ids.push(id);
        }
        ids
    }
}

/// A ready-made graph.
pub struct ParticlePreset {
    pub name: &'static str,
    pub hint: &'static str,
    pub build: fn() -> ParticleGraph,
}

pub const PRESETS: [ParticlePreset; 4] = [
    ParticlePreset {
        name: "fountain",
        hint: "a point spraying upwards under gravity, cooling as it falls",
        build: fountain,
    },
    ParticlePreset {
        name: "smoke",
        hint: "a soft rising column bent by turbulence",
        build: smoke,
    },
    ParticlePreset { name: "vortex", hint: "a ring of particles drawn into a spiral", build: vortex },
    ParticlePreset {
        name: "corona",
        hint: "the Plasma node's look from the parts: loops along field lines off a star's limb, streamers off the open poles",
        build: corona,
    },
];

/// The empty-node starter: one emitter, one force, one render.
pub fn starter() -> ParticleGraph {
    fountain()
}

fn fountain() -> ParticleGraph {
    let mut b = Builder::new();
    b.chain(
        vec![
            PNode::Emit(EmitParams {
                center: [960.0, 800.0],
                rate: 1500.0,
                life: 90.0,
                speed: 9.0,
                speed_var: 0.3,
                direction: 90.0,
                spread: 25.0,
                ..Default::default()
            }),
            PNode::Force(Force::Gravity(Gravity { strength: 0.15, direction: -90.0, ..Default::default() })),
            PNode::Force(Force::of(ForceKind::Drag)),
            PNode::Render(RenderParams { fade_in: 0.02, ..Default::default() }),
        ],
        0.0,
    );
    b.g
}

fn smoke() -> ParticleGraph {
    let mut b = Builder::new();
    b.chain(
        vec![
            PNode::Emit(EmitParams {
                shape: EmitShape::Line,
                center: [960.0, 900.0],
                size: [120.0, 0.0],
                rate: 3000.0,
                life: 160.0,
                speed: 2.5,
                direction: 90.0,
                spread: 20.0,
                ..Default::default()
            }),
            PNode::Force(Force::Turbulence(Turbulence {
                strength: 2.5,
                scale: 260.0,
                speed: 0.015,
                follow: 1.0,
                ..Default::default()
            })),
            PNode::Force(Force::Drag(Drag { strength: 0.02, ..Default::default() })),
            PNode::Render(RenderParams {
                color: [0.7, 0.75, 0.8],
                color_end: [0.2, 0.22, 0.25],
                brightness: 0.4,
                streak: 1.0,
                stretch: 0.5,
                width: 3.0,
                fade_in: 0.2,
                fade_out: 0.6,
                ..Default::default()
            }),
        ],
        0.0,
    );
    b.g
}

fn vortex() -> ParticleGraph {
    let mut b = Builder::new();
    b.chain(
        vec![
            PNode::Emit(EmitParams {
                shape: EmitShape::Ring,
                size: [420.0, 420.0],
                rate: 4000.0,
                life: 140.0,
                speed: 0.5,
                ..Default::default()
            }),
            PNode::Force(Force::Vortex(Vortex { strength: 0.08, reach: 0.0, ..Default::default() })),
            PNode::Force(Force::Radial(Radial { strength: -0.05, reach: 0.0, ..Default::default() })),
            PNode::Force(Force::Drag(Drag { strength: 0.03, ..Default::default() })),
            PNode::Render(RenderParams {
                color: [0.5, 0.8, 1.0],
                color_end: [0.2, 0.3, 1.0],
                brightness: 0.6,
                ..Default::default()
            }),
        ],
        0.0,
    );
    b.g
}

/// The Plasma node's corona, rebuilt: loops ride the field of pole pairs
/// sat just under the limb, the unpaired poles throw streamers, a little
/// turbulence sways them, and anything that falls back into the star dies.
fn corona() -> ParticleGraph {
    let (c, r) = ([960.0, 540.0], 300.0);
    let mut b = Builder::new();
    b.chain(
        vec![
            // Where a particle is born does not matter: the field re-homes
            // each one onto a pole (`foot`).
            PNode::Emit(EmitParams {
                shape: EmitShape::Ring,
                center: c,
                size: [r, r],
                rate: 8000.0,
                life: 170.0,
                life_var: 0.7,
                speed: 0.0,
                speed_var: 0.0,
                spread: 0.0,
                ..Default::default()
            }),
            PNode::Force(Force::FieldLines(FieldLinesParams {
                center: c,
                radius: r,
                strength: 1.2,
                follow: 1.0,
                pairs: 230.0,
                regions: 14.0,
                cluster: 0.7,
                region_size: 0.3,
                span: 0.2,
                span_var: 0.8,
                depth: 0.01,
                open: 0.36,
                foot: 3.0,
                strands: 12.0,
                fan: 125.0,
                sphere: 1.0,
                own_pair: true,
                seed: 3.0,
                ..Default::default()
            })),
            PNode::Force(Force::Turbulence(Turbulence {
                // Slow: a particle keeps the push it was given, so a field
                // that changes within a line's travel time reads as a
                // ripple along the line rather than a sway of it.
                strength: 0.07,
                scale: 500.0,
                speed: 0.002,
                follow: 1.0,
                ..Default::default()
            })),
            PNode::Render(RenderParams {
                color: [1.0, 0.36, 0.06],
                color_end: [1.0, 0.24, 0.03],
                brightness: 0.7,
                streak: 7.0,
                stretch: 0.0,
                width: 1.2,
                fade_in: 0.06,
                fade_out: 0.55,
                vary: 0.9,
                occlude: true,
                disc_center: c,
                disc_radius: r,
                ..Default::default()
            }),
        ],
        0.0,
    );
    b.g
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with(g: ParticleGraph) -> ParticlesParams {
        ParticlesParams { graph: g, ..Default::default() }
    }

    #[test]
    fn every_name_reads_and_writes() {
        let mut p = ParticlesParams::default();
        for (i, n) in ParticlesParams::names().iter().enumerate() {
            let v = i as f32 + 0.5;
            assert!(p.set(n, v), "{n}");
            assert_eq!(p.get(n), Some(v));
        }
        assert!(!p.set("nope", 1.0));
    }

    #[test]
    fn the_look_does_not_touch_the_sim() {
        let a = with(fountain());
        let mut b = a.clone();
        for n in b.graph.nodes.values_mut() {
            if let PNode::Render(r) = n {
                r.color = [0.0, 1.0, 0.0];
                r.streak = 40.0;
            }
        }
        b.time = 50.0;
        assert_eq!(a.compile(1.0).sim_hash, b.compile(1.0).sim_hash);
        assert_ne!(a.compile(1.0).renders, b.compile(1.0).renders);
        // Proxy scales the drawing, never the simulation.
        assert_eq!(a.compile(1.0).sim_hash, a.compile(0.5).sim_hash);
        // Nor does anything over life.
        let mut d = a.clone();
        for n in d.graph.nodes.values_mut() {
            if let PNode::Render(r) = n {
                r.ramp = vec![[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0]];
                r.size_life = [0.0, 2.0, 2.0, 0.0];
            }
        }
        assert_eq!(a.compile(1.0).sim_hash, d.compile(1.0).sim_hash);
        // An emitter edit does.
        let mut c = a.clone();
        if let Some(PNode::Emit(e)) = c.graph.nodes.get_mut(&1) {
            e.speed += 1.0;
        }
        assert_ne!(a.compile(1.0).sim_hash, c.compile(1.0).sim_hash);
    }

    #[test]
    fn forces_act_on_what_flows_through_them() {
        // Two emitters; gravity on the first only, a merge, drag on both.
        let mut b = Builder::new();
        let e1 = b.add(PNode::Emit(EmitParams::default()), [0.0, 0.0]);
        let e2 = b.add(PNode::Emit(EmitParams::default()), [200.0, 0.0]);
        let g = b.add(PNode::Force(Force::of(ForceKind::Gravity)), [0.0, 100.0]);
        let m = b.add(PNode::Merge, [100.0, 200.0]);
        let d = b.add(PNode::Force(Force::of(ForceKind::Drag)), [100.0, 300.0]);
        let r = b.add(PNode::Render(RenderParams::default()), [100.0, 400.0]);
        b.wire(e1, g, 0);
        b.wire(g, m, 0);
        b.wire(e2, m, 1);
        b.wire(m, d, 0);
        b.wire(d, r, 0);
        let p = with(b.g);
        let (masks, em) = p.masks();
        assert_eq!(em, vec![e1, e2]);
        assert_eq!(masks[&g], 0b01);
        assert_eq!(masks[&d], 0b11);
        assert_eq!(masks[&r], 0b11);
        let c = p.compile(1.0);
        // Gravity runs before drag.
        let kind = |j: usize| c.sim[(FORCE_BASE + j * FORCE_VEC4S) * 4];
        assert_eq!(kind(0), ForceKind::Gravity.code());
        assert_eq!(kind(1), ForceKind::Drag.code());
        assert_eq!(c.renders.len(), 1);
    }

    /// `invert` flips Radial (pull in) and Vortex (clockwise), and is a
    /// no-op on the strength of every other kind.
    #[test]
    fn invert_flips_the_pushes_that_have_a_sign() {
        let strength = |kind: ForceKind, invert: bool| {
            let mut b = Builder::new();
            let e = b.add(PNode::Emit(EmitParams::default()), [0.0, 0.0]);
            let mut force = Force::of(kind);
            match &mut force {
                Force::Radial(x) => x.pull = invert,
                Force::Vortex(x) => x.clockwise = invert,
                Force::Attractor(x) => x.push = invert,
                _ => {}
            }
            let f = b.add(PNode::Force(force), [0.0, 100.0]);
            let r = b.add(PNode::Render(RenderParams::default()), [0.0, 200.0]);
            b.wire(e, f, 0);
            b.wire(f, r, 0);
            with(b.g).compile(1.0).sim[FORCE_BASE * 4 + 2]
        };
        for k in [ForceKind::Radial, ForceKind::Vortex, ForceKind::Attractor] {
            assert!(strength(k, false) > 0.0);
            assert_eq!(strength(k, true), -strength(k, false), "{k:?}");
        }
        assert_eq!(strength(ForceKind::Gravity, true), strength(ForceKind::Gravity, false));
        // A fresh Radial / Vortex reaches everywhere.
        assert_eq!(Radial::default().reach, 0.0);
        assert_eq!(Vortex::default().reach, 0.0);
        let a = Attractor::default();
        assert_eq!((a.reach, a.core), (0.0, 40.0));
        // Kill keeps its code: the kernel's if-chain matches on it.
        assert_eq!(ForceKind::Kill.code(), 6.0);
        assert_eq!(ForceKind::Attractor.code(), 7.0);
    }

    /// A Kill's region rides the record's spare lanes: the shape in b+3.w,
    /// a box's size (or the age) in b+2.xy, a Frame the node's format.
    #[test]
    fn kill_shapes_pack_into_the_record() {
        let pack = |f: Kill| {
            let mut b = Builder::new();
            let e = b.add(PNode::Emit(EmitParams::default()), [0.0, 0.0]);
            let k = b.add(PNode::Force(Force::Kill(f)), [0.0, 100.0]);
            b.wire(e, k, 0);
            let p = ParticlesParams { size: (640, 360), ..with(b.g) };
            let s = p.compile(1.0).sim;
            let v = |i: usize| -> [f32; 4] { s[(FORCE_BASE + i) * 4..(FORCE_BASE + i) * 4 + 4].try_into().unwrap() };
            (v(0), v(1), v(2), v(3))
        };
        let kill = Kill::default();
        let (a, b1, _, d) = pack(kill.clone());
        assert_eq!(a[0], ForceKind::Kill.code());
        assert_eq!((b1[3], d[1], d[3]), (280.0, 0.0, 0.0), "circle: radius, kill inside");
        let (_, b1, c, d) =
            pack(Kill { shape: KillShape::Box, center: [10.0, 20.0], size: [30.0, 40.0], invert: true, ..kill.clone() });
        assert_eq!((b1[0], b1[1], c[0], c[1], d[1], d[3]), (10.0, 20.0, 30.0, 40.0, 1.0, 1.0));
        let (_, b1, c, d) = pack(Kill { shape: KillShape::Frame, ..kill.clone() });
        assert_eq!((b1[0], b1[1], c[0], c[1], d[3]), (320.0, 180.0, 640.0, 360.0, 2.0), "the node's own format");
        let (_, _, c, d) = pack(Kill { shape: KillShape::Age, age: 12.0, ..kill });
        assert_eq!((c[0], d[3]), (12.0, 3.0));
    }

    /// A burst holds a block of slots per burst still alive, and ignores
    /// the rate.
    #[test]
    fn a_burst_holds_a_block_per_live_burst() {
        let slots = |e: EmitParams| with(chain1(e)).compile(1.0).slots;
        let base = EmitParams { burst: 100.0, life: 30.0, life_var: 0.0, rate: 1e6, ..Default::default() };
        assert_eq!(slots(base.clone()), 100, "once: one block");
        assert_eq!(slots(EmitParams { burst_every: 10.0, ..base.clone() }), 300, "three bursts overlap");
        assert_eq!(slots(EmitParams { burst_every: 100.0, ..base }), 100);
    }

    fn chain1(e: EmitParams) -> ParticleGraph {
        let mut b = Builder::new();
        let id = b.add(PNode::Emit(e), [0.0, 0.0]);
        let r = b.add(PNode::Render(RenderParams::default()), [0.0, 100.0]);
        b.wire(id, r, 0);
        b.g
    }

    /// The ramp is sorted, capped and premultiplied; life curves land in
    /// their own vec4s.
    #[test]
    fn the_ramp_and_life_curves_pack() {
        let mut p = with(fountain());
        for n in p.graph.nodes.values_mut() {
            if let PNode::Render(r) = n {
                r.ramp = (0..12).rev().map(|k| [k as f32 / 11.0, 1.0, 0.5, 0.25]).collect();
                r.size_life = [1.0, 2.0, 3.0, 4.0];
                r.bright_life = [0.5, 0.5, 0.5, 9.0];
            }
        }
        let u = p.compile(1.0).renders[0];
        let light = u[7];
        assert_eq!(u[23], MAX_RAMP as f32);
        let ts: Vec<f32> = (0..MAX_RAMP).map(|k| u[24 + 4 * k]).collect();
        assert!(ts.windows(2).all(|w| w[0] <= w[1]), "sorted: {ts:?}");
        assert!((u[25] - light).abs() < 1e-9 && (u[26] - 0.5 * light).abs() < 1e-9);
        assert_eq!(&u[56..64], &[1.0, 2.0, 3.0, 4.0, 0.5, 0.5, 0.5, 9.0]);
    }

    /// A kind switch keeps the strength (between pushes), the centre and
    /// the reach; everything else is the new kind's defaults.
    #[test]
    fn a_kind_switch_carries_strength_centre_and_reach() {
        let r = Force::Radial(Radial { strength: 0.7, center: [10.0, 20.0], reach: 300.0, pull: true, ..Default::default() });
        let Force::Attractor(a) = r.convert(ForceKind::Attractor) else { panic!() };
        assert_eq!((a.strength, a.center, a.reach, a.core, a.push), (0.7, [10.0, 20.0], 300.0, 40.0, false));
        let Force::Kill(k) = r.convert(ForceKind::Kill) else { panic!() };
        assert_eq!((k.center, k.radius), ([10.0, 20.0], Kill::default().radius));
        let Force::Drag(d) = r.convert(ForceKind::Drag) else { panic!() };
        assert_eq!(d.strength, Drag::default().strength, "a share is not an acceleration");
        assert_eq!(r.convert(ForceKind::Radial), r);
    }

    /// The old flat shape loads into the per-kind record and packs the
    /// same table; the new shape round-trips.
    #[cfg(feature = "serde")]
    #[test]
    fn the_old_flat_force_shape_still_loads() {
        let old = r#"{"Force": {"kind": "Radial", "strength": -0.3, "center": [1.0, 2.0], "radius": 50.0, "invert": true}}"#;
        let n: PNode = serde_json::from_str(old).unwrap();
        assert_eq!(n, PNode::Force(Force::Radial(Radial { strength: -0.3, center: [1.0, 2.0], reach: 50.0, pull: true, ..Default::default() })));
        let n: PNode = serde_json::from_str(r#"{"Force": {"kind": "Kill", "kill_shape": "Frame"}}"#).unwrap();
        let PNode::Force(Force::Kill(k)) = n else { panic!() };
        assert_eq!((k.shape, k.radius), (KillShape::Frame, 300.0));
        // Missing fields take the flat struct's defaults, as they always did.
        let n: PNode = serde_json::from_str(r#"{"Force": {"kind": "Vortex"}}"#).unwrap();
        let PNode::Force(Force::Vortex(v)) = n else { panic!() };
        assert_eq!(v.reach, 300.0);
        for f in ForceKind::ALL.map(Force::of) {
            let j = serde_json::to_string(&PNode::Force(f.clone())).unwrap();
            assert_eq!(serde_json::from_str::<PNode>(&j).unwrap(), PNode::Force(f.clone()), "{j}");
            // Every record packs exactly as its old flat self.
            let back: Force = Force::from(f.flat());
            assert_eq!(back, f);
        }
    }

    #[test]
    fn a_preset_shifts_and_a_fresh_node_seeds_its_centre() {
        let mut g = corona();
        g.shift([-320.0, -180.0]);
        for n in g.nodes.values() {
            match n {
                PNode::Emit(e) => assert_eq!(e.center, [640.0, 360.0]),
                PNode::Force(Force::FieldLines(f)) => assert_eq!(f.center, [640.0, 360.0]),
                PNode::Render(r) => assert_eq!(r.disc_center, [640.0, 360.0]),
                _ => {}
            }
        }
        for mut n in PNode::catalog() {
            n.seed_centre([10.0, 20.0]);
            match &mut n {
                PNode::Emit(e) => assert_eq!(e.center, [10.0, 20.0]),
                PNode::Force(f) => assert!(f.center_mut().is_none_or(|c| *c == [10.0, 20.0])),
                PNode::Render(r) => assert_eq!(r.disc_center, [10.0, 20.0]),
                PNode::Merge | PNode::Slider { .. } => {}
            }
        }
    }

    /// A Slider wired into a value socket drives that parameter; the
    /// socket list keeps its places when one goes; an animated Slider on
    /// a sim parameter packs a record a frame and the static table never
    /// moves with its current value.
    #[test]
    fn a_slider_drives_a_socket_and_animates_through_the_table() {
        let mut b = Builder::new();
        let e = b.add(PNode::Emit(EmitParams::default()), [0.0, 0.0]);
        let mut grav = PNode::Force(Force::of(ForceKind::Gravity));
        assert!(grav.expose("direction") && grav.expose("strength"));
        assert!(!grav.expose("strength"), "once");
        assert!(!grav.expose("nope"));
        assert_eq!(grav.inputs(), vec!["particles", "direction", "strength"]);
        let f = b.add(grav, [0.0, 100.0]);
        let s = b.add(PNode::Slider { name: "g".into(), value: 0.7 }, [100.0, 100.0]);
        let r = b.add(PNode::Render(RenderParams::default()), [0.0, 200.0]);
        b.wire(e, f, 0);
        b.wire(s, f, 2); // strength
        b.wire(f, r, 0);
        let mut p = with(b.g);
        assert_eq!(p.slider_names(), vec!["g".to_string()]);
        assert_eq!(p.get("g"), Some(0.7));
        let c = p.compile(1.0);
        assert_eq!(c.sim[FORCE_BASE * 4 + 2], 0.7, "the slider drives strength");
        assert!(c.anim.is_empty());
        // Taking "direction" away keeps strength on socket 2.
        if let Some(n) = p.graph.nodes.get_mut(&f) {
            n.unexpose("direction");
            assert_eq!(n.inputs(), vec!["particles", "-", "strength"]);
        }
        assert_eq!(p.compile(1.0).sim[FORCE_BASE * 4 + 2], 0.7);
        // Sampled: a record a frame, the first in the static table.
        p.samples.insert("g".into(), vec![0.0, 0.25, 0.5]);
        let c = p.compile(1.0);
        assert_eq!(c.sim[FORCE_BASE * 4 + 2], 0.0);
        assert_eq!(c.sim[4 + 2].to_bits(), 1, "one animated record");
        assert_eq!(c.sim[4 + 3].to_bits(), 3, "three frames");
        let row = FORCE_VEC4S;
        let at = |k: usize| c.anim[(2 + k * row) * 4 + 2];
        assert_eq!((at(0), at(1), at(2)), (0.0, 0.25, 0.5));
        // The slider's value now (which the app sets per frame) does not
        // touch the sim.
        p.set("g", 9.0);
        assert_eq!(p.compile(1.0).sim_hash, c.sim_hash);
        // A Render's look follows the value now instead.
        if let Some(n) = p.graph.nodes.get_mut(&r) {
            n.expose("brightness");
        }
        b = Builder { g: p.graph.clone() };
        b.wire(s, r, 1);
        let p2 = ParticlesParams { graph: b.g, ..p.clone() };
        let c2 = p2.compile(1.0);
        assert_eq!(c2.sim_hash, c.sim_hash);
        assert!((c2.renders[0][7] - 9.0 * 0.02).abs() < 1e-6);
    }

    /// A graph that reads an image input says so, is slow (its input is a
    /// pass of its own), gets that input as a fused subtree in the plan —
    /// not through a filter stage — and its authored key moves the sim
    /// only when the SIM reads it.
    #[test]
    fn an_image_input_is_read_planned_and_keyed() {
        use crate::graph::{Graph, NodeKind};
        let mut b = Builder::new();
        let e = b.add(PNode::Emit(EmitParams { shape: EmitShape::FromImage, input: 2, ..Default::default() }), [0.0, 0.0]);
        let r = b.add(PNode::Render(RenderParams { color_from: Some(1), ..Default::default() }), [0.0, 100.0]);
        b.wire(e, r, 0);
        let p = with(b.g);
        assert_eq!(p.inputs_read(), ([false, false, true, false], [false, true, false, false]));
        assert_eq!(crate::cost::speed_of(&NodeKind::Particles(p.clone())), crate::cost::Speed::Slow);
        assert_eq!(crate::cost::speed_of(&NodeKind::Particles(with(fountain()))), crate::cost::Speed::Fast);
        let keyed = ParticlesParams { input_key: 5, ..p.clone() };
        assert_ne!(p.compile(1.0).sim_hash, keyed.compile(1.0).sim_hash, "the sim reads input 2");
        let plan = |staged: bool| {
            let mut g = Graph::default();
            g.nodes.insert(1, NodeKind::Particles(p.clone()));
            g.nodes.insert(2, NodeKind::read(0, ""));
            if staged {
                g.nodes.insert(3, NodeKind::Blur(Default::default()));
                g.edges.insert((3, 0), 2);
                g.edges.insert((1, 2), 3);
            } else {
                g.edges.insert((1, 2), 2);
            }
            g.view = Some(1);
            crate::codegen::generate(&g).particle_inputs
        };
        let fused = plan(false);
        assert_eq!(fused.len(), 1);
        assert_eq!(fused[0].1.iter().map(|(k, _)| *k).collect::<Vec<_>>(), vec![2], "input 1 is unwired");
        assert!(plan(true).is_empty(), "a stage upstream: left out, reads black");
    }

    #[test]
    fn quality_is_not_an_exposure() {
        let a = with(fountain());
        let b = ParticlesParams { quality: 4.0, ..a.clone() };
        let (ca, cb) = (a.compile(1.0), b.compile(1.0));
        assert!(cb.slots > ca.slots * 3);
        let la = ca.renders[0][7] * ca.slots as f32;
        let lb = cb.renders[0][7] * cb.slots as f32;
        assert!((la / lb - 1.0).abs() < 0.01, "{la} vs {lb}");
    }

    #[test]
    fn a_cycle_or_a_dangling_wire_is_harmless() {
        let mut b = Builder::new();
        let f1 = b.add(PNode::Force(Force::default()), [0.0, 0.0]);
        let f2 = b.add(PNode::Force(Force::default()), [0.0, 0.0]);
        b.wire(f1, f2, 0);
        b.wire(f2, f1, 0);
        b.g.edges.insert((99, 0), 1234);
        let c = with(b.g).compile(1.0);
        assert_eq!(c.slots, 0);
        assert!(c.renders.is_empty());
    }

    #[test]
    fn nonsense_never_reaches_the_shader() {
        let mut g = fountain();
        if let Some(PNode::Emit(e)) = g.nodes.get_mut(&1) {
            e.rate = f32::NAN;
            e.center = [f32::INFINITY, 0.0];
        }
        let p = ParticlesParams { quality: f32::NAN, start: f32::NAN, ..with(g) };
        let c = p.compile(1.0);
        assert_eq!(c.slots, 0);
        // A NaN start clamps to the low end: finite, just early.
        assert!(c.origin == -1_000_000 && c.sim[4].is_finite() && c.sim[5].is_finite());
        assert!(c.renders.iter().flatten().enumerate().all(|(i, x)| i % (RENDER_VEC4S * 4) == 3 || i % (RENDER_VEC4S * 4) == 17 || x.is_finite()));
    }

    #[test]
    fn field_poles_are_paired_unless_open() {
        let f = Flat { pairs: 10.0, open: 0.0, ..Force::of(ForceKind::FieldLines).flat() };
        let mut v = Vec::new();
        field_charges(&f, 1, &mut v);
        assert_eq!(v.len(), 20);
        assert!(v.iter().map(|c| c[3]).sum::<f32>().abs() < 1e-6, "balanced");
        assert!(v.iter().all(|c| c[2] == 0.0), "flat unless on a sphere");
        let f = Flat { open: 1.0, ..f };
        let mut v = Vec::new();
        field_charges(&f, 1, &mut v);
        assert_eq!(v.len(), 10);
    }

    #[test]
    fn every_preset_draws() {
        for p in PRESETS {
            let c = with((p.build)()).compile(1.0);
            assert!(c.slots > 0, "{}", p.name);
            assert_eq!(c.renders.len(), 1, "{}", p.name);
        }
    }
}
