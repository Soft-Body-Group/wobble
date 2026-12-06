//! Blur: a separable gaussian, sigma in pixels, H then V over one scratch
//! texture.
//!
//! A wide gaussian is band-limited, so it does not need every pixel: each
//! axis first runs a chain of 4:1 reductions ALONG THAT AXIS (a 16-tap
//! gaussian each), and the blur gathers from the coarsest one its sigma can
//! use, taking the reductions' own variance off its kernel. Weights come
//! from the true distance to each coarse sample, so the result is smooth at
//! full resolution, and no size needs more than about 64 taps (until the
//! coarsest level runs out, past sigma 512). The reductions that a frame's
//! sigma does not need return at once.

use crate::codegen::Emit;
use crate::cost::Speed;
use crate::nodes::stage::{Bind, Dispatch, Pass, StageCx, StageDef, StageProgram, TexFormat, TexSpec, Wired};
use crate::nodes::NodeDef;

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BlurParams {
    /// Gaussian sigma in output pixels.
    pub size: f32,
    /// Which pipe it sits in: wired a MATTE it filters the coverage and
    /// gives a matte (`NodeKind::follows_pipe`). Kept true to its input by
    /// the app (`EditorGraph::connect_out`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub matte: bool,
    /// Sigma down the picture, read only with `xy`.
    #[cfg_attr(feature = "serde", serde(default = "default_size_y"))]
    pub size_y: f32,
    /// Separate sizes across (`size`) and down (`size_y`). A uniform like
    /// the sizes: each pass already takes its own sigma.
    #[cfg_attr(feature = "serde", serde(default))]
    pub xy: bool,
}

impl Default for BlurParams {
    fn default() -> Self {
        Self { size: 10.0, matte: false, size_y: 10.0, xy: false }
    }
}

#[cfg(feature = "serde")]
fn default_size_y() -> f32 {
    BlurParams::default().size_y
}

/// Reduced copies per axis: 1/4, 1/16 and 1/64.
pub const LEVELS: usize = 3;
/// Sigma from which the first level is used; each next one at four times it.
const FIRST: f32 = 8.0;
/// Texels beyond the picture at each end of a reduced copy, holding the
/// edge: the reduction's own kernel would smear the interior into a plain
/// clamp there.
const PAD: u32 = 3;
/// The reduction kernel's sigma, in source texels.
const REDUCE_SIGMA: f32 = 2.4;

/// A reduced axis: how many texels level `k` (1-based) has, guards included.
fn reduced(len: u32, k: usize) -> u32 {
    (0..k).fold(len, |l, _| l.div_ceil(4)) + 2 * PAD
}

/// The variance, in full-res px^2, the reductions down to level `k` have
/// already put in: of the 16 taps actually used, not of the ideal kernel.
fn variance(k: usize) -> f32 {
    let (mut m, mut w) = (0.0, 0.0);
    for j in -8..8 {
        let d = j as f32 + 0.5;
        let g = (-d * d / (2.0 * REDUCE_SIGMA * REDUCE_SIGMA)).exp();
        m += g * d * d;
        w += g;
    }
    (0..k).map(|i| m / w * 16f32.powi(i as i32)).sum()
}

/// The reduction, shared by both pixel types.
macro_rules! reduce_body {
    () => {
        r#"
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    if (R.on == 0.0) { return; }
    let dims = textureDimensions(dst);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let hi = vec2i(textureDimensions(src)) - 1;
    let dir = vec2i(R.dir);
    let along = dot(vec2i(gid.xy), dir);
    let across = vec2i(gid.xy) * (vec2i(1) - dir);
    // A 4:1 cell's centre falls between its source texels 1 and 2.
    let first = (along - 3) * 4 + 1 + i32(R.src_pad) - 7;
    var acc = PX(0.0);
    var wsum = 0.0;
    for (var j = 0; j < 16; j = j + 1) {
        let d = f32(j) - 7.5;
        let w = exp(-d * d / (2.0 * 2.4 * 2.4));
        acc += px(textureLoad(src, clamp(across + dir * (first + j), vec2i(0), hi), 0)) * w;
        wsum += w;
    }
    textureStore(dst, gid.xy, px_out(acc / wsum));
}
"#
    };
}

/// One 4:1 reduction along one axis.
pub const REDUCE_WGSL: &str = concat!(
    r#"
struct Reduce { dir: vec2f, src_pad: f32, on: f32 }
@group(0) @binding(0) var<uniform> R: Reduce;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba16float, write>;
"#,
    crate::nodes::stage::px_rgba!(),
    reduce_body!()
);

/// [`REDUCE_WGSL`] on ONE channel.
pub const ONE_REDUCE_WGSL: &str = concat!(
    r#"
struct Reduce { dir: vec2f, src_pad: f32, on: f32 }
@group(0) @binding(0) var<uniform> R: Reduce;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var dst: texture_storage_2d<r16float, write>;
"#,
    crate::nodes::stage::px_one!(),
    reduce_body!()
);

/// The pass body, shared by the plain and the modulated module: each
/// defines `mod_at(p)` (1.0, or the modulate matte at `p`) and the bindings.
macro_rules! blur_body {
    () => {
        r#"
fn tap(k: i32, q: vec2i) -> PX {
    switch k {
        case 1: { return px(textureLoad(l1, clamp(q, vec2i(0), vec2i(textureDimensions(l1)) - 1), 0)); }
        case 2: { return px(textureLoad(l2, clamp(q, vec2i(0), vec2i(textureDimensions(l2)) - 1), 0)); }
        default: { return px(textureLoad(l3, clamp(q, vec2i(0), vec2i(textureDimensions(l3)) - 1), 0)); }
    }
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let dims = vec2i(textureDimensions(dst));
    if (gid.x >= u32(dims.x) || gid.y >= u32(dims.y)) { return; }
    let p = vec2i(gid.xy);
    let sigma = B.sigma * mod_at(p);
    // Under a twentieth of a pixel the kernel is the centre tap: skip the
    // walk, which is most of a modulated frame where the matte is black.
    if (sigma < 0.05) {
        textureStore(dst, gid.xy, px_out(px(textureLoad(src, p, 0))));
        return;
    }
    let dir = vec2i(B.dir);
    var acc = PX(0.0);
    var wsum = 0.0;
    // Four sigma, not three: over a bright enough highlight the cut at
    // three is a visible square.
    if (sigma < 8.0) {
        let r = i32(ceil(sigma * 4.0));
        for (var i = -r; i <= r; i = i + 1) {
            let w = exp(-f32(i * i) / (2.0 * sigma * sigma));
            acc += px(textureLoad(src, clamp(p + dir * i, vec2i(0), dims - 1), 0)) * w;
            wsum += w;
        }
    } else {
        var k = 1;
        var step = 4.0;
        var v = B.v1;
        if (sigma >= 128.0) { k = 3; step = 64.0; v = B.v3; }
        else if (sigma >= 32.0) { k = 2; step = 16.0; v = B.v2; }
        let s = sqrt(sigma * sigma - v) / step;
        let r = min(i32(ceil(s * 4.0)), 256);
        // Where this pixel's centre falls on the level, in texel indices.
        let c = (f32(dot(p, dir)) + 0.5) / step + 2.5;
        let c0 = i32(floor(c + 0.5));
        let across = p * (vec2i(1) - dir);
        for (var i = c0 - r; i <= c0 + r; i = i + 1) {
            let d = f32(i) - c;
            let w = exp(-d * d / (2.0 * s * s));
            acc += tap(k, across + dir * i) * w;
            wsum += w;
        }
    }
    textureStore(dst, gid.xy, px_out(acc / wsum));
}
"#
    };
}

/// One pass, run twice: `dir` picks the axis.
pub const WGSL: &str = concat!(
    r#"
struct BlurParams { dir: vec2f, sigma: f32, v1: f32, v2: f32, v3: f32, _p0: f32, _p1: f32 }
@group(0) @binding(0) var<uniform> B: BlurParams;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var l1: texture_2d<f32>;
@group(0) @binding(3) var l2: texture_2d<f32>;
@group(0) @binding(4) var l3: texture_2d<f32>;
@group(0) @binding(5) var dst: texture_storage_2d<rgba16float, write>;
fn mod_at(p: vec2i) -> f32 { return 1.0; }
"#,
    crate::nodes::stage::px_rgba!(),
    blur_body!()
);

/// The same pass with the MODULATE matte bound: sigma scales by its
/// coverage at the pixel. Separable, so each pass uses the sigma at its
/// OWN pixel — exact where the matte is flat, and where it has a hard edge
/// the vertical pass gathers rows the horizontal one blurred by their own
/// amounts (faint vertical streaks of the sharper side). A pyramid pick
/// would not streak, but costs a pyramid whether the matte varies or not.
pub const MOD_WGSL: &str = concat!(
    r#"
struct BlurParams { dir: vec2f, sigma: f32, v1: f32, v2: f32, v3: f32, _p0: f32, _p1: f32 }
@group(0) @binding(0) var<uniform> B: BlurParams;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var l1: texture_2d<f32>;
@group(0) @binding(3) var l2: texture_2d<f32>;
@group(0) @binding(4) var l3: texture_2d<f32>;
@group(0) @binding(5) var dst: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var modt: texture_2d<f32>;
fn mod_at(p: vec2i) -> f32 { return clamp(textureLoad(modt, p, 0).x, 0.0, 1.0); }
"#,
    crate::nodes::stage::px_rgba!(),
    blur_body!()
);

/// [`WGSL`] on ONE channel: a matte's blur.
pub const ONE_WGSL: &str = concat!(
    r#"
struct BlurParams { dir: vec2f, sigma: f32, v1: f32, v2: f32, v3: f32, _p0: f32, _p1: f32 }
@group(0) @binding(0) var<uniform> B: BlurParams;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var l1: texture_2d<f32>;
@group(0) @binding(3) var l2: texture_2d<f32>;
@group(0) @binding(4) var l3: texture_2d<f32>;
@group(0) @binding(5) var dst: texture_storage_2d<r16float, write>;
fn mod_at(p: vec2i) -> f32 { return 1.0; }
"#,
    crate::nodes::stage::px_one!(),
    blur_body!()
);

/// [`MOD_WGSL`] on ONE channel.
pub const ONE_MOD_WGSL: &str = concat!(
    r#"
struct BlurParams { dir: vec2f, sigma: f32, v1: f32, v2: f32, v3: f32, _p0: f32, _p1: f32 }
@group(0) @binding(0) var<uniform> B: BlurParams;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var l1: texture_2d<f32>;
@group(0) @binding(3) var l2: texture_2d<f32>;
@group(0) @binding(4) var l3: texture_2d<f32>;
@group(0) @binding(5) var dst: texture_storage_2d<r16float, write>;
@group(0) @binding(6) var modt: texture_2d<f32>;
fn mod_at(p: vec2i) -> f32 { return clamp(textureLoad(modt, p, 0).x, 0.0, 1.0); }
"#,
    crate::nodes::stage::px_one!(),
    blur_body!()
);

impl NodeDef for BlurParams {
    const NAME: &'static str = "Blur";
    /// Image, then the matte — and on a blur the matte MODULATES: half
    /// coverage is half the blur. A mix-back mask (half sharp, half fully
    /// blurred, a double exposure) is not offered; it is never what a blur
    /// wants, and the port that was it now does this.
    const INPUTS: usize = 2;
    const MASK_INPUT: Option<usize> = None;
    const MOD_INPUT: Option<usize> = Some(1);
    /// Sigma lives in the pass's own uniform, not the shared block.
    const VEC4_SLOTS: usize = 0;

    /// Constant: a Blur's shader never changes shape.
    fn topo_tag(&self) -> u64 {
        5
    }

    fn pack(&self, _: &mut [f32]) {}

    fn emit(&self, e: &mut Emit) -> String {
        e.stage_result()
    }
}

/// The whole chain: `a` reduced along x, blurred into `b`, that reduced
/// along y, blurred into `out`.
fn chain(canvas: (u32, u32), reduce: &'static str, blur: &'static str, out: &str, modulated: bool) -> StageProgram {
    let (w, h) = canvas;
    let mut textures = vec![TexSpec::full("b")];
    let mut passes = Vec::with_capacity(2 * (LEVELS + 1));
    for (axis, label, reduce_label, from, to) in
        [("h", "blur-h", "blur-reduce-h", "a", "b"), ("v", "blur-v", "blur-reduce-v", "b", out)]
    {
        let name = |k: usize| format!("{axis}{k}");
        for k in 1..=LEVELS {
            let (tw, th) = if axis == "h" { (reduced(w, k), h) } else { (w, reduced(h, k)) };
            textures.push(TexSpec::sized(&name(k), tw, th, TexFormat::Rgba16Float));
            let src = if k == 1 { from.to_string() } else { name(k - 1) };
            passes.push(Pass {
                label: reduce_label,
                wgsl: reduce,
                binds: vec![Bind::Uniform, Bind::Tex(src), Bind::Storage(name(k))],
                dispatch: Dispatch::Pixels(name(k)),
                uniform_floats: 4,
            });
        }
        let mut binds = vec![Bind::Uniform, Bind::Tex(from.into())];
        binds.extend((1..=LEVELS).map(|k| Bind::Tex(name(k))));
        binds.push(Bind::Storage(to.into()));
        if modulated {
            binds.push(Bind::Tex("aux0".into()));
        }
        passes.push(Pass { label, wgsl: blur, binds, dispatch: Dispatch::Pixels(to.into()), uniform_floats: 8 });
    }
    StageProgram { textures, passes, result: out.into() }
}

impl StageDef for BlurParams {
    /// The modulate matte, only when wired: unwired, there is no extra
    /// subtree to render.
    fn aux_ports(&self, wired: Wired) -> Vec<usize> {
        Self::MOD_INPUT.filter(|m| wired.has(*m)).into_iter().collect()
    }

    /// V goes back into `a`, which is what downstream samples.
    fn program(&self, canvas: (u32, u32), wired: Wired) -> StageProgram {
        let modulated = Self::MOD_INPUT.is_some_and(|m| wired.has(m));
        chain(canvas, REDUCE_WGSL, if modulated { MOD_WGSL } else { WGSL }, "a", modulated)
    }

    /// A matte: V into a second single-channel scratch (`a` is the
    /// four-channel subtree render, which a one-channel pass cannot write
    /// back into).
    fn program_one_channel(&self, canvas: (u32, u32), wired: Wired) -> Option<StageProgram> {
        let modulated = Self::MOD_INPUT.is_some_and(|m| wired.has(m));
        let mut p =
            chain(canvas, ONE_REDUCE_WGSL, if modulated { ONE_MOD_WGSL } else { ONE_WGSL }, "c", modulated);
        p.textures.push(TexSpec::full("c"));
        Some(p.one_channel())
    }

    fn uniforms(&self, pass: usize, cx: &StageCx) -> Vec<f32> {
        // Sigma is pixels: scale with the proxy.
        let across = pass <= LEVELS;
        let size = if across || !self.xy { self.size } else { self.size_y };
        let sigma = size.max(0.0) * cx.proxy_scale;
        let dir = if across { [1.0, 0.0] } else { [0.0, 1.0] };
        let k = pass % (LEVELS + 1);
        if k < LEVELS {
            // Needed when sigma (the most any pixel can take) reaches the
            // level made here.
            let on = (sigma >= FIRST * 4f32.powi(k as i32)) as u32 as f32;
            let src_pad = if k == 0 { 0.0 } else { PAD as f32 };
            vec![dir[0], dir[1], src_pad, on]
        } else {
            vec![dir[0], dir[1], sigma, variance(1), variance(2), variance(3), 0.0, 0.0]
        }
    }

    fn speed(&self) -> Speed {
        Speed::Slow
    }
}
