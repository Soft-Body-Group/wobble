//! Diffusion Blur: the average of several blurs, each a fixed multiple of
//! the size of the one before (120, 60, 30, 15… px). A sharp core with a
//! long soft tail, in three numbers: the simple sibling of Diffuse, which
//! models mist.
//!
//! **No blur is actually run.** The picture goes down a pyramid once and
//! back up once; level `i` read back at full size IS a near-gaussian of a
//! known variance ([`variance`]). A blur of any sigma is then a mix of the
//! two levels either side of it (variance-matched), so the average of N
//! blurs collapses into ONE weight per level ([`weights`]), and eight
//! 500 px blurs cost what one 5 px blur does. Level -1 is the picture
//! itself, so every control runs continuously down to "untouched".
//!
//! The down filter is the 6-tap binomial a side (aliases far less than a
//! 2x2 box, so a moving highlight does not shimmer) and the way up is a
//! bilinear fetch under a tent, level by level, so no level shows its grid.

use crate::codegen::Emit;
use crate::cost::Speed;
use crate::nodes::stage::{Bind, Dispatch, Pass, StageCx, StageDef, StageProgram, TexSpec, Wired};
use crate::nodes::NodeDef;

/// Channel prefix for the keyable numbers (`diffblur.<name>` on
/// `Channel::Custom`, the Planet precedent).
pub const PREFIX: &str = "diffblur.";

/// The most blurs averaged.
pub const MAX_BLURS: f32 = 12.0;

/// How the average is combined with the picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DiffusionBlurMode {
    /// Replaces the picture by `mix`: the light is spread, none is added.
    #[default]
    Blur,
    /// Added on top, scaled by `mix`: a glow.
    Glow,
}

impl DiffusionBlurMode {
    pub const ALL: [DiffusionBlurMode; 2] = [DiffusionBlurMode::Blur, DiffusionBlurMode::Glow];
    pub fn name(self) -> &'static str {
        match self {
            DiffusionBlurMode::Blur => "blur",
            DiffusionBlurMode::Glow => "glow (add)",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(default))]
pub struct DiffusionBlurParams {
    /// The WIDEST blur's sigma, output pixels.
    pub size: f32,
    /// How many blurs are averaged. Fractional: the last (smallest) one
    /// fades in, so it can be keyed.
    pub blurs: f32,
    /// Each blur is this many times the one before it.
    pub growth: f32,
    /// How much of the average is used.
    pub mix: f32,
    pub mode: DiffusionBlurMode,
}

impl Default for DiffusionBlurParams {
    fn default() -> Self {
        Self { size: 100.0, blurs: 6.0, growth: 2.0, mix: 1.0, mode: DiffusionBlurMode::default() }
    }
}

const NAMES: &[&str] = &["size", "blurs", "growth", "mix"];

impl DiffusionBlurParams {
    /// Every keyable number's name (after [`PREFIX`]).
    pub fn names() -> &'static [&'static str] {
        NAMES
    }

    fn field(&mut self, name: &str) -> Option<&mut f32> {
        Some(match name {
            "size" => &mut self.size,
            "blurs" => &mut self.blurs,
            "growth" => &mut self.growth,
            "mix" => &mut self.mix,
            _ => return None,
        })
    }

    pub fn get(&self, name: &str) -> Option<f32> {
        self.clone().field(name).map(|v| *v)
    }

    pub fn set(&mut self, name: &str, v: f32) -> bool {
        self.field(name).map(|f| *f = v).is_some()
    }

    /// The sigmas averaged and each one's share, widest first; the shares
    /// sum to 1.
    pub fn sigmas(&self) -> Vec<(f32, f32)> {
        let n = self.blurs.clamp(1.0, MAX_BLURS);
        let growth = self.growth.max(1.0);
        (0..n.ceil() as i32)
            .map(|k| (self.size.max(0.0) * growth.powi(-k), (n - k as f32).min(1.0) / n))
            .collect()
    }
}

/// Octaves in the pyramid: down to a texel or so on the short side. Level
/// `i` is the canvas shifted right `i + 1` times.
pub fn levels(w: u32, h: u32) -> usize {
    (w.min(h).max(1).ilog2() as usize).clamp(1, 12)
}

/// The variance, in output pixels squared and per axis, of level `i` read
/// back at full size: a down of 1.25 source texels squared (the 6-tap
/// binomial) and an up of 0.6875 coarse ones (bilinear 0.1875, tent 0.5) at
/// every level, which telescopes to `4 (4^(i+1) - 1) / 3`.
pub fn variance(i: usize) -> f32 {
    4.0 * (4f32.powi(i as i32 + 1) - 1.0) / 3.0
}

/// One weight per level, and the picture's own first: `out[0]` is the
/// picture, `out[i + 1]` is level `i`. They sum to 1. A blur wider than the
/// top level is the top level.
pub fn weights(sigmas: &[(f32, f32)], n: usize) -> Vec<f32> {
    let var = |k: usize| if k == 0 { 0.0 } else { variance(k - 1) };
    let mut out = vec![0.0; n + 1];
    for &(sigma, share) in sigmas {
        let v = sigma * sigma;
        match (1..=n).find(|&k| var(k) >= v) {
            Some(k) => {
                let t = (v - var(k - 1)) / (var(k) - var(k - 1));
                out[k - 1] += share * (1.0 - t);
                out[k] += share * t;
            }
            None => out[n] += share,
        }
    }
    out
}

/// Half size through the [1 5 10 10 5 1]/32 binomial a side: three bilinear
/// fetches a side, nine in all.
pub const DOWN_WGSL: &str = r#"
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var dst: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let dims = textureDimensions(dst);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let uv = (vec2f(gid.xy) + 0.5) / vec2f(dims);
    // The outer pair of taps, 1.5 and 2.5 texels out at 5 : 1.
    let d = (5.0 / 3.0) / vec2f(textureDimensions(src));
    let m = vec2f(-d.x, d.y);
    var o = textureSampleLevel(src, samp, uv, 0.0) * 0.390625;
    o += (textureSampleLevel(src, samp, uv + vec2f(d.x, 0.0), 0.0)
        + textureSampleLevel(src, samp, uv - vec2f(d.x, 0.0), 0.0)
        + textureSampleLevel(src, samp, uv + vec2f(0.0, d.y), 0.0)
        + textureSampleLevel(src, samp, uv - vec2f(0.0, d.y), 0.0)) * 0.1171875;
    o += (textureSampleLevel(src, samp, uv + d, 0.0)
        + textureSampleLevel(src, samp, uv - d, 0.0)
        + textureSampleLevel(src, samp, uv + m, 0.0)
        + textureSampleLevel(src, samp, uv - m, 0.0)) * 0.03515625;
    textureStore(dst, gid.xy, o);
}
"#;

/// A bilinear fetch under a 3x3 tent of the level above.
macro_rules! tent_fn {
    () => {
        r#"
fn tent(uv: vec2f) -> vec4f {
    let ts = 1.0 / vec2f(textureDimensions(upper));
    var t = textureSampleLevel(upper, samp, uv, 0.0) * 4.0;
    t += textureSampleLevel(upper, samp, uv + ts * vec2f(-1.0,  0.0), 0.0) * 2.0;
    t += textureSampleLevel(upper, samp, uv + ts * vec2f( 1.0,  0.0), 0.0) * 2.0;
    t += textureSampleLevel(upper, samp, uv + ts * vec2f( 0.0, -1.0), 0.0) * 2.0;
    t += textureSampleLevel(upper, samp, uv + ts * vec2f( 0.0,  1.0), 0.0) * 2.0;
    t += textureSampleLevel(upper, samp, uv + ts * vec2f(-1.0, -1.0), 0.0);
    t += textureSampleLevel(upper, samp, uv + ts * vec2f( 1.0, -1.0), 0.0);
    t += textureSampleLevel(upper, samp, uv + ts * vec2f(-1.0,  1.0), 0.0);
    t += textureSampleLevel(upper, samp, uv + ts * vec2f( 1.0,  1.0), 0.0);
    return t / 16.0;
}
"#
    };
}

/// This level's share plus the sum of everything above it. `own` scales
/// the level, `above` what came from over it: the top level has nothing
/// there, and a level nothing above is weighted skips the fetches.
pub const UP_WGSL: &str = concat!(
    r#"
struct DU { own: f32, above: f32, _p0: f32, _p1: f32 }
@group(0) @binding(0) var<uniform> P: DU;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var mip: texture_2d<f32>;
@group(0) @binding(3) var upper: texture_2d<f32>;
@group(0) @binding(4) var dst: texture_storage_2d<rgba16float, write>;
"#,
    tent_fn!(),
    r#"
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let dims = textureDimensions(dst);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    var acc = textureLoad(mip, gid.xy, 0) * P.own;
    if (P.above != 0.0) { acc += tent((vec2f(gid.xy) + 0.5) / vec2f(dims)); }
    textureStore(dst, gid.xy, acc);
}
"#
);

/// Full size: the picture's own share of the average, plus the pyramid's,
/// then mixed with (or added to) the picture.
pub const COMP_WGSL: &str = concat!(
    r#"
struct DC { own: f32, mixv: f32, glow: f32, _p: f32 }
@group(0) @binding(0) var<uniform> P: DC;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var orig: texture_2d<f32>;
@group(0) @binding(3) var upper: texture_2d<f32>;
@group(0) @binding(4) var dst: texture_storage_2d<rgba16float, write>;
"#,
    tent_fn!(),
    r#"
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    let dims = textureDimensions(dst);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let base = textureLoad(orig, gid.xy, 0);
    var avg = base;
    // All of it the picture's own: nothing to fetch, exactly the input.
    if (P.own < 1.0) { avg = base * P.own + tent((vec2f(gid.xy) + 0.5) / vec2f(dims)); }
    var o = mix(base, avg, P.mixv);
    if (P.glow != 0.0) { o = vec4f(base.rgb + avg.rgb * P.mixv, base.a); }
    textureStore(dst, gid.xy, o);
}
"#
);

impl NodeDef for DiffusionBlurParams {
    const NAME: &'static str = "Diffusion Blur";
    /// Image, then the mask.
    const INPUTS: usize = 2;
    const MASK_INPUT: Option<usize> = Some(1);
    /// Every param lives in the pyramid's own uniforms.
    const VEC4_SLOTS: usize = 0;

    /// Constant: every param is a uniform; the chain's shape depends on the
    /// canvas alone.
    fn topo_tag(&self) -> u64 {
        0xD1FF_B100
    }

    fn pack(&self, _: &mut [f32]) {}

    fn emit(&self, e: &mut Emit) -> String {
        let v = e.stage_result();
        e.masked_stage(Self::MASK_INPUT, v)
    }
}

impl StageDef for DiffusionBlurParams {
    fn program(&self, canvas: (u32, u32), _wired: Wired) -> StageProgram {
        let n = levels(canvas.0, canvas.1);
        let mip = |i: usize| format!("mip{i}");
        // The top level has nothing above it: its own mip stands in for the
        // unused binding (the uniform gates it off).
        let up = |i: usize| format!("up{i}");
        let mut textures = vec![TexSpec::full("b")];
        let mut passes = Vec::with_capacity(2 * n + 1);
        for i in 0..n {
            textures.push(TexSpec::level(&mip(i), i as u32 + 1));
            textures.push(TexSpec::level(&up(i), i as u32 + 1));
            passes.push(Pass {
                label: "diffblur-down",
                wgsl: DOWN_WGSL,
                binds: vec![
                    Bind::Sampler,
                    Bind::Tex(if i == 0 { "a".into() } else { mip(i - 1) }),
                    Bind::Storage(mip(i)),
                ],
                dispatch: Dispatch::Pixels(mip(i)),
                uniform_floats: 0,
            });
        }
        for i in (0..n).rev() {
            passes.push(Pass {
                label: "diffblur-up",
                wgsl: UP_WGSL,
                binds: vec![
                    Bind::Uniform,
                    Bind::Sampler,
                    Bind::Tex(mip(i)),
                    Bind::Tex(if i + 1 < n { up(i + 1) } else { mip(i) }),
                    Bind::Storage(up(i)),
                ],
                dispatch: Dispatch::Pixels(up(i)),
                uniform_floats: 4,
            });
        }
        passes.push(Pass {
            label: "diffblur-comp",
            wgsl: COMP_WGSL,
            binds: vec![
                Bind::Uniform,
                Bind::Sampler,
                Bind::Tex("a".into()),
                Bind::Tex(up(0)),
                Bind::Storage("b".into()),
            ],
            dispatch: Dispatch::Pixels("b".into()),
            uniform_floats: 4,
        });
        StageProgram { textures, passes, result: "b".into() }
    }

    fn uniforms(&self, pass: usize, cx: &StageCx) -> Vec<f32> {
        let n = levels(cx.canvas.0, cx.canvas.1);
        if pass < n {
            return Vec::new();
        }
        // Sizes are pixels: scale with the proxy.
        let scaled = Self { size: self.size * cx.proxy_scale, ..*self };
        let w = weights(&scaled.sigmas(), n);
        if pass < 2 * n {
            let i = 2 * n - 1 - pass;
            let above = w[i + 2..].iter().any(|v| *v > 0.0);
            vec![w[i + 1], above as u32 as f32, 0.0, 0.0]
        } else {
            // Exactly 1 when nothing above is weighted, whatever the sum of
            // the shares rounded to: that is the shader's "untouched".
            let own = if w[1..].iter().any(|v| *v > 0.0) { w[0].min(0.999_999) } else { 1.0 };
            let glow = (self.mode == DiffusionBlurMode::Glow) as u32 as f32;
            vec![own, self.mix, glow, 0.0]
        }
    }

    fn speed(&self) -> Speed {
        Speed::Slow
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shares_of_every_blur_sum_to_one_and_keep_the_variance() {
        for p in [
            DiffusionBlurParams::default(),
            DiffusionBlurParams { size: 0.0, ..Default::default() },
            DiffusionBlurParams { size: 37.0, blurs: 3.4, growth: 1.6, ..Default::default() },
            DiffusionBlurParams { size: 5000.0, blurs: 1.0, growth: 2.0, ..Default::default() },
        ] {
            let s = p.sigmas();
            let w = weights(&s, 10);
            assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-5, "{w:?}");
            let top = variance(9);
            let want: f32 = s.iter().map(|(v, k)| (v * v).min(top) * k).sum();
            let got: f32 = w.iter().enumerate().skip(1).map(|(k, v)| variance(k - 1) * v).sum();
            assert!((want - got).abs() <= want * 1e-3 + 1e-3, "{want} vs {got}");
        }
    }

    /// The last blur fades in: no jump as the count crosses a whole number.
    #[test]
    fn a_fractional_count_is_continuous() {
        let at = |blurs| weights(&DiffusionBlurParams { blurs, ..Default::default() }.sigmas(), 10);
        for (a, b) in at(4.0).iter().zip(at(4.001)) {
            assert!((a - b).abs() < 1e-3);
        }
    }

    #[test]
    fn size_zero_is_all_picture() {
        let w = weights(&DiffusionBlurParams { size: 0.0, ..Default::default() }.sigmas(), 8);
        assert!((w[0] - 1.0).abs() < 1e-5 && w[1..].iter().all(|v| *v == 0.0));
    }

    #[test]
    fn uniform_spans_match_the_passes() {
        let p = DiffusionBlurParams::default();
        for canvas in [(1u32, 1u32), (300, 200), (2048, 1080)] {
            let prog = p.program(canvas, Wired(&[true, false]));
            let cx = StageCx { canvas, proxy_scale: 1.0, frame: 0.0, fps: 24.0, passes: prog.passes.len() };
            for (i, pass) in prog.passes.iter().enumerate() {
                assert_eq!(pass.binds.contains(&Bind::Uniform), pass.uniform_floats > 0);
                assert_eq!(p.uniforms(i, &cx).len(), pass.uniform_floats, "pass {i} {}", pass.label);
            }
        }
    }
}
