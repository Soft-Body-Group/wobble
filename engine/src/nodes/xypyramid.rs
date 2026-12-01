//! The Glow pyramid with a size per axis, for Glow and Diffuse.
//!
//! Octave `i` of the plain pyramid is a blur of `2^(i+1)` px both ways. With
//! two sizes it keeps that along the axis with the LARGER one (u) and is
//! `2^(i+1) * ratio` along the other (v), where `ratio` is smaller over
//! larger, and no narrower than a pixel. So each level has its own cell size
//! per axis: u halves every level, v halves only once its octave is wider
//! than a pixel. At ratio 1 that is the plain pyramid; at 0 v is never
//! touched and the result is a streak.
//!
//! Sizes are uniforms, so the textures hold the worst case: level `i` is
//! `long / 2^(i+1)` by `long`, `long` being the canvas's longer side (which
//! axis is u is a uniform too, so a key may carry one size past the other).
//! A pass writes the cells in use and returns at once on the rest. This is
//! why the two sizes are a switch on the node: the plain pyramid is a third
//! of the memory's worth of one level of this.

use crate::nodes::stage::{Bind, Dispatch, Pass, TexFormat, TexSpec};

/// Both passes' uniform, in floats.
pub const FLOATS: usize = 12;

/// One level's grid: cell size in px and cells in use, per axis (u, v).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid {
    pub cell: [f32; 2],
    pub n: [f32; 2],
}

/// The sizes resolved for a canvas: which axis is u, and every level.
#[derive(Clone, Debug)]
pub struct Grids {
    /// u is the picture's y.
    pub swap: bool,
    /// The larger size, which is what the octave weights are picked by.
    pub size: f32,
    pub levels: Vec<Grid>,
}

impl Grids {
    pub fn new(canvas: (u32, u32), x: f32, y: f32, n: usize) -> Self {
        let (x, y) = (x.max(0.0), y.max(0.0));
        let swap = y > x;
        let (big, small) = if swap { (y, x) } else { (x, y) };
        let ratio = if big > 1e-6 { small / big } else { 1.0 };
        let len = if swap { (canvas.1, canvas.0) } else { canvas };
        let levels = (0..n)
            .map(|i| {
                let u = 2f32.powi(i as i32 + 1);
                let v = (u * ratio).max(1.0);
                // One cell past the edge, so a bilinear read at the last
                // pixel never meets a cell nobody wrote.
                let cells = |len: u32, t: f32| (len as f32 / t).ceil() + 1.0;
                Grid { cell: [u, v], n: [cells(len.0, u), cells(len.1, v)] }
            })
            .collect();
        Self { swap, size: big, levels }
    }

    fn swap(&self) -> f32 {
        self.swap as u32 as f32
    }

    /// Level `i`'s downsample. `head` is the node's own four floats.
    pub fn down(&self, i: usize, canvas: (u32, u32), head: [f32; 4]) -> Vec<f32> {
        let d = self.levels[i];
        let len = if self.swap { (canvas.1, canvas.0) } else { canvas };
        let s = match i {
            0 => Grid { cell: [1.0, 1.0], n: [len.0 as f32, len.1 as f32] },
            _ => self.levels[i - 1],
        };
        let mut v = head.to_vec();
        v.extend([d.cell[0] / s.cell[0], d.cell[1] / s.cell[1], s.n[0], s.n[1]]);
        // Only the first level reads the picture, so only it can be turned.
        v.extend([d.n[0], d.n[1], if i == 0 { self.swap() } else { 0.0 }, 0.0]);
        v
    }

    /// Level `i`'s upsample.
    pub fn up(&self, i: usize, weight: f32) -> Vec<f32> {
        let d = self.levels[i];
        let last = i + 1 >= self.levels.len();
        let u = if last { d } else { self.levels[i + 1] };
        vec![
            weight,
            if last { 0.0 } else { 1.0 },
            d.n[0],
            d.n[1],
            u.cell[0] / d.cell[0],
            u.cell[1] / d.cell[1],
            u.n[0],
            u.n[1],
            0.0,
            0.0,
            0.0,
            0.0,
        ]
    }

    /// The comp pass's four: pixels to level-0 cells, and whether to turn.
    pub fn comp(&self) -> [f32; 4] {
        let c = self.levels[0].cell;
        [1.0 / c[0], 1.0 / c[1], self.swap(), 0.0]
    }
}

/// The levels' textures, `mip<i>` and `up<i>`.
pub fn textures(canvas: (u32, u32), n: usize) -> Vec<TexSpec> {
    let long = canvas.0.max(canvas.1);
    (0..n)
        .flat_map(|i| {
            let (w, h) = (long.div_ceil(2 << i) + 1, long + 1);
            ["mip", "up"].map(|p| TexSpec::sized(&format!("{p}{i}"), w, h, TexFormat::Rgba16Float))
        })
        .collect()
}

/// Down the chain from `src`, then back up, in the order the plain pyramid
/// runs them.
pub fn passes(src: &str, n: usize, down: &'static str, up: &'static str) -> Vec<Pass> {
    let mip = |i: usize| format!("mip{i}");
    let upn = |i: usize| format!("up{i}");
    let mut out = Vec::with_capacity(2 * n);
    for i in 0..n {
        let from = if i == 0 { src.to_string() } else { mip(i - 1) };
        out.push(Pass {
            label: down,
            wgsl: DOWN_WGSL,
            binds: vec![Bind::Uniform, Bind::Sampler, Bind::Tex(from), Bind::Storage(mip(i))],
            dispatch: Dispatch::Pixels(mip(i)),
            uniform_floats: FLOATS,
        });
    }
    for i in (0..n).rev() {
        let upper = if i + 1 < n { upn(i + 1) } else { mip(i) };
        out.push(Pass {
            label: up,
            wgsl: UP_WGSL,
            binds: vec![
                Bind::Uniform,
                Bind::Sampler,
                Bind::Tex(mip(i)),
                Bind::Tex(upper),
                Bind::Storage(upn(i)),
            ],
            dispatch: Dispatch::Pixels(upn(i)),
            uniform_floats: FLOATS,
        });
    }
    out
}

/// The plain pyramid's 13-tap downsample with its taps spread by how much
/// each axis shrinks: not at all along an axis this level does not reduce.
/// `mode` 0 passes rgba, 1 makes alpha 1, 2 also keys the highlights, 3
/// keeps what 2 made (positive, alpha 1).
pub const DOWN_WGSL: &str = r#"
struct XD {
    threshold: f32, knee: f32, mode: f32, _p0: f32,
    ratio: vec2f, src_n: vec2f,
    n: vec2f, swap: f32, _p1: f32,
}
@group(0) @binding(0) var<uniform> P: XD;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var src: texture_2d<f32>;
@group(0) @binding(3) var dst: texture_storage_2d<rgba16float, write>;

fn highlights(c: vec3f) -> vec3f {
    let br = max(c.r, max(c.g, c.b));
    let kn = max(P.knee, 1e-4);
    let soft = clamp(br - P.threshold + kn, 0.0, 2.0 * kn);
    let quad = soft * soft / (4.0 * kn);
    return c * max(max(quad, br - P.threshold), 0.0) / max(br, 1e-4);
}

// `t` in source cells; nothing past the cells in use is ever read.
fn at(t: vec2f) -> vec4f {
    let c = clamp(t, vec2f(0.5), P.src_n - 0.5);
    let uv = select(c, c.yx, P.swap != 0.0) / vec2f(textureDimensions(src));
    return textureSampleLevel(src, samp, uv, 0.0);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    if (f32(gid.x) >= P.n.x || f32(gid.y) >= P.n.y) { return; }
    let dims = textureDimensions(dst);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let o = (vec2f(gid.xy) + 0.5) * P.ratio;
    let s = P.ratio - 1.0;
    var c = at(o) * 0.125;
    c += (at(o + s * vec2f(-2.0, 2.0)) + at(o + s * vec2f(2.0, 2.0))
        + at(o + s * vec2f(-2.0, -2.0)) + at(o + s * vec2f(2.0, -2.0))) * 0.03125;
    c += (at(o + s * vec2f(0.0, 2.0)) + at(o + s * vec2f(-2.0, 0.0))
        + at(o + s * vec2f(2.0, 0.0)) + at(o + s * vec2f(0.0, -2.0))) * 0.0625;
    c += (at(o + s * vec2f(-1.0, 1.0)) + at(o + s * vec2f(1.0, 1.0))
        + at(o + s * vec2f(-1.0, -1.0)) + at(o + s * vec2f(1.0, -1.0))) * 0.125;
    if (P.mode != 0.0) { c.a = 1.0; }
    if (P.mode == 2.0) { c = vec4f(highlights(c.rgb), 1.0); }
    if (P.mode >= 2.0) { c = max(c, vec4f(0.0)); }
    textureStore(dst, gid.xy, c);
}
"#;

/// The tent upsample, spread the same way, plus this level's octave.
pub const UP_WGSL: &str = r#"
struct XU {
    weight: f32, has_upper: f32, n: vec2f,
    ratio: vec2f, upper_n: vec2f,
    _p: vec4f,
}
@group(0) @binding(0) var<uniform> P: XU;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var mip: texture_2d<f32>;
@group(0) @binding(3) var upper: texture_2d<f32>;
@group(0) @binding(4) var dst: texture_storage_2d<rgba16float, write>;

fn at(t: vec2f) -> vec4f {
    let c = clamp(t, vec2f(0.5), P.upper_n - 0.5);
    return textureSampleLevel(upper, samp, c / vec2f(textureDimensions(upper)), 0.0);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    if (f32(gid.x) >= P.n.x || f32(gid.y) >= P.n.y) { return; }
    let dims = textureDimensions(dst);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    var acc = textureLoad(mip, gid.xy, 0) * P.weight;
    if (P.has_upper != 0.0) {
        let o = (vec2f(gid.xy) + 0.5) / P.ratio;
        let s = P.ratio - 1.0;
        var t = at(o) * 4.0;
        t += (at(o + s * vec2f(-1.0, 0.0)) + at(o + s * vec2f(1.0, 0.0))
            + at(o + s * vec2f(0.0, -1.0)) + at(o + s * vec2f(0.0, 1.0))) * 2.0;
        t += at(o + s * vec2f(-1.0, -1.0)) + at(o + s * vec2f(1.0, -1.0))
            + at(o + s * vec2f(-1.0, 1.0)) + at(o + s * vec2f(1.0, 1.0));
        acc += t / 16.0;
    }
    textureStore(dst, gid.xy, acc);
}
"#;

/// Where a comp pass reads the halo, plain and turned: `halo_uv(p, dims)`.
/// Spliced in front of the node's comp body.
macro_rules! halo_plain {
    () => {
        "fn halo_uv(p: vec2f, dims: vec2f) -> vec2f { return p / dims; }\n"
    };
}
macro_rules! halo_xy {
    ($tex:literal) => {
        concat!(
            "fn halo_uv(p: vec2f, dims: vec2f) -> vec2f {\n",
            "    let q = select(p, p.yx, P.map.z != 0.0) * P.map.xy;\n",
            "    return q / vec2f(textureDimensions(",
            $tex,
            "));\n}\n"
        )
    };
}
pub(crate) use {halo_plain, halo_xy};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_cell_in_use_fits_its_texture() {
        for canvas in [(256, 256), (1920, 1080), (1080, 1920), (33, 700), (8, 4)] {
            let n = crate::nodes::glow::levels(canvas.0, canvas.1);
            let tex = textures(canvas, n);
            for (x, y) in [(60.0, 60.0), (500.0, 0.0), (0.0, 500.0), (100.0, 70.0), (0.0, 0.0), (3.0, 500.0)] {
                for (i, g) in Grids::new(canvas, x, y, n).levels.iter().enumerate() {
                    let (w, h) = tex[2 * i].size.unwrap();
                    assert!(g.n[0] <= w as f32 && g.n[1] <= h as f32, "{canvas:?} {x} {y} level {i}");
                }
            }
        }
    }

    #[test]
    fn equal_sizes_halve_both_axes_and_a_zero_one_stays() {
        let g = Grids::new((256, 256), 40.0, 40.0, 5);
        assert!(g.levels.iter().all(|l| l.cell[0] == l.cell[1]));
        let g = Grids::new((256, 256), 40.0, 0.0, 5);
        assert!(!g.swap && g.levels.iter().all(|l| l.cell[1] == 1.0));
        assert!(Grids::new((256, 256), 1.0, 40.0, 5).swap);
    }
}
