//! Sphere: a latlong picture wrapped round a ball.
//!
//! The Planet node's disc (centre and radius in canvas pixels, pose, spin,
//! limb darkening, the az/el light) with a PICTURE on it instead of its own
//! noise: the equirect on input 0 — a planet map, a Noise or a Planet drawn
//! as a latlong, anything.
//!
//! **The mapping is a planet map's** (`planet::latlong_px`, seen from
//! outside: an Env reads the same picture from inside, the other way round),
//! turned so that with no rotation the middle of the picture faces the
//! viewer, its right is the sphere's right and its top row is the north
//! pole. Seen from outside, nothing is mirrored.
//!
//! **It fuses.** The latlong's subtree is re-evaluated at the looked-up
//! position (`Emit::input_at`, the Env pattern): no pass, no texture, cyan.
//! A picture is minified on the ball (hard, at the limb) and there is no mip
//! to read, so each pixel averages `samples` x `samples` points of its own
//! footprint: one copy of the code in one loop, whatever the count, and the
//! input's cost times the taps. Every number is a uniform.

use crate::codegen::Emit;
use crate::nodes::NodeDef;

const TOPO: u64 = 0x5F_E7E0_0000;

/// The latlong.
pub const IMAGE_INPUT: usize = 0;

/// Channel prefix for the keyable numbers (`sphere.<name>` on
/// `Channel::Custom`, the Planet precedent).
pub const PREFIX: &str = "sphere.";

/// The most samples a side.
pub const MAX_SAMPLES: u32 = 4;

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(default))]
pub struct SphereParams {
    /// The node's format (see `inherit`): the frame the ball is drawn in,
    /// not the latlong's.
    pub size: (u32, u32),
    /// Take the comp's canvas instead of `size`.
    pub inherit: bool,
    /// The tick being rendered, stamped per frame like a Planet's. TRANSIENT.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub time: f32,
    /// The disc, canvas pixels.
    pub center: [f32; 2],
    pub radius: f32,
    /// Edge softness, pixels.
    pub edge: f32,
    /// The pose, Euler degrees (Camera3D's).
    pub rotate: [f32; 3],
    /// Turn about the sphere's own axis, degrees a frame.
    pub spin: f32,
    /// Samples a side across a pixel, 1..=4.
    pub samples: u32,
    /// Stops on the result (2^x).
    pub exposure: f32,
    /// Limb darkening: 0 = flat, 1 = black at the limb.
    pub limb: f32,
    /// How much a light shades the disc (0 = self-lit, 1 = lit only from
    /// `light_az`/`light_el`).
    pub light: f32,
    /// The night side's floor under that light.
    pub ambient: f32,
    /// The light's direction, degrees: azimuth round from the viewer
    /// (positive = from the right), elevation up.
    pub light_az: f32,
    pub light_el: f32,
}

impl Default for SphereParams {
    fn default() -> Self {
        Self {
            size: (1920, 1080),
            inherit: false,
            time: 0.0,
            center: [960.0, 540.0],
            radius: 300.0,
            edge: 1.0,
            rotate: [20.0, 0.0, 0.0],
            spin: 0.2,
            samples: 2,
            exposure: 0.0,
            limb: 0.6,
            light: 0.0,
            ambient: 0.05,
            light_az: -50.0,
            light_el: 25.0,
        }
    }
}

const NAMES: &[&str] = &[
    "center.x", "center.y", "radius", "edge", "rotate.x", "rotate.y", "rotate.z", "spin", "exposure",
    "limb", "light", "ambient", "light.az", "light.el",
];

impl SphereParams {
    /// Every keyable number's name (after [`PREFIX`]).
    pub fn names() -> &'static [&'static str] {
        NAMES
    }

    fn field(&mut self, name: &str) -> Option<&mut f32> {
        Some(match name {
            "center.x" => &mut self.center[0],
            "center.y" => &mut self.center[1],
            "radius" => &mut self.radius,
            "edge" => &mut self.edge,
            "rotate.x" => &mut self.rotate[0],
            "rotate.y" => &mut self.rotate[1],
            "rotate.z" => &mut self.rotate[2],
            "spin" => &mut self.spin,
            "exposure" => &mut self.exposure,
            "limb" => &mut self.limb,
            "light" => &mut self.light,
            "ambient" => &mut self.ambient,
            "light.az" => &mut self.light_az,
            "light.el" => &mut self.light_el,
            _ => return None,
        })
    }

    pub fn get(&self, name: &str) -> Option<f32> {
        self.clone().field(name).map(|v| *v)
    }

    pub fn set(&mut self, name: &str, v: f32) -> bool {
        match self.field(name) {
            Some(f) => {
                *f = v;
                true
            }
            None => false,
        }
    }

    /// Taps a pixel.
    pub fn taps(&self) -> u32 {
        let n = self.samples.clamp(1, MAX_SAMPLES);
        n * n
    }

    /// View space to the ball's (x right, y up, z through the middle of the
    /// picture): the inverse of Planet's pose, row by row.
    fn to_ball(&self) -> [[f32; 3]; 3] {
        let tilt = crate::scene3d::rotation(self.rotate);
        let turn = crate::scene3d::rotation([0.0, self.spin * self.time, 0.0]);
        [0, 1, 2].map(|r| [0, 1, 2].map(|c| (0..3).map(|k| tilt[c][k] * turn[k][r]).sum()))
    }

    fn light_dir(&self) -> [f32; 3] {
        let (sa, ca) = self.light_az.to_radians().sin_cos();
        let (se, ce) = self.light_el.to_radians().sin_cos();
        [ce * sa, se, ce * ca]
    }

    /// The latlong pixel that picture pixel `p` shows, `None` off the disc:
    /// the CPU mirror of the shader (one sample, proxy 1).
    pub fn lookup(&self, p: [f32; 2], src: [f32; 2]) -> Option<[f32; 2]> {
        let r = self.radius.max(1e-3);
        let (x, y) = ((p[0] - self.center[0]) / r, -(p[1] - self.center[1]) / r);
        let r2 = x * x + y * y;
        if r2 > 1.0 {
            return None;
        }
        let n = [x, y, (1.0 - r2).sqrt()];
        let d = self.to_ball().map(|m| m[0] * n[0] + m[1] * n[1] + m[2] * n[2]);
        use std::f32::consts::{PI, TAU};
        let u = d[0].atan2(d[2]) / TAU + 0.5;
        Some([(u - u.floor()) * src[0], (0.5 - d[1].clamp(-1.0, 1.0).asin() / PI) * src[1]])
    }

    /// [`NodeDef::pack`] with the latlong's format and the proxy scale.
    pub fn pack_fmt(&self, v: &mut [f32], src: [f32; 2], proxy: f32) {
        v[0] = self.center[0] * proxy;
        v[1] = self.center[1] * proxy;
        v[2] = (self.radius * proxy).max(1e-3);
        v[3] = self.samples.clamp(1, MAX_SAMPLES) as f32;
        for (r, row) in self.to_ball().iter().enumerate() {
            v[4 + r * 4..7 + r * 4].copy_from_slice(row);
        }
        v[7] = (self.edge * proxy).max(1e-3);
        v[11] = src[0].max(1.0);
        v[15] = src[1].max(1.0);
        v[16..19].copy_from_slice(&self.light_dir());
        v[19] = self.ambient.clamp(0.0, 1.0);
        v[20] = self.light.clamp(0.0, 1.0);
        v[21] = self.limb.clamp(0.0, 1.0);
        v[22] = self.exposure.exp2();
        v[23] = 0.0;
    }
}

const WGSL: &str = r#"
// The view-space normal under a pixel, held at the limb outside the disc.
fn sphere_normal(p: vec2f, slot: u32) -> vec3f {
    let h = P.v[slot];
    var d = vec2f(p.x - h.x, h.y - p.y) / h.z;
    let l2 = dot(d, d);
    if (l2 > 1.0) { d = d / sqrt(l2); }
    return vec3f(d, sqrt(max(1.0 - dot(d, d), 0.0)));
}
// The latlong pixel a normal shows. Kept half a pixel inside the picture,
// so a bilinear read never reaches past its edge into nothing.
fn sphere_uv(n: vec3f, slot: u32) -> vec2f {
    let r0 = P.v[slot + 1u];
    let r1 = P.v[slot + 2u];
    let r2 = P.v[slot + 3u];
    let d = vec3f(dot(r0.xyz, n), dot(r1.xyz, n), dot(r2.xyz, n));
    let src = vec2f(r1.w, r2.w);
    let q = vec2f(fract(atan2(d.x, d.z) * 0.15915494 + 0.5),
        0.5 - asin(clamp(d.y, -1.0, 1.0)) * 0.31830989) * src;
    return clamp(q, vec2f(0.5), src - vec2f(0.5));
}
// Limb darkening, then a lambert over an ambient floor, mixed in by light.
fn sphere_shade(n: vec3f, slot: u32) -> f32 {
    let L = P.v[slot + 4u];
    let k = P.v[slot + 5u];
    let lit = L.w + (1.0 - L.w) * max(dot(n, L.xyz), 0.0);
    return (1.0 - k.y * (1.0 - clamp(n.z, 0.0, 1.0))) * mix(1.0, lit, k.x) * k.z;
}
"#;

impl NodeDef for SphereParams {
    const NAME: &'static str = "Sphere";
    const INPUTS: usize = 1;
    const MASK_INPUT: Option<usize> = None;
    /// Disc + samples, three pose rows (+ edge, latlong w, h), light dir +
    /// ambient, (light, limb, gain, -).
    const VEC4_SLOTS: usize = 6;

    /// One topology whatever the node holds.
    fn topo_tag(&self) -> u64 {
        TOPO
    }

    fn pack(&self, v: &mut [f32]) {
        self.pack_fmt(v, [self.size.0 as f32, self.size.1 as f32], 1.0);
    }

    fn emit(&self, e: &mut Emit) -> String {
        if !e.has_input(IMAGE_INPUT) {
            return "vec4f(0.0)".into();
        }
        let s = e.slot();
        let pos = e.pos().to_string();
        let (_, fns) = e.color_helpers();
        fns.entry("sphere".into()).or_insert_with(|| WGSL.to_string());
        let [a, acc, m, n, k, q, nn] = std::array::from_fn(|_| e.fresh());
        e.line(format_args!(
            "let {a} = clamp((P.v[{s}u].z - length({pos} - P.v[{s}u].xy)) / P.v[{s}u + 1u].w + 0.5, 0.0, 1.0);"
        ));
        e.line(format_args!("var {acc} = vec4f(0.0);"));
        // Off the disc the loop runs no times: the input costs nothing there.
        e.line(format_args!("let {m} = i32(clamp(P.v[{s}u].w, 1.0, {MAX_SAMPLES}.0));"));
        e.line(format_args!("let {n} = select(0, {m} * {m}, {a} > 0.0);"));
        e.line(format_args!("for (var {k} = 0; {k} < {n}; {k}++) {{"));
        e.line(format_args!(
            "let {nn} = sphere_normal({pos} + (vec2f(f32({k} % {m}), f32({k} / {m})) + vec2f(0.5)) / f32({m}) - vec2f(0.5), {s}u);"
        ));
        e.line(format_args!("let {q} = sphere_uv({nn}, {s}u);"));
        let v = e.input_at(IMAGE_INPUT, &q);
        e.line(format_args!("{acc} += vec4f({v}.rgb * sphere_shade({nn}, {s}u), {v}.a);"));
        e.line(format_args!("}}"));
        let out = e.fresh();
        e.line(format_args!("let {out} = {acc} * ({a} / f32({m} * {m}));"));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_edit_is_a_uniform() {
        let a = SphereParams::default();
        let b = SphereParams { rotate: [1.0, 2.0, 3.0], samples: 4, time: 9.0, light: 1.0, ..a.clone() };
        assert_eq!(a.topo_tag(), b.topo_tag());
    }

    #[test]
    fn every_name_reads_and_writes() {
        let mut p = SphereParams::default();
        for (i, n) in SphereParams::names().iter().enumerate() {
            assert!(p.set(n, i as f32 + 0.5), "{n}");
            assert_eq!(p.get(n), Some(i as f32 + 0.5), "{n}");
        }
        assert!(!p.set("nope", 1.0));
    }

    /// Unturned, the picture's middle faces the viewer, unmirrored, and its
    /// top row is the top of the ball.
    #[test]
    fn the_middle_of_the_picture_faces_the_viewer() {
        let p = SphereParams { rotate: [0.0; 3], spin: 0.0, ..Default::default() };
        let src = [400.0, 200.0];
        let c = p.lookup([960.0, 540.0], src).unwrap();
        assert!((c[0] - 200.0).abs() < 1e-2 && (c[1] - 100.0).abs() < 1e-2, "{c:?}");
        let r = p.lookup([1259.9, 540.0], src).unwrap();
        assert!((r[0] - 300.0).abs() < 2.0, "the right limb is a quarter on: {r:?}");
        assert!(p.lookup([960.0, 240.1], src).unwrap()[1] < 2.0, "the top is the pole");
        assert!(p.lookup([1262.0, 540.0], src).is_none());
    }

    /// Planet's pose, with Planet's latlong wrapped back on: the same point
    /// of the surface, a quarter turn apart (Planet's map centres on -X).
    #[test]
    fn the_pose_is_planets() {
        let planet = crate::graph::PlanetParams {
            rotate: [30.0, -20.0, 10.0],
            spin: 2.0,
            time: 7.0,
            ..Default::default()
        };
        let s = SphereParams { rotate: planet.rotate, spin: 2.0, time: 7.0, ..Default::default() };
        let src = [4000.0, 2000.0];
        for px in [[960.0, 540.0], [800.5, 600.5], [1100.5, 400.5]] {
            let q = planet.surface(px, [1920.0, 1080.0]).unwrap();
            // The ball in Planet's axes: the middle is -X, the right +Z.
            let want = crate::nodes::planet::latlong_px([-q[2], q[1], q[0]], src);
            let got = s.lookup(px, src).unwrap();
            assert!((0..2).all(|i| (want[i] - got[i]).abs() < 1.0), "{want:?} {got:?}");
        }
    }
}
