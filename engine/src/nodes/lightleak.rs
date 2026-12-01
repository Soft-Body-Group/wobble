//! Light Leak: film fogged by light getting in round its edge. Soft glows
//! creep in from the side of the frame, dark red at the rim and burning
//! through to yellow and white, and drift, flicker and come and go.
//!
//! **Fused, never a stage.** What each leak is doing at this frame (where on
//! the rim, how far in, how bright) is worked out once on the CPU by
//! [`LightLeakParams::leaks`] and packed as uniforms; the shader is closed
//! form in the pixel plus one noise lookup. No texture, no pass, no state
//! carried between frames: a scrub, a retimed branch and a motion-blur
//! sample all draw the frame they ask for.
//!
//! **Generator or filter.** With nothing on input 0 it draws the light alone
//! at its own format, alpha 0 (light: an Over adds it). Over a picture it
//! combines like the Glow: add, screen, or the leak alone.
//!
//! - `source` is where the first leak gets in (dragged on the viewer); the
//!   others are strung round the frame from it by `spread`, at the same
//!   distance from the centre relative to the rim, all facing inward;
//! - `reach` is how far in they go, `width` how far along the rim, `fan` how
//!   much they open out, `soft` the profile from a hard disc to a long tail;
//! - the leaks' light is SUMMED and then coloured, so where two overlap it
//!   burns hotter (`heat`), as film does: `outer` → `mid` → `core`;
//! - `warp` and `texture` break the shape up with one drifting noise field,
//!   `streak` rakes it along each leak's own direction;
//! - `fog` veils the whole frame, rising and falling with the leaks;
//! - the clock is `frame * speed + phase`: speed 0 with a keyed phase is the
//!   motion by hand. `life` 0 is steady; above it each leak fades in and
//!   out over that many frames and is reborn elsewhere, `presence` the share
//!   of lives that happen.
//!
//! Lengths are fractions of the frame HEIGHT, packed into pixels of the
//! node's own format, so a proxy is the same leak, smaller.

use crate::codegen::Emit;
use crate::nodes::glow::GlowMode;
use crate::nodes::lensflare::hash4;
use crate::nodes::NodeDef;
use std::collections::BTreeMap;

/// Topology tag. No parameter reaches it: every number is a uniform.
const TOPO: u64 = 0x1EA4_0000;

/// Most leaks (the loop bound is a uniform under this cap).
pub const MAX_LEAKS: usize = 8;
/// Slots before the per-leak pairs.
const HEAD: usize = 7;

/// Channel prefix for the keyable numbers (`leak.<name>` on
/// `Channel::Custom`, the Starfield's precedent).
pub const PREFIX: &str = "leak.";

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize), serde(default))]
pub struct LightLeakParams {
    /// The node's format while nothing feeds it (see `inherit`).
    pub size: (u32, u32),
    /// Take the comp's canvas instead of `size`.
    pub inherit: bool,
    /// The tick being rendered, stamped per frame like a Planet's. TRANSIENT.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub time: f32,
    pub mode: GlowMode,
    /// Where the first leak gets in, normalised to the canvas.
    pub source: [f32; 2],
    pub intensity: f32,
    pub tint: [f32; 3],
    /// How many; a fraction is the last one part way in.
    pub count: f32,
    /// 0 = all at the source, 1 = all the way round the frame.
    pub spread: f32,
    /// Frame heights: how far in, and how far along the rim.
    pub reach: f32,
    pub width: f32,
    /// How much a leak opens out as it goes in.
    pub fan: f32,
    /// 0..1: hard-edged to a long tail.
    pub soft: f32,
    /// 0..1: how different the leaks are (size, strength, direction).
    pub vary: f32,
    pub seed: f32,

    pub outer: [f32; 3],
    pub mid: [f32; 3],
    pub core: [f32; 3],
    /// How quickly it burns through to the core colour.
    pub heat: f32,
    /// 0..1: each leak its own hue.
    pub hue: f32,
    /// A veil over the whole frame.
    pub fog: f32,

    pub warp: f32,
    /// Noise cells per frame height.
    pub scale: f32,
    pub texture: f32,
    pub streak: f32,
    pub streak_scale: f32,

    pub speed: f32,
    pub phase: f32,
    /// How far leaks wander along the rim, as a share of the frame's half turn.
    pub drift: f32,
    pub flicker: f32,
    /// Flickers per 24 frames.
    pub rate: f32,
    /// How fast the noise boils.
    pub evolve: f32,
    /// Frames; 0 = always there.
    pub life: f32,
    pub presence: f32,
}

impl Default for LightLeakParams {
    fn default() -> Self {
        Self {
            size: (1920, 1080),
            inherit: true,
            time: 0.0,
            mode: GlowMode::Add,
            source: [0.97, 0.4],
            intensity: 1.0,
            tint: [1.0; 3],
            count: 3.0,
            spread: 0.2,
            reach: 0.4,
            width: 0.38,
            fan: 0.5,
            soft: 0.65,
            vary: 0.5,
            seed: 0.0,
            outer: [0.6, 0.03, 0.015],
            mid: [1.0, 0.17, 0.03],
            core: [1.0, 0.6, 0.25],
            heat: 0.55,
            hue: 0.0,
            fog: 0.0,
            warp: 0.18,
            scale: 1.6,
            texture: 0.3,
            streak: 0.0,
            streak_scale: 8.0,
            speed: 1.0,
            phase: 0.0,
            drift: 0.08,
            flicker: 0.3,
            rate: 1.5,
            evolve: 0.3,
            life: 0.0,
            presence: 1.0,
        }
    }
}

/// A ready-made look. Picking one writes the LOOK (colour, shape, motion)
/// and leaves the place, the seed, the format and the combine alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeakLook {
    Warm,
    Burn,
    Magenta,
    Cool,
    Rainbow,
    Flash,
}

impl LeakLook {
    pub const ALL: [LeakLook; 6] = [
        LeakLook::Warm,
        LeakLook::Burn,
        LeakLook::Magenta,
        LeakLook::Cool,
        LeakLook::Rainbow,
        LeakLook::Flash,
    ];

    pub fn name(self) -> &'static str {
        match self {
            LeakLook::Warm => "warm edge",
            LeakLook::Burn => "film burn",
            LeakLook::Magenta => "magenta wash",
            LeakLook::Cool => "cool haze",
            LeakLook::Rainbow => "rainbow",
            LeakLook::Flash => "flashes",
        }
    }

    pub fn apply(self, p: &mut LightLeakParams) {
        let d = LightLeakParams {
            size: p.size,
            inherit: p.inherit,
            time: p.time,
            mode: p.mode,
            source: p.source,
            seed: p.seed,
            ..Default::default()
        };
        *p = match self {
            LeakLook::Warm => d,
            LeakLook::Burn => LightLeakParams {
                intensity: 2.0,
                count: 4.0,
                reach: 0.42,
                width: 0.5,
                soft: 0.35,
                heat: 1.1,
                core: [1.0, 0.75, 0.4],
                warp: 0.5,
                texture: 0.6,
                fog: 0.03,
                drift: 0.2,
                flicker: 0.6,
                rate: 4.0,
                evolve: 1.2,
                ..d
            },
            LeakLook::Magenta => LightLeakParams {
                width: 0.7,
                reach: 0.5,
                soft: 0.85,
                outer: [0.3, 0.02, 0.22],
                mid: [0.9, 0.12, 0.4],
                core: [1.0, 0.42, 0.4],
                heat: 0.4,
                fog: 0.03,
                flicker: 0.15,
                ..d
            },
            LeakLook::Cool => LightLeakParams {
                width: 0.8,
                reach: 0.55,
                soft: 0.9,
                outer: [0.02, 0.08, 0.3],
                mid: [0.1, 0.4, 0.7],
                core: [0.6, 0.85, 1.0],
                heat: 0.4,
                fog: 0.03,
                flicker: 0.1,
                ..d
            },
            LeakLook::Rainbow => LightLeakParams {
                intensity: 0.7,
                count: 5.0,
                spread: 0.3,
                reach: 0.6,
                width: 0.16,
                fan: 1.0,
                vary: 0.8,
                outer: [0.5, 0.5, 0.5],
                mid: [0.8, 0.8, 0.8],
                core: [1.0, 1.0, 1.0],
                hue: 1.0,
                warp: 0.08,
                streak: 0.12,
                ..d
            },
            LeakLook::Flash => LightLeakParams {
                intensity: 1.6,
                count: 5.0,
                spread: 0.6,
                width: 0.5,
                vary: 0.8,
                heat: 0.8,
                fog: 0.05,
                flicker: 0.5,
                rate: 5.0,
                life: 20.0,
                presence: 0.45,
                ..d
            },
        };
    }
}

/// The keyable numbers, by channel name after [`PREFIX`].
const NAMES: &[&str] = &[
    "x", "y", "intensity", "tint.r", "tint.g", "tint.b", "count", "spread", "reach", "width", "fan",
    "soft", "vary", "seed", "outer.r", "outer.g", "outer.b", "mid.r", "mid.g", "mid.b", "core.r",
    "core.g", "core.b", "heat", "hue", "fog", "warp", "scale", "texture", "streak", "streak.scale",
    "speed", "phase", "drift", "flicker", "rate", "evolve", "life", "presence",
];

/// One leak at the frame asked for, in units of the frame height.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Leak {
    pub origin: [f32; 2],
    /// Unit, into the frame.
    pub dir: [f32; 2],
    pub reach: f32,
    pub width: f32,
    /// Strength with the hue in it: the channels average to the strength.
    pub light: [f32; 3],
}

impl Leak {
    pub fn strength(&self) -> f32 {
        (self.light[0] + self.light[1] + self.light[2]) / 3.0
    }
}

fn hash(i: u32, seed: f32, what: i64) -> [f32; 4] {
    hash4([i, seed.floor() as i32 as u32, what as u32, 0x1ea4])
}

/// Smooth 1D value noise in 0..1.
fn noise1(x: f32, i: u32, seed: f32, what: i64) -> f32 {
    let f = x.floor();
    let t = x - f;
    let t = t * t * (3.0 - 2.0 * t);
    // The cell goes in its own hash word: two streams must never meet.
    let at = |c: f32| hash4([i, seed.floor() as i32 as u32, c as i32 as u32, 0x2000 + what as u32])[0];
    at(f) + (at(f + 1.0) - at(f)) * t
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl LightLeakParams {
    /// Every keyable number's name (after [`PREFIX`]).
    pub fn names() -> &'static [&'static str] {
        NAMES
    }

    fn field(&mut self, name: &str) -> Option<&mut f32> {
        let rgb = |c: &str| match c {
            "r" => Some(0),
            "g" => Some(1),
            "b" => Some(2),
            _ => None,
        };
        if let Some((a, c)) = name.split_once('.') {
            let v = match a {
                "tint" => &mut self.tint,
                "outer" => &mut self.outer,
                "mid" => &mut self.mid,
                "core" => &mut self.core,
                "streak" if c == "scale" => return Some(&mut self.streak_scale),
                _ => return None,
            };
            return rgb(c).map(|i| &mut v[i]);
        }
        Some(match name {
            "x" => &mut self.source[0],
            "y" => &mut self.source[1],
            "intensity" => &mut self.intensity,
            "count" => &mut self.count,
            "spread" => &mut self.spread,
            "reach" => &mut self.reach,
            "width" => &mut self.width,
            "fan" => &mut self.fan,
            "soft" => &mut self.soft,
            "vary" => &mut self.vary,
            "seed" => &mut self.seed,
            "heat" => &mut self.heat,
            "hue" => &mut self.hue,
            "fog" => &mut self.fog,
            "warp" => &mut self.warp,
            "scale" => &mut self.scale,
            "texture" => &mut self.texture,
            "streak" => &mut self.streak,
            "speed" => &mut self.speed,
            "phase" => &mut self.phase,
            "drift" => &mut self.drift,
            "flicker" => &mut self.flicker,
            "rate" => &mut self.rate,
            "evolve" => &mut self.evolve,
            "life" => &mut self.life,
            "presence" => &mut self.presence,
            _ => return None,
        })
    }

    pub fn get(&self, name: &str) -> Option<f32> {
        let mut c = *self;
        c.field(name).map(|v| *v)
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

    /// The leaks' clock, in frames.
    fn clock(&self) -> f32 {
        self.time * self.speed + self.phase
    }

    /// Leaks the shader loops over.
    pub fn leak_n(&self) -> usize {
        (self.count.clamp(0.0, MAX_LEAKS as f32)).ceil() as usize
    }

    /// Every leak at this frame, for a frame of `aspect`; positions in frame
    /// heights from the top left. What the packer, the viewer and the tests
    /// all read.
    pub fn leaks(&self, aspect: f32) -> Vec<Leak> {
        let t = self.clock();
        let vary = self.vary.clamp(0.0, 1.0);
        let mid = [0.5 * aspect, 0.5];
        let d = [self.source[0] * aspect - mid[0], self.source[1] - mid[1]];
        let angle = if d[0] == 0.0 && d[1] == 0.0 { 0.0 } else { d[1].atan2(d[0]) };
        // Centre to rim, along an angle.
        let rim = |a: f32| {
            (mid[0] / a.cos().abs().max(1e-6)).min(mid[1] / a.sin().abs().max(1e-6))
        };
        let k = d[0].hypot(d[1]) / rim(angle);
        (0..self.leak_n())
            .map(|i| {
                let id = i as u32;
                // Which life this is, and how far through it.
                let (life, env) = if self.life > 0.0 {
                    let u = t / self.life.max(1.0) + hash(id, self.seed, -1)[0];
                    let (c, f) = (u.floor(), u - u.floor());
                    let on = hash(id, self.seed, c as i64 + (1 << 16))[0] < self.presence;
                    (c as i64, if on { smooth(0.0, 0.3, f) * smooth(1.0, 0.5, f) } else { 0.0 })
                } else {
                    (0, 1.0)
                };
                let a = hash(id, self.seed, life * 2 + (1 << 20));
                let b = hash(id, self.seed, life * 2 + 1 + (1 << 20));
                // The first leak is the one the handle is on.
                let place = if i == 0 { 0.0 } else { a[0] * 2.0 - 1.0 };
                let wander = noise1(t / 48.0, id, self.seed, 1) * 2.0 - 1.0;
                let th = angle + std::f32::consts::PI * (self.spread * place + self.drift * wander);
                let r = rim(th) * k;
                let origin = [mid[0] + th.cos() * r, mid[1] + th.sin() * r];
                let tilt = th + std::f32::consts::PI + (a[1] - 0.5) * vary * 1.2;
                let flick = noise1(t * self.rate / 24.0, id, self.seed, 2);
                let strength = env
                    * (1.0 - self.flicker.clamp(0.0, 1.0) * flick)
                    * (1.0 - 0.6 * vary * a[2])
                    * (self.count - i as f32).clamp(0.0, 1.0);
                let h = b[0] * std::f32::consts::TAU;
                let c = [0.0f32, 2.0944, 4.1888].map(|o| 0.5 + 0.5 * (h + o).cos());
                let hue = self.hue.clamp(0.0, 1.0);
                Leak {
                    origin,
                    dir: [tilt.cos(), tilt.sin()],
                    reach: (self.reach * (1.0 + vary * (a[3] - 0.5) * 1.2)).max(1e-3),
                    width: (self.width * (1.0 + vary * (b[1] - 0.5) * 1.2)).max(1e-3),
                    // The cosines sum to 1.5, so twice them averages 1.
                    light: c.map(|v| strength * (1.0 + (v * 2.0 - 1.0) * hue)),
                }
            })
            .collect()
    }

    /// [`NodeDef::pack`] with the node's format (pixels, proxy included).
    pub fn pack_fmt(&self, v: &mut [f32], fmt: [f32; 2]) {
        let u = fmt[1].max(1.0);
        let leaks = self.leaks(fmt[0].max(1.0) / u);
        let t = self.clock();
        v[0] = u;
        v[1] = leaks.len() as f32;
        v[2] = match self.mode {
            GlowMode::Add => 0.0,
            GlowMode::Screen => 1.0,
            GlowMode::Only => 2.0,
        };
        // exp(-(d²)^e): 4 is a disc, 0.5 an exponential tail.
        let s = self.soft.clamp(0.0, 1.0);
        v[3] = 4.0 * (0.5f32 / 4.0).powf(s);
        for c in 0..3 {
            v[4 + c] = self.outer[c];
            v[8 + c] = self.mid[c];
            v[12 + c] = self.core[c];
            v[16 + c] = self.tint[c] * self.intensity.max(0.0);
        }
        v[7] = self.heat.max(0.0);
        v[11] = self.fan.max(0.0);
        // The veil follows the leaks: what share of them is lit.
        let lit: f32 = leaks.iter().map(Leak::strength).sum();
        v[15] = self.fog.max(0.0) * lit / self.count.clamp(1.0, MAX_LEAKS as f32);
        // Wrapped, so a long clock keeps its precision in the shader (the
        // lattice hashes with the same period).
        v[19] = (t / 24.0 * self.evolve).rem_euclid(1024.0);
        v[20] = self.warp;
        v[21] = self.scale.max(0.0);
        v[22] = self.texture.clamp(0.0, 1.0);
        v[23] = self.seed.floor();
        v[24] = self.streak.clamp(0.0, 1.0);
        v[25] = self.streak_scale.max(0.0);
        v[26] = 0.0;
        v[27] = 0.0;
        v[HEAD * 4..(HEAD + 2 * MAX_LEAKS) * 4].fill(0.0);
        for (i, l) in leaks.iter().enumerate() {
            let o = (HEAD + 2 * i) * 4;
            v[o..o + 2].copy_from_slice(&l.origin);
            v[o + 2] = l.dir[0] / l.reach;
            v[o + 3] = l.dir[1] / l.reach;
            v[o + 4..o + 7].copy_from_slice(&l.light);
            v[o + 7] = 1.0 / l.width;
        }
    }
}

/// The leak's WGSL, once per shader: the light at pixel `p`.
fn wgsl(fns: &mut BTreeMap<String, String>) -> &'static str {
    const NAME: &str = "lightleak_px";
    if fns.contains_key(NAME) {
        return NAME;
    }
    fns.insert(
        NAME.into(),
        format!(
            "// Light Leak (see nodes::lightleak): the leaks are on the CPU's side.
fn ll_hash(v0: vec4u) -> vec4f {{
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    v = v ^ (v >> vec4u(16u));
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    return vec4f(v >> vec4u(8u)) * (1.0 / 16777216.0);
}}
// Smooth value noise, four at once; periodic over 1024 in z, where the clock
// wraps.
fn ll_noise(p: vec3f, seed: u32) -> vec4f {{
    let f = floor(p);
    let t = p - f;
    let u = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let i = bitcast<vec3u>(vec3i(f));
    let z0 = i.z & 1023u;
    let z1 = (i.z + 1u) & 1023u;
    let a = mix(mix(ll_hash(vec4u(i.x, i.y, z0, seed)), ll_hash(vec4u(i.x + 1u, i.y, z0, seed)), u.x),
                mix(ll_hash(vec4u(i.x, i.y + 1u, z0, seed)), ll_hash(vec4u(i.x + 1u, i.y + 1u, z0, seed)), u.x), u.y);
    let b = mix(mix(ll_hash(vec4u(i.x, i.y, z1, seed)), ll_hash(vec4u(i.x + 1u, i.y, z1, seed)), u.x),
                mix(ll_hash(vec4u(i.x, i.y + 1u, z1, seed)), ll_hash(vec4u(i.x + 1u, i.y + 1u, z1, seed)), u.x), u.y);
    return mix(a, b, u.z);
}}
fn {NAME}(pos: vec2f, slot: u32) -> vec3f {{
    let s0 = P.v[slot];
    let s1 = P.v[slot + 1u];
    let s2 = P.v[slot + 2u];
    let s3 = P.v[slot + 3u];
    let s4 = P.v[slot + 4u];
    let s5 = P.v[slot + 5u];
    let s6 = P.v[slot + 6u];
    let seed = bitcast<u32>(i32(s5.w));
    var p = pos / s0.x;
    // One field for the shape and the mottle.
    var mottle = 1.0;
    if (s5.x != 0.0 || s5.z > 0.0) {{
        let q = p * s5.y;
        let n = (ll_noise(vec3f(q, s4.w), seed) * 4.0
            + ll_noise(vec3f(q * 2.03 + 17.0, s4.w * 2.0), seed ^ 0x9e37u) * 2.0
            + ll_noise(vec3f(q * 4.11 + 41.0, s4.w * 4.0), seed ^ 0x51edu)) * (1.0 / 7.0);
        p += (n.xy - 0.5) * 2.0 * s5.x;
        mottle = mix(1.0, smoothstep(0.2, 0.8, n.z) * 1.6, s5.z);
    }}
    // The light in, all the leaks of it. Each channel carries a leak's hue;
    // their mean is how hot the film got.
    var e = vec3f(0.0);
    let n = u32(s0.y);
    for (var i = 0u; i < n; i = i + 1u) {{
        let a = P.v[slot + {HEAD}u + 2u * i];
        let b = P.v[slot + {HEAD}u + 2u * i + 1u];
        let d = p - a.xy;
        let x = dot(d, a.zw);
        let w = b.w / (1.0 + s2.w * max(x, 0.0));
        let y = (d.y * a.z - d.x * a.w) / length(a.zw) * w;
        var f = exp(-pow(x * x + y * y, s0.w));
        if (s6.x > 0.0 && f > 0.001) {{
            let r = ll_noise(vec3f(y * s6.y, x * 0.7 + f32(i) * 37.0, s4.w), seed ^ 0x77u).x;
            f *= mix(1.0, smoothstep(0.1, 0.9, r) * 2.0, s6.x);
        }}
        e += b.rgb * f;
    }}
    e *= mottle;
    let m = (e.r + e.g + e.b) * (1.0 / 3.0);
    let h = m * s1.w;
    let ramp = mix(mix(s1.rgb, s2.rgb, smoothstep(0.0, 0.5, h)), s3.rgb, smoothstep(0.35, 1.2, h));
    let veil = mix(s1.rgb, s2.rgb, 0.5) * s3.w;
    return (e * ramp + veil) * s4.rgb;
}}
"
        ),
    );
    NAME
}

impl NodeDef for LightLeakParams {
    const NAME: &'static str = "Light Leak";
    /// The picture, the mask.
    const INPUTS: usize = 2;
    const MASK_INPUT: Option<usize> = Some(1);
    const VEC4_SLOTS: usize = HEAD + 2 * MAX_LEAKS;

    fn topo_tag(&self) -> u64 {
        TOPO
    }

    fn pack(&self, v: &mut [f32]) {
        self.pack_fmt(v, [1920.0, 1080.0]);
    }

    fn emit(&self, e: &mut Emit) -> String {
        let slot = e.slot();
        let pos = e.pos().to_string();
        let input = e.input(0);
        let (_, fns) = e.color_helpers();
        let f = wgsl(fns);
        let fl = e.fresh();
        e.line(format_args!("let {fl} = {f}({pos}, {slot}u);"));
        let v = e.fresh();
        e.line(format_args!("var {v} = vec4f({input}.rgb + {fl}, {input}.a);"));
        e.line(format_args!(
            "if (P.v[{slot}u].z == 1.0) {{ let b = max({input}.rgb, vec3f(0.0)); {v} = vec4f({input}.rgb + {fl} * max(vec3f(1.0) - b, vec3f(0.0)), {input}.a); }} else if (P.v[{slot}u].z == 2.0) {{ {v} = vec4f({fl}, {input}.a); }}"
        ));
        e.masked(Self::MASK_INPUT, &input, v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_name_reads_and_writes_its_own_field() {
        let mut p = LightLeakParams::default();
        for (i, n) in LightLeakParams::names().iter().enumerate() {
            assert!(p.set(n, i as f32 + 0.5), "{n}");
        }
        for (i, n) in LightLeakParams::names().iter().enumerate() {
            assert_eq!(p.get(n), Some(i as f32 + 0.5), "{n}");
        }
        assert!(!p.set("nope", 1.0) && !p.set("tint.q", 1.0));
    }

    #[test]
    fn the_first_leak_is_at_the_source_and_faces_in() {
        let a = 16.0 / 9.0;
        for source in [[0.97, 0.4], [0.0, 0.0], [0.5, 1.1], [0.5, 0.5]] {
            let p = LightLeakParams { source, drift: 0.0, vary: 0.0, ..Default::default() };
            let l = p.leaks(a)[0];
            assert!((l.origin[0] - source[0] * a).abs() < 1e-3 && (l.origin[1] - source[1]).abs() < 1e-3);
            let d = [0.5 * a - l.origin[0], 0.5 - l.origin[1]];
            assert!(d[0] * l.dir[0] + d[1] * l.dir[1] >= -1e-3, "{source:?} faces out");
        }
    }

    #[test]
    fn a_steady_leak_moves_smoothly_and_speed_0_holds_still() {
        let at = |t: f32, p: LightLeakParams| LightLeakParams { time: t, ..p }.leaks(1.78);
        let p = LightLeakParams::default();
        for f in -50..50 {
            for (a, b) in at(f as f32, p).iter().zip(&at(f as f32 + 0.1, p)) {
                assert!((a.strength() - b.strength()).abs() < 0.05, "frame {f} jumps");
                assert!((a.origin[0] - b.origin[0]).hypot(a.origin[1] - b.origin[1]) < 0.05);
            }
        }
        assert_ne!(at(0.0, p), at(30.0, p));
        let still = LightLeakParams { speed: 0.0, ..p };
        assert_eq!(at(0.0, still), at(30.0, still));
    }

    /// A life ends and the next begins in the dark: the leak moves while
    /// nothing can be seen of it.
    #[test]
    fn a_life_never_pops() {
        let p = LightLeakParams { life: 12.0, flicker: 0.0, count: 8.0, ..Default::default() };
        let at = |t: f32| LightLeakParams { time: t, ..p }.leaks(1.78);
        let mut prev = at(-40.0);
        for k in 1..1600 {
            let now = at(-40.0 + k as f32 * 0.05);
            for (a, b) in prev.iter().zip(&now) {
                assert!((a.strength() - b.strength()).abs() < 0.05, "pop at {k}");
            }
            prev = now;
        }
        let none = LightLeakParams { presence: 0.0, ..p };
        assert!(none.leaks(1.78).iter().all(|l| l.strength() == 0.0));
    }

    #[test]
    fn a_hue_keeps_the_strength() {
        let a = LightLeakParams::default().leaks(1.78);
        let b = LightLeakParams { hue: 1.0, ..Default::default() }.leaks(1.78);
        for (a, b) in a.iter().zip(&b) {
            assert!((a.strength() - b.strength()).abs() < 1e-3);
            assert!(b.light.iter().all(|v| *v >= 0.0));
        }
    }

    #[test]
    fn a_look_keeps_the_place_and_the_format() {
        for l in LeakLook::ALL {
            let mut p = LightLeakParams { source: [0.1, 0.2], seed: 9.0, size: (640, 480), inherit: false, mode: GlowMode::Screen, ..Default::default() };
            l.apply(&mut p);
            assert_eq!((p.source, p.seed, p.size, p.inherit, p.mode), ([0.1, 0.2], 9.0, (640, 480), false, GlowMode::Screen));
        }
    }
}
