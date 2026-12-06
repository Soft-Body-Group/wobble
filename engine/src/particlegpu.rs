//! The Particles node's GPU half: a compute simulation with a checkpoint
//! cache, and the streaks it draws.
//!
//! **State lives on the GPU and never comes back.** One storage buffer per
//! node holds the clock (vec4 0, `x` = the frame the state is AT) and two
//! vec4s a slot (three, with `(z, vz, -, -)` for depth): `(pos, vel)` and `(age, life, rnd, emitter + 1)` — 0 in
//! that last lane is a dead slot. Three kernels touch it, all ordered by
//! the encoder (nothing is written with `queue.write_buffer` mid-sim, so a
//! catch-up of a thousand frames is one encoder and one submit):
//!
//!  - `reset`: every slot dead, the clock at the sim's origin;
//!  - `step`: births scheduled by the frame, then the forces, `substeps`
//!    times;
//!  - `tick`: the clock moves on one frame.
//!
//! **Scrubbing is checkpoints.** Every `interval` frames (from the origin)
//! the state is copied aside. A frame is reached from the newest of
//! (the live state, the best checkpoint) at or before it, stepping
//! forward; going back restores a checkpoint, never re-runs from the top
//! unless there is none. The checkpoints fit a byte budget by THINNING —
//! double the interval, drop every other one — so a long shot keeps even
//! coverage instead of losing its far end, and a node too big for any
//! checkpoint still works, just re-simulating from the origin.
//!
//! Anything the simulation reads changing ([`Compiled::sim_hash`]) throws
//! the state and the checkpoints away; a Render edit only re-draws.

use crate::nodes::particles::{
    Compiled, CHARGE_BASE, EMIT_BASE, EMIT_VEC4S, FORCE_BASE, FORCE_VEC4S, RENDER_VEC4S, SIM_VEC4S,
};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Bytes of checkpoints one node may keep.
pub const CHECKPOINT_BUDGET: u64 = 512 << 20;
/// Frames between checkpoints before any thinning.
pub const CHECKPOINT_INTERVAL: i64 = 8;

const COMMON_WGSL: &str = r#"
const PI: f32 = 3.14159265;
const TAU: f32 = 6.2831853;

fn pcg(x: u32) -> u32 {
    let s = x * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
fn rnd(a: u32, k: u32) -> f32 {
    return f32(pcg(a ^ pcg(k * 0x9e3779b9u + 0x85ebca6bu)) >> 8u) / 16777216.0;
}
"#;

fn sim_wgsl() -> String {
    format!(
        "const EB: u32 = {EMIT_BASE}u;\nconst EV: u32 = {EMIT_VEC4S}u;\nconst FB: u32 = {FORCE_BASE}u;\n\
         const FV: u32 = {FORCE_VEC4S}u;\nconst CB: u32 = {CHARGE_BASE}u;\n{COMMON_WGSL}{}\n\
         @group(0) @binding(8) var<uniform> inu: vec4f;\n{SIM_BODY}",
        img_wgsl(3, 7)
    )
}

/// The image inputs as WGSL: four textures from binding `first`, a
/// sampler at `samp`, and `img(k, t)` — input `k` at `t` in its own
/// (canvas) pixels, black outside it.
fn img_wgsl(first: u32, samp: u32) -> String {
    let mut s = String::new();
    for k in 0..4 {
        s += &format!("@group(0) @binding({}) var in{k}: texture_2d<f32>;\n", first + k);
    }
    s += &format!("@group(0) @binding({samp}) var insamp: sampler;\n");
    s += r#"
fn img(k: u32, t: vec2f) -> vec4f {
    var d = vec2f(textureDimensions(in0));
    if (k == 1u) { d = vec2f(textureDimensions(in1)); }
    if (k == 2u) { d = vec2f(textureDimensions(in2)); }
    if (k == 3u) { d = vec2f(textureDimensions(in3)); }
    let uv = t / max(d, vec2f(1.0));
    if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return vec4f(0.0); }
    if (k == 1u) { return textureSampleLevel(in1, insamp, uv, 0.0); }
    if (k == 2u) { return textureSampleLevel(in2, insamp, uv, 0.0); }
    if (k == 3u) { return textureSampleLevel(in3, insamp, uv, 0.0); }
    return textureSampleLevel(in0, insamp, uv, 0.0);
}
"#;
    s
}

const SIM_BODY: &str = r#"
// The table is read_write only so `animate` can copy a frame's records in.
@group(0) @binding(0) var<storage, read_write> sim: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> st: array<vec4f>;
@group(0) @binding(2) var<storage, read> anim: array<vec4f>;

fn slots() -> u32 { return bitcast<u32>(sim[0].z); }

// Before a step: the frame's animated records (Sliders sampled a frame
// each) copied into the table — one thread a vec4.
@compute @workgroup_size(64)
fn animate(@builtin(global_invocation_id) gid: vec3u) {
    let n = bitcast<u32>(sim[1].z);
    let frames = bitcast<u32>(sim[1].w);
    if (n == 0u || frames == 0u) { return; }
    let row = bitcast<u32>(anim[0].x);
    let i = gid.x;
    if (i >= row) { return; }
    var acc = 0u;
    var dst = 0u;
    for (var k = 0u; k < n; k = k + 1u) {
        let c = bitcast<u32>(anim[1u + k].y);
        if (i < acc + c) {
            dst = bitcast<u32>(anim[1u + k].x) + (i - acc);
            break;
        }
        acc = acc + c;
    }
    let f = st[0].x + 1.0;
    let r = u32(clamp(f - sim[1].x, 0.0, f32(frames - 1u)));
    sim[dst] = anim[1u + n + r * row + i];
}

@compute @workgroup_size(256)
fn reset(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i == 0u) { st[0] = vec4f(sim[1].x, 0.0, 0.0, 0.0); }
    if (i >= slots()) { return; }
    st[1u + 3u * i] = vec4f(0.0);
    st[2u + 3u * i] = vec4f(0.0);
    st[3u + 3u * i] = vec4f(0.0);
}

@compute @workgroup_size(1)
fn tick() {
    st[0].x = st[0].x + 1.0;
}

// Rotate a y-down pixel vector counter-clockwise ON SCREEN by `a`.
fn turn(v: vec2f, a: f32) -> vec2f {
    let c = cos(a);
    let s = sin(a);
    return vec2f(v.x * c + v.y * s, -v.x * s + v.y * c);
}

// A screen direction from degrees-as-radians (0 right, +90 up).
fn dir(a: f32) -> vec2f { return vec2f(cos(a), -sin(a)); }

// Curl noise: the perpendicular gradient of a sum of travelling waves, so
// the flow neither gathers nor spreads.
fn curl(p: vec2f, t: f32, scale: f32, speed: f32, seed: u32) -> vec2f {
    var g = vec2f(0.0);
    for (var k = 0u; k < 6u; k = k + 1u) {
        let a = rnd(seed, k) * TAU;
        let hi = k >= 3u;
        let oct = select(1.0, 2.3, hi);
        let kf = TAU / scale * oct * (0.7 + 0.6 * rnd(seed, k + 10u));
        let kv = vec2f(cos(a), sin(a)) * kf;
        let ph = rnd(seed, k + 20u) * TAU + t * speed * TAU * (0.5 + rnd(seed, k + 30u));
        let amp = select(1.0, 0.45, hi);
        g += (kv / kf) * cos(dot(kv, p) + ph) * amp;
    }
    return vec2f(g.y, -g.x) * 0.6;
}

@compute @workgroup_size(256)
fn step(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i >= slots()) { return; }
    let ne = bitcast<u32>(sim[0].x);
    let nf = bitcast<u32>(sim[0].y);
    var e = 0u;
    for (var k = 0u; k < ne; k = k + 1u) {
        let a = sim[EB + k * EV];
        let s = bitcast<u32>(a.x);
        if (i >= s && i < s + bitcast<u32>(a.y)) { e = k; break; }
    }
    let eb = EB + e * EV;
    let ea = sim[eb];
    let local = i - bitcast<u32>(ea.x);
    let f = st[0].x + 1.0;
    var p0 = st[1u + 3u * i];
    var p1 = st[2u + 3u * i];
    // Depth: (z towards the eye, its velocity). Only Field Lines on a
    // sphere moves it; everything else is flat.
    var p2 = st[3u + 3u * i];

    // --- birth: slot `local` is reborn every `period` frames, offset by
    // local / rate, so the schedule is a function of the frame alone.
    // Or, bursting: every slot of a block born together on a burst frame,
    // the burst's index its generation.
    let bq = sim[eb + 5u];
    let bn = bitcast<u32>(bq.y);
    var newborn = false;
    var frac = 0.0;
    var gen = 0u;
    if (bn > 0u) {
        let k = i32(round(f - bq.z));
        let ev = i32(bq.w);
        var bi = -1;
        if (k >= 0) {
            if (ev <= 0) {
                if (k == 0) { bi = 0; }
            } else if (k % ev == 0) {
                bi = k / ev;
            }
        }
        let blocks = max(bitcast<u32>(ea.y) / bn, 1u);
        if (bi >= 0 && u32(bi) % blocks == local / bn) {
            newborn = true;
            gen = u32(bi + 1048576);
        }
    } else {
        let o = f32(local) / ea.z;
        let g1 = floor((f - o) / ea.w);
        let g0 = floor((f - 1.0 - o) / ea.w);
        newborn = g1 != g0;
        frac = clamp((f - o) - g1 * ea.w, 0.0, 1.0);
        gen = u32(i32(g1) + 1048576);
    }
    if (newborn) {
        let eseed = bitcast<u32>(bq.x);
        let h = (local * 2654435761u) ^ pcg(gen * 0x9e3779b9u + eseed);
        let b = sim[eb + 1u];
        let c = sim[eb + 2u];
        let d = sim[eb + 3u];
        let q = sim[eb + 4u];
        let life = c.z * (1.0 + c.w * (rnd(h, 1u) * 2.0 - 1.0));
        var u = rnd(h, 2u);
        let v = rnd(h, 3u);
        if (q.y > 0.0 && rnd(h, 4u) < q.w) {
            let j = u32(rnd(h, 5u) * q.y);
            u = fract(rnd(eseed, j + 1000u) + (rnd(h, 6u) + rnd(h, 7u) - 1.0) * q.z);
        }
        let shape = u32(c.y + 0.5);
        let ed = dir(d.z);
        var lp = vec2f(0.0);
        var nrm = ed;
        var born = true;
        let th = u * TAU;
        if (shape == 1u) {
            lp = vec2f((u - 0.5) * b.z, 0.0);
            nrm = vec2f(0.0, -1.0);
        } else if (shape == 2u) {
            nrm = vec2f(cos(th), -sin(th));
            lp = nrm * b.z;
        } else if (shape == 3u) {
            nrm = vec2f(cos(th), -sin(th));
            lp = nrm * b.z * sqrt(v);
        } else if (shape == 4u) {
            lp = vec2f((u - 0.5) * b.z, (v - 0.5) * b.w);
            nrm = vec2f(0.0, -1.0);
        } else if (shape == 5u) {
            // From an image: up to 8 tries, each kept as often as the
            // picture is bright there; none kept, no birth. (b.zw is the
            // format, b.xy the origin.)
            let k = u32(sim[eb + 6u].x + 0.5);
            var ok = false;
            for (var t = 0u; t < 8u; t = t + 1u) {
                let qq = vec2f(rnd(h, 20u + 2u * t), rnd(h, 21u + 2u * t)) * b.zw;
                let ci = img(k, qq * inu.x);
                let dens = clamp(dot(ci.rgb, vec3f(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
                if (rnd(h, 40u + t) < dens) {
                    lp = qq;
                    ok = true;
                    break;
                }
            }
            born = ok;
        }
        lp = turn(lp, c.x);
        if (shape == 1u || shape == 4u) { nrm = turn(nrm, c.x); }
        var base = mix(ed, nrm, q.x);
        if (length(base) < 1e-4) { base = ed; }
        let ang = atan2(base.y, base.x) + (rnd(h, 8u) - 0.5) * d.w;
        let spd = d.x * (1.0 + d.y * (rnd(h, 9u) * 2.0 - 1.0));
        let vel = vec2f(cos(ang), sin(ang)) * spd;
        p0 = vec4f(b.xy + lp + vel * frac, vel);
        p1 = vec4f(frac, life, rnd(h, 10u), select(0.0, f32(e + 1u), life > 0.0 && born));
        p2 = vec4f(0.0);
    }

    if (p1.w > 0.0) {
        let ns = bitcast<u32>(sim[0].w);
        let dt = sim[1].y;
        var pos = p0.xy;
        var vel = p0.zw;
        var age = p1.x;
        var zz = p2.x;
        var vz = p2.y;
        var alive = true;
        for (var s = 0u; s < ns; s = s + 1u) {
            let t = f - 1.0 + (f32(s) + 0.5) * dt;
            var adv = vec2f(0.0);
            for (var j = 0u; j < nf; j = j + 1u) {
                let fb = FB + j * FV;
                let fa = sim[fb];
                if (((bitcast<u32>(fa.y) >> e) & 1u) == 0u) { continue; }
                let fx = sim[fb + 1u];
                let fy = sim[fb + 2u];
                let fz = sim[fb + 3u];
                let kind = u32(fa.x + 0.5);
                let str = fa.z;
                let d = pos - fx.xy;
                let l = max(length(d), 1e-3);
                var fall = 1.0;
                if (fx.w > 0.0) { fall = clamp(1.0 - l / fx.w, 0.0, 1.0); }
                if (kind == 0u) {
                    vel += dir(fx.z) * str * dt;
                } else if (kind == 1u) {
                    vel += d / l * str * fall * dt;
                } else if (kind == 2u) {
                    vel += vec2f(d.y, -d.x) / l * str * fall * dt;
                } else if (kind == 3u) {
                    vel *= pow(max(1.0 - clamp(str, 0.0, 1.0), 0.0), dt);
                } else if (kind == 4u) {
                    let cv = curl(pos, t, fy.x, fy.y, bitcast<u32>(fy.z)) * str;
                    vel += cv * (1.0 - fa.w) * dt;
                    adv += cv * fa.w;
                } else if (kind == 5u) {
                    var ef = vec3f(0.0);
                    let c0 = bitcast<u32>(fy.w);
                    let cn = bitcast<u32>(fz.x);
                    let mid = vec3f(fx.xy, 0.0);
                    // Born on a pole: moved to a random one, a little off
                    // it, set to flow away from it.
                    if (newborn && s == 0u && fz.w > 0.0 && cn > 0u) {
                        let h = bitcast<u32>(p1.z * 16777216.0) ^ (i * 747796405u);
                        let k = min(u32(rnd(h, 1u) * f32(cn)), cn - 1u);
                        let ch = sim[CB + 2u * (c0 + k)];
                        let link = sim[CB + 2u * (c0 + k) + 1u].x;
                        // Which of the pole's lines: one of `strands`,
                        // a hair of jitter so a thread has some body.
                        var u = rnd(h, 2u);
                        var lid = h;
                        if (fy.x > 0.0) {
                            let si = min(floor(u * fy.x), fy.x - 1.0);
                            // Lines are spread unevenly (each has its own offset in
                            // its slot), so a bundle is not a ruled fan.
                            lid = (k * 8191u + u32(si)) ^ bitcast<u32>(fy.z);
                            u = (si + 0.15 + 0.7 * rnd(lid, 5u) + (rnd(h, 3u) - 0.5) * 0.1) / fy.x;
                        }
                        var outw = ch.xyz - mid;
                        let ol = length(outw);
                        if (ol > 1e-3) { outw = outw / ol; } else { outw = vec3f(0.0, -1.0, 0.0); }
                        var dv = outw;
                        if (link == 0.0) {
                            // Unpaired: a narrow fan straight out — across
                            // the ring when flat, a cone on a sphere.
                            var t = cross(outw, vec3f(0.0, 0.0, 1.0));
                            let tl = length(t);
                            if (tl > 1e-3) { t = t / tl; } else { t = vec3f(1.0, 0.0, 0.0); }
                            let bn = cross(outw, t);
                            let a = tan((u * 2.0 - 1.0) * fy.y * 0.12);
                            let ph = rnd(lid, 6u) * PI * fz.y;
                            dv = normalize(outw + (t * cos(ph) + bn * sin(ph)) * a);
                        } else {
                            let pk = u32(i32(k) + i32(sign(link)));
                            var ax = sim[CB + 2u * (c0 + pk)].xyz - ch.xyz;
                            let al = length(ax);
                            if (al > 1e-3) { ax = ax / al; } else { ax = vec3f(1.0, 0.0, 0.0); }
                            // Off the chord by at least a quarter of the fan:
                            // the flattest lines would run under the surface.
                            var a = (0.25 + 0.75 * u) * fy.y;
                            var perp = vec3f(-ax.y, ax.x, 0.0);
                            if (abs(link) > 1.5) {
                                // Flat, on the face: seen from above, so
                                // shallower, and the pair leans to one side.
                                a = a * 0.6;
                                // (`ax` points the other way from the partner, so
                                // its perp is flipped back to agree.)
                                if (link < 0.0) { perp = -perp; }
                                if (rnd(min(k, pk) ^ bitcast<u32>(fy.z), 9u) < 0.5) { perp = -perp; }
                            } else {
                                // The loop stands off the surface: its plane
                                // holds the chord and the outward normal,
                                // leaning a little on a sphere.
                                var up = outw - ax * dot(outw, ax);
                                let ul = length(up);
                                if (ul > 1e-3) { up = up / ul; } else { up = perp; }
                                let lean = (rnd(min(k, pk) ^ bitcast<u32>(fy.z), 9u) * 2.0 - 1.0) * 0.5 * fz.y;
                                perp = normalize(up + cross(ax, up) * lean);
                            }
                            dv = ax * cos(a) + perp * sin(a);
                        }
                        pos = ch.xy + dv.xy * fz.w;
                        zz = ch.z + dv.z * fz.w;
                        // Sign in which half, the line's own random in the rest.
                        let lr = rnd(lid, 7u) * 0.499;
                        p1.z = select(0.5 + lr, lr, ch.w < 0.0);
                        // Remember the pole (its place in the table),
                        // above the emitter's six bits.
                        p1.w = f32(e + 1u) + 64.0 * f32(c0 + k + 1u);
                    }
                    // A particle that reaches a pole after leaving its own
                    // is absorbed (it would stall there, a bright dot).
                    let sink = max(2.0, fz.w * 0.35);
                    let root = u32(p1.w + 0.5) >> 6u;
                    let p3 = vec3f(pos, zz);
                    if (fx.z > 0.5 && root > c0 && root <= c0 + cn) {
                        // Its own pair only: the lines are circles through
                        // both poles (a ray, off a pole with no partner).
                        let ch = sim[CB + 2u * (root - 1u)];
                        let link = sim[CB + 2u * (root - 1u) + 1u].x;
                        let r = p3 - ch.xyz;
                        ef = ch.w * r / (dot(r, r) + 4.0);
                        if (link != 0.0) {
                            let pc = sim[CB + 2u * u32(i32(root) - 1 + i32(sign(link)))];
                            let rp = p3 - pc.xyz;
                            let r2 = dot(rp, rp);
                            if (r2 < sink * sink) { alive = false; }
                            ef += pc.w * rp / (r2 + 4.0);
                        }
                    } else {
                        for (var k = 0u; k < cn; k = k + 1u) {
                            let ch = sim[CB + 2u * (c0 + k)];
                            let r = p3 - ch.xyz;
                            let r2 = dot(r, r);
                            if (r2 < sink * sink && age > 3.0) { alive = false; }
                            ef += ch.w * r / (r2 + 4.0);
                        }
                    }
                    let el = length(ef);
                    if (el > 1e-12) {
                        var sg = 1.0;
                        if ((fz.z > 0.5 || fz.w > 0.0) && p1.z < 0.5) { sg = -1.0; }
                        let fd = ef / el * sg;
                        let v3 = mix(vec3f(vel, vz) + fd * str * dt, fd * str, fa.w);
                        vel = v3.xy;
                        vz = v3.z;
                    }
                } else if (kind == 6u) {
                    // Kill: circle, box, the frame (outside by default),
                    // or an age; `invert` swaps inside for outside.
                    let ks = u32(fz.w + 0.5);
                    var inside = l < fx.w;
                    if (ks == 1u || ks == 2u) {
                        let q = abs(pos - fx.xy) * 2.0;
                        inside = q.x < fy.x && q.y < fy.y;
                    } else if (ks == 3u) {
                        inside = age >= fy.x;
                    }
                    let kill_in = (fz.y > 0.5) == (ks == 2u);
                    if (inside == kill_in) { alive = false; }
                } else if (kind == 7u) {
                    // Attractor: full strength inside the soft core,
                    // 1/r^2 beyond it; same reach as Radial.
                    let c2 = fy.x * fy.x;
                    vel -= d / l * str * c2 / (l * l + c2) * fall * dt;
                } else if (kind == 8u) {
                    // Image Field: the input's (r, g) as canvas pixels a
                    // frame (x right, y down — a Flow node's vectors), or
                    // its r as a potential whose curl is the flow (per 100
                    // px), times strength. Carried or pushed, as Turbulence.
                    let k = u32(fx.x + 0.5);
                    let q = pos * inu.x;
                    var cv = vec2f(0.0);
                    if (fx.y > 0.5) {
                        let gx = img(k, q + vec2f(1.0, 0.0)).r - img(k, q - vec2f(1.0, 0.0)).r;
                        let gy = img(k, q + vec2f(0.0, 1.0)).r - img(k, q - vec2f(0.0, 1.0)).r;
                        cv = vec2f(gy, -gx) * 0.5 * inu.x * 100.0 * str;
                    } else {
                        cv = img(k, q).rg / max(inu.x, 1e-3) * str;
                    }
                    vel += cv * (1.0 - fa.w) * dt;
                    adv += cv * fa.w;
                }
            }
            pos += (vel + adv) * dt;
            zz += vz * dt;
            age += dt;
        }
        if (age >= p1.y) { alive = false; }
        p0 = vec4f(pos, vel);
        p2 = vec4f(zz, vz, 0.0, 0.0);
        p1 = vec4f(age, p1.y, p1.z, select(0.0, p1.w, alive));
    }
    st[1u + 3u * i] = p0;
    st[2u + 3u * i] = p1;
    st[3u + 3u * i] = p2;
}
"#;

fn draw_wgsl() -> String {
    format!("const RV: u32 = {RENDER_VEC4S}u;\n{COMMON_WGSL}{}{DRAW_WGSL}", img_wgsl(2, 6))
}

const DRAW_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> st: array<vec4f>;
struct R { v: array<vec4f, RV> };

// A multiplier over life, keyed at t = 0, 1/3, 2/3, 1.
fn life4(v: vec4f, t: f32) -> f32 {
    let x = clamp(t, 0.0, 1.0) * 3.0;
    if (x < 1.0) { return mix(v.x, v.y, x); }
    if (x < 2.0) { return mix(v.y, v.z, x - 1.0); }
    return mix(v.z, v.w, x - 2.0);
}
@group(0) @binding(1) var<uniform> ru: R;

struct VO {
    @builtin(position) pos: vec4f,
    @location(0) q: vec2f,
    @location(1) @interpolate(flat) col: vec4f,
    @location(2) @interpolate(flat) lw: vec2f,
    // Layer pixels, for the disc test; 1 when the particle is behind it.
    @location(3) sp: vec2f,
    @location(4) @interpolate(flat) behind: f32,
};

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
    var o: VO;
    o.pos = vec4f(2.0, 2.0, 0.0, 1.0);
    o.q = vec2f(0.0);
    o.col = vec4f(0.0);
    o.lw = vec2f(1.0);
    o.sp = vec2f(0.0);
    o.behind = 0.0;
    let p0 = st[1u + 3u * ii];
    let p1 = st[2u + 3u * ii];
    let p2 = st[3u + 3u * ii];
    if (p1.w <= 0.0) { return o; }
    let e = (u32(p1.w + 0.5) & 63u) - 1u;
    if (((bitcast<u32>(ru.v[0].w) >> e) & 1u) == 0u) { return o; }
    let t = clamp(p1.x / max(p1.y, 1e-3), 0.0, 1.0);
    let fi = ru.v[3].w;
    let fo = ru.v[4].x;
    var fade = 1.0;
    if (fi > 0.0) { fade *= smoothstep(0.0, 1.0, t / fi); }
    if (fo > 0.0) { fade *= smoothstep(0.0, 1.0, (1.0 - t) / fo); }
    let lr = fract(p1.z * 2.0);
    // Colour over life: the ramp's stops when it has any, else birth ->
    // death. Both are premultiplied by the light.
    var rgb = mix(ru.v[1].xyz, ru.v[2].xyz, t);
    let rn = u32(ru.v[5].w + 0.5);
    if (rn > 0u) {
        rgb = ru.v[6].yzw;
        for (var k = 1u; k < rn; k = k + 1u) {
            let a = ru.v[5u + k];
            let b = ru.v[6u + k];
            if (t >= a.x) { rgb = mix(a.yzw, b.yzw, clamp((t - a.x) / max(b.x - a.x, 1e-5), 0.0, 1.0)); }
        }
    }
    let m = mix(1.0, 0.12 + lr * lr * lr * 3.2, ru.v[4].z) * life4(ru.v[15], t);
    var col = vec4f(rgb, ru.v[1].w) * fade * m;
    // Over: plain colour, and the fade is coverage.
    if (ru.v[16].y > 0.5) { col = vec4f(rgb * fade * m, ru.v[16].z * fade); }
    if (col.w <= 1e-7) { return o; }
    let sz = life4(ru.v[14], t);
    if (sz <= 0.0) { return o; }
    let proxy = ru.v[0].z;
    let p = p0.xy * proxy;
    // Colour from an image input, where the particle is now.
    if (ru.v[16].w > 0.5) {
        let ci = img(u32(ru.v[16].w - 0.5), p);
        col = vec4f(col.rgb * ci.rgb, col.w);
    }
    let sp = length(p0.zw);
    var along = vec2f(1.0, 0.0);
    if (sp > 1e-5) { along = p0.zw / sp; }
    let len = (ru.v[3].x + ru.v[3].y * sp) * sz;
    let w = max(ru.v[3].z * sz, 0.35);
    var hw = w * 1.5;
    var hl = len * 0.5 + hw;
    let corner = vec2f(f32(vi & 1u) * 2.0 - 1.0, f32(vi >> 1u) * 2.0 - 1.0);
    let sprite = ru.v[16].x > 0.5;
    var lw = vec2f(len, w);
    var q = vec2f(corner.x * hl, corner.y * 1.5);
    if (sprite) {
        // A round dot `w` across, its quad a pixel wider for the edge.
        let rad = max(w * 0.5, 0.5);
        hw = rad + 1.0;
        hl = hw;
        along = vec2f(1.0, 0.0);
        lw = vec2f(rad, 0.0);
        q = corner * hw;
    }
    let qp = p + along * (corner.x * hl) + vec2f(-along.y, along.x) * (corner.y * hw);
    // Behind the disc: hidden PER PIXEL, so the limb stays a clean circle
    // (culling whole streaks left notches where they crossed it). A streak
    // wholly inside the disc is skipped here, before it costs a fragment.
    if (ru.v[4].w > 0.5 && p2.x < 0.0) {
        if (length(p - ru.v[5].xy) + length(vec2f(hl, hw)) < ru.v[5].z) { return o; }
        o.behind = 1.0;
    }
    o.sp = qp;
    o.pos = vec4f(qp.x / ru.v[0].x * 2.0 - 1.0, 1.0 - qp.y / ru.v[0].y * 2.0, 0.0, 1.0);
    o.q = q;
    o.col = col;
    o.lw = lw;
    return o;
}

@fragment
fn fs(o: VO) -> @location(0) vec4f {
    var k = 0.0;
    if (ru.v[16].x > 0.5) {
        // Sprite: solid in the middle, soft over the outer half, and at
        // least a pixel of edge.
        let r = length(o.q);
        k = 1.0 - smoothstep(o.lw.x * 0.5, o.lw.x + 0.5, r);
    } else {
        let d = max(abs(o.q.x) - o.lw.x * 0.5, 0.0) / o.lw.y;
        k = exp(-(o.q.y * o.q.y + d * d) * 2.2);
    }
    var c = o.col * k;
    if (ru.v[16].y > 0.5) {
        // Over: premultiplied, the colour times its coverage.
        let a = clamp(o.col.w * k, 0.0, 1.0);
        c = vec4f(o.col.rgb * a, a);
    }
    if (o.behind > 0.5) {
        // One pixel of antialiased edge at the limb.
        c *= clamp(length(o.sp - ru.v[5].xy) - ru.v[5].z + 0.5, 0.0, 1.0);
    }
    return c;
}
"#;

/// The shared pipelines; per-node state is a [`ParticleLayer`].
pub struct ParticleRaster {
    reset: wgpu::ComputePipeline,
    step: wgpu::ComputePipeline,
    tick: wgpu::ComputePipeline,
    animate: wgpu::ComputePipeline,
    sim_layout: wgpu::BindGroupLayout,
    draw: wgpu::RenderPipeline,
    /// Premultiplied over, for a Render whose blend is Over.
    draw_over: wgpu::RenderPipeline,
    draw_layout: wgpu::BindGroupLayout,
    /// TIMESTAMP_QUERY granted: a bounded catch-up measures its own steps.
    timestamps: bool,
    /// What an unread image input binds, and how inputs are sampled.
    blank: wgpu::TextureView,
    in_sampler: wgpu::Sampler,
}

/// A bounded catch-up's GPU clock: the first and last sim pass of one
/// encode stamped, resolved, and read back a frame later (mapped only in
/// [`ParticleRaster::after_submit`], once the encoder has gone).
struct SimClock {
    query: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    mapped: Arc<AtomicBool>,
    state: ClockState,
}

#[derive(Clone, Copy, PartialEq)]
enum ClockState {
    Idle,
    /// Stamped `steps` steps; waiting for the submit.
    Resolved(u64),
    /// Mapping, for that many steps.
    Mapping(u64),
}

struct RenderSlot {
    buf: wgpu::Buffer,
    bind: wgpu::BindGroup,
    over: bool,
}

pub struct ParticleLayer {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub width: u32,
    pub height: u32,
    pub dirty: bool,
    sim_buf: wgpu::Buffer,
    /// The animated records (at least one vec4, so it always binds), and
    /// the workgroups `animate` takes (0 = nothing animates).
    anim_buf: wgpu::Buffer,
    anim_groups: u32,
    /// Image inputs the graph reads, canvas-sized, rendered by the
    /// compositor before the sim (`input_target`); `inu` = (canvas px a
    /// format px, -, -, -). `inputs_gen` moves when a texture is
    /// (re)made, and the bind groups follow it.
    inputs: [Option<(wgpu::Texture, wgpu::TextureView)>; 4],
    inu: wgpu::Buffer,
    inputs_gen: u64,
    bound_gen: u64,
    state: Option<wgpu::Buffer>,
    sim_bind: Option<wgpu::BindGroup>,
    slots: u32,
    origin: i64,
    sim_hash: u64,
    renders: Vec<RenderSlot>,
    render_hash: u64,
    /// The frame `state` holds, when it holds one for `sim_hash`.
    at: Option<i64>,
    /// The frame asked for.
    want: i64,
    /// What the texture shows: (frame, render hash).
    drawn: Option<(i64, u64)>,
    checkpoints: BTreeMap<i64, wgpu::Buffer>,
    interval: i64,
    /// Steps run by the last encode, for tests.
    pub last_steps: u64,
    /// A bounded catch-up in flight: (frames done, frames to go in all).
    /// The texture keeps the last FINISHED picture meanwhile.
    pub progress: Option<(u64, u64)>,
    /// Where the catch-up in flight started.
    run_from: Option<i64>,
    /// GPU milliseconds a sim step costs, measured (or a first guess).
    ms_per_step: f32,
    clock: Option<SimClock>,
}

impl ParticleLayer {
    fn state_bytes(&self) -> u64 {
        16 + self.slots as u64 * 48
    }

    /// Checkpoints held, for tests.
    pub fn checkpoints(&self) -> Vec<i64> {
        self.checkpoints.keys().copied().collect()
    }
}

fn tex(binding: u32, vis: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn samp(binding: u32, vis: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn storage(binding: u32, read_only: bool, vis: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl ParticleRaster {
    pub fn new(device: &wgpu::Device) -> Self {
        let sim_src = sim_wgsl();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("particles-sim"),
            source: wgpu::ShaderSource::Wgsl(sim_src.into()),
        });
        let sim_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particles-sim"),
            entries: &[
                storage(0, false, wgpu::ShaderStages::COMPUTE),
                storage(1, false, wgpu::ShaderStages::COMPUTE),
                storage(2, true, wgpu::ShaderStages::COMPUTE),
                tex(3, wgpu::ShaderStages::COMPUTE),
                tex(4, wgpu::ShaderStages::COMPUTE),
                tex(5, wgpu::ShaderStages::COMPUTE),
                tex(6, wgpu::ShaderStages::COMPUTE),
                samp(7, wgpu::ShaderStages::COMPUTE),
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("particles-sim"),
            bind_group_layouts: &[Some(&sim_layout)],
            immediate_size: 0,
        });
        let kernel = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("particles-sim"),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let (reset, step, tick, animate) = (kernel("reset"), kernel("step"), kernel("tick"), kernel("animate"));

        let dmod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("particles-draw"),
            source: wgpu::ShaderSource::Wgsl(draw_wgsl().into()),
        });
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particles-draw"),
            entries: &[
                storage(0, true, wgpu::ShaderStages::VERTEX),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                tex(2, wgpu::ShaderStages::VERTEX),
                tex(3, wgpu::ShaderStages::VERTEX),
                tex(4, wgpu::ShaderStages::VERTEX),
                tex(5, wgpu::ShaderStages::VERTEX),
                samp(6, wgpu::ShaderStages::VERTEX),
            ],
        });
        let dpl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("particles-draw"),
            bind_group_layouts: &[Some(&draw_layout)],
            immediate_size: 0,
        });
        let add = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let over = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        };
        let pipe = |blend: wgpu::BlendComponent| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("particles-draw"),
            layout: Some(&dpl),
            vertex: wgpu::VertexState {
                module: &dmod,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &dmod,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState { color: blend, alpha: blend }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let (draw, draw_over) = (pipe(add), pipe(over));
        let timestamps = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let blank = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("particles-input-blank"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let in_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("particles-input"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self { reset, step, tick, animate, sim_layout, draw, draw_over, draw_layout, timestamps, blank, in_sampler }
    }

    pub fn make_layer(&self, device: &wgpu::Device, w: u32, h: u32) -> ParticleLayer {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("particles-layer"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let sim_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particles-table"),
            size: (SIM_VEC4S * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let anim_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particles-anim"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let inu = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particles-inputs-u"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        ParticleLayer {
            anim_buf,
            anim_groups: 0,
            inputs: [None, None, None, None],
            inu,
            inputs_gen: 0,
            bound_gen: u64::MAX,
            texture,
            view,
            width: w,
            height: h,
            dirty: true,
            sim_buf,
            state: None,
            sim_bind: None,
            slots: 0,
            origin: 0,
            sim_hash: u64::MAX,
            renders: Vec::new(),
            render_hash: u64::MAX,
            at: None,
            want: 0,
            drawn: None,
            checkpoints: BTreeMap::new(),
            interval: CHECKPOINT_INTERVAL,
            last_steps: 0,
            progress: None,
            run_from: None,
            ms_per_step: 0.0,
            clock: self.timestamps.then(|| SimClock {
                query: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("particles-clock"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 2,
                }),
                resolve: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("particles-clock-resolve"),
                    size: 16,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                readback: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("particles-clock-readback"),
                    size: 16,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                mapped: Arc::new(AtomicBool::new(false)),
                state: ClockState::Idle,
            }),
        }
    }

    /// After the encoder holding a stamped catch-up was submitted: start
    /// reading its clock back.
    pub fn after_submit(&self, layer: &mut ParticleLayer) {
        let Some(c) = &mut layer.clock else { return };
        if let ClockState::Resolved(n) = c.state {
            let flag = c.mapped.clone();
            c.readback.slice(..).map_async(wgpu::MapMode::Read, move |r| flag.store(r.is_ok(), Ordering::Release));
            c.state = ClockState::Mapping(n);
        }
    }

    /// A clock that has come back: fold its time per step into the
    /// estimate.
    fn read_clock(&self, queue: &wgpu::Queue, layer: &mut ParticleLayer) {
        let Some(c) = &mut layer.clock else { return };
        let ClockState::Mapping(n) = c.state else { return };
        if !c.mapped.swap(false, Ordering::Acquire) {
            return;
        }
        let ts: [u64; 2] = {
            let data = c.readback.slice(..).get_mapped_range().expect("mapped");
            bytemuck::pod_read_unaligned(&data[..16])
        };
        c.readback.unmap();
        c.state = ClockState::Idle;
        if ts[1] > ts[0] && n > 0 {
            let ms = (ts[1] - ts[0]) as f64 * queue.get_timestamp_period() as f64 / 1e6;
            let per = (ms / n as f64) as f32;
            if per.is_finite() && per > 0.0 {
                layer.ms_per_step = if layer.ms_per_step > 0.0 { layer.ms_per_step * 0.5 + per * 0.5 } else { per };
            }
        }
    }

    /// Hand the layer what to simulate and draw, and the frame; marks it
    /// dirty when the picture would differ from what it holds.
    pub fn set(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layer: &mut ParticleLayer,
        c: &Compiled,
        frame: i64,
    ) {
        self.read_clock(queue, layer);
        if c.sim_hash != layer.sim_hash {
            // A step costs about the same per slot whatever the edit: keep
            // the measured cost, scaled to the new slot count (a first
            // guess, about 2 ns a slot, until the clock has said).
            layer.ms_per_step = if layer.ms_per_step > 0.0 && layer.slots > 0 {
                layer.ms_per_step * c.slots as f32 / layer.slots as f32
            } else {
                c.slots as f32 * 2e-6
            };
            queue.write_buffer(&layer.sim_buf, 0, bytemuck::cast_slice(&c.sim));
            let anim_bytes = (c.anim.len() * 4).max(16) as u64;
            let mut rebind = false;
            if anim_bytes > layer.anim_buf.size() {
                layer.anim_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("particles-anim"),
                    size: anim_bytes.next_power_of_two(),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                rebind = true;
            }
            if !c.anim.is_empty() {
                queue.write_buffer(&layer.anim_buf, 0, bytemuck::cast_slice(&c.anim));
            }
            layer.anim_groups = c.anim.first().map_or(0, |r| r.to_bits().div_ceil(64));
            if c.slots != layer.slots || layer.state.is_none() {
                layer.slots = c.slots;
                let state = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("particles-state"),
                    size: layer.state_bytes(),
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                layer.state = Some(state);
                rebind = true;
                // The draw bind groups point at the old state buffer.
                layer.renders.clear();
                layer.render_hash = u64::MAX;
            }
            if rebind {
                layer.bound_gen = u64::MAX;
            }
            layer.origin = c.origin;
            layer.sim_hash = c.sim_hash;
            layer.checkpoints.clear();
            layer.interval = CHECKPOINT_INTERVAL;
            layer.at = None;
            layer.run_from = None;
            // (`drawn` survives: until the new sim catches up, the last
            // finished picture stays on screen.)
            layer.drawn = layer.drawn.map(|(f, _)| (f, u64::MAX));
        }
        // How the inputs map onto the sim's pixels (canvas px a format px).
        queue.write_buffer(&layer.inu, 0, bytemuck::cast_slice(&[c.proxy, 0.0, 0.0, 0.0]));
        // A new state, anim table or input texture: bind them all again
        // (the draws too — they read the state and the inputs).
        if layer.bound_gen != layer.inputs_gen {
            if let Some(state) = &layer.state {
                let views: Vec<&wgpu::TextureView> =
                    layer.inputs.iter().map(|t| t.as_ref().map_or(&self.blank, |t| &t.1)).collect();
                let mut entries = vec![
                    wgpu::BindGroupEntry { binding: 0, resource: layer.sim_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: state.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: layer.anim_buf.as_entire_binding() },
                ];
                for (k, v) in views.iter().enumerate() {
                    entries.push(wgpu::BindGroupEntry { binding: 3 + k as u32, resource: wgpu::BindingResource::TextureView(v) });
                }
                entries.push(wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(&self.in_sampler) });
                entries.push(wgpu::BindGroupEntry { binding: 8, resource: layer.inu.as_entire_binding() });
                layer.sim_bind = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("particles-sim"),
                    layout: &self.sim_layout,
                    entries: &entries,
                }));
                layer.renders.clear();
                layer.render_hash = u64::MAX;
                layer.bound_gen = layer.inputs_gen;
            }
        }
        // The look, with the layer's size filled in.
        let mut rs = c.renders.clone();
        for r in &mut rs {
            r[0] = layer.width as f32;
            r[1] = layer.height as f32;
        }
        let rh = crate::diskcache::content_hash(&[bytemuck::cast_slice(&rs)]);
        if rh != layer.render_hash {
            if let Some(state) = &layer.state {
                while layer.renders.len() < rs.len() {
                    let buf = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("particles-render-u"),
                        size: (RENDER_VEC4S * 16) as u64,
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    let mut entries = vec![
                        wgpu::BindGroupEntry { binding: 0, resource: state.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: buf.as_entire_binding() },
                    ];
                    for (k, t) in layer.inputs.iter().enumerate() {
                        let v = t.as_ref().map_or(&self.blank, |t| &t.1);
                        entries.push(wgpu::BindGroupEntry { binding: 2 + k as u32, resource: wgpu::BindingResource::TextureView(v) });
                    }
                    entries.push(wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&self.in_sampler) });
                    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("particles-draw"),
                        layout: &self.draw_layout,
                        entries: &entries,
                    });
                    layer.renders.push(RenderSlot { buf, bind, over: false });
                }
                layer.renders.truncate(rs.len());
                for (slot, r) in layer.renders.iter_mut().zip(&rs) {
                    queue.write_buffer(&slot.buf, 0, bytemuck::cast_slice(r));
                    slot.over = r[65] > 0.5;
                }
            }
            layer.render_hash = rh;
        }
        layer.want = frame;
        if layer.drawn != Some((frame, layer.render_hash)) {
            layer.dirty = true;
        }
    }

    /// Keep a canvas-sized texture for each image input the graph reads
    /// (`used`), drop the rest. Call before [`Self::set`], which binds them.
    pub fn ensure_inputs(&self, device: &wgpu::Device, layer: &mut ParticleLayer, used: [bool; 4], w: u32, h: u32) {
        for (k, u) in used.iter().enumerate() {
            let fits = layer.inputs[k].as_ref().is_some_and(|t| t.0.width() == w && t.0.height() == h);
            if *u && !fits {
                let t = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("particles-input"),
                    size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                });
                let v = t.create_view(&Default::default());
                layer.inputs[k] = Some((t, v));
                layer.inputs_gen += 1;
            } else if !*u && layer.inputs[k].is_some() {
                layer.inputs[k] = None;
                layer.inputs_gen += 1;
            }
        }
    }

    /// Where the compositor renders image input `k`.
    pub fn input_target<'a>(&self, layer: &'a ParticleLayer, k: usize) -> Option<&'a wgpu::TextureView> {
        layer.inputs.get(k)?.as_ref().map(|t| &t.1)
    }

    fn dispatch(&self, encoder: &mut wgpu::CommandEncoder, layer: &ParticleLayer, pipe: &wgpu::ComputePipeline, n: u32) {
        let Some(bind) = &layer.sim_bind else { return };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("particles-sim"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, bind, &[]);
        pass.dispatch_workgroups(n, 1, 1);
    }

    /// `n` frames of simulation in ONE compute pass: step, tick, step,
    /// tick… (dispatches in a pass run in order).
    fn run(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        layer: &ParticleLayer,
        groups: u32,
        n: u64,
        stamp: (bool, bool),
    ) {
        let Some(bind) = &layer.sim_bind else { return };
        if n == 0 {
            return;
        }
        let ts = layer.clock.as_ref().filter(|_| stamp.0 || stamp.1).map(|c| wgpu::ComputePassTimestampWrites {
            query_set: &c.query,
            beginning_of_pass_write_index: stamp.0.then_some(0),
            end_of_pass_write_index: stamp.1.then_some(1),
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("particles-sim"),
            timestamp_writes: ts,
        });
        pass.set_bind_group(0, bind, &[]);
        for _ in 0..n {
            if layer.anim_groups > 0 {
                pass.set_pipeline(&self.animate);
                pass.dispatch_workgroups(layer.anim_groups, 1, 1);
            }
            pass.set_pipeline(&self.step);
            pass.dispatch_workgroups(groups, 1, 1);
            pass.set_pipeline(&self.tick);
            pass.dispatch_workgroups(1, 1, 1);
        }
    }

    /// Keep a checkpoint of frame `f`, thinning the set to fit the budget.
    fn checkpoint(&self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder, layer: &mut ParticleLayer, f: i64) {
        let bytes = layer.state_bytes();
        if bytes > CHECKPOINT_BUDGET || (f - layer.origin) % layer.interval != 0 || layer.checkpoints.contains_key(&f) {
            return;
        }
        while (layer.checkpoints.len() as u64 + 1) * bytes > CHECKPOINT_BUDGET {
            layer.interval *= 2;
            let (iv, o) = (layer.interval, layer.origin);
            layer.checkpoints.retain(|k, _| (k - o) % iv == 0);
            if (f - o) % iv != 0 {
                return;
            }
        }
        let Some(state) = &layer.state else { return };
        let ck = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particles-checkpoint"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(state, 0, &ck, 0, bytes);
        layer.checkpoints.insert(f, ck);
    }

    /// Bring the state to the frame asked for and draw it. With a
    /// `budget` (GPU ms, the interactive viewer) a long catch-up runs only
    /// as many steps as fit and leaves the last finished picture up,
    /// [`ParticleLayer::progress`] saying how far it got; the next encode
    /// carries on. Without one (a Write, a bake, a capture) it runs to the
    /// frame.
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        layer: &mut ParticleLayer,
        budget: Option<f32>,
    ) {
        layer.last_steps = 0;
        let allowed = budget.map_or(u64::MAX, |ms| ((ms / layer.ms_per_step.max(1e-4)).floor() as u64).max(1));
        let stamp = budget.is_some() && layer.clock.as_ref().is_some_and(|c| c.state == ClockState::Idle);
        let groups = layer.slots.div_ceil(256).max(1);
        let t = layer.want;
        if layer.slots > 0 && layer.state.is_some() {
            if t <= layer.origin {
                if layer.at != Some(layer.origin) {
                    self.dispatch(encoder, layer, &self.reset, groups);
                    layer.at = Some(layer.origin);
                }
            } else {
                let live = layer.at.filter(|a| *a <= t && *a >= layer.origin);
                let ck = layer.checkpoints.range(..=t).next_back().map(|(k, _)| *k);
                let mut cur = match (live, ck) {
                    (Some(a), Some(k)) if k > a => {
                        self.restore(encoder, layer, k);
                        k
                    }
                    (Some(a), _) => a,
                    (None, Some(k)) => {
                        self.restore(encoder, layer, k);
                        k
                    }
                    (None, None) => {
                        self.dispatch(encoder, layer, &self.reset, groups);
                        layer.origin
                    }
                };
                // Every pass costs the backend a command buffer (Metal
                // gives up at 4096 outstanding), so a run of steps is ONE
                // pass, broken only to copy a checkpoint aside — and a
                // long catch-up checkpoints more coarsely, so it breaks
                // at most ~32 times however far it has to go.
                let mut coarse = layer.interval.max(1);
                while (t - cur) / coarse > 32 {
                    coarse *= 2;
                }
                // This encode's share, laid out first so the clock knows
                // which pass is the last.
                let stop = t.min(cur.saturating_add(allowed.min(i64::MAX as u64) as i64));
                let from = *layer.run_from.get_or_insert(cur);
                let mut segs = Vec::new();
                let mut c = cur;
                while c < stop {
                    let next = layer.origin + ((c - layer.origin).div_euclid(coarse) + 1) * coarse;
                    let end = next.min(stop);
                    segs.push((c, end, end == next));
                    c = end;
                }
                let n = segs.len();
                for (k, (a, b, ck)) in segs.into_iter().enumerate() {
                    self.run(encoder, layer, groups, (b - a) as u64, (stamp && k == 0, stamp && k + 1 == n));
                    layer.last_steps += (b - a) as u64;
                    cur = b;
                    if ck {
                        self.checkpoint(device, encoder, layer, cur);
                    }
                }
                if stamp && n > 0 {
                    if let Some(c) = &mut layer.clock {
                        encoder.resolve_query_set(&c.query, 0..2, &c.resolve, 0);
                        encoder.copy_buffer_to_buffer(&c.resolve, 0, &c.readback, 0, 16);
                        c.state = ClockState::Resolved(layer.last_steps);
                    }
                }
                layer.at = Some(cur);
                if cur < t {
                    // Not there yet: keep the finished picture, come back.
                    let span = (t - from).max(1) as u64;
                    layer.progress = Some(((cur - from).max(0) as u64, span));
                    layer.dirty = true;
                    return;
                }
            }
        }
        layer.progress = None;
        layer.run_from = None;
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("particles-draw"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &layer.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if layer.slots > 0 {
                for r in &layer.renders {
                    pass.set_pipeline(if r.over { &self.draw_over } else { &self.draw });
                    pass.set_bind_group(0, &r.bind, &[]);
                    pass.draw(0..4, 0..layer.slots);
                }
            }
        }
        layer.drawn = Some((t, layer.render_hash));
        layer.dirty = false;
    }

    fn restore(&self, encoder: &mut wgpu::CommandEncoder, layer: &ParticleLayer, k: i64) {
        if let (Some(state), Some(ck)) = (&layer.state, layer.checkpoints.get(&k)) {
            encoder.copy_buffer_to_buffer(ck, 0, state, 0, layer.state_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(src: &str) {
        let module = naga::front::wgsl::parse_str(src).expect("parses");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .expect("validates");
    }

    #[test]
    fn sim_wgsl_validates() {
        validate(&sim_wgsl());
    }

    #[test]
    fn draw_wgsl_validates() {
        validate(&draw_wgsl());
    }
}
