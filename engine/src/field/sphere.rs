//! A field graph evaluated ON A SPHERE: what a Noise draws when its
//! projection is `Latlong`.
//!
//! A flat noise wrapped round a ball pinches at the poles and has a seam
//! where its edges meet. So the picture is never the domain here: each
//! pixel of the latlong is a point on a sphere, and every generator in the
//! graph is evaluated at that point in 3D. The unwrapped picture is
//! stretched towards its top and bottom edges, exactly as much as wrapping
//! it back (a Sphere, an Env) squeezes it.
//!
//! **The space.** x right, y DOWN (the flat field's), z at whoever faces
//! the picture's centre; the same mapping as a Planet's map and the Sphere
//! node's, in the field's own axes. The radius makes the equator as long as
//! the flat picture is wide ([`radius`]), so a graph keeps its feature size
//! when the projection is switched.
//!
//! **What each node means here.** fBm and Voronoi are 3D; the evolution of
//! an fBm is a fourth dimension ([`SPHERE_WGSL`] `nzs_fbm`), and at phase 0
//! it IS the prelude's `fbm_core`, so a still latlong costs what a flat one
//! does. A Warp's offset pushes the point in 3D (the third component is the
//! first driver at a moved seed); its curl is the surface curl, which has no
//! axis and so no pole. A Gradient differentiates along x or y of the space.
//! Coord, Shape and Roto are DRAWN on the latlong and stay there
//! ([`to_flat`]): a Coord y is latitude, a Coord x has a seam because
//! longitude does.

use super::*;

/// What a Warp adds to the seed for its third component.
pub const DZ_SEED: f32 = 57.0;

/// Keeps the lattice's planes off the sphere's own symmetry planes.
const SHIFT: [f32; 3] = [17.31, 5.77, 29.13];

/// The sphere's radius in field units: the equator is `scale` long, the
/// width of the flat picture.
pub fn radius(scale: f32) -> f32 {
    scale.max(1e-4) / std::f32::consts::TAU
}

/// The point on the sphere a flat field point (0..`scale` across, half that
/// down) wraps to.
pub fn of_flat(p: [f32; 2], scale: f32) -> [f32; 3] {
    let s = scale.max(1e-4);
    let (lon, lat) = (
        (p[0] / s - 0.5) * std::f32::consts::TAU,
        (p[1] / s * 2.0 - 0.5) * std::f32::consts::PI,
    );
    let r = radius(s);
    [lon.sin() * lat.cos() * r, lat.sin() * r, lon.cos() * lat.cos() * r]
}

/// The flat field point a sphere point unwraps to (any radius: a Warp moves
/// points off the surface).
pub fn to_flat(p: [f32; 3], scale: f32) -> [f32; 2] {
    let n = dir(p);
    [
        (n[0].atan2(n[2]) / std::f32::consts::TAU + 0.5) * scale,
        (n[1].clamp(-1.0, 1.0).asin() / std::f32::consts::PI + 0.5) * 0.5 * scale,
    ]
}

fn dir(p: [f32; 3]) -> [f32; 3] {
    let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-12);
    p.map(|x| x / l)
}

/// The helpers a sphere graph's functions call, declared once ahead of them.
pub const SPHERE_WGSL: &str = r#"
// The point a latlong pixel shows: f = (format w, h, radius).
fn nzs_point(pos: vec2f, f: vec3f) -> vec3f {
    let lon = (pos.x / f.x - 0.5) * 6.28318531;
    let lat = (pos.y / f.y - 0.5) * 3.14159265;
    let c = cos(lat);
    return vec3f(sin(lon) * c, sin(lat), cos(lon) * c) * f.z;
}
fn nzs_dir(p: vec3f) -> vec3f {
    return p / max(length(p), 1e-12);
}
fn nzs_flat(p: vec3f, scale: f32) -> vec2f {
    let n = nzs_dir(p);
    return vec2f(atan2(n.x, n.z) * 0.15915494 + 0.5,
        (asin(clamp(n.y, -1.0, 1.0)) * 0.31830989 + 0.5) * 0.5) * scale;
}
// Gradient noise with a fourth axis. A corner's gradient is the 3D one plus
// a w component out of the same hash, and the w cell moves the SEED, by
// nothing for cell 0: at w = 0 this is fbm_noise.
fn nzs_noise(p: vec3f, w: f32, seed: u32) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let iw = floor(w);
    let fw = w - iw;
    let uw = fw * fw * fw * (fw * (fw * 6.0 - 15.0) + 10.0);
    var acc = 0.0;
    for (var l = 0; l < 2; l = l + 1) {
        let s = seed + bitcast<u32>(i32(iw) + l) * 0x9e3779b9u;
        let dw = fw - f32(l);
        let ww = select(1.0 - uw, uw, l == 1);
        for (var k = 0u; k < 8u; k = k + 1u) {
            let c = vec3f(f32(k & 1u), f32((k >> 1u) & 1u), f32((k >> 2u) & 1u));
            let q = i + c;
            let g = fbm_grad(q, s);
            let h = fbm_hash(bitcast<u32>(i32(q.z)) ^ fbm_hash(bitcast<u32>(i32(q.x)) ^ fbm_hash(bitcast<u32>(i32(q.y)) ^ s)));
            let gw = f32(h & 0xffffu) / 65535.0 * 2.0 - 1.0;
            let m = mix(vec3f(1.0) - u, u, c);
            acc += (dot(g, f - c) + gw * dw) * m.x * m.y * m.z * ww;
        }
    }
    return acc * 1.6;
}
// `lz` > 0 loops the evolution: each octave crossfades two samples a span
// apart, variance-preserving, so the contrast holds across the loop.
fn nzs_fbm(q: vec3f, w: f32, lz: f32, oct_in: u32, lacunarity: f32, gain: f32, seed: u32, mode: f32) -> f32 {
    let p0 = q + vec3f(17.31, 5.77, 29.13);
    if (w == 0.0) { return fbm_core(p0, oct_in, lacunarity, gain, seed, mode); }
    var t = 0.0;
    var w0 = w;
    var w1 = w;
    if (lz > 0.0) {
        t = w / lz - floor(w / lz);
        w0 = lz * t;
        w1 = w0 - lz;
    }
    let wl = 1.0 / sqrt((1.0 - t) * (1.0 - t) + t * t);
    let oct = clamp(oct_in, 1u, __FBM_MAX__u);
    var amp = 1.0;
    var freq = 1.0;
    var sum = 0.0;
    var norm = 0.0;
    var norm2 = 0.0;
    for (var i = 0u; i < oct; i = i + 1u) {
        var n = nzs_noise(p0 * freq, w0 * freq, seed + i * 8191u);
        if (lz > 0.0) {
            n = (n * (1.0 - t) + nzs_noise(p0 * freq, w1 * freq, seed + i * 8191u) * t) * wl;
        }
        if (mode == 1.0) {
            sum += abs(n) * amp;
        } else if (mode == 2.0) {
            let r = 1.0 - abs(n);
            sum += r * r * amp;
        } else {
            sum += n * amp;
        }
        norm += amp;
        norm2 += amp * amp;
        amp *= gain;
        freq *= lacunarity;
    }
    return fbm_finish(sum, norm, norm2, mode);
}
fn nzs_hash(c: vec3f, seed: u32) -> u32 {
    return fbm_hash(bitcast<u32>(i32(c.x)) ^ fbm_hash(bitcast<u32>(i32(c.y)) ^ fbm_hash(bitcast<u32>(i32(c.z)) ^ seed)));
}
fn nzs_metric3(d: vec3f, metric: f32, e: f32) -> f32 {
    if (metric == 1.0) { return abs(d.x) + abs(d.y) + abs(d.z); }
    if (metric == 2.0) { return max(max(abs(d.x), abs(d.y)), abs(d.z)); }
    if (metric == 3.0) {
        let ee = max(e, 0.1);
        return pow(pow(abs(d.x), ee) + pow(abs(d.y), ee) + pow(abs(d.z), ee), 1.0 / ee);
    }
    return length(d);
}
// The 3D twin of nzf_voronoi: 27 cells, the same orbit in x and y.
fn nzs_voronoi(p: vec3f, jit: f32, seed: u32, mode: f32, t: f32, mx: vec4f, sxy: vec3f) -> f32 {
    let base = floor(p);
    let j = clamp(jit, 0.0, 1.0);
    let cs = cos(t);
    let sn = sin(t);
    var f1 = 1e9;
    var f2 = 1e9;
    var best = vec3f(0.0);
    var bestp = vec3f(0.0);
    var sm = 0.0;
    let ks = max(mx.z, 1e-4);
    for (var k = 0; k < 27; k = k + 1) {
        let c = base + vec3f(f32(k % 3), f32((k / 3) % 3), f32(k / 9)) - vec3f(1.0);
        let h = nzs_hash(c, seed);
        let h2 = fbm_hash(h);
        var o = (vec3f(f32(h & 0xffffu), f32(h >> 16u), f32(h2 & 0xffffu)) / 65535.0 - vec3f(0.5)) * j;
        o = vec3f(cs * o.x - sn * o.y, sn * o.x + cs * o.y, o.z);
        let fp = c + vec3f(0.5) + o;
        let d = nzs_metric3(p - fp, mx.x, mx.y);
        sm += exp(-d / ks);
        if (d < f1) {
            f2 = f1;
            f1 = d;
            best = c;
            bestp = fp;
        } else if (d < f2) {
            f2 = d;
        }
    }
    if (mode == 1.0) { return clamp(f2, 0.0, 1.0); }
    if (mode == 2.0) { return clamp(f2 - f1, 0.0, 1.0); }
    if (mode == 3.0) { return f32(nzs_hash(best, seed + 7919u) & 0xffffffu) / 16777215.0; }
    if (mode == 4.0) { return bestp.x * sxy.x; }
    if (mode == 5.0) { return bestp.y * sxy.y; }
    if (mode == 6.0) { return clamp(-ks * log(max(sm, 1e-30)), 0.0, 1.0); }
    return clamp(f1, 0.0, 1.0);
}
"#;

fn noise4(p: [f32; 3], w: f32, seed: u32) -> f32 {
    let fade = |t: f32| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let i = p.map(f32::floor);
    let f = [p[0] - i[0], p[1] - i[1], p[2] - i[2]];
    let u = f.map(fade);
    let (iw, fw) = (w.floor(), w - w.floor());
    let uw = fade(fw);
    let mut acc = 0.0;
    for l in 0..2i32 {
        let s = seed.wrapping_add(((iw as i32).wrapping_add(l) as u32).wrapping_mul(0x9e37_79b9));
        let dw = fw - l as f32;
        let ww = if l == 1 { uw } else { 1.0 - uw };
        for k in 0..8u32 {
            let c = [(k & 1) as f32, ((k >> 1) & 1) as f32, ((k >> 2) & 1) as f32];
            let q = [i[0] + c[0], i[1] + c[1], i[2] + c[2]];
            let g = grad3(q, s);
            let z = |x: f32| (x as i32) as u32;
            let h = hash_u32(z(q[2]) ^ hash_u32(z(q[0]) ^ hash_u32(z(q[1]) ^ s)));
            let gw = (h & 0xffff) as f32 / 65535.0 * 2.0 - 1.0;
            let m: f32 = (0..3).map(|a| (1.0 - u[a]) * (1.0 - c[a]) + u[a] * c[a]).product();
            let d: f32 = (0..3).map(|a| g[a] * (f[a] - c[a])).sum();
            acc += (d + gw * dw) * m * ww;
        }
    }
    acc * 1.6
}

fn hash3(c: [f32; 3], seed: u32) -> u32 {
    let z = |x: f32| (x as i32) as u32;
    hash_u32(z(c[0]) ^ hash_u32(z(c[1]) ^ hash_u32(z(c[2]) ^ seed)))
}

#[allow(clippy::too_many_arguments)]
fn voronoi3(p: [f32; 3], jit: f32, seed: u32, mode: f32, t: f32, mx: [f32; 3], sxy: [f32; 3]) -> f32 {
    let base = p.map(f32::floor);
    let j = jit.clamp(0.0, 1.0);
    let (sn, cs) = t.sin_cos();
    let (mut f1, mut f2, mut best, mut bestp) = (1e9f32, 1e9f32, [0.0f32; 3], [0.0f32; 3]);
    let ks = mx[2].max(1e-4);
    let mut sm = 0.0f32;
    for k in 0..27 {
        let n = [k % 3, (k / 3) % 3, k / 9];
        let c = [0, 1, 2].map(|a| base[a] + n[a] as f32 - 1.0);
        let h = hash3(c, seed);
        let h2 = hash_u32(h);
        let o = [h & 0xffff, h >> 16, h2 & 0xffff].map(|b| (b as f32 / 65535.0 - 0.5) * j);
        let o = [cs * o[0] - sn * o[1], sn * o[0] + cs * o[1], o[2]];
        let fp: [f32; 3] = std::array::from_fn(|a| c[a] + 0.5 + o[a]);
        let d = super::metric_len(&[p[0] - fp[0], p[1] - fp[1], p[2] - fp[2]], mx[0], mx[1]);
        sm += (-d / ks).exp();
        if d < f1 {
            f2 = f1;
            f1 = d;
            best = c;
            bestp = fp;
        } else if d < f2 {
            f2 = d;
        }
    }
    match mode as i32 {
        1 => f2.clamp(0.0, 1.0),
        2 => (f2 - f1).clamp(0.0, 1.0),
        3 => (hash3(best, seed.wrapping_add(7919)) & 0x00ff_ffff) as f32 / 16777215.0,
        4 => bestp[0] * sxy[0],
        5 => bestp[1] * sxy[1],
        6 => (-ks * sm.max(1e-30).ln()).clamp(0.0, 1.0),
        _ => f1.clamp(0.0, 1.0),
    }
}

/// [`super::eval_cpu`] on the sphere: the graph at the 3D point `p`.
pub fn eval_cpu(g: &FieldGraph, p: [f32; 3], scale: f32, seed: f32, phase: f32, mask: f32) -> f32 {
    eval_frame(g, p, scale, seed, &Frame::still(phase), mask)
}

/// [`eval_cpu`] at a whole [`Frame`] (an fBm loop, a Time node).
pub fn eval_frame(g: &FieldGraph, p: [f32; 3], scale: f32, seed: f32, fr: &Frame, mask: f32) -> f32 {
    let Some(out) = g.output() else { return 0.0 };
    Walk { g, scale, fr: *fr, mask, volume: false }.node(out, p, seed, 0)
}

/// The graph at a point of a POSITION pass ([`Space::Volume`]): the
/// generators as on the sphere, a drawn node at the point's x and y, a curl
/// turning in the xy plane.
pub fn eval_volume(g: &FieldGraph, p: [f32; 3], seed: f32, fr: &Frame, mask: f32) -> f32 {
    let Some(out) = g.output() else { return 0.0 };
    Walk { g, scale: 1.0, fr: *fr, mask, volume: true }.node(out, p, seed, 0)
}

struct Walk<'a> {
    g: &'a FieldGraph,
    scale: f32,
    fr: Frame,
    mask: f32,
    volume: bool,
}

impl Walk<'_> {
    fn node(&self, id: NodeId, p: [f32; 3], sd: f32, depth: u32) -> f32 {
        if depth > 64 {
            return 0.0;
        }
        let Some(f) = self.g.nodes.get(&id) else { return 0.0 };
        let wired = |i: usize, q: [f32; 3], s: f32| {
            self.g.input_of(id, i).map(|src| self.node(src, q, s, depth + 1))
        };
        let arg = |i: usize, lit: f32| wired(i, p, sd).unwrap_or(lit);
        if self.g.disabled.contains(&id) {
            return match f.bypass() {
                super::Bypass::Input => arg(0, f.unwired(0)),
                super::Bypass::Zero => 0.0,
                super::Bypass::One => 1.0,
            };
        }
        match *f {
            FieldNode::Fbm { mode, scale, offset, lacunarity, gain, seed, octaves, speed, uniform, more } => {
                let su = arg(7, uniform);
                let sx = (arg(0, scale[0]) * su).abs().max(1e-5);
                let sy = (arg(1, scale[1]) * su).abs().max(1e-5);
                let pc = [arg(8, p[0]), arg(9, p[1]), p[2]];
                let q = [(pc[0] + arg(2, offset[0])) / sx, (pc[1] + arg(3, offset[1])) / sy, pc[2] / sx];
                let q = [0, 1, 2].map(|a| q[a] + SHIFT[a]);
                let (lac, gn) = (arg(4, lacunarity), arg(5, gain));
                let seed = (arg(6, seed) + sd).max(0.0) as u32;
                let w = self.fr.phase * speed;
                if w == 0.0 {
                    return fbm_cpu(q, octaves, lac, gn, seed, mode.code());
                }
                // The loop: each octave crossfades two evolution samples a
                // span apart, variance-preserving (`nzs_fbm`).
                let lz = loop_span(more.loop_len, self.fr.rate, speed);
                let (mut t, mut w0, mut w1) = (0.0f32, w, w);
                if lz > 0.0 {
                    t = w / lz - (w / lz).floor();
                    w0 = lz * t;
                    w1 = w0 - lz;
                }
                let wl = 1.0 / ((1.0 - t) * (1.0 - t) + t * t).sqrt();
                fbm_sum(octaves, lac, gn, seed, mode.code(), |fr, s| {
                    let a = noise4(q.map(|x| x * fr), w0 * fr, s);
                    if lz > 0.0 {
                        (a * (1.0 - t) + noise4(q.map(|x| x * fr), w1 * fr, s) * t) * wl
                    } else {
                        a
                    }
                })
            }
            FieldNode::Voronoi { mode, scale, jitter, seed, speed, more } => {
                let sx = arg(0, scale[0]).abs().max(1e-5);
                let sy = arg(1, scale[1]).abs().max(1e-5);
                let seed = (arg(3, seed) + sd).max(0.0) as u32;
                let pc = [arg(4, p[0]), arg(5, p[1]), p[2]];
                let q = [pc[0] / sx, pc[1] / sy, pc[2] / sx];
                voronoi3(
                    q,
                    arg(2, jitter),
                    seed,
                    mode.code(),
                    self.fr.phase * speed,
                    [more.metric as u32 as f32, more.exponent, more.smooth],
                    [sx, sy, sx],
                )
            }
            FieldNode::Warp { mode: WarpMode::Offset, amount } => {
                let amt = arg(WARP_AMOUNT, amount);
                let d = [arg(1, 0.0), arg(WARP_Y, 0.0), wired(1, p, sd + DZ_SEED).unwrap_or(0.0)];
                wired(0, [0, 1, 2].map(|a| p[a] + d[a] * amt), sd).unwrap_or(0.0)
            }
            FieldNode::Warp { mode: WarpMode::Curl, amount } => {
                let amt = arg(WARP_AMOUNT, amount);
                let e = 1.0 / 512.0;
                let g = [0, 1, 2].map(|a| {
                    let at = |s: f32| {
                        let mut q = p;
                        q[a] += s;
                        wired(1, q, sd).unwrap_or(0.0)
                    };
                    (at(e) - at(-e)) / (2.0 * e)
                });
                let c = if self.volume {
                    [g[1], -g[0], 0.0]
                } else {
                    let n = dir(p);
                    [g[1] * n[2] - g[2] * n[1], g[2] * n[0] - g[0] * n[2], g[0] * n[1] - g[1] * n[0]]
                };
                wired(0, [0, 1, 2].map(|a| p[a] + c[a] * amt), sd).unwrap_or(0.0)
            }
            FieldNode::Gradient { axis, step } => {
                let e = step.max(1e-4);
                let at = |s: f32| {
                    let mut q = p;
                    q[if axis == Axis::X { 0 } else { 1 }] += s;
                    wired(0, q, sd).unwrap_or(0.0)
                };
                (at(e) - at(-e)) / (2.0 * e)
            }
            // Carried in the xy plane.
            FieldNode::Advect { dir, amount, period } => {
                let k = arg(3, amount);
                let v = [arg(1, dir[0]) * k, arg(2, dir[1]) * k];
                let t0 = advect_phase(period, self.fr.tick);
                let t1 = t0 + 0.5 - (t0 + 0.5).floor();
                let a = wired(0, [p[0] - v[0] * t0, p[1] - v[1] * t0, p[2]], sd).unwrap_or(0.0);
                let b = wired(0, [p[0] - v[0] * t1, p[1] - v[1] * t1, p[2]], sd).unwrap_or(0.0);
                a + (b - a) * (1.0 - 2.0 * t0).abs()
            }
            // The point's x and y turned, its z kept.
            FieldNode::Xform { mode, .. } => {
                let c = [arg(1, f.unwired(1)), arg(2, f.unwired(2))];
                let a = arg(3, f.unwired(3));
                let b = if mode.params().len() > 1 { arg(4, f.unwired(4)) } else { 0.0 };
                let q = xform_cpu([p[0], p[1]], c, a, b, mode);
                wired(0, [q[0], q[1], p[2]], sd).unwrap_or(0.0)
            }
            // Pointwise, or drawn on the picture: the flat arithmetic, with
            // the sources asked at the 3D point. None of these moves it.
            _ => {
                let flat = if self.volume { [p[0], p[1]] } else { to_flat(p, self.scale) };
                eval_one(f, flat, sd, &self.fr, self.mask, &mut |i, _, s| wired(i, p, s))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_flat_point_round_trips() {
        for p in [[0.5, 0.25], [0.1, 0.05], [0.93, 0.44]] {
            for scale in [1.0, 3.5] {
                let q = p.map(|x| x * scale);
                let b = to_flat(of_flat(q, scale), scale);
                assert!((q[0] - b[0]).abs() < 1e-4 && (q[1] - b[1]).abs() < 1e-4, "{q:?} {b:?}");
            }
        }
        // The picture's centre faces +z, its right is +x, its top is -y.
        let near = |a: [f32; 3], b: [f32; 3]| (0..3).all(|i| (dir(a)[i] - b[i]).abs() < 1e-5);
        assert!(near(of_flat([0.5, 0.25], 1.0), [0.0, 0.0, 1.0]));
        assert!(near(of_flat([0.75, 0.25], 1.0), [1.0, 0.0, 0.0]));
        assert!(near(of_flat([0.3, 0.0], 1.0), [0.0, -1.0, 0.0]));
    }

    /// The fourth axis starts where the 3D noise is, and does not jump.
    #[test]
    fn evolution_leaves_the_still_field_smoothly() {
        for k in 0..40 {
            let p = [k as f32 * 0.37, k as f32 * -0.61, k as f32 * 0.13];
            assert!((noise4(p, 0.0, 7) - noise3(p, 7)).abs() < 1e-6);
            for w in [1.0, 2.0, 5.0] {
                assert!((noise4(p, w - 1e-4, 7) - noise4(p, w + 1e-4, 7)).abs() < 5e-3);
            }
        }
    }
}
