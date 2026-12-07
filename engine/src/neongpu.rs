//! Neon Render's layer: models drawn as dark glossy facets with glowing
//! edges, into a per-node texture the fused pass samples
//! (`SourceBinding::Neon`). `nodes::neon` builds the [`Scene`].
//!
//! Per shutter sample, one 4x multisampled pass with a depth buffer, and
//! three pipelines: **fill** (faces, lit, with a glint and what they
//! mirror), **hull** (back faces pushed out along smooth normals, showing
//! only past the fill: the outline) and **lines** (a screen-space quad per
//! edge, pulled just in front). Fills, then hulls, then lines, across the
//! whole scene, so a line's soft edge lies over whatever is behind it.
//! A Model with a picture on its image input fills with that picture
//! instead, laid on through its UVs and drawn as it is (straight emissive:
//! no light, no glint, no mirror). The compositor renders the picture's
//! subtree into the layer's [`NeonLayer::input_target`] first.
//! Samples are averaged, then **bloom**: what is over the threshold is
//! halved again and again, and the halves added back up (6 levels, so the
//! widest glow is a share of the frame and a proxy looks the same).
//!
//! Everything is in VIEW space: the camera at the origin looking down −Z.
//! Depth is reversed. Nothing is read back; nothing is drawn while the
//! scene holds still.

use crate::model3d::{Corner, Line, Model};
use std::collections::HashMap;
use std::sync::Arc;

/// Multisampling of the colour pass.
const MSAA: u32 = 4;
/// Halvings in the bloom.
const LEVELS: usize = 6;
const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// One shutter sample's camera and lights; `struct Frame` in the WGSL.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FrameU {
    /// Clip per view unit in x and y (at distance 1), near, 1 = no
    /// perspective.
    pub lens: [f32; 4],
    /// Picture size; the sample's nudge, in clip units.
    pub img: [f32; 4],
    /// Pixels per unit (at distance 1), far, then the sample's range in
    /// `reflected`.
    pub scale: [f32; 4],
    pub ambient: [f32; 4],
    pub key: [f32; 4],
    pub key_dir: [f32; 4],
    pub left: [f32; 4],
    pub left_dir: [f32; 4],
    pub right: [f32; 4],
    pub right_dir: [f32; 4],
    /// Working primaries → Rec.709, rows: the layer is Rec.709 (`neon_px`
    /// takes it back), and a Model's picture comes in working.
    pub from_working: [[f32; 4]; 3],
}

/// One model in one sample; `struct Placed`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PlacedU {
    /// Model space → view space.
    pub mv: [[f32; 4]; 4],
    /// Face colour; shininess.
    pub fill: [f32; 4],
    /// Tint; flags: 1 vertex colours, 2 palette lines, 4 the picture.
    pub tint: [f32; 4],
    /// Outline px, line px, brightness, glint.
    pub widths: [f32; 4],
    /// The lines' pull toward the eye, first bone, scene light, reflections.
    pub misc: [f32; 4],
    pub studio: [f32; 4],
    /// The studio light and the glint's eye, in view space.
    pub lamp: [f32; 4],
    pub eye: [f32; 4],
    /// How far in front of the glass what it mirrors stands; the lean.
    pub mirror: [f32; 4],
}

/// Something glossy faces light up with, in view space.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Reflected {
    /// Middle, radius.
    pub at: [f32; 4],
    /// rgb; w 1 = a lamp (which also lights), 0 = a model (a ball), 2 = a
    /// sun (`at` is the way to it, unit length).
    pub color: [f32; 4],
}

#[derive(Clone, Debug)]
pub struct Draw {
    /// Into [`Scene::meshes`].
    pub mesh: usize,
    pub outline: bool,
    pub line: bool,
    /// Into the layer's pictures ([`NeonLayer::input_target`]): the fill is
    /// that picture, through the UVs.
    pub texture: Option<usize>,
    pub u: PlacedU,
}

/// A frame to draw.
#[derive(Clone, Debug, Default)]
pub struct Scene {
    pub samples: Vec<(FrameU, Vec<Draw>)>,
    pub meshes: Vec<Arc<Model>>,
    pub bones: Vec<[[f32; 4]; 4]>,
    pub reflected: Vec<Reflected>,
    pub palette: [[f32; 4]; crate::nodes::neon::PALETTE],
    /// Strength, threshold, spread.
    pub bloom: [f32; 4],
    pub depth: bool,
}

impl Scene {
    fn hash(&self) -> u64 {
        let gens: Vec<u64> = self.meshes.iter().map(|m| m.gen).collect();
        let mut bytes: Vec<u8> = Vec::new();
        for (f, ds) in &self.samples {
            bytes.extend_from_slice(bytemuck::bytes_of(f));
            for d in ds {
                bytes.extend_from_slice(bytemuck::bytes_of(&d.u));
                bytes.extend_from_slice(&(d.mesh as u32).to_le_bytes());
                bytes.extend_from_slice(&d.texture.map_or(u32::MAX, |t| t as u32).to_le_bytes());
            }
        }
        crate::diskcache::content_hash(&[
            &bytes,
            bytemuck::cast_slice(&gens),
            bytemuck::cast_slice(&self.bones),
            bytemuck::cast_slice(&self.reflected),
            bytemuck::cast_slice(&self.palette),
            bytemuck::cast_slice(&self.bloom),
            &[self.depth as u8],
        ])
    }
}

pub const DRAW_WGSL: &str = r#"
struct Frame {
    lens: vec4f, img: vec4f, scale: vec4f, ambient: vec4f,
    key: vec4f, key_dir: vec4f, left: vec4f, left_dir: vec4f, right: vec4f, right_dir: vec4f,
    fw0: vec4f, fw1: vec4f, fw2: vec4f,
}
struct Placed {
    mv: mat4x4f,
    fill: vec4f, tint: vec4f, widths: vec4f, misc: vec4f,
    studio: vec4f, lamp: vec4f, eye: vec4f, mirror: vec4f,
}
struct Reflected { at: vec4f, color: vec4f }
struct Palette { c: array<vec4f, 8> }
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<uniform> D: Placed;
@group(0) @binding(2) var<storage, read> bones: array<mat4x4f>;
@group(0) @binding(3) var<storage, read> reflected: array<Reflected>;
@group(0) @binding(4) var<uniform> palette: Palette;
// A Model's picture (the fill pipeline only).
@group(1) @binding(0) var pic_samp: sampler;
@group(1) @binding(1) var pic: texture_2d<f32>;

// A lamp's reflection: the faces whose reflection points within this angle
// of it (radians) light up, with this share of its brightness, at most the
// cap.
const LAMP_SPREAD = 0.7;
const LAMP_MIRROR = 0.3;
const LAMP_MIRROR_CAP = 2.0;
// The brightest the lamps together may light a face.
const LAMP_CAP = 1.0;

// The vertex's own space -> view space, through its bones.
fn carry(j: vec4u, w: vec4f) -> mat4x4f {
    let b = u32(D.misc.y);
    return D.mv * (bones[b + j.x] * w.x + bones[b + j.y] * w.y + bones[b + j.z] * w.z + bones[b + j.w] * w.w);
}

// A direction, unit length (zero stays zero).
fn turn(m: mat4x4f, v: vec3f) -> vec3f {
    let w = (m * vec4f(v, 0.0)).xyz;
    return w * inverseSqrt(max(dot(w, w), 1e-20));
}

fn flat_view() -> bool { return F.lens.w > 0.5; }

// Pixels a unit covers at this distance from the camera.
fn px_per_unit(dist: f32) -> f32 {
    return F.scale.x / select(max(dist, F.lens.z), 1.0, flat_view());
}

// View space -> clip, depth reversed (1 near, 0 far).
fn to_clip(v: vec3f) -> vec4f {
    let d = -v.z;
    if (flat_view()) {
        return vec4f(v.xy * F.lens.xy + F.img.zw, 1.0 - (d - F.lens.z) / (F.scale.y - F.lens.z), 1.0);
    }
    return vec4f(v.xy * F.lens.xy + F.img.zw * d, F.lens.z, d);
}

fn flag(bit: u32) -> bool { return (u32(D.tint.w + 0.5) & bit) != 0u; }

// What the outline and lines glow: the vertex's colour, or the tint.
fn glow(vertex: vec4f) -> vec3f { return select(D.tint.rgb, vertex.rgb, flag(1u)); }

fn line_glow(vertex: vec4f, slot: f32) -> vec3f {
    if (flag(2u) && slot >= 0.0) { return palette.c[min(u32(slot + 0.5), 7u)].rgb; }
    return glow(vertex);
}

struct Corner {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) rim: vec3f,
    @location(3) color: vec4f,
    @location(4) joints: vec4u,
    @location(5) weights: vec4f,
    @location(6) uv: vec2f,
}

// ---- fill ----

struct FillOut {
    @builtin(position) pos: vec4f,
    @location(0) normal: vec3f,
    @location(1) glow: vec3f,
    @location(2) view: vec3f,
    // What the face mirrors: one colour for the whole face.
    @location(3) @interpolate(flat) shine: vec3f,
    @location(4) uv: vec2f,
}

@vertex
fn vs_fill(c: Corner) -> FillOut {
    let m = carry(c.joints, c.weights);
    var o: FillOut;
    o.view = (m * vec4f(c.pos, 1.0)).xyz;
    o.pos = to_clip(o.view);
    o.normal = turn(m, c.normal);
    o.glow = glow(c.color);
    o.shine = shine(o.normal, o.view);
    o.uv = c.uv;
    return o;
}

fn held_down(c: vec3f, cap: f32) -> vec3f {
    return c * min(1.0, cap / max(max(c.r, max(c.g, c.b)), 1e-6));
}

// The render's lights and the lamps, on a face.
fn around(n: vec3f, at: vec3f) -> vec3f {
    var lit = F.ambient.rgb + F.key.rgb * max(dot(n, F.key_dir.xyz), 0.0)
        + F.left.rgb * max(dot(n, F.left_dir.xyz), 0.0)
        + F.right.rgb * max(dot(n, F.right_dir.xyz), 0.0);
    var lamps = vec3f(0.0);
    for (var k = u32(F.scale.z); k < u32(F.scale.w); k++) {
        let r = reflected[k];
        if (r.color.w < 0.5) { continue; }
        // A sun: a direction, no falloff, not held down with the lamps.
        if (r.color.w > 1.5) {
            lit += r.color.rgb * max(dot(n, r.at.xyz), 0.0);
            continue;
        }
        let to = r.at.xyz - at;
        let d = length(to);
        let fall = max(1.0 - d / r.at.w, 0.0);
        lamps += r.color.rgb * (fall * fall * max(dot(n, to / max(d, 1e-6)), 0.0));
    }
    return lit + held_down(lamps, LAMP_CAP);
}

@fragment
fn fs_fill(in: FillOut) -> @location(0) vec4f {
    // Sampled whatever the flag, so the sample stays in uniform control flow.
    let p = textureSample(pic, pic_samp, in.uv).rgb;
    if (flag(4u)) {
        // Straight emissive: the picture as it is, back to the layer's
        // Rec.709.
        return vec4f(dot(F.fw0.xyz, p), dot(F.fw1.xyz, p), dot(F.fw2.xyz, p), 1.0);
    }
    let n = normalize(in.normal);
    let to_light = normalize(D.lamp.xyz - in.view);
    let to_eye = normalize(D.eye.xyz - in.view);
    let lit = max(dot(n, to_light), 0.0);
    // Halfway between the light and the eye.
    let half_way = normalize(to_light + to_eye);
    let glint = pow(max(dot(n, half_way), 0.0), D.fill.w) * D.widths.w;
    let studio = D.studio.rgb * (0.3 + 0.7 * lit);
    let face = D.fill.rgb * (studio + around(n, in.view) * D.misc.z);
    return vec4f(face + in.shine + in.glow * glint, 1.0);
}

// What a glossy face mirrors, as one colour: the view bounced off it, each
// thing lighting the face by how near the bounce passes. Seen straight on a
// flat face mirrors what is exactly in front of it, hidden behind it; so
// the view leans, and what is mirrored stands further off the glass than it
// does: the faces that light up are beside the thing, not behind it.
fn shine(n: vec3f, at: vec3f) -> vec3f {
    if (D.misc.w <= 0.0) { return vec3f(0.0); }
    let view = normalize(vec3f(D.mirror.yz, -1.0));
    let bounced = reflect(view, n);
    let straight = reflect(vec3f(0.0, 0.0, -1.0), n);
    var total = vec3f(0.0);
    for (var k = u32(F.scale.z); k < u32(F.scale.w); k++) {
        let r = reflected[k];
        if (r.color.w > 0.5) {
            var to = normalize(vec3f(r.at.xy, r.at.z + D.mirror.x) - at);
            if (r.color.w > 1.5) { to = r.at.xyz; }
            let edge = cos(LAMP_SPREAD);
            let near = smoothstep(edge, mix(edge, 1.0, 0.5), dot(straight, to));
            total += held_down(r.color.rgb * LAMP_MIRROR, LAMP_MIRROR_CAP) * near;
            continue;
        }
        if (bounced.z < 0.05) { continue; }
        let hit = at.xy + bounced.xy * ((r.at.z + D.mirror.x - at.z) / bounced.z);
        let near = 1.0 - smoothstep(r.at.w, 3.0 * r.at.w, distance(hit, r.at.xy));
        total += r.color.rgb * near;
    }
    let slant = 1.0 - clamp(n.z, 0.0, 1.0);
    return total * (0.6 + 0.4 * slant * slant) * D.misc.w;
}

// ---- outline ----

struct GlowOut {
    @builtin(position) pos: vec4f,
    @location(0) glow: vec3f,
    @location(1) dist: f32,
}

@vertex
fn vs_hull(c: Corner) -> GlowOut {
    let m = carry(c.joints, c.weights);
    let v = (m * vec4f(c.pos, 1.0)).xyz;
    var o: GlowOut;
    let at = v + turn(m, c.rim) * (D.widths.x / px_per_unit(-v.z));
    o.pos = to_clip(at);
    o.glow = glow(c.color) * D.widths.z;
    o.dist = -at.z;
    return o;
}

@fragment
fn fs_hull(in: GlowOut) -> @location(0) vec4f {
    return vec4f(in.glow, 1.0);
}

// ---- depth: distance along the view, for the depth output ----

@vertex
fn vs_depth(c: Corner) -> GlowOut {
    let m = carry(c.joints, c.weights);
    let v = (m * vec4f(c.pos, 1.0)).xyz;
    return GlowOut(to_clip(v), vec3f(0.0), -v.z);
}

@fragment
fn fs_depth(in: GlowOut) -> @location(0) vec4f {
    return vec4f(in.dist, 0.0, 0.0, 1.0);
}

// ---- lines ----

struct Edge {
    @location(0) a: vec3f,
    @location(1) b: vec3f,
    @location(2) color_a: vec4f,
    @location(3) color_b: vec4f,
    @location(4) joints_a: vec4u,
    @location(5) joints_b: vec4u,
    @location(6) weights_a: vec4f,
    @location(7) weights_b: vec4f,
    @location(8) palette: f32,
}

struct LineOut {
    @builtin(position) pos: vec4f,
    @location(0) @interpolate(linear) glow: vec3f,
    @location(1) @interpolate(linear) across: f32,
}

// Pulled toward the eye along its own sight line, so it stays where it is
// in the picture.
fn pulled(v: vec3f) -> vec3f {
    if (flat_view()) { return v + vec3f(0.0, 0.0, D.misc.x); }
    let d = length(v);
    return v * max(1.0 - D.misc.x / max(d, 1e-6), 0.5);
}

@vertex
fn vs_line(@builtin(vertex_index) vi: u32, e: Edge) -> LineOut {
    var va = (carry(e.joints_a, e.weights_a) * vec4f(e.a, 1.0)).xyz;
    var vb = (carry(e.joints_b, e.weights_b) * vec4f(e.b, 1.0)).xyz;
    var ga = line_glow(e.color_a, e.palette) * D.widths.z;
    var gb = line_glow(e.color_b, e.palette) * D.widths.z;
    var o: LineOut;
    if (!flat_view()) {
        // Cut at the near plane: an end behind the camera has no place in
        // the picture.
        let zn = -F.lens.z * 1.01;
        if (va.z > zn && vb.z > zn) {
            o.pos = vec4f(0.0, 0.0, 2.0, 1.0);
            return o;
        }
        let a0 = va; let g0 = ga;
        if (va.z > zn) {
            let t = (zn - va.z) / (vb.z - va.z);
            va = mix(va, vb, t); ga = mix(ga, gb, t);
        }
        if (vb.z > zn) {
            let t = (zn - a0.z) / (vb.z - a0.z);
            vb = mix(a0, vb, t); gb = mix(g0, gb, t);
        }
    }
    let ca = to_clip(va);
    let cb = to_clip(vb);
    let half_img = 0.5 * F.img.xy;
    let pa = ca.xy / ca.w * half_img;
    let pb = cb.xy / cb.w * half_img;
    let span = length(pb - pa);
    let dir = select(vec2f(1.0, 0.0), (pb - pa) / max(span, 1e-6), span > 1e-4);
    let side = vec2f(-dir.y, dir.x);
    // Half the width, and a pixel more to fade over; the ends reach as far.
    let h = 0.5 * D.widths.y + 1.0;
    let k = vec2f(f32(vi & 1u), f32(vi >> 1u)) * 2.0 - 1.0;
    let at_b = k.x > 0.0;
    let px = select(pa, pb, at_b) + dir * k.x * h + side * k.y * h;
    let z = to_clip(pulled(select(va, vb, at_b)));
    o.pos = vec4f(px / half_img, z.z / z.w, 1.0);
    o.glow = select(ga, gb, at_b);
    o.across = k.y * h;
    return o;
}

@fragment
fn fs_line(in: LineOut) -> @location(0) vec4f {
    let cover = clamp(0.5 * D.widths.y + 0.5 - abs(in.across), 0.0, 1.0);
    return vec4f(in.glow, cover);
}
"#;

pub const POST_WGSL: &str = r#"
struct Post { p: vec4f } // bloom, threshold, spread, 1 / samples
@group(0) @binding(0) var<uniform> U: Post;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var src: texture_2d<f32>;
@group(0) @binding(3) var base: texture_2d<f32>;

struct V { @builtin(position) pos: vec4f, @location(0) uv: vec2f }

@vertex
fn vs(@builtin(vertex_index) i: u32) -> V {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return V(vec4f(p * 2.0 - 1.0, 0.0, 1.0), vec2f(p.x, 1.0 - p.y));
}

fn tap(uv: vec2f) -> vec3f { return textureSampleLevel(src, samp, uv, 0.0).rgb; }

// Half the size: the middle, and four taps a texel out on the diagonals.
fn halved(uv: vec2f) -> vec3f {
    let t = 1.0 / vec2f(textureDimensions(src));
    var sum = tap(uv) * 4.0;
    sum += tap(uv + t * vec2f(-1.0, -1.0)) + tap(uv + t * vec2f(1.0, -1.0));
    sum += tap(uv + t * vec2f(-1.0, 1.0)) + tap(uv + t * vec2f(1.0, 1.0));
    return sum / 8.0;
}

// Twice the size: eight taps round a ring.
fn doubled(uv: vec2f) -> vec3f {
    let t = 0.5 / vec2f(textureDimensions(src));
    var sum = tap(uv + t * vec2f(-2.0, 0.0)) + tap(uv + t * vec2f(2.0, 0.0));
    sum += tap(uv + t * vec2f(0.0, -2.0)) + tap(uv + t * vec2f(0.0, 2.0));
    sum += (tap(uv + t * vec2f(-1.0, 1.0)) + tap(uv + t * vec2f(1.0, 1.0))) * 2.0;
    sum += (tap(uv + t * vec2f(-1.0, -1.0)) + tap(uv + t * vec2f(1.0, -1.0))) * 2.0;
    return sum / 12.0;
}

// One shutter sample's share.
@fragment
fn fs_share(in: V) -> @location(0) vec4f {
    return textureLoad(src, vec2i(in.pos.xy), 0) * U.p.w;
}

// What is over the threshold, its hue kept.
@fragment
fn fs_first(in: V) -> @location(0) vec4f {
    let c = halved(in.uv);
    let top = max(c.r, max(c.g, c.b));
    return vec4f(c * (max(top - U.p.y, 0.0) / max(top, 1e-4)), 1.0);
}

@fragment
fn fs_down(in: V) -> @location(0) vec4f { return vec4f(halved(in.uv), 1.0); }

// (Added to what the level holds already.)
@fragment
fn fs_up(in: V) -> @location(0) vec4f { return vec4f(doubled(in.uv) * U.p.z, 1.0); }

// The picture, and its glow added: light, so alpha is the picture's.
@fragment
fn fs_final(in: V) -> @location(0) vec4f {
    let c = textureLoad(base, vec2i(in.pos.xy), 0);
    if (U.p.x <= 0.0) { return c; }
    return vec4f(c.rgb + doubled(in.uv) * U.p.x, c.a);
}
"#;

/// Every module, for the validation test.
pub fn modules() -> Vec<(&'static str, &'static str)> {
    vec![("neon-draw", DRAW_WGSL), ("neon-post", POST_WGSL)]
}

struct GpuMesh {
    corners: wgpu::Buffer,
    corner_count: u32,
    lines: Option<wgpu::Buffer>,
    line_count: u32,
}

/// The shared pipelines, and every model's buffers by its read.
pub struct NeonRaster {
    fill: wgpu::RenderPipeline,
    hull: wgpu::RenderPipeline,
    lines: wgpu::RenderPipeline,
    depth: wgpu::RenderPipeline,
    share: wgpu::RenderPipeline,
    first: wgpu::RenderPipeline,
    down: wgpu::RenderPipeline,
    up: wgpu::RenderPipeline,
    last: wgpu::RenderPipeline,
    draw_l: wgpu::BindGroupLayout,
    post_l: wgpu::BindGroupLayout,
    pic_l: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// Pictures repeat past 0..1, as UVs expect.
    pic_sampler: wgpu::Sampler,
    /// What an untextured fill binds: one black texel.
    no_pic: wgpu::BindGroup,
    align: u64,
    meshes: HashMap<u64, GpuMesh>,
}

/// What one layer's draws read, remade when it outgrows itself.
struct Bufs {
    frames: wgpu::Buffer,
    placed: wgpu::Buffer,
    bones: wgpu::Buffer,
    reflected: wgpu::Buffer,
    palette: wgpu::Buffer,
    bind: wgpu::BindGroup,
    room: [u64; 4],
}

/// The textures a layer draws through, made when it first draws.
struct Targets {
    msaa: wgpu::TextureView,
    zbuf: wgpu::TextureView,
    resolved: wgpu::TextureView,
    accum: wgpu::TextureView,
    levels: Vec<wgpu::TextureView>,
    /// Binds the source of each post pass: the resolve, the accumulated
    /// picture, then every level.
    from_resolved: wgpu::BindGroup,
    from_accum: wgpu::BindGroup,
    from_level: Vec<wgpu::BindGroup>,
}

pub struct NeonLayer {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub depth_view: wgpu::TextureView,
    pub width: u32,
    pub height: u32,
    pub dirty: bool,
    /// Times it was drawn (tests: a still scene draws once).
    pub draws: u64,
    hash: Option<u64>,
    scene: Scene,
    post: wgpu::Buffer,
    bufs: Option<Bufs>,
    targets: Option<Targets>,
    depth_z: Option<wgpu::TextureView>,
    /// The Models' pictures, as `Draw::texture` counts them.
    pics: Vec<Pic>,
}

/// One Model's picture: rendered into by the compositor, sampled by the fill.
struct Pic {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    bind: wgpu::BindGroup,
}

fn buffer(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16).div_ceil(16) * 16,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn texture(device: &wgpu::Device, label: &str, w: u32, h: u32, samples: u32, format: wgpu::TextureFormat) -> wgpu::Texture {
    use wgpu::TextureUsages as T;
    let usage = match (samples > 1, format) {
        (false, f) if f != DEPTH => T::RENDER_ATTACHMENT | T::TEXTURE_BINDING | T::COPY_SRC,
        _ => T::RENDER_ATTACHMENT,
    };
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: samples,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    })
}

fn pic_texture(device: &wgpu::Device, w: u32, h: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("neon-picture"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn pic_bind(device: &wgpu::Device, l: &wgpu::BindGroupLayout, s: &wgpu::Sampler, v: &wgpu::TextureView) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("neon-picture"),
        layout: l,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(s) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(v) },
        ],
    })
}

const CORNER_ATTR: [wgpu::VertexAttribute; 7] = wgpu::vertex_attr_array![
    0 => Float32x3, 1 => Float32x3, 2 => Float32x3, 3 => Float32x4, 4 => Uint16x4, 5 => Float32x4, 6 => Float32x2
];
const LINE_ATTR: [wgpu::VertexAttribute; 9] = wgpu::vertex_attr_array![
    0 => Float32x3, 1 => Float32x3, 2 => Float32x4, 3 => Float32x4,
    4 => Uint16x4, 5 => Uint16x4, 6 => Float32x4, 7 => Float32x4, 8 => Float32
];

impl NeonRaster {
    pub fn new(device: &wgpu::Device) -> Self {
        use wgpu::ShaderStages as S;
        let vf = S::VERTEX | S::FRAGMENT;
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let uni = |dynamic, size: usize| wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: wgpu::BufferSize::new(size as u64),
        };
        let store = wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let tex = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let draw_l = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("neon-draw"),
            entries: &[
                entry(0, vf, uni(true, std::mem::size_of::<FrameU>())),
                entry(1, vf, uni(true, std::mem::size_of::<PlacedU>())),
                entry(2, S::VERTEX, store),
                entry(3, vf, store),
                entry(4, vf, uni(false, 128)),
            ],
        });
        let post_l = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("neon-post"),
            entries: &[
                entry(0, S::FRAGMENT, uni(false, 16)),
                entry(1, S::FRAGMENT, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                entry(2, S::FRAGMENT, tex),
                entry(3, S::FRAGMENT, tex),
            ],
        });
        let layout = |label: &str, l: &wgpu::BindGroupLayout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(l)],
                immediate_size: 0,
            })
        };
        let module = |label: &str, src: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };
        let pic_l = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("neon-picture"),
            entries: &[
                entry(0, S::FRAGMENT, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                entry(1, S::FRAGMENT, tex),
            ],
        });
        let (draw_pl, post_pl) = (layout("neon-draw", &draw_l), layout("neon-post", &post_l));
        let fill_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("neon-fill"),
            bind_group_layouts: &[Some(&draw_l), Some(&pic_l)],
            immediate_size: 0,
        });
        let (draw_m, post_m) = (module("neon-draw", DRAW_WGSL), module("neon-post", POST_WGSL));
        let corner = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Corner>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &CORNER_ATTR,
        };
        let edge = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Line>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &LINE_ATTR,
        };
        struct Spec<'a> {
            vs: &'a str,
            fs: &'a str,
            buf: wgpu::VertexBufferLayout<'a>,
            cull: Option<wgpu::Face>,
            write: bool,
            blend: Option<wgpu::BlendState>,
            samples: u32,
        }
        let draw = |s: Spec| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(s.fs),
                layout: Some(if s.vs == "vs_fill" { &fill_pl } else { &draw_pl }),
                vertex: wgpu::VertexState {
                    module: &draw_m,
                    entry_point: Some(s.vs),
                    compilation_options: Default::default(),
                    buffers: &[Some(s.buf)],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &draw_m,
                    entry_point: Some(s.fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: COLOR,
                        blend: s.blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: if s.vs == "vs_line" {
                        wgpu::PrimitiveTopology::TriangleStrip
                    } else {
                        wgpu::PrimitiveTopology::TriangleList
                    },
                    cull_mode: s.cull,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(s.write),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: s.samples, ..Default::default() },
                multiview_mask: None,
                cache: None,
            })
        };
        let (front, back) = (Some(wgpu::Face::Front), Some(wgpu::Face::Back));
        let fill = draw(Spec { vs: "vs_fill", fs: "fs_fill", buf: corner.clone(), cull: back, write: true, blend: None, samples: MSAA });
        let hull = draw(Spec { vs: "vs_hull", fs: "fs_hull", buf: corner.clone(), cull: front, write: true, blend: None, samples: MSAA });
        // Lines blend at their soft edges and leave depth as the faces set it.
        let lines = draw(Spec {
            vs: "vs_line",
            fs: "fs_line",
            buf: edge,
            cull: None,
            write: false,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            samples: MSAA,
        });
        let depth = draw(Spec { vs: "vs_depth", fs: "fs_depth", buf: corner, cull: back, write: true, blend: None, samples: 1 });
        let add = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let post = |fs: &str, adds: bool| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fs),
                layout: Some(&post_pl),
                vertex: wgpu::VertexState {
                    module: &post_m,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &post_m,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: COLOR,
                        blend: adds.then_some(wgpu::BlendState { color: add, alpha: add }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("neon"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let pic_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("neon-picture"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let black = pic_texture(device, 1, 1);
        let no_pic = pic_bind(device, &pic_l, &pic_sampler, &black.create_view(&Default::default()));
        Self {
            fill,
            hull,
            lines,
            depth,
            share: post("fs_share", true),
            first: post("fs_first", false),
            down: post("fs_down", false),
            up: post("fs_up", true),
            last: post("fs_final", false),
            draw_l,
            post_l,
            pic_l,
            sampler,
            pic_sampler,
            no_pic,
            align: device.limits().min_uniform_buffer_offset_alignment as u64,
            meshes: HashMap::new(),
        }
    }

    pub fn make_layer(&self, device: &wgpu::Device, w: u32, h: u32) -> NeonLayer {
        let texture_ = texture(device, "neon-layer", w, h, 1, COLOR);
        let depth = texture(device, "neon-depth", w, h, 1, COLOR);
        NeonLayer {
            view: texture_.create_view(&Default::default()),
            texture: texture_,
            depth_view: depth.create_view(&Default::default()),
            width: w,
            height: h,
            dirty: true,
            draws: 0,
            hash: None,
            scene: Scene::default(),
            post: buffer(device, "neon-post", 16, wgpu::BufferUsages::UNIFORM),
            bufs: None,
            targets: None,
            depth_z: None,
            pics: Vec::new(),
        }
    }

    /// One picture per textured Model, each at its size (the format of what
    /// feeds it); the compositor renders into them before the draw.
    pub fn ensure_inputs(&self, device: &wgpu::Device, layer: &mut NeonLayer, sizes: &[(u32, u32)]) {
        layer.pics.truncate(sizes.len());
        for (j, &(w, h)) in sizes.iter().enumerate() {
            let (w, h) = (w.max(1), h.max(1));
            if layer.pics.get(j).is_some_and(|p| p.texture.width() == w && p.texture.height() == h) {
                continue;
            }
            let texture = pic_texture(device, w, h);
            let view = texture.create_view(&Default::default());
            let bind = pic_bind(device, &self.pic_l, &self.pic_sampler, &view);
            let pic = Pic { texture, view, bind };
            if j < layer.pics.len() {
                layer.pics[j] = pic;
            } else {
                layer.pics.push(pic);
            }
        }
    }

    /// Where the compositor renders Model picture `j`, and its size.
    pub fn input_target<'a>(&self, layer: &'a NeonLayer, j: usize) -> Option<(&'a wgpu::TextureView, (u32, u32))> {
        layer.pics.get(j).map(|p| (&p.view, (p.texture.width(), p.texture.height())))
    }

    /// Hand the layer its scene; dirty when anything in it changed.
    pub fn set(&self, layer: &mut NeonLayer, scene: Scene) {
        let hash = scene.hash();
        if layer.hash != Some(hash) {
            layer.hash = Some(hash);
            layer.scene = scene;
            layer.dirty = true;
        }
    }

    /// Drop the buffers of every model not in `used` (by `Model::gen`).
    pub fn keep(&mut self, used: &std::collections::HashSet<u64>) {
        self.meshes.retain(|g, _| used.contains(g));
    }

    fn stride(&self, size: usize) -> u64 {
        (size as u64).div_ceil(self.align) * self.align
    }

    fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, layer: &mut NeonLayer) {
        use wgpu::BufferUsages as B;
        let s = &layer.scene;
        for m in &s.meshes {
            self.meshes.entry(m.gen).or_insert_with(|| {
                let corners = buffer(device, "neon-corners", std::mem::size_of_val(&m.corners[..]) as u64, B::VERTEX);
                queue.write_buffer(&corners, 0, bytemuck::cast_slice(&m.corners));
                let lines = (!m.lines.is_empty()).then(|| {
                    let b = buffer(device, "neon-lines", std::mem::size_of_val(&m.lines[..]) as u64, B::VERTEX);
                    queue.write_buffer(&b, 0, bytemuck::cast_slice(&m.lines));
                    b
                });
                GpuMesh { corners, corner_count: m.corners.len() as u32, lines, line_count: m.lines.len() as u32 }
            });
        }
        let (fs, ps) = (self.stride(std::mem::size_of::<FrameU>()), self.stride(std::mem::size_of::<PlacedU>()));
        let draws: usize = s.samples.iter().map(|x| x.1.len()).sum();
        let need = [
            fs * s.samples.len().max(1) as u64,
            ps * draws.max(1) as u64,
            64 * s.bones.len().max(1) as u64,
            32 * s.reflected.len().max(1) as u64,
        ];
        if layer.bufs.as_ref().is_none_or(|b| need.iter().zip(b.room).any(|(n, r)| *n > r)) {
            let room = need.map(|n| n.next_power_of_two());
            let frames = buffer(device, "neon-frames", room[0], B::UNIFORM);
            let placed = buffer(device, "neon-placed", room[1], B::UNIFORM);
            let bones = buffer(device, "neon-bones", room[2], B::STORAGE);
            let reflected = buffer(device, "neon-reflected", room[3], B::STORAGE);
            let palette = buffer(device, "neon-palette", 128, B::UNIFORM);
            let part = |b, size: usize| {
                wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: b,
                    offset: 0,
                    size: wgpu::BufferSize::new(size as u64),
                })
            };
            let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("neon-draw"),
                layout: &self.draw_l,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: part(&frames, std::mem::size_of::<FrameU>()) },
                    wgpu::BindGroupEntry { binding: 1, resource: part(&placed, std::mem::size_of::<PlacedU>()) },
                    wgpu::BindGroupEntry { binding: 2, resource: bones.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: reflected.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: palette.as_entire_binding() },
                ],
            });
            layer.bufs = Some(Bufs { frames, placed, bones, reflected, palette, bind, room });
        }
        let b = layer.bufs.as_ref().unwrap();
        let (mut frames, mut placed) = (Vec::new(), Vec::new());
        for (f, ds) in &s.samples {
            frames.extend_from_slice(bytemuck::bytes_of(f));
            frames.resize(frames.len().next_multiple_of(fs as usize), 0);
            for d in ds {
                placed.extend_from_slice(bytemuck::bytes_of(&d.u));
                placed.resize(placed.len().next_multiple_of(ps as usize), 0);
            }
        }
        for (buf, bytes) in [
            (&b.frames, &frames[..]),
            (&b.placed, &placed[..]),
            (&b.bones, bytemuck::cast_slice(&s.bones)),
            (&b.reflected, bytemuck::cast_slice(&s.reflected)),
            (&b.palette, bytemuck::cast_slice(&s.palette)),
        ] {
            if !bytes.is_empty() {
                queue.write_buffer(buf, 0, bytes);
            }
        }
        let [bloom, from, spread, _] = s.bloom;
        let share = 1.0 / s.samples.len().max(1) as f32;
        queue.write_buffer(&layer.post, 0, bytemuck::cast_slice(&[bloom, from, spread, share]));
        if layer.targets.is_none() {
            let (w, h) = (layer.width, layer.height);
            let v = |label: &str, w, h, n, f| texture(device, label, w, h, n, f).create_view(&Default::default());
            let resolved = v("neon-resolved", w, h, 1, COLOR);
            let accum = v("neon-accum", w, h, 1, COLOR);
            let levels: Vec<_> = (1..=LEVELS as u32).map(|i| v("neon-bloom", w >> i, h >> i, 1, COLOR)).collect();
            let bg = |src: &wgpu::TextureView| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("neon-post"),
                    layout: &self.post_l,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: layer.post.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(src) },
                        // (A pass cannot read what it draws into: only the
                        // last reads the picture itself.)
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(if std::ptr::eq(src, &levels[0]) { &accum } else { src }),
                        },
                    ],
                })
            };
            layer.targets = Some(Targets {
                from_resolved: bg(&resolved),
                from_accum: bg(&accum),
                from_level: levels.iter().map(bg).collect(),
                msaa: v("neon-msaa", w, h, MSAA, COLOR),
                zbuf: v("neon-z", w, h, MSAA, DEPTH),
                resolved,
                accum,
                levels,
            });
        }
        if layer.scene.depth && layer.depth_z.is_none() {
            layer.depth_z =
                Some(texture(device, "neon-depth-z", layer.width, layer.height, 1, DEPTH).create_view(&Default::default()));
        }
    }

    /// Draw the layer. (Its buffers are written here, so a layer nobody
    /// samples costs nothing.)
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        layer: &mut NeonLayer,
    ) {
        self.upload(device, queue, layer);
        let (b, t) = (layer.bufs.as_ref().unwrap(), layer.targets.as_ref().unwrap());
        let s = &layer.scene;
        let (fs, ps) = (self.stride(std::mem::size_of::<FrameU>()), self.stride(std::mem::size_of::<PlacedU>()));
        let begin = |enc: &mut wgpu::CommandEncoder,
                     view: &wgpu::TextureView,
                     resolve: Option<&wgpu::TextureView>,
                     z: Option<&wgpu::TextureView>,
                     clear: bool|
         -> wgpu::RenderPass<'static> {
            let load = if clear { wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT) } else { wgpu::LoadOp::Load };
            let store = if resolve.is_some() { wgpu::StoreOp::Discard } else { wgpu::StoreOp::Store };
            enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("neon"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: resolve,
                    ops: wgpu::Operations { load, store },
                })],
                depth_stencil_attachment: z.map(|view| wgpu::RenderPassDepthStencilAttachment {
                    view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            })
            .forget_lifetime()
        };
        let one = s.samples.len() <= 1;
        let mut first_draw = 0u64;
        for (i, (_, draws)) in s.samples.iter().enumerate() {
            let into = if one { &t.accum } else { &t.resolved };
            let mut pass = begin(enc, &t.msaa, Some(into), Some(&t.zbuf), true);
            for (k, pipe) in [&self.fill, &self.hull, &self.lines].into_iter().enumerate() {
                pass.set_pipeline(pipe);
                for (j, d) in draws.iter().enumerate() {
                    let Some(m) = s.meshes.get(d.mesh).and_then(|m| self.meshes.get(&m.gen)) else { continue };
                    let offs = [(i as u64 * fs) as u32, ((first_draw + j as u64) * ps) as u32];
                    match k {
                        1 if !d.outline => continue,
                        2 => {
                            let Some(l) = m.lines.as_ref().filter(|_| d.line) else { continue };
                            pass.set_bind_group(0, &b.bind, &offs);
                            pass.set_vertex_buffer(0, l.slice(..));
                            pass.draw(0..4, 0..m.line_count);
                        }
                        _ => {
                            pass.set_bind_group(0, &b.bind, &offs);
                            if k == 0 {
                                let pic = d.texture.and_then(|t| layer.pics.get(t)).map_or(&self.no_pic, |p| &p.bind);
                                pass.set_bind_group(1, pic, &[]);
                            }
                            pass.set_vertex_buffer(0, m.corners.slice(..));
                            pass.draw(0..m.corner_count, 0..1);
                        }
                    }
                }
            }
            drop(pass);
            if !one {
                let mut pass = begin(enc, &t.accum, None, None, i == 0);
                pass.set_pipeline(&self.share);
                pass.set_bind_group(0, &t.from_resolved, &[]);
                pass.draw(0..3, 0..1);
            }
            first_draw += draws.len() as u64;
        }
        if s.samples.is_empty() {
            drop(begin(enc, &t.accum, None, None, true));
        }
        let mut post = |pipe: &wgpu::RenderPipeline, to: &wgpu::TextureView, from: &wgpu::BindGroup, clear: bool| {
            let mut pass = begin(enc, to, None, None, clear);
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, from, &[]);
            pass.draw(0..3, 0..1);
        };
        if s.bloom[0] > 0.0 {
            post(&self.first, &t.levels[0], &t.from_accum, true);
            for i in 1..LEVELS {
                post(&self.down, &t.levels[i], &t.from_level[i - 1], true);
            }
            for i in (0..LEVELS - 1).rev() {
                post(&self.up, &t.levels[i], &t.from_level[i + 1], false);
            }
        }
        post(&self.last, &layer.view, &t.from_level[0], true);
        if s.depth {
            // The middle of the shutter: a distance cannot be averaged.
            let mid = s.samples.len() / 2;
            let before: usize = s.samples.iter().take(mid).map(|x| x.1.len()).sum();
            let mut pass = begin(enc, &layer.depth_view, None, layer.depth_z.as_ref(), true);
            pass.set_pipeline(&self.depth);
            for (j, d) in s.samples.get(mid).iter().flat_map(|x| x.1.iter()).enumerate() {
                let Some(m) = s.meshes.get(d.mesh).and_then(|m| self.meshes.get(&m.gen)) else { continue };
                pass.set_bind_group(0, &b.bind, &[(mid as u64 * fs) as u32, ((before + j) as u64 * ps) as u32]);
                pass.set_vertex_buffer(0, m.corners.slice(..));
                pass.draw(0..m.corner_count, 0..1);
            }
        }
        layer.dirty = false;
        layer.draws += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neon_wgsl_validates() {
        for (name, src) in modules() {
            let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {e}"));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        }
    }

    #[test]
    fn the_uniforms_are_the_size_the_shader_says() {
        assert_eq!(std::mem::size_of::<FrameU>(), 208);
        assert_eq!(std::mem::size_of::<PlacedU>(), 192);
        assert_eq!(std::mem::size_of::<Corner>(), 84);
        assert_eq!(std::mem::size_of::<Line>(), 108);
    }
}
