//! Graph marks that have to be found across a whole comp — the node a
//! viewer slot is showing, the node that takes its own pass — drawn by our
//! own pipeline instead of egui's, for two reasons egui's cannot meet:
//!
//! - **Brighter than white.** egui colours are bytes, so a mark tops out
//!   at the same white as every label. On an EDR swapchain (`lib.rs`: a
//!   half-float surface in extended sRGB) values past 1.0 show brighter
//!   than anything else on screen; these marks are multiplied by
//!   [`crate::ink::hdr_boost`] there (1 on SDR, the viewer's "hdr" toggle
//!   off, or `WOBBLE_SDR=1`), the same gain the spline HUD takes.
//! - **A real SDF.** The viewed mark is one line round the node, a sine
//!   circle for slot A and a square-wave circle for slot B, evaluated per
//!   pixel and anti-aliased off its distance.
//!
//! Each mark is one paint callback IN the graph's layer, at the point it
//! was asked for, so it sits in the draw order exactly where egui shapes
//! would have (a slow node's outline goes UNDER its body). A renderer
//! without [`GlowRender`] in its callback resources draws nothing for it:
//! install one wherever a renderer can show the graph (`install`).

use egui::{epaint, Color32, Pos2, Rect, Shape, Vec2};
use std::sync::Mutex;

const WGSL: &str = r#"
struct VIn {
    @location(0) pos: vec2f,
    @location(1) color: vec4f,
    @location(2) local: vec2f,
    @location(3) a: vec4f,
    @location(4) b: vec4f,
}
struct VOut {
    @builtin(position) pos: vec4f,
    @location(0) color: vec4f,
    @location(1) local: vec2f,
    @location(2) a: vec4f,
    @location(3) b: vec4f,
}

@vertex
fn vs(v: VIn) -> VOut {
    var o: VOut;
    o.pos = vec4f(v.pos, 0.0, 1.0);
    o.color = v.color;
    o.local = v.local;
    o.a = v.a;
    o.b = v.b;
    return o;
}

// Colours are display-encoded (as egui's are on a unorm or extended-sRGB
// surface). An sRGB target (the headless UI shot) re-encodes on store, so
// there they go out linear.
fn out(c: vec4f) -> vec4f {
    if (LINEARIZE) {
        let a = max(c.a, 1e-5);
        let s = max(c.rgb / a, vec3f(0.0));
        return vec4f(pow(s, vec3f(2.2)) * c.a, c.a);
    }
    return c;
}

@fragment
fn fs(i: VOut) -> @location(0) vec4f {
    // A plain mesh (a slow node's outline): premultiplied, gain baked in.
    if (i.a.w < 0.5) {
        return out(i.color);
    }
    // a = (mean radius, wave amplitude, line width, wave count);
    // b = (square?, unused, turn, glow). Physical pixels, so the edge is
    // one pixel wide. ONE line: a sine circle (slot A) or a square-wave
    // circle (slot B).
    let p = i.local;
    let d = max(length(p), 1e-4);
    let rm = i.a.x;
    let amp = i.a.y;
    let w = i.a.z;
    let n = i.a.w;
    let ang = atan2(p.y, p.x) - i.b.z;
    var sd: f32;
    if (i.b.x < 0.5) {
        // Distance to r = rm + amp sin(n ang), first order: the radial
        // gap over the curve's slope, so the line keeps its width on the
        // steep parts of the wave.
        let f = rm + amp * sin(n * ang);
        let df = amp * n * cos(n * ang) / d;
        sd = abs(d - f) / sqrt(1.0 + df * df) - 0.5 * w;
    } else {
        // Square wave: per period an outer arc, an inner arc and the two
        // radial risers joining them, measured exactly in the period's
        // own frame.
        let s = 6.2831853 / n;
        let a2 = ang - s * floor(ang / s + 0.5);
        let q = vec2f(cos(a2), sin(a2)) * d;
        let ro = rm + amp;
        let ri = rm - amp;
        let h = 0.25 * s;
        let aa = abs(a2);
        let eo = vec2f(cos(h), sin(h));
        let qa = vec2f(q.x, abs(q.y));
        var dist = 1e9;
        // Outer arc |a2| < h, inner arc h < |a2| < s/2.
        if (aa < h) { dist = abs(d - ro); } else { dist = min(dist, length(qa - eo * ro)); }
        if (aa > h) { dist = min(dist, abs(d - ri)); } else { dist = min(dist, length(qa - eo * ri)); }
        // The riser at angle h, from ri to ro.
        let t = clamp(dot(qa, eo), ri, ro);
        dist = min(dist, length(qa - eo * t));
        sd = dist - 0.5 * w;
    }
    let cov = clamp(0.5 - sd, 0.0, 1.0);
    // A little light around the line, so a bright mark reads as lit.
    let glow = i.b.w * exp(-max(sd, 0.0) / max(w * 1.6, 1.0)) * step(0.0, sd);
    let a = clamp(cov + glow * (1.0 - cov), 0.0, 1.0);
    return out(i.color * a);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    pos: [f32; 2],
    color: [f32; 4],
    local: [f32; 2],
    a: [f32; 4],
    b: [f32; 4],
}

/// The pipeline, kept in an egui renderer's callback resources.
pub struct GlowRender {
    pipeline: wgpu::RenderPipeline,
}

impl GlowRender {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let src = format!(
            "const LINEARIZE: bool = {};\n{WGSL}",
            if target_format.is_srgb() { "true" } else { "false" }
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("glowmark"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("glowmark"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x2, 1 => Float32x4, 2 => Float32x2, 3 => Float32x4, 4 => Float32x4
                    ],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        Self { pipeline }
    }
}

/// Put the pipeline in `renderer` so graph marks draw through it.
pub fn install(renderer: &mut egui_wgpu::Renderer, device: &wgpu::Device, format: wgpu::TextureFormat) {
    renderer.callback_resources.insert(GlowRender::new(device, format));
}

/// `c` scaled until its brightest channel is full: the most light a colour
/// can carry on an SDR screen without changing its hue.
pub fn brightest(c: Color32) -> Color32 {
    let m = c.r().max(c.g()).max(c.b()).max(1) as f32;
    let k = 255.0 / m;
    let s = |x: u8| (x as f32 * k).round().min(255.0) as u8;
    Color32::from_rgb(s(c.r()), s(c.g()), s(c.b()))
}

/// The gain a bright mark takes: above 1 only on an EDR screen.
pub fn gain() -> f32 {
    crate::ink::hdr_boost()
}

enum Mark {
    /// Tessellated in points: coverage in the vertex alpha, one flat
    /// display-encoded colour (gain applied, may pass 1) for all of it.
    Tinted(epaint::Mesh, [f32; 3]),
    Wave(Wave),
}

/// The viewed-node mark: one line round the node, wavy. All lengths in
/// points.
#[derive(Clone, Copy)]
pub struct Wave {
    pub c: Pos2,
    /// Mean radius.
    pub mid: f32,
    pub amp: f32,
    pub width: f32,
    /// Whole waves round the circle.
    pub n: u32,
    /// A square wave (slot B) instead of a sine (slot A).
    pub square: bool,
    pub turn: f32,
    pub glow: f32,
    /// Premultiplied, display-encoded, gain already applied.
    pub color: [f32; 4],
}

impl Wave {
    fn reach(&self) -> f32 {
        self.mid + self.amp + self.width * 7.0
    }
}

struct GlowCallback {
    marks: Vec<Mark>,
    drawn: Mutex<Option<(wgpu::Buffer, wgpu::Buffer, u32)>>,
}

impl egui_wgpu::CallbackTrait for GlowCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        screen: &egui_wgpu::ScreenDescriptor,
        _encoder: &mut wgpu::CommandEncoder,
        _resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let ppp = screen.pixels_per_point;
        let [sw, sh] = screen.size_in_pixels.map(|v| v.max(1) as f32);
        let ndc = |p: Pos2| [p.x * ppp / sw * 2.0 - 1.0, 1.0 - p.y * ppp / sh * 2.0];
        let mut verts: Vec<Vertex> = Vec::new();
        let mut idx: Vec<u32> = Vec::new();
        for m in &self.marks {
            match m {
                Mark::Tinted(mesh, [r, g, b]) => {
                    let base = verts.len() as u32;
                    verts.extend(mesh.vertices.iter().map(|v| {
                        let a = v.color.a() as f32 / 255.0;
                        (v, [r * a, g * a, b * a, a])
                    }).map(|(v, color)| Vertex {
                        pos: ndc(v.pos),
                        color,
                        local: [0.0; 2],
                        a: [0.0; 4],
                        b: [0.0; 4],
                    }));
                    idx.extend(mesh.indices.iter().map(|i| base + i));
                }
                Mark::Wave(b) => {
                    let base = verts.len() as u32;
                    let e = b.reach();
                    for (dx, dy) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                        let off = Vec2::new(dx * e, dy * e);
                        verts.push(Vertex {
                            pos: ndc(b.c + off),
                            color: b.color,
                            local: [off.x * ppp, off.y * ppp],
                            a: [b.mid * ppp, b.amp * ppp, b.width * ppp, b.n.max(1) as f32],
                            b: [if b.square { 1.0 } else { 0.0 }, 0.0, b.turn, b.glow],
                        });
                    }
                    idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
                }
            }
        }
        let mut drawn = self.drawn.lock().unwrap_or_else(|e| e.into_inner());
        *drawn = None;
        if idx.is_empty() {
            return Vec::new();
        }
        use wgpu::util::DeviceExt;
        let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glowmark-vb"),
            contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glowmark-ib"),
            contents: bytemuck::cast_slice(&idx),
            usage: wgpu::BufferUsages::INDEX,
        });
        *drawn = Some((vb, ib, idx.len() as u32));
        Vec::new()
    }

    fn paint(
        &self,
        info: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        let Some(r) = resources.get::<GlowRender>() else { return };
        let drawn = self.drawn.lock().unwrap_or_else(|e| e.into_inner());
        let Some((vb, ib, n)) = drawn.as_ref() else { return };
        // Vertices are in whole-screen NDC (egui clamps a callback's own
        // viewport to the screen, which would skew a mark near the edge);
        // the scissor is still the graph pane's clip.
        let [w, h] = info.screen_size_px;
        pass.set_viewport(0.0, 0.0, w.max(1) as f32, h.max(1) as f32, 0.0, 1.0);
        pass.set_pipeline(&r.pipeline);
        pass.set_vertex_buffer(0, vb.slice(..));
        pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..*n, 0, 0..1);
    }
}

fn callback(bounds: Rect, marks: Vec<Mark>) -> Shape {
    Shape::Callback(egui_wgpu::Callback::new_paint_callback(
        bounds,
        GlowCallback { marks, drawn: Mutex::new(None) },
    ))
}

/// Draw the viewed-node mark at this point in `painter`'s order.
pub fn wave(painter: &egui::Painter, w: Wave) {
    let e = w.reach();
    painter.add(callback(Rect::from_center_size(w.c, Vec2::splat(e * 2.0)), vec![Mark::Wave(w)]));
}

/// Where an [`outline`] starts collecting: everything painted on this
/// painter's layer after it becomes the outline's silhouette.
pub fn begin(painter: &egui::Painter) -> egui::layers::ShapeIdx {
    painter.add(Shape::Noop)
}

/// One band of an outline: how far out it reaches (points) and its alpha.
#[derive(Clone, Copy)]
pub struct Band {
    pub reach: f32,
    pub alpha: f32,
}

/// Turn everything painted on `painter`'s layer since `from` into an
/// OUTLINE of it, in `color` (times `gain`), drawn where `from` was — so
/// whatever is painted next lands on top and only the rim shows. The
/// shapes are taken out of the layer (text, which needs the font atlas,
/// is dropped), recoloured flat, and stamped round a circle at each
/// band's reach: a dilation that follows ANY shape, a glyph's strokes and
/// fills alike, with no per-glyph outline code. Bands draw in order, so
/// pass the widest, faintest first.
pub fn outline(painter: &egui::Painter, from: egui::layers::ShapeIdx, color: Color32, gain: f32, bands: &[Band]) {
    let ctx = painter.ctx().clone();
    let layer = painter.layer_id();
    let mut shapes: Vec<Shape> = Vec::new();
    ctx.graphics_mut(|g| {
        let list = g.entry(layer);
        let end = list.next_idx().0;
        for i in from.0 + 1..end {
            list.mutate_shape(egui::layers::ShapeIdx(i), |cs| {
                shapes.push(std::mem::replace(&mut cs.shape, Shape::Noop));
            });
        }
    });
    let ppp = ctx.pixels_per_point();
    let mut tess = epaint::Tessellator::new(ppp, epaint::TessellationOptions::default(), [1, 1], Vec::new());
    let mut sil = epaint::Mesh::default();
    fn flat(s: Shape, out: &mut Vec<Shape>) {
        match s {
            Shape::Vec(v) => v.into_iter().for_each(|s| flat(s, out)),
            Shape::Text(_) | Shape::Callback(_) | Shape::Noop => {}
            s => out.push(s),
        }
    }
    let mut keep = Vec::new();
    shapes.into_iter().for_each(|s| flat(s, &mut keep));
    for s in keep {
        tess.tessellate_shape(s, &mut sil);
    }
    if sil.indices.is_empty() {
        return;
    }
    let [cr, cg, cb] = [color.r(), color.g(), color.b()].map(|x| x as f32 / 255.0 * gain);
    let mut mesh = epaint::Mesh::default();
    let mut bounds = Rect::NOTHING;
    for band in bands {
        let taps = ((band.reach * ppp * 2.0).ceil() as usize).clamp(8, 24);
        for t in 0..taps {
            let a = t as f32 / taps as f32 * std::f32::consts::TAU;
            let off = Vec2::new(a.cos(), a.sin()) * band.reach;
            let base = mesh.vertices.len() as u32;
            for v in &sil.vertices {
                let cov = v.color.a() as f32 / 255.0 * band.alpha.clamp(0.0, 1.0);
                // Coverage only: the colour goes on as floats at prepare.
                let col = Color32::from_rgba_premultiplied(0, 0, 0, (cov * 255.0).round() as u8);
                let p = v.pos + off;
                bounds.extend_with(p);
                mesh.vertices.push(epaint::Vertex { pos: p, uv: epaint::WHITE_UV, color: col });
            }
            mesh.indices.extend(sil.indices.iter().map(|i| base + i));
        }
    }
    let shape = callback(bounds.expand(1.0), vec![Mark::Tinted(mesh, [cr, cg, cb])]);
    let clip = painter.clip_rect();
    ctx.graphics_mut(|g| g.entry(layer).set(from, clip, shape));
}
