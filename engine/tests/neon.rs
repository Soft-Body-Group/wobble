//! Neon Render on real pixels: the nearest face wins, the outline glows
//! round the silhouette, lines lie on the faces and take the palette, depth
//! is distance, a still scene draws once, the shutter smears, and bloom
//! spills light without touching alpha. Self-skips without a GPU (CI).
//!
//! `WOBBLE_NEON_MODEL=x.glb cargo test -p engine --test neon look -- --ignored`
//! writes a still of a model to `target/neon-look.png`.

use engine::compositor::Compositor;
use engine::graph::{CameraParams, Graph, LampParams, ModelParams, NeonRenderParams, NodeKind, SceneParams};
use engine::model3d::mesh::{cube_part, Model};
use engine::nodes::neon::{self, Look, CAMERA_PORT, SCENE_PORT};
use engine::scene3d::Xform;
use engine::timing::GpuTimer;
use half::f16;

const W: u32 = 96;
const H: u32 = 64;

fn ctx() -> Option<engine::GpuContext> {
    match engine::GpuContext::new() {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("SKIP neon test: no adapter ({e})");
            None
        }
    }
}

fn readback(ctx: &engine::GpuContext, comp: &Compositor, w: u32, h: u32, encoder: &mut wgpu::CommandEncoder) -> wgpu::Buffer {
    let padded = (w * 8).div_ceil(256) * 256;
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (padded * h) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: comp.output_texture().unwrap(),
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: Some(h) },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    staging
}

fn frame(ctx: &engine::GpuContext, comp: &mut Compositor, graph: &Graph) -> Vec<[f32; 4]> {
    let (w, h) = comp.output_size().unwrap();
    assert!(comp.set_graph(graph), "fused shader failed to compile");
    let timer = GpuTimer::new(ctx);
    comp.write_params(graph);
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    comp.encode_comp(&mut encoder, &timer);
    let staging = readback(ctx, comp, w, h, &mut encoder);
    ctx.queue.submit([encoder.finish()]);
    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    let padded = (w * 8).div_ceil(256) * 256;
    let data = slice.get_mapped_range().expect("a mapped buffer");
    let mut out = Vec::new();
    for y in 0..h as usize {
        let row: &[f16] = bytemuck::cast_slice(&data[y * padded as usize..][..(w * 8) as usize]);
        for x in 0..w as usize {
            out.push([0, 1, 2, 3].map(|k| row[x * 4 + k].to_f32()));
        }
    }
    drop(data);
    staging.unmap();
    out
}

fn setup() -> Option<(engine::GpuContext, Compositor)> {
    let ctx = ctx()?;
    let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    comp.ensure_output(W, H);
    Some((ctx, comp))
}

/// A cube `size` across, `rgb` where it glows, its faces `fill`.
fn cube(name: &str, rgb: [f32; 3], fill: [f32; 3], at: [f32; 3], size: f32, slot: i32) -> ModelParams {
    let part = cube_part([rgb[0], rgb[1], rgb[2], 1.0], None);
    let mut m = Model::from_parts(&[part], 30.0, Default::default());
    for l in &mut m.lines {
        l.palette = slot as f32;
    }
    engine::model3d::insert(name, 30.0, m);
    ModelParams {
        path: name.into(),
        xform: Xform { translate: at, scale: [0.5 * size; 3], ..Default::default() },
        look: Look {
            brightness: 1.0,
            outline: 0.0,
            line: 0.0,
            fill,
            glint: 0.0,
            reflections: 0.0,
            studio_light: 0.0,
            scene_light: 1.0,
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Lit flat: ambient alone, no bloom, one sample.
fn plain() -> NeonRenderParams {
    let mut r = NeonRenderParams { samples: 1, bloom: 0.0, ambient: [1.0; 3], ..Default::default() };
    r.key.strength = 0.0;
    r
}

const CAM: u64 = 1;
const RENDER: u64 = 2;
const SCENE: u64 = 3;

fn graph(render: NeonRenderParams, items: Vec<NodeKind>) -> Graph {
    let mut g = Graph::default();
    let cam = CameraParams { xform: Xform { translate: [0.0, 0.0, 4.0], ..Default::default() }, ..Default::default() };
    g.nodes.insert(CAM, NodeKind::Camera3D(cam));
    g.nodes.insert(RENDER, NodeKind::NeonRender(render));
    g.nodes.insert(SCENE, NodeKind::Scene3D(SceneParams { inputs: items.len() }));
    g.edges.insert((RENDER, CAMERA_PORT), CAM);
    g.edges.insert((RENDER, SCENE_PORT), SCENE);
    for (i, k) in items.into_iter().enumerate() {
        g.nodes.insert(10 + i as u64, k);
        g.edges.insert((SCENE, i), 10 + i as u64);
    }
    g.view = Some(RENDER);
    g
}

fn render(g: &Graph, at: &dyn Fn(u64, f32) -> Option<NodeKind>) -> Option<Vec<[f32; 4]>> {
    let (ctx, mut comp) = setup()?;
    let mut g = g.clone();
    neon::lower(&mut g, at);
    Some(frame(&ctx, &mut comp, &g))
}

fn px(img: &[[f32; 4]], x: u32, y: u32) -> [f32; 4] {
    img[(y * W + x) as usize]
}

fn near(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() < tol
}

#[test]
fn the_nearest_face_wins_in_either_order() {
    let a = || NodeKind::Model3D(cube("t-near", [1.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, 0.5], 0.5, -1));
    let b = || NodeKind::Model3D(cube("t-far", [1.0; 3], [0.0, 1.0, 0.0], [0.0, 0.0, -0.5], 2.0, -1));
    for items in [vec![a(), b()], vec![b(), a()]] {
        let Some(img) = render(&graph(plain(), items), &|_, _| None) else { return };
        let (mid, side, out) = (px(&img, W / 2, H / 2), px(&img, W / 2 + 14, H / 2), px(&img, 2, 2));
        assert!(near(mid[0], 1.0, 0.02) && mid[1] < 0.02, "{mid:?}");
        assert!(near(side[1], 1.0, 0.02) && side[0] < 0.02, "{side:?}");
        assert_eq!(out, [0.0; 4]);
    }
}

#[test]
fn the_outline_rings_the_silhouette_and_leaves_the_faces() {
    let mut c = cube("t-outline", [0.2, 0.4, 2.0], [0.0; 3], [0.0; 3], 1.0, -1);
    // 60 px of a 1080-high picture is 3.5 here.
    c.look.outline = 60.0;
    let Some(img) = render(&graph(plain(), vec![NodeKind::Model3D(c)]), &|_, _| None) else { return };
    // The front face is at distance 3.5: half a unit is 0.5/3.5 * 133 = 19 px.
    assert_eq!(px(&img, W / 2, H / 2), [0.0, 0.0, 0.0, 1.0], "a dark, opaque face");
    let ring = px(&img, W / 2 + 20, H / 2);
    assert!(near(ring[2], 2.0, 0.1) && near(ring[0], 0.2, 0.05), "{ring:?}");
    assert_eq!(px(&img, W / 2 + 26, H / 2)[3], 0.0);
}

#[test]
fn lines_glow_in_their_palette_slot() {
    for (slot, want) in [(-1, [0.0, 3.0, 0.0]), (2, [5.0, 0.0, 1.0])] {
        let mut c = cube(&format!("t-line{slot}"), [0.0, 3.0, 0.0], [0.0; 3], [0.0; 3], 1.0, slot);
        c.look.line = 60.0;
        let mut r = plain();
        r.palette[2] = [5.0, 0.0, 1.0];
        let Some(img) = render(&graph(r, vec![NodeKind::Model3D(c)]), &|_, _| None) else { return };
        let p = px(&img, W / 2 + 18, H / 2);
        assert!((0..3).all(|k| near(p[k], want[k], 0.1)), "slot {slot}: {p:?}");
        assert_eq!(px(&img, W / 2, H / 2)[..3], [0.0; 3], "no diagonal across the face");
    }
}

#[test]
fn depth_is_the_distance_and_far_where_nothing_is() {
    let c = cube("t-depth", [1.0; 3], [1.0; 3], [0.0; 3], 1.0, -1);
    let mut g = graph(plain(), vec![NodeKind::Model3D(c)]);
    g.view_out = 1;
    let Some(img) = render(&g, &|_, _| None) else { return };
    assert!(near(px(&img, W / 2, H / 2)[0], 3.5, 0.01), "{:?}", px(&img, W / 2, H / 2));
    assert!(px(&img, 1, 1)[0] > 9000.0);
}

#[test]
fn no_perspective_is_as_wide_as_it_says() {
    let c = cube("t-ortho", [1.0; 3], [1.0; 3], [0.0, 0.0, -3.0], 1.0, -1);
    let r = NeonRenderParams { ortho: true, ortho_width: 4.0, ..plain() };
    let Some(img) = render(&graph(r, vec![NodeKind::Model3D(c)]), &|_, _| None) else { return };
    let wide = (0..W).filter(|x| px(&img, *x, H / 2)[3] > 0.5).count();
    assert_eq!(wide, 24, "a unit of the four across 96 px");
}

#[test]
fn a_lamp_lights_the_side_it_is_on() {
    let mut r = plain();
    r.ambient = [0.0; 3];
    let c = cube("t-lamp", [1.0; 3], [1.0; 3], [0.0; 3], 1.0, -1);
    let lamp = LampParams { translate: [0.0, 0.0, 2.0], intensity: 1.0, color: [1.0, 0.5, 0.0], radius: 10.0, ..Default::default() };
    let lit = render(&graph(r.clone(), vec![NodeKind::Model3D(c.clone()), NodeKind::Lamp3D(lamp)]), &|_, _| None);
    let Some(lit) = lit else { return };
    let p = px(&lit, W / 2, H / 2);
    // 1.5 away of 10: (1 - 0.15)^2.
    assert!(near(p[0], 0.7225, 0.02) && near(p[1], 0.36, 0.02) && p[2] < 0.01, "{p:?}");
    let dark = render(&graph(r, vec![NodeKind::Model3D(c)]), &|_, _| None).unwrap();
    assert_eq!(px(&dark, W / 2, H / 2), [0.0, 0.0, 0.0, 1.0]);
}

#[test]
fn a_glossy_face_mirrors_a_lamp() {
    let mut r = plain();
    r.ambient = [0.0; 3];
    let mut c = cube("t-gloss", [1.0; 3], [0.0; 3], [0.0; 3], 1.0, -1);
    c.look.reflections = 1.0;
    let lamp = LampParams { translate: [0.0, 0.0, 2.0], intensity: 2.0, color: [0.0, 1.0, 0.0], radius: 10.0, ..Default::default() };
    let Some(img) = render(&graph(r, vec![NodeKind::Model3D(c), NodeKind::Lamp3D(lamp)]), &|_, _| None) else { return };
    let p = px(&img, W / 2, H / 2);
    // Straight on: 0.3 of its 2, times 0.6 square to the view.
    assert!(near(p[1], 0.36, 0.02) && p[0] < 0.01, "{p:?}");
}

#[test]
fn a_model_moving_across_the_shutter_smears() {
    let c = cube("t-blur", [1.0; 3], [1.0; 3], [0.0; 3], 1.0, -1);
    let r = NeonRenderParams { samples: 32, shutter: 0.5, ..plain() };
    let moving = |id: u64, dt: f32| {
        (id == 10).then(|| {
            let mut c = c.clone();
            c.xform.translate[0] = dt;
            NodeKind::Model3D(c)
        })
    };
    let Some(img) = render(&graph(r, vec![NodeKind::Model3D(c.clone())]), &moving) else { return };
    let edge = px(&img, W / 2 + 19, H / 2);
    assert!(edge[3] > 0.35 && edge[3] < 0.65, "half covered, half the time: {edge:?}");
    assert!(near(px(&img, W / 2, H / 2)[3], 1.0, 0.01));
}

#[test]
fn bloom_spills_light_and_leaves_alpha() {
    let mut c = cube("t-bloom", [8.0, 0.0, 0.0], [0.0; 3], [0.0; 3], 1.0, -1);
    c.look.outline = 60.0;
    let items = || vec![NodeKind::Model3D(c.clone())];
    let Some(off) = render(&graph(plain(), items()), &|_, _| None) else { return };
    let on = render(&graph(NeonRenderParams { bloom: 1.0, ..plain() }, items()), &|_, _| None).unwrap();
    let (x, y) = (W / 2 + 28, H / 2);
    assert_eq!(px(&off, x, y), [0.0; 4]);
    let p = px(&on, x, y);
    assert!(p[0] > 0.02 && p[1] < 1e-3 && p[3] == 0.0, "{p:?}");
}

#[test]
fn a_still_scene_draws_once() {
    let Some((ctx, mut comp)) = setup() else { return };
    let mut g = graph(plain(), vec![NodeKind::Model3D(cube("t-still", [1.0; 3], [1.0; 3], [0.0; 3], 1.0, -1))]);
    neon::lower(&mut g, &|_, _| None);
    frame(&ctx, &mut comp, &g);
    frame(&ctx, &mut comp, &g);
    assert_eq!(comp.neon_layer_draws(RENDER), Some(1));
}

/// A still of a model, for looking at.
#[test]
#[ignore]
fn look() {
    let Ok(path) = std::env::var("WOBBLE_NEON_MODEL") else { return };
    let Some(ctx) = ctx() else { return };
    let (w, h) = (1920u32, 1080u32);
    let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    comp.ensure_output(w, h);
    let num = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let mut p = ModelParams { path, frame: num("WOBBLE_NEON_FRAME", 0.0), ..Default::default() };
    let (m, err) = p.load();
    assert!(err.is_none(), "{err:?}");
    let m = m.unwrap();
    eprintln!("{} clips {:?}", p.status(), m.rig.clips.iter().map(|c| (&c.name, c.duration)).collect::<Vec<_>>());
    p.fit(&m);
    p.xform.rotate[1] = num("WOBBLE_NEON_YAW", 0.0);
    let mut g = Graph::default();
    g.nodes.insert(10, NodeKind::Model3D(p));
    g.nodes.insert(11, NodeKind::Lamp3D(LampParams::default()));
    g.nodes.insert(SCENE, NodeKind::Scene3D(SceneParams { inputs: 2 }));
    g.nodes.insert(RENDER, NodeKind::NeonRender(NeonRenderParams::default()));
    g.edges.insert((SCENE, 0), 10);
    g.edges.insert((SCENE, 1), 11);
    g.edges.insert((RENDER, SCENE_PORT), SCENE);
    g.view = Some(RENDER);
    neon::lower(&mut g, &|_, _| None);
    let t = std::time::Instant::now();
    let img = frame(&ctx, &mut comp, &g);
    eprintln!("{:?} with the compile and the readback", t.elapsed());
    let enc = |v: f32| {
        let v = v.clamp(0.0, 1.0);
        ((if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }) * 255.0 + 0.5) as u8
    };
    // A roll-off above 0.8 that keeps the hue, so what glows reads as such.
    let bytes: Vec<u8> = img
        .iter()
        .flat_map(|p| {
            let top = p[0].max(p[1]).max(p[2]);
            let s = if top > 0.8 { (0.8 + 0.2 * (1.0 - (-(top - 0.8) / 0.2).exp())) / top } else { 1.0 };
            [enc(p[0] * s), enc(p[1] * s), enc(p[2] * s)]
        })
        .collect();
    let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/neon-look.png");
    let mut e = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(out).unwrap()), w, h);
    e.set_color(png::ColorType::Rgb);
    e.write_header().unwrap().write_image_data(&bytes).unwrap();
}
