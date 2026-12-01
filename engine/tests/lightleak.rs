//! Light Leak on real pixels: brightest by its source and dark across the
//! frame, intensity 0 is the plate exactly, unwired it is light with no
//! alpha, screen never passes white, a proxy is the same picture, and the
//! clock moves it. Self-skips without a GPU (CI).

use engine::compositor::Compositor;
use engine::graph::{BlankParams, GlowMode, Graph, LeakLook, LightLeakParams, NodeKind};
use engine::timing::GpuTimer;
use half::f16;

const W: u32 = 256;
const H: u32 = 144;

fn ctx() -> Option<engine::GpuContext> {
    match engine::GpuContext::new() {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("SKIP lightleak test: no adapter ({e})");
            None
        }
    }
}

fn render_wh(ctx: &engine::GpuContext, comp: &mut Compositor, graph: &Graph, w: u32, h: u32) -> Vec<[f32; 4]> {
    assert!(comp.set_graph(graph), "fused shader failed to compile");
    let timer = GpuTimer::new(ctx);
    let mut warm = ctx.device.create_command_encoder(&Default::default());
    comp.encode_comp(&mut warm, &timer);
    ctx.queue.submit([warm.finish()]);
    comp.write_params(graph);
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    comp.encode_comp(&mut encoder, &timer);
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
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    ctx.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().unwrap().unwrap();
    let view = staging.slice(..).get_mapped_range().expect("a mapped buffer");
    let mut out = Vec::with_capacity((w * h) as usize);
    for y in 0..h as usize {
        let row: &[f16] = bytemuck::cast_slice(
            &view[y * padded as usize..y * padded as usize + (w * 8) as usize],
        );
        for c in row.chunks_exact(4) {
            out.push([c[0].to_f32(), c[1].to_f32(), c[2].to_f32(), c[3].to_f32()]);
        }
    }
    out
}

fn render_small(ctx: &engine::GpuContext, comp: &mut Compositor, graph: &Graph) -> Vec<[f32; 4]> {
    render_wh(ctx, comp, graph, W, H)
}

/// `plate` (a Blank, or nothing wired) -> Light Leak -> view.
fn graph(p: LightLeakParams, plate: Option<[f32; 4]>, w: u32, h: u32) -> Graph {
    let mut g = Graph::default_poc();
    g.nodes.insert(7, NodeKind::LightLeak(p));
    g.formats.insert(7, (w, h));
    if let Some(color) = plate {
        g.nodes.insert(3, NodeKind::Blank(BlankParams { size: (w, h), color, ..Default::default() }));
        g.formats.insert(3, (w, h));
        g.edges.insert((7, 0), 3);
    }
    g.view = Some(7);
    g
}

fn draw(ctx: &engine::GpuContext, comp: &mut Compositor, p: LightLeakParams, plate: Option<[f32; 4]>) -> Vec<[f32; 4]> {
    render_small(ctx, comp, &graph(p, plate, W, H))
}

fn lum(c: [f32; 4]) -> f32 {
    c[0] + c[1] + c[2]
}

fn at(img: &[[f32; 4]], x: f32, y: f32) -> [f32; 4] {
    img[(y * H as f32) as usize * W as usize + (x * W as f32) as usize]
}

#[test]
fn it_comes_in_from_the_source_and_fades_across_the_frame() {
    let Some(ctx) = ctx() else { return };
    let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 4);
    comp.ensure_output(W, H);
    let p = LightLeakParams { count: 1.0, drift: 0.0, spread: 0.0, vary: 0.0, warp: 0.0, texture: 0.0, streak: 0.0, flicker: 0.0, soft: 0.5, ..Default::default() };
    for (source, far) in [([0.98, 0.5], [0.02, 0.5]), ([0.02, 0.5], [0.98, 0.5]), ([0.5, 0.02], [0.5, 0.98])] {
        let img = draw(&ctx, &mut comp, LightLeakParams { source, width: 0.3, ..p }, None);
        let near = at(&img, source[0], source[1]);
        let mid = at(&img, 0.5 + (source[0] - 0.5) * 0.5, 0.5 + (source[1] - 0.5) * 0.5);
        assert!(lum(near) > 1.0 && lum(near) > lum(mid) && lum(mid) > lum(at(&img, far[0], far[1])), "{source:?}");
        assert!(lum(at(&img, far[0], far[1])) < 0.1 * lum(near), "{source:?} lit the far side");
        // Light: nothing wired, so no coverage.
        assert!(img.iter().all(|c| c[3] == 0.0));
        // It burns: red at the edge of the leak, whiter where it is hot.
        assert!(near[2] / near[0] > mid[2] / mid[0], "{source:?} {near:?} {mid:?}");
    }
}

#[test]
fn nothing_in_is_the_plate_and_screen_stays_under_white() {
    let Some(ctx) = ctx() else { return };
    let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 4);
    comp.ensure_output(W, H);
    let plate = [0.1, 0.2, 0.3, 1.0];
    for p in [
        LightLeakParams { intensity: 0.0, fog: 1.0, ..Default::default() },
        LightLeakParams { count: 0.0, fog: 1.0, ..Default::default() },
    ] {
        for c in draw(&ctx, &mut comp, p, Some(plate)) {
            for k in 0..4 {
                assert!((c[k] - plate[k]).abs() < 1e-3, "{c:?}");
            }
        }
    }
    let p = LightLeakParams { mode: GlowMode::Screen, core: [0.9; 3], mid: [0.9; 3], outer: [0.9; 3], texture: 0.0, streak: 0.0, count: 1.0, ..Default::default() };
    let img = draw(&ctx, &mut comp, p, Some([0.5, 0.5, 0.5, 1.0]));
    assert!(img.iter().all(|c| c[0] <= 1.001 && c[0] >= 0.499 && c[3] == 1.0));
    assert!(img.iter().any(|c| c[0] > 0.6));
    let only = draw(&ctx, &mut comp, LightLeakParams { mode: GlowMode::Only, ..Default::default() }, Some(plate));
    let add = draw(&ctx, &mut comp, LightLeakParams::default(), Some(plate));
    for (o, a) in only.iter().zip(&add) {
        for k in 0..3 {
            assert!((o[k] + plate[k] - a[k]).abs() < 4e-3 * a[k].max(1.0));
        }
    }
}

#[test]
fn a_proxy_is_the_same_leak_and_every_look_is_finite() {
    let Some(ctx) = ctx() else { return };
    let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 4);
    for look in LeakLook::ALL {
        let mut p = LightLeakParams { time: 37.0, presence: 1.0, ..Default::default() };
        look.apply(&mut p);
        comp.ensure_output(W, H);
        let full = draw(&ctx, &mut comp, p, None);
        assert!(full.iter().all(|c| c.iter().all(|v| v.is_finite() && *v >= 0.0)), "{look:?}");
        comp.ensure_output(W / 2, H / 2);
        let half = render_wh(&ctx, &mut comp, &graph(p, None, W / 2, H / 2), W / 2, H / 2);
        for y in (4..H / 2 - 4).step_by(8) {
            for x in (4..W / 2 - 4).step_by(8) {
                let a = half[(y * W / 2 + x) as usize];
                let q = |dx: u32, dy: u32| full[((2 * y + dy) * W + 2 * x + dx) as usize][0];
                let b = (q(0, 0) + q(1, 0) + q(0, 1) + q(1, 1)) * 0.25;
                assert!((a[0] - b).abs() < 0.05 + 0.1 * b, "{look:?} {x},{y}: {} vs {b}", a[0]);
            }
        }
    }
}

/// The clock wraps inside the shader's noise; the picture must not.
#[test]
fn it_moves_and_the_noise_wraps_without_a_jump() {
    let Some(ctx) = ctx() else { return };
    let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 4);
    comp.ensure_output(W, H);
    let p = LightLeakParams { flicker: 0.0, drift: 0.0, streak: 0.5, texture: 0.8, evolve: 1.0, ..Default::default() };
    let mut go = |time: f32| draw(&ctx, &mut comp, LightLeakParams { time, ..p }, None);
    let diff = |a: &[[f32; 4]], b: &[[f32; 4]]| {
        a.iter().zip(b).map(|(a, b)| (a[0] - b[0]).abs()).fold(0.0f32, f32::max)
    };
    let a = go(0.0);
    assert!(diff(&a, &go(40.0)) > 0.1, "it does not move");
    let t = 1024.0 * 24.0;
    let d = diff(&go(t - 0.02), &go(t + 0.02));
    assert!(d < 0.05, "the wrap jumps by {d}");
}

/// Every look over a plate at three frames, to `target/lightleak-look.png`.
/// `cargo test -p engine --test lightleak look_sheet -- --ignored`.
#[test]
#[ignore]
fn look_sheet() {
    let Some(ctx) = ctx() else { return };
    let (w, h) = (640u32, 360u32);
    let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 4);
    comp.ensure_output(w, h);
    let (sw, sh) = (w * 3, h * LeakLook::ALL.len() as u32);
    let mut px = vec![0u8; (sw * sh * 3) as usize];
    for (r, look) in LeakLook::ALL.into_iter().enumerate() {
        for c in 0..3u32 {
            let mut p = LightLeakParams { seed: 3.0, time: 10.0 + 22.0 * c as f32, ..Default::default() };
            look.apply(&mut p);
            let img = render_wh(&ctx, &mut comp, &graph(p, Some([0.03, 0.04, 0.05, 1.0]), w, h), w, h);
            for y in 0..h {
                for x in 0..w {
                    let v = img[(y * w + x) as usize];
                    let o = (((r as u32 * h + y) * sw + c * w + x) * 3) as usize;
                    for k in 0..3 {
                        px[o + k] = ((1.0 - (-1.3 * v[k]).exp()).clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
                    }
                }
            }
        }
    }
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/lightleak-look.png");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let f = std::fs::File::create(&path).unwrap();
    let mut e = png::Encoder::new(std::io::BufWriter::new(f), sw, sh);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    e.write_header().unwrap().write_image_data(&px).unwrap();
    eprintln!("wrote {}", path.display());
}
