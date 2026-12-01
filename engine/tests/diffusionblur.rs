//! Headless integration for the Diffusion Blur node through the real
//! Compositor. Self-skips without a GPU (CI).

use engine::compositor::Compositor;
use engine::decode::ImageInfo;
use engine::graph::{DiffusionBlurMode, DiffusionBlurParams, Graph, NodeKind};
use engine::timing::GpuTimer;
use half::f16;

const W: u32 = 256;
const H: u32 = 256;

fn ctx() -> Option<engine::GpuContext> {
    match engine::GpuContext::new() {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("SKIP diffusion blur test: no adapter ({e})");
            None
        }
    }
}

fn upload(ctx: &engine::GpuContext, comp: &mut Compositor, slot: usize, px: &[[f16; 4]]) {
    comp.ensure_reader(slot, ImageInfo { width: W, height: H });
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &comp.reader_texture(slot).unwrap().texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(px),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(W * 8),
            rows_per_image: Some(H),
        },
        wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
    );
}

fn render(ctx: &engine::GpuContext, comp: &mut Compositor, graph: &Graph) -> Vec<[f32; 4]> {
    assert!(comp.set_graph(graph), "fused shader failed to compile");
    let timer = GpuTimer::new(ctx);
    // Warm-up encode: stage textures are allocated inside encode_comp, and
    // write_params only reaches stages that already exist.
    let mut warm = ctx.device.create_command_encoder(&Default::default());
    comp.encode_comp(&mut warm, &timer);
    ctx.queue.submit([warm.finish()]);
    comp.write_params(graph);
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    comp.encode_comp(&mut encoder, &timer);
    let padded = (W * 8).div_ceil(256) * 256;
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (padded * H) as u64,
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
                rows_per_image: Some(H),
            },
        },
        wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
    );
    ctx.queue.submit([encoder.finish()]);
    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    let data = slice.get_mapped_range().expect("a mapped buffer");
    let mut out = Vec::with_capacity((W * H) as usize);
    for y in 0..H as usize {
        let row = &data[y * padded as usize..][..(W * 8) as usize];
        let halves: &[f16] = bytemuck::cast_slice(row);
        for x in 0..W as usize {
            let p = &halves[x * 4..][..4];
            out.push([p[0].to_f32(), p[1].to_f32(), p[2].to_f32(), p[3].to_f32()]);
        }
    }
    drop(data);
    staging.unmap();
    out
}

fn at(o: &[[f32; 4]], x: u32, y: u32) -> f32 {
    o[(y * W + x) as usize][0]
}

/// Black but for a `half * 2` px square of 100 about (cx, cy); alpha follows.
fn dot(cx: u32, cy: u32, half: u32) -> Vec<[f16; 4]> {
    (0..W * H)
        .map(|i| {
            let (x, y) = (i % W, i / W);
            let on = x + half >= cx && x < cx + half && y + half >= cy && y < cy + half;
            let v = f16::from_f32(if on { 100.0 } else { 0.0 });
            [v, v, v, if on { f16::ONE } else { f16::ZERO }]
        })
        .collect()
}

fn graph_of(p: DiffusionBlurParams) -> Graph {
    let mut g = Graph::default();
    g.nodes.insert(1, NodeKind::read(0, ""));
    g.nodes.insert(2, NodeKind::DiffusionBlur(p));
    g.edges.insert((2, 0), 1);
    g.view = Some(2);
    g
}

/// The plate through the node.
fn run(src: &[[f16; 4]], p: DiffusionBlurParams) -> Option<Vec<[f32; 4]>> {
    let ctx = ctx()?;
    let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    comp.ensure_output(W, H);
    upload(&ctx, &mut comp, 0, src);
    Some(render(&ctx, &mut comp, &graph_of(p)))
}

/// Total light, its horizontal mean and sigma.
fn moments(o: &[[f32; 4]]) -> (f64, f64, f64) {
    let (mut s, mut sx, mut sxx) = (0f64, 0f64, 0f64);
    for (i, p) in o.iter().enumerate() {
        let x = (i as u32 % W) as f64 + 0.5;
        s += p[0] as f64;
        sx += p[0] as f64 * x;
        sxx += p[0] as f64 * x * x;
    }
    let m = sx / s;
    (s, m, (sxx / s - m * m).sqrt())
}

#[test]
fn size_or_mix_zero_is_exactly_the_input() {
    let src = dot(100, 90, 4);
    for p in [
        DiffusionBlurParams { size: 0.0, ..Default::default() },
        DiffusionBlurParams { mix: 0.0, ..Default::default() },
        DiffusionBlurParams { mix: 0.0, mode: DiffusionBlurMode::Glow, ..Default::default() },
    ] {
        let Some(out) = run(&src, p) else { return };
        for (o, s) in out.iter().zip(&src) {
            assert_eq!(*o, s.map(|v| v.to_f32()), "{p:?}");
        }
    }
}

/// `size` means what it says: one blur has that sigma, keeps the light and
/// stays put.
#[test]
fn one_blur_has_the_sigma_it_was_asked_for() {
    let src = dot(128, 128, 1);
    for size in [3.0f32, 7.0, 15.0, 24.0] {
        let p = DiffusionBlurParams { size, blurs: 1.0, ..Default::default() };
        let Some(out) = run(&src, p) else { return };
        let (sum, mean, sigma) = moments(&out);
        println!("size {size}: sum {sum:.1} mean {mean:.3} sigma {sigma:.3}");
        assert!((sum - 400.0).abs() < 8.0, "size {size}: light kept, {sum}");
        assert!((mean - 128.0).abs() < 0.1, "size {size}: stays put, {mean}");
        assert!((sigma / size as f64 - 1.0).abs() < 0.06, "size {size}: sigma {sigma}");
    }
}

/// The average of N blurs is the average of N one-blur renders.
#[test]
fn it_is_the_average_of_its_blurs() {
    let src = dot(128, 128, 4);
    let p = DiffusionBlurParams { size: 24.0, blurs: 4.0, growth: 2.0, ..Default::default() };
    let Some(all) = run(&src, p) else { return };
    let parts: Vec<_> =
        p.sigmas().iter().map(|(s, _)| run(&src, DiffusionBlurParams { size: *s, blurs: 1.0, ..p }).unwrap()).collect();
    for i in 0..all.len() {
        for c in [0, 3] {
            let want = parts.iter().map(|o| o[i][c]).sum::<f32>() / parts.len() as f32;
            assert!((all[i][c] - want).abs() < 0.01 * want.abs() + 0.02, "px {i}.{c}: {} vs {want}", all[i][c]);
        }
    }
}

/// No level shows its grid: along a row out of the dot the tail only ever
/// falls, and its slope never jumps. A bilinear upsample of a coarse level
/// fails this (a kink at every texel centre).
#[test]
fn the_tail_is_smooth() {
    let Some(out) = run(&dot(128, 128, 4), DiffusionBlurParams { size: 24.0, blurs: 1.0, ..Default::default() })
    else {
        return;
    };
    let row: Vec<f32> = (128..228).map(|x| at(&out, x, 128)).collect();
    let peak = row[0];
    for w in row.windows(2) {
        assert!(w[1] <= w[0] + peak * 1e-3, "falls all the way: {} then {}", w[0], w[1]);
    }
    let bend = row.windows(3).map(|w| (w[0] - 2.0 * w[1] + w[2]).abs()).fold(0.0, f32::max);
    // A gaussian's second difference peaks at peak / sigma^2.
    assert!(bend < 4.0 * peak / (24.0 * 24.0), "bend {bend} of peak {peak}");
}

#[test]
fn glow_adds_and_leaves_alpha() {
    let src = dot(128, 128, 8);
    let p = DiffusionBlurParams { size: 20.0, ..Default::default() };
    let Some(blur) = run(&src, p) else { return };
    let glow = run(&src, DiffusionBlurParams { mode: DiffusionBlurMode::Glow, ..p }).unwrap();
    for i in 0..glow.len() {
        let want = src[i][0].to_f32() + blur[i][0];
        assert!((glow[i][0] - want).abs() < 0.01 * want + 0.01, "{} vs {want}", glow[i][0]);
        assert_eq!(glow[i][3], src[i][3].to_f32());
    }
}
