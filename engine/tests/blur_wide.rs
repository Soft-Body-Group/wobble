//! A WIDE Blur on the GPU against the gaussian it claims to be: round, as
//! wide as it says, smooth from one pixel to the next, continuous across
//! the sizes where it changes level, and the edge still a clamp. (It used
//! to cut its kernel at 128 px, so past sigma 43 it was a box.)
//! Self-skips without a GPU (CI).

use engine::compositor::Compositor;
use engine::decode::ImageInfo;
use engine::graph::{BlurParams, Graph, NodeKind};
use engine::timing::GpuTimer;
use half::f16;

const W: u32 = 512;
const H: u32 = 512;

fn ctx() -> Option<engine::GpuContext> {
    match engine::GpuContext::new() {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("SKIP blur_wide test: no adapter ({e})");
            None
        }
    }
}

fn upload(ctx: &engine::GpuContext, comp: &mut Compositor, px: &[[f16; 4]]) {
    comp.ensure_reader(0, ImageInfo { width: W, height: H });
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &comp.reader_texture(0).unwrap().texture,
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
    // Warm-up encode: the pyramid textures are allocated inside encode_comp,
    // and write_params only reaches stages that already exist.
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


fn px(v: f32) -> [f16; 4] {
    [f16::from_f32(v), f16::from_f32(v), f16::from_f32(v), f16::ONE]
}

/// One hot pixel, as bright as a half float takes without surprises.
fn dot(cx: usize, cy: usize, v: f32) -> Vec<[f16; 4]> {
    (0..(W * H) as usize).map(|i| px(if i == cy * W as usize + cx { v } else { 0.0 })).collect()
}

fn blur(size: f32) -> Graph {
    let mut g = Graph::default();
    g.nodes.insert(1, NodeKind::read(0, ""));
    g.nodes.insert(2, NodeKind::Blur(BlurParams { size, ..Default::default() }));
    g.edges.insert((2, 0), 1);
    g.view = Some(2);
    g
}

#[test]
fn a_dot_becomes_the_gaussian_at_every_size() {
    let Some(ctx) = ctx() else { return };
    let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    comp.ensure_output(W, H);
    // An odd place: not on any level's cell centre.
    let (cx, cy) = (251usize, 262usize);
    for sigma in [4.0f32, 7.9, 8.1, 10.0, 20.0, 31.9, 32.1, 50.0] {
        let peak = 1.0f32;
        let v = (peak * std::f32::consts::TAU * sigma * sigma).min(60000.0);
        let peak = v / (std::f32::consts::TAU * sigma * sigma);
        upload(&ctx, &mut comp, &dot(cx, cy, v));
        let out = render(&ctx, &mut comp, &blur(sigma));
        let mut worst = 0.0f32;
        for y in 0..H as usize {
            for x in 0..W as usize {
                let (dx, dy) = (x as f32 - cx as f32, y as f32 - cy as f32);
                // Well inside the edges, which fold light back.
                let want = peak * (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp();
                let e = (out[y * W as usize + x][0] - want).abs() / peak;
                worst = worst.max(e);
            }
        }
        println!("sigma {sigma}: worst error {worst} of the peak");
        assert!(worst < 0.012, "sigma {sigma}: off the gaussian by {worst} of its peak");
    }
}

#[test]
fn a_very_wide_blur_is_smooth_and_keeps_its_light() {
    let Some(ctx) = ctx() else { return };
    let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    comp.ensure_output(W, H);
    // A bright step off-centre: the profile of a 1D gaussian's integral.
    let step: Vec<_> = (0..W * H).map(|i| px(if i % W < 201 { 1.0 } else { 0.0 })).collect();
    upload(&ctx, &mut comp, &step);
    for sigma in [60.0f32, 120.0, 127.9, 128.1] {
        let out = render(&ctx, &mut comp, &blur(sigma));
        let row = &out[200 * W as usize..201 * W as usize];
        // Midway at the step, where both clamped sides are flat to infinity.
        let mid = 0.5 * (row[200][0] + row[201][0]);
        assert!((mid - 0.5).abs() < 0.01, "sigma {sigma}: {mid} at the step");
        // The slope there is the gaussian's height.
        let slope = (row[190][0] - row[210][0]) / 20.0;
        let want = 1.0 / (sigma * std::f32::consts::TAU.sqrt());
        assert!((slope / want - 1.0).abs() < 0.04, "sigma {sigma}: slope {slope}, want {want}");
        // Every pixel against the integral, worst of the interior: blocks
        // would stand off it. A half float steps 0.0005 here, and three
        // passes of them stack up.
        for x in 1..W as usize {
            let d = row[x - 1][0] - row[x][0];
            assert!(d > -1.1e-3 && d < want + 2.0e-3, "sigma {sigma}: a step of {d} at {x}, steepest is {want}");
        }
        for x in 16..W as usize - 16 {
            let d2 = row[x + 16][0] - 2.0 * row[x][0] + row[x - 16][0];
            let curve = 0.242 / (sigma * sigma) * 256.0;
            assert!(d2.abs() < curve + 4.0e-3, "sigma {sigma}: a bend of {d2} at {x}");
        }
        // Along the step nothing varies.
        assert!((out[10 * W as usize + 201][0] - row[201][0]).abs() < 2e-3);
    }
}

#[test]
fn flat_stays_flat_to_the_edge() {
    let Some(ctx) = ctx() else { return };
    let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    comp.ensure_output(W, H);
    upload(&ctx, &mut comp, &vec![px(0.7); (W * H) as usize]);
    for sigma in [9.0, 70.0, 400.0, 3000.0] {
        for p in render(&ctx, &mut comp, &blur(sigma)) {
            assert!((p[0] - 0.7).abs() < 3e-3 && (p[3] - 1.0).abs() < 3e-3, "sigma {sigma}: {p:?}");
        }
    }
}

#[test]
fn separate_sizes_blur_each_axis_by_its_own() {
    let Some(ctx) = ctx() else { return };
    let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    comp.ensure_output(W, H);
    let (cx, cy) = (251usize, 262usize);
    let (sx, sy) = (40.0f32, 6.0f32);
    let v = std::f32::consts::TAU * sx * sy;
    upload(&ctx, &mut comp, &dot(cx, cy, v));
    let mut g = blur(sx);
    if let Some(NodeKind::Blur(b)) = g.nodes.get_mut(&2) {
        b.size_y = sy;
        b.xy = true;
    }
    let out = render(&ctx, &mut comp, &g);
    let mut worst = 0.0f32;
    for y in 0..H as usize {
        for x in 0..W as usize {
            let (dx, dy) = (x as f32 - cx as f32, y as f32 - cy as f32);
            let want = (-(dx * dx) / (2.0 * sx * sx) - dy * dy / (2.0 * sy * sy)).exp();
            worst = worst.max((out[y * W as usize + x][0] - want).abs());
        }
    }
    assert!(worst < 0.012, "40 across, 6 down: off the gaussian by {worst} of its peak");
    // Off, size_y is not read.
    if let Some(NodeKind::Blur(b)) = g.nodes.get_mut(&2) {
        b.xy = false;
    }
    let round = render(&ctx, &mut comp, &g);
    let at = |o: &[[f32; 4]], x: usize, y: usize| o[y * W as usize + x][0];
    assert!((at(&round, cx, cy + 40) - at(&round, cx + 40, cy)).abs() < 1e-3, "linked is round");
}
