//! Headless integration for the Glow node: the mip-pyramid bloom through the
//! real Compositor. Verifies the pyramid stage runs, that light actually
//! spreads far beyond any single octave's radius, that `falloff` widens the
//! tail, and that the threshold keeps dim pixels out of it.
//! Self-skips without a GPU (CI).

use engine::compositor::Compositor;
use engine::decode::ImageInfo;
use engine::graph::{Graph, GlowMode, GlowParams, NodeKind};
use engine::timing::GpuTimer;
use half::f16;

const W: u32 = 256;
const H: u32 = 256;

fn ctx() -> Option<engine::GpuContext> {
    match engine::GpuContext::new() {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("SKIP glow test: no adapter ({e})");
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

/// A small bright square at the centre on a dim (sub-threshold) grey field.
fn plate() -> Vec<[f16; 4]> {
    let mut px = Vec::new();
    for y in 0..H as usize {
        for x in 0..W as usize {
            let hot = (x as i32 - 128).abs() < 4 && (y as i32 - 128).abs() < 4;
            let v = if hot { 16.0 } else { 0.2 };
            px.push([
                f16::from_f32(v),
                f16::from_f32(v),
                f16::from_f32(v),
                f16::ONE,
            ]);
        }
    }
    px
}

fn glow_graph(p: GlowParams) -> Graph {
    let mut g = Graph::default();
    g.nodes.insert(1, NodeKind::read(0, ""));
    g.nodes.insert(2, NodeKind::Glow(p));
    g.edges.insert((2, 0), 1);
    g.view = Some(2);
    g
}

#[test]
fn glow_spreads_far_and_respects_threshold() {
    let Some(ctx) = ctx() else { return };
    let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    upload(&ctx, &mut comp, &plate());
    comp.ensure_output(W, H);

    let base = GlowParams {
        size: 120.0,
        size_y: 120.0,
        xy: false,
        falloff: 0.7,
        threshold: 1.0,
        knee: 0.5,
        intensity: 1.0,
        tint: [1.0, 1.0, 1.0],
        mode: GlowMode::Only,
    };
    let out = render(&ctx, &mut comp, &glow_graph(base));
    let row = 128 * W as usize;
    let at = |o: &Vec<[f32; 4]>, x: usize| o[row + x][0];

    // Core glows, and the halo is still alive 100px out — a radius no single
    // separable pass in this comp reaches without 300 taps per pixel.
    assert!(at(&out, 128) > 0.1, "core should glow, got {}", at(&out, 128));
    assert!(at(&out, 168) > 0.0005, "halo at 40px, got {}", at(&out, 168));
    assert!(at(&out, 228) > 0.0001, "halo at 100px, got {}", at(&out, 228));
    // Monotonic falloff away from the core (no octave banding / ringing).
    for x in [140usize, 160, 180, 200, 220] {
        assert!(
            at(&out, x) > at(&out, x + 10),
            "falloff must be monotonic: {} at {x} vs {} at {}",
            at(&out, x),
            at(&out, x + 10),
            x + 10
        );
    }

    // The dim field is below threshold: it must contribute essentially
    // nothing, so a far corner stays near black in glow-only mode.
    assert!(out[8 * W as usize + 8][0] < 0.02, "sub-threshold field leaked");

    // Falloff is the shape control: more weight on the wide octaves must
    // push relatively more energy into the far halo.
    let wide = render(
        &ctx,
        &mut comp,
        &glow_graph(GlowParams { falloff: 1.0, ..base }),
    );
    let ratio = |o: &Vec<[f32; 4]>| at(o, 228) / at(o, 130).max(1e-6);
    assert!(
        ratio(&wide) > ratio(&out) * 1.5,
        "falloff=1.0 should broaden the tail: {} vs {}",
        ratio(&wide),
        ratio(&out)
    );

    // Add mode returns the original plus the glow.
    let add = render(&ctx, &mut comp, &glow_graph(GlowParams { mode: GlowMode::Add, ..base }));
    let far = 8 * W as usize + 8;
    assert!(
        (add[far][0] - (0.2 + out[far][0])).abs() < 0.01,
        "add mode must be original + glow, got {}",
        add[far][0]
    );
    assert!((add[far][3] - 1.0).abs() < 0.01, "alpha must be the original's");
}

/// How far from the core, along each axis, the glow has fallen to `f` of it.
fn reach(o: &[[f32; 4]], f: f32) -> (usize, usize) {
    let at = |x: usize, y: usize| o[y * W as usize + x][0];
    let core = at(128, 128);
    let walk = |d: &dyn Fn(usize) -> f32| (0..120).find(|i| d(*i) < core * f).unwrap_or(120);
    (walk(&|i| at(128 + i, 128)), walk(&|i| at(128, 128 + i)))
}

#[test]
fn separate_sizes_stretch_the_halo() {
    let Some(ctx) = ctx() else { return };
    let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    upload(&ctx, &mut comp, &plate());
    comp.ensure_output(W, H);
    let of = |size: f32, size_y: f32, xy: bool| GlowParams {
        size,
        size_y,
        xy,
        falloff: 1.0,
        threshold: 1.0,
        mode: GlowMode::Only,
        ..Default::default()
    };
    let mut go = |p| render(&ctx, &mut comp, &glow_graph(p));

    // Equal sizes are the plain glow.
    let plain = go(of(60.0, 5.0, false));
    let same = go(of(60.0, 60.0, true));
    for (a, b) in plain.iter().zip(&same) {
        assert!((a[0] - b[0]).abs() < 0.02 * plain[128 * W as usize + 128][0], "{} vs {}", a[0], b[0]);
    }

    let wide = go(of(60.0, 8.0, true));
    let (x, y) = reach(&wide, 0.05);
    println!("60 x 8: {x} across, {y} down");
    assert!(x > 2 * y && y > 2, "60 across, 8 down: {x} x {y}");
    // The same turned a quarter is the transpose.
    let tall = go(of(8.0, 60.0, true));
    for y in 0..H as usize {
        for x in 0..W as usize {
            let (a, b) = (wide[y * W as usize + x][0], tall[x * W as usize + y][0]);
            assert!((a - b).abs() < 2e-3 + 0.01 * a, "not the transpose at {x},{y}: {a} vs {b}");
        }
    }
    // A streak: no size down leaves the rows alone, so above the hot
    // square there is nothing at all.
    let streak = go(of(60.0, 0.0, true));
    let v = |x: usize, y: usize| streak[y * W as usize + x][0];
    assert!(v(170, 128) > 0.01, "a streak across: {}", v(170, 128));
    assert!(v(128, 140) < 1e-4 && v(128, 116) < 1e-4, "nothing down: {}", v(128, 140));
    // Light is kept whatever the shape.
    let sum = |o: &[[f32; 4]]| o.iter().map(|p| p[0]).sum::<f32>();
    assert!((sum(&wide) / sum(&plain) - 1.0).abs() < 0.06, "{} vs {}", sum(&wide), sum(&plain));
    // Every ratio falls smoothly off the core, both ways.
    for sy in [0.0, 3.0, 11.0, 25.0, 43.0, 59.0] {
        let o = go(of(60.0, sy, true));
        let v = |x: usize, y: usize| o[y * W as usize + x][0];
        for i in 6..100 {
            let slack = 1e-3 + 0.02 * v(128 + i, 128);
            assert!(v(129 + i, 128) <= v(128 + i, 128) + slack, "size y {sy}: rises across at {i}");
            let slack = 1e-3 + 0.02 * v(128, 128 + i);
            assert!(v(128, 129 + i) <= v(128, 128 + i) + slack, "size y {sy}: rises down at {i}");
        }
    }
}
