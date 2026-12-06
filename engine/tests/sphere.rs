//! The Sphere node and a Noise's latlong projection on real pixels: the GPU
//! field is the CPU's, it closes at the seam and the poles, and wrapped on
//! a Sphere it is the 3D field at the surface point. Writes
//! `target/sphere-*.png` to look at. Self-skips without a GPU (CI).

use engine::compositor::Compositor;
use engine::field::{self, FieldFbmMode, FieldGraph, FieldNode, VoronoiMode, WarpMode};
use engine::graph::{Graph, NodeKind, NoiseParams, NoiseProjection, PlanetMode, PlanetParams, SphereParams};
use engine::timing::GpuTimer;
use half::f16;

const W: u32 = 512;
const H: u32 = 256;

fn ctx() -> Option<engine::GpuContext> {
    match engine::GpuContext::new() {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("SKIP sphere test: no adapter ({e})");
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

fn save(img: &[[f32; 4]], name: &str) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!("sphere-{name}.png"));
    let enc = |v: f32| {
        let v = v.clamp(0.0, 1.0);
        let s = if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
        (s * 255.0 + 0.5) as u8
    };
    let mut bytes = Vec::with_capacity((W * H * 3) as usize);
    for c in img {
        // Over black: the output is premultiplied.
        bytes.extend([enc(c[0]), enc(c[1]), enc(c[2])]);
    }
    let file = std::fs::File::create(&path).unwrap();
    let mut e = png::Encoder::new(std::io::BufWriter::new(file), W, H);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    e.write_header().unwrap().write_image_data(&bytes).unwrap();
    eprintln!("wrote {}", path.display());
}

fn comp(ctx: &engine::GpuContext) -> Compositor {
    let mut c = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 4);
    c.ensure_output(W, H);
    c
}

fn fbm(scale: [f32; 2], seed: f32) -> FieldNode {
    FieldNode::Fbm {
        mode: FieldFbmMode::Fbm,
        scale,
        offset: [0.0, 0.0],
        lacunarity: 2.0,
        gain: 0.5,
        seed,
        octaves: 4,
        speed: 1.0,
        uniform: 1.0,
        more: Default::default(),
    }
}

fn noise(nodes: Vec<(u64, FieldNode)>, edges: Vec<((u64, usize), u64)>, out: u64) -> NoiseParams {
    let mut graph = FieldGraph::default();
    graph.nodes.extend(nodes);
    graph.edges.extend(edges);
    graph.out = Some(out);
    NoiseParams { size: (W, H), graph, projection: NoiseProjection::Latlong, speed: 1.0, ..Default::default() }
}

/// One of everything whose meaning changes on the sphere.
fn cases() -> Vec<(&'static str, NoiseParams)> {
    let vor = |mode| FieldNode::Voronoi { mode, scale: [0.06, 0.04], jitter: 0.9, seed: 3.0, speed: 1.0, more: Default::default() };
    let shape = FieldNode::Shape {
        kind: field::ShapeKind::Ellipse,
        center: [0.4, 0.2],
        size: [0.15, 0.1],
        feather: 0.1,
    };
    vec![
        ("fbm", noise(vec![(1, fbm([0.1, 0.1], 2.0))], vec![], 1)),
        ("bands", noise(vec![(1, fbm([0.3, 0.03], 0.0))], vec![], 1)),
        ("voronoi", noise(vec![(1, vor(VoronoiMode::F1))], vec![], 1)),
        ("ridges", noise(vec![(1, vor(VoronoiMode::Ridges))], vec![], 1)),
        (
            "smooth chebyshev",
            noise(
                vec![(1, FieldNode::Voronoi {
                    mode: VoronoiMode::Smooth,
                    scale: [0.06, 0.04],
                    jitter: 0.9,
                    seed: 3.0,
                    speed: 1.0,
                    more: field::VoronoiMore { metric: field::VoronoiMetric::Chebyshev, exponent: 3.0, smooth: 0.1 },
                })],
                vec![],
                1,
            ),
        ),
        (
            "warp",
            noise(
                vec![
                    (1, fbm([0.1, 0.1], 0.0)),
                    (2, fbm([0.2, 0.2], 5.0)),
                    (3, FieldNode::Warp { mode: WarpMode::Offset, amount: 0.2 }),
                ],
                vec![((3, 0), 1), ((3, 1), 2), ((3, field::WARP_Y), 2)],
                3,
            ),
        ),
        (
            "curl",
            noise(
                vec![
                    (1, fbm([0.1, 0.1], 0.0)),
                    (2, fbm([0.2, 0.2], 5.0)),
                    (3, FieldNode::Warp { mode: WarpMode::Curl, amount: 0.02 }),
                ],
                vec![((3, 0), 1), ((3, 1), 2)],
                3,
            ),
        ),
        (
            "gradient",
            noise(
                vec![(1, fbm([0.2, 0.2], 0.0)), (2, FieldNode::Gradient { axis: field::Axis::Y, step: 0.01 })],
                vec![((2, 0), 1)],
                2,
            ),
        ),
        ("shape", noise(vec![(1, shape)], vec![], 1)),
        (
            "gabor",
            noise(
                vec![(1, FieldNode::Gabor { kind: field::GaborKind::Gabor, scale: 0.03, freq: 1.5, angle: 30.0, spread: 0.3, seed: 2.0, speed: 1.0 })],
                vec![],
                1,
            ),
        ),
        ("coord", noise(vec![(1, FieldNode::Coord { kind: field::CoordKind::Y, scale: 1.0 })], vec![], 1)),
        (
            "xform",
            noise(
                vec![
                    (1, fbm([0.1, 0.02], 0.0)),
                    (
                        2,
                        FieldNode::Xform {
                            mode: field::XformMode::Rotate,
                            center: [0.0, 0.0],
                            angle: 40.0,
                            scale: [1.0, 1.0],
                            polar: [1.0, 1.0],
                            period: [0.2, 0.2],
                        },
                    ),
                ],
                vec![((2, 0), 1)],
                2,
            ),
        ),
        (
            "loop",
            noise(
                vec![(1, {
                    let mut f = fbm([0.1, 0.1], 0.0);
                    if let FieldNode::Fbm { more, .. } = &mut f {
                        more.loop_len = 5.0;
                    }
                    f
                })],
                vec![],
                1,
            ),
        ),
        (
            "coord sockets",
            noise(
                vec![(1, fbm([0.1, 0.1], 0.0)), (2, fbm([0.3, 0.3], 9.0))],
                vec![((1, 8), 2)],
                1,
            ),
        ),
    ]
}

fn latlong(ctx: &engine::GpuContext, comp: &mut Compositor, p: NoiseParams) -> Vec<[f32; 4]> {
    let mut g = Graph::default();
    g.nodes.insert(7, NodeKind::Noise(p));
    g.formats.insert(7, (W, H));
    g.view = Some(7);
    render_wh(ctx, comp, &g, W, H)
}

fn cpu(p: &NoiseParams, u: f32, v: f32) -> f32 {
    let q = field::sphere::of_flat([u * p.scale, v * 0.5 * p.scale], p.scale);
    field::sphere::eval_frame(&p.graph, q, p.scale, p.seed, &p.frame(W as f32), 1.0)
}

#[test]
fn the_gpu_field_is_the_cpus() {
    let Some(ctx) = ctx() else { return };
    let mut comp = comp(&ctx);
    for (name, p) in cases() {
        for (time, scale) in [(0.0, 1.0), (13.0, 2.0)] {
            let p = NoiseParams { time, scale, ..p.clone() };
            let img = latlong(&ctx, &mut comp, p.clone());
            if time == 0.0 {
                save(&img, name);
            }
            let (mut worst, mut mean, mut n) = (0.0f32, 0.0, 0.0);
            for y in (0..H).step_by(17) {
                for x in (0..W).step_by(13) {
                    let want = cpu(&p, (x as f32 + 0.5) / W as f32, (y as f32 + 0.5) / H as f32);
                    let d = (img[(y * W + x) as usize][0] - want).abs();
                    worst = worst.max(d);
                    mean += d;
                    n += 1.0;
                }
            }
            eprintln!("{name} t{time}: worst {worst}");
            // Differences of finite differences amplify f32 noise; a cell
            // edge can fall either way.
            let tol = match name {
                "gradient" => 0.03,
                _ => 0.005,
            };
            assert!(worst < tol && mean / n < tol * 0.1 + 0.001, "{name} at {time}: worst {worst} mean {}", mean / n);
        }
    }
}

/// Across the left/right edge the picture steps no more than it does
/// anywhere else, and the pole rows are one value.
#[test]
fn the_latlong_closes_at_the_seam_and_the_poles() {
    let Some(ctx) = ctx() else { return };
    let mut comp = comp(&ctx);
    for (name, p) in cases().into_iter().filter(|(n, _)| !matches!(*n, "shape" | "coord" | "gabor")) {
        let p = NoiseParams { time: 6.0, ..p };
        let img = latlong(&ctx, &mut comp, p);
        let at = |x: u32, y: u32| img[(y * W + x) as usize][0];
        let step = |x: u32| (0..H).map(|y| (at(x % W, y) - at((x + 1) % W, y)).abs()).fold(0.0f32, f32::max);
        let inside = (0..W - 1).map(step).fold(0.0f32, f32::max);
        assert!(step(W - 1) <= inside * 1.01, "{name}: seam {} inside {inside}", step(W - 1));
        for y in [0, H - 1] {
            let row: Vec<f32> = (0..W).map(|x| at(x, y)).collect();
            let jump = (0..W as usize).map(|x| (row[x] - row[(x + 1) % W as usize]).abs()).fold(0.0f32, f32::max);
            assert!(jump < if name == "gradient" { 0.5 } else { 0.06 }, "{name}: row {y} steps {jump}");
        }
    }
}

fn wrap(ctx: &engine::GpuContext, comp: &mut Compositor, map: NodeKind, s: SphereParams) -> Vec<[f32; 4]> {
    let mut g = Graph::default();
    g.nodes.insert(1, map);
    // Not the frame's format, so a lookup in the wrong one shows.
    g.formats.insert(1, (1024, 512));
    g.nodes.insert(7, NodeKind::Sphere(s));
    g.edges.insert((7, 0), 1);
    g.formats.insert(7, (W, H));
    g.view = Some(7);
    render_wh(ctx, comp, &g, W, H)
}

fn ball() -> SphereParams {
    SphereParams {
        size: (W, H),
        center: [256.0, 128.0],
        radius: 110.0,
        rotate: [0.0; 3],
        spin: 0.0,
        samples: 1,
        limb: 0.0,
        ..Default::default()
    }
}

#[test]
fn a_wrapped_latlong_is_the_field_on_the_surface() {
    let Some(ctx) = ctx() else { return };
    let mut comp = comp(&ctx);
    let p = NoiseParams { size: (1024, 512), ..cases()[0].1.clone() };
    for rotate in [[0.0; 3], [80.0, 30.0, 10.0], [0.0, 180.0, 0.0]] {
        let s = SphereParams { rotate, ..ball() };
        let img = wrap(&ctx, &mut comp, NodeKind::Noise(p.clone()), s.clone());
        let mut seen = 0;
        for y in (20..236).step_by(9) {
            for x in (150..362).step_by(7) {
                let px = [x as f32 + 0.5, y as f32 + 0.5];
                let got = img[(y * W + x) as usize];
                match s.lookup(px, [1.0, 1.0]) {
                    Some(q) => {
                        if got[3] < 0.999 {
                            continue;
                        }
                        let want = cpu(&p, q[0], q[1]);
                        // The half-pixel clamp at the picture's edges.
                        assert!((got[0] - want).abs() < 0.03, "{rotate:?} {px:?}: {} vs {want}", got[0]);
                        seen += 1;
                    }
                    None => assert!(got[3] <= 1.0),
                }
            }
        }
        assert!(seen > 200, "{seen}");
        assert_eq!(img[0], [0.0; 4], "off the disc is clear");
    }
}

/// A Planet unwrapped and wrapped back on is the Planet.
#[test]
fn a_planet_round_trips() {
    let Some(ctx) = ctx() else { return };
    let mut comp = comp(&ctx);
    let pl = PlanetParams {
        size: (W, H),
        center: [256.0, 128.0],
        radius: 110.0,
        rotate: [0.0; 3],
        spin: 0.0,
        light: 1.0,
        ..Default::default()
    };
    let mut g = Graph::default();
    g.nodes.insert(7, NodeKind::Planet(PlanetParams { rotate: [25.0, 0.0, 0.0], ..pl.clone() }));
    g.formats.insert(7, (W, H));
    g.view = Some(7);
    let want = render_wh(&ctx, &mut comp, &g, W, H);
    // The Planet's own axes are a quarter turn from the picture's middle.
    let map = PlanetParams { mode: PlanetMode::Latlong, rotate: [0.0, -90.0, 0.0], size: (1024, 512), ..pl };
    let s = SphereParams { rotate: [25.0, 0.0, 0.0], limb: 0.6, light: 1.0, ..ball() };
    let got = wrap(&ctx, &mut comp, NodeKind::Planet(map), s);
    save(&want, "planet-a");
    save(&got, "planet-b");
    let mut worst = 0.0f32;
    for y in (40..216).step_by(5) {
        for x in (180..332).step_by(5) {
            let i = (y * W + x) as usize;
            if (x as f32 - 256.0).hypot(y as f32 - 128.0) < 100.0 {
                worst = (0..3).map(|c| (want[i][c] - got[i][c]).abs()).fold(worst, f32::max);
            }
        }
    }
    assert!(worst < 0.05, "worst {worst}");
}

/// For the eye: the pole of a banded, lit, warped ball, supersampled.
#[test]
fn a_lit_ball() {
    let Some(ctx) = ctx() else { return };
    let mut comp = comp(&ctx);
    for (i, rotate) in [[20.0, 0.0, 0.0], [90.0, 0.0, 0.0], [0.0, 180.0, 0.0]].into_iter().enumerate() {
        let s = SphereParams { rotate, samples: 4, light: 1.0, light_az: -30.0, ..ball() };
        let img = wrap(&ctx, &mut comp, NodeKind::Noise(cases()[4].1.clone()), s);
        save(&img, &format!("ball-{i}"));
    }
}
