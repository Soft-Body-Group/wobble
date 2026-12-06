//! The Particles node on real pixels: its compute simulation stepped,
//! drawn, sampled in the fused pass and read back. A frame must not care
//! how it was reached (played, jumped to, scrubbed back over a
//! checkpoint), a look edit must not re-simulate, nothing may touch the
//! topology hash, and the corona preset's light must hug the limb.
//! Self-skips without a GPU (CI).
//!
//! `PARTICLES_DUMP=<dir> cargo test --release -p engine --test particles look -- --ignored`
//! renders every preset for a look.

use engine::color::Colorspace;
use engine::compositor::Compositor;
use engine::graph::{Graph, NodeKind, PNode, ParticlesParams};
use engine::nodes::particles::{
    EmitParams, EmitShape, FieldForce, Force, ForceKind, Gravity, Kill, KillShape, ParticleGraph, RenderBlend, RenderMode, RenderParams, PRESETS,
};
use engine::timing::GpuTimer;
use half::f16;

fn ctx() -> Option<engine::GpuContext> {
    match engine::GpuContext::new() {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("SKIP particles test: no adapter ({e})");
            None
        }
    }
}

fn frame(ctx: &engine::GpuContext, comp: &mut Compositor, graph: &Graph, w: u32, h: u32) -> Vec<[f32; 4]> {
    comp.ensure_output(w, h);
    assert!(comp.set_graph(graph), "fused shader failed to compile");
    let timer = GpuTimer::new(ctx);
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
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: Some(h) },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    ctx.queue.submit([encoder.finish()]);
    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
    let data = slice.get_mapped_range().expect("a mapped buffer");
    let mut out = Vec::new();
    for y in 0..h as usize {
        let row: &[f16] = bytemuck::cast_slice(&data[y * padded as usize..][..(w * 8) as usize]);
        for x in 0..w as usize {
            out.push([0, 1, 2, 3].map(|c| row[x * 4 + c].to_f32()));
        }
    }
    drop(data);
    staging.unmap();
    out
}

fn dump(name: &str, px: &[[f32; 4]], w: u32, h: u32) {
    let Ok(dir) = std::env::var("PARTICLES_DUMP") else { return };
    let rgb: Vec<u8> = px
        .iter()
        .flat_map(|p| {
            let m = p[0].max(p[1]).max(p[2]);
            let spill = (m - 1.0).max(0.0) * 0.06;
            (0..3).map(move |k| {
                let x = p[k] + spill;
                ((1.0 - (-x * 1.4).exp()).clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8
            })
        })
        .collect();
    let f = std::fs::File::create(std::path::Path::new(&dir).join(format!("{name}.png"))).unwrap();
    let mut e = png::Encoder::new(std::io::BufWriter::new(f), w, h);
    e.set_color(png::ColorType::Rgb);
    e.write_header().unwrap().write_image_data(&rgb).unwrap();
}

fn alone(p: ParticlesParams, w: u32, h: u32) -> Graph {
    let mut g = Graph::default();
    g.working = Colorspace::LINEAR_REC709;
    g.nodes.insert(1, NodeKind::Particles(ParticlesParams { size: (w, h), ..p }));
    g.formats.insert(1, (w, h));
    g.view = Some(1);
    g
}

fn at(mut g: Graph, t: f32) -> Graph {
    if let Some(NodeKind::Particles(p)) = g.nodes.get_mut(&1) {
        p.time = t;
    }
    g
}

/// The fountain preset scaled into a small canvas.
fn fountain(w: u32, h: u32) -> ParticlesParams {
    let mut graph = (PRESETS[0].build)();
    for n in graph.nodes.values_mut() {
        if let PNode::Emit(e) = n {
            e.center = [w as f32 * 0.5, h as f32 * 0.8];
            e.rate = 400.0;
            e.speed = 4.0;
        }
    }
    // Start at 0 so frame numbers are step counts.
    ParticlesParams { graph, start: 0.0, ..Default::default() }
}

fn total(px: &[[f32; 4]]) -> f32 {
    px.iter().map(|q| q[0] + q[1] + q[2]).sum()
}

const W: u32 = 192;
const H: u32 = 192;

#[test]
fn a_fountain_sprays_up_and_is_finite() {
    let Some(ctx) = ctx() else { return };
    let mut c = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    let g = alone(fountain(W, H), W, H);
    // Before the first step: nothing.
    let px = frame(&ctx, &mut c, &at(g.clone(), 0.0), W, H);
    assert_eq!(total(&px), 0.0, "the sim starts empty");
    let px = frame(&ctx, &mut c, &at(g, 12.0), W, H);
    dump("fountain12", &px, W, H);
    assert!(px.iter().all(|q| q.iter().all(|v| v.is_finite() && *v >= 0.0)));
    let (mut above, mut below) = (0.0, 0.0);
    for (i, q) in px.iter().enumerate() {
        let y = (i as u32 / W) as f32;
        let l = q[0] + q[1] + q[2];
        if y < H as f32 * 0.78 { above += l } else if y > H as f32 * 0.82 { below += l }
    }
    assert!(above > 1.0, "the spray drew: {above}");
    assert!(below < above * 0.1, "launched upwards: {below} vs {above}");
    // Coverage by default (alpha 1): lit pixels carry alpha, dark ones none.
    assert!(px.iter().filter(|q| q[0] + q[1] + q[2] == 0.0).all(|q| q[3] == 0.0));
    assert!(px.iter().any(|q| q[3] > 0.0), "the light is its own matte");
}

#[test]
fn a_frame_does_not_care_how_it_was_reached() {
    let Some(ctx) = ctx() else { return };
    let g = alone(fountain(W, H), W, H);
    // Played: every frame in order.
    let mut played = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    let mut last = Vec::new();
    for t in 0..=40 {
        last = frame(&ctx, &mut played, &at(g.clone(), t as f32), W, H);
    }
    let (_, steps, cks) = played.particle_layer_state(1).unwrap();
    assert_eq!(steps, 1, "playing forward is one step a frame");
    assert_eq!(cks, vec![8, 16, 24, 32, 40], "checkpoints every 8 frames");
    // Jumped to cold.
    let mut jumped = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    let cold = frame(&ctx, &mut jumped, &at(g.clone(), 40.0), W, H);
    assert_eq!(cold, last, "a jump lands on the played frame");
    // Scrubbed back over a checkpoint, then forward again.
    let back = frame(&ctx, &mut played, &at(g.clone(), 37.0), W, H);
    let (_, steps, _) = played.particle_layer_state(1).unwrap();
    assert_eq!(steps, 5, "37 is restored from 32, not re-run from the top");
    let again = frame(&ctx, &mut played, &at(g.clone(), 40.0), W, H);
    assert_eq!(again, last, "and forward again lands on the same frame");
    assert_ne!(back, last);
    // A still frame re-shown does nothing.
    frame(&ctx, &mut played, &at(g.clone(), 40.0), W, H);
    assert_eq!(played.particle_layer_state(1).unwrap().0, false);
}

#[test]
fn a_look_edit_redraws_without_simulating_and_nothing_recompiles() {
    let Some(ctx) = ctx() else { return };
    let mut c = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    let g = at(alone(fountain(W, H), W, H), 30.0);
    let a = frame(&ctx, &mut c, &g, W, H);
    let mut g2 = g.clone();
    if let Some(NodeKind::Particles(p)) = g2.nodes.get_mut(&1) {
        for n in p.graph.nodes.values_mut() {
            if let PNode::Render(r) = n {
                r.color = [0.0, 1.0, 0.0];
                r.color_end = [0.0, 1.0, 0.0];
            }
        }
    }
    let b = frame(&ctx, &mut c, &g2, W, H);
    assert_eq!(c.particle_layer_state(1).unwrap().1, 0, "a colour drag is not a re-simulation");
    assert!(total(&b) > 0.0 && b != a);
    assert!(b.iter().all(|q| q[0] == 0.0 && q[2] == 0.0), "green now");
    // A force edit re-simulates; neither changes the topology.
    let mut g3 = g2.clone();
    if let Some(NodeKind::Particles(p)) = g3.nodes.get_mut(&1) {
        for n in p.graph.nodes.values_mut() {
            if let PNode::Force(f) = n {
                if let Some(s) = f.strength_mut() {
                    *s *= 2.0;
                }
            }
        }
    }
    frame(&ctx, &mut c, &g3, W, H);
    assert_eq!(c.particle_layer_state(1).unwrap().1, 30);
    assert_eq!(g.topology_hash(), g3.topology_hash());
}

/// A comp that starts at 1001 with the sim starting at 1 is a thousand
/// steps on the first frame. That must be a handful of passes (Metal
/// refuses a 4097th outstanding command buffer), a bounded number of
/// checkpoints, and the same pixels as playing there.
#[test]
fn a_long_catch_up_is_a_few_passes_and_lands_on_the_same_frame() {
    let Some(ctx) = ctx() else { return };
    let g = alone(fountain(W, H), W, H);
    let mut jumped = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    let cold = frame(&ctx, &mut jumped, &at(g.clone(), 1000.0), W, H);
    let (_, steps, cks) = jumped.particle_layer_state(1).unwrap();
    assert_eq!(steps, 1000);
    assert!(cks.len() <= 33, "a long catch-up checkpoints coarsely: {}", cks.len());
    assert!(cks.iter().all(|k| k % 8 == 0));
    let mut played = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    let mut last = Vec::new();
    for t in (0..=1000).step_by(7).chain([1000]) {
        last = frame(&ctx, &mut played, &at(g.clone(), t as f32), W, H);
    }
    assert_eq!(cold, last);
}

/// The corona preset scaled into a 320 canvas: (params, centre, radius).
fn small_corona(sphere: f32, occlude: bool) -> (ParticlesParams, [f32; 2], f32) {
    let (cx, cy, r) = (160.0f32, 160.0f32, 80.0f32);
    let mut graph = (PRESETS[3].build)();
    let k = r / 300.0;
    let scale = |p: [f32; 2]| [cx + (p[0] - 960.0) * k, cy + (p[1] - 540.0) * k];
    for n in graph.nodes.values_mut() {
        match n {
            PNode::Emit(e) => {
                e.center = scale(e.center);
                e.size = [e.size[0] * k, e.size[1] * k];
                e.rate *= 0.3;
            }
            PNode::Force(Force::FieldLines(f)) => {
                f.center = scale(f.center);
                f.radius *= k;
                f.strength *= k;
                f.sphere = sphere;
            }
            PNode::Force(Force::Turbulence(f)) => f.scale *= k,
            PNode::Render(rn) => {
                rn.occlude = occlude;
                rn.disc_center = [cx, cy];
                rn.disc_radius = r;
            }
            _ => {}
        }
    }
    (ParticlesParams { graph, preroll: 60.0, ..Default::default() }, [cx, cy], r)
}

/// Light summed where the distance from `c` is in `lo..hi` radii.
fn ring(px: &[[f32; 4]], w: u32, c: [f32; 2], r: f32, lo: f32, hi: f32) -> f32 {
    let mut s = 0.0;
    for (i, q) in px.iter().enumerate() {
        let (x, y) = ((i as u32 % w) as f32 + 0.5, (i as u32 / w) as f32 + 0.5);
        let d = ((x - c[0]).powi(2) + (y - c[1]).powi(2)).sqrt() / r;
        if d >= lo && d < hi {
            s += q[0] + q[1] + q[2];
        }
    }
    s
}

#[test]
fn the_corona_hugs_the_limb() {
    let Some(ctx) = ctx() else { return };
    let (w, h) = (320u32, 320u32);
    // Flat: every pole on the ring.
    let (p, c, r) = small_corona(0.0, false);
    let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    let px = frame(&ctx, &mut comp, &at(alone(p, w, h), 1.0), w, h);
    dump("corona_small", &px, w, h);
    let near = ring(&px, w, c, r, 0.97, 1.5);
    let inside = ring(&px, w, c, r, 0.0, 0.9);
    assert!(near > 1.0, "the loops drew: {near}");
    assert!(inside < near * 0.05, "limb loops leave on the outward side: {inside} vs {near}");
}

#[test]
fn on_a_sphere_loops_cross_the_face_and_the_disc_hides_the_far_side() {
    let Some(ctx) = ctx() else { return };
    let (w, h) = (320u32, 320u32);
    let face = |occlude: bool| {
        let (p, c, r) = small_corona(1.0, occlude);
        let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
        let px = frame(&ctx, &mut comp, &at(alone(p, w, h), 1.0), w, h);
        dump(if occlude { "corona_sphere" } else { "corona_sphere_through" }, &px, w, h);
        assert!(px.iter().all(|q| q.iter().all(|v| v.is_finite() && *v >= 0.0)));
        // Outside: from ONE PIXEL past the limb. The disc hides per pixel,
        // so nothing outside it may go missing — culling whole streaks
        // whose centre was behind the disc notched the limb.
        (ring(&px, w, c, r, 0.0, 0.9), ring(&px, w, c, r, 1.0 + 1.0 / r, 3.0))
    };
    let (through, out_a) = face(false);
    let (hidden, out_b) = face(true);
    assert!(hidden > 1.0, "loops in front show across the face: {hidden}");
    assert!(hidden < through * 0.8, "the far side is hidden: {hidden} vs {through}");
    // Clear of the disc nothing is hidden.
    assert!((out_a - out_b).abs() <= out_a * 1e-3, "{out_a} vs {out_b}");
}

/// A chain of particle nodes, each into the next's socket 0.
fn chain(nodes: Vec<PNode>) -> ParticleGraph {
    let mut g = ParticleGraph { next_id: 1, ..Default::default() };
    for (i, n) in nodes.into_iter().enumerate() {
        let id = g.next_id;
        g.next_id += 1;
        g.nodes.insert(id, n);
        g.layout.insert(id, [0.0, i as f32 * 110.0]);
        if id > 1 {
            g.edges.insert((id, 0), id - 1);
        }
    }
    g
}

fn chained(nodes: Vec<PNode>) -> ParticlesParams {
    ParticlesParams { graph: chain(nodes), start: 0.0, ..Default::default() }
}

/// A still ring of particles; an Attractor at its centre pulls them in,
/// where a Kill swallows them, so the ring empties.
#[test]
fn an_attractor_pulls_a_ring_in() {
    let Some(ctx) = ctx() else { return };
    let c = [W as f32 * 0.5, H as f32 * 0.5];
    let r = 70.0;
    let run = |attract: bool| {
        let mut nodes = vec![PNode::Emit(EmitParams {
            shape: EmitShape::Ring,
            center: c,
            size: [r, r],
            rate: 200.0,
            life: 300.0,
            life_var: 0.0,
            speed: 0.0,
            speed_var: 0.0,
            ..Default::default()
        })];
        if attract {
            let mut a = Force::of(ForceKind::Attractor);
            *a.center_mut().unwrap() = c;
            nodes.push(PNode::Force(a));
        }
        nodes.push(PNode::Force(Force::Kill(Kill { center: c, radius: 8.0, ..Default::default() })));
        nodes.push(PNode::Render(RenderParams::default()));
        let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
        let px = frame(&ctx, &mut comp, &at(alone(chained(nodes), W, H), 60.0), W, H);
        dump(if attract { "attractor" } else { "attractor_off" }, &px, W, H);
        assert!(px.iter().all(|q| q.iter().all(|v| v.is_finite())));
        ring(&px, W, c, r, 0.85, 1.15)
    };
    let (still, pulled) = (run(false), run(true));
    assert!(still > 1.0, "the ring drew: {still}");
    assert!(pulled < still * 0.4, "the particles fell in: {pulled} vs {still}");
}

/// A jet fired up out of the top of the canvas falls back in under
/// gravity, unless a Frame kill took it as it left.
#[test]
fn a_frame_kill_takes_what_leaves_the_canvas() {
    let Some(ctx) = ctx() else { return };
    let run = |kill: bool, t: f32| {
        let mut nodes = vec![
            PNode::Emit(EmitParams {
                center: [W as f32 * 0.5, H as f32 * 0.5],
                rate: 20.0,
                life: 400.0,
                life_var: 0.0,
                speed: 6.0,
                speed_var: 0.0,
                direction: 90.0,
                spread: 10.0,
                ..Default::default()
            }),
            PNode::Force(Force::Gravity(Gravity { strength: 0.1, ..Default::default() })),
        ];
        if kill {
            nodes.push(PNode::Force(Force::Kill(Kill { shape: KillShape::Frame, ..Default::default() })));
        }
        nodes.push(PNode::Render(RenderParams::default()));
        let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
        total(&frame(&ctx, &mut comp, &at(alone(chained(nodes), W, H), t), W, H))
    };
    // Still inside the canvas: the kill does nothing.
    let (free, killed) = (run(false, 15.0), run(true, 15.0));
    assert!(free > 0.1 && (free - killed).abs() <= free * 1e-3, "{free} vs {killed}");
    // Later the jet has come back down, but only where nothing killed it.
    let (free, killed) = (run(false, 200.0), run(true, 200.0));
    assert!(killed < free * 0.5, "what left stayed gone: {killed} vs {free}");
}

/// A burst: nothing before its frame, all of it on its frame, and a
/// once-burst never refills after its particles die; a repeating one does.
#[test]
fn a_burst_is_born_whole_on_its_frame() {
    let Some(ctx) = ctx() else { return };
    let light = |every: f32, t: f32| {
        let nodes = vec![
            PNode::Emit(EmitParams {
                shape: EmitShape::Disc,
                center: [W as f32 * 0.5, H as f32 * 0.5],
                size: [40.0, 40.0],
                rate: 5000.0,
                burst: 300.0,
                burst_at: 10.0,
                burst_every: every,
                life: 20.0,
                life_var: 0.0,
                speed: 0.5,
                ..Default::default()
            }),
            // One colour for life, so the light only counts particles.
            PNode::Render(RenderParams { fade_in: 0.0, fade_out: 0.0, color_end: [1.0, 0.8, 0.5], ..Default::default() }),
        ];
        let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
        total(&frame(&ctx, &mut comp, &at(alone(chained(nodes), W, H), t), W, H))
    };
    assert_eq!(light(0.0, 9.0), 0.0, "nothing before the burst");
    let on = light(0.0, 10.0);
    assert!(on > 1.0, "the burst drew on its frame: {on}");
    assert!((light(0.0, 15.0) - on).abs() < on * 0.05, "rate is ignored: no more are born");
    assert_eq!(light(0.0, 40.0), 0.0, "a once-burst never refills");
    assert_eq!(light(0.0, 80.0), 0.0);
    // Every 15 frames: bursts at 10, 25, 40…, so frame 40 is lit.
    assert!(light(15.0, 40.0) > 1.0);
}

/// The draw reads the over-life controls: a ramp recolours, zero
/// brightness or size draws nothing, double brightness doubles the light.
#[test]
fn the_ramp_and_life_curves_draw() {
    let Some(ctx) = ctx() else { return };
    let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    let mut look = |f: &dyn Fn(&mut RenderParams)| {
        let mut g = at(alone(fountain(W, H), W, H), 20.0);
        if let Some(NodeKind::Particles(p)) = g.nodes.get_mut(&1) {
            for n in p.graph.nodes.values_mut() {
                if let PNode::Render(r) = n {
                    f(r);
                }
            }
        }
        frame(&ctx, &mut comp, &g, W, H)
    };
    let plain = total(&look(&|_| {}));
    let green = look(&|r| r.ramp = vec![[0.0, 0.0, 1.0, 0.0], [0.5, 0.0, 2.0, 0.0], [1.0, 0.0, 1.0, 0.0]]);
    assert!(total(&green) > 0.0 && green.iter().all(|q| q[0] == 0.0 && q[2] == 0.0), "the ramp recolours");
    assert_eq!(total(&look(&|r| r.bright_life = [0.0; 4])), 0.0);
    assert_eq!(total(&look(&|r| r.size_life = [0.0; 4])), 0.0);
    let twice = total(&look(&|r| r.bright_life = [2.0; 4]));
    assert!((twice / plain - 2.0).abs() < 0.02, "{twice} vs {plain}");
    assert_eq!(comp.particle_layer_state(1).unwrap().1, 0, "a look edit, not a re-simulation");
}

/// Dots drawn over: solid coverage that never passes 1 and colour that
/// never passes the particle's own, however many overlap; added up, the
/// same particles burn past it.
#[test]
fn sprites_drawn_over_are_solid_and_never_add_up() {
    let Some(ctx) = ctx() else { return };
    let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    let mut look = |blend: RenderBlend| {
        let mut g = at(alone(fountain(W, H), W, H), 30.0);
        if let Some(NodeKind::Particles(p)) = g.nodes.get_mut(&1) {
            for n in p.graph.nodes.values_mut() {
                if let PNode::Render(r) = n {
                    *r = RenderParams {
                        mode: RenderMode::Sprite,
                        blend,
                        width: 6.0,
                        color: [1.0, 0.5, 0.25],
                        color_end: [1.0, 0.5, 0.25],
                        fade_in: 0.0,
                        fade_out: 0.0,
                        brightness: if blend == RenderBlend::Add { 40.0 } else { 1.0 },
                        ..Default::default()
                    };
                }
            }
        }
        frame(&ctx, &mut comp, &g, W, H)
    };
    let over = look(RenderBlend::Over);
    dump("sprites_over", &over, W, H);
    assert!(total(&over) > 1.0, "the dots drew");
    assert!(over.iter().all(|q| q[3] <= 1.0 + 1e-3 && q[0] <= 1.0 + 2e-3 && q[1] <= 0.5 + 2e-3), "over never adds up");
    assert!(over.iter().any(|q| q[3] > 0.99), "a dot is solid in its middle");
    let add = look(RenderBlend::Add);
    assert!(add.iter().any(|q| q[0] > 1.5), "the same dots added up burn past their colour");
}

/// A bounded catch-up (the interactive viewer's): a few steps an encode,
/// the last finished picture held meanwhile with the progress reported,
/// checkpoints laid as it goes, and the same pixels as a full catch-up
/// once it lands. An edit mid-way starts it again.
#[test]
fn a_bounded_catch_up_holds_the_picture_and_lands_on_the_same_frame() {
    let Some(ctx) = ctx() else { return };
    let g = alone(fountain(W, H), W, H);
    let mut full = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    let want = frame(&ctx, &mut full, &at(g.clone(), 200.0), W, H);
    let early = frame(&ctx, &mut full, &at(g.clone(), 10.0), W, H);

    let mut c = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    let first = frame(&ctx, &mut c, &at(g.clone(), 10.0), W, H);
    assert_eq!(first, early);
    // A budget far under one step: one step an encode.
    c.set_particle_budget(Some(1e-6));
    let held = frame(&ctx, &mut c, &at(g.clone(), 200.0), W, H);
    assert_eq!(held, early, "the finished picture stays up");
    assert_eq!(c.particles_pending(), Some((1, 190)));
    let mut n = 1;
    while c.particles_pending().is_some() {
        let px = frame(&ctx, &mut c, &at(g.clone(), 200.0), W, H);
        n += 1;
        if c.particles_pending().is_some() {
            assert_eq!(px, early, "still the old picture at {n}");
        } else {
            assert_eq!(px, want, "landed on the same frame");
        }
        assert!(n < 400, "never landed");
    }
    assert_eq!(n, 190, "one step an encode");
    let (_, _, cks) = c.particle_layer_state(1).unwrap();
    assert!(cks.contains(&192) || cks.contains(&128), "partial runs lay checkpoints: {cks:?}");
    // An edit mid-way restarts the catch-up from the origin.
    let mut g2 = g.clone();
    if let Some(NodeKind::Particles(p)) = g2.nodes.get_mut(&1) {
        for n in p.graph.nodes.values_mut() {
            if let PNode::Emit(e) = n {
                e.speed += 1.0;
            }
        }
    }
    frame(&ctx, &mut c, &at(g2.clone(), 200.0), W, H);
    assert_eq!(c.particles_pending(), Some((1, 200)));
    // Without a budget it runs to the frame in one encode.
    c.set_particle_budget(None);
    frame(&ctx, &mut c, &at(g2, 200.0), W, H);
    assert_eq!(c.particles_pending(), None);
}

/// A Slider keyed over time drives Gravity per frame from the sampled
/// table: no pull until frame 30, then a strong one. Up to 30 the picture
/// is the gravity-free one; after it differs; and a jump still lands on
/// the played frame.
#[test]
fn an_animated_slider_drives_a_force_per_frame() {
    let Some(ctx) = ctx() else { return };
    let params = |samples: Option<Vec<f32>>| {
        let mut p = fountain(W, H);
        // The fountain's gravity (node 2) on a slider; drag (3) left alone.
        if let Some(n) = p.graph.nodes.get_mut(&2) {
            n.expose("strength");
        }
        let s = p.graph.next_id;
        p.graph.next_id += 1;
        p.graph.nodes.insert(s, PNode::Slider { name: "g".into(), value: 0.0 });
        p.graph.edges.insert((2, 1), s);
        if let Some(v) = samples {
            p.samples.insert("g".into(), v);
        }
        p
    };
    let keyed: Vec<f32> = (0..=80).map(|f| if f < 30 { 0.0 } else { 0.6 }).collect();
    let still = alone(params(None), W, H);
    let moving = alone(params(Some(keyed)), W, H);
    let mut a = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    let mut b = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    // Frame f is stepped with sample f - origin: 29 is the last without.
    let s29 = frame(&ctx, &mut a, &at(still.clone(), 29.0), W, H);
    let m29 = frame(&ctx, &mut b, &at(moving.clone(), 29.0), W, H);
    assert!(s29 == m29, "no pull before frame 30");
    let s60 = frame(&ctx, &mut a, &at(still, 60.0), W, H);
    let mut played = Vec::new();
    for t in 30..=60 {
        played = frame(&ctx, &mut b, &at(moving.clone(), t as f32), W, H);
    }
    assert!(s60 != played, "pulled after frame 30");
    let mut cold = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    assert!(frame(&ctx, &mut cold, &at(moving, 60.0), W, H) == played, "a jump lands on the played frame");
}

/// A Particles node with a Blank of `color` on image input `k` (through a
/// Blur when `staged`).
fn with_input(p: ParticlesParams, k: usize, color: [f32; 4], staged: bool) -> Graph {
    let mut g = alone(p, W, H);
    g.nodes.insert(2, NodeKind::Blank(engine::graph::BlankParams { size: (W, H), color, ..Default::default() }));
    g.formats.insert(2, (W, H));
    if staged {
        g.nodes.insert(3, NodeKind::Blur(engine::nodes::blur::BlurParams { size: 4.0, ..Default::default() }));
        g.formats.insert(3, (W, H));
        g.edges.insert((3, 0), 2);
        g.edges.insert((1, k), 3);
    } else {
        g.edges.insert((1, k), 2);
    }
    g
}

/// An Image Field reads its input as a velocity: a still disc of
/// particles drifts right on (r, g) = (2, 0). Read as a potential, a
/// flat picture has no curl, so nothing moves.
#[test]
fn an_image_field_moves_particles_by_its_input() {
    let Some(ctx) = ctx() else { return };
    let c = [W as f32 * 0.3, H as f32 * 0.5];
    let parts = |mode: Option<engine::nodes::particles::FieldMode>| {
        let mut nodes = vec![PNode::Emit(EmitParams {
            shape: EmitShape::Disc,
            center: c,
            size: [10.0, 10.0],
            rate: 100.0,
            life: 200.0,
            life_var: 0.0,
            speed: 0.0,
            speed_var: 0.0,
            ..Default::default()
        })];
        if let Some(mode) = mode {
            nodes.push(PNode::Force(Force::Field(FieldForce { input: 1, mode, ..Default::default() })));
        }
        nodes.push(PNode::Render(RenderParams::default()));
        chained(nodes)
    };
    let centroid = |px: &[[f32; 4]]| {
        let (mut sx, mut s) = (0.0, 0.0);
        for (i, q) in px.iter().enumerate() {
            let l = q[0] + q[1] + q[2];
            sx += (i as u32 % W) as f32 * l;
            s += l;
        }
        (sx / s.max(1e-9), s)
    };
    let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    let still = frame(&ctx, &mut comp, &at(with_input(parts(None), 1, [2.0, 0.0, 0.0, 1.0], false), 20.0), W, H);
    let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    let pushed = frame(
        &ctx,
        &mut comp,
        &at(with_input(parts(Some(engine::nodes::particles::FieldMode::Velocity)), 1, [2.0, 0.0, 0.0, 1.0], false), 20.0),
        W,
        H,
    );
    let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    let flat = frame(
        &ctx,
        &mut comp,
        &at(with_input(parts(Some(engine::nodes::particles::FieldMode::Potential)), 1, [2.0, 0.0, 0.0, 1.0], false), 20.0),
        W,
        H,
    );
    let (x0, l0) = centroid(&still);
    let (x1, _) = centroid(&pushed);
    assert!(l0 > 1.0);
    assert!(x1 > x0 + 10.0, "drifted right: {x0} -> {x1}");
    assert!((centroid(&flat).0 - x0).abs() < 1.0, "a flat potential has no curl");
}

/// An emitter from an image is born where the picture is bright: none on
/// black, everywhere on white, and none through a filter stage (an input
/// must be a fused subtree; the stage reads black).
#[test]
fn an_emitter_from_an_image_is_born_where_it_is_bright() {
    let Some(ctx) = ctx() else { return };
    let parts = || {
        chained(vec![
            PNode::Emit(EmitParams { shape: EmitShape::FromImage, input: 0, rate: 300.0, life: 50.0, speed: 0.0, ..Default::default() }),
            PNode::Render(RenderParams::default()),
        ])
    };
    let light = |color: [f32; 4], staged: bool| {
        let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
        let px = frame(&ctx, &mut comp, &at(with_input(parts(), 0, color, staged), 10.0), W, H);
        total(&px)
    };
    assert_eq!(light([0.0, 0.0, 0.0, 1.0], false), 0.0, "nothing bright, no births");
    assert!(light([1.0, 1.0, 1.0, 1.0], false) > 1.0, "white: born everywhere");
    assert_eq!(light([1.0, 1.0, 1.0, 1.0], true), 0.0, "a stage upstream reads black");
}

/// A Render's colour from an input multiplies by the picture there, and
/// editing that input (its authored key) only redraws.
#[test]
fn a_render_takes_its_colour_from_an_input() {
    let Some(ctx) = ctx() else { return };
    let mut p = fountain(W, H);
    for n in p.graph.nodes.values_mut() {
        if let PNode::Render(r) = n {
            r.color_from = Some(2);
        }
    }
    let mut comp = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
    let px = frame(&ctx, &mut comp, &at(with_input(p.clone(), 2, [0.0, 1.0, 0.0, 1.0], false), 20.0), W, H);
    assert!(total(&px) > 0.0);
    assert!(px.iter().all(|q| q[0] == 0.0 && q[2] == 0.0), "only green survives");
    let mut p2 = p.clone();
    p2.input_key = 7;
    frame(&ctx, &mut comp, &at(with_input(p2, 2, [0.0, 1.0, 0.0, 1.0], false), 20.0), W, H);
    assert_eq!(comp.particle_layer_state(1).unwrap().1, 0, "a colour input's key redraws, never re-simulates");
}

/// Every preset at frame 90 of a 1920x1080 canvas, for a look.
#[test]
#[ignore]
fn look() {
    let Some(ctx) = ctx() else { return };
    let (w, h) = (1920u32, 1080u32);
    for pre in PRESETS {
        let mut c = Compositor::new(ctx.device.clone(), ctx.queue.clone(), 1);
        let p = ParticlesParams { graph: (pre.build)(), preroll: 120.0, ..Default::default() };
        let g = alone(p, w, h);
        let t = std::time::Instant::now();
        let px = frame(&ctx, &mut c, &at(g, 90.0), w, h);
        eprintln!("{}: {:?}", pre.name, t.elapsed());
        dump(&pre.name.replace(' ', "_"), &px, w, h);
    }
}
