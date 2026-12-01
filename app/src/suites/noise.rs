//! `--test-noise`: the suite's driver, moved out of main.rs unchanged.
//! What it covers: docs/claude/testing.md.
use crate::*;

impl Gfx {
    /// --test-noise driver: the whole authoring loop for a noise field —
    /// dive into a Noise node, build a graph inside it, step back out, and
    /// check that what was authored is what renders. The conversions have
    /// their own unit tests; this is the machinery around them.
    pub(crate) fn drive_test_noise(&mut self) {
        let Some((stage, mut frames, nid)) = self.test.noise else { return };
        frames += 1;
        if frames > 900 {
            println!("NOISE TEST FAIL: timeout at stage {stage}");
            std::process::exit(1);
        }
        let mut next = stage;
        match stage {
            0 if self.playback.is_some() && self.displayed_total >= 3 => {
                let id = self
                    .egraph
                    .add(NodeKind::Noise(Default::default()), egui::Pos2::new(320.0, 40.0));
                self.selected = vec![id];
                if let Err(e) = self.dive_into(id) {
                    println!("NOISE TEST FAIL: could not open the node: {e}");
                    std::process::exit(1);
                }
                self.test.noise = Some((1, 0, id));
                return;
            }
            // Inside: build a field whose fBm scale is driven by a Coord,
            // which is the paradigm in its smallest honest form.
            1 if frames > 2 => {
                if self.dive.last().map(|d| d.kind) != Some(DiveKind::Noise) {
                    println!("NOISE TEST FAIL: the dive did not open a field graph");
                    std::process::exit(1);
                }
                use engine::field::{CoordKind, FieldNode};
                let c = self.egraph.add(
                    NodeKind::Field(FieldNode::Coord { kind: CoordKind::X, scale: 1.0 }),
                    egui::Pos2::new(0.0, 0.0),
                );
                let r = self.egraph.add(
                    NodeKind::Field(FieldNode::Remap {
                        in_lo: 0.0,
                        in_hi: 1.0,
                        out_lo: 0.4,
                        out_hi: 0.03,
                        clamp: true,
                    }),
                    egui::Pos2::new(0.0, 120.0),
                );
                let f = self.egraph.add(
                    NodeKind::Field(FieldNode::default()),
                    egui::Pos2::new(0.0, 240.0),
                );
                self.egraph.edges.push((r, 0, c));
                self.egraph.edges.push((f, 0, r));
                self.egraph.edges.push((f, 1, r));
                // Opening an empty Noise seeds an Output; wire the chain
                // into it, which is the authoring gesture this is here to
                // test.
                let out = self.egraph.nodes.iter().find_map(|(id, n)| {
                    matches!(n.kind, NodeKind::Field(engine::field::FieldNode::Output))
                        .then_some(*id)
                });
                match out {
                    Some(o) => self.egraph.edges.push((o, 0, f)),
                    None => {
                        println!("NOISE TEST FAIL: an empty dive did not seed an Output");
                        std::process::exit(1);
                    }
                }
                next = 2;
            }
            2 if frames > 2 => {
                if let Err(e) = self.dive_out() {
                    println!("NOISE TEST FAIL: could not close the node: {e}");
                    std::process::exit(1);
                }
                next = 3;
            }
            3 if frames > 2 => {
                // What came back out has to be what was built inside.
                let n = match self.egraph.node(nid).map(|e| &e.kind) {
                    Some(NodeKind::Noise(n)) => n.clone(),
                    _ => {
                        println!("NOISE TEST FAIL: the Noise node is gone");
                        std::process::exit(1);
                    }
                };
                if n.graph.nodes.len() != 4 || n.graph.edges.len() != 4 {
                    println!(
                        "NOISE TEST FAIL: the field graph came back as {} nodes / {} edges",
                        n.graph.nodes.len(),
                        n.graph.edges.len()
                    );
                    std::process::exit(1);
                }
                // The Output node is what the graph evaluates to, and it
                // must be the one that survived the round trip.
                let out_id = n.graph.nodes.iter().find_map(|(id, k)| {
                    matches!(k, engine::field::FieldNode::Output).then_some(*id)
                });
                if out_id.is_none() || n.graph.output() != out_id {
                    println!(
                        "NOISE TEST FAIL: the graph does not resolve to its Output ({:?} vs {:?})",
                        n.graph.output(),
                        out_id
                    );
                    std::process::exit(1);
                }
                // And it has to be a real field, not a flat nothing: two
                // probes across it should read differently.
                // Phase 0: this stage is about what was authored, not
                // about it moving.
                let a = engine::field::eval_cpu(&n.graph, [0.1, 0.5], 0.0, 0.0, 1.0);
                let b = engine::field::eval_cpu(&n.graph, [0.9, 0.5], 0.0, 0.0, 1.0);
                if (a - b).abs() < 1e-4 {
                    println!("NOISE TEST FAIL: the authored field is flat ({a:.4})");
                    std::process::exit(1);
                }
                // Back in: bypass the Remap, keep the fBm's controls, add a
                // second Output on the Coord. What was pinned out here has
                // to be pinned again on the way out.
                self.prop.order = vec![nid];
                if let Err(e) = self.dive_into(nid) {
                    println!("NOISE TEST FAIL: could not reopen the node: {e}");
                    std::process::exit(1);
                }
                use engine::field::FieldNode;
                let find = |g: &EditorGraph, want: fn(&FieldNode) -> bool| {
                    g.nodes.iter().find_map(|(id, n)| match &n.kind {
                        NodeKind::Field(f) if want(f) => Some(*id),
                        _ => None,
                    })
                };
                let remap = find(&self.egraph, |f| matches!(f, FieldNode::Remap { .. })).unwrap();
                let fbm = find(&self.egraph, |f| matches!(f, FieldNode::Fbm { .. })).unwrap();
                let coord = find(&self.egraph, |f| matches!(f, FieldNode::Coord { .. })).unwrap();
                self.egraph.node_mut(remap).unwrap().disabled = true;
                self.egraph.node_mut(fbm).unwrap().keep_open = true;
                let key = anim::Channel::Field(5);
                let curve = {
                    let mut c = anim::AnimCurve::default();
                    c.set_key(0, 0.5);
                    c
                };
                self.egraph.node_mut(fbm).unwrap().anim.insert(key, curve);
                let o2 = self.egraph.add(NodeKind::Field(FieldNode::Output), egui::pos2(160.0, 240.0));
                self.egraph.edges.push((o2, 0, coord));
                if let Err(e) = self.dive_out() {
                    println!("NOISE TEST FAIL: could not close the node again: {e}");
                    std::process::exit(1);
                }
                let e = self.egraph.node(nid).unwrap();
                let NodeKind::Noise(n) = &e.kind else { unreachable!() };
                let inner = anim::Channel::Custom(anim::intern(&engine::geo::inner_channel(fbm, 5)));
                if !n.graph.disabled.contains(&remap)
                    || !n.graph.keep_open.contains(&fbm)
                    || n.graph.outputs().last() != Some(&o2)
                    || e.kind.output_count() != 2
                    || !e.anim.contains_key(&inner)
                    || self.prop.order != vec![nid]
                {
                    println!(
                        "NOISE TEST FAIL: stepping out lost something: disabled {:?}, kept {:?}, outputs {:?}, \
                         inner curve {}, pinned {:?}",
                        n.graph.disabled,
                        n.graph.keep_open,
                        n.graph.outputs(),
                        e.anim.contains_key(&inner),
                        self.prop.order
                    );
                    std::process::exit(1);
                }
                // The second output is the ramp, not the noise.
                self.egraph.view = Some(nid);
                self.egraph.view_out = 1;
                let g = self.egraph.to_engine_graph_at(Some(0));
                let shown = g.view.and_then(|v| g.nodes.get(&v)).cloned();
                let at = |x: f32| match &shown {
                    Some(NodeKind::Noise(n)) => engine::field::eval_cpu(&n.graph, [x, 0.5], 0.0, 0.0, 1.0),
                    _ => f32::NAN,
                };
                if !((at(0.25) - 0.25).abs() < 1e-4 && (at(0.75) - 0.75).abs() < 1e-4) {
                    println!("NOISE TEST FAIL: the second output reads {} {}", at(0.25), at(0.75));
                    std::process::exit(1);
                }
                self.egraph.view_out = 0;
                self.playback_dirty = true;
                next = 4;
            }
            4 if frames > 30 => {
                let Some(m) = self.probe_output_mean() else { return };
                if !(0.05..0.95).contains(&m) {
                    println!("NOISE TEST FAIL: the rendered field reads {m:.4}");
                    std::process::exit(1);
                }
                // The other output on screen: a ramp across the width.
                self.egraph.view = Some(nid);
                self.egraph.view_out = 1;
                self.playback_dirty = true;
                next = 5;
            }
            5 if frames > 30 => {
                let Some(m) = self.probe_output_mean() else { return };
                // Its pipeline may still be compiling: wait for the picture
                // rather than count frames that take no time.
                if !(0.47..0.53).contains(&m) {
                    if frames > 800 {
                        println!("NOISE TEST FAIL: the second output renders {m:.4}, wanted a ramp's 0.5");
                        std::process::exit(1);
                    }
                    self.test.noise = Some((stage, frames, nid));
                    return;
                }
                // A Bake off each output: two pictures, so two keys, and the
                // second one's frames are the ramp.
                let bake = |source: usize| NodeKind::GraphBake {
                    source,
                    baked: false,
                    start: None,
                    mask: false,
                    window: None,
                    matte_half: false,
                    single: false,
                };
                let slot = self.next_read_slot;
                self.next_read_slot += 2;
                let b0 = self.egraph.add(bake(slot), egui::pos2(320.0, 160.0));
                let b1 = self.egraph.add(bake(slot + 1), egui::pos2(480.0, 160.0));
                self.egraph.connect_out(b0, 0, nid, 0);
                self.egraph.connect_out(b1, 0, nid, 1);
                let (k0, k1) = (self.subtree_bake_key(b0), self.subtree_bake_key(b1));
                if k0.is_none() || k0 == k1 {
                    println!("NOISE TEST FAIL: bakes of two outputs share a key ({k0:?} {k1:?})");
                    std::process::exit(1);
                }
                self.egraph.view = Some(b1);
                self.egraph.view_out = 0;
                self.playback_dirty = true;
                // Nothing left over from an earlier run.
                if let Some(k) = k1 {
                    let _ = std::fs::remove_dir_all(self.graph_bake_dir(k));
                }
                self.start_graph_bake(b1);
                if let Some(e) = self.load_errors.get(&b1) {
                    println!("NOISE TEST FAIL: the bake did not start: {e}");
                    std::process::exit(1);
                }
                next = 6;
            }
            6 if self.graph_bake.is_some() => frames = 0,
            6 if frames > 30 => {
                let Some(m) = self.probe_output_mean() else { return };
                let up = self.egraph.nodes.iter().find(|(id, n)| {
                    matches!(n.kind, NodeKind::GraphBake { .. }) && self.loaded.contains_key(id)
                });
                if up.is_none() || !(0.47..0.53).contains(&m) {
                    if frames > 800 {
                        println!("NOISE TEST FAIL: the second output's bake plays {m:.4} (loaded: {})", up.is_some());
                        std::process::exit(1);
                    }
                    self.test.noise = Some((stage, frames, nid));
                    return;
                }
                println!(
                    "NOISE TEST PASS: dived in, authored a driven-scale chain into the seeded \
                     Output, bypassed a node, kept one's controls, added a second Output, \
                     stepped out, rendered both and baked the second (ramp mean {m:.3})"
                );
                std::process::exit(0);
            }
            _ => {}
        }
        self.test.noise = Some((next, if next == stage { frames } else { 0 }, nid));
    }
}
