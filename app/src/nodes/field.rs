//! One node of a 2dini field graph.
//! Moved out of `properties_ui` (lib.rs) unchanged.

use crate::*;

/// One node of a 2dini field graph.
pub(crate) fn panel(
    ui: &mut egui::Ui,
    rcx: &mut widgets::RowCtx,
    f: &mut engine::field::FieldNode,
    node: u64,
    wired: [bool; 16],
    spline_sel_node: Option<u64>,
    spline_sel: &std::collections::BTreeSet<usize>,
    // Drawn on the OWNING Noise's panel: this node's id inside it, and its
    // channels are the owner's inner ones.
    inner: Option<u64>,
) -> Option<widgets::HudSlider> {
    // A Cell, so `row` and `pair` can both hand a HUD drag-out back.
    let hud_drag_out: std::cell::Cell<Option<widgets::HudSlider>> = std::cell::Cell::new(None);
    // The points picked in the viewer, for the tension row.
    let roto_picked: Vec<usize> = if spline_sel_node == Some(node) {
        spline_sel.iter().copied().collect()
    } else {
        Vec::new()
    };
    use engine::field::*;
    // A socket that is WIRED overrides its literal, so
    // the number below it is no longer being read. Say
    // so rather than leaving a live-looking control that
    // does nothing — that confusion is the one this
    // paradigm invites.
    let names: Vec<&'static str> =
        f.inputs().iter().map(|i| i.name).collect();
    let driven: Vec<bool> = (0..names.len())
        .map(|i| wired.get(i).copied().unwrap_or(false))
        .collect();
    // Sockets ARE channels here (`Channel::Field(i)`), so
    // a socket row is the standard slider row: key dot,
    // HUD drag-out, patch jack — an fBm's gain animates
    // and cables exactly like a Grade's. A socket wired
    // to another FIELD is different again: that wire
    // overrides the literal per pixel, so the row is
    // greyed and says so rather than sitting there live.
    let chan = |i: usize| match inner {
        Some(id) => anim::Channel::Custom(anim::intern(&engine::geo::inner_channel(id, i))),
        None => anim::Channel::Field(i as u16),
    };
    let row = |ui: &mut egui::Ui,
                   rcx: &mut widgets::RowCtx,
                   label: &str,
                   v: &mut f32,
                   lo: f32,
                   hi: f32,
                   idx: Option<usize>| {
        let on = idx.is_some_and(|i| driven[i]);
        if on {
            ui.horizontal(|ui| {
                ui.add_sized(
                    [76.0, 16.0],
                    egui::Label::new(
                        egui::RichText::new(label)
                            .small()
                            .color(theme::cable()),
                    ),
                );
                ui.add_enabled(false, egui::DragValue::new(v).update_while_editing(false));
                ui.weak("driven by a field");
            });
            return;
        }
        match idx {
            Some(i) => {
                if let Some(h) = widgets::slider(
                    ui,
                    rcx,
                    label,
                    v,
                    lo,
                    hi,
                    &[chan(i)],
                ) {
                    hud_drag_out.set(Some(h));
                }
            }
            // No socket, no channel: a plain number.
            None => {
                ui.horizontal(|ui| {
                    ui.add_sized(
                        [76.0, 16.0],
                        egui::Label::new(egui::RichText::new(label).small()),
                    );
                    ui.add(
                        egui::DragValue::new(v).update_while_editing(false).speed(widgets::rated(ui, (hi - lo) * 0.002)),
                    );
                });
            }
        }
    };
    // An x/y pair (a scale, a size) as ONE split slider row — unless a
    // socket of it is wired, where each half says so on its own row.
    let pair = |ui: &mut egui::Ui,
                rcx: &mut widgets::RowCtx,
                label: &str,
                v: &mut [f32; 2],
                (lo, hi): (f32, f32),
                i: usize,
                floor: f32,
                ratio: bool| {
        if driven[i] || driven[i + 1] {
            let [x, y] = v;
            let base = label.trim_end_matches(" x/y");
            row(ui, rcx, &format!("{base} x"), x, lo, hi, Some(i));
            row(ui, rcx, &format!("{base} y"), y, lo, hi, Some(i + 1));
            return;
        }
        let [x, y] = v;
        let chans = [chan(i), chan(i + 1)];
        if let Some(h) = widgets::pair_row(ui, rcx, label, x, y, (lo, hi), floor, ratio, chans) {
            hud_drag_out.set(Some(h));
        }
    };
    match f {
        FieldNode::Coord { kind, scale } => {
            ui.horizontal(|ui| {
                for k in CoordKind::ALL {
                    ui.selectable_value(kind, k, k.name());
                }
            });
            row(ui, rcx, "scale", scale, 0.001, 2.0, None);
        }
        // The data input: no widget of its own — outside,
        // it is a jack on the Noise node.
        FieldNode::Input { name, value } => {
            ui.horizontal(|ui| {
                ui.add_sized(
                    [76.0, 16.0],
                    egui::Label::new(egui::RichText::new("name").small()),
                );
                ui.text_edit_singleline(name);
            });
            ui.add_enabled(false, egui::DragValue::new(value).update_while_editing(false));
            ui.weak("a jack on the Noise node, driven from the comp's link mode");
        }
        // The slider: its value is channel 0, so it keys
        // like any param, and it wires into any socket.
        // Its NAME is how it appears on the Noise node.
        FieldNode::Const { value, name } => {
            ui.horizontal(|ui| {
                ui.add_sized(
                    [76.0, 16.0],
                    egui::Label::new(egui::RichText::new("name").small()),
                );
                ui.text_edit_singleline(name);
            });
            if let Some(h) = widgets::slider(
                ui,
                rcx,
                "value",
                value,
                -4.0,
                4.0,
                &[chan(0)],
            ) {
                hud_drag_out.set(Some(h));
            }
            ui.weak("wire the output into any socket");
        }
        FieldNode::Fbm {
            mode,
            scale,
            offset,
            lacunarity,
            gain,
            seed,
            octaves,
            speed,
            uniform,
            more,
        } => {
            ui.horizontal(|ui| {
                for m in FieldFbmMode::ALL {
                    ui.selectable_value(mode, m, m.name());
                }
            });
            row(ui, rcx, "scale", uniform, 0.001, 8.0, Some(7));
            pair(ui, rcx, "scale x/y", scale, (0.001, 2.0), 0, 0.0, true);
            row(ui, rcx, "offset x", &mut offset[0], -4.0, 4.0, Some(2));
            row(ui, rcx, "offset y", &mut offset[1], -4.0, 4.0, Some(3));
            row(ui, rcx, "lacunarity", lacunarity, 1.0, 4.0, Some(4));
            row(ui, rcx, "gain", gain, 0.0, 1.0, Some(5));
            row(ui, rcx, "seed", seed, 0.0, 256.0, Some(6));
            row(ui, rcx, "speed x", speed, -4.0, 4.0, None);
            {
                let mut o = *octaves as f32;
                if widgets::plain_slider(
                    ui,
                    "octaves",
                    &mut o,
                    1.0,
                    engine::field::FBM_MAX_OCTAVES as f32,
                    true,
                )
                    .on_hover_text(
                        "not drivable: it is the loop bound, and a \
                         per-pixel octave count costs the worst case \
                         anyway and bands visibly",
                    )
                    .changed()
                {
                    *octaves = o.round() as u32;
                }
            }
            egui::CollapsingHeader::new(egui::RichText::new("more").small())
                .id_salt(("fbm-more", node))
                .default_open(more.on())
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.add_sized([76.0, 16.0], egui::Label::new(egui::RichText::new("basis").small()));
                        for b in [FbmBasis::Perlin, FbmBasis::Simplex] {
                            let n = if b == FbmBasis::Perlin { "perlin" } else { "simplex" };
                            ui.selectable_value(&mut more.basis, b, egui::RichText::new(n).small());
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.add_sized([76.0, 16.0], egui::Label::new(egui::RichText::new("output").small()));
                        for (o, n) in [(FbmOut::Value, "value"), (FbmOut::SlopeX, "slope x"), (FbmOut::SlopeY, "slope y")] {
                            ui.selectable_value(&mut more.out, o, egui::RichText::new(n).small())
                                .on_hover_text("the exact derivative of the value, per field unit");
                        }
                    });
                    row(ui, rcx, "rotate", &mut more.rotate, -180.0, 180.0, Some(10));
                    row(ui, rcx, "erosion", &mut more.erosion, 0.0, 4.0, Some(11));
                    row(ui, rcx, "flow", &mut more.flow, -8.0, 8.0, Some(12));
                    row(ui, rcx, "loop frames", &mut more.loop_len, 0.0, 480.0, None);
                    row(ui, rcx, "tile x", &mut more.tile[0], 0.0, 4.0, None);
                    row(ui, rcx, "tile y", &mut more.tile[1], 0.0, 4.0, None);
                    ui.checkbox(&mut more.fade, egui::RichText::new("fade sub-pixel octaves").small());
                    ui.weak("loop: the evolution repeats every so many frames; tile: repeats every so many units");
                });
        }
        FieldNode::Advect { dir, amount, period } => {
            row(ui, rcx, "flow x", &mut dir[0], -1.0, 1.0, Some(1));
            row(ui, rcx, "flow y", &mut dir[1], -1.0, 1.0, Some(2));
            row(ui, rcx, "amount", amount, 0.0, 1.0, Some(3));
            row(ui, rcx, "period", period, 1.0, 240.0, None);
            ui.weak("carries the source along the flow; two copies half a period apart keep it from smearing");
        }
        FieldNode::Curve { keys } => {
            let mut drop = None;
            for (i, k) in keys.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    ui.add_sized([40.0, 16.0], egui::Label::new(egui::RichText::new(format!("key {}", i + 1)).small()));
                    ui.add(egui::DragValue::new(&mut k[0]).speed(widgets::rated(ui, 0.002)).update_while_editing(false));
                    ui.add(egui::DragValue::new(&mut k[1]).speed(widgets::rated(ui, 0.002)).update_while_editing(false));
                    if ui.small_button("-").on_hover_text("remove this key").clicked() {
                        drop = Some(i);
                    }
                });
            }
            if let Some(i) = drop {
                keys.remove(i);
            }
            if keys.len() < CURVE_KEYS && ui.small_button("+ key").clicked() {
                let last = keys.last().copied().unwrap_or([0.0, 0.0]);
                keys.push([last[0] + 0.25, last[1]]);
            }
            let k = curve_keys(keys);
            let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width().min(200.0), 60.0), egui::Sense::hover());
            let pnt = ui.painter_at(rect);
            pnt.rect_stroke(rect, 2.0, egui::Stroke::new(1.0, theme::cable().gamma_multiply(0.4)), egui::StrokeKind::Inside);
            let (x0, x1) = (k[0][0], k[k.len() - 1][0].max(k[0][0] + 1e-3));
            let ys: Vec<f32> = k.iter().map(|q| q[1]).collect();
            let (y0, y1) = (ys.iter().cloned().fold(f32::MAX, f32::min), ys.iter().cloned().fold(f32::MIN, f32::max));
            let span = (y1 - y0).max(1e-3);
            let pt = |x: f32, y: f32| {
                egui::pos2(
                    rect.left() + (x - x0) / (x1 - x0) * rect.width(),
                    rect.bottom() - (y - y0) / span * (rect.height() - 6.0) - 3.0,
                )
            };
            let line: Vec<egui::Pos2> = (0..=48)
                .map(|i| {
                    let x = x0 + (x1 - x0) * i as f32 / 48.0;
                    pt(x, curve_cpu(&k, x))
                })
                .collect();
            pnt.add(egui::Shape::line(line, egui::Stroke::new(1.5, theme::cable())));
            for q in &k {
                pnt.circle_filled(pt(q[0], q[1]), 2.5, theme::cable());
            }
            ui.weak("input x -> output y, smooth through every key, flat past the ends");
        }
        FieldNode::Gabor { kind, scale, freq, angle, spread, seed, speed } => {
            ui.horizontal(|ui| {
                for k in GaborKind::ALL {
                    ui.selectable_value(kind, k, k.name());
                }
            });
            row(ui, rcx, "scale", scale, 0.005, 1.0, Some(0));
            row(ui, rcx, "frequency", freq, 0.0, 6.0, Some(1));
            row(ui, rcx, "angle", angle, -180.0, 180.0, Some(2));
            row(ui, rcx, "spread", spread, 0.0, 1.0, Some(3));
            row(ui, rcx, "seed", seed, 0.0, 256.0, Some(4));
            row(ui, rcx, "speed x", speed, -4.0, 4.0, None);
            ui.weak("wire a field into angle or frequency to steer the stripes");
        }
        FieldNode::BiasGain { bias, gain } => {
            row(ui, rcx, "bias", bias, 0.0, 1.0, Some(1));
            row(ui, rcx, "gain", gain, 0.0, 1.0, Some(2));
            ui.weak("0.5 is no change; the input is clamped to 0..1");
        }
        FieldNode::Time { kind, fps, length } => {
            ui.horizontal(|ui| {
                for k in TimeKind::ALL {
                    ui.selectable_value(kind, k, k.name());
                }
            });
            match *kind {
                TimeKind::Frame => {}
                TimeKind::Seconds => row(ui, rcx, "fps", fps, 1.0, 120.0, None),
                TimeKind::Loop => row(ui, rcx, "length", length, 1.0, 480.0, None),
            }
            ui.weak("the comp's time, as a number to wire into any socket");
        }
        FieldNode::Voronoi { mode, scale, jitter, seed, speed, more } => {
            egui::ComboBox::from_id_salt(("vor-mode", node)).selected_text(mode.name()).show_ui(ui, |ui| {
                for m in VoronoiMode::ALL {
                    ui.selectable_value(mode, m, m.name());
                }
            });
            ui.horizontal(|ui| {
                ui.add_sized([76.0, 16.0], egui::Label::new(egui::RichText::new("distance").small()));
                egui::ComboBox::from_id_salt(("vor-metric", node)).selected_text(more.metric.name()).show_ui(ui, |ui| {
                    for m in VoronoiMetric::ALL {
                        ui.selectable_value(&mut more.metric, m, m.name());
                    }
                });
            });
            if more.metric == VoronoiMetric::Minkowski {
                row(ui, rcx, "exponent", &mut more.exponent, 0.2, 8.0, None);
            }
            if *mode == VoronoiMode::Smooth {
                row(ui, rcx, "softness", &mut more.smooth, 0.001, 0.5, None);
            }
            pair(ui, rcx, "scale", scale, (0.001, 2.0), 0, 0.0, true);
            row(ui, rcx, "jitter", jitter, 0.0, 1.0, Some(2));
            row(ui, rcx, "seed", seed, 0.0, 256.0, Some(3));
            row(ui, rcx, "speed x", speed, -4.0, 4.0, None);
        }
        FieldNode::Math { op, a, b, k } => {
            egui::ComboBox::from_id_salt(("fld-op", node))
                .selected_text(op.name())
                .show_ui(ui, |ui| {
                    for m in MathOp::ALL {
                        ui.selectable_value(op, m, m.name());
                    }
                });
            row(ui, rcx, "a", a, -4.0, 4.0, Some(0));
            // A unary op never reads b; the smooth ones read k as well.
            if !op.unary() {
                let lab = match op {
                    MathOp::Step | MathOp::Smoothstep => "edge",
                    _ => "b",
                };
                row(ui, rcx, lab, b, -4.0, 4.0, Some(1));
            }
            if op.uses_k() {
                let lab = if *op == MathOp::Smoothstep { "width" } else { "k" };
                row(ui, rcx, lab, k, 0.0, 1.0, Some(2));
            }
        }
        FieldNode::Mix { a, b, t } => {
            row(ui, rcx, "a", a, -4.0, 4.0, Some(0));
            row(ui, rcx, "b", b, -4.0, 4.0, Some(1));
            row(ui, rcx, "t", t, 0.0, 1.0, Some(2));
        }
        FieldNode::Remap { in_lo, in_hi, out_lo, out_hi, clamp } => {
            row(ui, rcx, "in low", in_lo, -4.0, 4.0, None);
            row(ui, rcx, "in high", in_hi, -4.0, 4.0, None);
            row(ui, rcx, "out low", out_lo, -4.0, 4.0, None);
            row(ui, rcx, "out high", out_hi, -4.0, 4.0, None);
            ui.checkbox(clamp, "clamp");
        }
        FieldNode::Warp { mode, amount } => {
            ui.horizontal(|ui| {
                for m in WarpMode::ALL {
                    ui.selectable_value(mode, m, m.name());
                }
            });
            row(ui, rcx, "amount", amount, -2.0, 2.0, Some(WARP_AMOUNT));
            ui.weak(if *mode == WarpMode::Curl {
                "the potential input's curl is the offset, so the \
                 domain swirls rather than pooling"
            } else {
                "the x and y inputs offset the source"
            });
        }
        FieldNode::Xform { mode, center, angle, scale, polar, period } => {
            egui::ComboBox::from_id_salt(("fld-xform", node))
                .selected_text(mode.name())
                .show_ui(ui, |ui| {
                    for m in XformMode::ALL {
                        ui.selectable_value(mode, m, m.name());
                    }
                });
            row(ui, rcx, "centre x", &mut center[0], -1.0, 2.0, Some(1));
            row(ui, rcx, "centre y", &mut center[1], -1.0, 2.0, Some(2));
            match *mode {
                XformMode::Rotate => row(ui, rcx, "angle", angle, -180.0, 180.0, Some(3)),
                XformMode::Scale => {
                    pair(ui, rcx, "scale", scale, (0.01, 8.0), 3, f32::NEG_INFINITY, true);
                }
                XformMode::Polar | XformMode::Cartesian => {
                    row(ui, rcx, "spokes", &mut polar[0], 0.0, 16.0, Some(3));
                    row(ui, rcx, "radius", &mut polar[1], 0.0, 8.0, Some(4));
                }
                XformMode::Tile | XformMode::Mirror => {
                    row(ui, rcx, "period x", &mut period[0], 0.001, 1.0, Some(3));
                    row(ui, rcx, "period y", &mut period[1], 0.001, 1.0, Some(4));
                }
            }
            ui.weak("moves where the field above it is read");
        }
        FieldNode::Seed { shift } => {
            row(ui, rcx, "shift", shift, 0.0, 256.0, Some(1));
            ui.weak("reseeds everything above it");
        }
        FieldNode::Spline { points, mode, feather, offset } => {
            use engine::graph::SplineMode;
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt(("roto-mode", node))
                    .selected_text(mode.name())
                    .show_ui(ui, |ui| {
                        for m in SplineMode::ALL {
                            ui.selectable_value(mode, m, m.name());
                        }
                    });
                ui.weak(format!("{} points", points.len()));
            });
            row(ui, rcx, "offset x", &mut offset[0], -1.0, 1.0, Some(0));
            row(ui, rcx, "offset y", &mut offset[1], -1.0, 1.0, Some(1));
            row(ui, rcx, "feather", feather, 0.0, 4.0, Some(2));
            tension_row(ui, points, *mode, &roto_picked);
            ui.weak(if points.is_empty() {
                "select this node and click in the viewer to draw"
            } else {
                "1 inside, 0 outside · edit points in the viewer"
            });
        }
        FieldNode::Shape { kind, center, size, feather } => {
            ui.horizontal(|ui| {
                for k in ShapeKind::ALL {
                    ui.selectable_value(kind, k, k.name());
                }
            });
            row(ui, rcx, "centre x", &mut center[0], -1.0, 2.0, Some(0));
            row(ui, rcx, "centre y", &mut center[1], -1.0, 2.0, Some(1));
            pair(ui, rcx, "size", size, (0.0, 2.0), 2, 0.0, false);
            row(ui, rcx, "feather", feather, 0.0, 1.0, Some(4));
            ui.weak("1 inside, 0 outside — a mask made here");
        }
        FieldNode::MaskIn => {
            ui.weak(
                "the matte wired into this Noise node, read \
                 per pixel — mix through it and the field \
                 changes only where the mask is",
            );
        }
        FieldNode::Output => {
            ui.weak(
                "what this graph evaluates to. Each Output node \
                 here is an output on the Noise node",
            );
        }
        FieldNode::Gradient { axis, step } => {
            ui.horizontal(|ui| {
                for a in Axis::ALL {
                    ui.selectable_value(axis, a, a.name());
                }
            });
            row(ui, rcx, "step", step, 0.0001, 0.05, None);
        }
    }
    if !names.is_empty() {
        ui.weak(format!("sockets: {}", names.join(", ")));
    }
    hud_drag_out.into_inner()
}
