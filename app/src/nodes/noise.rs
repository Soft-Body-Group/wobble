//! Noise: the fBm controls and its presets.
//! Moved out of `properties_ui` (lib.rs) unchanged.

use crate::*;

/// Noise: the fBm controls and its presets.
pub(crate) fn panel(
    ui: &mut egui::Ui,
    rcx: &mut widgets::RowCtx,
    n: &mut engine::graph::NoiseParams,
    cur_t: u64,
    node: u64,
    spec: crate::colorpicker::PickSpec,
) -> Option<widgets::HudSlider> {
    let mut hud_drag_out: Option<widgets::HudSlider> = None;
    widgets::gen_format_row(ui, ("noise-format", node), &mut n.size, &mut n.inherit);
    noise_preset_row(ui, node, &mut n.graph);
    {
        use engine::graph::NoiseProjection::{Flat, Latlong};
        ui.horizontal(|ui| {
            ui.add_sized([52.0, 16.0], egui::Label::new(egui::RichText::new("project").small()));
            ui.selectable_value(&mut n.projection, Flat, egui::RichText::new("flat").small());
            ui.selectable_value(&mut n.projection, Latlong, egui::RichText::new("latlong").small())
                .on_hover_text(
                    "the field in 3D on a sphere, unwrapped as an equirect: no seam, no pinch \
                     at the poles. For a Sphere or an Env; a moving fBm costs about twice as much",
                );
            if n.projection == Latlong && (n.inherit || n.size.0 != n.size.1 * 2) {
                let size = (n.size.0, n.size.0 / 2);
                if ui
                    .small_button(format!("{} x {}", size.0, size.1))
                    .on_hover_text("make the format 2:1, what a latlong is")
                    .clicked()
                {
                    n.size = size;
                    n.inherit = false;
                }
            }
        });
    }
    ramp_rows(ui, node, n, spec);
    ui.horizontal(|ui| {
        ui.add_sized([52.0, 16.0], egui::Label::new(egui::RichText::new("sample at").small()));
        for c in engine::graph::NoiseCoords::ALL {
            ui.selectable_value(&mut n.coords, c, egui::RichText::new(c.name()).small()).on_hover_text(match c {
                engine::graph::NoiseCoords::Pixel => "each pixel's own place",
                engine::graph::NoiseCoords::Uv => {
                    "a UV map (STMap, v up) on input 2: the noise sticks to what the map is of"
                }
                engine::graph::NoiseCoords::Position => {
                    "a position pass on input 2, times scale: 3D noise, solid through the objects"
                }
            });
        }
    });
    if let Some(hd) = widgets::slider(
        ui,
        rcx,
        "scale",
        &mut n.scale,
        0.05,
        8.0,
        &[anim::Channel::NoiseScale],
    ) {
        hud_drag_out = Some(hd);
    }
    if let Some(hd) = widgets::slider(
        ui,
        rcx,
        "seed",
        &mut n.seed,
        0.0,
        256.0,
        &[anim::Channel::NoiseSeed],
    ) {
        hud_drag_out = Some(hd);
    }
    // Two dimensions: green is the same graph at a
    // moved seed — x and y displaced alike, not in
    // lockstep.
    ui.checkbox(&mut n.two_d, "2d").on_hover_text(
        "red = the field, green = the same field at seed + offset: \
         one character, two values (evaluates the graph twice)",
    );
    if n.two_d {
        if let Some(hd) = widgets::slider(
            ui,
            rcx,
            "seed offset",
            &mut n.seed_offset,
            0.0,
            256.0,
            &[anim::Channel::NoiseSeedOffset],
        ) {
            hud_drag_out = Some(hd);
        }
    }
    if let Some(hd) = widgets::slider(
        ui,
        rcx,
        "speed",
        &mut n.speed,
        0.0,
        4.0,
        &[anim::Channel::NoiseSpeed],
    ) {
        hud_drag_out = Some(hd);
    }
    ui.weak(if n.speed_unit == engine::graph::SPEED_UNIT {
        "cycles per 1000 frames — every generator scales this by its own".to_string()
    } else {
        format!("{} cycles per frame each (an older setup's rate)", n.speed_unit)
    });
    ui.horizontal(|ui| {
        ui.checkbox(&mut n.single, "single channel").on_hover_text(
            "the field in all four channels, like a Load's single channel \
             (the 2d second field is not evaluated); a Bake of it stores one \
             channel: a quarter of the memory",
        );
        ui.checkbox(&mut n.eight_bit, "8-bit").on_hover_text(
            "clamp to 0..1 and round to 256 steps; a Bake of it stores 8 bits",
        );
    });
    ui.separator();
    // The field AS DATA. The probe is a point in the
    // field; `noise value` is what the graph says there,
    // and a patch cable out of that channel drives any
    // parameter in the comp.
    ui.horizontal(|ui| {
        ui.add_sized(
            [52.0, 16.0],
            egui::Label::new(egui::RichText::new("probe").small()),
        );
        ui.add(
            egui::DragValue::new(&mut n.probe[0]).update_while_editing(false).speed(widgets::rated(ui, 0.002)).range(-64.0..=64.0),
        );
        ui.add(
            egui::DragValue::new(&mut n.probe[1]).update_while_editing(false).speed(widgets::rated(ui, 0.002)).range(-64.0..=64.0),
        );
        widgets::key_dot(
            ui,
            rcx,
            &[anim::Channel::NoiseProbeX, anim::Channel::NoiseProbeY],
        );
    });
    let at = |seed: f32| {
        n.probe_value(seed, cur_t as f32 * n.speed * n.speed_unit)
    };
    let shown = if n.two_d {
        format!("{:.4}  {:.4}", at(n.seed), at(n.seed + n.seed_offset))
    } else {
        format!("{:.4}", at(n.seed))
    };
    ui.horizontal(|ui| {
        ui.add_sized(
            [52.0, 16.0],
            egui::Label::new(egui::RichText::new("value").small()),
        );
        ui.label(egui::RichText::new(shown).monospace().color(theme::cable()));
        ui.weak("⬅ patch this to drive anything");
    });
    // The sub-graph's Sliders are THIS node's widgets, and
    // its Inputs are jacks with no widget: both are
    // `Custom` channels named after the node, so the key
    // dot, HUD drag-out and link-mode jack are the ones
    // every other row has.
    let exposed = n.graph.exposed();
    if !exposed.is_empty() {
        ui.separator();
    }
    for (name, is_input) in &exposed {
        if *is_input {
            continue;
        }
        let ch = anim::Channel::Custom(anim::intern(name));
        let mut val = n.graph.exposed_value(name).unwrap_or(0.0);
        let before = val;
        if let Some(h) =
            widgets::slider(ui, rcx, name, &mut val, -4.0, 4.0, &[ch])
        {
            hud_drag_out = Some(h);
        }
        if val != before {
            n.graph.set_exposed(name, val);
        }
    }
    let inputs: Vec<&str> = exposed
        .iter()
        .filter(|(_, i)| *i)
        .map(|(nm, _)| nm.as_str())
        .collect();
    if !inputs.is_empty() {
        ui.weak(format!(
            "data inputs: {} — cable them in link mode (E)",
            inputs.join(", ")
        ));
    }
    // The inner nodes whose controls were kept open, at their own channels.
    let kept: Vec<u64> = n.graph.keep_open.iter().copied().filter(|id| n.graph.nodes.contains_key(id)).collect();
    for id in kept {
        let mut wired = [false; 16];
        for (i, w) in wired.iter_mut().enumerate() {
            *w = n.graph.input_of(id, i).is_some();
        }
        let Some(f) = n.graph.nodes.get_mut(&id) else { continue };
        let mut close = false;
        ui.push_id(("noise-kept", node, id), |ui| {
            ui.separator();
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(f.name()).strong());
                close = ui.small_button("close").on_hover_text("take these controls off this panel").clicked();
            });
            if let Some(h) = super::field::panel(ui, rcx, f, id, wired, None, &Default::default(), Some(id)) {
                hud_drag_out = Some(h);
            }
        });
        if close {
            n.graph.keep_open.remove(&id);
        }
    }
    ui.weak(if n.graph.nodes.is_empty() {
        "empty — open it to build the field"
    } else {
        "open the node to edit its field graph"
    });
    hud_drag_out
}

/// The colour ramp: on/off, and its stops (position, colour).
fn ramp_rows(ui: &mut egui::Ui, node: u64, n: &mut engine::graph::NoiseParams, spec: crate::colorpicker::PickSpec) {
    ui.checkbox(&mut n.ramp_on, egui::RichText::new("colour ramp").small())
        .on_hover_text("the field through a gradient: rgb from the stops instead of grey");
    if !n.ramp_on {
        return;
    }
    let mut drop = None;
    let count = n.ramp.len();
    for (i, st) in n.ramp.iter_mut().enumerate() {
        ui.horizontal(|ui| {
            ui.add(egui::DragValue::new(&mut st.pos).speed(widgets::rated(ui, 0.002)).range(0.0..=1.0).update_while_editing(false));
            crate::colorpicker::button(ui, (node, "ramp-stop", i), &mut st.color, spec);
            if count > 1 && ui.small_button("−").on_hover_text("remove this stop").clicked() {
                drop = Some(i);
            }
        });
    }
    if let Some(i) = drop {
        n.ramp.remove(i);
    }
    if n.ramp.len() < engine::field::RAMP_STOPS && ui.small_button("+ stop").clicked() {
        let last = n.ramp.last().copied().unwrap_or(engine::graph::RampStop { pos: 0.0, color: [0.0, 0.0, 0.0, 1.0] });
        n.ramp.push(engine::graph::RampStop { pos: (last.pos + 0.25).min(1.0), ..last });
    }
}
