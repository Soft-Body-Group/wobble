//! Model, Lamp and Neon Render's app half: the panels, the channel bindings
//! and the glyphs. The params and the lowering are `engine::nodes::neon`,
//! the glTF reader `engine::model3d`, the renderer `engine::neongpu`.
//!
//! Every number is `model.` / `lamp.` / `neon.<name>` on `Channel::Custom`
//! (the Splat's precedent). Colours are Rec.709, as Blender's are: the
//! render takes them to the working space, so the sliders show them as is.

use crate::anim::{self, Channel};
use crate::rgbslider::RgbSpec;
use crate::widgets::{self, HudSlider, PanelTab, RowCtx};
use egui::{Color32, Painter, Pos2, Stroke, Vec2};
use engine::graph::{LampParams, ModelParams, NeonRenderParams};
use engine::model3d::rig::ClipPick;
use engine::nodes::neon::{DirLight, LAMP_PREFIX, MAX_SAMPLES, MODEL_PREFIX, PALETTE, RENDER_PREFIX};
use std::collections::BTreeSet;

pub const TILES: usize = 2;

pub fn model_tabs() -> Vec<PanelTab> {
    vec![PanelTab::new("model", "model"), PanelTab::new("glow", "glow"), PanelTab::new("faces", "faces")]
}

pub fn render_tabs() -> Vec<PanelTab> {
    vec![PanelTab::new("render", "render"), PanelTab::new("lights", "lights"), PanelTab::new("palette", "palette")]
}

fn chan(prefix: &str, name: &str) -> Channel {
    Channel::Custom(anim::intern(&format!("{prefix}{name}")))
}

macro_rules! channels {
    ($t:ty, $prefix:expr, $list:ident, $get:ident, $set:ident) => {
        pub fn $list() -> Vec<Channel> {
            <$t>::names().iter().map(|n| chan($prefix, n)).collect()
        }

        pub fn $get(p: &$t, ch: Channel) -> Option<f32> {
            match ch {
                Channel::Custom(i) => p.get(anim::interned(i).strip_prefix($prefix)?),
                _ => None,
            }
        }

        pub fn $set(p: &mut $t, ch: Channel, v: f32) {
            if let Channel::Custom(i) = ch {
                if let Some(n) = anim::interned(i).strip_prefix($prefix) {
                    p.set(n, v);
                }
            }
        }
    };
}

channels!(ModelParams, MODEL_PREFIX, model_channels, model_get, model_set);
channels!(LampParams, LAMP_PREFIX, lamp_channels, lamp_get, lamp_set);
channels!(NeonRenderParams, RENDER_PREFIX, render_channels, render_get, render_set);

/// The nine transform channels of a Model, for the 3D view's manipulator.
pub fn model_xform_channels() -> Vec<Channel> {
    model_channels().into_iter().take(9).collect()
}

/// A Lamp's place and aim, for the 3D view's manipulator.
pub fn lamp_xform_channels() -> Vec<Channel> {
    ["translate.x", "translate.y", "translate.z", "rotate.x", "rotate.y", "rotate.z"]
        .map(|n| chan(LAMP_PREFIX, n))
        .to_vec()
}

/// A row writer bound to one node's panel: the last slider touched is the
/// HUD's.
struct Rows<'a, 'b> {
    ui: &'a mut egui::Ui,
    rcx: &'a mut RowCtx<'b>,
    prefix: &'static str,
    ungang: &'a mut BTreeSet<String>,
    hud: Option<HudSlider>,
}

impl Rows<'_, '_> {
    fn took(&mut self, h: Option<HudSlider>) {
        if h.is_some() {
            self.hud = h;
        }
    }

    fn slider(&mut self, label: &str, v: &mut f32, lo: f32, hi: f32, name: &str) {
        let h = widgets::slider(self.ui, self.rcx, label, v, lo, hi, &[chan(self.prefix, name)]);
        self.took(h);
    }

    fn drag(&mut self, label: &str, v: &mut f32, speed: f32, range: (f32, f32), name: &str) {
        let h = widgets::drags(self.ui, self.rcx, label, &mut [v], speed, range, &[chan(self.prefix, name)]);
        self.took(h);
    }

    /// `stem` names the three channels: `stem.x` and so on.
    fn xyz(&mut self, label: &str, v: &mut [f32; 3], speed: f32, range: (f32, f32), stem: &str, linked: bool) {
        let ch = ["x", "y", "z"].map(|a| chan(self.prefix, &format!("{stem}.{a}")));
        let [x, y, z] = v;
        let h = if linked {
            widgets::drags_linked(self.ui, self.rcx, label, &mut [x, y, z], speed, range, &ch)
        } else {
            widgets::drags(self.ui, self.rcx, label, &mut [x, y, z], speed, range, &ch)
        };
        self.took(h);
    }

    fn rgb(&mut self, label: &str, v: &mut [f32; 3], hi: f32, stem: &str) {
        let ch = ["r", "g", "b"].map(|a| chan(self.prefix, &format!("{stem}.{a}")));
        let mut gang = !self.ungang.contains(stem);
        let spec = RgbSpec::scale(0.0, hi, engine::color::Primaries::Rec709.luma_weights());
        let h = widgets::rgb_row(self.ui, self.rcx, label, v, &mut gang, spec, &ch);
        if gang {
            self.ungang.remove(stem);
        } else {
            self.ungang.insert(stem.to_string());
        }
        self.took(h);
    }

    fn check(&mut self, v: &mut bool, label: &str, hint: &str) {
        self.ui.checkbox(v, egui::RichText::new(label).small()).on_hover_text(hint);
    }
}

/// The path, typed or picked. Returns true when it changed.
fn path_row(ui: &mut egui::Ui, node: u64, path: &mut String) -> bool {
    let id = egui::Id::new(("model-path", node));
    let buf_id = id.with("buf");
    // Read before any data closure: egui's lock is not re-entrant.
    let editing = ui.memory(|m| m.has_focus(id));
    let held: Option<String> = if editing { ui.data(|d| d.get_temp(buf_id)) } else { None };
    let mut buf = held.unwrap_or_else(|| path.clone());
    let before = path.clone();
    ui.horizontal(|ui| {
        ui.add_sized([widgets::LABEL_W, 18.0], egui::Label::new("file"));
        let w = (ui.available_width() - 30.0).max(40.0);
        let r = ui.add(egui::TextEdit::singleline(&mut buf).id(id).desired_width(w).hint_text(".glb .gltf"));
        if r.changed() || r.gained_focus() {
            ui.data_mut(|d| d.insert_temp(buf_id, buf.clone()));
        }
        if r.lost_focus() {
            let walked_away = ui.input(|i| i.key_pressed(egui::Key::Escape));
            if !walked_away && buf != *path {
                *path = buf.trim().to_string();
            }
            ui.data_mut(|d| d.remove::<String>(buf_id));
        }
        if ui.small_button("…").on_hover_text("pick a glTF model").clicked() {
            if let Some(f) = crate::filedialog::FileDialog::new().add_filter("glTF models", &["glb", "gltf"]).pick_file() {
                *path = f.to_string_lossy().into_owned();
            }
        }
    });
    *path != before
}

/// A file, or one of the built-in shapes for laying a shot out.
fn shape_row(ui: &mut egui::Ui, node: u64, p: &mut ModelParams) {
    use engine::model3d::Shape;
    ui.horizontal(|ui| {
        ui.add_sized([widgets::LABEL_W, 18.0], egui::Label::new("shape"));
        let was = p.shape;
        egui::ComboBox::from_id_salt(("model-shape", node)).selected_text(p.shape.label()).show_ui(ui, |ui| {
            for s in Shape::ALL {
                ui.selectable_value(&mut p.shape, s, s.label());
            }
        });
        // Built-in shapes have no vertex colours: glow in the look's.
        if was == Shape::File && p.shape != Shape::File {
            p.look.vertex_colors = false;
        }
    });
}

fn clip_row(ui: &mut egui::Ui, node: u64, p: &mut ModelParams, clips: &[String]) {
    ui.horizontal(|ui| {
        ui.add_sized([widgets::LABEL_W, 18.0], egui::Label::new("clip"));
        let shown = match &p.clip {
            ClipPick::First => clips.first().map_or("none in the file".to_string(), |c| format!("first ({c})")),
            ClipPick::All => "all together".into(),
            ClipPick::Rest => "none (rest pose)".into(),
            ClipPick::Named(n) if clips.contains(n) => n.clone(),
            ClipPick::Named(n) => format!("{n} (not in the file)"),
        };
        egui::ComboBox::from_id_salt(("model-clip", node))
            .selected_text(shown)
            .width((ui.available_width() - 8.0).max(40.0))
            .truncate()
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut p.clip, ClipPick::First, "first");
                ui.selectable_value(&mut p.clip, ClipPick::All, "all together")
                    .on_hover_text("a file with an action for each object");
                ui.selectable_value(&mut p.clip, ClipPick::Rest, "none (rest pose)");
                for c in clips {
                    ui.selectable_value(&mut p.clip, ClipPick::Named(c.clone()), c);
                }
            });
    });
}

/// `fps` is the comp's rate, taken as the clip's when a file is picked and
/// does not say; `first` the comp's first frame.
pub fn model_panel(
    ui: &mut egui::Ui,
    rcx: &mut RowCtx,
    p: &mut ModelParams,
    tab: &str,
    ungang: &mut BTreeSet<String>,
    fps: f32,
    first: u64,
) -> Option<HudSlider> {
    let node = rcx.node;
    let mut r = Rows { ui, rcx, prefix: MODEL_PREFIX, ungang, hud: None };
    match tab {
        "glow" => {
            let l = &mut p.look;
            r.slider("brightness", &mut l.brightness, 0.0, 10.0, "brightness");
            r.slider("outline", &mut l.outline, 0.0, 20.0, "outline");
            r.slider("lines", &mut l.line, 0.0, 20.0, "line");
            r.rgb("colour", &mut l.color, 1.0, "color");
            r.check(
                &mut l.vertex_colors,
                "colours from the file",
                "the outline, lines and glint glow in the file's vertex colours; off, in the colour above",
            );
            r.check(
                &mut l.palette_lines,
                "palette lines",
                "a line given a palette slot in Blender glows in that slot of the Neon Render's palette",
            );
            let mut crease = p.crease;
            widgets::plain_slider(r.ui, "crease °", &mut crease, 0.0, 180.0, true)
                .on_hover_text("where Blender picked no lines, edges folding at least this much draw one");
            p.crease = crease.round();
            r.ui.weak("widths are pixels of a picture 1080 high");
        }
        "faces" => {
            let l = &mut p.look;
            r.rgb("fill", &mut l.fill, 1.0, "fill");
            r.slider("scene light", &mut l.scene_light, 0.0, 4.0, "scene light");
            r.slider("own light", &mut l.studio_light, 0.0, 4.0, "studio light");
            r.rgb("own colour", &mut l.studio_color, 1.0, "studio");
            r.slider("angle", &mut l.light_angle, -180.0, 180.0, "light angle");
            r.slider("height", &mut l.light_height, 0.0, 90.0, "light height");
            r.slider("distance", &mut l.eye_distance, 0.05, 10.0, "eye distance");
            r.slider("glint", &mut l.glint, 0.0, 4.0, "glint");
            r.slider("shininess", &mut l.shininess, 1.0, 256.0, "shininess");
            r.slider("reflections", &mut l.reflections, 0.0, 4.0, "reflections");
            r.slider("mirror depth", &mut l.mirror_depth, 0.0, 10.0, "mirror depth");
            r.slider("mirror lean", &mut l.mirror_lean, -180.0, 180.0, "mirror lean");
            r.ui.weak("reflections mirror lamps, and models whose own are 0");
            r.ui.weak("a picture wired into the Model's input fills the faces instead, through the UVs, as it is: no light or shading");
        }
        _ => {
            shape_row(r.ui, node, p);
            // A model picked HERE is fitted to the default camera; one that
            // came with the setup keeps its place.
            let file = p.shape == engine::model3d::Shape::File;
            let picked = file && path_row(r.ui, node, &mut p.path);
            let (m, _) = p.load();
            if picked {
                // An action per object is a shot: all of it, once. Moves to
                // pick from are the first, looped.
                let shot = m.as_ref().is_some_and(|m| m.rig.is_shot());
                p.clip = if shot { ClipPick::All } else { ClipPick::First };
                p.repeat = !shot;
                p.fps = m.as_ref().and_then(|m| m.rig.baked_fps()).unwrap_or(fps);
                // A shot that is over before the comp begins was animated
                // from frame 1: put that on the comp's first.
                let length = m.iter().flat_map(|m| m.rig.clips.iter()).map(|c| c.duration).fold(0.0f32, f32::max);
                p.start = if shot && first as f32 > length * p.fps { first as f32 - 1.0 } else { 0.0 };
            }
            r.ui.add(egui::Label::new(egui::RichText::new(p.status()).weak().small()).wrap());
            let clips: Vec<String> = m.iter().flat_map(|m| m.rig.clips.iter().map(|c| c.name.clone())).collect();
            if let Some(m) = &m {
                if picked
                    || r.ui
                        .small_button("fit to frame")
                        .on_hover_text("place and scale the model so the default Camera sees all of it")
                        .clicked()
                {
                    p.fit(m);
                }
            }
            r.xyz("translate", &mut p.xform.translate, 0.01, (-10.0, 10.0), "translate", false);
            r.xyz("rotate", &mut p.xform.rotate, 0.5, (-180.0, 180.0), "rotate", false);
            r.xyz("scale", &mut p.xform.scale, 0.01, (0.0, 4.0), "scale", true);
            // A built-in shape has no clips and no objects to hide.
            if !file {
                return r.hud;
            }
            clip_row(r.ui, node, p, &clips);
            r.ui.horizontal(|ui| {
                ui.checkbox(&mut p.play, egui::RichText::new("play").small())
                    .on_hover_text("the clip runs with the comp; off, only the time below moves it");
                ui.checkbox(&mut p.repeat, egui::RichText::new("repeat").small())
                    .on_hover_text("loop the clip; off, its ends hold");
                ui.add(egui::DragValue::new(&mut p.fps).speed(0.1).range(1.0..=240.0).suffix(" fps"))
                    .on_hover_text("comp frames a second of the clip: the rate it was animated at");
            });
            r.slider("speed", &mut p.speed, 0.0, 4.0, "speed");
            r.drag("starts at", &mut p.start, 1.0, (-1000.0, 1000.0), "start");
            r.drag("time + s", &mut p.time, 0.01, (-10.0, 10.0), "time");
            r.ui.horizontal(|ui| {
                ui.add_sized([widgets::LABEL_W, 18.0], egui::Label::new("hide"));
                let w = (ui.available_width() - 4.0).max(40.0);
                ui.add(egui::TextEdit::singleline(&mut p.hide).desired_width(w).hint_text("object names, commas between"))
                    .on_hover_text("objects whose name holds one of these are left out, and everything parented to them");
            });
        }
    }
    r.hud
}

pub fn lamp_panel(ui: &mut egui::Ui, rcx: &mut RowCtx, p: &mut LampParams, ungang: &mut BTreeSet<String>) -> Option<HudSlider> {
    use engine::nodes::neon::LampKind;
    let node = rcx.node;
    let mut r = Rows { ui, rcx, prefix: LAMP_PREFIX, ungang, hud: None };
    r.ui.horizontal(|ui| {
        ui.add_sized([widgets::LABEL_W, 18.0], egui::Label::new("type"));
        egui::ComboBox::from_id_salt(("lamp-kind", node))
            .selected_text(match p.kind {
                LampKind::Point => "point",
                LampKind::Sun => "sun",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut p.kind, LampKind::Point, "point")
                    .on_hover_text("a light where it stands, falling off to nothing at its radius");
                ui.selectable_value(&mut p.kind, LampKind::Sun, "sun")
                    .on_hover_text("a direction: as strong everywhere, aimed by its rotation (down its -Z, as Blender's)");
            });
    });
    r.xyz("translate", &mut p.translate, 0.01, (-10.0, 10.0), "translate", false);
    if p.kind == LampKind::Sun {
        r.xyz("rotate", &mut p.rotate, 0.5, (-180.0, 180.0), "rotate", false);
    }
    r.rgb("colour", &mut p.color, 1.0, "color");
    r.slider("intensity", &mut p.intensity, 0.0, 10.0, "intensity");
    match p.kind {
        LampKind::Point => {
            r.slider("radius", &mut p.radius, 0.01, 20.0, "radius");
            r.ui.weak("glossy faces mirror it; gone at its radius");
        }
        LampKind::Sun => {
            r.ui.weak("where it stands only places its handle; R in the 3D view aims it");
        }
    }
    r.hud
}

/// `status`: what the scene on its ports came to.
pub fn render_panel(
    ui: &mut egui::Ui,
    rcx: &mut RowCtx,
    p: &mut NeonRenderParams,
    tab: &str,
    ungang: &mut BTreeSet<String>,
    status: &str,
) -> Option<HudSlider> {
    let node = rcx.node;
    let mut r = Rows { ui, rcx, prefix: RENDER_PREFIX, ungang, hud: None };
    match tab {
        "lights" => {
            let light = |r: &mut Rows, d: &mut DirLight, n: &str| {
                r.slider(n, &mut d.strength, 0.0, 4.0, n);
                r.rgb("colour", &mut d.color, 1.0, n);
                let h = widgets::drags(
                    r.ui,
                    r.rcx,
                    "angle / ht",
                    &mut [&mut d.angle, &mut d.height],
                    0.5,
                    (-180.0, 180.0),
                    &[chan(RENDER_PREFIX, &format!("{n} angle")), chan(RENDER_PREFIX, &format!("{n} height"))],
                );
                r.took(h);
            };
            light(&mut r, &mut p.key, "key");
            light(&mut r, &mut p.left, "left");
            light(&mut r, &mut p.right, "right");
            r.rgb("ambient", &mut p.ambient, 1.0, "ambient");
            r.check(
                &mut p.world_lights,
                "fixed in the world",
                "off: every light keeps its place in the picture as the camera turns. On: they stay put in the scene",
            );
            r.ui.weak("they light the faces' fill; black faces only glint");
        }
        "palette" => {
            r.ui.weak("what lines given a slot in Blender glow");
            for (k, c) in p.palette.iter_mut().enumerate().take(PALETTE) {
                let mut v = [c[0], c[1], c[2], 1.0];
                r.ui.horizontal(|ui| {
                    ui.add_sized([widgets::LABEL_W, 16.0], egui::Label::new(egui::RichText::new(format!("slot {}", k + 1)).small()));
                    crate::colorpicker::button(
                        ui,
                        (node, "neon-slot", k),
                        &mut v,
                        crate::colorpicker::PickSpec::rgb().with_input(widgets::sens_factor, widgets::claim_sens),
                    );
                    for x in &mut v[..3] {
                        ui.add(egui::DragValue::new(x).speed(0.01).range(0.0..=100.0).max_decimals(2));
                    }
                });
                *c = [v[0], v[1], v[2]];
            }
        }
        _ => {
            widgets::gen_format_row(r.ui, ("neon-format", node), &mut p.size, &mut p.inherit);
            let mut n = p.samples as f32;
            widgets::plain_slider(r.ui, "samples", &mut n, 1.0, MAX_SAMPLES as f32, true)
                .on_hover_text("how many times the scene is drawn and averaged: motion blur, and finer edges");
            p.samples = (n.round() as u32).clamp(1, MAX_SAMPLES as u32);
            r.slider("shutter", &mut p.shutter, 0.0, 2.0, "shutter");
            r.slider("offset", &mut p.offset, -0.5, 0.5, "shutter offset");
            r.slider("bloom", &mut p.bloom, 0.0, 4.0, "bloom");
            r.slider("bloom from", &mut p.bloom_from, 0.0, 4.0, "bloom from");
            r.slider("spread", &mut p.bloom_spread, 0.0, 1.0, "bloom spread");
            r.check(&mut p.ortho, "no perspective", "the camera's lens is ignored: the view is this wide everywhere");
            if p.ortho {
                r.drag("width", &mut p.ortho_width, 0.01, (0.1, 20.0), "width");
            }
            r.ui.add(egui::Label::new(egui::RichText::new(status).weak().small()).wrap());
        }
    }
    r.hud
}

/// One line on what a Neon Render's ports come to.
pub fn render_status(eg: &crate::editor::EditorGraph, render: u64) -> String {
    use engine::graph::NodeKind;
    use engine::nodes::neon::{CAMERA_PORT, SCENE_PORT};
    let at = |n: u64, i: usize| eg.input_of(n, i).and_then(|s| eg.resolve_dot(s));
    let kind = |n: u64| eg.node(n).map(|e| &e.kind);
    let cam = at(render, CAMERA_PORT).is_some_and(|c| matches!(kind(c), Some(NodeKind::Camera3D(_))));
    let (mut models, mut lamps, mut cards) = (0, 0, 0);
    let mut seen = Vec::new();
    let mut stack: Vec<u64> = at(render, SCENE_PORT).into_iter().collect();
    while let Some(n) = stack.pop() {
        if seen.contains(&n) {
            continue;
        }
        seen.push(n);
        match kind(n) {
            Some(NodeKind::Model3D(_)) => models += 1,
            Some(NodeKind::Lamp3D(_)) => lamps += 1,
            Some(NodeKind::Card3D(_)) => cards += 1,
            Some(NodeKind::Scene3D(p)) => stack.extend((0..p.input_count()).filter_map(|i| at(n, i))),
            _ => {}
        }
    }
    let s = |n: i32| if n == 1 { "" } else { "s" };
    let mut out = if models == 0 {
        "wire a Model, or a Blend 3D of them, into the second port".to_string()
    } else {
        format!("{models} model{}, {lamps} lamp{}", s(models), s(lamps))
    };
    if cards > 0 {
        out += &format!("; {cards} card{} not drawn (a Render3D draws those)", s(cards));
    }
    if !cam {
        out += "; no Camera wired: the default one, 1.39 from the origin";
    }
    out + "; output 2 is depth"
}

/// A cube in outline.
pub fn model_glyph(painter: &Painter, c: Pos2, r: f32, fill: Color32, stroke: Stroke) {
    let hex: Vec<Pos2> = (0..6)
        .map(|i| {
            let a = (i as f32 + 0.5) * std::f32::consts::FRAC_PI_3;
            c + Vec2::angled(a) * r * 0.9
        })
        .collect();
    painter.add(egui::Shape::convex_polygon(hex.clone(), fill, stroke));
    let ink = Stroke::new((r * 0.1).max(1.0), crate::theme::node_ink());
    for k in [0, 2, 4] {
        painter.line_segment([c, hex[k] + (c - hex[k]) * 0.12], ink);
    }
}

/// A bulb and its rays.
pub fn lamp_glyph(painter: &Painter, c: Pos2, r: f32, fill: Color32, stroke: Stroke) {
    painter.circle(c, r * 0.45, fill, stroke);
    let ray = Stroke::new((r * 0.12).max(1.0), fill);
    for i in 0..8 {
        let d = Vec2::angled(i as f32 * std::f32::consts::FRAC_PI_4);
        painter.line_segment([c + d * r * 0.62, c + d * r * 0.92], ray);
    }
}

/// A frustum opening onto a frame with a glowing cube's corner in it.
pub fn render_glyph(painter: &Painter, c: Pos2, r: f32, fill: Color32, stroke: Stroke) {
    let eye = c - Vec2::new(r * 0.6, 0.0);
    let frame = egui::Rect::from_center_size(c + Vec2::new(r * 0.25, 0.0), Vec2::new(r * 0.9, r * 1.2));
    painter.add(egui::Shape::convex_polygon(
        vec![eye, frame.left_top(), frame.left_bottom()],
        fill.gamma_multiply(0.5),
        stroke,
    ));
    painter.rect(frame, r * 0.06, fill, stroke, egui::StrokeKind::Middle);
    let ink = Stroke::new((r * 0.1).max(1.0), crate::theme::node_ink());
    for k in 0..3 {
        let a = -std::f32::consts::FRAC_PI_2 + k as f32 * std::f32::consts::TAU / 3.0;
        painter.line_segment([frame.center(), frame.center() + Vec2::angled(a) * r * 0.36], ink);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::graph::NodeKind;

    fn fits(name: &str, ekind: NodeKind, f: impl Fn(&mut egui::Ui, &mut RowCtx, &mut BTreeSet<String>)) {
        let mut anim = Default::default();
        let mut un = BTreeSet::new();
        let wide = std::cell::Cell::new(0.0f32);
        let over = std::cell::Cell::new(0.0f32);
        let span = |n: usize| crate::widgets::TILE * n as f32 + crate::widgets::TILE_GAP * (n as f32 - 1.0);
        let rows = crate::widgets::tile_rows(&ekind);
        let tiles = crate::widgets::tiles_for(&ekind);
        let shot = crate::snapshot::shoot(span(tiles) - 14.0, span(rows) - 14.0 - 22.0, |ui| {
            let out = egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                let mut rcx = RowCtx { node: 1, anim: &mut anim, ekind: &ekind, t: 0, hud_live: false, driven: Vec::new() };
                f(ui, &mut rcx, &mut un);
            });
            over.set(out.content_size.y - out.inner_rect.height());
            wide.set(out.content_size.x - out.inner_rect.width());
        });
        shot.save(name);
        assert!(wide.get() <= 0.5, "{name} overflows SIDEWAYS by {}pt", wide.get());
        assert!(over.get() <= 0.5, "{name} overflows its tiles by {}pt", over.get());
    }

    #[test]
    fn the_panels_fit_their_tiles() {
        for t in model_tabs() {
            fits(&format!("model3d-panel-{}", t.id), NodeKind::Model3D(Default::default()), |ui, rcx, un| {
                let _ = model_panel(ui, rcx, &mut ModelParams::default(), &t.id, un, 24.0, 1001);
            });
        }
        for t in render_tabs() {
            fits(&format!("neon-panel-{}", t.id), NodeKind::NeonRender(Default::default()), |ui, rcx, un| {
                let mut p = NeonRenderParams { ortho: true, ..Default::default() };
                let _ = render_panel(ui, rcx, &mut p, &t.id, un, "2 models, 1 lamp; no Camera wired: the default one; output 2 is depth");
            });
        }
        fits("lamp3d-panel", NodeKind::Lamp3D(Default::default()), |ui, rcx, un| {
            let _ = lamp_panel(ui, rcx, &mut LampParams::default(), un);
        });
    }

    #[test]
    fn every_channel_round_trips() {
        let mut m = NodeKind::Model3D(Default::default());
        let mut n = NodeKind::NeonRender(Default::default());
        let mut l = NodeKind::Lamp3D(Default::default());
        for (k, list) in [(&mut m, model_channels()), (&mut n, render_channels()), (&mut l, lamp_channels())] {
            for (i, ch) in list.iter().enumerate() {
                crate::anim::set(k, *ch, i as f32 + 0.5);
                assert_eq!(crate::anim::get(k, *ch), Some(i as f32 + 0.5), "{ch:?}");
            }
        }
    }
}
