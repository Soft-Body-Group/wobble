//! Light Leak's app half: four pages (leak, colour, texture, motion), the channel
//! binding and the glyph. The params, the looks and the WGSL are
//! `engine::nodes::lightleak`; the viewer handle (where the light gets in)
//! lives with the other gizmos in `viewer/transform.rs`.
//!
//! Every number is `leak.<name>` on `Channel::Custom` (the Starfield's
//! precedent), so the flat channel enum does not grow.

use crate::anim::{self, Channel};
use crate::rgbslider::RgbSpec;
use crate::widgets::{self, HudSlider, PanelTab, RowCtx};
use egui::{Color32, Painter, Pos2, Stroke};
use engine::color::{primaries_matrix, Colorspace, Primaries};
use engine::graph::{GlowMode, LeakLook, LightLeakParams};
use engine::nodes::lightleak::{MAX_LEAKS, PREFIX};
use std::collections::BTreeSet;

/// Two tiles: an rgb row needs track to aim along.
pub const TILES: usize = 2;
/// Two tall: the leak page has the most rows.
pub const TILE_ROWS: usize = 2;

pub fn tabs() -> Vec<PanelTab> {
    vec![PanelTab::new("leak", "leak"), PanelTab::new("colour", "colour"), PanelTab::new("texture", "texture"), PanelTab::new("motion", "motion")]
}

/// The channel of a Light Leak number by its name after `leak.`.
pub fn chan(name: &str) -> Channel {
    Channel::Custom(anim::intern(&format!("{PREFIX}{name}")))
}

pub fn dyn_channels() -> Vec<Channel> {
    LightLeakParams::names().iter().map(|n| chan(n)).collect()
}

pub fn get(p: &LightLeakParams, ch: Channel) -> Option<f32> {
    match ch {
        Channel::Custom(i) => p.get(anim::interned(i).strip_prefix(PREFIX)?),
        _ => None,
    }
}

pub fn set(p: &mut LightLeakParams, ch: Channel, v: f32) {
    if let Channel::Custom(i) = ch {
        if let Some(n) = anim::interned(i).strip_prefix(PREFIX) {
            p.set(n, v);
        }
    }
}

fn rgb(
    ui: &mut egui::Ui,
    rcx: &mut RowCtx,
    name: &str,
    v: &mut [f32; 3],
    ungang: &mut BTreeSet<String>,
    working: Colorspace,
) -> Option<HudSlider> {
    let mut gang = !ungang.contains(name);
    let h = widgets::rgb_row(
        ui,
        rcx,
        name,
        v,
        &mut gang,
        RgbSpec::scale(0.0, 4.0, working.primaries.luma_weights())
            .with_display(primaries_matrix(working.primaries, Primaries::Rec709)),
        &["r", "g", "b"].map(|c| chan(&format!("{name}.{c}"))),
    );
    if gang {
        ungang.remove(name);
    } else {
        ungang.insert(name.to_string());
    }
    h
}

/// `wired` is whether a picture feeds port 0 (the node is a generator, with
/// a format of its own, while nothing does).
pub fn panel(
    ui: &mut egui::Ui,
    rcx: &mut RowCtx,
    p: &mut LightLeakParams,
    tab: &str,
    working: Colorspace,
    ungang: &mut BTreeSet<String>,
    wired: bool,
) -> Option<HudSlider> {
    let node = rcx.node;
    let mut h: Option<HudSlider> = None;
    let mut take = |got: Option<HudSlider>| {
        if got.is_some() {
            h = got;
        }
    };
    match tab {
        "colour" => {
            take(rgb(ui, rcx, "outer", &mut p.outer, ungang, working));
            take(rgb(ui, rcx, "mid", &mut p.mid, ungang, working));
            take(rgb(ui, rcx, "core", &mut p.core, ungang, working));
            take(widgets::slider(ui, rcx, "heat", &mut p.heat, 0.0, 4.0, &[chan("heat")]));
            take(widgets::slider(ui, rcx, "hue vary", &mut p.hue, 0.0, 1.0, &[chan("hue")]));
            take(rgb(ui, rcx, "tint", &mut p.tint, ungang, working));
            take(widgets::slider(ui, rcx, "fog", &mut p.fog, 0.0, 1.0, &[chan("fog")]));
        }
        "texture" => {
            take(widgets::slider(ui, rcx, "warp", &mut p.warp, 0.0, 1.0, &[chan("warp")]));
            take(widgets::slider(ui, rcx, "texture", &mut p.texture, 0.0, 1.0, &[chan("texture")]));
            take(widgets::slider(ui, rcx, "scale", &mut p.scale, 0.1, 10.0, &[chan("scale")]));
            take(widgets::slider(ui, rcx, "streaks", &mut p.streak, 0.0, 1.0, &[chan("streak")]));
            take(widgets::slider(ui, rcx, "streak size", &mut p.streak_scale, 1.0, 40.0, &[chan("streak.scale")]));
        }
        "motion" => {
            take(widgets::slider(ui, rcx, "speed", &mut p.speed, -4.0, 4.0, &[chan("speed")]));
            take(widgets::slider(ui, rcx, "phase", &mut p.phase, 0.0, 240.0, &[chan("phase")]));
            take(widgets::slider(ui, rcx, "drift", &mut p.drift, 0.0, 1.0, &[chan("drift")]));
            take(widgets::slider(ui, rcx, "flicker", &mut p.flicker, 0.0, 1.0, &[chan("flicker")]));
            take(widgets::slider(ui, rcx, "rate", &mut p.rate, 0.0, 12.0, &[chan("rate")]));
            take(widgets::slider(ui, rcx, "evolve", &mut p.evolve, 0.0, 4.0, &[chan("evolve")]));
            take(widgets::slider(ui, rcx, "life", &mut p.life, 0.0, 120.0, &[chan("life")]));
            take(widgets::slider(ui, rcx, "presence", &mut p.presence, 0.0, 1.0, &[chan("presence")]));
            ui.weak("speed 0 and a keyed phase = by hand, in frames;");
            ui.weak("life 0 = always there, else they come and go");
        }
        _ => {
            if !wired {
                widgets::gen_format_row(ui, ("lightleak-format", node), &mut p.size, &mut p.inherit);
            }
            ui.horizontal(|ui| {
                ui.label("combine");
                egui::ComboBox::from_id_salt(("lightleak-mode", node))
                    .selected_text(match p.mode {
                        GlowMode::Only => "leak only",
                        m => m.name(),
                    })
                    .show_ui(ui, |ui| {
                        for m in GlowMode::ALL {
                            let name = if m == GlowMode::Only { "leak only" } else { m.name() };
                            ui.selectable_value(&mut p.mode, m, name);
                        }
                    });
                egui::ComboBox::from_id_salt(("lightleak-look", node))
                    .selected_text("look")
                    .show_ui(ui, |ui| {
                        for l in LeakLook::ALL {
                            if ui.selectable_label(false, l.name()).clicked() {
                                l.apply(p);
                            }
                        }
                    })
                    .response
                    .on_hover_text("sets colour, shape and motion; keeps the place, seed and combine");
            });
            let [x, y] = &mut p.source;
            take(widgets::drags(ui, rcx, "source", &mut [x, y], 0.002, (-0.5, 1.5), &[chan("x"), chan("y")]));
            take(widgets::slider(ui, rcx, "intensity", &mut p.intensity, 0.0, 8.0, &[chan("intensity")]));
            take(widgets::slider(ui, rcx, "count", &mut p.count, 0.0, MAX_LEAKS as f32, &[chan("count")]));
            take(widgets::slider(ui, rcx, "spread", &mut p.spread, 0.0, 1.0, &[chan("spread")]));
            take(widgets::slider(ui, rcx, "reach", &mut p.reach, 0.0, 2.0, &[chan("reach")]));
            take(widgets::slider(ui, rcx, "width", &mut p.width, 0.0, 2.0, &[chan("width")]));
            take(widgets::slider(ui, rcx, "fan", &mut p.fan, 0.0, 3.0, &[chan("fan")]));
            take(widgets::slider(ui, rcx, "soft", &mut p.soft, 0.0, 1.0, &[chan("soft")]));
            take(widgets::slider(ui, rcx, "vary", &mut p.vary, 0.0, 1.0, &[chan("vary")]));
            take(widgets::slider(ui, rcx, "seed", &mut p.seed, 0.0, 100.0, &[chan("seed")]));
        }
    }
    h
}

/// The graph glyph: a frame with light fanning in from its right side.
pub fn glyph(painter: &Painter, c: Pos2, r: f32, fill: Color32, stroke: Stroke) {
    let s = egui::vec2(r * 1.7, r * 1.25);
    painter.rect(egui::Rect::from_center_size(c, s), 1.0, fill, stroke, egui::StrokeKind::Middle);
    let src = Pos2::new(c.x + s.x * 0.5, c.y - s.y * 0.15);
    for k in [-0.45f32, 0.0, 0.45] {
        let d = egui::vec2(-(k.cos()), k.sin());
        painter.line_segment([src, src + d * r * 1.05], stroke);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::graph::NodeKind;

    /// Every page must FIT the tiles it asks for: a row pushed into the
    /// tile's scroll area cannot be clicked.
    #[test]
    fn every_page_fits_the_tiles_it_asks_for() {
        for tab in ["leak", "colour", "texture", "motion"] {
            let mut p = LightLeakParams::default();
            let mut ungang = BTreeSet::new();
            let mut anim = Default::default();
            let ekind = NodeKind::LightLeak(p);
            let rows = crate::widgets::tile_rows(&ekind);
            let over = std::cell::Cell::new(0.0f32);
            let wide = std::cell::Cell::new(0.0f32);
            let span = |n: usize| {
                crate::widgets::TILE * n as f32 + crate::widgets::TILE_GAP * (n as f32 - 1.0)
            };
            let (w, hgt) = (span(TILES) - 14.0, span(rows) - 14.0 - 22.0);
            let shot = crate::snapshot::shoot(w, hgt, |ui| {
                let out = egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                    let mut rcx = RowCtx {
                        node: 1,
                        anim: &mut anim,
                        ekind: &ekind,
                        t: 0,
                        hud_live: false,
                        driven: Vec::new(),
                    };
                    let _ = panel(ui, &mut rcx, &mut p, tab, Colorspace::ACESCG, &mut ungang, false);
                });
                over.set(out.content_size.y - out.inner_rect.height());
                wide.set(out.content_size.x - out.inner_rect.width());
            });
            shot.save(&format!("lightleak-panel-{tab}"));
            assert!(over.get() <= 0.5, "{tab}: the panel overflows its tiles by {}pt", over.get());
            assert!(wide.get() <= 0.5, "{tab}: the panel overflows SIDEWAYS by {}pt", wide.get());
        }
    }
}
