//! Sphere's app half: two pages (sphere, look), the channel binding and
//! the glyph. The params and the WGSL are `engine::nodes::sphere`.
//!
//! Every number is `sphere.<name>` on `Channel::Custom`, like a Planet's.

use crate::anim::{self, Channel};
use crate::widgets::{self, HudSlider, PanelTab, RowCtx};
use egui::{Color32, Painter, Pos2, Stroke};
use engine::graph::SphereParams;
use engine::nodes::sphere::{MAX_SAMPLES, PREFIX};

pub const TILES: usize = 2;
pub const TILE_ROWS: usize = 1;

pub fn tabs() -> Vec<PanelTab> {
    vec![PanelTab::new("sphere", "sphere"), PanelTab::new("look", "look")]
}

/// The channel of a Sphere number by its name after `sphere.`.
pub fn chan(name: &str) -> Channel {
    Channel::Custom(anim::intern(&format!("{PREFIX}{name}")))
}

pub fn dyn_channels() -> Vec<Channel> {
    SphereParams::names().iter().map(|n| chan(n)).collect()
}

pub fn get(p: &SphereParams, ch: Channel) -> Option<f32> {
    match ch {
        Channel::Custom(i) => p.get(anim::interned(i).strip_prefix(PREFIX)?),
        _ => None,
    }
}

pub fn set(p: &mut SphereParams, ch: Channel, v: f32) {
    if let Channel::Custom(i) = ch {
        if let Some(n) = anim::interned(i).strip_prefix(PREFIX) {
            p.set(n, v);
        }
    }
}

pub fn panel(ui: &mut egui::Ui, rcx: &mut RowCtx, p: &mut SphereParams, tab: &str) -> Option<HudSlider> {
    let node = rcx.node;
    let mut h: Option<HudSlider> = None;
    let mut take = |got: Option<HudSlider>| {
        if got.is_some() {
            h = got;
        }
    };
    if tab == "look" {
        take(widgets::slider(ui, rcx, "exposure", &mut p.exposure, -6.0, 6.0, &[chan("exposure")]));
        take(widgets::slider(ui, rcx, "limb dark", &mut p.limb, 0.0, 1.0, &[chan("limb")]));
        take(widgets::slider(ui, rcx, "light", &mut p.light, 0.0, 1.0, &[chan("light")]));
        take(widgets::slider(ui, rcx, "ambient", &mut p.ambient, 0.0, 1.0, &[chan("ambient")]));
        take(widgets::slider(ui, rcx, "light az", &mut p.light_az, -180.0, 180.0, &[chan("light.az")]));
        take(widgets::slider(ui, rcx, "light el", &mut p.light_el, -90.0, 90.0, &[chan("light.el")]));
        ui.weak("light 0 = self-lit; 1 = lit from az/el");
        return h;
    }
    widgets::gen_format_row(ui, ("sphere-format", node), &mut p.size, &mut p.inherit);
    let [x, y] = &mut p.center;
    take(widgets::drags(ui, rcx, "centre px", &mut [x, y], 1.0, (-4096.0, 8192.0), &[chan("center.x"), chan("center.y")]));
    take(widgets::slider(ui, rcx, "radius px", &mut p.radius, 1.0, 2000.0, &[chan("radius")]));
    take(widgets::slider(ui, rcx, "edge px", &mut p.edge, 0.1, 20.0, &[chan("edge")]));
    let [rx, ry, rz] = &mut p.rotate;
    take(widgets::drags(
        ui,
        rcx,
        "rotate",
        &mut [rx, ry, rz],
        0.5,
        (-180.0, 180.0),
        &[chan("rotate.x"), chan("rotate.y"), chan("rotate.z")],
    ));
    take(widgets::slider(ui, rcx, "spin °/f", &mut p.spin, -10.0, 10.0, &[chan("spin")]));
    ui.horizontal(|ui| {
        ui.add_sized([widgets::LABEL_W, 16.0], egui::Label::new(egui::RichText::new("samples").small()));
        for n in 1..=MAX_SAMPLES {
            if ui
                .selectable_label(p.samples == n, egui::RichText::new((n * n).to_string()).small())
                .on_hover_text("points averaged per pixel: the input is evaluated this many times")
                .clicked()
            {
                p.samples = n;
            }
        }
    });
    h
}

/// The graph glyph: a ball with an equator and a meridian.
pub fn glyph(painter: &Painter, c: Pos2, r: f32, fill: Color32, stroke: Stroke) {
    let rr = r * 0.8;
    painter.circle(c, rr, fill, stroke);
    painter.line_segment([Pos2::new(c.x - rr, c.y), Pos2::new(c.x + rr, c.y)], stroke);
    painter.add(egui::Shape::ellipse_stroke(c, egui::vec2(rr * 0.5, rr), stroke));
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::graph::NodeKind;

    /// Every page must FIT the tiles it asks for: a row pushed into the
    /// tile's scroll area cannot be clicked.
    #[test]
    fn every_page_fits_the_tiles_it_asks_for() {
        for tab in ["sphere", "look"] {
            let mut p = SphereParams::default();
            let mut anim = Default::default();
            let ekind = NodeKind::Sphere(p.clone());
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
                    let _ = panel(ui, &mut rcx, &mut p, tab);
                });
                over.set(out.content_size.y - out.inner_rect.height());
                wide.set(out.content_size.x - out.inner_rect.width());
            });
            shot.save(&format!("sphere-panel-{tab}"));
            assert!(over.get() <= 0.5, "{tab}: the panel overflows its tiles by {}pt", over.get());
            assert!(wide.get() <= 0.5, "{tab}: the panel overflows SIDEWAYS by {}pt", wide.get());
        }
    }
}
