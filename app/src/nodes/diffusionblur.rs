//! Diffusion Blur's app half: four sliders, the combine mode and the glyph.
//!
//! Every number is `diffblur.<name>` on `Channel::Custom`, like a Planet's.

use crate::anim::{self, Channel};
use crate::widgets::{self, HudSlider, RowCtx};
use egui::{Color32, Painter, Pos2, Stroke};
use engine::graph::{DiffusionBlurMode, DiffusionBlurParams};
use engine::nodes::diffusionblur::{MAX_BLURS, PREFIX};

pub const TILES: usize = 1;

/// The channel of a Diffusion Blur number by its name after `diffblur.`.
pub fn chan(name: &str) -> Channel {
    Channel::Custom(anim::intern(&format!("{PREFIX}{name}")))
}

pub fn dyn_channels() -> Vec<Channel> {
    DiffusionBlurParams::names().iter().map(|n| chan(n)).collect()
}

pub fn get(p: &DiffusionBlurParams, ch: Channel) -> Option<f32> {
    match ch {
        Channel::Custom(i) => p.get(anim::interned(i).strip_prefix(PREFIX)?),
        _ => None,
    }
}

pub fn set(p: &mut DiffusionBlurParams, ch: Channel, v: f32) {
    if let Channel::Custom(i) = ch {
        if let Some(n) = anim::interned(i).strip_prefix(PREFIX) {
            p.set(n, v);
        }
    }
}

pub fn panel(ui: &mut egui::Ui, rcx: &mut RowCtx, p: &mut DiffusionBlurParams) -> Option<HudSlider> {
    let mut h = None;
    for got in [
        widgets::slider(ui, rcx, "size", &mut p.size, 0.0, 512.0, &[chan("size")]),
        widgets::slider(ui, rcx, "blurs", &mut p.blurs, 1.0, MAX_BLURS, &[chan("blurs")]),
        widgets::slider(ui, rcx, "growth", &mut p.growth, 1.0, 4.0, &[chan("growth")]),
        widgets::slider(ui, rcx, "mix", &mut p.mix, 0.0, 1.0, &[chan("mix")]),
    ]
    .into_iter()
    .flatten()
    {
        h = Some(got);
    }
    ui.horizontal(|ui| {
        ui.label("combine");
        egui::ComboBox::from_id_salt(("diffblur-mode", rcx.node))
            .selected_text(p.mode.name())
            .show_ui(ui, |ui| {
                for m in DiffusionBlurMode::ALL {
                    ui.selectable_value(&mut p.mode, m, m.name());
                }
            });
    });
    // What is being averaged, in the node's own pixels.
    let list: Vec<String> = p
        .sigmas()
        .iter()
        .map(|(s, _)| if *s < 9.95 { format!("{s:.1}") } else { format!("{s:.0}") })
        .collect();
    let shown = list.len().min(5);
    let more = if list.len() > shown { ", …" } else { "" };
    ui.weak(format!("averages {}{more} px", list[..shown].join(", ")));
    ui.weak("one pyramid: size and blurs are free.");
    h
}

/// Rings at doubling sizes round a core.
pub fn glyph(painter: &Painter, c: Pos2, r: f32, fill: Color32, stroke: Stroke) {
    painter.circle(c, r, fill, stroke);
    painter.circle_stroke(c, r * 0.5, stroke);
    painter.circle_filled(c, r * 0.22, stroke.color);
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::graph::NodeKind;

    /// The panel must FIT the tiles it asks for: a row pushed into the
    /// tile's scroll area cannot be clicked.
    #[test]
    fn the_panel_fits_the_tiles_it_asks_for() {
        let mut p = DiffusionBlurParams { blurs: MAX_BLURS, size: 512.0, ..Default::default() };
        let mut anim = Default::default();
        let ekind = NodeKind::DiffusionBlur(p);
        let span = |n: usize| widgets::TILE * n as f32 + widgets::TILE_GAP * (n as f32 - 1.0);
        let (w, hgt) = (span(TILES) - 14.0, span(widgets::tile_rows(&ekind)) - 14.0 - 22.0);
        let over = std::cell::Cell::new((0.0f32, 0.0f32));
        let shot = crate::snapshot::shoot(w, hgt, |ui| {
            let out = egui::ScrollArea::both().auto_shrink([false, false]).show(ui, |ui| {
                let mut rcx =
                    RowCtx { node: 1, anim: &mut anim, ekind: &ekind, t: 0, hud_live: false, driven: Vec::new() };
                let _ = panel(ui, &mut rcx, &mut p);
            });
            over.set((out.content_size.x - out.inner_rect.width(), out.content_size.y - out.inner_rect.height()));
        });
        shot.save("diffusionblur-panel");
        let (x, y) = over.get();
        assert!(x <= 0.5 && y <= 0.5, "the panel overflows its tile by {x} x {y}pt");
    }
}
