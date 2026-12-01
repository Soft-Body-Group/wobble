//! Blank's app half: the panel and the glyph. The params and the WGSL are
//! `engine::nodes::blank`.

use crate::anim::Channel;
use crate::colorpicker::{self, PickSpec};
use crate::widgets;
use egui::{Painter, Pos2, Stroke};
use engine::graph::BlankParams;

/// Nothing keyable: the colour is a swatch, like a Grid's line and back.
pub const CHANNELS: &[Channel] = &[];

pub fn label(_ch: Channel) -> Option<&'static str> {
    None
}

/// The properties panel: the format row every generator has, and the
/// colour.
pub fn panel(ui: &mut egui::Ui, node: u64, p: &mut BlankParams, spec: PickSpec) {
    widgets::gen_format_row(ui, ("blank-format", node), &mut p.size, &mut p.inherit);
    ui.horizontal(|ui| {
        ui.add_sized([50.0, 16.0], egui::Label::new(egui::RichText::new("colour").small()));
        colorpicker::button(ui, (node, "blank-color"), &mut p.color, spec)
            .on_hover_text("colour and alpha (output is premultiplied)");
    });
    ui.weak("one colour across its own format — a source, like a Load");
}

/// The graph glyph: a flat disc in the node's colour.
pub fn glyph(painter: &Painter, c: Pos2, r: f32, fill: egui::Color32, stroke: Stroke) {
    painter.circle(c, r * 0.9, fill, stroke);
}

/// The node's own colour on its body in the graph, drawn over the glyph and
/// inside a rim of it: the rim keeps the type colour (and a black Blank
/// findable on a dark graph). `half`: the body's half size and `round` its
/// corner radius, so it fits both the disc and the boring slab. The colour
/// is drawn solid; its alpha is the panel's to show.
pub fn swatch(painter: &Painter, c: Pos2, half: egui::Vec2, round: f32, color: egui::Color32) {
    let inset = half.y * 0.2;
    painter.rect_filled(
        egui::Rect::from_center_size(c, (half - egui::Vec2::splat(inset)) * 2.0),
        round - inset,
        color,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::editor::{set_boring, EditorGraph, NodeEditor};
    use engine::graph::NodeKind;

    /// The real graph, round and boring: each Blank in its own colour.
    /// `cargo test -p app blank_graph_shot -- --ignored --nocapture`
    #[test]
    #[ignore = "needs a GPU adapter; writes target/blank-graph*.png to look at"]
    fn blank_graph_shot() {
        for boring in [false, true] {
            set_boring(boring);
            let mut g = EditorGraph::default();
            let colors = [
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [0.8, 0.02, 0.02],
                [0.02, 0.5, 0.06],
                [0.03, 0.1, 0.9],
                [0.2, 0.2, 0.2],
            ];
            for (i, [r, gr, b]) in colors.into_iter().enumerate() {
                let p = BlankParams { color: [r, gr, b, 1.0], ..Default::default() };
                let id = g.add(NodeKind::Blank(p), Pos2::new(i as f32 * 90.0 - 225.0, 0.0));
                g.node_mut(id).unwrap().disabled = i == 5;
            }
            let mut ed = NodeEditor::default();
            let mut slot = 0;
            let (mut sel, mut act, mut pin, mut rects) = (vec![3], vec![], vec![], vec![]);
            let name = if boring { "blank-graph-boring" } else { "blank-graph" };
            let out = crate::uishot::render(name, 720.0, 220.0, 2.0, 4, |ui, _| {
                ed.show(ui, &mut g, &mut sel, &mut act, &mut pin, &mut slot, &mut rects);
            });
            set_boring(false);
            if out.is_none() {
                eprintln!("SKIP: no adapter");
            }
        }
    }
}
