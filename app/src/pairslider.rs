//! A paired x/y slider: ONE track, one handle split across the middle —
//! the top half is x, the bottom half is y — and two number fields stacked
//! beside it, x over y.
//!
//! For values that are one idea with two axes (a blur's size across and
//! down, a glow's): almost always equal, sometimes deliberately not. Two
//! rows made the common case twice the work and hid the relation; a ratio
//! padlock still showed two rails. Here an equal pair IS one handle, and an
//! offset pair shows the gap between its halves.
//!
//! Deliberately egui-only (no `engine`, no `crate::`), like `rgbslider`, so
//! it can be lifted out whole; `widgets::size_rows` is the glue that gives
//! it a label, a key dot, locks, cables and the HUD drag-out.
//!
//! ## The gesture
//!
//! | held | moves |
//! |---|---|
//! | — | both, together — the offset between them survives |
//! | `G` | only the half you grabbed (top = x, bottom = y) |
//! | `S` | the spread: both apart (drag right) or together (left) about their midpoint |
//!
//! The same keys, the same meaning, as on the rgb slider (G peels off one
//! lane, S works the triple's spread), and read LIVE: release G mid-drag and
//! the same gesture goes back to moving both. The NUMBER FIELDS answer the
//! same keys when dragged; typing into one sets that one alone (typing is
//! already a precise act). The drag-rate keys (z/x/c/v/b/n) scale the throw,
//! as everywhere.
//!
//! Both values stop at `floor` (a size is never negative); moving both, the
//! pair stops when its lower half gets there, so the offset is never eaten.
//!
//! With `PairSpec::ratio` (a scale) a plain drag multiplies both by the
//! factor that moves the grabbed half, so 2:1 stays 2:1; G and S are the
//! same. A scale's floor is `f32::NEG_INFINITY`: below zero it flips.

use egui::{pos2, vec2, Color32, Id, Key, Rect, Sense, Stroke, Ui};

/// One number field's height; the two stack to the row's height.
pub const FIELD_H: f32 = 16.0;
/// The widget's natural height: two fields and the gap between them.
pub const NATURAL_H: f32 = FIELD_H * 2.0 + 2.0;
const NUM_W: f32 = 54.0;
const GAP: f32 = 4.0;
/// Each half of the handle is a half-disc of this radius.
const KNOB_R: f32 = 6.0;

/// What a drag moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Both,
    /// 0 = x, 1 = y.
    One(usize),
    Spread,
}

impl Mode {
    pub fn tag(self) -> &'static str {
        match self {
            Mode::Both => "x + y",
            Mode::One(0) => "x",
            Mode::One(_) => "y",
            Mode::Spread => "spread",
        }
    }
}

/// The held keys, as a mode for a grab on `half`. Same guard as the rgb
/// slider: a field being typed into owns the keyboard, and a chord (cmd+S
/// saves) is not a held axis key.
pub fn mode(ui: &Ui, half: usize) -> Mode {
    if ui.ctx().egui_wants_keyboard_input() {
        return Mode::Both;
    }
    let (g, s) = ui.input(|i| {
        let m = i.modifiers;
        if m.command || m.mac_cmd || m.ctrl || m.alt {
            return (false, false);
        }
        (i.key_down(Key::G), i.key_down(Key::S))
    });
    mode_of(g, s, half)
}

/// S wins over G: spreading is a gesture on the pair, and holding G as well
/// should not quietly turn it into a one-sided move.
pub fn mode_of(g: bool, s: bool, half: usize) -> Mode {
    if s {
        Mode::Spread
    } else if g {
        Mode::One(half.min(1))
    } else {
        Mode::Both
    }
}

/// Move the pair by `d` (value units) in `mode`, never below `floor` (a
/// value that already sits below it may rise but not fall further).
pub fn apply(v: [f32; 2], mode: Mode, d: f32, floor: f32) -> [f32; 2] {
    match mode {
        Mode::Both => {
            let low = v[0].min(v[1]);
            let d = d.max((floor - low).min(0.0));
            [v[0] + d, v[1] + d]
        }
        Mode::One(i) => {
            let mut o = v;
            o[i] = (v[i] + d).max(floor.min(v[i]));
            o
        }
        Mode::Spread => {
            // Each half moves by `d`, so the half you hold stays under the
            // hand. An equal pair opens with x going up: x is on top, and
            // "up" for the top half matches how the handle reads.
            let mid = (v[0] + v[1]) * 0.5;
            let half = (v[0] - v[1]).abs() * 0.5;
            let sign = if v[0] >= v[1] { 1.0 } else { -1.0 };
            let mut nh = (half + d).max(0.0);
            // Opening stops when the lower half reaches the floor (closing
            // is always allowed).
            if nh > half {
                nh = nh.min((mid - floor).max(half));
            }
            [mid + sign * nh, mid - sign * nh]
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairSpec {
    /// The track's span (soft: values may sit outside it).
    pub lo: f32,
    pub hi: f32,
    /// Neither value goes below this (`f32::NEG_INFINITY`: no floor, a
    /// scale that flips).
    pub floor: f32,
    pub decimals: usize,
    /// A plain drag scales both by ONE factor (the grabbed half's) instead
    /// of adding the same amount to each: a 2:1 scale stays 2:1. G and S
    /// are unchanged.
    pub ratio: bool,
}

/// [`apply`] for a widget: with `spec.ratio` a plain drag multiplies both
/// by what takes the grabbed `half` from where it is by `d`. A half at
/// (about) zero has no ratio to keep, so it moves both by `d` instead.
pub fn apply_spec(v: [f32; 2], mode: Mode, half: usize, d: f32, spec: &PairSpec) -> [f32; 2] {
    let h = half.min(1);
    if spec.ratio && mode == Mode::Both && v[h].abs() > 1e-4 {
        let f = (v[h] + d) / v[h];
        let o = [v[0] * f, v[1] * f];
        if o.iter().all(|x| *x >= spec.floor) {
            return o;
        }
    }
    apply(v, mode, d, spec.floor)
}

/// What the caller needs back. (`changed` and `mode` are for callers that
/// want them; `size_rows` compares values itself.)
#[allow(dead_code)]
pub struct PairResponse {
    pub changed: bool,
    pub dragging: bool,
    /// A ctrl-drag started on the track or a field: the caller spawns a HUD
    /// and no edit is applied.
    pub ctrl_drag: bool,
    /// The track (knob overhang included): where a caller floats the
    /// range's bound fields.
    pub track: egui::Response,
    /// The x and y number fields.
    pub fields: [egui::Response; 2],
    /// What the current (or next) grab moves.
    pub mode: Mode,
}

/// Where the widget last drew itself, for the self-tests: the track ends,
/// the centre line, and the two halves' x positions.
#[allow(dead_code)] // read by self-tests; none drives it yet
#[derive(Clone, Copy, Debug)]
pub struct Geom {
    pub track_x0: f32,
    pub track_x1: f32,
    pub cy: f32,
    pub knob_x: [f32; 2],
}

#[allow(dead_code)]
pub fn last_geom(ctx: &egui::Context, id_src: impl std::hash::Hash + std::fmt::Debug) -> Option<Geom> {
    ctx.data(|d| d.get_temp::<Geom>(Id::new("pairslider").with(id_src).with("geom")))
}

/// Draw the pair in the width left of `ui` minus `trailing` and handle the
/// gesture.
///
/// `live` false draws it read-only (a patch cable or a lock owns it).
/// `rate` is the held drag-rate factor (1 when none). `suppress` reverts
/// edits for the whole of a HUD drag-out gesture.
#[allow(clippy::too_many_arguments)]
pub fn show(
    ui: &mut Ui,
    id_src: impl std::hash::Hash + std::fmt::Debug,
    v: &mut [f32; 2],
    spec: PairSpec,
    trailing: f32,
    rate: Option<f32>,
    live: bool,
    suppress: bool,
) -> PairResponse {
    let id = Id::new("pairslider").with(id_src);
    let before = *v;
    let w = (ui.available_width() - trailing).max(NUM_W + GAP + 40.0);
    let (rect, _) = ui.allocate_exact_size(vec2(w, NATURAL_H), Sense::hover());
    let track_x0 = rect.min.x + KNOB_R;
    let track_x1 = rect.max.x - NUM_W - GAP - KNOB_R;
    let track_w = (track_x1 - track_x0).max(8.0);
    let cy = rect.center().y;
    let span = (spec.hi - spec.lo).max(1e-6);
    let pos_of = |val: f32| track_x0 + ((val - spec.lo) / span).clamp(0.0, 1.0) * track_w;
    let val_of = |x: f32| spec.lo + (x - track_x0) / track_w * span;
    let per_px = span / track_w * rate.unwrap_or(1.0);
    let ctrl = ui.input(|i| i.modifiers.ctrl || i.modifiers.command);
    let mut out_drag = false;
    let mut ctrl_drag = false;

    // The track: the whole strip, both halves of the row, is grabbable.
    let trect = Rect::from_min_max(
        pos2(track_x0 - KNOB_R, rect.min.y),
        pos2(track_x1 + KNOB_R, rect.max.y),
    );
    let tr = ui.interact(trect, id.with("track"), if live { Sense::drag() } else { Sense::hover() });
    let half_at = |y: f32| usize::from(y >= cy);
    let grab_id = id.with("grabbed");
    // Which half the hand is on: latched at the press for a drag (a hand
    // drifting across the centre line mid-drag must not switch halves),
    // the pointer's own half otherwise.
    if tr.drag_started() {
        if let Some(p) = tr.interact_pointer_pos() {
            ui.data_mut(|d| d.insert_temp(grab_id, half_at(p.y)));
        }
    }
    let hover_half = ui
        .ctx()
        .pointer_latest_pos()
        .map(|p| half_at(p.y))
        .unwrap_or(0);
    let half = if tr.dragged() {
        ui.data(|d| d.get_temp::<usize>(grab_id)).unwrap_or(hover_half)
    } else {
        hover_half
    };
    let mut mode = mode(ui, half);

    if live && tr.dragged() {
        out_drag = true;
        if ctrl {
            ctrl_drag = tr.drag_started();
        } else if !suppress {
            if tr.drag_started() {
                // Press away from the grabbed half: it jumps under the
                // pointer (carrying the other along, or not, per the mode),
                // as a plain slider's knob does. With a rate key held, or
                // spreading, nothing jumps — those are relative gestures.
                let p = tr.interact_pointer_pos().unwrap_or(trect.center());
                let hx = pos_of(v[half]);
                if rate.is_none() && mode != Mode::Spread && (p.x - hx).abs() > KNOB_R + 2.0 {
                    *v = apply_spec(*v, mode, half, val_of(p.x) - v[half], &spec);
                }
            } else {
                let d = tr.drag_delta().x * per_px;
                if d != 0.0 {
                    *v = apply_spec(*v, mode, half, d, &spec);
                }
            }
        }
    }

    // Number fields, x over y, at the right.
    let fx = rect.max.x - NUM_W;
    let mut fields = Vec::with_capacity(2);
    for i in 0..2 {
        let frect = Rect::from_min_size(
            pos2(fx, rect.min.y + i as f32 * (FIELD_H + 2.0)),
            vec2(NUM_W, FIELD_H),
        );
        let mut val = v[i];
        let was = val;
        // A child ui exactly over the field: `add_enabled_ui` would start
        // it at the cursor and push the row a gap wider per field.
        let r = ui.scope_builder(egui::UiBuilder::new().max_rect(frect), |ui| {
            if !live {
                ui.disable();
            }
            ui.add_sized(
                frect.size(),
                egui::DragValue::new(&mut val)
                    .update_while_editing(false)
                    .speed(per_px as f64)
                    .max_decimals(spec.decimals),
            )
        });
        let r = r.inner;
        if live && val != was && !suppress {
            if r.dragged() {
                if ctrl {
                    // Ctrl-drag on a field is the HUD gesture too.
                } else {
                    let m = self::mode(ui, i);
                    mode = m;
                    *v = apply_spec(*v, m, i, val - was, &spec);
                }
            } else {
                // Typed: exactly this value, this axis alone.
                v[i] = val;
            }
        }
        if r.dragged() {
            out_drag = true;
            if ctrl && r.drag_started() {
                ctrl_drag = true;
            }
        }
        fields.push(r);
    }

    // Paint: rail, the gap between the halves, the two half-discs.
    let shown = *v;
    let kx = [pos_of(shown[0]), pos_of(shown[1])];
    let vis = ui.visuals().clone();
    let rail_h = ui.spacing().slider_rail_height.max(4.0);
    let rail = Rect::from_min_max(
        pos2(track_x0 - KNOB_R * 0.5, cy - rail_h * 0.5),
        pos2(track_x1 + KNOB_R * 0.5, cy + rail_h * 0.5),
    );
    let p = ui.painter();
    p.rect_filled(rail, rail_h * 0.5, vis.widgets.inactive.bg_fill);
    let state = if !live {
        &vis.widgets.noninteractive
    } else if out_drag && !ctrl {
        &vis.widgets.active
    } else if tr.hovered() {
        &vis.widgets.hovered
    } else {
        &vis.widgets.inactive
    };
    // The spread, as a bar on the rail between the halves: an offset pair
    // shows its offset even where the two discs overlap.
    if (kx[0] - kx[1]).abs() > 0.5 {
        let (a, b) = (kx[0].min(kx[1]), kx[0].max(kx[1]));
        p.rect_filled(
            Rect::from_min_max(pos2(a, rail.min.y), pos2(b, rail.max.y)),
            rail_h * 0.5,
            state.fg_stroke.color.gamma_multiply(if mode == Mode::Spread { 0.9 } else { 0.45 }),
        );
    }
    let hot = |i: usize| -> bool {
        live && (tr.hovered() || out_drag)
            && match mode {
                Mode::Both | Mode::Spread => true,
                Mode::One(j) => j == i,
            }
    };
    for (i, &x) in kx.iter().enumerate() {
        let st = if hot(i) { state } else { &vis.widgets.inactive };
        let st = if live { st } else { &vis.widgets.noninteractive };
        half_disc(p, pos2(x, cy), KNOB_R, i == 0, st.bg_fill, st.fg_stroke);
    }
    // The centre line through the handle reads as "two halves" even when
    // the halves sit exactly on top of each other.
    for &x in &kx {
        p.line_segment(
            [pos2(x - KNOB_R, cy), pos2(x + KNOB_R, cy)],
            Stroke::new(1.0, vis.extreme_bg_color),
        );
    }
    // What a grab would move right now, while the hand is here.
    if live && (out_drag || ui.rect_contains_pointer(rect)) {
        p.text(
            pos2(track_x0 - KNOB_R, rect.min.y),
            egui::Align2::LEFT_TOP,
            mode.tag(),
            egui::FontId::proportional(9.0),
            if mode == Mode::Both { vis.weak_text_color() } else { vis.widgets.hovered.fg_stroke.color },
        );
    }

    ui.ctx().data_mut(|d| {
        d.insert_temp(id.with("geom"), Geom { track_x0, track_x1, cy, knob_x: kx })
    });
    if out_drag {
        claim_keys(ui.ctx());
    }
    if suppress || ctrl_drag {
        *v = before;
    }
    let fields: [egui::Response; 2] = match fields.try_into() {
        Ok(f) => f,
        Err(_) => unreachable!("two fields"),
    };
    PairResponse {
        changed: *v != before,
        dragging: out_drag,
        ctrl_drag,
        track: tr.on_hover_text(
            "x (top half) and y (bottom half) on one track\n\
             drag: both, keeping their offset\n\
             hold G: only the half you grab\n\
             hold S: spread them apart / together",
        ),
        fields,
        mode,
    }
}

/// Claim the keyboard while dragging, under the SAME key the rgb slider
/// uses (`rgbslider::grabbing` reads it), so G and S held mid-drag never
/// reach a pane's single-letter hotkeys.
fn claim_keys(ctx: &egui::Context) {
    let now = ctx.input(|i| i.time);
    ctx.data_mut(|d| d.insert_temp(Id::new("rgbslider-grab"), now));
}

/// A half-disc: the top half (flat side down) or the bottom one.
fn half_disc(p: &egui::Painter, c: egui::Pos2, r: f32, top: bool, fill: Color32, stroke: Stroke) {
    let n = 12;
    let s = if top { -1.0 } else { 1.0 };
    let pts: Vec<egui::Pos2> = (0..=n)
        .map(|k| {
            let a = std::f32::consts::PI * k as f32 / n as f32;
            pos2(c.x + r * a.cos(), c.y + s * r * a.sin())
        })
        .collect();
    p.add(egui::Shape::convex_polygon(pts, fill, stroke));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_keeps_the_offset() {
        assert_eq!(apply([10.0, 4.0], Mode::Both, 3.0, 0.0), [13.0, 7.0]);
    }

    #[test]
    fn both_stops_at_the_floor_without_eating_the_offset() {
        assert_eq!(apply([10.0, 4.0], Mode::Both, -9.0, 0.0), [6.0, 0.0]);
    }

    #[test]
    fn one_moves_alone() {
        assert_eq!(apply([10.0, 4.0], Mode::One(1), 2.0, 0.0), [10.0, 6.0]);
        assert_eq!(apply([10.0, 4.0], Mode::One(0), -20.0, 0.0), [0.0, 4.0]);
    }

    #[test]
    fn spread_opens_about_the_midpoint() {
        assert_eq!(apply([10.0, 10.0], Mode::Spread, 2.0, 0.0), [12.0, 8.0]);
        // y above x: opening keeps y on its side.
        assert_eq!(apply([8.0, 12.0], Mode::Spread, 1.0, 0.0), [7.0, 13.0]);
    }

    #[test]
    fn spread_closes_to_equal_and_no_further() {
        assert_eq!(apply([12.0, 8.0], Mode::Spread, -5.0, 0.0), [10.0, 10.0]);
    }

    #[test]
    fn spread_stops_when_the_lower_half_hits_the_floor() {
        assert_eq!(apply([6.0, 4.0], Mode::Spread, 10.0, 0.0), [10.0, 0.0]);
    }

    #[test]
    fn below_the_floor_may_rise_but_not_fall() {
        assert_eq!(apply([-2.0, 5.0], Mode::Both, -1.0, 0.0), [-2.0, 5.0]);
        assert_eq!(apply([-2.0, 5.0], Mode::Both, 1.0, 0.0), [-1.0, 6.0]);
    }

    #[test]
    fn ratio_keeps_the_proportion_and_flips() {
        let spec = PairSpec { lo: 0.0, hi: 4.0, floor: f32::NEG_INFINITY, decimals: 3, ratio: true };
        assert_eq!(apply_spec([2.0, 1.0], Mode::Both, 1, 1.0, &spec), [4.0, 2.0]);
        assert_eq!(apply_spec([2.0, 1.0], Mode::Both, 0, -4.0, &spec), [-2.0, -1.0]);
        // At zero there is no ratio: both move together.
        assert_eq!(apply_spec([0.0, 0.0], Mode::Both, 0, 0.5, &spec), [0.5, 0.5]);
        // G and S do not care.
        assert_eq!(apply_spec([2.0, 1.0], Mode::One(1), 1, 1.0, &spec), [2.0, 2.0]);
    }

    #[test]
    fn spread_wins_over_grab() {
        assert_eq!(mode_of(true, true, 0), Mode::Spread);
        assert_eq!(mode_of(true, false, 1), Mode::One(1));
        assert_eq!(mode_of(false, false, 1), Mode::Both);
    }
}
