//! The "you can move a slider's ends" hint. A parameter rail's range is
//! soft: shift-hover the rail and its two bounds appear as fields
//! (`widgets::range_edit`). Nobody finds that by accident, so the first
//! time a hand drags a rail hard against one of its ends a small note
//! pops up beside that end and says how. After that it comes back every
//! 20th push, until its "don't show this" box is ticked.
//!
//! The count and the opt-out are app prefs (`slider_hint_count`,
//! `slider_hint_off`). The widgets cannot reach the host's prefs, so the
//! state lives here in atomics: the host seeds it at launch ([`init`]) and
//! writes it back when it changes ([`take_dirty`]).

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use crate::theme;

static COUNT: AtomicU32 = AtomicU32::new(0);
static OFF: AtomicBool = AtomicBool::new(false);
static DIRTY: AtomicBool = AtomicBool::new(false);

/// Every how many pushes the hint comes back after the first.
const EVERY: u32 = 20;
/// A note nobody is touching goes away by itself after this long.
const LINGER: f64 = 12.0;
/// How far past the rail's end the pointer must be to count as pushing.
const PAST: f32 = 6.0;

/// Seed from prefs. `off` also stands it down for a whole run (suites).
pub fn init(count: u32, off: bool) {
    COUNT.store(count, Ordering::Relaxed);
    OFF.store(off, Ordering::Relaxed);
}

/// The state to save, once, after it changed: `(count, off)`.
pub fn take_dirty() -> Option<(u32, bool)> {
    DIRTY
        .swap(false, Ordering::Relaxed)
        .then(|| (COUNT.load(Ordering::Relaxed), OFF.load(Ordering::Relaxed)))
}

#[derive(Clone, Copy)]
struct Shown {
    /// The end of the rail it points at.
    at: egui::Pos2,
    /// Above the rail end on the right, mirrored on the left.
    right: bool,
    viewport: egui::ViewportId,
    since: f64,
    /// Becomes true once every button is up after it appeared: from then
    /// a press anywhere off the note dismisses it. (The drag that raised
    /// it is still down when it appears and must not close it.)
    armed: bool,
}

fn shown_id() -> egui::Id {
    egui::Id::new("slider-limit-hint")
}

/// Call every frame from a range-editable rail, AFTER the rail has
/// interacted. `values` are what the rail is showing (one, two or three
/// lanes); `dragging` is whether the rail itself is being dragged.
/// Counts at most once per drag, and draws the note when it is up.
pub fn rail(ui: &egui::Ui, rail: egui::Rect, dragging: bool, values: &[f32], (lo, hi): (f32, f32)) {
    let ctx = ui.ctx();
    let gesture = egui::Id::new("slider-limit-hint-gesture");
    let down = ctx.input(|i| i.pointer.any_down());
    if !down {
        ctx.data_mut(|d| d.remove::<bool>(gesture));
    }
    if dragging && !OFF.load(Ordering::Relaxed) {
        let px = ctx.input(|i| i.pointer.latest_pos()).map(|p| p.x);
        let eps = ((hi - lo).abs() * 1e-4).max(1e-6);
        let side = px.and_then(|x| {
            if x > rail.right() + PAST && values.iter().any(|v| *v >= hi - eps) {
                Some(true)
            } else if x < rail.left() - PAST && values.iter().any(|v| *v <= lo + eps) {
                Some(false)
            } else {
                None
            }
        });
        let counted = ctx.data(|d| d.get_temp::<bool>(gesture)).unwrap_or(false);
        if let (Some(right), false) = (side, counted) {
            ctx.data_mut(|d| d.insert_temp(gesture, true));
            let n = COUNT.load(Ordering::Relaxed);
            COUNT.store(n.saturating_add(1), Ordering::Relaxed);
            DIRTY.store(true, Ordering::Relaxed);
            if n % EVERY == 0 {
                let at = if right { rail.right_center() } else { rail.left_center() };
                let s = Shown {
                    at,
                    right,
                    viewport: ctx.viewport_id(),
                    since: ctx.input(|i| i.time),
                    armed: false,
                };
                ctx.data_mut(|d| d.insert_temp(shown_id(), s));
            }
        }
    }
    draw(ctx);
}

/// The note, once per pass, in the viewport it was raised in.
fn draw(ctx: &egui::Context) {
    let Some(mut s) = ctx.data(|d| d.get_temp::<Shown>(shown_id())) else {
        return;
    };
    if s.viewport != ctx.viewport_id() {
        return;
    }
    let pass = ctx.cumulative_pass_nr();
    let drawn_id = shown_id().with("pass");
    if ctx.data(|d| d.get_temp::<u64>(drawn_id)) == Some(pass) {
        return;
    }
    ctx.data_mut(|d| d.insert_temp(drawn_id, pass));

    let now = ctx.input(|i| i.time);
    let (down, pressed) = ctx.input(|i| (i.pointer.any_down(), i.pointer.any_pressed()));
    let mods = if cfg!(target_os = "macos") { "Cmd+Shift" } else { "Ctrl+Shift" };
    let w = 250.0;
    let pivot = if s.right { egui::Align2::RIGHT_BOTTOM } else { egui::Align2::LEFT_BOTTOM };
    let mut close = false;
    let mut never = false;
    let area = egui::Area::new(shown_id().with("area"))
        .order(egui::Order::Tooltip)
        .pivot(pivot)
        .fixed_pos(s.at - egui::vec2(0.0, 12.0))
        .constrain(true)
        .show(ctx, |ui| {
            egui::Frame::popup(ui.style()).stroke(egui::Stroke::new(1.0, theme::accent())).show(ui, |ui| {
                ui.set_max_width(w);
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("This end is only the slider's default range").strong());
                    if ui.small_button("x").on_hover_text("close").clicked() {
                        close = true;
                    }
                });
                ui.label(format!(
                    "Hold Shift over the slider and its ends turn into fields: drag or type \
                     them to change what it spans. {mods} over it keeps them open. \
                     Right-click an end to go back. You can also type any value into the box."
                ));
                let mut off = false;
                if ui.checkbox(&mut off, "don't show this").changed() && off {
                    never = true;
                }
            });
        });
    if never {
        OFF.store(true, Ordering::Relaxed);
        DIRTY.store(true, Ordering::Relaxed);
        close = true;
    }
    let hovered = ctx.pointer_latest_pos().is_some_and(|p| area.response.rect.contains(p));
    if s.armed && pressed && !hovered {
        close = true;
    }
    if !hovered && !down && now - s.since > LINGER {
        close = true;
    }
    if close {
        ctx.data_mut(|d| d.remove::<Shown>(shown_id()));
        return;
    }
    if hovered {
        s.since = now;
    }
    if !down {
        s.armed = true;
    }
    ctx.data_mut(|d| d.insert_temp(shown_id(), s));
    // Wake up to time it out even when nothing else is moving.
    ctx.request_repaint_after(std::time::Duration::from_millis(500));
}
