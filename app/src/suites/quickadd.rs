//! `--test-quickadd`: shift+Tab quick create, and its ctrl+Tab keyboard,
//! through raw input.
//! What it covers: docs/claude/testing.md.
use crate::*;

impl Gfx {
    pub(crate) fn drive_test_quickadd(&mut self, raw: &mut egui::RawInput) {
        let Some((stage, start)) = self.test.quickadd else { return };
        if start.elapsed() > std::time::Duration::from_secs(30) {
            println!("QUICKADD TEST FAIL: timeout at stage {stage}");
            std::process::exit(1);
        }
        let key = |raw: &mut egui::RawInput, k: egui::Key, down: bool, m: egui::Modifiers| {
            raw.events.push(egui::Event::Key {
                key: k,
                physical_key: None,
                pressed: down,
                repeat: false,
                modifiers: m,
            });
        };
        let none = egui::Modifiers::NONE;
        let ctrl = egui::Modifiers::CTRL;
        let shift = egui::Modifiers::SHIFT;
        let fail = |m: &str| -> ! {
            println!("QUICKADD TEST FAIL: {m}");
            std::process::exit(1);
        };
        let newest = |s: &Self, want: &dyn Fn(&NodeKind) -> bool| -> Option<u64> {
            s.egraph.nodes.iter().filter(|(_, n)| want(&n.kind)).map(|(id, _)| *id).max()
        };
        let count = |s: &Self| s.egraph.nodes.len();
        // Inside the graph panel, low and left: quick create only arms
        // over the graph.
        let pr = self.graph_panel_rect;
        let spot = egui::pos2(pr.min.x + 90.0, pr.max.y - 70.0);
        let next = stage + 1;
        match stage {
            // Let the layout settle, then put the pointer on the graph and
            // give the editor a pass to stamp its hover.
            0..=5 => {}
            6 => {
                raw.events.push(egui::Event::PointerMoved(spot));
                self.selected.clear();
            }
            7..=8 => {}
            // shift+Tab arms; it must not open the Tab search.
            9 => key(raw, egui::Key::Tab, true, shift),
            10 => key(raw, egui::Key::Tab, false, shift),
            11 => {
                if !keymap::quick_armed() {
                    fail("shift+Tab over the graph did not arm quick create");
                }
                if self.node_editor.test_search_open() {
                    fail("shift+Tab opened the Tab search too");
                }
                self.test.quickadd_n = count(self);
            }
            // G (shift released) adds a Grade, unwired: nothing selected.
            12 => {
                key(raw, egui::Key::G, true, none);
                raw.events.push(egui::Event::Text("g".into()));
            }
            13 => key(raw, egui::Key::G, false, none),
            14 => {}
            15 => {
                if keymap::quick_armed() {
                    fail("still armed after G");
                }
                if count(self) != self.test.quickadd_n + 1 {
                    fail(&format!(
                        "G should add exactly one node ({} -> {})",
                        self.test.quickadd_n,
                        count(self)
                    ));
                }
                let Some(g) = newest(self, &|k| matches!(k, NodeKind::Grade(_))) else {
                    fail("shift+Tab, G added no Grade")
                };
                if newest(self, &|_| true) != Some(g) {
                    fail("the node G added is not a Grade");
                }
                if self.selected != vec![g] {
                    fail("the new Grade should be selected after the add");
                }
                self.test.quickadd_n = count(self);
            }
            // Escape cancels — and is EATEN: over the graph a plain Escape
            // clears the selection, so the Grade must still be picked.
            16 => key(raw, egui::Key::Tab, true, shift),
            17 => key(raw, egui::Key::Tab, false, shift),
            18 => {
                if !keymap::quick_armed() {
                    fail("second shift+Tab did not arm");
                }
                key(raw, egui::Key::Escape, true, none);
            }
            19 => key(raw, egui::Key::Escape, false, none),
            20 => {}
            21 => {
                if keymap::quick_armed() {
                    fail("Escape did not cancel quick create");
                }
                if count(self) != self.test.quickadd_n {
                    fail("Escape added a node");
                }
                if self.selected.len() != 1 {
                    fail("Escape reached the graph (the selection was cleared)");
                }
            }
            // An unmapped key (J) cancels and adds nothing.
            22 => key(raw, egui::Key::Tab, true, shift),
            23 => key(raw, egui::Key::Tab, false, shift),
            24 => {
                key(raw, egui::Key::J, true, none);
                key(raw, egui::Key::J, false, none);
            }
            25 => {}
            26 => {
                if keymap::quick_armed() || count(self) != self.test.quickadd_n {
                    fail("an unmapped key should cancel and add nothing");
                }
            }
            // shift still held: shift+Tab, shift+B adds a Blur fed by the
            // selected Grade.
            27 => key(raw, egui::Key::Tab, true, shift),
            28 => {
                key(raw, egui::Key::Tab, false, shift);
                key(raw, egui::Key::B, true, shift);
            }
            29 => key(raw, egui::Key::B, false, shift),
            30 => {}
            31 => {
                let g = newest(self, &|k| matches!(k, NodeKind::Grade(_))).unwrap();
                let Some(b) = newest(self, &|k| matches!(k, NodeKind::Blur(_))) else {
                    fail("shift+Tab, shift+B added no Blur")
                };
                if count(self) != self.test.quickadd_n + 1 {
                    fail("shift+B should add exactly one node");
                }
                if self.egraph.input_of(b, 0) != Some(g) {
                    fail(&format!(
                        "the selected Grade should feed the new Blur (input 0 = {:?})",
                        self.egraph.input_of(b, 0)
                    ));
                }
                self.test.quickadd_n = count(self);
            }
            // ctrl+Tab opens the keyboard — not quick create, not the search.
            32 => key(raw, egui::Key::Tab, true, ctrl),
            33 => key(raw, egui::Key::Tab, false, ctrl),
            34..=36 => {}
            37 => {
                if !self.node_editor.test_quick_keys_open() {
                    fail("ctrl+Tab over the graph did not open quick create's keyboard");
                }
                if keymap::quick_armed() || self.node_editor.test_search_open() {
                    fail("ctrl+Tab armed quick create or opened the search");
                }
            }
            // Click J's cap: the search opens to pick its node.
            38 => {
                let Some((r, clip)) = widgets::noted_rect(&self.egui_ctx, keymap::quick_cap_id(egui::Key::J))
                else {
                    fail("the keyboard drew no J cap")
                };
                if !clip.contains(r.center()) {
                    fail("J's cap is clipped out of sight");
                }
                let p = r.center();
                raw.events.push(egui::Event::PointerMoved(p));
                raw.events.push(egui::Event::PointerButton {
                    pos: p,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: none,
                });
                // Released in the SAME pass: an unpaced (or throttled)
                // loop can take longer than egui's click window between
                // two passes, and a slow press reads as no click.
                raw.events.push(egui::Event::PointerButton {
                    pos: p,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: none,
                });
            }
            39..=41 => {}
            42 => {
                if !self.node_editor.test_search_open() {
                    fail("clicking a cap did not open the search");
                }
                raw.events.push(egui::Event::Text("blur".into()));
            }
            43 => {}
            44 => key(raw, egui::Key::Enter, true, none),
            45 => key(raw, egui::Key::Enter, false, none),
            46..=47 => {}
            48 => {
                let j = keymap::quick_map().into_iter().find(|(k, _)| *k == egui::Key::J).map(|(_, l)| l);
                if j.as_deref() != Some("Blur") {
                    fail(&format!("picking Blur for J left J = {j:?}"));
                }
                if self.node_editor.test_search_open() || !self.node_editor.test_quick_keys_open() {
                    fail("after the pick the search should close and the keyboard stay");
                }
                if count(self) != self.test.quickadd_n {
                    fail("assigning a key added a node");
                }
                key(raw, egui::Key::Escape, true, none);
            }
            49 => key(raw, egui::Key::Escape, false, none),
            50..=51 => {}
            52 => {
                if self.node_editor.test_quick_keys_open() {
                    fail("Escape did not close the keyboard");
                }
                raw.events.push(egui::Event::PointerMoved(spot));
            }
            53..=55 => {}
            // The new key works: shift+Tab, J adds a Blur.
            56 => key(raw, egui::Key::Tab, true, shift),
            57 => key(raw, egui::Key::Tab, false, shift),
            58 => {
                if !keymap::quick_armed() {
                    fail("shift+Tab did not arm after the keyboard closed");
                }
                key(raw, egui::Key::J, true, none);
            }
            59 => key(raw, egui::Key::J, false, none),
            60 => {}
            61 => {
                if count(self) != self.test.quickadd_n + 1 {
                    fail("shift+Tab, J should add exactly one node");
                }
                if !newest(self, &|_| true).is_some_and(|id| {
                    matches!(self.egraph.node(id).map(|n| &n.kind), Some(NodeKind::Blur(_)))
                }) {
                    fail("J (assigned Blur on the keyboard) did not add a Blur");
                }
                println!(
                    "QUICKADD TEST PASS: shift+Tab arms without opening the search, G adds a \
                     Grade, Escape and an unmapped key cancel (Escape eaten), shift held + B \
                     adds a Blur fed by the selection; ctrl+Tab opens the keyboard, a cap \
                     click + search assigns Blur to J, Escape closes it, and J then adds a Blur"
                );
                std::process::exit(0);
            }
            _ => {}
        }
        self.test.quickadd = Some((next, start));
    }
}
