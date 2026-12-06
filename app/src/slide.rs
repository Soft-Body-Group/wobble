//! Sliding a node ALONG the graph (hold `C` + drag): the wiring is locked,
//! the node rides the wires like a rail, and whichever wire it is on is the
//! one it is spliced into. Each node it passes jumps into the spot it left,
//! so the layout's slots stay put and only the order changes. Pure graph work; `editor` supplies the wire
//! shapes (what is drawn is what is ridden) and the pointer.

use std::collections::{BTreeSet, HashMap};

use egui::{Pos2, Vec2};
use engine::graph::{NodeKind, PortKind};

use crate::doc::graph::{reaches, EditorGraph};

/// The wiring, without the nodes: what a slide restores and rewrites.
#[derive(Clone, PartialEq)]
struct Wires {
    edges: Vec<(u64, usize, u64)>,
    edge_out: HashMap<(u64, usize), u32>,
    hidden: BTreeSet<(u64, usize)>,
}

impl Wires {
    fn of(g: &EditorGraph) -> Self {
        Self { edges: g.edges.clone(), edge_out: g.edge_out.clone(), hidden: g.hidden_wires.clone() }
    }

    fn put(&self, g: &mut EditorGraph) {
        g.edges.clone_from(&self.edges);
        g.edge_out.clone_from(&self.edge_out);
        g.hidden_wires.clone_from(&self.hidden);
    }
}

/// Where a node can be put: back where it was, into these wires (all off one
/// output), or after a node nothing follows.
#[derive(Clone, PartialEq, Debug)]
enum Spot {
    Home,
    Into { src: u64, out: u32, dsts: Vec<(u64, usize)> },
    End { src: u64, out: u32 },
}

struct Rail {
    spot: Spot,
    /// Taken instead while the node is within this arc length of the start:
    /// where a source's wires part, the node goes above the parting.
    trunk: Option<(Spot, f32)>,
    pts: Vec<Pos2>,
    /// The nodes the rail touches: rails that share one are neighbours.
    ends: Vec<u64>,
    /// How close to either end the node may stand.
    margin: f32,
}

pub(crate) struct Slide {
    pub node: u64,
    chain_in: usize,
    chain_out: u32,
    /// Pointer to node centre at the press.
    grab: Vec2,
    home: Wires,
    home_kind: NodeKind,
    /// The graph with the node lifted out of its chain.
    lifted: Wires,
    lifted_g: EditorGraph,
    parent: u64,
    /// The slot the node left, which the next node it passes takes, and
    /// which it lands in when let go.
    vacant: Pos2,
    /// Every hop so far was along one chain, so `vacant` is where it goes.
    slotted: bool,
    /// Who left `vacant` (none: the node itself, at home).
    vacated_by: Option<u64>,
    /// Its neighbours at home: the parent, and what it fed.
    home_near: Vec<u64>,
    /// Nodes that are not drawn: never moved.
    skip: BTreeSet<u64>,
    /// Nodes jumped this update, with how far (for the editor's glide).
    pub jumped: Vec<(u64, Vec2)>,
    rails: Vec<Rail>,
    at: usize,
    spot: Spot,
    /// The wiring as this slide last left it. Anything else (an undo, a
    /// script) changing it mid-drag ends the slide rather than losing that.
    wrote: Wires,
}

/// The input a node's chain runs through, and the output that carries on:
/// the one a bypass would pass, as long as both are the same pipe.
fn chain_ports(g: &EditorGraph, id: u64) -> Option<(usize, u32)> {
    let k = &g.node(id)?.kind;
    if crate::breakout::is_bar(k) || matches!(k, NodeKind::LoopIn | NodeKind::LoopOut { .. }) {
        return None;
    }
    if k.output_count() == 0 {
        return None;
    }
    let gives = k.output_kind_at(0);
    let ok = |i: usize| {
        g.input_of(id, i).is_some() && !g.is_hidden(id, i) && k.input_kind(i) == gives && !k.is_side_input(i)
    };
    let by = k.bypass_input();
    let i = if ok(by) { by } else { (0..k.input_count()).find(|i| ok(*i))? };
    let out = if g.is_dot(id) { g.out_of(id, i) } else { 0 };
    Some((i, out))
}

/// The pipe output `out` of `src` puts on a wire.
fn pipe(g: &EditorGraph, src: u64, out: u32) -> Option<PortKind> {
    let k = &g.node(src)?.kind;
    Some(k.output_kind_at(if g.is_dot(src) { 0 } else { out as usize }))
}

/// Would a node of `kind`, spliced into a wire of `wire`, hand on the same
/// pipe it took?
fn carries(kind: &NodeKind, chain_in: usize, wire: PortKind) -> bool {
    if matches!(kind, NodeKind::Dot { .. }) {
        return true;
    }
    if kind.follows_pipe(chain_in) && matches!(wire, PortKind::Image | PortKind::Mask) {
        let mut k = kind.clone();
        k.set_matte_mode(wire == PortKind::Mask);
        return k.output_kind_at(0) == wire;
    }
    kind.input_kind(chain_in) == wire && kind.output_kind_at(0) == wire
}

/// Arc length along a polyline to the point nearest `q`, with its distance.
fn project(pts: &[Pos2], q: Pos2) -> (f32, f32) {
    let (mut best, mut s) = ((0.0, f32::MAX), 0.0);
    for w in pts.windows(2) {
        let d = w[1] - w[0];
        let len = d.length();
        let t = if len > 1e-6 { ((q - w[0]).dot(d) / (len * len)).clamp(0.0, 1.0) } else { 0.0 };
        let dist = (w[0] + d * t).distance(q);
        if dist < best.1 {
            best = (s + t * len, dist);
        }
        s += len;
    }
    best
}

fn length(pts: &[Pos2]) -> f32 {
    pts.windows(2).map(|w| w[0].distance(w[1])).sum()
}

fn point_at(pts: &[Pos2], mut s: f32) -> Pos2 {
    for w in pts.windows(2) {
        let len = w[0].distance(w[1]);
        if s <= len && len > 1e-6 {
            return w[0] + (w[1] - w[0]) * (s / len);
        }
        s -= len;
    }
    pts.last().copied().unwrap_or_default()
}

impl Slide {
    /// Pick `id` up. `path(dst, input, src, out)` is that wire as drawn, and
    /// `exit(src, out)` the stretch below an output nothing takes, both in
    /// graph units; `radius` is a node's at size 1; `usable` leaves out nodes
    /// that are not drawn. `None` when no chain runs through the node.
    pub fn begin(
        g: &EditorGraph,
        id: u64,
        press: Pos2,
        radius: f32,
        usable: impl Fn(u64) -> bool,
        path: impl Fn(u64, usize, u64, u32) -> Vec<Pos2>,
        exit: impl Fn(u64, u32) -> Vec<Pos2>,
    ) -> Option<Self> {
        let (chain_in, chain_out) = chain_ports(g, id)?;
        let node = g.node(id)?;
        let (parent, parent_out) = (g.input_of(id, chain_in)?, g.out_of(id, chain_in));
        // Who the chain goes on to. A hidden (patched) wire asked for THIS
        // node, so it stays on it, as do its other outputs.
        let consumers: Vec<(u64, usize)> = g
            .edges
            .iter()
            .filter(|(d, i, s)| *s == id && !g.is_hidden(*d, *i) && g.out_of(*d, *i) == chain_out)
            .map(|(d, i, _)| (*d, *i))
            .collect();
        let wire = pipe(g, parent, parent_out)?;
        let gives = pipe(g, id, chain_out)?;
        if wire != gives {
            return None;
        }
        let mut b = g.clone();
        for (d, i) in &consumers {
            b.connect_out(*d, *i, parent, parent_out);
        }
        b.disconnect_input(id, chain_in);

        let home = node.pos;
        let mut rails = Vec::new();
        // Home: the two wires the node stands on now, so nothing jumps at
        // the press.
        let up = path(id, chain_in, parent, parent_out);
        let join = |tail: Vec<Pos2>| {
            let mut p = up.clone();
            p.push(home);
            p.extend(tail);
            p
        };
        let home_s = length(&join(Vec::new()));
        let siblings = |b: &EditorGraph, src: u64, out: u32| -> Vec<(u64, usize)> {
            b.edges
                .iter()
                .filter(|(d, i, s)| *s == src && !b.is_hidden(*d, *i) && b.out_of(*d, *i) == out && usable(*d))
                .map(|(d, i, _)| (*d, *i))
                .collect()
        };
        let takes = |d: u64, i: usize, k: PortKind| {
            b.node(d).is_some_and(|n| {
                if n.kind.follows_pipe(i) { n.kind.input_kind(i) == k } else { n.kind.accepts(i, k) }
            })
        };
        // The wires of one output that the node may go into: not one that
        // would close a loop through its other ports.
        let open = |src: u64, out: u32| -> Vec<(u64, usize)> {
            let Some(k) = pipe(&b, src, out) else { return Vec::new() };
            if src == id || !usable(src) || !carries(&node.kind, chain_in, k) || reaches(&b, src, id) {
                return Vec::new();
            }
            siblings(&b, src, out)
                .into_iter()
                .filter(|(d, i)| *d != id && takes(*d, *i, k) && !reaches(&b, id, *d))
                .collect()
        };
        let home_trunk = {
            let all = open(parent, parent_out);
            (all.iter().any(|w| !consumers.contains(w)) && consumers.iter().all(|w| all.contains(w)))
                .then(|| (Spot::Into { src: parent, out: parent_out, dsts: all }, 0.6 * home_s))
        };
        if consumers.is_empty() {
            rails.push(Rail { spot: Spot::Home, trunk: home_trunk.clone(), pts: join(Vec::new()), ends: vec![parent], margin: 0.0 });
        }
        for (d, i) in &consumers {
            rails.push(Rail {
                spot: Spot::Home,
                trunk: home_trunk.clone(),
                pts: join(path(*d, *i, id, chain_out)),
                ends: vec![parent, *d],
                margin: 0.0,
            });
        }
        let mut outs: Vec<(u64, u32)> = b.edges.iter().map(|(d, i, s)| (*s, b.out_of(*d, *i))).collect();
        outs.sort_unstable();
        outs.dedup();
        let margin = |other: u64| {
            let o = b.node(other).map_or(1.0, |n| n.size);
            radius * (node.size + 0.25 * o)
        };
        for (src, out) in outs {
            let all = open(src, out);
            for &(d, i) in &all {
                if consumers.contains(&(d, i)) {
                    continue;
                }
                let pts = path(d, i, src, out);
                let len = length(&pts);
                let trunk = (all.len() > 1)
                    .then(|| (Spot::Into { src, out, dsts: all.clone() }, 0.35 * len));
                rails.push(Rail {
                    spot: Spot::Into { src, out, dsts: vec![(d, i)] },
                    trunk,
                    pts,
                    ends: vec![src, d],
                    margin: margin(src).max(margin(d)),
                });
            }
        }
        // Below the last node of a chain.
        for (src, n) in &b.nodes {
            let src = *src;
            let out = if b.is_dot(src) && b.input_of(src, 0).is_some() { b.out_of(src, 0) } else { 0 };
            if src == id
                || !usable(src)
                || (src == parent && consumers.is_empty())
                || n.kind.output_count() == 0
                || crate::breakout::is_bar(&n.kind)
                || !siblings(&b, src, out).is_empty()
                || reaches(&b, src, id)
                || !pipe(&b, src, out).is_some_and(|k| carries(&node.kind, chain_in, k))
            {
                continue;
            }
            rails.push(Rail {
                spot: Spot::End { src, out },
                trunk: None,
                pts: exit(src, out),
                ends: vec![src],
                margin: margin(src),
            });
        }
        // Start on the branch under the hand.
        let at = rails
            .iter()
            .enumerate()
            .filter(|(_, r)| r.spot == Spot::Home)
            .min_by(|a, b| project(&a.1.pts, press).1.total_cmp(&project(&b.1.pts, press).1))
            .map(|(k, _)| k)?;
        let home_wires = Wires::of(g);
        let skip = g.nodes.keys().copied().filter(|n| !usable(*n)).collect();
        Some(Self {
            node: id,
            chain_in,
            chain_out,
            grab: home - press,
            wrote: home_wires.clone(),
            home: home_wires,
            home_kind: node.kind.clone(),
            lifted: Wires::of(&b),
            lifted_g: b,
            parent,
            vacant: home,
            slotted: true,
            vacated_by: None,
            home_near: std::iter::once(parent).chain(consumers.iter().map(|c| c.0)).collect(),
            skip,
            jumped: Vec::new(),
            rails,
            at,
            spot: Spot::Home,
        })
    }

    /// The pointer is at `p` (graph units): ride there, rewiring when that is
    /// another wire. `stick` is how much nearer a wire must be to be taken.
    /// False when the graph changed under the slide and it must end.
    pub fn update(&mut self, g: &mut EditorGraph, p: Pos2, stick: f32) -> bool {
        if g.node(self.node).is_none() || Wires::of(g) != self.wrote {
            return false;
        }
        let want = p + self.grab;
        // Only from a wire to one that meets it: the node cannot hop across
        // to a branch that merely passes close by. Two nodes at a time, so a
        // tight bend does not strand it.
        for _ in 0..self.rails.len() {
            let here = &self.rails[self.at];
            let mut near = here.ends.clone();
            for r in &self.rails {
                if r.ends.iter().any(|e| here.ends.contains(e)) {
                    near.extend(&r.ends);
                }
            }
            let d0 = project(&here.pts, want).1;
            let best = self
                .rails
                .iter()
                .enumerate()
                .filter(|(_, r)| r.ends.iter().any(|e| near.contains(e)))
                .map(|(k, r)| (k, project(&r.pts, want).1))
                .min_by(|a, b| a.1.total_cmp(&b.1));
            match best {
                Some((k, d)) if k != self.at && d + stick < d0 => self.at = k,
                _ => break,
            }
        }
        let r = &self.rails[self.at];
        let (s, len) = (project(&r.pts, want).0, length(&r.pts));
        let spot = match &r.trunk {
            Some((t, until)) if s < *until => t.clone(),
            _ => r.spot.clone(),
        };
        let (lo, hi) = match spot {
            Spot::End { .. } => (r.margin.min(len), len),
            _ if 2.0 * r.margin > len => (len * 0.5, len * 0.5),
            _ => (r.margin, len - r.margin),
        };
        let pos = point_at(&r.pts, s.clamp(lo, hi));
        if let Some(n) = g.node_mut(self.node) {
            n.pos = pos;
        }
        if spot != self.spot {
            self.pass(g, &spot);
            self.put(g, spot);
        }
        true
    }

    /// The node above a spot: where the node is spliced in below.
    fn upper(&self, spot: &Spot) -> u64 {
        match spot {
            Spot::Home => self.parent,
            Spot::Into { src, .. } | Spot::End { src, .. } => *src,
        }
    }

    /// Moving from the current spot to `to`: every node passed on the way
    /// takes the vacant slot, nearest first, and leaves its own.
    fn pass(&mut self, g: &mut EditorGraph, to: &Spot) {
        let (from, onto) = (self.upper(&self.spot), self.upper(to));
        if from == onto {
            return;
        }
        let passed = if let Some(mut p) = path_up(&self.lifted_g, onto, from) {
            p.reverse(); // down the chain: the first passed is the highest
            p
        } else if let Some(p) = path_up(&self.lifted_g, from, onto) {
            p // up the chain: the first passed is the lowest
        } else {
            // A jump between branches: no order to swap along.
            self.slotted = false;
            return;
        };
        for x in passed {
            if g.is_dot(x) || self.skip.contains(&x) {
                continue;
            }
            if let Some(n) = g.node_mut(x) {
                let was = n.pos;
                n.pos = self.vacant;
                self.vacant = was;
                self.vacated_by = Some(x);
                self.jumped.push((x, was - n.pos));
            }
        }
    }

    fn put(&mut self, g: &mut EditorGraph, spot: Spot) {
        if let Some(n) = g.node_mut(self.node) {
            // Its pipe as it was; `connect_out` re-types it for a new one.
            n.kind.set_matte_mode(self.home_kind.matte_mode());
        }
        match &spot {
            Spot::Home => self.home.put(g),
            Spot::Into { src, out, dsts } => {
                self.lifted.put(g);
                self.feed(g, *src, *out);
                let mine = if g.is_dot(self.node) { *out } else { self.chain_out };
                for (d, i) in dsts {
                    g.connect_out(*d, *i, self.node, mine);
                }
            }
            Spot::End { src, out } => {
                self.lifted.put(g);
                self.feed(g, *src, *out);
            }
        }
        self.wrote = Wires::of(g);
        self.spot = spot;
    }

    fn feed(&self, g: &mut EditorGraph, src: u64, out: u32) {
        g.connect_out(self.node, self.chain_in, src, out);
        // A dot wears its source's pipe before anything is wired to it.
        if let (true, Some(k)) = (g.is_dot(self.node), pipe(g, src, out)) {
            if let Some(n) = g.node_mut(self.node) {
                n.kind = NodeKind::dot(k);
            }
        }
    }

    /// Let go. A node that ended between two nodes of one backdrop joins it;
    /// one that left its backdrop's nodes behind leaves the backdrop.
    pub fn finish(mut self, g: &mut EditorGraph) -> Vec<(u64, Vec2)> {
        // Into the slot it left (unless it crossed between branches, where
        // that slot means nothing): the layout keeps its places.
        if self.lands() {
            if let Some(n) = g.node_mut(self.node) {
                self.jumped.push((self.node, n.pos - self.vacant));
                n.pos = self.vacant;
            }
        }
        let jumps = std::mem::take(&mut self.jumped);
        let around: Vec<u64> = match &self.spot {
            Spot::Home => return jumps,
            Spot::Into { src, dsts, .. } => std::iter::once(*src).chain(dsts.iter().map(|d| d.0)).collect(),
            Spot::End { src, .. } => vec![*src],
        };
        let join = g.groups.iter().find(|b| around.iter().all(|n| b.members.contains(n))).map(|b| b.id);
        match join {
            Some(id) => g.adopt_into_group(id, &[self.node]),
            None => {
                for b in &mut g.groups {
                    if !around.iter().any(|n| b.members.contains(n)) {
                        b.members.retain(|m| *m != self.node);
                    }
                }
                g.prune_groups();
            }
        }
        jumps
    }

    /// Where it lands when let go, for drawing.
    pub fn landing(&self) -> Option<Pos2> {
        self.lands().then_some(self.vacant)
    }

    /// Is the free slot beside where the node is now? Not once it has gone
    /// off down another branch, where that slot means nothing.
    fn lands(&self) -> bool {
        let near: Vec<u64> = match &self.spot {
            Spot::Home => return true,
            Spot::Into { src, dsts, .. } => std::iter::once(*src).chain(dsts.iter().map(|d| d.0)).collect(),
            Spot::End { src, .. } => vec![*src],
        };
        self.slotted
            && match self.vacated_by {
                Some(x) => near.contains(&x),
                None => near.first().is_some_and(|u| self.home_near.contains(u))
                    && near.iter().skip(1).all(|d| self.home_near.contains(d)),
            }
    }

    /// The glides to start: (node, offset from its new place).
    pub fn take_jumps(&mut self) -> Vec<(u64, Vec2)> {
        std::mem::take(&mut self.jumped)
    }
}

/// The nodes from `from` up the wires to `to`: `from` first, `to` left out.
/// `None` when `to` is not upstream of `from`.
fn path_up(g: &EditorGraph, from: u64, to: u64) -> Option<Vec<u64>> {
    let mut back: HashMap<u64, u64> = HashMap::new();
    let mut queue = std::collections::VecDeque::from([from]);
    while let Some(at) = queue.pop_front() {
        if at == to {
            let mut out = Vec::new();
            let mut cur = back.get(&to).copied();
            while let Some(c) = cur {
                out.push(c);
                cur = back.get(&c).copied();
            }
            out.reverse();
            return Some(out);
        }
        for (d, _, s) in &g.edges {
            if *d == at && *s != from && !back.contains_key(s) {
                back.insert(*s, at);
                queue.push_back(*s);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::graph::PortKind;

    fn add(g: &mut EditorGraph, k: NodeKind, x: f32, y: f32) -> u64 {
        g.add(k, Pos2::new(x, y))
    }

    fn grade() -> NodeKind {
        NodeKind::Grade(Default::default())
    }

    fn empty() -> EditorGraph {
        let mut g = EditorGraph::default();
        g.nodes.clear();
        g.edges.clear();
        g.next_id = 1;
        g
    }

    fn begin(g: &EditorGraph, id: u64) -> Option<Slide> {
        let at = |n: u64| g.node(n).unwrap().pos;
        Slide::begin(
            g,
            id,
            at(id),
            24.0,
            |_| true,
            |d, _, s, _| vec![at(s), at(d)],
            |s, _| vec![at(s), at(s) + Vec2::new(0.0, 160.0)],
        )
    }

    /// Read 0 -> a -> b -> c, 200 apart down a column.
    fn chain() -> (EditorGraph, [u64; 4]) {
        let mut g = empty();
        let r = add(&mut g, NodeKind::read(0, ""), 0.0, 0.0);
        let a = add(&mut g, grade(), 0.0, 200.0);
        let b = add(&mut g, NodeKind::Gamma(Default::default()), 0.0, 400.0);
        let c = add(&mut g, grade(), 0.0, 600.0);
        g.connect(a, 0, r);
        g.connect(b, 0, a);
        g.connect(c, 0, b);
        (g, [r, a, b, c])
    }

    #[test]
    fn down_the_chain_and_back() {
        let (mut g, [r, a, b, c]) = chain();
        let before = g.clone();
        let mut s = begin(&g, a).unwrap();
        assert!(s.update(&mut g, Pos2::new(40.0, 200.0), 1.0));
        assert_eq!(g.node(a).unwrap().pos, Pos2::new(0.0, 200.0), "it keeps to the wire");
        assert!(g == before, "unmoved, nothing rewires");
        let at = |g: &EditorGraph, n: u64| g.node(n).unwrap().pos.y;
        assert!(s.update(&mut g, Pos2::new(40.0, 500.0), 1.0));
        assert_eq!((g.input_of(b, 0), g.input_of(a, 0), g.input_of(c, 0)), (Some(r), Some(b), Some(a)));
        assert_eq!((at(&g, b), at(&g, c)), (200.0, 600.0), "b passed: it takes a's spot");
        assert_eq!(s.take_jumps(), vec![(b, Vec2::new(0.0, 200.0))]);
        assert!(s.update(&mut g, Pos2::new(0.0, 700.0), 1.0));
        assert_eq!((g.input_of(c, 0), g.input_of(a, 0)), (Some(b), Some(c)), "past the last node");
        assert_eq!((at(&g, b), at(&g, c), at(&g, r)), (200.0, 400.0, 0.0));
        assert_eq!(s.landing(), Some(Pos2::new(0.0, 600.0)));
        assert!(s.update(&mut g, Pos2::new(0.0, 200.0), 1.0));
        assert!(g == before, "back home is exactly as it was, places too");
    }

    #[test]
    fn the_last_node_slides_up() {
        let (mut g, [_, a, b, c]) = chain();
        let mut s = begin(&g, c).unwrap();
        s.update(&mut g, Pos2::new(0.0, 300.0), 1.0);
        assert_eq!((g.input_of(c, 0), g.input_of(b, 0)), (Some(a), Some(c)));
        assert!(!g.edges.iter().any(|e| e.2 == b));
        assert_eq!(g.node(b).unwrap().pos.y, 600.0, "b dropped into c's spot");
        s.finish(&mut g);
        assert_eq!(g.node(c).unwrap().pos.y, 400.0, "c lands in b's");
    }

    /// A fork: into one branch low down, above the fork near its source.
    #[test]
    fn a_fork_is_one_branch_or_the_trunk() {
        let mut g = empty();
        let r = add(&mut g, NodeKind::read(0, ""), 0.0, 0.0);
        let l = add(&mut g, grade(), -200.0, 400.0);
        let m = add(&mut g, grade(), 200.0, 400.0);
        let n = add(&mut g, grade(), -200.0, 600.0);
        g.connect(l, 0, r);
        g.connect(m, 0, r);
        g.connect(n, 0, l);
        let mut s = begin(&g, n).unwrap();
        s.update(&mut g, Pos2::new(-120.0, 240.0), 1.0);
        assert_eq!((g.input_of(n, 0), g.input_of(l, 0), g.input_of(m, 0)), (Some(r), Some(n), Some(r)));
        s.update(&mut g, Pos2::new(-30.0, 60.0), 1.0);
        assert_eq!((g.input_of(n, 0), g.input_of(l, 0), g.input_of(m, 0)), (Some(r), Some(n), Some(n)));
        s.update(&mut g, Pos2::new(120.0, 240.0), 1.0);
        assert_eq!((g.input_of(n, 0), g.input_of(l, 0), g.input_of(m, 0)), (Some(r), Some(r), Some(n)));
        assert_eq!(g.node(l).unwrap().pos, Pos2::new(-200.0, 600.0), "l went back down when n went up past it");
        let at = g.node(n).unwrap().pos;
        s.finish(&mut g);
        assert_eq!(g.node(n).unwrap().pos, at, "across branches it stays where it is let go");
    }

    /// A node feeding two keeps feeding both while it stays put, and both
    /// heal when it leaves.
    #[test]
    fn a_node_that_fans_out_heals_both() {
        let mut g = empty();
        let r = add(&mut g, NodeKind::read(0, ""), 0.0, 0.0);
        let n = add(&mut g, grade(), 0.0, 200.0);
        let l = add(&mut g, grade(), -200.0, 400.0);
        let m = add(&mut g, grade(), 200.0, 400.0);
        g.connect(n, 0, r);
        g.connect(l, 0, n);
        g.connect(m, 0, n);
        let before = g.clone();
        let mut s = begin(&g, n).unwrap();
        s.update(&mut g, Pos2::new(50.0, 250.0), 1.0);
        assert!(g.edges == before.edges);
        s.update(&mut g, Pos2::new(200.0, 520.0), 1.0);
        assert_eq!((g.input_of(l, 0), g.input_of(m, 0), g.input_of(n, 0)), (Some(r), Some(r), Some(m)));
    }

    /// Never into its own loop: past a node its mask comes from.
    #[test]
    fn it_stops_where_its_mask_would_loop() {
        let (mut g, [r, a, b, c]) = chain();
        // A matte keyed off c masks... d, below c.
        let k = add(&mut g, NodeKind::ToMatte(Default::default()), 200.0, 600.0);
        g.connect(k, 0, b);
        let d = add(&mut g, grade(), 0.0, 800.0);
        g.connect(d, 0, c);
        let mask = g.node(d).unwrap().kind.mask_input().unwrap();
        g.connect(d, mask, k);
        let mut s = begin(&g, d).unwrap();
        for y in [700.0, 500.0, 300.0, 100.0] {
            s.update(&mut g, Pos2::new(0.0, y), 1.0);
            assert!(!g.edges.iter().any(|(x, _, src)| reaches(&g, *src, *x)), "a loop at y {y}");
        }
        assert_eq!(g.input_of(a, 0), Some(r));
        assert_eq!(g.input_of(b, 0), Some(a), "it got no further up than below b");
    }

    /// Its pipe is the one it is in: a follower taken onto a matte wire turns
    /// matte, and back again at home. A dot takes any.
    #[test]
    fn the_pipe_follows() {
        for dot in [false, true] {
            let mut g = empty();
            let r = add(&mut g, NodeKind::read(0, ""), 0.0, 0.0);
            let n = add(&mut g, if dot { NodeKind::dot(PortKind::Image) } else { grade() }, 0.0, 200.0);
            let k = add(&mut g, NodeKind::ToMatte(Default::default()), 0.0, 400.0);
            let i = add(&mut g, NodeKind::Gamma(Default::default()), 0.0, 600.0);
            g.connect(n, 0, r);
            g.connect(k, 0, n);
            g.connect(i, 0, k);
            let before = g.clone();
            let mut s = begin(&g, n).unwrap();
            s.update(&mut g, Pos2::new(0.0, 500.0), 1.0);
            assert_eq!(g.input_of(i, 0), Some(n));
            assert!(g.node(n).unwrap().kind.output_kind() == PortKind::Mask, "dot {dot}");
            s.update(&mut g, Pos2::new(0.0, 200.0), 1.0);
            g.sync_dot_kinds();
            assert!(g == before, "dot {dot}");
        }
    }

    /// Nothing runs through a Load or a converter, so neither slides.
    #[test]
    fn what_has_no_chain_stays() {
        let (mut g, [r, ..]) = chain();
        let k = add(&mut g, NodeKind::ToMatte(Default::default()), 200.0, 200.0);
        g.connect(k, 0, r);
        assert!(begin(&g, r).is_none() && begin(&g, k).is_none());
    }

    /// An edit from elsewhere mid-drag wins.
    #[test]
    fn a_change_underneath_ends_it() {
        let (mut g, [_, a, _, c]) = chain();
        let mut s = begin(&g, a).unwrap();
        g.disconnect_input(c, 0);
        let edges = g.edges.clone();
        assert!(!s.update(&mut g, Pos2::new(0.0, 500.0), 1.0));
        assert_eq!(g.edges, edges);
    }
}
