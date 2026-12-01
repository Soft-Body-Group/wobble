//! A Noise's several outputs, lowered.
//!
//! Every Output node inside a Noise is an output on it. The engine only ever
//! sees single-output nodes (see [`crate::lumabands`]), so a consumed output
//! past the first becomes a Noise of its own holding the same graph with
//! that one Output left in it: whoever reads it (the shader, a 2dini's field
//! port) needs to know nothing. The host keeps its id and its FIRST Output.
//!
//! Cost: one more block of uniforms per consumed output; an unwired one
//! costs nothing. The field is fused, so the work is what each consumer
//! asks for either way.

use crate::graph::{Graph, NodeId, NodeKind};
use std::collections::BTreeMap;

/// Rewrite every Noise with more than one Output. A graph with none is
/// untouched.
pub fn expand(g: &mut Graph) {
    let mut multi: Vec<NodeId> = g
        .nodes
        .iter()
        .filter(|(_, k)| matches!(k, NodeKind::Noise(n) if n.graph.output_count() > 1))
        .map(|(id, _)| *id)
        .collect();
    multi.sort_unstable();
    let mut next = g.nodes.keys().copied().max().unwrap_or(0) + 1;
    for src in multi {
        let Some(NodeKind::Noise(p)) = g.nodes.get(&src).cloned() else { continue };
        let outs = p.graph.outputs();
        let mut used: BTreeMap<u32, Vec<(NodeId, usize)>> = BTreeMap::new();
        for (k, s) in &g.edges {
            if *s == src {
                used.entry(g.edge_out.get(k).copied().unwrap_or(0)).or_default().push(*k);
            }
        }
        let viewed = (g.view == Some(src)).then_some(g.view_out);
        if let Some(v) = viewed {
            used.entry(v).or_default();
        }
        for (out, users) in used {
            if out == 0 {
                continue;
            }
            let id = next;
            next += 1;
            let mut kid = p.clone();
            kid.graph = match outs.get(out as usize) {
                Some(o) => p.graph.only_output(*o),
                // A wire past the last Output (a preset swapped in under
                // it): black, never another output's picture.
                None => Default::default(),
            };
            g.nodes.insert(id, NodeKind::Noise(kid));
            if let Some(up) = g.input_of(src, 0) {
                let up_out = g.edge_out.get(&(src, 0)).copied().unwrap_or(0);
                g.connect_out(id, 0, up, up_out);
            }
            if g.disabled.contains(&src) {
                g.disabled.insert(id);
            }
            g.format_alias.insert(id, src);
            for (dst, input) in users {
                g.connect_out(dst, input, id, 0);
            }
            if viewed == Some(out) {
                g.view = Some(id);
                g.view_out = 0;
            }
        }
        if let (Some(NodeKind::Noise(n)), Some(first)) = (g.nodes.get_mut(&src), outs.first()) {
            n.graph = p.graph.only_output(*first);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{FieldGraph, FieldNode};
    use crate::graph::NoiseParams;

    /// Two Outputs are two Noises: the host is the first, the second is a
    /// copy of its own, in the host's format, with the host's matte.
    #[test]
    fn each_output_is_its_own_noise() {
        let mut f = FieldGraph::default();
        for (id, v) in [(1, 0.25), (2, 0.75)] {
            f.nodes.insert(id, FieldNode::Const { value: v, name: String::new() });
            f.nodes.insert(id + 2, FieldNode::Output);
            f.edges.insert((id + 2, 0), id);
        }
        let mut g = Graph::default();
        g.nodes.insert(1, NodeKind::read(0, ""));
        g.nodes.insert(2, NodeKind::Noise(NoiseParams { graph: f, ..Default::default() }));
        g.nodes.insert(3, NodeKind::Blend { op: crate::graph::BlendOp::Over, mix: 1.0, gain: [1.0; 2] });
        g.formats.insert(2, (64, 32));
        g.connect_out(2, 0, 1, 0);
        g.connect_out(3, 0, 2, 0);
        g.connect_out(3, 1, 2, 1);
        g.view = Some(3);
        assert_eq!(g.outputs_of(2), 2);
        expand(&mut g);
        let value = |g: &Graph, id| match &g.nodes[&id] {
            NodeKind::Noise(n) => n.probe_value(0.0, 0.0),
            _ => panic!("not a noise"),
        };
        assert_eq!(g.input_of(3, 0), Some(2));
        assert_eq!(value(&g, 2), 0.25);
        let kid = g.input_of(3, 1).unwrap();
        assert_ne!(kid, 2);
        assert_eq!(value(&g, kid), 0.75);
        assert_eq!(g.input_of(kid, 0), Some(1));
        assert_eq!(g.format_of(kid), Some((64, 32)));
        assert!(g.edge_out.is_empty());
        assert!(g.nodes.keys().all(|id| g.outputs_of(*id) == 1));
        // Nothing left to lower: a second pass changes nothing.
        let once = g.clone();
        expand(&mut g);
        assert_eq!(g, once);
    }

    /// The viewer on output 1 shows that Output; a wire past the last one
    /// is black.
    #[test]
    fn the_viewed_output_and_a_stale_wire() {
        let mut f = FieldGraph::default();
        f.nodes.insert(1, FieldNode::Const { value: 0.5, name: String::new() });
        f.nodes.insert(2, FieldNode::Output);
        f.nodes.insert(3, FieldNode::Output);
        f.edges.insert((3, 0), 1);
        let mut g = Graph::default();
        g.nodes.insert(1, NodeKind::Noise(NoiseParams { graph: f, ..Default::default() }));
        g.view = Some(1);
        g.view_out = 1;
        let mut stale = g.clone();
        expand(&mut g);
        let Some(NodeKind::Noise(n)) = g.view.and_then(|v| g.nodes.get(&v)) else { panic!() };
        assert_eq!((g.view_out, n.probe_value(0.0, 0.0)), (0, 0.5));
        stale.view_out = 5;
        expand(&mut stale);
        let Some(NodeKind::Noise(n)) = stale.view.and_then(|v| stale.nodes.get(&v)) else { panic!() };
        assert!(n.graph.nodes.is_empty());
    }
}
