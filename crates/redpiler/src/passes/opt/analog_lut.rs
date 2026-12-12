//! # [`AnalogLut`]
//!
//! This pass abstracts a layer of delay-1 repeaters fed by a single source
//! node into one [`NodeType::AnalogLut1`] node per sink, by behaviour rather
//! than by exact shape.
//!
//! The classic analog repeater wire is a comparator feeding 15 repeaters at
//! input distances 0..=14, merging into another comparator at output
//! distances 14..=0. The old `AnalogRepeaters` pass only folded that exact
//! shape and died if a repeater was missing or the wire branched. Here, any
//! subset of such a layer folds, and a repeater feeding several sinks
//! (a branch/tap) contributes to one LUT per sink.
//!
//! For a source output strength `x`, a repeater with input link weight `a`
//! and output link weight `b` contributes `15 - b` to its sink iff `x > a`.
//! The contribution of a whole group of repeaters to one sink is therefore
//! the function `f(x) = max { 15 - b_i : x > a_i }` (or 0), which is stored
//! exactly as a 16-entry table. Output strengths are never rounded.
//!
//! Folding is conservative. A repeater is only a candidate if it has delay
//! 1, does not face a diode, is removable (not an input/output, no pending
//! tick), is not locked, and is fed only by the source through default
//! links. The layer is only folded if every candidate's current powered
//! state is consistent with the source's current output, so the LUT's
//! initial output reproduces the current contribution to each sink, and if
//! folding strictly reduces the node count.
//!
//! Known non-equivalences (see DESIGN.md / REPORT.md in the abstraction
//! project): the LUT recomputes its output from the current input when its
//! tick fires, like a comparator, so short pulses are not extended the way
//! a repeater extends them; and a single LUT node cannot reproduce the
//! per-repeater tick priorities of the original layer exactly.

use crate::compile_graph::{
    Annotations, CompileGraph, CompileLink, CompileNode, Direction, LinkType, NodeIdx, NodeState,
    NodeType,
};
use crate::passes::{AnalysisInfos, Pass};
use crate::{CompilerInput, CompilerOptions};
use mchprs_world::World;
use tracing::trace;

pub struct AnalogLut;

impl<W: World> Pass<W> for AnalogLut {
    fn run_pass(
        &self,
        graph: &mut CompileGraph,
        _: &CompilerOptions,
        _: &CompilerInput<'_, W>,
        _: &mut AnalysisInfos,
    ) {
        let mut total_folded = 0;
        loop {
            let mut folded = 0;
            for i in 0..graph.node_bound() {
                let idx = NodeIdx::new(i);
                if graph.contains_node(idx) {
                    folded += try_fold_source(graph, idx);
                }
            }
            total_folded += folded;
            if folded == 0 {
                break;
            }
        }
        trace!("AnalogLut folded {} repeaters", total_folded);
    }

    fn status_message(&self) -> &'static str {
        "Abstracting repeater layers into LUTs"
    }

    fn driver_key(&self) -> &'static str {
        "analog-lut"
    }
}

/// Contributions grouped by sink: (sink, link type, [(input weight, output weight)]).
type SinkGroup = (NodeIdx, LinkType, Vec<(u8, u8)>);

struct Candidate {
    idx: NodeIdx,
    /// Effective input link weight from the source (minimum over parallel links).
    input_weight: u8,
    /// Deduplicated outputs: (sink, link type, minimum output link weight).
    outputs: Vec<(NodeIdx, LinkType, u8)>,
}

fn candidate(graph: &CompileGraph, source: NodeIdx, idx: NodeIdx) -> Option<Candidate> {
    let node = &graph[idx];
    if !matches!(
        node.ty,
        NodeType::Repeater {
            delay: 1,
            facing_diode: false
        }
    ) || !node.is_removable()
        || node.state.repeater_locked
        || node.state.output_strength != if node.state.powered { 15 } else { 0 }
    {
        return None;
    }

    // Every input must come from the source through a default link. This
    // excludes locking side inputs and any other driver.
    let mut input_weight: Option<u8> = None;
    for edge in graph.edges(idx, Direction::Incoming) {
        if edge.source() != source || edge.weight().ty != LinkType::Default {
            return None;
        }
        input_weight = Some(match input_weight {
            Some(w) => w.min(edge.weight().ss),
            None => edge.weight().ss,
        });
    }
    let input_weight = input_weight?;

    let mut outputs: Vec<(NodeIdx, LinkType, u8)> = Vec::new();
    for edge in graph.edges(idx, Direction::Outgoing) {
        let target = edge.target();
        let ty = edge.weight().ty;
        let weight = edge.weight().ss;
        if let Some(existing) = outputs
            .iter_mut()
            .find(|(t, existing_ty, _)| *t == target && *existing_ty == ty)
        {
            existing.2 = existing.2.min(weight);
        } else {
            outputs.push((target, ty, weight));
        }
    }
    if outputs.is_empty() {
        return None;
    }

    Some(Candidate {
        idx,
        input_weight,
        outputs,
    })
}

/// Try to fold the repeater layer fed by `source`. Returns the number of
/// repeater nodes removed.
fn try_fold_source(graph: &mut CompileGraph, source: NodeIdx) -> usize {
    // Unique outgoing neighbours that are candidate repeaters.
    let mut neighbour_indices: Vec<NodeIdx> =
        graph.neighbors(source, Direction::Outgoing).collect();
    neighbour_indices.sort_by_key(|idx| idx.index());
    neighbour_indices.dedup();

    let candidates: Vec<Candidate> = neighbour_indices
        .into_iter()
        .filter_map(|idx| candidate(graph, source, idx))
        .collect();
    if candidates.len() < 2 {
        return 0;
    }

    // Feedback into the source, or a chain into another candidate, would
    // lose connections when the candidates are removed. Skip conservatively.
    for cand in &candidates {
        for (target, _, _) in &cand.outputs {
            if *target == source || candidates.iter().any(|other| other.idx == *target) {
                return 0;
            }
        }
    }

    // The current state must be reproducible from the source's current
    // output, otherwise the LUT's initial output cannot match the layer's
    // current contribution and the first source change could diverge.
    let source_output = graph[source].state.output_strength.min(15);
    for cand in &candidates {
        if graph[cand.idx].state.powered != (source_output > cand.input_weight) {
            return 0;
        }
    }

    // Group contributions by (sink, link type).
    let mut groups: Vec<SinkGroup> = Vec::new();
    for cand in &candidates {
        for (target, ty, output_weight) in &cand.outputs {
            if let Some(group) = groups
                .iter_mut()
                .find(|(t, group_ty, _)| t == target && group_ty == ty)
            {
                group.2.push((cand.input_weight, *output_weight));
            } else {
                groups.push((*target, *ty, vec![(cand.input_weight, *output_weight)]));
            }
        }
    }

    // Only fold when it strictly reduces the node count.
    if candidates.len() <= groups.len() {
        return 0;
    }

    for (target, ty, contributions) in groups {
        let mut table = [0u8; 16];
        for (x, entry) in table.iter_mut().enumerate() {
            *entry = contributions
                .iter()
                .filter(|(a, _)| x as u8 > *a)
                .map(|(_, b)| 15u8.saturating_sub(*b))
                .max()
                .unwrap_or(0);
        }
        let initial_output = table[source_output as usize];
        let lut = graph.add_node(CompileNode {
            ty: NodeType::AnalogLut1 { table },
            block: Default::default(),
            name: None,
            state: NodeState::comparator(initial_output > 0, initial_output),
            is_input: false,
            is_output: false,
            annotations: Annotations::default(),
        });
        graph.add_edge(source, lut, CompileLink::default(0));
        graph.add_edge(lut, target, CompileLink::new(ty, 0));
    }

    let removed = candidates.len();
    for cand in candidates {
        graph.remove_node(cand.idx);
    }
    removed
}

#[cfg(test)]
mod tests {
    use super::*;
    use mchprs_blocks::blocks::ComparatorMode;

    fn node(ty: NodeType, state: NodeState) -> CompileNode {
        CompileNode {
            ty,
            block: Default::default(),
            name: None,
            state,
            is_input: false,
            is_output: false,
            annotations: Annotations::default(),
        }
    }

    fn comparator(output: u8) -> CompileNode {
        node(
            NodeType::Comparator {
                mode: ComparatorMode::Compare,
                far_input: None,
                facing_diode: false,
            },
            NodeState::comparator(output > 0, output),
        )
    }

    /// Build an analog repeater layer: source comparator with output
    /// `source_output`, repeaters for each distance in `distances`
    /// (input weight = distance, output weight = 14 - distance) merging
    /// into a sink comparator. Returns (graph, source, sink).
    fn analog_layer(source_output: u8, distances: &[u8]) -> (CompileGraph, NodeIdx, NodeIdx) {
        let mut graph = CompileGraph::default();
        let source = graph.add_node(comparator(source_output));
        let sink = graph.add_node(comparator(0));
        for &distance in distances {
            let powered = source_output > distance;
            let repeater = graph.add_node(node(
                NodeType::Repeater {
                    delay: 1,
                    facing_diode: false,
                },
                NodeState::repeater(powered, false),
            ));
            graph.add_edge(source, repeater, CompileLink::default(distance));
            graph.add_edge(repeater, sink, CompileLink::default(14 - distance));
        }
        (graph, source, sink)
    }

    fn lut_tables(graph: &CompileGraph) -> Vec<[u8; 16]> {
        let mut tables: Vec<[u8; 16]> = graph
            .all_node_weights()
            .filter_map(|node| match node.ty {
                NodeType::AnalogLut1 { table } => Some(table),
                _ => None,
            })
            .collect();
        tables.sort();
        tables
    }

    fn repeater_count(graph: &CompileGraph) -> usize {
        graph
            .all_node_weights()
            .filter(|node| matches!(node.ty, NodeType::Repeater { .. }))
            .count()
    }

    #[test]
    fn complete_analog_repeater_folds_to_identity() {
        let distances: Vec<u8> = (0..15).collect();
        let (mut graph, source, _sink) = analog_layer(9, &distances);
        assert_eq!(try_fold_source(&mut graph, source), 15);
        assert_eq!(repeater_count(&graph), 0);
        let tables = lut_tables(&graph);
        assert_eq!(tables.len(), 1);
        // f(x) = x for the complete layer.
        assert_eq!(tables[0], core::array::from_fn(|x| x as u8));
    }

    #[test]
    fn missing_repeater_still_folds() {
        // Distance 7 missing: f(8) drops to 7, everything else is identity.
        let distances: Vec<u8> = (0..15).filter(|&d| d != 7).collect();
        let (mut graph, source, _sink) = analog_layer(9, &distances);
        assert_eq!(try_fold_source(&mut graph, source), 14);
        assert_eq!(repeater_count(&graph), 0);
        let tables = lut_tables(&graph);
        assert_eq!(tables.len(), 1);
        let mut expected: [u8; 16] = core::array::from_fn(|x| x as u8);
        expected[8] = 7;
        assert_eq!(tables[0], expected);
    }

    #[test]
    fn branch_tap_folds_to_one_lut_per_sink() {
        let distances: Vec<u8> = (0..15).collect();
        let (mut graph, source, _sink) = analog_layer(12, &distances);
        // Tap: repeaters at distance >= 10 also feed a lamp at weight 0.
        let lamp = graph.add_node(node(NodeType::Lamp, NodeState::simple(true)));
        let repeaters: Vec<NodeIdx> = graph
            .node_indices()
            .filter(|&idx| matches!(graph[idx].ty, NodeType::Repeater { .. }))
            .collect();
        for (i, repeater) in repeaters.into_iter().enumerate() {
            if i >= 10 {
                graph.add_edge(repeater, lamp, CompileLink::default(0));
            }
        }
        assert_eq!(try_fold_source(&mut graph, source), 15);
        assert_eq!(repeater_count(&graph), 0);
        let tables = lut_tables(&graph);
        assert_eq!(tables.len(), 2);
        // Identity table for the sink, threshold table for the lamp tap:
        // 15 iff x > 10.
        assert!(tables.contains(&core::array::from_fn(|x| x as u8)));
        let mut threshold = [0u8; 16];
        for entry in threshold.iter_mut().skip(11) {
            *entry = 15;
        }
        assert!(tables.contains(&threshold));
    }

    #[test]
    fn inconsistent_initial_state_is_not_folded() {
        let distances: Vec<u8> = (0..15).collect();
        let (mut graph, source, _sink) = analog_layer(9, &distances);
        // Flip one repeater to a state the source output cannot explain.
        let repeater = graph
            .node_indices()
            .find(|&idx| matches!(graph[idx].ty, NodeType::Repeater { .. }))
            .unwrap();
        graph[repeater].state = NodeState::repeater(false, false);
        assert_eq!(try_fold_source(&mut graph, source), 0);
        assert_eq!(repeater_count(&graph), 15);
    }

    #[test]
    fn locked_repeater_is_left_alone() {
        let distances: Vec<u8> = (0..15).collect();
        let (mut graph, source, _sink) = analog_layer(9, &distances);
        // Give one repeater a locking side input from a lever.
        let lever = graph.add_node(node(NodeType::Lever, NodeState::simple(false)));
        let repeater = graph
            .node_indices()
            .find(|&idx| matches!(graph[idx].ty, NodeType::Repeater { .. }))
            .unwrap();
        graph.add_edge(lever, repeater, CompileLink::side(0));
        // The other 14 still fold; the locked one remains.
        assert_eq!(try_fold_source(&mut graph, source), 14);
        assert_eq!(repeater_count(&graph), 1);
        assert_eq!(lut_tables(&graph).len(), 1);
    }

    #[test]
    fn table_matches_repeater_layer_over_random_sequences() {
        // Missing distances and an extra tap weight, checked against a
        // direct simulation of the repeater layer with 1rt delay.
        let contributions: Vec<(u8, u8)> = (0..15u8)
            .filter(|&d| d != 3 && d != 7)
            .map(|d| (d, 14 - d))
            .collect();
        let distances: Vec<u8> = contributions.iter().map(|(d, _)| *d).collect();
        let (mut graph, source, _sink) = analog_layer(0, &distances);
        assert_eq!(try_fold_source(&mut graph, source), contributions.len());
        let table = lut_tables(&graph)[0];

        // Deterministic pseudo-random source sequence.
        let mut seed = 0x1234_5678u32;
        let mut next_x = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 28) as u8
        };
        let mut powered = vec![false; contributions.len()];
        let mut lut_output = 0u8;
        for _ in 0..10_000 {
            let x = next_x();
            // Both the layer and the LUT respond to x one tick later.
            let layer_output = contributions
                .iter()
                .zip(powered.iter())
                .filter(|(_, p)| **p)
                .map(|((_, b), _)| 15 - b)
                .max()
                .unwrap_or(0);
            assert_eq!(layer_output, lut_output);
            for (i, (a, _)) in contributions.iter().enumerate() {
                powered[i] = x > *a;
            }
            lut_output = table[x as usize];
        }
    }
}
