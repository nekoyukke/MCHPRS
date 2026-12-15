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
//! The LUT node simulates one virtual delay-1 repeater per input
//! threshold, so short pulses are extended and short notches swallowed
//! per threshold, and even steady-state-dominated repeaters contribute
//! during transients exactly as in the original layer. Depowering and
//! powering thresholds fire as separate scheduler entries at `Higher`
//! and `High` priority, so the intermediate output within a tick is
//! exposed downstream as in the original layer. Chains of LUT nodes
//! (n repeater layers in series) compose into one node whose stage
//! pipeline is the concatenation of the layers, with the table
//! composed as `f_n ∘ … ∘ f_1` and total delay `n`.

use crate::compile_graph::{
    Annotations, CompileGraph, CompileLink, CompileNode, Direction, LinkType, Lut1Stage, Lut2Stage,
    NodeIdx, NodeState, NodeType,
};
use crate::passes::{AnalysisInfos, Pass};
use crate::{CompilerInput, CompilerOptions, LutLimits};
use mchprs_world::World;
use tracing::trace;

pub struct AnalogLut;

impl<W: World> Pass<W> for AnalogLut {
    fn run_pass(
        &self,
        graph: &mut CompileGraph,
        options: &CompilerOptions,
        _: &CompilerInput<'_, W>,
        _: &mut AnalysisInfos,
    ) {
        let limits: LutLimits = options.lut_limits.sanitized();
        let mut total_folded = 0;
        loop {
            let mut folded = 0;
            for i in 0..graph.node_bound() {
                let idx = NodeIdx::new(i);
                if graph.contains_node(idx) {
                    folded += try_fold_source(graph, idx, limits);
                }
            }
            total_folded += folded;
            if folded == 0 {
                break;
            }
        }
        trace!("AnalogLut folded {} repeaters", total_folded);

        // Two one-input LUTs feeding the same sink are two repeater
        // layers merging into one point; merge them into a two-input
        // LUT, keeping both contribution banks so transients stay exact.
        // The merged two-input table has 256 entries; respect the
        // configured entry cap (the one-input 16-entry LUTs stay).
        let mut total_merged = 0;
        while limits.max_entries >= 256 && try_merge_lut_pair(graph) {
            total_merged += 1;
        }
        trace!("AnalogLut merged {} LUT pairs", total_merged);

        // Chains of LUT nodes compose into one staged node (delay:n).
        let mut total_composed = 0;
        while try_compose_chain(graph) {
            total_composed += 1;
        }
        trace!("AnalogLut composed {} LUT chains", total_composed);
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
fn try_fold_source(graph: &mut CompileGraph, source: NodeIdx, limits: crate::LutLimits) -> usize {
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
    let candidate_set: std::collections::HashSet<usize> =
        candidates.iter().map(|cand| cand.idx.index()).collect();
    for cand in &candidates {
        for (target, _, _) in &cand.outputs {
            if *target == source || candidate_set.contains(&target.index()) {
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

    // Group contributions by (sink, link type), preserving first
    // appearance order for determinism.
    let mut groups: Vec<SinkGroup> = Vec::new();
    let mut group_index: std::collections::HashMap<(usize, bool), usize> =
        std::collections::HashMap::new();
    for cand in &candidates {
        for (target, ty, output_weight) in &cand.outputs {
            let key = (target.index(), *ty == LinkType::Side);
            if let Some(&index) = group_index.get(&key) {
                groups[index].2.push((cand.input_weight, *output_weight));
            } else {
                group_index.insert(key, groups.len());
                groups.push((*target, *ty, vec![(cand.input_weight, *output_weight)]));
            }
        }
    }

    // Only fold when it strictly reduces the node count.
    if candidates.len() <= groups.len() {
        return 0;
    }
    // Profitability gate: per source-change wave the layer costs
    // roughly a notify plus a tick chance per repeater plus sink
    // notifications, while each folded group costs a mask update
    // plus up to two staged ticks. A two-repeater layer folded
    // into one LUT raises the unit cost without dropping events,
    // so it stays unfolded; the intended missing-tooth column
    // (ten repeaters, one group) passes easily.
    {
        let sink_edges: usize = candidates.iter().map(|cand| cand.outputs.len()).sum();
        let old_cost = candidates.len() as u64 * 15 + sink_edges as u64 * 5;
        let new_cost = groups.len() as u64 * 50;
        if !limits.profitable(old_cost, new_cost) {
            return 0;
        }
    }

    for (target, ty, group) in groups {
        // One virtual repeater per input threshold. Repeaters sharing a
        // threshold notice crossings at the same time, so only the
        // strongest contribution per threshold matters; dominated
        // contributions at other thresholds are kept, because they can
        // be the only powered repeater during a transient.
        let mut contributions = [0u8; 15];
        for (a, b) in &group {
            if (*a as usize) < contributions.len() {
                let contribution = &mut contributions[*a as usize];
                *contribution = (*contribution).max(15u8.saturating_sub(*b));
            }
        }
        let mut table = [0u8; 16];
        for (x, entry) in table.iter_mut().enumerate() {
            *entry = contributions.iter().take(x).copied().max().unwrap_or(0);
        }
        let initial_output = table[source_output as usize];
        let lut = graph.add_node(CompileNode {
            ty: NodeType::AnalogLut1 {
                table,
                stages: vec![Lut1Stage {
                    base: 0,
                    contributions,
                    decay: 0,
                }],
                delay: 1,
                sampled: false,
            },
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

struct Lut1Info {
    idx: NodeIdx,
    source: NodeIdx,
    source_weight: u8,
    target: NodeIdx,
    target_link: CompileLink,
    table: [u8; 16],
    contributions: [u8; 15],
    base: u8,
    output_strength: u8,
}

fn lut1_info(graph: &CompileGraph, idx: NodeIdx) -> Option<Lut1Info> {
    let node = &graph[idx];
    let NodeType::AnalogLut1 {
        table,
        stages,
        delay: 1,
        sampled: false,
    } = &node.ty
    else {
        return None;
    };
    let [stage] = stages.as_slice() else {
        return None;
    };
    let table = *table;
    let contributions = stage.contributions;
    let base = stage.base;
    // Merging trusts both table and stages; refuse a node where
    // they disagree instead of inventing a floor from table[0].
    if !node.is_removable() || !node.ty.lut_invariant_ok() {
        return None;
    }
    let mut incoming = graph.edges(idx, Direction::Incoming);
    let input = incoming.next()?;
    if incoming.next().is_some() || input.weight().ty != LinkType::Default {
        return None;
    }
    let mut outgoing = graph.edges(idx, Direction::Outgoing);
    let output = outgoing.next()?;
    if outgoing.next().is_some() {
        return None;
    }
    Some(Lut1Info {
        idx,
        source: input.source(),
        source_weight: input.weight().ss,
        target: output.target(),
        target_link: *output.weight(),
        table,
        contributions,
        base,
        output_strength: node.state.output_strength,
    })
}

/// Merge two `AnalogLut1` nodes feeding the same sink into one
/// `AnalogLut2`. Returns whether a pair was merged.
fn try_merge_lut_pair(graph: &mut CompileGraph) -> bool {
    let infos: Vec<Lut1Info> = graph
        .node_indices()
        .filter_map(|idx| lut1_info(graph, idx))
        .collect();
    // Group by (target, link type) first: only LUTs in one group can
    // merge, so the pair scan is not quadratic in the LUT count.
    let mut groups: std::collections::HashMap<(usize, bool), Vec<usize>> =
        std::collections::HashMap::new();
    for (i, info) in infos.iter().enumerate() {
        groups
            .entry((info.target.index(), info.target_link.ty == LinkType::Side))
            .or_default()
            .push(i);
    }
    let pairs: Vec<(usize, usize)> = groups
        .values()
        .flat_map(|group| {
            group.iter().enumerate().flat_map(move |(i, &first)| {
                group[i + 1..].iter().map(move |&second| (first, second))
            })
        })
        .collect();
    for (first_i, second_i) in pairs {
        let first = &infos[first_i];
        let second = &infos[second_i];
        {
            if first.target != second.target
                || first.target_link.ty != second.target_link.ty
                || first.source == second.source
                || first.target == first.source
                || first.target == second.source
                || first.target == first.idx
                || first.target == second.idx
            {
                continue;
            }
            // Contributions as seen by the sink, after output link decay.
            let decay = |value: u8, weight: u8| value.saturating_sub(weight);
            let contributions_a = first.contributions.map(|c| decay(c, first.target_link.ss));
            let contributions_b = second
                .contributions
                .map(|c| decay(c, second.target_link.ss));
            let base = decay(first.base, first.target_link.ss)
                .max(decay(second.base, second.target_link.ss));
            let mut table = Box::new([0u8; 256]);
            for a in 0..16 {
                for b in 0..16 {
                    table[a * 16 + b] = decay(first.table[a], first.target_link.ss)
                        .max(decay(second.table[b], second.target_link.ss));
                }
            }
            let initial_output = decay(first.output_strength, first.target_link.ss)
                .max(decay(second.output_strength, second.target_link.ss));
            let lut = graph.add_node(CompileNode {
                ty: NodeType::AnalogLut2 {
                    table,
                    stages: vec![Lut2Stage::Contributions {
                        base,
                        contributions_a,
                        contributions_b,
                    }],
                    delay: 1,
                    sampled: false,
                },
                block: Default::default(),
                name: None,
                state: NodeState::comparator(initial_output > 0, initial_output),
                is_input: false,
                is_output: false,
                annotations: Annotations::default(),
            });
            graph.add_edge(first.source, lut, CompileLink::default(first.source_weight));
            graph.add_edge(second.source, lut, CompileLink::side(second.source_weight));
            graph.add_edge(lut, first.target, CompileLink::new(first.target_link.ty, 0));
            graph.remove_node(first.idx);
            graph.remove_node(second.idx);
            return true;
        }
    }
    false
}

/// Compose a chain `A -> B` of LUT nodes into one staged node with
/// delay `A.delay + B.delay` and table `B.table ∘ A.table`. `A` may be
/// `AnalogLut1` or `AnalogLut2`; `B` must be a staged `AnalogLut1`
/// whose only input is `A`. Returns whether a chain was composed.
fn try_compose_chain(graph: &mut CompileGraph) -> bool {
    for b_idx in graph.node_indices().collect::<Vec<_>>() {
        let b_node = &graph[b_idx];
        let NodeType::AnalogLut1 {
            table: b_table,
            stages: b_stages,
            delay: b_delay,
            sampled: false,
        } = &b_node.ty
        else {
            continue;
        };
        if !b_node.is_removable() || b_stages.is_empty() || !b_node.ty.lut_invariant_ok() {
            continue;
        }
        let b_table = *b_table;
        let b_stages = b_stages.clone();
        let b_delay = *b_delay;
        let b_output = b_node.state.output_strength;
        let b_outgoing: Vec<(NodeIdx, CompileLink)> = graph
            .edges(b_idx, Direction::Outgoing)
            .map(|edge| (edge.target(), *edge.weight()))
            .collect();

        let mut incoming = graph.edges(b_idx, Direction::Incoming);
        let Some(input) = incoming.next() else {
            continue;
        };
        if incoming.next().is_some() || input.weight().ty != LinkType::Default {
            continue;
        }
        let a_idx = input.source();
        let decay = input.weight().ss;
        if a_idx == b_idx || !graph[a_idx].is_removable() {
            continue;
        }
        // Feedback B -> A (or B -> B) would be dropped by composing.
        if b_outgoing
            .iter()
            .any(|(target, _)| *target == a_idx || *target == b_idx)
        {
            continue;
        }
        // A must feed only B.
        let a_outgoing: Vec<NodeIdx> = graph.neighbors(a_idx, Direction::Outgoing).collect();
        if a_outgoing.len() != 1 || a_outgoing[0] != b_idx {
            continue;
        }
        let a_incoming: Vec<(NodeIdx, CompileLink)> = graph
            .edges(a_idx, Direction::Incoming)
            .map(|edge| (edge.source(), *edge.weight()))
            .collect();

        // B's stages with the A->B link decay folded into the first.
        let mut tail_stages = b_stages;
        tail_stages[0].decay = tail_stages[0].decay.saturating_add(decay).min(15);

        let composed = match &graph[a_idx].ty {
            NodeType::AnalogLut1 {
                table: a_table,
                stages: a_stages,
                delay: a_delay,
                sampled: false,
            } if !a_stages.is_empty() && graph[a_idx].ty.lut_invariant_ok() => {
                let table: [u8; 16] =
                    core::array::from_fn(|x| b_table[a_table[x].saturating_sub(decay) as usize]);
                let Some(delay) = a_delay.checked_add(b_delay) else {
                    continue;
                };
                let mut stages = a_stages.clone();
                stages.extend(tail_stages);
                NodeType::AnalogLut1 {
                    table,
                    stages,
                    delay,
                    sampled: false,
                }
            }
            NodeType::AnalogLut2 {
                table: a_table,
                stages: a_stages,
                delay: a_delay,
                sampled: false,
            } if !a_stages.is_empty() && graph[a_idx].ty.lut_invariant_ok() => {
                let mut table = Box::new([0u8; 256]);
                for (i, entry) in table.iter_mut().enumerate() {
                    *entry = b_table[a_table[i].saturating_sub(decay) as usize];
                }
                let Some(delay) = a_delay.checked_add(b_delay) else {
                    continue;
                };
                let mut stages = a_stages.clone();
                stages.extend(tail_stages.into_iter().map(Lut2Stage::Lut1));
                NodeType::AnalogLut2 {
                    table,
                    stages,
                    delay,
                    sampled: false,
                }
            }
            _ => continue,
        };

        let lut = graph.add_node(CompileNode {
            ty: composed,
            block: Default::default(),
            name: None,
            state: NodeState::comparator(b_output > 0, b_output),
            is_input: false,
            is_output: false,
            annotations: Annotations::default(),
        });
        for (source, link) in a_incoming {
            graph.add_edge(source, lut, link);
        }
        for (target, link) in b_outgoing {
            graph.add_edge(lut, target, link);
        }
        graph.remove_node(a_idx);
        graph.remove_node(b_idx);
        return true;
    }
    false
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
                NodeType::AnalogLut1 { table, .. } => Some(table),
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
        assert_eq!(
            try_fold_source(&mut graph, source, crate::LutLimits::default()),
            15
        );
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
        assert_eq!(
            try_fold_source(&mut graph, source, crate::LutLimits::default()),
            14
        );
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
        assert_eq!(
            try_fold_source(&mut graph, source, crate::LutLimits::default()),
            15
        );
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
        assert_eq!(
            try_fold_source(&mut graph, source, crate::LutLimits::default()),
            0
        );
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
        assert_eq!(
            try_fold_source(&mut graph, source, crate::LutLimits::default()),
            14
        );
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
        assert_eq!(
            try_fold_source(&mut graph, source, crate::LutLimits::default()),
            contributions.len()
        );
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

    #[test]
    fn lut_chain_composes_to_delay_n() {
        // source -> identity LUT -> threshold LUT -> sink composes to
        // one delay-2 node with the composed table and two stages.
        let mut graph = CompileGraph::default();
        let source = graph.add_node(comparator(9));
        let sink = graph.add_node(comparator(0));
        let identity: [u8; 16] = core::array::from_fn(|x| x as u8);
        let a = graph.add_node(node(
            NodeType::analog_lut1(identity),
            NodeState::comparator(true, 9),
        ));
        let threshold: [u8; 16] = core::array::from_fn(|x| if x > 5 { 15 } else { 0 });
        let b = graph.add_node(node(
            NodeType::analog_lut1(threshold),
            NodeState::comparator(true, 15),
        ));
        graph.add_edge(source, a, CompileLink::default(0));
        graph.add_edge(a, b, CompileLink::default(0));
        graph.add_edge(b, sink, CompileLink::default(0));
        assert!(try_compose_chain(&mut graph));
        let luts: Vec<_> = graph
            .all_node_weights()
            .filter_map(|node| match &node.ty {
                NodeType::AnalogLut1 {
                    table,
                    stages,
                    delay,
                    ..
                } => Some((*table, stages.len(), *delay)),
                _ => None,
            })
            .collect();
        assert_eq!(luts.len(), 1);
        assert_eq!(luts[0].0, threshold);
        assert_eq!(luts[0].1, 2);
        assert_eq!(luts[0].2, 2);
    }
}
