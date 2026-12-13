//! # [`ConeAbstract`]
//!
//! Abstracts a marker-delimited component cone into sampled LUT
//! nodes. Input ports (`in:<name>:<type>`, one or two) and output
//! ports (`out:<name>:<type>`) bound the cone; the interior is the
//! set of nodes on paths from an input port to an output port.
//!
//! The interior must be a levelized comparator cone: comparators,
//! constants, and already-sampled LUTs, no cycles, no pending ticks,
//! no taps to the outside, and every path from an input to a node
//! must have the same total delay. The cone function is then
//! enumerated over all input strengths (16 or 256 combinations),
//! fitted to a known formula when possible (`a + b`, `a - b`, logic
//! operations, ...), and replaced by one sampled `AnalogLut1` /
//! `AnalogLut2` per output port with the cone's delay. Sampled
//! semantics match comparator cones: input is sampled at tick time
//! and short pulses are not extended.
//!
//! Equivalence checks before replacing: the interior's current
//! outputs must match the enumerated function at the current input
//! strengths (no transient in flight), input type groups are checked
//! against the table (recorded on the port annotation; the full
//! table is exact regardless), and output ports are marked verified
//! once their delivered strengths have been enumerated. Anything
//! that does not check out is left alone.

use crate::compile_graph::{
    Annotations, CompileGraph, CompileLink, CompileNode, Direction, LinkType, NodeIdx, NodeState,
    NodeType,
};
use crate::passes::{AnalysisInfos, Pass};
use crate::{CompilerInput, CompilerOptions};
use mchprs_blocks::blocks::ComparatorMode;
use mchprs_world::World;
use rustc_hash::{FxHashMap, FxHashSet};
use tracing::trace;

pub struct ConeAbstract;

impl<W: World> Pass<W> for ConeAbstract {
    fn run_pass(
        &self,
        graph: &mut CompileGraph,
        _: &CompilerOptions,
        _: &CompilerInput<'_, W>,
        _: &mut AnalysisInfos,
    ) {
        if try_abstract_cone(graph) {
            trace!("ConeAbstract replaced a marker-delimited cone");
        }
    }

    fn status_message(&self) -> &'static str {
        "Abstracting marker-delimited cones"
    }

    fn driver_key(&self) -> &'static str {
        "cone-abstract"
    }
}

fn comparator_output(mode: ComparatorMode, input: u8, side: u8) -> u8 {
    match mode {
        ComparatorMode::Compare => {
            if input >= side {
                input
            } else {
                0
            }
        }
        ComparatorMode::Subtract => input.saturating_sub(side),
    }
}

fn node_delay(ty: &NodeType) -> Option<u8> {
    match ty {
        NodeType::Comparator {
            facing_diode: false,
            ..
        } => Some(1),
        NodeType::Constant => Some(0),
        NodeType::AnalogLut1 {
            delay,
            sampled: true,
            ..
        } => Some(*delay),
        NodeType::AnalogLut2 {
            delay,
            sampled: true,
            ..
        } => Some(*delay),
        _ => None,
    }
}

pub fn try_abstract_cone(graph: &mut CompileGraph) -> bool {
    // Collect ports, then group outputs into components (outputs
    // whose backward-reachable interiors intersect) so unrelated
    // parts in the same plot do not block or contaminate each other.
    let mut all_inputs: Vec<NodeIdx> = Vec::new();
    let mut all_outputs: Vec<NodeIdx> = Vec::new();
    for idx in graph.node_indices() {
        if let Some(port) = &graph[idx].annotations.port {
            if port.is_input {
                all_inputs.push(idx);
            } else {
                all_outputs.push(idx);
            }
        }
    }
    if all_inputs.is_empty() || all_outputs.is_empty() {
        return false;
    }
    let backward_of = |graph: &CompileGraph, out: NodeIdx| -> FxHashSet<NodeIdx> {
        let mut seen: FxHashSet<NodeIdx> = FxHashSet::default();
        let mut stack = vec![out];
        while let Some(idx) = stack.pop() {
            for prev in graph.neighbors(idx, Direction::Incoming) {
                if seen.insert(prev) {
                    stack.push(prev);
                }
            }
        }
        seen
    };
    let mut groups: Vec<Vec<NodeIdx>> = Vec::new();
    let mut group_reach: Vec<FxHashSet<NodeIdx>> = Vec::new();
    for out in all_outputs {
        let reach = backward_of(graph, out);
        let mut placed = false;
        for (group, group_set) in groups.iter_mut().zip(group_reach.iter_mut()) {
            if !group_set.is_disjoint(&reach) {
                group.push(out);
                group_set.extend(reach.iter().copied());
                placed = true;
                break;
            }
        }
        if !placed {
            groups.push(vec![out]);
            group_reach.push(reach);
        }
    }
    let mut any = false;
    for (outputs, reach) in groups.into_iter().zip(group_reach) {
        let inputs: Vec<NodeIdx> = all_inputs
            .iter()
            .copied()
            .filter(|idx| reach.contains(idx))
            .collect();
        if try_abstract_cone_ports(graph, inputs, outputs) {
            any = true;
        }
    }
    any
}

fn try_abstract_cone_ports(
    graph: &mut CompileGraph,
    mut inputs: Vec<NodeIdx>,
    outputs: Vec<NodeIdx>,
) -> bool {
    if inputs.is_empty() || inputs.len() > 2 || outputs.is_empty() {
        return false;
    }
    inputs.sort_by_key(|idx| graph[*idx].annotations.port.as_ref().unwrap().name.clone());
    let input_set: FxHashSet<NodeIdx> = inputs.iter().copied().collect();
    let output_set: FxHashSet<NodeIdx> = outputs.iter().copied().collect();
    if !input_set.is_disjoint(&output_set) {
        return false;
    }

    // Interior: forward-reachable from inputs and backward-reachable
    // to outputs, excluding the ports themselves.
    let mut forward: FxHashSet<NodeIdx> = FxHashSet::default();
    let mut stack: Vec<NodeIdx> = inputs.clone();
    while let Some(idx) = stack.pop() {
        for next in graph.neighbors(idx, Direction::Outgoing) {
            if !input_set.contains(&next) && forward.insert(next) {
                stack.push(next);
            }
        }
    }
    let mut backward: FxHashSet<NodeIdx> = FxHashSet::default();
    let mut stack: Vec<NodeIdx> = outputs.clone();
    while let Some(idx) = stack.pop() {
        for prev in graph.neighbors(idx, Direction::Incoming) {
            if !output_set.contains(&prev) && backward.insert(prev) {
                stack.push(prev);
            }
        }
    }
    let interior: FxHashSet<NodeIdx> = forward
        .intersection(&backward)
        .copied()
        .filter(|idx| !output_set.contains(idx))
        .collect();
    if interior.is_empty() || interior.len() <= outputs.len() {
        return false;
    }

    // Validate interior nodes and boundary edges.
    for &idx in &interior {
        let node = &graph[idx];
        if node.is_input || node.is_output || node.state.pending_tick {
            return false;
        }
        if node_delay(&node.ty).is_none() {
            return false;
        }
        for edge in graph.edges(idx, Direction::Incoming) {
            let source = edge.source();
            // Constants (container overrides) may feed the cone
            // without being reachable from the input ports; they
            // are fixed-value predecessors and are not removed,
            // so sharing one with the outside is fine.
            if !interior.contains(&source)
                && !input_set.contains(&source)
                && graph[source].ty != NodeType::Constant
            {
                return false;
            }
        }
        for edge in graph.edges(idx, Direction::Outgoing) {
            let target = edge.target();
            if !interior.contains(&target) && !output_set.contains(&target) {
                return false;
            }
        }
    }

    // Levelize: level(node) = level(predecessor) + delay(node) must
    // agree on every path (constants are available at every level).
    let mut levels: FxHashMap<NodeIdx, u16> = FxHashMap::default();
    for &idx in &inputs {
        levels.insert(idx, 0);
    }
    let mut remaining: Vec<NodeIdx> = interior.iter().copied().collect();
    let mut ordered: Vec<NodeIdx> = Vec::new();
    while !remaining.is_empty() {
        let mut progress = false;
        remaining.retain(|&idx| {
            let delay = node_delay(&graph[idx].ty).unwrap() as u16;
            let mut level: Option<u16> = None;
            for edge in graph.edges(idx, Direction::Incoming) {
                let source = edge.source();
                if graph[source].ty == NodeType::Constant {
                    continue;
                }
                let Some(&pred_level) = levels.get(&source) else {
                    return true; // predecessor not levelized yet
                };
                let candidate = pred_level.saturating_add(delay);
                match level {
                    None => level = Some(candidate),
                    Some(existing) if existing != candidate => {
                        level = Some(u16::MAX); // inconsistent marker
                    }
                    _ => {}
                }
            }
            match level {
                Some(u16::MAX) => {
                    levels.insert(idx, u16::MAX);
                    ordered.push(idx);
                    progress = true;
                    false
                }
                Some(level) => {
                    levels.insert(idx, level);
                    ordered.push(idx);
                    progress = true;
                    false
                }
                None => {
                    // Only constant predecessors (or none): level is
                    // its own delay from the inputs' time origin.
                    levels.insert(idx, delay);
                    ordered.push(idx);
                    progress = true;
                    false
                }
            }
        });
        if !progress {
            return false; // cycle
        }
    }
    if levels.values().any(|level| *level == u16::MAX) {
        return false;
    }
    ordered.sort_by_key(|idx| levels[idx]);
    // Constant predecessors get evaluation slots too (they are not
    // interior and survive the replacement).
    let mut constants: Vec<NodeIdx> = Vec::new();
    for &idx in &interior {
        for edge in graph.edges(idx, Direction::Incoming) {
            let source = edge.source();
            if graph[source].ty == NodeType::Constant && !constants.contains(&source) {
                constants.push(source);
            }
        }
    }
    constants.extend(ordered);
    let ordered = constants;

    // Per-output delay and link type of the cone contribution.
    struct OutputPlan {
        idx: NodeIdx,
        delay: u8,
        link_ty: LinkType,
        table: Vec<u8>,
        external: bool,
    }
    let mut plans: Vec<OutputPlan> = Vec::new();
    for &out_idx in &outputs {
        let mut delay: Option<u16> = None;
        let mut link_ty: Option<LinkType> = None;
        let mut external = false;
        let mut cone_edges = 0usize;
        for edge in graph.edges(out_idx, Direction::Incoming) {
            let source = edge.source();
            if !interior.contains(&source) && !input_set.contains(&source) {
                external = true; // external contribution to the sink stays
                continue;
            }
            cone_edges += 1;
            // Multiple branches merging at the output expose a
            // transient maximum (e.g. a momentary zero when one
            // branch falls before another rises in the same tick)
            // that a single sampled LUT cannot reproduce; downstream
            // state such as a lamp's delayed turn-off can observe
            // the difference at tick boundaries. Only abstract
            // single-edge outputs.
            if cone_edges > 1 {
                return false;
            }
            let source_level = levels[&source];
            match delay {
                None => delay = Some(source_level),
                Some(existing) if existing != source_level => return false,
                _ => {}
            }
            match link_ty {
                None => link_ty = Some(edge.weight().ty),
                Some(existing) if existing != edge.weight().ty => return false,
                _ => {}
            }
        }
        let (Some(delay), Some(link_ty)) = (delay, link_ty) else {
            return false;
        };
        if delay == 0 || delay > 255 {
            return false;
        }
        let delay = delay as u8;
        plans.push(OutputPlan {
            idx: out_idx,
            delay,
            link_ty,
            table: Vec::new(),
            external,
        });
    }

    // Enumerate the cone function over all input strengths.
    // Precompute an evaluation plan (per-node kind and predecessor
    // positions) once, then run all 16/256 combinations over a
    // reusable value vector: building a hash map per combination
    // dominated compile time for wide cones.
    enum EvalKind {
        Comparator {
            mode: ComparatorMode,
            far_input: Option<u8>,
        },
        Constant(u8),
        Lut1([u8; 16]),
        Lut2(Box<[u8; 256]>),
    }
    struct EvalStep {
        kind: EvalKind,
        // (value position, link weight, is side link)
        edges: Vec<(usize, u8, bool)>,
    }
    let position: FxHashMap<NodeIdx, usize> = ordered
        .iter()
        .enumerate()
        .map(|(pos, idx)| (*idx, pos))
        .collect();
    let input_pos = |idx: NodeIdx| -> Option<usize> {
        if idx == inputs[0] {
            Some(ordered.len())
        } else if inputs.len() == 2 && idx == inputs[1] {
            Some(ordered.len() + 1)
        } else {
            position.get(&idx).copied()
        }
    };
    let mut steps: Vec<EvalStep> = Vec::with_capacity(ordered.len());
    for &idx in &ordered {
        let kind = match &graph[idx].ty {
            NodeType::Comparator {
                mode, far_input, ..
            } => EvalKind::Comparator {
                mode: *mode,
                far_input: *far_input,
            },
            NodeType::Constant => EvalKind::Constant(graph[idx].state.output_strength),
            NodeType::AnalogLut1 { table, .. } => EvalKind::Lut1(*table),
            NodeType::AnalogLut2 { table, .. } => EvalKind::Lut2(table.clone()),
            _ => return false,
        };
        let mut edges = Vec::new();
        if !matches!(kind, EvalKind::Constant(_)) {
            for edge in graph.edges(idx, Direction::Incoming) {
                let Some(pos) = input_pos(edge.source()) else {
                    return false;
                };
                edges.push((pos, edge.weight().ss, edge.weight().ty == LinkType::Side));
            }
        }
        steps.push(EvalStep { kind, edges });
    }
    // Per-output delivered-strength sources (position, weight).
    let mut plan_sources: Vec<Vec<(usize, u8)>> = Vec::with_capacity(plans.len());
    for plan in &plans {
        let mut sources = Vec::new();
        for edge in graph.edges(plan.idx, Direction::Incoming) {
            let source = edge.source();
            if interior.contains(&source) || input_set.contains(&source) {
                let Some(pos) = input_pos(source) else {
                    return false;
                };
                sources.push((pos, edge.weight().ss));
            }
        }
        plan_sources.push(sources);
    }
    let mut values = vec![0u8; ordered.len() + 2];
    let mut evaluate = |values: &mut [u8], a: u8, b: u8| {
        values[ordered.len()] = a;
        values[ordered.len() + 1] = b;
        for (pos, step) in steps.iter().enumerate() {
            values[pos] = match &step.kind {
                EvalKind::Constant(value) => *value,
                kind => {
                    let mut default_input = 0u8;
                    let mut side_input = 0u8;
                    for &(src, weight, side) in &step.edges {
                        let value = values[src].saturating_sub(weight);
                        if side {
                            side_input = side_input.max(value);
                        } else {
                            default_input = default_input.max(value);
                        }
                    }
                    match kind {
                        EvalKind::Comparator { mode, far_input } => {
                            let input = match far_input {
                                Some(far) if default_input < 15 => *far,
                                _ => default_input,
                            };
                            comparator_output(*mode, input, side_input)
                        }
                        EvalKind::Lut1(table) => table[default_input as usize],
                        EvalKind::Lut2(table) => {
                            table[default_input as usize * 16 + side_input as usize]
                        }
                        EvalKind::Constant(_) => unreachable!(),
                    }
                }
            };
        }
    };
    let combos: Vec<(u8, u8)> = if inputs.len() == 1 {
        (0..16u8).map(|a| (a, 0)).collect()
    } else {
        (0..16u8)
            .flat_map(|a| (0..16u8).map(move |b| (a, b)))
            .collect()
    };
    // Evaluate each input combination once for all output plans.
    for &(a, b) in &combos {
        evaluate(&mut values, a, b);
        for (plan, sources) in plans.iter_mut().zip(&plan_sources) {
            let delivered = sources
                .iter()
                .map(|&(pos, weight)| values[pos].saturating_sub(weight))
                .max()
                .unwrap_or(0);
            plan.table.push(delivered);
        }
    }

    // Initial-state consistency: current interior outputs must match
    // the function at the current input strengths.
    let current_a = graph[inputs[0]].state.output_strength.min(15);
    let current_b = if inputs.len() == 2 {
        graph[inputs[1]].state.output_strength.min(15)
    } else {
        0
    };
    evaluate(&mut values, current_a, current_b);
    for &idx in &interior {
        if graph[idx].state.output_strength != values[position[&idx]] {
            return false;
        }
    }

    // Type checks, recorded on the port annotations. The full table
    // is exact for every input value, so a violated input group does
    // not block replacement; it is recorded as unverified.
    for (input_index, &idx) in inputs.iter().enumerate() {
        let respects = {
            let port = graph[idx].annotations.port.as_ref().unwrap();
            plans.iter().all(|plan| {
                (0..16u8).all(|x| {
                    (0..16u8).all(|y| {
                        if !port.signal_type.equivalent(x, y) {
                            return true;
                        }
                        if inputs.len() == 1 {
                            plan.table[x as usize] == plan.table[y as usize]
                        } else if input_index == 0 {
                            (0..16).all(|b| {
                                plan.table[x as usize * 16 + b] == plan.table[y as usize * 16 + b]
                            })
                        } else {
                            (0..16).all(|a| {
                                plan.table[a * 16 + x as usize] == plan.table[a * 16 + y as usize]
                            })
                        }
                    })
                })
            })
        };
        // A type that distinguishes Empty from driven 0 cannot be
        // verified by strength enumeration alone (there is no
        // runtime Empty), so do not claim verification for it.
        let respects = respects
            && !graph[idx]
                .annotations
                .port
                .as_ref()
                .unwrap()
                .signal_type
                .has_empty();
        graph[idx].annotations.port.as_mut().unwrap().verified = Some(respects);
    }

    // Replace: one sampled LUT per output port.
    for plan in plans {
        let initial = {
            let index = if inputs.len() == 1 {
                current_a as usize
            } else {
                current_a as usize * 16 + current_b as usize
            };
            plan.table[index]
        };
        let ty = if inputs.len() == 1 {
            let mut table = [0u8; 16];
            table.copy_from_slice(&plan.table);
            NodeType::AnalogLut1 {
                table,
                stages: Vec::new(),
                delay: plan.delay,
                sampled: true,
            }
        } else {
            let mut table = Box::new([0u8; 256]);
            table.copy_from_slice(&plan.table);
            NodeType::AnalogLut2 {
                table,
                stages: Vec::new(),
                delay: plan.delay,
                sampled: true,
            }
        };
        let lut = graph.add_node(CompileNode {
            ty,
            block: Default::default(),
            name: None,
            state: NodeState::comparator(initial > 0, initial),
            is_input: false,
            is_output: false,
            annotations: Annotations::default(),
        });
        graph.add_edge(inputs[0], lut, CompileLink::default(0));
        if inputs.len() == 2 {
            graph.add_edge(inputs[1], lut, CompileLink::side(0));
        }
        graph.add_edge(lut, plan.idx, CompileLink::new(plan.link_ty, 0));
        // The enumerated table is classified by the output type,
        // but an external contribution to the sink is not part of
        // the enumeration, so verification is only claimed without one.
        let port = graph[plan.idx].annotations.port.as_mut().unwrap();
        // Empty has no runtime representation, so a type that
        // distinguishes it cannot be claimed verified either.
        port.verified = if plan.external || port.signal_type.has_empty() {
            None
        } else {
            Some(true)
        };
    }
    for idx in interior {
        graph.remove_node(idx);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analog_formula::AnalogFormula;
    use crate::compile_graph::PortAnnotation;
    use crate::signal_type::SignalTypeRegistry;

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

    fn port(name: &str, is_input: bool, ty: &str) -> PortAnnotation {
        PortAnnotation {
            name: name.to_owned(),
            is_input,
            type_name: ty.to_owned(),
            signal_type: SignalTypeRegistry::default().get(ty).unwrap().clone(),
            verified: None,
        }
    }

    fn comparator(mode: ComparatorMode, output: u8) -> CompileNode {
        node(
            NodeType::Comparator {
                mode,
                far_input: None,
                facing_diode: false,
            },
            NodeState::comparator(output > 0, output),
        )
    }

    /// a - b cone: subtract comparator then compare identity stage,
    /// delay 2, feeding a lamp marked out:y.
    fn sub_cone(a: u8, b: u8) -> (CompileGraph, NodeIdx, NodeIdx, NodeIdx) {
        let mut graph = CompileGraph::default();
        let mut in_a = comparator(ComparatorMode::Compare, a);
        in_a.annotations.port = Some(port("a", true, "Analog"));
        in_a.is_input = true;
        let a_idx = graph.add_node(in_a);
        let mut in_b = comparator(ComparatorMode::Compare, b);
        in_b.annotations.port = Some(port("b", true, "Analog"));
        in_b.is_input = true;
        let b_idx = graph.add_node(in_b);
        let sub = graph.add_node(comparator(ComparatorMode::Subtract, a.saturating_sub(b)));
        let identity = graph.add_node(comparator(ComparatorMode::Compare, a.saturating_sub(b)));
        let mut lamp = node(NodeType::Lamp, NodeState::simple(a > b));
        lamp.annotations.port = Some(port("y", false, "Bool"));
        lamp.is_output = true;
        let lamp_idx = graph.add_node(lamp);
        graph.add_edge(a_idx, sub, CompileLink::default(0));
        graph.add_edge(b_idx, sub, CompileLink::side(0));
        graph.add_edge(sub, identity, CompileLink::default(0));
        graph.add_edge(identity, lamp_idx, CompileLink::default(0));
        (graph, a_idx, b_idx, lamp_idx)
    }

    #[test]
    fn sub_cone_abstracts_to_sampled_formula_lut() {
        let (mut graph, _a, _b, lamp) = sub_cone(9, 5);
        assert!(try_abstract_cone(&mut graph));
        let luts: Vec<_> = graph
            .all_node_weights()
            .filter_map(|node| match &node.ty {
                NodeType::AnalogLut2 {
                    table,
                    delay,
                    sampled,
                    ..
                } => Some((table.clone(), *delay, *sampled)),
                _ => None,
            })
            .collect();
        assert_eq!(luts.len(), 1);
        assert_eq!(luts[0].1, 2);
        assert!(luts[0].2);
        assert_eq!(
            AnalogFormula::fit(&luts[0].0),
            Some(AnalogFormula::SubFloor)
        );
        assert_eq!(
            graph[lamp].annotations.port.as_ref().unwrap().verified,
            Some(true)
        );
        // Interior comparators are gone; ports remain.
        assert_eq!(graph.node_count(), 4);
    }

    /// a + b cone from constants: 15 - ((15 - a) - b), with b
    /// delayed one level so every path is levelized. Constants
    /// (container overrides in a real build) feed the cone but are
    /// not reachable from the input ports.
    #[test]
    fn add_cone_with_constants_abstracts() {
        let (a, b) = (9u8, 5u8);
        let mut graph = CompileGraph::default();
        let mut in_a = comparator(ComparatorMode::Compare, a);
        in_a.annotations.port = Some(port("a", true, "Analog"));
        in_a.is_input = true;
        let a_idx = graph.add_node(in_a);
        let mut in_b = comparator(ComparatorMode::Compare, b);
        in_b.annotations.port = Some(port("b", true, "Analog"));
        in_b.is_input = true;
        let b_idx = graph.add_node(in_b);
        let constant =
            |graph: &mut CompileGraph| graph.add_node(node(NodeType::Constant, NodeState::ss(15)));
        let c1 = constant(&mut graph);
        let c2 = constant(&mut graph);
        let b_id = graph.add_node(comparator(ComparatorMode::Compare, b));
        let l1 = graph.add_node(comparator(ComparatorMode::Subtract, 15 - a));
        let l2 = graph.add_node(comparator(
            ComparatorMode::Subtract,
            (15 - a).saturating_sub(b),
        ));
        let l3 = graph.add_node(comparator(
            ComparatorMode::Subtract,
            15 - (15 - a).saturating_sub(b),
        ));
        let mut lamp = node(NodeType::Lamp, NodeState::simple(true));
        lamp.annotations.port = Some(port("y", false, "Bool"));
        lamp.is_output = true;
        let lamp_idx = graph.add_node(lamp);
        graph.add_edge(b_idx, b_id, CompileLink::default(0));
        graph.add_edge(c1, l1, CompileLink::default(0));
        graph.add_edge(a_idx, l1, CompileLink::side(0));
        graph.add_edge(l1, l2, CompileLink::default(0));
        graph.add_edge(b_id, l2, CompileLink::side(0));
        graph.add_edge(c2, l3, CompileLink::default(0));
        graph.add_edge(l2, l3, CompileLink::side(0));
        graph.add_edge(l3, lamp_idx, CompileLink::default(0));

        assert!(try_abstract_cone(&mut graph));
        let luts: Vec<_> = graph
            .all_node_weights()
            .filter_map(|node| match &node.ty {
                NodeType::AnalogLut2 { table, delay, .. } => Some((table.clone(), *delay)),
                _ => None,
            })
            .collect();
        assert_eq!(luts.len(), 1);
        assert_eq!(luts[0].1, 3);
        assert_eq!(AnalogFormula::fit(&luts[0].0), Some(AnalogFormula::AddCap));
    }

    #[test]
    fn cone_with_inconsistent_initial_state_is_rejected() {
        let (mut graph, _a, _b, _lamp) = sub_cone(9, 5);
        // Corrupt an interior output: transient in flight.
        for idx in graph.node_indices().collect::<Vec<_>>() {
            if graph[idx].annotations.port.is_none()
                && matches!(graph[idx].ty, NodeType::Comparator { .. })
            {
                graph[idx].state.output_strength = 3;
                break;
            }
        }
        assert!(!try_abstract_cone(&mut graph));
    }

    #[test]
    fn cone_with_multi_branch_output_is_rejected() {
        // Two interior branches merging at the lamp expose a
        // transient maximum a single sampled LUT cannot reproduce
        // (found by fuzzing: a momentary zero schedules the lamp's
        // delayed turn-off in the original but not after folding).
        let (mut graph, _a, _b, lamp) = sub_cone(9, 5);
        // The subtract stage (two inputs) feeds a second identity
        // branch at the same level as the existing one.
        let sub = graph
            .node_indices()
            .find(|idx| {
                graph[*idx].annotations.port.is_none()
                    && matches!(graph[*idx].ty, NodeType::Comparator { .. })
                    && graph.neighbors(*idx, Direction::Incoming).count() == 2
            })
            .unwrap();
        let extra = graph.add_node(comparator(ComparatorMode::Compare, 4));
        graph.add_edge(sub, extra, CompileLink::default(0));
        graph.add_edge(extra, lamp, CompileLink::default(0));
        assert!(!try_abstract_cone(&mut graph));
    }

    #[test]
    fn cone_with_external_tap_is_rejected() {
        let (mut graph, _a, _b, _lamp) = sub_cone(9, 5);
        let extra = graph.add_node(node(NodeType::Lamp, NodeState::simple(false)));
        let interior = graph
            .node_indices()
            .find(|idx| {
                graph[*idx].annotations.port.is_none()
                    && matches!(graph[*idx].ty, NodeType::Comparator { .. })
            })
            .unwrap();
        graph.add_edge(interior, extra, CompileLink::default(0));
        assert!(!try_abstract_cone(&mut graph));
    }
}
