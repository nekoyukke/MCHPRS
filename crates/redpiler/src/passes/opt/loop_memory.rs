//! # [`LoopMemory`]
//!
//! This pass abstracts a ring of delay-1 repeaters or comparators (a
//! loop memory) into lazy ports sharing one slot tape. The slot
//! pattern rotates by one position per redstone tick, so simulating
//! every element every tick is wasted work: each tap on the ring
//! becomes a [`NodeType::LoopMemory`] read port that computes its
//! output from the tick generation and only wakes at run boundaries
//! of the pattern.
//!
//! Repeater rings may have external write inputs: a ring repeater fed
//! by outside sources in addition to its predecessor becomes a write
//! port. A write latches during a tick interval (short pulses still
//! write, like the repeater would power) and takes effect next tick
//! on the tape cell arriving at that position, merging by maximum
//! (an external input can power the ring repeater, not depower it).
//! Reads in the write tick itself still see the old value.
//!
//! Comparator rings transform values every lap. When every comparator
//! has the same function `h` (same mode, side strength, far input,
//! and predecessor link decay), a slot value passing one element
//! becomes `h(value)`; with only 16 strengths the backend tabulates
//! powers of `h` and evaluates lazily. Side inputs must be constants
//! (folded into `h`); comparator rings with external write inputs are
//! not folded.
//!
//! Folding is conservative: elements must not face a diode or be
//! inputs/outputs, pending-tick state must be consistent with the
//! rotation (a repeater that would change needs a pending tick; a
//! spurious pending tick that would power a repeater out of rotation
//! rejects the ring), taps must leave the ring, and folding must
//! strictly reduce the node count.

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

pub struct LoopMemory;

impl<W: World> Pass<W> for LoopMemory {
    fn run_pass(
        &self,
        graph: &mut CompileGraph,
        _: &CompilerOptions,
        _: &CompilerInput<'_, W>,
        _: &mut AnalysisInfos,
    ) {
        let mut total = 0;
        while try_fold_ring(graph) || try_fold_comparator_ring(graph) {
            total += 1;
        }
        trace!("LoopMemory folded {} rings", total);
    }

    fn status_message(&self) -> &'static str {
        "Abstracting loop memories"
    }

    fn driver_key(&self) -> &'static str {
        "loop-memory"
    }
}

fn is_ring_repeater(graph: &CompileGraph, idx: NodeIdx) -> bool {
    let node = &graph[idx];
    matches!(
        node.ty,
        NodeType::Repeater {
            delay: 1,
            facing_diode: false
        }
    ) && !node.is_input
        && !node.is_output
        && !node.state.repeater_locked
        && node.state.output_strength == if node.state.powered { 15 } else { 0 }
}

/// The unique ring successor of a repeater: its only outgoing
/// neighbour that is also a ring repeater candidate. Incoming edges
/// are validated by the caller once the ring is known (one
/// predecessor link plus optional external write links, no side
/// inputs).
fn ring_successor(graph: &CompileGraph, idx: NodeIdx) -> Option<NodeIdx> {
    if !is_ring_repeater(graph, idx) {
        return None;
    }
    if graph
        .edges(idx, Direction::Incoming)
        .any(|edge| edge.weight().ty != LinkType::Default)
    {
        return None;
    }
    let mut successor = None;
    for edge in graph.edges(idx, Direction::Outgoing) {
        if is_ring_repeater(graph, edge.target()) {
            if successor.is_some() {
                return None;
            }
            successor = Some(edge.target());
        }
    }
    successor
}

/// Find a cycle in a successor functional graph.
fn find_cycle(
    graph: &CompileGraph,
    successor: impl Fn(&CompileGraph, NodeIdx) -> Option<NodeIdx>,
) -> Option<Vec<NodeIdx>> {
    let mut visited: FxHashSet<NodeIdx> = FxHashSet::default();
    for start in graph.node_indices().collect::<Vec<_>>() {
        if visited.contains(&start) || successor(graph, start).is_none() {
            continue;
        }
        let mut path = Vec::new();
        let mut positions: FxHashMap<NodeIdx, usize> = FxHashMap::default();
        let mut current = start;
        let ring = loop {
            if let Some(&pos) = positions.get(&current) {
                break Some(path[pos..].to_vec());
            }
            if visited.contains(&current) {
                break None;
            }
            let Some(next) = successor(graph, current) else {
                break None;
            };
            positions.insert(current, path.len());
            path.push(current);
            current = next;
        };
        visited.extend(path);
        if let Some(ring) = ring
            && ring.len() >= 3
        {
            return Some(ring);
        }
    }
    None
}

struct Tap {
    offset: usize,
    target: NodeIdx,
    link: CompileLink,
}

struct Write {
    offset: usize,
    inputs: Vec<(NodeIdx, CompileLink)>,
}

/// Replace a validated ring by read/write ports sharing one group.
fn emit_ports(
    graph: &mut CompileGraph,
    ring: &[NodeIdx],
    slots: Box<[u8]>,
    transform: [u8; 16],
    taps: Vec<Tap>,
    writes: Vec<Write>,
) -> bool {
    if taps.is_empty() || taps.len() + writes.len() >= ring.len() {
        return false;
    }
    let group = ring[0].index() as u32 | 0x8000_0000;
    for tap in taps {
        let initial_output = slots[tap.offset];
        let read_port = graph.add_node(CompileNode {
            ty: NodeType::LoopMemory {
                slots: slots.clone(),
                offset: tap.offset as u16,
                group,
                write_offset: None,
                transform,
            },
            block: Default::default(),
            name: None,
            state: NodeState::comparator(initial_output > 0, initial_output),
            is_input: false,
            is_output: false,
            annotations: Annotations::default(),
        });
        graph.add_edge(read_port, tap.target, tap.link);
    }
    for write in writes {
        let initial_output = slots[write.offset];
        let write_port = graph.add_node(CompileNode {
            ty: NodeType::LoopMemory {
                slots: slots.clone(),
                offset: write.offset as u16,
                group,
                write_offset: Some(write.offset as u16),
                transform,
            },
            block: Default::default(),
            name: None,
            state: NodeState::comparator(initial_output > 0, initial_output),
            is_input: false,
            is_output: false,
            annotations: Annotations::default(),
        });
        for (source, link) in write.inputs {
            graph.add_edge(source, write_port, link);
        }
    }
    for idx in ring {
        graph.remove_node(*idx);
    }
    true
}

fn collect_taps(graph: &CompileGraph, ring: &[NodeIdx]) -> Option<Vec<Tap>> {
    let period = ring.len();
    let in_ring: FxHashSet<NodeIdx> = ring.iter().copied().collect();
    let mut taps = Vec::new();
    for (offset, &idx) in ring.iter().enumerate() {
        for edge in graph.edges(idx, Direction::Outgoing) {
            let target = edge.target();
            if target == ring[(offset + 1) % period] {
                continue;
            }
            if in_ring.contains(&target) {
                return None;
            }
            taps.push(Tap {
                offset,
                target,
                link: *edge.weight(),
            });
        }
    }
    Some(taps)
}

/// Find and fold one repeater ring (with optional write ports).
fn try_fold_ring(graph: &mut CompileGraph) -> bool {
    let Some(ring) = find_cycle(graph, ring_successor) else {
        return false;
    };
    let period = ring.len();
    let in_ring: FxHashSet<NodeIdx> = ring.iter().copied().collect();
    let Some(taps) = collect_taps(graph, &ring) else {
        return false;
    };
    let mut writes: Vec<Write> = Vec::new();
    for (offset, &idx) in ring.iter().enumerate() {
        let predecessor = ring[(offset + period - 1) % period];
        let mut predecessor_links = 0;
        let mut write_inputs: Vec<(NodeIdx, CompileLink)> = Vec::new();
        let mut write_powered = false;
        for edge in graph.edges(idx, Direction::Incoming) {
            let source = edge.source();
            if source == predecessor {
                predecessor_links += 1;
            } else if in_ring.contains(&source) {
                return false;
            } else {
                write_powered |= graph[source]
                    .state
                    .output_strength
                    .saturating_sub(edge.weight().ss)
                    > 0;
                write_inputs.push((source, *edge.weight()));
            }
        }
        if predecessor_links == 0 {
            return false;
        }
        // Rotation consistency: next tick this repeater is powered
        // iff its predecessor is powered or a write input is powered.
        let expected = graph[predecessor].state.powered || write_powered;
        let node = &graph[idx];
        if node.state.powered != expected && !node.state.pending_tick {
            return false;
        }
        if node.state.pending_tick && !node.state.powered && !expected {
            // A pending tick would power it out of rotation
            // (pulse extension with nothing to extend).
            return false;
        }
        if !write_inputs.is_empty() {
            writes.push(Write {
                offset,
                inputs: write_inputs,
            });
        }
    }
    let slots: Box<[u8]> = ring
        .iter()
        .map(|idx| if graph[*idx].state.powered { 15 } else { 0 })
        .collect();
    emit_ports(
        graph,
        &ring,
        slots,
        core::array::from_fn(|x| x as u8),
        taps,
        writes,
    )
}

fn is_ring_comparator(graph: &CompileGraph, idx: NodeIdx) -> bool {
    let node = &graph[idx];
    matches!(
        node.ty,
        NodeType::Comparator {
            facing_diode: false,
            ..
        }
    ) && !node.is_input
        && !node.is_output
}

fn comparator_successor(graph: &CompileGraph, idx: NodeIdx) -> Option<NodeIdx> {
    if !is_ring_comparator(graph, idx) {
        return None;
    }
    let mut successor = None;
    for edge in graph.edges(idx, Direction::Outgoing) {
        if is_ring_comparator(graph, edge.target()) {
            if successor.is_some() {
                return None;
            }
            successor = Some(edge.target());
        }
    }
    successor
}

/// The function one ring comparator applies to its predecessor's
/// output strength, or `None` if its inputs are not ring-shaped
/// (exactly one default input from the predecessor, side inputs only
/// from constants).
fn comparator_transform(
    graph: &CompileGraph,
    idx: NodeIdx,
    predecessor: NodeIdx,
) -> Option<[u8; 16]> {
    let NodeType::Comparator {
        mode, far_input, ..
    } = graph[idx].ty
    else {
        return None;
    };
    let mut default_decay: Option<u8> = None;
    let mut side_strength = 0u8;
    for edge in graph.edges(idx, Direction::Incoming) {
        let source = edge.source();
        match edge.weight().ty {
            LinkType::Default => {
                if source != predecessor || default_decay.is_some() {
                    return None;
                }
                default_decay = Some(edge.weight().ss);
            }
            LinkType::Side => {
                if graph[source].ty != NodeType::Constant {
                    return None;
                }
                side_strength = side_strength.max(
                    graph[source]
                        .state
                        .output_strength
                        .saturating_sub(edge.weight().ss),
                );
            }
        }
    }
    let decay = default_decay?;
    Some(core::array::from_fn(|x| {
        let mut input = (x as u8).saturating_sub(decay);
        if let Some(far) = far_input
            && input < 15
        {
            input = far;
        }
        match mode {
            ComparatorMode::Compare => {
                if input >= side_strength {
                    input
                } else {
                    0
                }
            }
            ComparatorMode::Subtract => input.saturating_sub(side_strength),
        }
    }))
}

/// Find and fold one comparator ring with a uniform transform.
fn try_fold_comparator_ring(graph: &mut CompileGraph) -> bool {
    let Some(ring) = find_cycle(graph, comparator_successor) else {
        return false;
    };
    let period = ring.len();
    let Some(taps) = collect_taps(graph, &ring) else {
        return false;
    };
    let mut transform: Option<[u8; 16]> = None;
    for (offset, &idx) in ring.iter().enumerate() {
        let predecessor = ring[(offset + period - 1) % period];
        let Some(h) = comparator_transform(graph, idx, predecessor) else {
            return false;
        };
        match transform {
            None => transform = Some(h),
            Some(existing) if existing != h => return false,
            _ => {}
        }
        // Rotation consistency: output must already be h(predecessor),
        // or a pending tick must be on its way to making it so. A
        // spurious pending tick is rejected conservatively.
        let expected = h[graph[predecessor].state.output_strength as usize];
        let node = &graph[idx];
        if node.state.output_strength != expected && !node.state.pending_tick {
            return false;
        }
        if node.state.pending_tick && node.state.output_strength == expected {
            return false;
        }
    }
    let slots: Box<[u8]> = ring
        .iter()
        .map(|idx| graph[*idx].state.output_strength)
        .collect();
    emit_ports(graph, &ring, slots, transform.unwrap(), taps, Vec::new())
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// A ring of `pattern.len()` repeaters with a lamp tap on offset 0.
    fn ring(pattern: &[bool]) -> (CompileGraph, NodeIdx) {
        let mut graph = CompileGraph::default();
        let lamp = graph.add_node(node(NodeType::Lamp, NodeState::simple(pattern[0])));
        let repeaters: Vec<NodeIdx> = pattern
            .iter()
            .enumerate()
            .map(|(i, powered)| {
                let mut state = NodeState::repeater(*powered, false);
                // Pending wherever the pattern would change next tick.
                state.pending_tick = *powered != pattern[(i + pattern.len() - 1) % pattern.len()];
                graph.add_node(node(
                    NodeType::Repeater {
                        delay: 1,
                        facing_diode: false,
                    },
                    state,
                ))
            })
            .collect();
        for (i, repeater) in repeaters.iter().enumerate() {
            graph.add_edge(
                *repeater,
                repeaters[(i + 1) % repeaters.len()],
                CompileLink::default(0),
            );
        }
        graph.add_edge(repeaters[0], lamp, CompileLink::default(0));
        (graph, lamp)
    }

    fn loop_ports(graph: &CompileGraph) -> Vec<(Box<[u8]>, u16, Option<u16>, [u8; 16])> {
        graph
            .all_node_weights()
            .filter_map(|node| match &node.ty {
                NodeType::LoopMemory {
                    slots,
                    offset,
                    write_offset,
                    transform,
                    ..
                } => Some((slots.clone(), *offset, *write_offset, *transform)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn repeater_ring_folds_to_read_port() {
        let (mut graph, _lamp) = ring(&[true, false, false, true]);
        assert!(try_fold_ring(&mut graph));
        let loops = loop_ports(&graph);
        assert_eq!(loops.len(), 1);
        assert_eq!(&*loops[0].0, &[15, 0, 0, 15]);
        assert_eq!(loops[0].1, 0);
        assert_eq!(loops[0].2, None);
        assert_eq!(
            graph
                .all_node_weights()
                .filter(|node| matches!(node.ty, NodeType::Repeater { .. }))
                .count(),
            0
        );
    }

    #[test]
    fn ring_with_write_input_folds_to_write_port() {
        let (mut graph, _lamp) = ring(&[true, false, false, true]);
        // An external lever feeding one ring repeater is a write port.
        let lever = graph.add_node(node(NodeType::Lever, NodeState::simple(false)));
        let repeater = graph
            .node_indices()
            .find(|idx| matches!(graph[*idx].ty, NodeType::Repeater { .. }))
            .unwrap();
        graph.add_edge(lever, repeater, CompileLink::default(0));
        assert!(try_fold_ring(&mut graph));
        let loops = loop_ports(&graph);
        assert_eq!(loops.len(), 2);
        assert_eq!(loops.iter().filter(|port| port.2.is_some()).count(), 1);
        // The lever now feeds the write port.
        let write_port = graph
            .node_indices()
            .find(|idx| {
                matches!(
                    graph[*idx].ty,
                    NodeType::LoopMemory {
                        write_offset: Some(_),
                        ..
                    }
                )
            })
            .unwrap();
        assert!(graph
            .neighbors(write_port, Direction::Incoming)
            .any(|source| source == lever));
    }

    #[test]
    fn ring_without_pending_ticks_is_not_folded() {
        let (mut graph, _lamp) = ring(&[true, false, false, true]);
        for idx in graph.node_indices().collect::<Vec<_>>() {
            graph[idx].state.pending_tick = false;
        }
        assert!(!try_fold_ring(&mut graph));
    }

    #[test]
    fn comparator_ring_folds_with_transform() {
        // Four subtract comparators with constant side strength 1:
        // h(x) = max(x - 1, 0), values decay by 1 per element.
        let mut graph = CompileGraph::default();
        let lamp = graph.add_node(node(NodeType::Lamp, NodeState::simple(true)));
        let constant = graph.add_node(node(NodeType::Constant, NodeState::ss(1)));
        let outputs = [15u8, 14, 13, 12];
        let comparators: Vec<NodeIdx> = outputs
            .iter()
            .enumerate()
            .map(|(i, output)| {
                let mut state = NodeState::comparator(true, *output);
                // Pending only where output != h(predecessor).
                state.pending_tick = i == 0;
                graph.add_node(node(
                    NodeType::Comparator {
                        mode: ComparatorMode::Subtract,
                        far_input: None,
                        facing_diode: false,
                    },
                    state,
                ))
            })
            .collect();
        for (i, comparator) in comparators.iter().enumerate() {
            graph.add_edge(
                *comparator,
                comparators[(i + 1) % comparators.len()],
                CompileLink::default(0),
            );
            graph.add_edge(constant, *comparator, CompileLink::side(0));
        }
        graph.add_edge(comparators[0], lamp, CompileLink::default(0));
        assert!(try_fold_comparator_ring(&mut graph));
        let loops = loop_ports(&graph);
        assert_eq!(loops.len(), 1);
        assert_eq!(&*loops[0].0, &[15, 14, 13, 12]);
        assert_eq!(loops[0].3[15], 14);
        assert_eq!(loops[0].3[0], 0);
    }

    #[test]
    fn comparator_ring_with_external_side_input_is_not_folded() {
        let mut graph = CompileGraph::default();
        let lamp = graph.add_node(node(NodeType::Lamp, NodeState::simple(true)));
        let lever = graph.add_node(node(NodeType::Lever, NodeState::simple(false)));
        let comparators: Vec<NodeIdx> = (0..4)
            .map(|_| {
                let mut state = NodeState::comparator(true, 15);
                state.pending_tick = false;
                graph.add_node(node(
                    NodeType::Comparator {
                        mode: ComparatorMode::Compare,
                        far_input: None,
                        facing_diode: false,
                    },
                    state,
                ))
            })
            .collect();
        for (i, comparator) in comparators.iter().enumerate() {
            graph.add_edge(
                *comparator,
                comparators[(i + 1) % comparators.len()],
                CompileLink::default(0),
            );
        }
        graph.add_edge(lever, comparators[0], CompileLink::side(0));
        graph.add_edge(comparators[0], lamp, CompileLink::default(0));
        assert!(!try_fold_comparator_ring(&mut graph));
    }
}
