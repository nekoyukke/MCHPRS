//! # [`LoopMemory`]
//!
//! This pass abstracts a ring of delay-1 repeaters (a repeater loop
//! memory) into lazy read ports. The powered pattern of the ring rotates
//! by one position per redstone tick, so simulating every repeater every
//! tick is wasted work: each tap on the ring becomes a
//! [`NodeType::LoopMemory`] node that computes its output from the tick
//! generation and only wakes at run boundaries of the pattern.
//!
//! Folding is conservative. Every ring repeater must have delay 1, not
//! face a diode, not be locked or an input/output, be fed only by its
//! predecessor in the ring (no write ports, no locking side inputs),
//! and have a pending tick whenever its powered state differs from its
//! predecessor's (otherwise it would not change next tick and the
//! pattern would not rotate). Taps to outside the ring are preserved,
//! one read port per tap; the ring is only folded if that strictly
//! reduces the node count. Comparator loops, whose values transform
//! each lap, and rings with external write inputs are left alone for
//! now.

use crate::compile_graph::{
    Annotations, CompileGraph, CompileLink, CompileNode, Direction, LinkType, NodeIdx, NodeState,
    NodeType,
};
use crate::passes::{AnalysisInfos, Pass};
use crate::{CompilerInput, CompilerOptions};
use mchprs_world::World;
use rustc_hash::FxHashSet;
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
        while try_fold_ring(graph) {
            total += 1;
        }
        trace!("LoopMemory folded {} repeater rings", total);
    }

    fn status_message(&self) -> &'static str {
        "Abstracting repeater loop memories"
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

/// The unique ring successor of a repeater: its only outgoing neighbour
/// that is also a ring repeater candidate. Also validates that the only
/// incoming edge is a default link (from the predecessor, checked by the
/// caller once the ring is known).
fn ring_successor(graph: &CompileGraph, idx: NodeIdx) -> Option<NodeIdx> {
    if !is_ring_repeater(graph, idx) {
        return None;
    }
    let mut incoming = graph.edges(idx, Direction::Incoming);
    let input = incoming.next()?;
    if incoming.next().is_some() || input.weight().ty != LinkType::Default {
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

/// Find and fold one repeater ring. Returns whether a ring was folded.
fn try_fold_ring(graph: &mut CompileGraph) -> bool {
    // Find a cycle in the successor functional graph.
    let mut visited: FxHashSet<NodeIdx> = FxHashSet::default();
    for start in graph.node_indices().collect::<Vec<_>>() {
        if visited.contains(&start) || ring_successor(graph, start).is_none() {
            continue;
        }
        let mut path = Vec::new();
        let mut positions = rustc_hash::FxHashMap::default();
        let mut current = start;
        let ring = loop {
            if let Some(&pos) = positions.get(&current) {
                break Some(path[pos..].to_vec());
            }
            if visited.contains(&current) {
                break None;
            }
            let Some(successor) = ring_successor(graph, current) else {
                break None;
            };
            positions.insert(current, path.len());
            path.push(current);
            current = successor;
        };
        visited.extend(path);
        let Some(ring) = ring else {
            continue;
        };
        if ring.len() < 3 {
            continue;
        }
        if fold_ring(graph, &ring) {
            return true;
        }
    }
    false
}

fn fold_ring(graph: &mut CompileGraph, ring: &[NodeIdx]) -> bool {
    let period = ring.len();
    let in_ring: FxHashSet<NodeIdx> = ring.iter().copied().collect();

    // Validate predecessor links and pending state, collect taps.
    // Tap: (offset, target, link)
    let mut taps: Vec<(usize, NodeIdx, CompileLink)> = Vec::new();
    for (offset, &idx) in ring.iter().enumerate() {
        let predecessor = ring[(offset + period - 1) % period];
        let mut incoming = graph.edges(idx, Direction::Incoming);
        let Some(input) = incoming.next() else {
            return false;
        };
        if input.source() != predecessor {
            return false;
        }
        // The pattern rotates next tick only if every repeater that
        // would change has a tick pending.
        if graph[idx].state.powered != graph[predecessor].state.powered
            && !graph[idx].state.pending_tick
        {
            return false;
        }
        for edge in graph.edges(idx, Direction::Outgoing) {
            let target = edge.target();
            if target == ring[(offset + 1) % period] {
                continue;
            }
            if in_ring.contains(&target) {
                return false;
            }
            taps.push((offset, target, *edge.weight()));
        }
    }

    // Only fold when it strictly reduces the node count. A ring with no
    // taps is dead and left for pruning passes.
    if taps.is_empty() || taps.len() >= period {
        return false;
    }

    let slots: Box<[bool]> = ring.iter().map(|idx| graph[*idx].state.powered).collect();
    for (offset, target, link) in taps {
        let initial_output = if slots[offset] { 15 } else { 0 };
        let read_port = graph.add_node(CompileNode {
            ty: NodeType::LoopMemory {
                slots: slots.clone(),
                offset: offset as u16,
            },
            block: Default::default(),
            name: None,
            state: NodeState::comparator(initial_output > 0, initial_output),
            is_input: false,
            is_output: false,
            annotations: Annotations::default(),
        });
        graph.add_edge(read_port, target, link);
    }
    for idx in ring {
        graph.remove_node(*idx);
    }
    true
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

    #[test]
    fn repeater_ring_folds_to_read_port() {
        let (mut graph, _lamp) = ring(&[true, false, false, true]);
        assert!(try_fold_ring(&mut graph));
        let loops: Vec<_> = graph
            .all_node_weights()
            .filter_map(|node| match &node.ty {
                NodeType::LoopMemory { slots, offset } => Some((slots.clone(), *offset)),
                _ => None,
            })
            .collect();
        assert_eq!(loops.len(), 1);
        assert_eq!(&*loops[0].0, &[true, false, false, true]);
        assert_eq!(loops[0].1, 0);
        assert_eq!(
            graph
                .all_node_weights()
                .filter(|node| matches!(node.ty, NodeType::Repeater { .. }))
                .count(),
            0
        );
    }

    #[test]
    fn ring_with_write_input_is_not_folded() {
        let (mut graph, _lamp) = ring(&[true, false, false, true]);
        // An external lever feeding one ring repeater is a write port.
        let lever = graph.add_node(node(NodeType::Lever, NodeState::simple(false)));
        let repeater = graph
            .node_indices()
            .find(|idx| matches!(graph[*idx].ty, NodeType::Repeater { .. }))
            .unwrap();
        graph.add_edge(lever, repeater, CompileLink::default(0));
        assert!(!try_fold_ring(&mut graph));
    }

    #[test]
    fn ring_without_pending_ticks_is_not_folded() {
        let (mut graph, _lamp) = ring(&[true, false, false, true]);
        for idx in graph.node_indices().collect::<Vec<_>>() {
            graph[idx].state.pending_tick = false;
        }
        assert!(!try_fold_ring(&mut graph));
    }
}
