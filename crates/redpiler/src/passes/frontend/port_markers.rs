//! # [`PortMarkers`]
//!
//! Attaches marker-sign port annotations (`in:<name>:<type>` /
//! `out:<name>:<type>`) to compile-graph nodes. A marker sign marks
//! the unique graph node in its 6-neighbourhood; if several nodes are
//! adjacent and exactly one is a diode (repeater/comparator), that
//! one is the port (the diode boundary is where parts are cut).
//! Ambiguous markers, duplicate port names, and unknown type names
//! are skipped with a warning rather than guessed.
//!
//! The resolved signal type is stored on the node as a
//! [`PortAnnotation`]: for input ports it is a precondition recorded
//! with the part, for output ports a classification later passes
//! verify. The node is also marked `is_input`/`is_output` and named,
//! so optimization passes treat it as a boundary.

use crate::compile_graph::{CompileGraph, NodeIdx, NodeType, PortAnnotation};
use crate::passes::{AnalysisInfos, Pass};
use crate::signal_type::PortMarker;
use crate::{CompilerInput, CompilerOptions};
use mchprs_blocks::block_entities::BlockEntity;
use mchprs_blocks::BlockPos;
use mchprs_world::{for_each_block_optimized, World};
use rustc_hash::{FxHashMap, FxHashSet};
use tracing::warn;

pub struct PortMarkers;

impl<W: World> Pass<W> for PortMarkers {
    fn run_pass(
        &self,
        graph: &mut CompileGraph,
        options: &CompilerOptions,
        input: &CompilerInput<'_, W>,
        _: &mut AnalysisInfos,
    ) {
        let mut markers: Vec<(BlockPos, PortMarker)> = options.port_markers.clone();
        // Scan the compile bounds for marker signs in the world.
        let (first_pos, second_pos) = input.bounds;
        let world = input.world;
        for_each_block_optimized(world, first_pos, second_pos, |pos| {
            if let Some(BlockEntity::Sign(sign)) = world.get_block_entity(pos) {
                for line in sign.lines() {
                    if let Some(marker) = PortMarker::parse(&line) {
                        markers.push((pos, marker));
                    }
                }
            }
        });
        attach_markers(graph, options, &markers);
    }

    fn status_message(&self) -> &'static str {
        "Attaching port markers"
    }

    fn driver_key(&self) -> &'static str {
        "port-markers"
    }
}

/// Attach markers to graph nodes. Split from the pass so tests can
/// drive it without a world.
pub fn attach_markers(
    graph: &mut CompileGraph,
    options: &CompilerOptions,
    markers: &[(BlockPos, PortMarker)],
) -> usize {
    // Position -> nodes map, built once instead of scanning the
    // whole graph per marker.
    let mut by_pos: FxHashMap<BlockPos, Vec<NodeIdx>> = FxHashMap::default();
    for idx in graph.node_indices() {
        for (pos, _) in &graph[idx].block {
            by_pos.entry(*pos).or_default().push(idx);
        }
    }
    let mut attached = 0;
    let mut seen_names: FxHashSet<String> = FxHashSet::default();
    for (pos, marker) in markers.iter().take(4096) {
        if seen_names.contains(&marker.name) {
            warn!(
                "duplicate port marker {}:{} at {}, skipping",
                if marker.is_input { "in" } else { "out" },
                marker.name,
                pos
            );
            continue;
        }
        let Some(signal_type) = options.signal_types.get(&marker.type_name) else {
            warn!(
                "port marker {}:{} has unknown type {}, skipping",
                if marker.is_input { "in" } else { "out" },
                marker.name,
                marker.type_name
            );
            continue;
        };
        let Some(node_idx) = port_node_for(graph, &by_pos, *pos) else {
            warn!(
                "port marker {}:{} at {} does not unambiguously touch a node, skipping",
                if marker.is_input { "in" } else { "out" },
                marker.name,
                pos
            );
            continue;
        };
        let node = &mut graph[node_idx];
        if node.annotations.port.is_some() {
            warn!("node at {} already has a port marker, skipping", pos);
            continue;
        }
        node.name = Some(marker.name.clone());
        if marker.is_input {
            node.is_input = true;
        } else {
            node.is_output = true;
        }
        node.annotations.port = Some(PortAnnotation {
            name: marker.name.clone(),
            is_input: marker.is_input,
            type_name: marker.type_name.clone(),
            signal_type: signal_type.clone(),
            verified: None,
        });
        seen_names.insert(marker.name.clone());
        attached += 1;
    }
    attached
}

fn port_node_for(
    graph: &CompileGraph,
    by_pos: &FxHashMap<BlockPos, Vec<NodeIdx>>,
    sign_pos: BlockPos,
) -> Option<NodeIdx> {
    let neighbours = [
        BlockPos::new(sign_pos.x.wrapping_add(1), sign_pos.y, sign_pos.z),
        BlockPos::new(sign_pos.x.wrapping_sub(1), sign_pos.y, sign_pos.z),
        BlockPos::new(sign_pos.x, sign_pos.y.wrapping_add(1), sign_pos.z),
        BlockPos::new(sign_pos.x, sign_pos.y.wrapping_sub(1), sign_pos.z),
        BlockPos::new(sign_pos.x, sign_pos.y, sign_pos.z.wrapping_add(1)),
        BlockPos::new(sign_pos.x, sign_pos.y, sign_pos.z.wrapping_sub(1)),
    ];
    let mut candidates: Vec<NodeIdx> = Vec::new();
    for neighbour in neighbours {
        if let Some(nodes) = by_pos.get(&neighbour) {
            for &idx in nodes {
                if !candidates.contains(&idx) {
                    candidates.push(idx);
                }
            }
        }
    }
    match candidates.len() {
        1 => Some(candidates[0]),
        _ => {
            let diodes: Vec<NodeIdx> = candidates
                .into_iter()
                .filter(|idx| {
                    matches!(
                        graph[*idx].ty,
                        NodeType::Repeater { .. } | NodeType::Comparator { .. }
                    )
                })
                .collect();
            if diodes.len() == 1 {
                Some(diodes[0])
            } else {
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile_graph::{Annotations, CompileNode, NodeState};
    use mchprs_blocks::blocks::ComparatorMode;
    use smallvec::smallvec;

    fn node_at(ty: NodeType, pos: BlockPos) -> CompileNode {
        CompileNode {
            ty,
            block: smallvec![(pos, 0)],
            name: None,
            state: NodeState::simple(false),
            is_input: false,
            is_output: false,
            annotations: Annotations::default(),
        }
    }

    #[test]
    fn marker_attaches_to_adjacent_node_with_type() {
        let mut graph = CompileGraph::default();
        let comparator = graph.add_node(node_at(
            NodeType::Comparator {
                mode: ComparatorMode::Compare,
                far_input: None,
                facing_diode: false,
            },
            BlockPos::new(1, 0, 0),
        ));
        let lamp = graph.add_node(node_at(NodeType::Lamp, BlockPos::new(0, 1, 0)));
        let mut options = CompilerOptions::default();
        options
            .signal_types
            .load_definitions("4NumSys := [0:3] | [4:7] | [8:11] | [12:15]")
            .unwrap();
        let markers = vec![
            (
                BlockPos::new(0, 0, 0),
                PortMarker::parse("in:a:4NumSys").unwrap(),
            ),
            (
                BlockPos::new(0, 2, 0),
                PortMarker::parse("out:y:Bool").unwrap(),
            ),
            (
                BlockPos::new(5, 5, 5),
                PortMarker::parse("in:lost:Bool").unwrap(),
            ),
            (
                BlockPos::new(1, 1, 0),
                PortMarker::parse("in:a:Bool").unwrap(),
            ),
        ];
        assert_eq!(attach_markers(&mut graph, &options, &markers), 2);
        let port = graph[comparator].annotations.port.as_ref().unwrap();
        assert_eq!(port.name, "a");
        assert!(port.is_input);
        assert_eq!(port.signal_type.groups.len(), 4);
        assert!(graph[comparator].is_input);
        assert_eq!(graph[comparator].name.as_deref(), Some("a"));
        let port = graph[lamp].annotations.port.as_ref().unwrap();
        assert!(!port.is_input);
        assert!(graph[lamp].is_output);
    }
}
