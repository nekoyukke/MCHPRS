//! # [`PruneOrphans`]
//!
//! This pass removes any nodes in the graph that aren't transitively connected to an output
//! redstone component by using Depth-First-Search.

use crate::compile_graph::{CompileGraph, Direction, NodeType};
use crate::passes::{AnalysisInfos, Pass};
use crate::{CompilerInput, CompilerOptions};
use itertools::Itertools;
use mchprs_world::World;

pub struct PruneOrphans;

impl<W: World> Pass<W> for PruneOrphans {
    fn run_pass(
        &self,
        graph: &mut CompileGraph,
        _: &CompilerOptions,
        _: &CompilerInput<'_, W>,
        _: &mut AnalysisInfos,
    ) {
        // We start searching from output nodes and nodes with pending ticks
        let mut worklist = graph
            .node_indices()
            .filter(|&idx| graph[idx].is_output || graph[idx].state.pending_tick)
            .collect_vec();

        let mut visited = vec![false; graph.node_bound()];

        // Visit initial nodes
        for &idx in &worklist {
            visited[idx.index()] = true;
        }

        while let Some(idx) = worklist.pop() {
            // Loop memory ports of one ring are connected through
            // shared tape state, not graph edges: reaching a read
            // port must keep its write ports (and their inputs).
            if let NodeType::LoopMemory { group, .. } = graph[idx].ty {
                for other in graph.node_indices().collect::<Vec<_>>() {
                    if matches!(graph[other].ty, NodeType::LoopMemory { group: g, .. } if g == group)
                        && !visited[other.index()]
                    {
                        visited[other.index()] = true;
                        worklist.push(other);
                    }
                }
            }
            for incoming in graph.neighbors(idx, Direction::Incoming) {
                if !visited[incoming.index()] {
                    visited[incoming.index()] = true;
                    worklist.push(incoming);
                }
            }
        }

        graph.retain_nodes(|g, idx| {
            let visible = visited[idx.index()];
            let is_input = g[idx].is_input;

            // Retain inputs so they can be updated when used
            visible || is_input
        });
    }

    fn status_message(&self) -> &'static str {
        "Pruning orphans"
    }

    fn driver_key(&self) -> &'static str {
        "prune-orphans"
    }
}
