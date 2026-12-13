use crate::backend::direct::node::ForwardLinks;
use crate::compile_graph::{CompileGraph, Direction, LinkType, NodeIdx};
use crate::{CompilerOptions, TaskMonitor};
use itertools::Itertools;
use mchprs_blocks::blocks::Block;
use mchprs_world::TickEntry;
use rustc_hash::FxHashMap;
use std::sync::Arc;
use tracing::trace;

use super::node::{
    ForwardLink, LoopState, Lut2State, LutState, LutStates, Node, NodeId, NodeInput, NodeType,
    Nodes, NonMaxU8,
};
use super::{DirectBackend, NoteBlockInfo};

#[derive(Debug, Default)]
struct FinalGraphStats {
    update_link_count: usize,
    side_link_count: usize,
    default_link_count: usize,
    nodes_bytes: usize,
}

fn compile_node(
    graph: &CompileGraph,
    node_idx: NodeIdx,
    nodes_len: usize,
    nodes_map: &FxHashMap<NodeIdx, usize>,
    noteblock_info: &mut Vec<NoteBlockInfo>,
    lut_states: &mut LutStates,
    forward_links: &mut ForwardLinks,
    stats: &mut FinalGraphStats,
) -> Node {
    let node = &graph[node_idx];

    const MAX_INPUTS: usize = 255;

    let mut default_input_count = 0;
    let mut side_input_count = 0;

    let mut default_inputs = NodeInput { ss_counts: [0; 16] };
    let mut default_input_power = 0u8;
    let mut side_input_power = 0u8;
    let mut side_inputs = NodeInput { ss_counts: [0; 16] };
    for edge in graph.edges(node_idx, Direction::Incoming) {
        let weight = edge.weight();
        let distance = weight.ss;
        let source = edge.source();
        let ss = graph[source].state.output_strength.saturating_sub(distance);
        match weight.ty {
            LinkType::Default => {
                if default_input_count >= MAX_INPUTS {
                    panic!(
                        "Exceeded the maximum number of default inputs {}",
                        MAX_INPUTS
                    );
                }
                default_input_count += 1;
                default_input_power = default_input_power.max(ss);
                default_inputs.ss_counts[ss as usize] += 1;
            }
            LinkType::Side => {
                if side_input_count >= MAX_INPUTS {
                    panic!("Exceeded the maximum number of side inputs {}", MAX_INPUTS);
                }
                side_input_count += 1;
                side_input_power = side_input_power.max(ss);
                side_inputs.ss_counts[ss as usize] += 1;
            }
        }
    }
    stats.default_link_count += default_input_count;
    stats.side_link_count += side_input_count;

    // Make sure signal strength buckets add up to 255 so we can easily check for all zeros in
    // get_bool_input
    default_inputs.ss_counts[0] += (MAX_INPUTS - default_input_count) as u8;
    side_inputs.ss_counts[0] += (MAX_INPUTS - side_input_count) as u8;

    use crate::compile_graph::NodeType as CNodeType;
    let fwd_link_range = if node.ty != CNodeType::Constant {
        let new_links = graph
            .edges(node_idx, Direction::Outgoing)
            .sorted_by_key(|edge| nodes_map[&edge.target()])
            .into_group_map_by(|edge| std::mem::discriminant(&graph[edge.target()].ty))
            .into_values()
            .flatten()
            .map(|edge| unsafe {
                let idx = edge.target();
                let idx = nodes_map[&idx];
                assert!(idx < nodes_len);
                // Safety: bounds checked
                let target_id = NodeId::from_index(idx);

                let weight = edge.weight();
                ForwardLink::new(target_id, weight.ty == LinkType::Side, weight.ss)
            });
        forward_links.extend(new_links)
    } else {
        Default::default()
    };
    stats.update_link_count += fwd_link_range.len();

    let ty = match &node.ty {
        CNodeType::Repeater {
            delay,
            facing_diode,
        } => NodeType::Repeater {
            delay: *delay,
            facing_diode: *facing_diode,
        },
        CNodeType::Torch => NodeType::Torch,
        CNodeType::Comparator {
            mode,
            far_input,
            facing_diode,
        } => NodeType::Comparator {
            mode: *mode,
            far_input: far_input.map(|value| NonMaxU8::new(value).unwrap()),
            facing_diode: *facing_diode,
        },
        CNodeType::Lamp => NodeType::Lamp,
        CNodeType::Button => NodeType::Button,
        CNodeType::Lever => NodeType::Lever,
        CNodeType::PressurePlate => NodeType::PressurePlate,
        CNodeType::Trapdoor => NodeType::Trapdoor,
        CNodeType::Wire => NodeType::Wire,
        CNodeType::Constant => NodeType::Constant,
        CNodeType::NoteBlock { instrument, note } => {
            let noteblock_id = noteblock_info.len().try_into().unwrap();
            noteblock_info.push(NoteBlockInfo {
                positions: node.block.iter().copied().map(|(pos, _)| pos).collect(),
                instrument: *instrument,
                note: *note,
                pending: false,
            });
            NodeType::NoteBlock { noteblock_id }
        }
        CNodeType::AnalogLut1 {
            table,
            stages,
            delay,
            sampled,
        } => {
            // Each LUT node gets its own virtual repeater state, seeded
            // from the current input so powered thresholds match the
            // layer it replaced.
            let lut_id = lut_states.lut1.len();
            lut_states.lut1.push(LutState::new(
                *table,
                stages,
                *delay,
                *sampled,
                default_input_power,
            ));
            NodeType::AnalogLut1 {
                lut_id: lut_id.try_into().expect("too many LUT nodes"),
            }
        }
        CNodeType::AnalogLut2 {
            table,
            stages,
            delay,
            sampled,
        } => {
            let lut_id = lut_states.lut2.len();
            lut_states.lut2.push(Lut2State::new(
                table,
                stages,
                *delay,
                *sampled,
                default_input_power,
                side_input_power,
            ));
            NodeType::AnalogLut2 {
                lut_id: lut_id.try_into().expect("too many LUT nodes"),
            }
        }
        CNodeType::LoopMemory {
            slots,
            offset,
            group,
            write_offset,
            transform,
            write_mode,
            write_pulse_extends,
            read_normal_priority,
            invert_period,
        } => {
            // Ports of one ring share one group state. A group id
            // collision with different slots/transform (hand-written
            // RIL, pass re-runs) gets its own state instead of
            // silently sharing the wrong tape.
            let group_index =
                match lut_states
                    .loop_group_ids
                    .iter()
                    .enumerate()
                    .position(|(index, id)| {
                        id == group
                            && lut_states.loop_groups[index].matches(
                                slots,
                                *transform,
                                *invert_period,
                            )
                    }) {
                    Some(index) => index,
                    None => {
                        lut_states.loop_group_ids.push(*group);
                        lut_states
                            .loop_groups
                            .push(super::node::LoopGroupState::new(
                                slots.clone(),
                                *transform,
                                *invert_period,
                            ));
                        lut_states.loop_groups.len() - 1
                    }
                };
            let loop_id = lut_states.loops.len();
            lut_states.loops.push(LoopState::new(
                group_index,
                *offset,
                *write_offset,
                *write_mode,
                *write_pulse_extends,
                nodes_map[&node_idx],
                // Bit 30 of the group id marks comparator rings.
                group & 0x4000_0000 != 0 || *read_normal_priority,
            ));
            NodeType::LoopMemory {
                loop_id: loop_id.try_into().expect("too many loop memory nodes"),
            }
        }
    };

    Node {
        ty,
        default_inputs,
        side_inputs,
        fwd_link_range,
        powered: node.state.powered,
        output_power: node.state.output_strength,
        locked: node.state.repeater_locked,
        pending_tick: false,
        changed: false,
        is_io: node.is_input || node.is_output,
    }
}

pub fn compile(
    backend: &mut DirectBackend,
    graph: CompileGraph,
    ticks: Vec<TickEntry>,
    options: &CompilerOptions,
    _monitor: Arc<TaskMonitor>,
) {
    // Create a mapping from compile to backend node indices
    let mut nodes_map = FxHashMap::with_capacity_and_hasher(graph.node_count(), Default::default());
    for node in graph.node_indices() {
        nodes_map.insert(node, nodes_map.len());
    }
    let nodes_len = nodes_map.len();

    // Lower nodes
    let mut stats = FinalGraphStats::default();
    let nodes = graph
        .node_indices()
        .map(|idx| {
            compile_node(
                &graph,
                idx,
                nodes_len,
                &nodes_map,
                &mut backend.noteblock_info,
                &mut backend.lut_states,
                &mut backend.forward_links,
                &mut stats,
            )
        })
        .collect();
    stats.nodes_bytes = nodes_len * std::mem::size_of::<Node>();
    trace!("{:#?}", stats);

    backend.blocks = graph
        .all_node_weights()
        .map(|node| {
            node.block
                .iter()
                .copied()
                .map(|(pos, id)| (pos, Block::from_id(id)))
                .collect()
        })
        .collect();
    backend.nodes = Nodes::new(nodes);

    // Loop memory read ports wake at their next run boundary.
    for loop_id in 0..backend.lut_states.loops.len() {
        let loop_state = &backend.lut_states.loops[loop_id];
        let group = &backend.lut_states.loop_groups[loop_state.group];
        if let Some((delay, priority)) = loop_state.next_wakeup(group, 0)
            && backend.lut_states.loops[loop_id].claim_wakeup(delay as u32)
        {
            let node_id = backend
                .nodes
                .get(backend.lut_states.loops[loop_id].node_index);
            backend.scheduler.schedule_tick(node_id, delay, priority);
            backend.nodes[node_id].pending_tick = true;
        }
    }
    // A write input already held at compile time takes effect next
    // tick and keeps writing while held. Analog ports write every
    // tick, including a held 0.
    let held_writes: Vec<(usize, usize, usize, crate::compile_graph::LoopWriteMode, u8)> = backend
        .lut_states
        .loops
        .iter()
        .enumerate()
        .filter(|(_, state)| state.is_write())
        .filter_map(|(loop_id, state)| {
            let node_id = backend.nodes.get(state.node_index);
            let (default, side) = super::get_all_input(&backend.nodes[node_id]);
            let input = default.max(side);
            (input > 0 || state.write_mode == crate::compile_graph::LoopWriteMode::Analog).then(
                || {
                    (
                        loop_id,
                        state.group,
                        state.write_offset.unwrap(),
                        state.write_mode,
                        input,
                    )
                },
            )
        })
        .collect();
    for (loop_id, group_index, write_offset, write_mode, input) in held_writes {
        backend.lut_states.loops[loop_id].note_write_input(0, input);
        backend.lut_states.loop_groups[group_index].write(
            loop_id,
            write_offset,
            0,
            write_mode,
            input,
        );
        let node_index = backend.lut_states.loops[loop_id].node_index;
        let node_id = backend.nodes.get(node_index);
        backend
            .scheduler
            .schedule_tick(node_id, 1, mchprs_world::TickPriority::Higher);
        backend.nodes[node_id].pending_tick = true;
    }

    // Create a mapping from block pos to backend NodeId
    for i in 0..backend.blocks.len() {
        for (pos, _) in backend.blocks[i].iter().copied() {
            backend.pos_map.insert(pos, backend.nodes.get(i));
        }
    }

    // Schedule backend ticks
    for entry in ticks {
        if let Some(node) = backend.pos_map.get(&entry.pos) {
            backend
                .scheduler
                .schedule_tick(*node, entry.ticks_left as usize, entry.tick_priority);
            backend.nodes[*node].pending_tick = true;
        }
    }

    // Dot file output
    if options.export_dot_graph {
        std::fs::write("backend_graph.dot", format!("{}", backend)).unwrap();
    }
}
