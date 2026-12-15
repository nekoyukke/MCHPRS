use crate::backend::direct::node::ForwardLinks;
use crate::compile_graph::{CompileGraph, Direction, LinkType, NodeIdx};
use crate::{CompilerOptions, TaskMonitor};
use itertools::Itertools;
use mchprs_world::TickEntry;
use rustc_hash::FxHashMap;
use std::sync::Arc;
use tracing::trace;

use super::node::{
    ForwardLink, LoopState, LutStates, Node, NodeId, NodeInput, NodeType, Nodes, NonMaxU8,
};
use super::{DirectBackend, NoteBlockInfo};

#[derive(Debug, Default)]
struct FinalGraphStats {
    update_link_count: usize,
    side_link_count: usize,
    default_link_count: usize,
    nodes_bytes: usize,
}

#[allow(clippy::too_many_arguments)]
fn compile_node(
    graph: &CompileGraph,
    node_idx: NodeIdx,
    nodes_len: usize,
    nodes_map: &FxHashMap<NodeIdx, usize>,
    noteblock_info: &mut Vec<NoteBlockInfo>,
    lut_states: &mut LutStates,
    forward_links: &mut ForwardLinks,
    stats: &mut FinalGraphStats,
    relaxed: bool,
) -> Node {
    let node = &graph[node_idx];

    const MAX_INPUTS: usize = u16::MAX as usize;

    let mut default_input_count = 0;
    let mut side_input_count = 0;

    let mut default_inputs = NodeInput { ss_counts: [0; 16] };
    let mut default_input_power = 0u8;
    let mut side_input_power = 0u8;
    let mut side_inputs = NodeInput { ss_counts: [0; 16] };
    let mut typed_strengths = [0u8; 33];
    for edge in graph.edges(node_idx, Direction::Incoming) {
        let weight = edge.weight();
        if let Some(slot) = weight.slot {
            // TypedLut input: the source strength, read through
            // the input partition by the runtime state.
            typed_strengths[slot.min(32) as usize] =
                graph[edge.source()].state.output_strength.min(15);
            continue;
        }
        let distance = weight.ss;
        let source = edge.source();
        let ss = graph[source]
            .state
            .output_strength
            .min(15)
            .saturating_sub(distance);
        match weight.ty {
            // Counts saturate instead of panicking: a hand-written
            // RIL graph or a huge build can fan more than 65535
            // links into one node, and crashing the plot thread is
            // worse than the (absurd-case) count inaccuracy.
            LinkType::Default => {
                default_input_count = (default_input_count + 1).min(MAX_INPUTS);
                default_input_power = default_input_power.max(ss);
                default_inputs.ss_counts[ss as usize] =
                    default_inputs.ss_counts[ss as usize].saturating_add(1);
            }
            LinkType::Side => {
                side_input_count = (side_input_count + 1).min(MAX_INPUTS);
                side_input_power = side_input_power.max(ss);
                side_inputs.ss_counts[ss as usize] =
                    side_inputs.ss_counts[ss as usize].saturating_add(1);
            }
        }
    }
    stats.default_link_count += default_input_count;
    stats.side_link_count += side_input_count;

    // Make sure signal strength buckets add up to 65535 so we can easily check for all zeros in
    // get_bool_input
    default_inputs.ss_counts[0] =
        default_inputs.ss_counts[0].saturating_add((MAX_INPUTS - default_input_count) as u16);
    side_inputs.ss_counts[0] =
        side_inputs.ss_counts[0].saturating_add((MAX_INPUTS - side_input_count) as u16);

    use crate::compile_graph::NodeType as CNodeType;
    // Group forward links by target type for update locality, but
    // with an explicit rank: grouping through a hash map made the
    // update (and thus tick scheduling) order vary between runs.
    fn target_rank(ty: &CNodeType) -> u8 {
        match ty {
            CNodeType::Repeater { .. } => 0,
            CNodeType::Torch => 1,
            CNodeType::Comparator { .. } => 2,
            CNodeType::Lamp => 3,
            CNodeType::Button => 4,
            CNodeType::Lever => 5,
            CNodeType::PressurePlate => 6,
            CNodeType::Trapdoor => 7,
            CNodeType::Wire => 8,
            CNodeType::Constant => 9,
            CNodeType::NoteBlock { .. } => 10,
            CNodeType::AnalogLut1 { .. } => 11,
            CNodeType::AnalogLut2 { .. } => 12,
            CNodeType::LoopMemory { .. } => 13,
            CNodeType::TypedLut { .. } => 14,
            CNodeType::Adder { .. } => 15,
        }
    }
    let fwd_link_range = if node.ty != CNodeType::Constant {
        let new_links = graph
            .edges(node_idx, Direction::Outgoing)
            .sorted_by_key(|edge| {
                (
                    target_rank(&graph[edge.target()].ty),
                    nodes_map[&edge.target()],
                    edge.weight().ty == LinkType::Side,
                    edge.weight().slot.unwrap_or(edge.weight().ss),
                )
            })
            .map(|edge| unsafe {
                let idx = edge.target();
                let idx = nodes_map[&idx];
                assert!(idx < nodes_len);
                // Safety: bounds checked
                let target_id = NodeId::from_index(idx);

                let weight = edge.weight();
                match weight.slot {
                    Some(slot) => ForwardLink::new_typed(target_id, slot),
                    None => ForwardLink::new(target_id, weight.ty == LinkType::Side, weight.ss),
                }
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
            far_input: far_input.map(|value| NonMaxU8::new(value.min(15)).unwrap()),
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
            let noteblock_id = noteblock_info.len() as u32;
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
            // layer it replaced; the immutable definition (table +
            // stages) is interned, so identical parts share it.
            let lut_id = lut_states.push_lut1(
                *table,
                stages,
                *delay,
                *sampled,
                relaxed,
                default_input_power,
                node.state.output_strength.min(15),
            );
            NodeType::AnalogLut1 { lut_id }
        }
        CNodeType::AnalogLut2 {
            table,
            stages,
            delay,
            sampled,
        } => {
            let lut_id = lut_states.push_lut2(
                table,
                stages,
                *delay,
                *sampled,
                relaxed,
                default_input_power,
                side_input_power,
                node.state.output_strength.min(15),
            );
            NodeType::AnalogLut2 { lut_id }
        }
        CNodeType::TypedLut {
            table,
            inputs,
            delay,
            group,
        } => {
            let has_inputs = graph
                .edges(node_idx, Direction::Incoming)
                .any(|edge| edge.weight().slot.is_some());
            let lut_id = lut_states.push_typed_lut(
                table.clone(),
                inputs.clone(),
                *delay,
                *group,
                has_inputs.then_some(&typed_strengths[..]),
                node.state.output_strength.min(15),
                nodes_map[&node_idx],
            );
            NodeType::TypedLut { lut_id }
        }
        CNodeType::Adder {
            width,
            mode,
            output_bit,
            group,
            input_delays,
        } => {
            let has_inputs = graph
                .edges(node_idx, Direction::Incoming)
                .any(|edge| edge.weight().slot.is_some());
            let adder_id = lut_states.push_adder(
                *width,
                *mode,
                *output_bit,
                *group,
                input_delays.clone(),
                has_inputs.then_some(&typed_strengths[..]),
                nodes_map[&node_idx],
            );
            NodeType::Adder { adder_id }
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
                loop_id: loop_id as u32,
            }
        }
    };

    let (kind_index, skip_class) = match &ty {
        NodeType::Repeater { .. } => (0, 2),
        NodeType::Torch => (1, 1),
        NodeType::Comparator { .. } => (2, 3),
        NodeType::Lamp => (3, 4),
        NodeType::Button => (4, 0),
        NodeType::Lever => (5, 0),
        NodeType::PressurePlate => (6, 0),
        NodeType::Trapdoor => (7, 5),
        NodeType::Wire => (8, 6),
        NodeType::Constant => (9, 0),
        NodeType::NoteBlock { .. } => (10, 5),
        NodeType::AnalogLut1 { .. } => (11, 6),
        NodeType::AnalogLut2 { .. } => (12, 7),
        NodeType::LoopMemory { .. } => (13, 0),
        NodeType::TypedLut { .. } => (14, 0),
        NodeType::Adder { .. } => (15, 0),
    };
    Node {
        ty,
        default_inputs,
        side_inputs,
        fwd_link_range,
        powered: node.state.powered,
        output_power: node.state.output_strength.min(15),
        locked: node.state.repeater_locked,
        pending_tick: false,
        changed: false,
        default_input_power,
        side_input_power,
        kind_index,
        skip_class,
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
    backend.relaxed = options.relaxed;
    backend.profiling = options.profiling.sanitized();
    backend.jit_config = options.jit.sanitized();
    backend.jit_segments = None;
    backend.jit_slot_array = None;
    backend.jit_shadows.clear();
    backend.scheduler.jit_slots = 0;
    backend.jit_ctx = 0;
    backend.jit_pending = None;
    backend.jit_phase = 0;
    backend.jit_ticks = 0;
    backend.counters_enabled = backend.profiling.enabled || backend.jit_config.enabled;
    backend.scheduler.counters_enabled = backend.counters_enabled;
    backend.reset_counters();
    backend.changed_nodes.clear();
    // Create a mapping from compile to backend node indices
    let mut nodes_map = FxHashMap::with_capacity_and_hasher(graph.node_count(), Default::default());
    for node in graph.node_indices() {
        nodes_map.insert(node, nodes_map.len());
    }
    let nodes_len = nodes_map.len();
    backend.jit_predecessors = if backend.jit_config.enabled {
        let mut predecessors: Vec<Vec<(usize, u8, bool)>> = vec![Vec::new(); nodes_len];
        for node in graph.node_indices() {
            for edge in graph.edges(node, Direction::Outgoing) {
                let weight = edge.weight();
                // Typed edges included: segment growth and the
                // density gate should see typed inputs as
                // incident edges too.
                predecessors[nodes_map[&edge.target()]].push((
                    nodes_map[&node],
                    weight.ss,
                    weight.ty == LinkType::Side,
                ));
            }
        }
        predecessors
    } else {
        Vec::new()
    };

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
                options.relaxed,
            )
        })
        .collect();
    stats.nodes_bytes = nodes_len * std::mem::size_of::<Node>();
    trace!("{:#?}", stats);
    // Interned LUT definitions: instances vs distinct definitions
    // and the payload bytes sharing saves.
    trace!("lut defs: {:?}", backend.lut_states.def_stats());

    backend.blocks =
        super::NodeBlocks::build(graph.all_node_weights().map(|node| node.block.as_slice()));
    backend.nodes = Nodes::new(nodes);
    backend.lut_states.loop_readers = vec![Vec::new(); backend.lut_states.loop_groups.len()];
    for (loop_id, state) in backend.lut_states.loops.iter().enumerate() {
        if state.is_write() {
            backend.lut_states.loop_groups[state.group].writers += 1;
        } else {
            backend.lut_states.loop_readers[state.group].push(loop_id);
        }
    }

    // LUT nodes whose declared output disagrees with the seeded
    // internal state (hand-written RIL, a pass bug) get a correction
    // tick next generation instead of staying wrong forever while
    // the input is static.
    for index in 0..backend.nodes.inner().len() {
        let node_id = backend.nodes.get(index);
        let node = &backend.nodes[node_id];
        let (default_input, side_input) = super::get_all_input(node);
        let internal = match node.ty {
            NodeType::AnalogLut1 { lut_id } => {
                let state = &backend.lut_states.lut1[lut_id as usize];
                Some(if state.is_sampled() {
                    state.function_output(default_input)
                } else {
                    state.output()
                })
            }
            NodeType::AnalogLut2 { lut_id } => {
                let state = &backend.lut_states.lut2[lut_id as usize];
                Some(if state.is_sampled() {
                    state.function_output(default_input, side_input)
                } else {
                    state.output()
                })
            }
            NodeType::TypedLut { lut_id } => {
                let output = backend.lut_states.typed_lut[lut_id as usize];
                Some(backend.lut_states.typed_lut_groups[output.group].function_output(output.pos))
            }
            NodeType::Adder { adder_id } => {
                let output = backend.lut_states.adder[adder_id as usize];
                Some(backend.lut_states.adder_groups[output.group].function_output(output.bit))
            }
            _ => None,
        };
        if let Some(internal) = internal
            && internal != node.output_power
        {
            let sampled = match node.ty {
                NodeType::AnalogLut1 { lut_id } => {
                    backend.lut_states.lut1[lut_id as usize].is_sampled()
                }
                NodeType::AnalogLut2 { lut_id } => {
                    backend.lut_states.lut2[lut_id as usize].is_sampled()
                }
                NodeType::TypedLut { .. } | NodeType::Adder { .. } => true,
                _ => false,
            };
            let priority = if sampled {
                mchprs_world::TickPriority::Normal
            } else if internal < node.output_power {
                mchprs_world::TickPriority::Higher
            } else {
                mchprs_world::TickPriority::High
            };
            // Record it in the LUT's entry book so it exposes the
            // internal output without consuming a threshold batch
            // scheduled later in the same interval.
            match backend.nodes[node_id].ty {
                NodeType::AnalogLut1 { lut_id } => {
                    backend.lut_states.lut1[lut_id as usize].note_correction_tick(priority)
                }
                NodeType::AnalogLut2 { lut_id } => {
                    backend.lut_states.lut2[lut_id as usize].note_correction_tick(priority)
                }
                _ => {}
            }
            backend.scheduler.schedule_tick(node_id, 1, priority);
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
        backend.lut_states.loops[loop_id].set_current_input(input);
        let _ = backend.lut_states.loop_groups[group_index].write(
            loop_id,
            write_offset,
            0,
            write_mode,
            input,
            false,
        );
        let node_index = backend.lut_states.loops[loop_id].node_index;
        let node_id = backend.nodes.get(node_index);
        backend
            .scheduler
            .schedule_tick(node_id, 1, mchprs_world::TickPriority::Higher);
        backend.nodes[node_id].pending_tick = true;
    }

    // Loop memory read ports wake at their next run boundary. A
    // declared output that disagrees with the tape (hand-written
    // RIL) wakes next tick to repair itself even if the pattern is
    // constant.
    for loop_id in 0..backend.lut_states.loops.len() {
        let loop_state = &backend.lut_states.loops[loop_id];
        let group = &backend.lut_states.loop_groups[loop_state.group];
        let node_id = backend.nodes.get(loop_state.node_index);
        let declared = backend.nodes[node_id].output_power;
        let actual = group.output_at(loop_state.offset, 0);
        let wakeup = if !loop_state.is_write() && declared != actual {
            Some((1, loop_state.wake_priority(actual, declared)))
        } else {
            loop_state.next_wakeup(group, 0, 63)
        };
        if let Some((delay, priority)) = wakeup
            && backend.lut_states.loops[loop_id].claim_wakeup(delay as u64)
        {
            let node_id = backend
                .nodes
                .get(backend.lut_states.loops[loop_id].node_index);
            backend.scheduler.schedule_tick(node_id, delay, priority);
            backend.nodes[node_id].pending_tick = true;
        }
    }
    // Create a mapping from block pos to backend NodeId
    for i in 0..backend.blocks.len() {
        for (pos, _) in backend.blocks.get(i).iter().copied() {
            backend.pos_map.insert(pos, backend.nodes.get(i));
        }
    }

    // Schedule backend ticks. The scheduler queue is 16 deep, so a
    // saved delay outside 1..=15 would wrap and fire early (or be
    // lost); clamp corrupt/out-of-range values instead.
    for entry in ticks {
        if let Some(node) = backend.pos_map.get(&entry.pos) {
            let delay = (entry.ticks_left as usize).clamp(1, 15);
            match backend.nodes[*node].ty {
                NodeType::AnalogLut1 { lut_id } => backend.lut_states.lut1[lut_id as usize]
                    .note_external_tick(delay as u64, entry.tick_priority),
                NodeType::AnalogLut2 { lut_id } => backend.lut_states.lut2[lut_id as usize]
                    .note_external_tick(delay as u64, entry.tick_priority),
                _ => {}
            }
            backend
                .scheduler
                .schedule_tick(*node, delay, entry.tick_priority);
            backend.nodes[*node].pending_tick = true;
        }
    }

    // Working-set estimate (node kinds, bytes per storage area):
    // the number that decides whether the compiled graph fits in
    // cache on a huge plot. See `DirectBackend::stats`.
    if backend.profiling.enabled || backend.jit_config.enabled {
        backend.activity = vec![super::NodeActivity::default(); backend.nodes.inner().len()];
        backend.scheduler.pushes_by_node = vec![0; backend.nodes.inner().len()];
    } else {
        backend.activity.clear();
        backend.scheduler.pushes_by_node.clear();
    }
    backend.profile_ticks = 0;
    trace!("backend stats: {:?}", backend.stats());

    // Dot file output. Only reachable through the API/rilc now (the
    // player-facing flag was removed); a write failure must not
    // panic the compile thread.
    if options.export_dot_graph
        && let Err(err) = std::fs::write("backend_graph.dot", format!("{}", backend))
    {
        tracing::warn!("failed to write backend_graph.dot: {err}");
    }
}
