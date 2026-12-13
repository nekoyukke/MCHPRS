use mchprs_world::TickPriority;

use super::node::{NodeId, NodeType};
use super::*;

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn update_node(
    scheduler: &mut TickScheduler,
    noteblock_info: &mut [NoteBlockInfo],
    lut_states: &mut [LutState],
    lut2_states: &mut [Lut2State],
    typed_lut_states: &mut [super::node::TypedLutState],
    lut_loop_states: &mut [super::node::LoopState],
    loop_groups: &mut [super::node::LoopGroupState],
    loop_readers: &[Vec<usize>],
    tick_gen: u64,
    nodes: &mut Nodes,
    node_id: NodeId,
    typed_input: Option<(u8, u8)>,
) {
    let node = &mut nodes[node_id];

    match node.ty {
        NodeType::Repeater {
            delay,
            facing_diode,
        } => {
            let should_be_locked = get_bool_side(node);
            if should_be_locked != node.locked {
                set_node_locked(node, should_be_locked);
            }
            if node.locked || node.pending_tick {
                return;
            }

            let should_be_powered = get_bool_input(node);
            if should_be_powered != node.powered {
                let priority = if facing_diode {
                    TickPriority::Highest
                } else if !should_be_powered {
                    TickPriority::Higher
                } else {
                    TickPriority::High
                };
                schedule_tick(scheduler, node_id, node, delay as usize, priority);
            }
        }
        NodeType::Torch => {
            if node.pending_tick {
                return;
            }
            let should_be_powered = !get_bool_input(node);
            if node.powered != should_be_powered {
                schedule_tick(scheduler, node_id, node, 1, TickPriority::Normal);
            }
        }
        NodeType::Comparator {
            mode,
            far_input,
            facing_diode,
        } => {
            if node.pending_tick {
                return;
            }
            let (mut input_power, side_input_power) = get_all_input(node);
            if let Some(far_override) = far_input
                && input_power < 15
            {
                input_power = far_override.get();
            }
            let old_strength = node.output_power;
            let output_power = calculate_comparator_output(mode, input_power, side_input_power);
            if output_power != old_strength {
                let priority = if facing_diode {
                    TickPriority::High
                } else {
                    TickPriority::Normal
                };
                schedule_tick(scheduler, node_id, node, 1, priority);
            }
        }
        NodeType::Lamp => {
            let should_be_lit = get_bool_input(node);
            let lit = node.powered;
            if lit && !should_be_lit {
                schedule_tick(scheduler, node_id, node, 2, TickPriority::Normal);
            } else if !lit && should_be_lit {
                set_node(node, true);
            }
        }
        NodeType::Trapdoor => {
            let should_be_powered = get_bool_input(node);
            if node.powered != should_be_powered {
                set_node(node, should_be_powered);
            }
        }
        NodeType::Wire => {
            let (input_power, _) = get_all_input(node);
            if node.output_power != input_power {
                node.output_power = input_power;
                node.changed = true;
            }
        }
        NodeType::NoteBlock { noteblock_id } => {
            let should_be_powered = get_bool_input(node);
            if node.powered != should_be_powered {
                set_node(node, should_be_powered);
                if should_be_powered {
                    noteblock_info[noteblock_id as usize].pending = true;
                }
            }
        }
        NodeType::AnalogLut1 { lut_id } => {
            // Unlike a single repeater, updates are not ignored while a
            // tick is pending: each virtual repeater threshold that is
            // not itself pending still notices crossings, exactly like
            // the individual repeaters of the original layer.
            let (input_power, _) = get_all_input(node);
            for (delay, priority) in lut_states[lut_id as usize].update(input_power, tick_gen) {
                schedule_tick(scheduler, node_id, node, delay, priority);
            }
        }
        NodeType::AnalogLut2 { lut_id } => {
            let (input_a, input_b) = get_all_input(node);
            for (delay, priority) in lut2_states[lut_id as usize].update(input_a, input_b, tick_gen)
            {
                schedule_tick(scheduler, node_id, node, delay, priority);
            }
        }
        NodeType::TypedLut { lut_id } => {
            if let Some((slot, value)) = typed_input {
                for (delay, priority) in
                    typed_lut_states[lut_id as usize].update(slot, value, tick_gen)
                {
                    schedule_tick(scheduler, node_id, node, delay, priority);
                }
            }
        }
        NodeType::LoopMemory { loop_id } => {
            // A write noticed at generation `tick_gen` (between ticks
            // or mid-tick) takes effect at generation `tick_gen + 1`,
            // exactly like the ring element it replaces, so record it
            // on the tape immediately with that effective generation.
            // Read ports wake next tick to observe it; read ports are
            // driven by the tick generation, not updates.
            let (default_power, side_power) = get_all_input(node);
            let input_power = default_power.max(side_power);
            let (is_write, last_write_gen, group_index, write_offset, write_mode, pulse_extends) = {
                let state = &lut_loop_states[loop_id as usize];
                (
                    state.is_write(),
                    state.last_write_gen(),
                    state.group,
                    state.write_offset,
                    state.write_mode,
                    state.write_pulse_extends,
                )
            };
            if !is_write {
                return;
            }
            let write_offset = write_offset.unwrap();
            let analog = write_mode == crate::compile_graph::LoopWriteMode::Analog;
            let wake_readers = |lut_loop_states: &mut [super::node::LoopState],
                                loop_groups: &[super::node::LoopGroupState],
                                nodes: &mut Nodes,
                                scheduler: &mut TickScheduler| {
                for &reader_id in loop_readers
                    .get(group_index)
                    .map(Vec::as_slice)
                    .unwrap_or(&[])
                {
                    let (reader_index, reader_offset) = {
                        let state = &lut_loop_states[reader_id];
                        (state.node_index, state.offset)
                    };
                    let Some(delay) = lut_loop_states[reader_id].write_wake_delay(
                        &loop_groups[group_index],
                        write_offset,
                        tick_gen,
                        15,
                    ) else {
                        continue;
                    };
                    if !lut_loop_states[reader_id].claim_wakeup(tick_gen.wrapping_add(delay as u64))
                    {
                        continue;
                    }
                    let reader = nodes.get(reader_index);
                    let next = loop_groups[group_index]
                        .output_at(reader_offset, tick_gen.wrapping_add(delay as u64));
                    let priority =
                        lut_loop_states[reader_id].wake_priority(next, nodes[reader].output_power);
                    let node = &mut nodes[reader];
                    schedule_tick(scheduler, reader, node, delay, priority);
                }
            };
            if input_power == 0 && !analog && last_write_gen == Some(tick_gen) {
                // Input fell before the provisional write takes
                // effect. A repeater element that is powered is
                // pending depower and samples the fallen input:
                // retract. An unpowered repeater extends the pulse:
                // the write stands. Comparator/torch elements sample
                // at the tick, so a fallen pulse always retracts.
                let powered = loop_groups[group_index].value_at(write_offset, tick_gen) > 0;
                if !pulse_extends || powered {
                    loop_groups[group_index].retract_write(
                        loop_id as usize,
                        write_offset,
                        tick_gen,
                    );
                    lut_loop_states[loop_id as usize].clear_write_input(tick_gen);
                    wake_readers(lut_loop_states, loop_groups, nodes, scheduler);
                }
            }
            let active = input_power > 0 || analog;
            if active && lut_loop_states[loop_id as usize].note_write_input(tick_gen, input_power) {
                loop_groups[group_index].write(
                    loop_id as usize,
                    write_offset,
                    tick_gen,
                    write_mode,
                    input_power,
                );
                wake_readers(lut_loop_states, loop_groups, nodes, scheduler);
                // Wake the write port next tick: if the input is
                // still held, it must write the next cell too.
                let node = &mut nodes[node_id];
                schedule_tick(scheduler, node_id, node, 1, TickPriority::Higher);
            }
        }
        _ => {} // unreachable!("Node {:?} should not be updated!", node.ty),
    }
}
