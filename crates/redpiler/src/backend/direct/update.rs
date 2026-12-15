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
    typed_lut_outputs: &[super::node::TypedLutOutput],
    typed_lut_groups: &mut [super::node::TypedLutGroupState],
    adder_outputs: &[super::node::AdderOutput],
    adder_groups: &mut [super::node::AdderGroupState],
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
                let group = typed_lut_outputs[lut_id as usize].group;
                let schedules = typed_lut_groups[group].update(slot, value, tick_gen);
                for (pos, pos_schedules) in schedules {
                    let output_id = nodes.get(typed_lut_groups[group].node_indices[pos]);
                    for (delay, priority) in pos_schedules {
                        let output_node = &mut nodes[output_id];
                        schedule_tick(scheduler, output_id, output_node, delay, priority);
                    }
                }
            }
        }
        NodeType::Adder { adder_id } => {
            if let Some((slot, value)) = typed_input {
                let group = adder_outputs[adder_id as usize].group;
                for (delay, priority) in adder_groups[group].update(slot, value, tick_gen) {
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
                        63,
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
                    let changed = loop_groups[group_index].retract_write(
                        loop_id as usize,
                        write_offset,
                        tick_gen,
                    );
                    lut_loop_states[loop_id as usize].clear_write_input(tick_gen);
                    if changed {
                        wake_readers(lut_loop_states, loop_groups, nodes, scheduler);
                    }
                }
            }
            let active = input_power > 0 || analog;
            // Predecessor-first base correction (see
            // `LoopGroupState::write_inner`): if this write change
            // is what schedules the ring element (it was not
            // already pending, i.e. not a mismatch under the old
            // input) and the predecessor is a mismatch pending for
            // the effective tick, the predecessor was scheduled
            // earlier and ticks first, so the element samples its
            // new output. Pending/mismatch status is derived from
            // the tape and every write port's current input.
            let old_input = lut_loop_states[loop_id as usize].current_input();
            // The correction and its pending bookkeeping only
            // exist for comparator rings (Normal priority);
            // repeater/torch rings tick at Higher/High where the
            // synchronous base already matches, so deriving
            // pending status there was pure per-update cost.
            let comparator_ring = lut_loop_states[loop_id as usize].comparator;
            let latched_pending = if comparator_ring {
                lut_loop_states[loop_id as usize].element_pending_at(tick_gen)
            } else {
                None
            };
            let (predecessor_first, derived_pending, schedules_element) = if !comparator_ring {
                (false, false, false)
            } else {
                let group = &loop_groups[group_index];
                let period = group.period();
                let expected_at = |pos: usize, this_input: u8, held: bool| -> u8 {
                    let pred = (pos + period - 1) % period;
                    let base = group.transform_value(group.output_at(pred, tick_gen));
                    let mut best: Option<(u8, crate::compile_graph::LoopWriteMode, u8)> = None;
                    for (id, state) in lut_loop_states.iter().enumerate() {
                        if state.group != group_index || state.write_offset != Some(pos) {
                            continue;
                        }
                        let input = if id == loop_id as usize {
                            this_input
                        } else if held {
                            state.held_input_at(tick_gen)
                        } else {
                            state.current_input()
                        };
                        if input == 0
                            && state.write_mode != crate::compile_graph::LoopWriteMode::Analog
                        {
                            continue;
                        }
                        let priority = state.write_mode.priority();
                        match best {
                            Some((best_priority, _, best_input))
                                if best_priority > priority
                                    || (best_priority == priority && best_input >= input) => {}
                            _ => best = Some((priority, state.write_mode, input)),
                        }
                    }
                    match best {
                        None => base,
                        Some((_, crate::compile_graph::LoopWriteMode::Or, input)) => {
                            base.max(input)
                        }
                        Some((_, crate::compile_graph::LoopWriteMode::Set, _)) => 15,
                        Some((_, crate::compile_graph::LoopWriteMode::Clear, _)) => 0,
                        Some((_, crate::compile_graph::LoopWriteMode::Analog, input)) => input,
                        Some((_, crate::compile_graph::LoopWriteMode::Subtract, input)) => {
                            base.saturating_sub(input)
                        }
                    }
                };
                let derived_pending = group.output_at(write_offset, tick_gen)
                    != expected_at(write_offset, old_input, true);
                let element_pending = latched_pending.unwrap_or(derived_pending);
                // The write change must actually schedule the
                // element: if the new expected output equals the
                // current output, the element does not tick at the
                // effective generation and the write must not take
                // effect yet (a held input is recorded again next
                // tick).
                let schedules_element = period > 1
                    && input_power != old_input
                    && !element_pending
                    && group.output_at(write_offset, tick_gen)
                        != expected_at(write_offset, input_power, false);
                // Comparator rings only: repeater/torch rings tick
                // at Higher/High priority, where the synchronous
                // base already matches.
                let predecessor_first =
                    schedules_element && lut_loop_states[loop_id as usize].comparator && {
                        let pred = (write_offset + period - 1) % period;
                        // Pending as of the interval start (held
                        // inputs; an input fall in the interval does
                        // not unschedule the predecessor), or
                        // scheduled by an earlier write change in
                        // this interval.
                        group.output_at(pred, tick_gen) != expected_at(pred, old_input, true)
                            || lut_loop_states.iter().any(|state| {
                                state.group == group_index
                                    && state.write_offset == Some(pred)
                                    && state.scheduled_at(tick_gen + 1)
                            })
                    };
                (predecessor_first, derived_pending, schedules_element)
            };
            if latched_pending.is_none() && input_power != old_input {
                lut_loop_states[loop_id as usize].set_element_pending(tick_gen, derived_pending);
            }
            if schedules_element {
                // The element now ticks at the effective
                // generation; later changes in this interval must
                // not re-decide predecessor order (a predecessor
                // becoming pending later was scheduled after the
                // element).
                lut_loop_states[loop_id as usize].set_element_pending(tick_gen, true);
                lut_loop_states[loop_id as usize].set_scheduled(tick_gen + 1);
            }
            if input_power != old_input {
                lut_loop_states[loop_id as usize].note_input_at_gen_start(tick_gen, old_input);
            }
            let predecessor_first = predecessor_first
                || lut_loop_states[loop_id as usize].predecessor_first_gen() == Some(tick_gen);
            if predecessor_first {
                lut_loop_states[loop_id as usize].set_predecessor_first_gen(tick_gen);
            }
            lut_loop_states[loop_id as usize].set_current_input(input_power);
            if active && lut_loop_states[loop_id as usize].note_write_input(tick_gen, input_power) {
                if loop_groups[group_index].write(
                    loop_id as usize,
                    write_offset,
                    tick_gen,
                    write_mode,
                    input_power,
                    predecessor_first,
                ) {
                    wake_readers(lut_loop_states, loop_groups, nodes, scheduler);
                }
                // Wake the write port next tick: if the input is
                // still held, it must write the next cell too.
                let node = &mut nodes[node_id];
                schedule_tick(scheduler, node_id, node, 1, TickPriority::Higher);
            } else if predecessor_first
                && input_power == 0
                && !analog
                && lut_loop_states[loop_id as usize].note_write_input(tick_gen, input_power)
            {
                // The input fell, scheduling the element behind a
                // pending predecessor: at the effective tick it
                // samples the predecessor's new output with no
                // write contribution, which the synchronous tape
                // base does not reproduce. Record a zero write
                // carrying only the predecessor-first base
                // correction.
                if loop_groups[group_index].write(
                    loop_id as usize,
                    write_offset,
                    tick_gen,
                    write_mode,
                    input_power,
                    predecessor_first,
                ) {
                    wake_readers(lut_loop_states, loop_groups, nodes, scheduler);
                }
            }
        }
        _ => {} // unreachable!("Node {:?} should not be updated!", node.ty),
    }
}
