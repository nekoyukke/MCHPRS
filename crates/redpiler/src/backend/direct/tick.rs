use super::node::NodeId;
use super::*;

impl DirectBackend {
    // Benchmarks show that `tick_node` getting inlined into `tick` causes worse perf.
    #[inline(never)]
    pub fn tick_node(&mut self, node_id: NodeId, priority: mchprs_world::TickPriority) {
        if self.counters_enabled {
            self.counters.tick_nodes[self.nodes[node_id].kind_index as usize] += 1;
        }
        self.bump_tick(node_id);
        let node = &mut self.nodes[node_id];
        node.pending_tick = false;

        match node.ty {
            NodeType::Repeater { delay, .. } => {
                if node.locked {
                    return;
                }

                let should_be_powered = get_bool_input(node);
                if node.powered && !should_be_powered {
                    self.set_node(node_id, false, 0);
                } else if !node.powered {
                    if !should_be_powered {
                        schedule_tick(
                            &mut self.scheduler,
                            node_id,
                            node,
                            delay as usize,
                            TickPriority::Higher,
                        );
                    }
                    self.set_node(node_id, true, 15);
                }
            }
            NodeType::Torch => {
                let should_be_powered = !get_bool_input(node);
                if node.powered != should_be_powered {
                    self.set_node(node_id, should_be_powered, bool_to_ss(should_be_powered));
                }
            }
            NodeType::Comparator {
                mode, far_input, ..
            } => {
                let (mut input_power, side_input_power) = get_all_input(node);
                if let Some(far_override) = far_input
                    && input_power < 15
                {
                    input_power = far_override.get();
                }
                let old_strength = node.output_power;
                let new_strength = calculate_comparator_output(mode, input_power, side_input_power);
                if new_strength != old_strength {
                    self.set_node(node_id, new_strength > 0, new_strength);
                }
            }
            NodeType::Lamp => {
                let should_be_lit = get_bool_input(node);
                if node.powered && !should_be_lit {
                    self.set_node(node_id, false, 0);
                }
            }
            NodeType::Button => {
                if node.powered {
                    self.set_node(node_id, false, 0);
                }
            }
            NodeType::AnalogLut1 { lut_id } => {
                // Fire the due virtual repeater ticks. This extends short
                // pulses and swallows short notches per threshold, like
                // the original repeater layer; see `LutState`.
                let (input_power, _) = get_all_input(node);
                let Some((new_strength, schedules)) = self.lut_states.lut1[lut_id as usize].tick(
                    input_power,
                    self.tick_gen,
                    priority,
                ) else {
                    return;
                };
                for (delay, priority) in schedules {
                    let node = &mut self.nodes[node_id];
                    schedule_tick(&mut self.scheduler, node_id, node, delay, priority);
                }
                if new_strength != self.nodes[node_id].output_power {
                    self.set_node(node_id, new_strength > 0, new_strength);
                }
            }
            NodeType::AnalogLut2 { lut_id } => {
                let (input_a, input_b) = get_all_input(node);
                let Some((new_strength, schedules)) = self.lut_states.lut2[lut_id as usize].tick(
                    input_a,
                    input_b,
                    self.tick_gen,
                    priority,
                ) else {
                    return;
                };
                for (delay, priority) in schedules {
                    let node = &mut self.nodes[node_id];
                    schedule_tick(&mut self.scheduler, node_id, node, delay, priority);
                }
                if new_strength != self.nodes[node_id].output_power {
                    self.set_node(node_id, new_strength > 0, new_strength);
                }
            }
            NodeType::TypedLut { lut_id } => {
                let output = self.lut_states.typed_lut[lut_id as usize];
                let (new_strength, schedules) = self.lut_states.typed_lut_groups[output.group]
                    .tick_pos(output.pos, self.tick_gen);
                for (delay, priority) in schedules {
                    let node = &mut self.nodes[node_id];
                    schedule_tick(&mut self.scheduler, node_id, node, delay, priority);
                }
                if new_strength != self.nodes[node_id].output_power {
                    self.set_node(node_id, new_strength > 0, new_strength);
                }
            }
            NodeType::Adder { adder_id } => {
                let group = self.lut_states.adder[adder_id as usize].group;
                let (outputs, schedules) = self.lut_states.adder_groups[group].tick(self.tick_gen);
                for (node_index, new_strength) in outputs {
                    let output_id = self.nodes.get(node_index);
                    if new_strength != self.nodes[output_id].output_power {
                        self.set_node(output_id, new_strength > 0, new_strength);
                    }
                }
                // Reschedules after setting outputs: a delivery
                // entry created here must stay behind same-tick
                // entries the output changes just created (lamp
                // depower ticks), matching per-output tick order.
                for (delay, priority) in schedules {
                    let node = &mut self.nodes[node_id];
                    schedule_tick(&mut self.scheduler, node_id, node, delay, priority);
                }
            }
            NodeType::LoopMemory { loop_id } => {
                let loop_state = &self.lut_states.loops[loop_id as usize];
                if loop_state.is_write() {
                    // A held write input powers the ring repeater
                    // every tick, so write the next cell as well and
                    // keep waking while held. The first write of an
                    // interval is recorded at update time; this
                    // covers subsequent generations.
                    let (default_power, side_power) = get_all_input(node);
                    let input_power = default_power.max(side_power);
                    let group_index = loop_state.group;
                    let write_offset = loop_state.write_offset.unwrap();
                    let write_mode = loop_state.write_mode;
                    let active = input_power > 0
                        || write_mode == crate::compile_graph::LoopWriteMode::Analog;
                    if active
                        && self.lut_states.loops[loop_id as usize]
                            .note_write_input(self.tick_gen, input_power)
                    {
                        // A held write whose value every cell
                        // already satisfies changes nothing: skip
                        // the tape write and the reader scan, but
                        // keep ticking (below) so a foreign write
                        // is forced over on the next arriving
                        // cell. Readers also only wake when the
                        // future tape actually changed.
                        let noop = self.lut_states.loop_groups[group_index]
                            .held_write_noop(write_mode, input_power);
                        let changed = !noop
                            && self.lut_states.loop_groups[group_index].write(
                                loop_id as usize,
                                write_offset,
                                self.tick_gen,
                                write_mode,
                                input_power,
                                false,
                            );
                        for reader_pos in 0..if changed {
                            self.lut_states
                                .loop_readers
                                .get(group_index)
                                .map(Vec::len)
                                .unwrap_or(0)
                        } else {
                            0
                        } {
                            let reader_id = self.lut_states.loop_readers[group_index][reader_pos];
                            let (reader_index, reader_offset) = {
                                let state = &self.lut_states.loops[reader_id];
                                (state.node_index, state.offset)
                            };
                            let Some(delay) = self.lut_states.loops[reader_id].write_wake_delay(
                                &self.lut_states.loop_groups[group_index],
                                write_offset,
                                self.tick_gen,
                                63,
                            ) else {
                                continue;
                            };
                            if !self.lut_states.loops[reader_id]
                                .claim_wakeup(self.tick_gen.wrapping_add(delay as u64))
                            {
                                continue;
                            }
                            let reader = self.nodes.get(reader_index);
                            let next = self.lut_states.loop_groups[group_index]
                                .output_at(reader_offset, self.tick_gen.wrapping_add(delay as u64));
                            let priority = self.lut_states.loops[reader_id]
                                .wake_priority(next, self.nodes[reader].output_power);
                            let node = &mut self.nodes[reader];
                            schedule_tick(&mut self.scheduler, reader, node, delay, priority);
                        }
                        // A sole writer whose held value every
                        // cell already satisfies stops ticking:
                        // rotation preserves that state and no
                        // foreign write can break it, so the
                        // next event is its own input changing
                        // (the update path re-arms it). With
                        // other writers it keeps ticking so a
                        // foreign write is forced over on the
                        // next arriving cell.
                        if !(noop && self.lut_states.loop_groups[group_index].writers <= 1) {
                            let node = &mut self.nodes[node_id];
                            schedule_tick(
                                &mut self.scheduler,
                                node_id,
                                node,
                                1,
                                mchprs_world::TickPriority::Higher,
                            );
                        }
                    }
                    return;
                }
                self.lut_states.loops[loop_id as usize].clear_wakeup(self.tick_gen);
                let loop_state = &self.lut_states.loops[loop_id as usize];
                let group = &self.lut_states.loop_groups[loop_state.group];
                let new_strength = group.output_at(loop_state.offset, self.tick_gen);
                if let Some((delay, priority)) = loop_state.next_wakeup(group, self.tick_gen, 63)
                    && self.lut_states.loops[loop_id as usize]
                        .claim_wakeup(self.tick_gen.wrapping_add(delay as u64))
                {
                    let node = &mut self.nodes[node_id];
                    schedule_tick(&mut self.scheduler, node_id, node, delay, priority);
                }
                if new_strength != self.nodes[node_id].output_power {
                    self.set_node(node_id, new_strength > 0, new_strength);
                }
            }
            _ => {} //unreachable!("Node {:?} should not be ticked!", node.ty),
        }
    }
}
