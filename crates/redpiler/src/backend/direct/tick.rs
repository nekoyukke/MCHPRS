use super::node::NodeId;
use super::*;

impl DirectBackend {
    // Benchmarks show that `tick_node` getting inlined into `tick` causes worse perf.
    #[inline(never)]
    pub fn tick_node(&mut self, node_id: NodeId, priority: mchprs_world::TickPriority) {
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
            NodeType::LoopMemory { loop_id } => {
                let loop_state = &self.lut_states.loops[loop_id as usize];
                if loop_state.is_write() {
                    // Apply the latched write, effective next tick.
                    // Read ports that observe the written cell wake at
                    // their next boundary; wake them all next tick so
                    // a write-created boundary is not missed.
                    let write_offset = loop_state.write_offset.unwrap();
                    let group_index = loop_state.group;
                    if self.lut_states.loops[loop_id as usize].take_write() {
                        self.lut_states.loop_groups[group_index].write(
                            write_offset,
                            self.tick_gen,
                            15,
                        );
                        let readers: Vec<NodeId> = self
                            .lut_states
                            .loops
                            .iter()
                            .filter(|state| state.group == group_index && !state.is_write())
                            .map(|state| self.nodes.get(state.node_index))
                            .collect();
                        for reader in readers {
                            let node = &mut self.nodes[reader];
                            schedule_tick(
                                &mut self.scheduler,
                                reader,
                                node,
                                1,
                                mchprs_world::TickPriority::Higher,
                            );
                        }
                    }
                    return;
                }
                let group = &self.lut_states.loop_groups[loop_state.group];
                let new_strength = group.output_at(loop_state.offset, self.tick_gen);
                if let Some((delay, priority)) = loop_state.next_wakeup(group, self.tick_gen) {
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
