//! # [`SSSetAnalysis`]
//!
//! This analysis approximates output strengths using the compile graph's node states and inputs.
//! Every node starts with its current output strength. Sweeps in index order grow each set by what
//! the sets of its inputs allow until a sweep changes nothing. Sets only grow, so the sweeps
//! terminate and can retain tighter bounds through cycles. Correlations between inputs are not
//! tracked.
//!
//! A queued repeater tick can emit a pulse after its input disappears, so pending repeaters
//! also admit both 0 and 15.

use crate::compile_graph::{CompileGraph, Direction, LinkType, NodeIdx, NodeState, NodeType};
use crate::passes::{AnalysisInfo, AnalysisInfos, AnalysisUsage, Pass};
use crate::{CompilerInput, CompilerOptions};
use mchprs_blocks::blocks::ComparatorMode;
use mchprs_world::World;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SSSet(u16);

impl SSSet {
    pub const ZERO: SSSet = SSSet(1);
    pub const BINARY: SSSet = SSSet(1 | 1 << 15);

    pub fn singleton(ss: u8) -> SSSet {
        SSSet(1 << ss)
    }

    fn binary(can_be_off: bool, can_be_on: bool) -> SSSet {
        SSSet(can_be_off as u16 | (can_be_on as u16) << 15)
    }

    pub fn contains(self, ss: u8) -> bool {
        self.0 & (1 << ss) != 0
    }

    pub fn min(self) -> u8 {
        debug_assert!(self.0 != 0);
        self.0.trailing_zeros() as u8
    }

    pub fn max(self) -> u8 {
        debug_assert!(self.0 != 0);
        15 - self.0.leading_zeros() as u8
    }

    pub fn union(self, other: SSSet) -> SSSet {
        SSSet(self.0 | other.0)
    }

    /// The strongest of two inputs is one of the two and at least as strong as both minima
    pub fn combine(self, other: SSSet) -> SSSet {
        let threshold = self.min().max(other.min());
        SSSet((self.0 | other.0) & !((1 << threshold) - 1))
    }

    pub fn decay(self, distance: u8) -> SSSet {
        if distance > 15 {
            return SSSet::ZERO;
        }
        SSSet((self.0 >> distance) | (self.min() < distance) as u16)
    }

    pub fn saturating_sub(self, side: SSSet) -> SSSet {
        (0..16)
            .filter(|&ss| side.contains(ss))
            .map(|ss| self.decay(ss))
            .reduce(SSSet::union)
            .unwrap()
    }

    pub fn saturating_compare(self, side: SSSet) -> SSSet {
        let passing = self.0 & !((1 << side.min()) - 1);
        SSSet(passing | (self.min() < side.max()) as u16)
    }

    pub fn far_override(self, far_input: u8) -> SSSet {
        let far = if self.min() < 15 {
            SSSet::singleton(far_input).0
        } else {
            0
        };
        let full = if self.contains(15) { 1 << 15 } else { 0 };
        SSSet(far | full)
    }

    pub fn to_binary(self) -> SSSet {
        SSSet::binary(self.contains(0), self.max() > 0)
    }

    pub fn to_inverted_binary(self) -> SSSet {
        SSSet::binary(self.max() > 0, self.contains(0))
    }
}

#[derive(Default)]
pub struct SSSetInfo {
    sets: Vec<Option<SSSet>>,
}

impl SSSetInfo {
    pub fn get_set(&self, node_idx: NodeIdx) -> Option<SSSet> {
        self.sets.get(node_idx.index()).copied().flatten()
    }
}

impl AnalysisInfo for SSSetInfo {}

pub struct SSSetAnalysis;

impl<W: World> Pass<W> for SSSetAnalysis {
    fn run_pass(
        &self,
        graph: &mut CompileGraph,
        _: &CompilerOptions,
        _: &CompilerInput<'_, W>,
        analysis_infos: &mut AnalysisInfos,
    ) {
        let nodes: Vec<NodeIdx> = graph.node_indices().collect();
        let mut sets = vec![None; graph.node_bound()];
        let mut dirty = vec![true; graph.node_bound()];
        for &node_idx in &nodes {
            let node = &graph[node_idx];
            let initial = if node.state.pending_tick && matches!(node.ty, NodeType::Repeater { .. })
            {
                SSSet::BINARY
            } else {
                SSSet::singleton(node.state.output_strength)
            };
            sets[node_idx.index()] = Some(initial);
        }

        let mut changed = true;
        while changed {
            changed = false;
            for &node_idx in &nodes {
                if !dirty[node_idx.index()] {
                    continue;
                }
                dirty[node_idx.index()] = false;

                let (default_input, side_input) = collect_inputs(graph, &sets, node_idx);
                let node = &graph[node_idx];
                let old = sets[node_idx.index()].unwrap();
                let evaluated = if let NodeType::TypedLut { table, inputs, .. } = &node.ty {
                    // Per-slot possible groups, enumerated over table
                    // entries (correlations between inputs are not
                    // tracked, as elsewhere in this analysis).
                    let mut possible_groups = [[false; 16]; 8];
                    let mut seen_slots = [false; 8];
                    for edge in graph.edges(node_idx, Direction::Incoming) {
                        if let Some(slot) = edge.weight().slot {
                            let slot = slot.min(7) as usize;
                            if slot < inputs.len() {
                                seen_slots[slot] = true;
                                let set = sets[edge.source().index()].unwrap();
                                for strength in 0..16u8 {
                                    if set.contains(strength) {
                                        possible_groups[slot]
                                            [inputs[slot].group_of[strength as usize] as usize] =
                                            true;
                                    }
                                }
                            }
                        }
                    }
                    // Grouped outputs other than the first carry
                    // no input links (shared boundary state):
                    // unseen slots can be any group.
                    for (slot, input) in inputs.iter().enumerate() {
                        if !seen_slots[slot] {
                            for possible in possible_groups[slot]
                                .iter_mut()
                                .take(input.groups.max(1) as usize)
                            {
                                *possible = true;
                            }
                        }
                    }
                    let mut bits = 0u16;
                    for (index, value) in table.iter().enumerate() {
                        let mut rest = index;
                        let possible = inputs.iter().enumerate().all(|(i, input)| {
                            let group = rest % input.groups.max(1) as usize;
                            rest /= input.groups.max(1) as usize;
                            possible_groups[i][group]
                        });
                        if possible {
                            bits |= 1 << (*value).min(15);
                        }
                    }
                    SSSet(bits)
                } else {
                    evaluate(&node.ty, &node.state, default_input, side_input)
                };
                let new = old.union(evaluated);
                if new == old {
                    continue;
                }
                sets[node_idx.index()] = Some(new);
                changed = true;

                for neighbor in graph.neighbors(node_idx, Direction::Outgoing) {
                    dirty[neighbor.index()] = true;
                }
            }
        }

        analysis_infos.insert_analysis(SSSetInfo { sets });
    }

    fn status_message(&self) -> &'static str {
        "Analyzing signal strength sets"
    }

    fn analysis_usage(&self, au: &mut AnalysisUsage) {
        au.set_preserves_all();
    }

    fn driver_key(&self) -> &'static str {
        "ss-set-analysis"
    }
}

fn collect_inputs(
    graph: &CompileGraph,
    sets: &[Option<SSSet>],
    node_idx: NodeIdx,
) -> (SSSet, SSSet) {
    let mut default_input = SSSet::ZERO;
    let mut side_input = SSSet::ZERO;
    for edge in graph.edges(node_idx, Direction::Incoming) {
        let link = edge.weight();
        if link.slot.is_some() {
            continue;
        }
        let source = sets[edge.source().index()].unwrap().decay(link.ss);
        match link.ty {
            LinkType::Default => default_input = default_input.combine(source),
            LinkType::Side => side_input = side_input.combine(source),
        }
    }
    (default_input, side_input)
}

fn evaluate(ty: &NodeType, state: &NodeState, default_input: SSSet, side_input: SSSet) -> SSSet {
    match ty {
        NodeType::Repeater { .. } => {
            if side_input.contains(0) {
                default_input.to_binary()
            } else {
                SSSet::singleton(state.output_strength)
            }
        }
        NodeType::Torch => default_input.to_inverted_binary(),
        NodeType::Lamp | NodeType::Trapdoor | NodeType::NoteBlock { .. } => {
            default_input.to_binary()
        }
        NodeType::Comparator {
            mode, far_input, ..
        } => {
            let input = match far_input {
                Some(far_input) => default_input.far_override(*far_input),
                None => default_input,
            };
            match mode {
                ComparatorMode::Compare => input.saturating_compare(side_input),
                ComparatorMode::Subtract => input.saturating_sub(side_input),
            }
        }
        NodeType::Wire => default_input,
        NodeType::Constant => SSSet::singleton(state.output_strength),
        NodeType::Button | NodeType::Lever | NodeType::PressurePlate => SSSet::BINARY,
        NodeType::AnalogLut1 { table, stages, .. } => {
            // Image of the input set under the table, plus every virtual
            // repeater contribution: a dominated contribution can be the
            // output during a transient even though it is not in the
            // table's image.
            let mut bits = 1u16 << table[0].min(15);
            for ss in 0..16u8 {
                if default_input.contains(ss) {
                    bits |= 1 << (table[ss as usize]).min(15);
                }
            }
            for stage in stages {
                bits |= 1 << (stage.base).min(15);
                for contribution in stage.contributions {
                    bits |= 1 << contribution.min(15);
                }
            }
            SSSet(bits)
        }
        NodeType::AnalogLut2 { table, stages, .. } => {
            let mut bits = 0u16;
            for a in 0..16u8 {
                if !default_input.contains(a) {
                    continue;
                }
                for b in 0..16u8 {
                    if side_input.contains(b) {
                        bits |= 1 << (table[a as usize * 16 + b as usize]).min(15);
                    }
                }
            }
            for stage in stages {
                match stage {
                    crate::compile_graph::Lut2Stage::Contributions {
                        base,
                        contributions_a,
                        contributions_b,
                    } => {
                        bits |= 1 << (*base).min(15);
                        for contribution in contributions_a.iter().chain(contributions_b) {
                            bits |= 1 << (*contribution).min(15);
                        }
                    }
                    crate::compile_graph::Lut2Stage::Lut1(stage) => {
                        bits |= 1 << (stage.base).min(15);
                        for contribution in stage.contributions {
                            bits |= 1 << contribution.min(15);
                        }
                    }
                    crate::compile_graph::Lut2Stage::ThresholdBank(_) => {}
                }
            }
            SSSet(bits)
        }
        NodeType::Adder { .. } => SSSet::BINARY,
        NodeType::TypedLut { table, .. } => {
            // Fallback only; the pass handles TypedLut per-slot above.
            let mut bits = 0u16;
            for value in table.iter() {
                bits |= 1 << (*value).min(15);
            }
            SSSet(bits)
        }
        NodeType::LoopMemory {
            slots, transform, ..
        } => {
            // Any slot value, transformed any number of laps, plus a
            // possible written 15.
            let mut bits = 1u16 << 15;
            for slot in slots.iter() {
                let mut value = (*slot).min(15);
                for _ in 0..16 {
                    bits |= 1 << value;
                    value = transform[value as usize].min(15);
                }
            }
            SSSet(bits)
        }
    }
}
