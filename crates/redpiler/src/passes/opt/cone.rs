//! # [`ConeAbstract`]
//!
//! Abstracts a component cone into sampled LUT nodes. Cones are
//! found two ways: marker-delimited (input ports
//! `in:<name>:<type>`, one or two analog inputs or three to six
//! provably-binary inputs, and output ports `out:<name>:<type>`),
//! and automatically, by estimating the boundary of a levelized
//! comparator component with no markers at all. Marker cones run
//! first; automatic detection skips components touching a port.
//!
//! The interior must be a levelized comparator cone: comparators,
//! constants, and already-sampled LUTs, no cycles, no pending ticks,
//! no taps to the outside, and every path from an input to a node
//! must have the same total delay. The cone function is then
//! enumerated over all input strengths (16 or 256 combinations),
//! fitted to a known formula when possible (`a + b`, `a - b`, logic
//! operations, ...), and replaced by one sampled `AnalogLut1` /
//! `AnalogLut2` per output port with the cone's delay. Sampled
//! semantics match comparator cones: input is sampled at tick time
//! and short pulses are not extended.
//!
//! Equivalence checks before replacing: the interior's current
//! outputs must match the enumerated function at the current input
//! strengths (no transient in flight), input type groups are checked
//! against the table (recorded on the port annotation; the full
//! table is exact regardless), and output ports are marked verified
//! once their delivered strengths have been enumerated. Anything
//! that does not check out is left alone.

use crate::compile_graph::{
    Annotations, CompileGraph, CompileLink, CompileNode, Direction, LinkType, NodeIdx, NodeState,
    NodeType, TypedInput,
};
use crate::passes::{AnalysisInfos, Pass};
use crate::{CompilerInput, CompilerOptions, LutLimits};
use mchprs_blocks::blocks::ComparatorMode;
use mchprs_world::World;
use rustc_hash::{FxHashMap, FxHashSet};
use std::time::{Duration, Instant};
use tracing::trace;

pub struct ConeAbstract;

impl<W: World> Pass<W> for ConeAbstract {
    fn run_pass(
        &self,
        graph: &mut CompileGraph,
        options: &CompilerOptions,
        _: &CompilerInput<'_, W>,
        _: &mut AnalysisInfos,
    ) {
        let limits = options.lut_limits.sanitized();
        let mut budget = ConeBudget::new(limits);
        if try_abstract_cone_budget(graph, limits, &mut budget) {
            trace!("ConeAbstract replaced a marker-delimited cone");
        }
        let auto = try_abstract_auto_cones_budget(graph, limits, &mut budget);
        if auto > 0 {
            trace!("ConeAbstract replaced {auto} automatic cones");
        }
    }

    fn status_message(&self) -> &'static str {
        "Abstracting marker-delimited cones"
    }

    fn driver_key(&self) -> &'static str {
        "cone-abstract"
    }
}

/// Search budget for cone detection: a deterministic work
/// budget (graph visits / enumeration steps) derived from
/// `redpiler_abstract_budget_ms`, plus a wall-clock deadline
/// as a safety net. Exhausting either only stops further
/// folding; already-folded cones stay folded and equivalence
/// is preserved. This bounds compile time on huge plots where
/// detection would otherwise scan far beyond the cones it
/// actually folds.
struct ConeBudget {
    deadline: Instant,
    work: u64,
    work_limit: u64,
    next_deadline_check: u64,
}

impl ConeBudget {
    fn new(limits: LutLimits) -> ConeBudget {
        let budget_ms = limits.sanitized().abstract_budget_ms;
        ConeBudget {
            deadline: Instant::now() + Duration::from_millis(budget_ms),
            work: 0,
            // Roughly 50k graph visits per budgeted millisecond:
            // generous for localized detection (a 165k-node plot
            // needs a few million), tight enough to stop a
            // pathological scan deterministically.
            work_limit: budget_ms.saturating_mul(50_000),
            next_deadline_check: 65_536,
        }
    }

    /// Charge `units` of work; false when the budget is spent.
    fn charge(&mut self, units: u64) -> bool {
        self.work = self.work.saturating_add(units);
        if self.work > self.work_limit {
            return false;
        }
        if self.work >= self.next_deadline_check {
            self.next_deadline_check = self.work.saturating_add(65_536);
            if Instant::now() >= self.deadline {
                return false;
            }
        }
        true
    }

    fn exhausted(&mut self) -> bool {
        !self.charge(0)
    }
}

fn comparator_output(mode: ComparatorMode, input: u8, side: u8) -> u8 {
    match mode {
        ComparatorMode::Compare => {
            if input >= side {
                input
            } else {
                0
            }
        }
        ComparatorMode::Subtract => input.saturating_sub(side),
    }
}

fn node_delay(ty: &NodeType) -> Option<u8> {
    match ty {
        NodeType::Comparator {
            facing_diode: false,
            ..
        } => Some(1),
        NodeType::Constant => Some(0),
        // A torch is a Normal-priority sampled NOT, like a
        // comparator: admitting it lets address decoders (torch
        // NOTs feeding comparator ANDNOTs) and ROM OR planes
        // fold. Repeaters stay excluded: pulse extension and
        // Higher/High priority break the sampled equivalence.
        NodeType::Torch => Some(1),
        NodeType::AnalogLut1 {
            delay,
            sampled: true,
            ..
        } => Some(*delay),
        NodeType::AnalogLut2 {
            delay,
            sampled: true,
            ..
        } => Some(*delay),
        NodeType::TypedLut { delay, .. } => Some(*delay),
        _ => None,
    }
}

#[allow(dead_code)]
pub fn try_abstract_cone(graph: &mut CompileGraph, limits: LutLimits) -> bool {
    try_abstract_cone_budget(graph, limits, &mut ConeBudget::new(limits))
}

fn try_abstract_cone_budget(
    graph: &mut CompileGraph,
    limits: LutLimits,
    budget: &mut ConeBudget,
) -> bool {
    // Collect ports, then group outputs into components (outputs
    // whose backward-reachable interiors intersect) so unrelated
    // parts in the same plot do not block or contaminate each other.
    let mut all_inputs: Vec<NodeIdx> = Vec::new();
    let mut all_outputs: Vec<NodeIdx> = Vec::new();
    for idx in graph.node_indices() {
        if let Some(port) = &graph[idx].annotations.port {
            if port.is_input {
                all_inputs.push(idx);
            } else {
                all_outputs.push(idx);
            }
        }
    }
    if all_inputs.is_empty() || all_outputs.is_empty() {
        return false;
    }
    // Local backward reach: only delay nodes can be cone
    // interior, so traversal stops at input ports, constants,
    // and non-delay nodes instead of walking the whole plot
    // upstream of every output (the old unbounded walk was
    // 96% of cone compile time on a real CPU).
    let input_set: FxHashSet<NodeIdx> = all_inputs.iter().copied().collect();
    let backward_of = |graph: &CompileGraph, out: NodeIdx| -> FxHashSet<NodeIdx> {
        let mut seen: FxHashSet<NodeIdx> = FxHashSet::default();
        let mut stack = vec![out];
        while let Some(idx) = stack.pop() {
            for prev in graph.neighbors(idx, Direction::Incoming) {
                if input_set.contains(&prev) {
                    seen.insert(prev);
                } else if node_delay(&graph[prev].ty).is_some()
                    && graph[prev].ty != NodeType::Constant
                    && seen.insert(prev)
                {
                    stack.push(prev);
                }
            }
        }
        seen
    };
    let mut groups: Vec<Vec<NodeIdx>> = Vec::new();
    let mut group_reach: Vec<FxHashSet<NodeIdx>> = Vec::new();
    for out in all_outputs {
        if budget.exhausted() {
            break;
        }
        let reach = backward_of(graph, out);
        if !budget.charge(reach.len() as u64) {
            break;
        }
        let mut placed = false;
        for (group, group_set) in groups.iter_mut().zip(group_reach.iter_mut()) {
            if !group_set.is_disjoint(&reach) {
                group.push(out);
                group_set.extend(reach.iter().copied());
                placed = true;
                break;
            }
        }
        if !placed {
            groups.push(vec![out]);
            group_reach.push(reach);
        }
    }
    let mut any = false;
    for (outputs, reach) in groups.into_iter().zip(group_reach) {
        let inputs: Vec<NodeIdx> = all_inputs
            .iter()
            .copied()
            .filter(|idx| reach.contains(idx))
            .collect();
        // Three or more marked inputs fold as a typed cone: each
        // input partition comes from its port type annotation, the
        // table has one entry per group tuple (Bool 2^n, 4NumSys
        // 4^n, ...), capped by the configured limits. Exactness is
        // verified inside: full analog enumeration for <=4 inputs
        // proves the function depends only on the group tuple; for
        // more inputs only Bool partitions with provably-binary
        // sources are accepted (an analog source annotated Bool
        // could deliver intermediate strengths the table cannot
        // represent, and 16^5 enumeration is not worth it).
        if inputs.len() <= 2 {
            if try_abstract_cone_ports(graph, inputs, outputs, None, None, false, limits, budget) {
                any = true;
            }
        } else if inputs.len() <= limits.max_inputs {
            let typed: Option<Vec<(NodeIdx, TypedInput)>> = inputs
                .iter()
                .map(|idx| {
                    let port = graph[*idx].annotations.port.as_ref()?;
                    TypedInput::from_signal_type(&port.signal_type).map(|input| (*idx, input))
                })
                .collect();
            if let Some(typed) = typed {
                let entries = typed
                    .iter()
                    .try_fold(1usize, |acc, (_, input)| {
                        acc.checked_mul(input.groups as usize)
                    })
                    .unwrap_or(usize::MAX);
                let proof = typed.iter().all(|(idx, input)| {
                    input.is_bool()
                        && graph[*idx]
                            .ty
                            .is_binary_output(graph[*idx].state.output_strength)
                });
                if entries <= limits.max_entries
                    && (inputs.len() <= 4 || proof)
                    && try_abstract_cone_ports(
                        graph,
                        inputs,
                        outputs,
                        None,
                        Some(typed),
                        proof,
                        limits,
                        budget,
                    )
                {
                    any = true;
                }
            }
        }
    }
    any
}

fn try_abstract_cone_ports(
    graph: &mut CompileGraph,
    mut inputs: Vec<NodeIdx>,
    outputs: Vec<NodeIdx>,
    predetermined_interior: Option<FxHashSet<NodeIdx>>,
    typed: Option<Vec<(NodeIdx, TypedInput)>>,
    typed_proof: bool,
    limits: LutLimits,
    budget: &mut ConeBudget,
) -> bool {
    let limits = limits.sanitized();
    if outputs.is_empty() {
        return false;
    }
    match &typed {
        Some(typed) => {
            let entries = typed
                .iter()
                .try_fold(1usize, |acc, (_, input)| {
                    acc.checked_mul(input.groups as usize)
                })
                .unwrap_or(usize::MAX);
            if !(3..=limits.max_inputs).contains(&inputs.len())
                || typed.len() != inputs.len()
                || entries > limits.max_entries
            {
                return false;
            }
        }
        None => {
            // Analog table: 16 entries for one input, 256 for two.
            let entries = if inputs.len() == 1 { 16 } else { 256 };
            if inputs.is_empty() || inputs.len() > 2 || entries > limits.max_entries {
                return false;
            }
        }
    }
    if inputs
        .iter()
        .all(|idx| graph[*idx].annotations.port.is_some())
    {
        inputs.sort_by_key(|idx| graph[*idx].annotations.port.as_ref().unwrap().name.clone());
    } else {
        inputs.sort_by_key(|idx| idx.index());
    }
    let typed: Option<Vec<TypedInput>> = typed.map(|typed| {
        inputs
            .iter()
            .map(|idx| {
                typed
                    .iter()
                    .find(|(node, _)| node == idx)
                    .map(|(_, input)| *input)
                    .unwrap_or_else(TypedInput::bool)
            })
            .collect()
    });
    let input_set: FxHashSet<NodeIdx> = inputs.iter().copied().collect();
    let output_set: FxHashSet<NodeIdx> = outputs.iter().copied().collect();
    if !input_set.is_disjoint(&output_set) {
        return false;
    }

    // Interior, computed locally. With a predetermined
    // interior (automatic detection) the component is already
    // known, so only verify every node lies on an
    // input-to-output path *inside* the component. Without
    // one (marker cone), walk backward from the outputs
    // through delay nodes only, stopping at inputs and
    // constants, then keep the part reachable from the inputs.
    // The previous forward/backward walks were unbounded and
    // visited most of a 165k-node plot per attempt.
    let interior: FxHashSet<NodeIdx> = match predetermined_interior {
        Some(interior) => {
            let mut forward: FxHashSet<NodeIdx> = FxHashSet::default();
            let mut stack: Vec<NodeIdx> = inputs.clone();
            while let Some(idx) = stack.pop() {
                for next in graph.neighbors(idx, Direction::Outgoing) {
                    if interior.contains(&next) && forward.insert(next) {
                        stack.push(next);
                    }
                }
            }
            let mut backward: FxHashSet<NodeIdx> = FxHashSet::default();
            let mut stack: Vec<NodeIdx> = outputs.clone();
            while let Some(idx) = stack.pop() {
                for prev in graph.neighbors(idx, Direction::Incoming) {
                    if interior.contains(&prev) && backward.insert(prev) {
                        stack.push(prev);
                    }
                }
            }
            if !budget.charge((forward.len() + backward.len()) as u64) {
                return false;
            }
            if !interior
                .iter()
                .all(|idx| forward.contains(idx) && backward.contains(idx))
            {
                return false;
            }
            interior
        }
        None => {
            let mut backward: FxHashSet<NodeIdx> = FxHashSet::default();
            let mut stack: Vec<NodeIdx> = outputs.clone();
            while let Some(idx) = stack.pop() {
                for prev in graph.neighbors(idx, Direction::Incoming) {
                    if input_set.contains(&prev)
                        || output_set.contains(&prev)
                        || graph[prev].ty == NodeType::Constant
                    {
                        continue;
                    }
                    if node_delay(&graph[prev].ty).is_some() && backward.insert(prev) {
                        stack.push(prev);
                    }
                }
            }
            let mut forward: FxHashSet<NodeIdx> = FxHashSet::default();
            let mut stack: Vec<NodeIdx> = inputs.clone();
            while let Some(idx) = stack.pop() {
                for next in graph.neighbors(idx, Direction::Outgoing) {
                    if backward.contains(&next) && forward.insert(next) {
                        stack.push(next);
                    }
                }
            }
            if !budget.charge((forward.len() + backward.len()) as u64) {
                return false;
            }
            forward
        }
    };
    if interior.is_empty() || interior.len() <= outputs.len() {
        return false;
    }

    // Validate interior nodes and boundary edges.
    for &idx in &interior {
        let node = &graph[idx];
        if node.is_input || node.is_output || node.state.pending_tick {
            return false;
        }
        if node_delay(&node.ty).is_none() {
            return false;
        }
        for edge in graph.edges(idx, Direction::Incoming) {
            let source = edge.source();
            // Constants (container overrides) may feed the cone
            // without being reachable from the input ports; they
            // are fixed-value predecessors and are not removed,
            // so sharing one with the outside is fine.
            if !interior.contains(&source)
                && !input_set.contains(&source)
                && graph[source].ty != NodeType::Constant
            {
                return false;
            }
        }
        for edge in graph.edges(idx, Direction::Outgoing) {
            let target = edge.target();
            if !interior.contains(&target) && !output_set.contains(&target) {
                return false;
            }
        }
    }

    // Levelize: level(node) = level(predecessor) + delay(node) must
    // agree on every path (constants are available at every level).
    let mut levels: FxHashMap<NodeIdx, u16> = FxHashMap::default();
    for &idx in &inputs {
        levels.insert(idx, 0);
    }
    let mut remaining: Vec<NodeIdx> = interior.iter().copied().collect();
    let mut ordered: Vec<NodeIdx> = Vec::new();
    while !remaining.is_empty() {
        let mut progress = false;
        remaining.retain(|&idx| {
            let delay = node_delay(&graph[idx].ty).unwrap() as u16;
            let mut level: Option<u16> = None;
            for edge in graph.edges(idx, Direction::Incoming) {
                let source = edge.source();
                if graph[source].ty == NodeType::Constant {
                    continue;
                }
                let Some(&pred_level) = levels.get(&source) else {
                    return true; // predecessor not levelized yet
                };
                let candidate = pred_level.saturating_add(delay);
                match level {
                    None => level = Some(candidate),
                    Some(existing) if existing != candidate => {
                        level = Some(u16::MAX); // inconsistent marker
                    }
                    _ => {}
                }
            }
            match level {
                Some(u16::MAX) => {
                    levels.insert(idx, u16::MAX);
                    ordered.push(idx);
                    progress = true;
                    false
                }
                Some(level) => {
                    levels.insert(idx, level);
                    ordered.push(idx);
                    progress = true;
                    false
                }
                None => {
                    // Only constant predecessors (or none): level is
                    // its own delay from the inputs' time origin.
                    levels.insert(idx, delay);
                    ordered.push(idx);
                    progress = true;
                    false
                }
            }
        });
        if !progress {
            return false; // cycle
        }
    }
    if levels.values().any(|level| *level == u16::MAX) {
        return false;
    }
    ordered.sort_by_key(|idx| levels[idx]);
    // Constant predecessors get evaluation slots too (they are not
    // interior and survive the replacement).
    let mut constants: Vec<NodeIdx> = Vec::new();
    for &idx in &interior {
        for edge in graph.edges(idx, Direction::Incoming) {
            let source = edge.source();
            if graph[source].ty == NodeType::Constant && !constants.contains(&source) {
                constants.push(source);
            }
        }
    }
    constants.extend(ordered);
    let ordered = constants;

    // Per-output delay and link type of the cone contribution.
    struct OutputPlan {
        idx: NodeIdx,
        delay: u8,
        link_ty: LinkType,
        table: Vec<u8>,
        external: bool,
    }
    let mut plans: Vec<OutputPlan> = Vec::new();
    for &out_idx in &outputs {
        let mut delay: Option<u16> = None;
        let mut link_ty: Option<LinkType> = None;
        let mut external = false;
        let mut cone_edges = 0usize;
        for edge in graph.edges(out_idx, Direction::Incoming) {
            let source = edge.source();
            if !interior.contains(&source) && !input_set.contains(&source) {
                external = true; // external contribution to the sink stays
                continue;
            }
            cone_edges += 1;
            // Multiple branches merging at the output expose a
            // transient maximum (e.g. a momentary zero when one
            // branch falls before another rises in the same tick)
            // that a single sampled LUT cannot reproduce; downstream
            // state such as a lamp's delayed turn-off can observe
            // the difference at tick boundaries. Only abstract
            // single-edge outputs.
            if cone_edges > 1 {
                return false;
            }
            let source_level = levels[&source];
            match delay {
                None => delay = Some(source_level),
                Some(existing) if existing != source_level => return false,
                _ => {}
            }
            match link_ty {
                None => link_ty = Some(edge.weight().ty),
                Some(existing) if existing != edge.weight().ty => return false,
                _ => {}
            }
        }
        let (Some(delay), Some(link_ty)) = (delay, link_ty) else {
            return false;
        };
        if delay == 0 || delay > 255 {
            return false;
        }
        let delay = delay as u8;
        plans.push(OutputPlan {
            idx: out_idx,
            delay,
            link_ty,
            table: Vec::new(),
            external,
        });
    }

    // Enumerate the cone function over all input strengths.
    // Precompute an evaluation plan (per-node kind and predecessor
    // positions) once, then run all 16/256 combinations over a
    // reusable value vector: building a hash map per combination
    // dominated compile time for wide cones.
    enum EvalKind {
        Torch,
        Comparator {
            mode: ComparatorMode,
            far_input: Option<u8>,
        },
        Constant(u8),
        Lut1([u8; 16]),
        Lut2(Box<[u8; 256]>),
        TypedLut(Box<[u8]>, Box<[TypedInput]>),
    }
    struct EvalStep {
        kind: EvalKind,
        // (value position, link weight, is side link, bool slot)
        edges: Vec<(usize, u8, bool, Option<u8>)>,
    }
    let position: FxHashMap<NodeIdx, usize> = ordered
        .iter()
        .enumerate()
        .map(|(pos, idx)| (*idx, pos))
        .collect();
    let input_pos = |idx: NodeIdx| -> Option<usize> {
        if let Some(i) = inputs.iter().position(|input| *input == idx) {
            Some(ordered.len() + i)
        } else {
            position.get(&idx).copied()
        }
    };
    let mut steps: Vec<EvalStep> = Vec::with_capacity(ordered.len());
    for &idx in &ordered {
        let kind = match &graph[idx].ty {
            NodeType::Torch => EvalKind::Torch,
            NodeType::Comparator {
                mode, far_input, ..
            } => EvalKind::Comparator {
                mode: *mode,
                far_input: *far_input,
            },
            NodeType::Constant => EvalKind::Constant(graph[idx].state.output_strength),
            NodeType::AnalogLut1 { table, .. } => EvalKind::Lut1(*table),
            NodeType::AnalogLut2 { table, .. } => EvalKind::Lut2(table.clone()),
            NodeType::TypedLut { table, inputs, .. } => {
                // Grouped outputs other than the first carry no
                // input links; their function is not determined
                // by this node's edges, so they cannot be cone
                // interior.
                let slot_edges = graph
                    .edges(idx, Direction::Incoming)
                    .filter(|edge| edge.weight().slot.is_some())
                    .count();
                if slot_edges < inputs.len() {
                    return false;
                }
                EvalKind::TypedLut(table.clone(), inputs.clone())
            }
            _ => return false,
        };
        let mut edges = Vec::new();
        if !matches!(kind, EvalKind::Constant(_)) {
            for edge in graph.edges(idx, Direction::Incoming) {
                // The backend torch samples its default input
                // only; a side link into it is not modelled by
                // the enumeration, so reject conservatively.
                if matches!(kind, EvalKind::Torch) && edge.weight().ty == LinkType::Side {
                    return false;
                }
                let Some(pos) = input_pos(edge.source()) else {
                    return false;
                };
                edges.push((
                    pos,
                    edge.weight().ss,
                    edge.weight().ty == LinkType::Side,
                    edge.weight().slot,
                ));
            }
        }
        steps.push(EvalStep { kind, edges });
    }
    // Per-output delivered-strength sources (position, weight).
    let mut plan_sources: Vec<Vec<(usize, u8)>> = Vec::with_capacity(plans.len());
    for plan in &plans {
        let mut sources = Vec::new();
        for edge in graph.edges(plan.idx, Direction::Incoming) {
            let source = edge.source();
            if interior.contains(&source) || input_set.contains(&source) {
                let Some(pos) = input_pos(source) else {
                    return false;
                };
                sources.push((pos, edge.weight().ss));
            }
        }
        plan_sources.push(sources);
    }
    let mut values = vec![0u8; ordered.len() + 8];
    let evaluate = |values: &mut [u8], input_values: &[u8]| {
        for (i, value) in input_values.iter().enumerate() {
            values[ordered.len() + i] = *value;
        }
        for (pos, step) in steps.iter().enumerate() {
            values[pos] = match &step.kind {
                EvalKind::Constant(value) => *value,
                kind => {
                    let mut default_input = 0u8;
                    let mut side_input = 0u8;
                    for &(src, weight, side, _) in &step.edges {
                        let value = values[src].saturating_sub(weight);
                        if side {
                            side_input = side_input.max(value);
                        } else {
                            default_input = default_input.max(value);
                        }
                    }
                    match kind {
                        EvalKind::Torch => {
                            if default_input == 0 {
                                15
                            } else {
                                0
                            }
                        }
                        EvalKind::Comparator { mode, far_input } => {
                            let input = match far_input {
                                Some(far) if default_input < 15 => *far,
                                _ => default_input,
                            };
                            comparator_output(*mode, input, side_input)
                        }
                        EvalKind::Lut1(table) => table[default_input as usize],
                        EvalKind::Lut2(table) => {
                            table[default_input as usize * 16 + side_input as usize]
                        }
                        EvalKind::TypedLut(table, typed_inputs) => {
                            let mut index = 0usize;
                            let mut stride = 1usize;
                            for (slot, input) in typed_inputs.iter().enumerate() {
                                let strength = step
                                    .edges
                                    .iter()
                                    .find(|edge| edge.3 == Some(slot as u8))
                                    .map(|edge| values[edge.0])
                                    .unwrap_or(0);
                                index +=
                                    input.group_of[strength.min(15) as usize] as usize * stride;
                                stride *= input.groups.max(1) as usize;
                            }
                            table[index.min(table.len().saturating_sub(1))]
                        }
                        EvalKind::Constant(_) => unreachable!(),
                    }
                }
            };
        }
    };
    // Analog cones enumerate every strength. Typed cones enumerate
    // one representative per group tuple (mixed radix, first input
    // least significant); exactness is verified below.
    let combos: Vec<Vec<u8>> = if let Some(typed) = &typed {
        let entries: usize = typed.iter().map(|input| input.groups as usize).product();
        (0..entries)
            .map(|index| {
                let mut rest = index;
                typed
                    .iter()
                    .map(|input| {
                        let group = (rest % input.groups as usize) as u8;
                        rest /= input.groups as usize;
                        input.representative(group)
                    })
                    .collect()
            })
            .collect()
    } else if inputs.len() == 1 {
        (0..16u8).map(|a| vec![a]).collect()
    } else {
        (0..16u8)
            .flat_map(|a| (0..16u8).map(move |b| vec![a, b]))
            .collect()
    };
    if !budget.charge((combos.len() * ordered.len().max(1)) as u64) {
        return false;
    }
    // Evaluate each input combination once for all output plans.
    for combo in &combos {
        evaluate(&mut values, combo);
        for (plan, sources) in plans.iter_mut().zip(&plan_sources) {
            let delivered = sources
                .iter()
                .map(|&(pos, weight)| values[pos].saturating_sub(weight))
                .max()
                .unwrap_or(0);
            plan.table.push(delivered);
        }
    }

    // Initial-state consistency: current interior outputs must match
    // the function at the current input strengths.
    let current: Vec<u8> = inputs
        .iter()
        .map(|idx| graph[*idx].state.output_strength.min(15))
        .collect();
    evaluate(&mut values, &current);
    for &idx in &interior {
        if graph[idx].state.output_strength != values[position[&idx]] {
            return false;
        }
    }

    // Typed exactness: the table was built from group
    // representatives, so prove the cone function depends only on
    // the group tuple. With provably-binary Bool sources that is
    // already guaranteed; otherwise (<=4 inputs, enforced by the
    // caller) enumerate every analog combination and compare.
    if let Some(typed) = &typed {
        if !typed_proof {
            if inputs.len() > 4 {
                return false;
            }
            let total = 16usize.pow(inputs.len() as u32);
            if !budget.charge((total * ordered.len().max(1)) as u64) {
                return false;
            }
            for combo_index in 0..total {
                let mut rest = combo_index;
                let combo: Vec<u8> = (0..inputs.len())
                    .map(|_| {
                        let value = (rest % 16) as u8;
                        rest /= 16;
                        value
                    })
                    .collect();
                let mut index = 0usize;
                let mut stride = 1usize;
                for (i, input) in typed.iter().enumerate() {
                    index += input.group_of[combo[i] as usize] as usize * stride;
                    stride *= input.groups as usize;
                }
                evaluate(&mut values, &combo);
                for (plan, sources) in plans.iter().zip(&plan_sources) {
                    let delivered = sources
                        .iter()
                        .map(|&(pos, weight)| values[pos].saturating_sub(weight))
                        .max()
                        .unwrap_or(0);
                    if delivered != plan.table[index] {
                        return false;
                    }
                }
            }
        }
        // The partition is verified (by proof or enumeration).
        for &idx in &inputs {
            if let Some(port) = &mut graph[idx].annotations.port {
                port.verified = Some(true);
            }
        }
    }

    // Type checks, recorded on the port annotations. The full table
    // is exact for every input value, so a violated input group does
    // not block replacement; it is recorded as unverified. Automatic
    // cones have no annotations to record on.
    if typed.is_none() {
        for (input_index, &idx) in inputs.iter().enumerate() {
            let Some(port) = &graph[idx].annotations.port else {
                continue;
            };
            let respects = plans.iter().all(|plan| {
                (0..16u8).all(|x| {
                    (0..16u8).all(|y| {
                        if !port.signal_type.equivalent(x, y) {
                            return true;
                        }
                        if inputs.len() == 1 {
                            plan.table[x as usize] == plan.table[y as usize]
                        } else if input_index == 0 {
                            (0..16).all(|b| {
                                plan.table[x as usize * 16 + b] == plan.table[y as usize * 16 + b]
                            })
                        } else {
                            (0..16).all(|a| {
                                plan.table[a * 16 + x as usize] == plan.table[a * 16 + y as usize]
                            })
                        }
                    })
                })
            });
            // A type that distinguishes Empty from driven 0 cannot be
            // verified by strength enumeration alone (there is no
            // runtime Empty), so do not claim verification for it.
            let respects = respects && !port.signal_type.has_empty();
            graph[idx].annotations.port.as_mut().unwrap().verified = Some(respects);
        }
    }

    // Replace: one sampled LUT per output. Typed outputs with
    // the same delay share a group (shared boundary state; only
    // the first carries the input links).
    let group_base = interior.iter().map(|idx| idx.index()).min().unwrap_or(0) as u32;
    let mut group_carriers: Vec<u8> = Vec::new();
    for plan in plans {
        let initial = {
            let index = if let Some(typed) = &typed {
                let mut index = 0usize;
                let mut stride = 1usize;
                for (i, input) in typed.iter().enumerate() {
                    index += input.group_of[current[i] as usize] as usize * stride;
                    stride *= input.groups as usize;
                }
                index
            } else if inputs.len() == 1 {
                current[0] as usize
            } else {
                current[0] as usize * 16 + current[1] as usize
            };
            plan.table[index]
        };
        let ty = if let Some(typed) = &typed {
            NodeType::TypedLut {
                table: plan.table.clone().into_boxed_slice(),
                inputs: typed.clone().into_boxed_slice(),
                delay: plan.delay,
                group: group_base.wrapping_add(plan.delay as u32).max(1),
            }
        } else if inputs.len() == 1 {
            let mut table = [0u8; 16];
            table.copy_from_slice(&plan.table);
            NodeType::AnalogLut1 {
                table,
                stages: Vec::new(),
                delay: plan.delay,
                sampled: true,
            }
        } else {
            let mut table = Box::new([0u8; 256]);
            table.copy_from_slice(&plan.table);
            NodeType::AnalogLut2 {
                table,
                stages: Vec::new(),
                delay: plan.delay,
                sampled: true,
            }
        };
        let lut = graph.add_node(CompileNode {
            ty,
            block: Default::default(),
            name: None,
            state: NodeState::comparator(initial > 0, initial),
            is_input: false,
            is_output: false,
            annotations: Annotations::default(),
        });
        if typed.is_some() {
            if !group_carriers.contains(&plan.delay) {
                group_carriers.push(plan.delay);
                for (i, &input) in inputs.iter().enumerate() {
                    graph.add_edge(input, lut, CompileLink::typed_input(i as u8));
                }
            }
        } else {
            graph.add_edge(inputs[0], lut, CompileLink::default(0));
            if inputs.len() == 2 {
                graph.add_edge(inputs[1], lut, CompileLink::side(0));
            }
        }
        graph.add_edge(lut, plan.idx, CompileLink::new(plan.link_ty, 0));
        // The enumerated table is classified by the output type,
        // but an external contribution to the sink is not part of
        // the enumeration, so verification is only claimed without one.
        if let Some(port) = &mut graph[plan.idx].annotations.port {
            // Empty has no runtime representation, so a type that
            // distinguishes it cannot be claimed verified either.
            port.verified = if plan.external || port.signal_type.has_empty() {
                None
            } else {
                Some(true)
            };
        }
    }
    for idx in interior {
        graph.remove_node(idx);
    }
    true
}

/// Automatic cone detection: estimate the boundary of a levelized
/// comparator component with no markers, so a pasted build benefits
/// without signs. Candidate interior nodes are comparators (not
/// facing a diode), sampled LUTs, and boolean LUTs that are
/// removable and unannotated. A candidate feeding several distinct
/// targets is a separator instead of interior: a shared operand
/// source then stays a boundary input of each component it feeds,
/// rather than merging every consumer into one huge component.
/// Components are the connected candidate sets; boundary inputs are
/// their external predecessors and outputs their external
/// successors. A component folds only under conservative conditions
/// (1-2 analog inputs, or 3+ provably-binary Bool inputs within
/// the configured `LutLimits`; 1-8 outputs; at least
/// `auto_cone_min_nodes` interior nodes and at least 2 more
/// interior nodes than outputs, so small cones whose sampled-LUT
/// fixed cost would not pay off are left alone; at most
/// `auto_cone_max_nodes` interior nodes to bound enumeration cost;
/// no contact with marker ports, which run first
/// and keep priority), and only after the same full enumeration and
/// initial-state verification as a marked cone. Anything else is
/// left alone. Returns the number of cones replaced.
#[allow(dead_code)]
pub fn try_abstract_auto_cones(graph: &mut CompileGraph, limits: LutLimits) -> usize {
    try_abstract_auto_cones_budget(graph, limits, &mut ConeBudget::new(limits))
}

fn try_abstract_auto_cones_budget(
    graph: &mut CompileGraph,
    limits: LutLimits,
    budget: &mut ConeBudget,
) -> usize {
    // Two phases: the conservative boundary estimation first
    // (fanout nodes are separators), then a bolder phase that
    // also folds shared-operand components (fanout nodes become
    // interior, merging their consumers into one component),
    // guesses the Bool partition for 3-4 analog inputs (proven
    // or refuted by full analog enumeration), accepts up to 16
    // outputs, and folds 3-input analog cones when the entry
    // limit allows a 4096-entry table. Every fold still passes
    // the same enumeration + initial-state verification; the
    // bolder phase only widens which boundaries are *tried*.
    // Feedback components and same-tick-observing outputs stay
    // rejected in both phases: fuzzing produced counterexamples
    // for both, and no enumeration of the steady-state function
    // can prove the transient ordering inside a loop or a
    // same-tick sample.
    try_abstract_auto_cones_phase(graph, limits, false, budget)
        + try_abstract_auto_cones_phase(graph, limits, true, budget)
}

fn try_abstract_auto_cones_phase(
    graph: &mut CompileGraph,
    limits: LutLimits,
    bold: bool,
    budget: &mut ConeBudget,
) -> usize {
    let limits = limits.sanitized();
    fn candidate(graph: &CompileGraph, idx: NodeIdx, bold: bool) -> bool {
        let node = &graph[idx];
        if !node.is_removable() || node.annotations.port.is_some() {
            return false;
        }
        if node_delay(&node.ty).is_none() || matches!(node.ty, NodeType::Constant) {
            return false;
        }
        if bold {
            return true;
        }
        // Fanout to several distinct targets: separator (see
        // above). Count distinct targets up to two without
        // allocating (this runs over every node per sweep).
        let mut first: Option<NodeIdx> = None;
        for target in graph.neighbors(idx, Direction::Outgoing) {
            match first {
                None => first = Some(target),
                Some(existing) if existing != target => return false,
                _ => {}
            }
        }
        true
    }

    let mut replaced = 0;
    // Each replacement removes at least two more nodes than it
    // adds, so this terminates; the bound is only a safety net.
    for _ in 0..graph.node_bound().max(1) {
        if !budget.charge((graph.node_count() + graph.edge_count()) as u64) {
            break;
        }
        let candidates: FxHashSet<NodeIdx> = graph
            .node_indices()
            .filter(|idx| candidate(graph, *idx, bold))
            .collect();
        if candidates.is_empty() {
            break;
        }
        // Connected components over candidate-candidate edges.
        let mut components: Vec<FxHashSet<NodeIdx>> = Vec::new();
        let mut unseen = candidates.clone();
        while let Some(&seed) = unseen.iter().next() {
            let mut component: FxHashSet<NodeIdx> = FxHashSet::default();
            let mut stack = vec![seed];
            unseen.remove(&seed);
            while let Some(idx) = stack.pop() {
                component.insert(idx);
                for next in graph
                    .neighbors(idx, Direction::Outgoing)
                    .chain(graph.neighbors(idx, Direction::Incoming))
                {
                    if candidates.contains(&next) && unseen.remove(&next) {
                        stack.push(next);
                    }
                }
            }
            components.push(component);
        }
        // Deterministic order: largest components first (they pay
        // off most), then by lowest node index.
        components.sort_by_key(|component| {
            (
                std::cmp::Reverse(component.len()),
                component.iter().map(|idx| idx.index()).min().unwrap_or(0),
            )
        });

        let mut folded_this_sweep = 0;
        for component in components {
            if component.len() < limits.auto_cone_min_nodes
                || component.len() > limits.auto_cone_max_nodes
            {
                continue;
            }
            // A previous fold in this sweep may have removed nodes
            // of a later component only if they overlapped, which
            // components do not; shared boundary nodes survive.
            if !component.iter().all(|idx| graph.contains_node(*idx)) {
                continue;
            }
            let mut inputs: Vec<NodeIdx> = Vec::new();
            let mut outputs: Vec<NodeIdx> = Vec::new();
            let mut touches_port = false;
            for &idx in &component {
                for edge in graph.edges(idx, Direction::Incoming) {
                    let source = edge.source();
                    if component.contains(&source) {
                        continue;
                    }
                    if graph[source].annotations.port.is_some() {
                        touches_port = true;
                    }
                    if graph[source].ty != NodeType::Constant && !inputs.contains(&source) {
                        inputs.push(source);
                    }
                }
                for edge in graph.edges(idx, Direction::Outgoing) {
                    let target = edge.target();
                    if component.contains(&target) {
                        continue;
                    }
                    if graph[target].annotations.port.is_some() {
                        touches_port = true;
                    }
                    if !outputs.contains(&target) {
                        outputs.push(target);
                    }
                }
            }
            if touches_port
                || outputs.is_empty()
                || outputs.len()
                    > if bold {
                        limits.auto_cone_max_outputs
                    } else {
                        limits.auto_cone_max_outputs.min(8)
                    }
                || component.len() < outputs.len() + 2
                || inputs.iter().any(|idx| outputs.contains(idx))
            {
                continue;
            }
            // Automatic cones only feed outputs whose observation
            // timing a sampled LUT reproduces exactly: immediate
            // observers (lamp/trapdoor/note/wire) and nodes ticking
            // at Higher/High priority (repeaters, staged LUTs, loop
            // ports), which fire before the LUT's Normal delivery
            // just as they fire before the original last
            // comparator. A downstream comparator/torch/sampled LUT
            // ticks at Normal priority and can sample the cone
            // output in the same tick in an order the single LUT
            // entry cannot reproduce (auto-cone fuzzing found this:
            // the sink sampled the new value one tick early).
            // Marked cones keep the user's explicit boundary and
            // the documented same-tick ordering approximation.
            if outputs.iter().any(|idx| {
                !matches!(
                    graph[*idx].ty,
                    NodeType::Lamp
                        | NodeType::Trapdoor
                        | NodeType::NoteBlock { .. }
                        | NodeType::Wire
                        | NodeType::Repeater { .. }
                        | NodeType::LoopMemory { .. }
                        | NodeType::AnalogLut1 { sampled: false, .. }
                        | NodeType::AnalogLut2 { sampled: false, .. }
                )
            }) {
                continue;
            }
            inputs.sort_by_key(|idx| idx.index());
            outputs.sort_by_key(|idx| idx.index());
            // Cheap rejections before the feedback walk: pending
            // interior, no inputs, unprofitable, or no attempt
            // shape the limits allow.
            if inputs.is_empty()
                || component.iter().any(|idx| graph[*idx].state.pending_tick)
                || !limits.profitable(
                    component.len() as u64 * 20,
                    outputs.len() as u64 * (27 + inputs.len().saturating_sub(1) as u64 * 5),
                )
                || (inputs.len() > 2
                    && !(inputs.len() <= limits.max_inputs
                        && (1usize << inputs.len()) <= limits.max_entries))
            {
                continue;
            }
            if !budget.charge(component.len() as u64) {
                break;
            }
            // Never fold a segment of a feedback loop: if an output
            // can reach a boundary input or the interior again, the
            // sampled replacement's transient behavior inside the
            // loop is not the enumeration's business (a pending
            // boundary element and same-tick ordering decide what
            // circulates). Comparator-ring fuzzing produced exactly
            // this counterexample. Marked cones are the user's
            // explicit boundary choice; automatic ones stay acyclic.
            {
                let mut seen: FxHashSet<NodeIdx> = FxHashSet::default();
                let mut stack: Vec<NodeIdx> = outputs.clone();
                let mut feedback = false;
                while let Some(idx) = stack.pop() {
                    if inputs.contains(&idx) || component.contains(&idx) {
                        feedback = true;
                        break;
                    }
                    // Visit cap: an output reaching more than
                    // 4096 downstream nodes is rejected
                    // conservatively instead of walking the plot.
                    if seen.len() > 4096 {
                        feedback = true;
                        break;
                    }
                    if seen.insert(idx) {
                        stack.extend(graph.neighbors(idx, Direction::Outgoing));
                    }
                }
                if !budget.charge(seen.len() as u64) {
                    break;
                }
                if feedback {
                    continue;
                }
            }
            // Typed cones: provably-binary Bool sources always.
            // In the bold phase, also guess Bool for 3-4 analog
            // inputs (full analog enumeration inside proves or
            // refutes group invariance, so a wrong guess only
            // costs compile time), and fall back to a full analog
            // 3-input table when the entry limit allows 4096.
            // Other partitions (4NumSys etc.) still need a marker
            // annotation to suggest them.
            if inputs.is_empty() {
                continue;
            }
            // Profitability gate (automatic cones only; a marked
            // cone is the user's explicit boundary). Per
            // input-change wave the interior costs an update plus
            // a tick per node, while the replacement is one LUT
            // per output, each receiving the changed input and
            // ticking when its output moves. A wide, shallow
            // component (many outputs, little interior) therefore
            // stays unfolded, while a decoder (deep interior,
            // many outputs) still passes.
            {
                let old_cost = component.len() as u64 * 20;
                let new_cost =
                    outputs.len() as u64 * (27 + inputs.len().saturating_sub(1) as u64 * 5);
                if !limits.profitable(old_cost, new_cost) {
                    continue;
                }
            }
            let binary = inputs.iter().all(|idx| {
                graph[*idx]
                    .ty
                    .is_binary_output(graph[*idx].state.output_strength)
            });
            let mut attempts: Vec<(Option<Vec<(NodeIdx, TypedInput)>>, bool)> = Vec::new();
            if inputs.len() <= 2 {
                attempts.push((None, false));
            } else if inputs.len() <= limits.max_inputs
                && (1usize << inputs.len()) <= limits.max_entries
                && (binary || (bold && inputs.len() <= 4))
            {
                attempts.push((
                    Some(
                        inputs
                            .iter()
                            .map(|idx| (*idx, TypedInput::bool()))
                            .collect(),
                    ),
                    binary,
                ));
                if bold && !binary && inputs.len() == 3 && 4096 <= limits.max_entries {
                    attempts.push((
                        Some(
                            inputs
                                .iter()
                                .map(|idx| (*idx, TypedInput::analog()))
                                .collect(),
                        ),
                        false,
                    ));
                }
            }
            for (typed, proof) in attempts {
                if try_abstract_cone_ports(
                    graph,
                    inputs.clone(),
                    outputs.clone(),
                    Some(component.clone()),
                    typed,
                    proof,
                    limits,
                    budget,
                ) {
                    folded_this_sweep += 1;
                    break;
                }
            }
        }
        replaced += folded_this_sweep;
        if folded_this_sweep == 0 {
            break;
        }
    }
    replaced
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analog_formula::AnalogFormula;
    use crate::compile_graph::PortAnnotation;
    use crate::signal_type::SignalTypeRegistry;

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

    fn port(name: &str, is_input: bool, ty: &str) -> PortAnnotation {
        let signal_type = if ty == "4NumSys" {
            crate::signal_type::SignalType::parse("4NumSys := [0:3] | [4:7] | [8:11] | [12:15]")
                .unwrap()
        } else {
            SignalTypeRegistry::default().get(ty).unwrap().clone()
        };
        PortAnnotation {
            name: name.to_owned(),
            is_input,
            type_name: ty.to_owned(),
            signal_type,
            verified: None,
        }
    }

    fn comparator(mode: ComparatorMode, output: u8) -> CompileNode {
        node(
            NodeType::Comparator {
                mode,
                far_input: None,
                facing_diode: false,
            },
            NodeState::comparator(output > 0, output),
        )
    }

    /// a - b cone: subtract comparator then compare identity stage,
    /// delay 2, feeding a lamp marked out:y.
    fn sub_cone(a: u8, b: u8) -> (CompileGraph, NodeIdx, NodeIdx, NodeIdx) {
        let mut graph = CompileGraph::default();
        let mut in_a = comparator(ComparatorMode::Compare, a);
        in_a.annotations.port = Some(port("a", true, "Analog"));
        in_a.is_input = true;
        let a_idx = graph.add_node(in_a);
        let mut in_b = comparator(ComparatorMode::Compare, b);
        in_b.annotations.port = Some(port("b", true, "Analog"));
        in_b.is_input = true;
        let b_idx = graph.add_node(in_b);
        let sub = graph.add_node(comparator(ComparatorMode::Subtract, a.saturating_sub(b)));
        let identity = graph.add_node(comparator(ComparatorMode::Compare, a.saturating_sub(b)));
        let mut lamp = node(NodeType::Lamp, NodeState::simple(a > b));
        lamp.annotations.port = Some(port("y", false, "Bool"));
        lamp.is_output = true;
        let lamp_idx = graph.add_node(lamp);
        graph.add_edge(a_idx, sub, CompileLink::default(0));
        graph.add_edge(b_idx, sub, CompileLink::side(0));
        graph.add_edge(sub, identity, CompileLink::default(0));
        graph.add_edge(identity, lamp_idx, CompileLink::default(0));
        (graph, a_idx, b_idx, lamp_idx)
    }

    #[test]
    fn sub_cone_abstracts_to_sampled_formula_lut() {
        let (mut graph, _a, _b, lamp) = sub_cone(9, 5);
        assert!(try_abstract_cone(&mut graph, LutLimits::default()));
        let luts: Vec<_> = graph
            .all_node_weights()
            .filter_map(|node| match &node.ty {
                NodeType::AnalogLut2 {
                    table,
                    delay,
                    sampled,
                    ..
                } => Some((table.clone(), *delay, *sampled)),
                _ => None,
            })
            .collect();
        assert_eq!(luts.len(), 1);
        assert_eq!(luts[0].1, 2);
        assert!(luts[0].2);
        assert_eq!(
            AnalogFormula::fit(&luts[0].0),
            Some(AnalogFormula::SubFloor)
        );
        assert_eq!(
            graph[lamp].annotations.port.as_ref().unwrap().verified,
            Some(true)
        );
        // Interior comparators are gone; ports remain.
        assert_eq!(graph.node_count(), 4);
    }

    /// a + b cone from constants: 15 - ((15 - a) - b), with b
    /// delayed one level so every path is levelized. Constants
    /// (container overrides in a real build) feed the cone but are
    /// not reachable from the input ports.
    #[test]
    fn add_cone_with_constants_abstracts() {
        let (a, b) = (9u8, 5u8);
        let mut graph = CompileGraph::default();
        let mut in_a = comparator(ComparatorMode::Compare, a);
        in_a.annotations.port = Some(port("a", true, "Analog"));
        in_a.is_input = true;
        let a_idx = graph.add_node(in_a);
        let mut in_b = comparator(ComparatorMode::Compare, b);
        in_b.annotations.port = Some(port("b", true, "Analog"));
        in_b.is_input = true;
        let b_idx = graph.add_node(in_b);
        let constant =
            |graph: &mut CompileGraph| graph.add_node(node(NodeType::Constant, NodeState::ss(15)));
        let c1 = constant(&mut graph);
        let c2 = constant(&mut graph);
        let b_id = graph.add_node(comparator(ComparatorMode::Compare, b));
        let l1 = graph.add_node(comparator(ComparatorMode::Subtract, 15 - a));
        let l2 = graph.add_node(comparator(
            ComparatorMode::Subtract,
            (15 - a).saturating_sub(b),
        ));
        let l3 = graph.add_node(comparator(
            ComparatorMode::Subtract,
            15 - (15 - a).saturating_sub(b),
        ));
        let mut lamp = node(NodeType::Lamp, NodeState::simple(true));
        lamp.annotations.port = Some(port("y", false, "Bool"));
        lamp.is_output = true;
        let lamp_idx = graph.add_node(lamp);
        graph.add_edge(b_idx, b_id, CompileLink::default(0));
        graph.add_edge(c1, l1, CompileLink::default(0));
        graph.add_edge(a_idx, l1, CompileLink::side(0));
        graph.add_edge(l1, l2, CompileLink::default(0));
        graph.add_edge(b_id, l2, CompileLink::side(0));
        graph.add_edge(c2, l3, CompileLink::default(0));
        graph.add_edge(l2, l3, CompileLink::side(0));
        graph.add_edge(l3, lamp_idx, CompileLink::default(0));

        assert!(try_abstract_cone(&mut graph, LutLimits::default()));
        let luts: Vec<_> = graph
            .all_node_weights()
            .filter_map(|node| match &node.ty {
                NodeType::AnalogLut2 { table, delay, .. } => Some((table.clone(), *delay)),
                _ => None,
            })
            .collect();
        assert_eq!(luts.len(), 1);
        assert_eq!(luts[0].1, 3);
        assert_eq!(AnalogFormula::fit(&luts[0].0), Some(AnalogFormula::AddCap));
    }

    #[test]
    fn cone_with_inconsistent_initial_state_is_rejected() {
        let (mut graph, _a, _b, _lamp) = sub_cone(9, 5);
        // Corrupt an interior output: transient in flight.
        for idx in graph.node_indices().collect::<Vec<_>>() {
            if graph[idx].annotations.port.is_none()
                && matches!(graph[idx].ty, NodeType::Comparator { .. })
            {
                graph[idx].state.output_strength = 3;
                break;
            }
        }
        assert!(!try_abstract_cone(&mut graph, LutLimits::default()));
    }

    #[test]
    fn cone_with_multi_branch_output_is_rejected() {
        // Two interior branches merging at the lamp expose a
        // transient maximum a single sampled LUT cannot reproduce
        // (found by fuzzing: a momentary zero schedules the lamp's
        // delayed turn-off in the original but not after folding).
        let (mut graph, _a, _b, lamp) = sub_cone(9, 5);
        // The subtract stage (two inputs) feeds a second identity
        // branch at the same level as the existing one.
        let sub = graph
            .node_indices()
            .find(|idx| {
                graph[*idx].annotations.port.is_none()
                    && matches!(graph[*idx].ty, NodeType::Comparator { .. })
                    && graph.neighbors(*idx, Direction::Incoming).count() == 2
            })
            .unwrap();
        let extra = graph.add_node(comparator(ComparatorMode::Compare, 4));
        graph.add_edge(sub, extra, CompileLink::default(0));
        graph.add_edge(extra, lamp, CompileLink::default(0));
        assert!(!try_abstract_cone(&mut graph, LutLimits::default()));
    }

    #[test]
    fn cone_with_external_tap_is_rejected() {
        let (mut graph, _a, _b, _lamp) = sub_cone(9, 5);
        let extra = graph.add_node(node(NodeType::Lamp, NodeState::simple(false)));
        let interior = graph
            .node_indices()
            .find(|idx| {
                graph[*idx].annotations.port.is_none()
                    && matches!(graph[*idx].ty, NodeType::Comparator { .. })
            })
            .unwrap();
        graph.add_edge(interior, extra, CompileLink::default(0));
        assert!(!try_abstract_cone(&mut graph, LutLimits::default()));
    }

    /// Unmarked a-b chain of 4 comparators between two levers and a
    /// lamp: automatic detection folds it without any signs.
    #[test]
    fn auto_cone_folds_unmarked_chain() {
        let mut graph = CompileGraph::default();
        let mut lever_a = node(NodeType::Lever, NodeState::simple(true));
        lever_a.is_input = true;
        let a = graph.add_node(lever_a);
        let mut lever_b = node(NodeType::Lever, NodeState::simple(false));
        lever_b.is_input = true;
        let b = graph.add_node(lever_b);
        let sub = graph.add_node(comparator(ComparatorMode::Subtract, 15));
        graph.add_edge(a, sub, CompileLink::default(0));
        graph.add_edge(b, sub, CompileLink::side(0));
        let mut prev = sub;
        for _ in 0..3 {
            let identity = graph.add_node(comparator(ComparatorMode::Compare, 15));
            graph.add_edge(prev, identity, CompileLink::default(0));
            prev = identity;
        }
        let mut lamp = node(NodeType::Lamp, NodeState::simple(true));
        lamp.is_output = true;
        let lamp = graph.add_node(lamp);
        graph.add_edge(prev, lamp, CompileLink::default(0));

        assert_eq!(try_abstract_auto_cones(&mut graph, LutLimits::default()), 1);
        let luts: Vec<_> = graph
            .all_node_weights()
            .filter_map(|node| match &node.ty {
                NodeType::AnalogLut2 { table, delay, .. } => Some((table.clone(), *delay)),
                _ => None,
            })
            .collect();
        assert_eq!(luts.len(), 1);
        assert_eq!(luts[0].1, 4);
        assert_eq!(
            AnalogFormula::fit(&luts[0].0),
            Some(AnalogFormula::SubFloor)
        );
        assert_eq!(graph.node_count(), 4);
    }

    #[test]
    fn auto_cone_leaves_small_and_feedback_components_alone() {
        // Two comparators: below the size threshold.
        let mut graph = CompileGraph::default();
        let mut lever = node(NodeType::Lever, NodeState::simple(true));
        lever.is_input = true;
        let a = graph.add_node(lever);
        let c1 = graph.add_node(comparator(ComparatorMode::Compare, 15));
        let c2 = graph.add_node(comparator(ComparatorMode::Compare, 15));
        let mut lamp = node(NodeType::Lamp, NodeState::simple(true));
        lamp.is_output = true;
        let lamp = graph.add_node(lamp);
        graph.add_edge(a, c1, CompileLink::default(0));
        graph.add_edge(c1, c2, CompileLink::default(0));
        graph.add_edge(c2, lamp, CompileLink::default(0));
        assert_eq!(try_abstract_auto_cones(&mut graph, LutLimits::default()), 0);

        // A segment of a feedback ring (tap makes one element a
        // separator): folding it broke comparator-ring fuzzing, so
        // automatic detection refuses feedback components.
        let mut graph = CompileGraph::default();
        let ring: Vec<NodeIdx> = (0..7)
            .map(|_| graph.add_node(comparator(ComparatorMode::Compare, 11)))
            .collect();
        for i in 0..7 {
            graph.add_edge(ring[i], ring[(i + 1) % 7], CompileLink::default(0));
        }
        let mut lamp = node(NodeType::Lamp, NodeState::simple(true));
        lamp.is_output = true;
        let lamp = graph.add_node(lamp);
        graph.add_edge(ring[6], lamp, CompileLink::default(0));
        assert_eq!(try_abstract_auto_cones(&mut graph, LutLimits::default()), 0);
    }

    /// Four lever inputs through identity + pairwise-max levels:
    /// automatic detection folds it into a 16-entry Bool TypedLut
    /// (OR).
    fn bool_or_graph(marked: bool, analog_sources: bool) -> CompileGraph {
        let mut graph = CompileGraph::default();
        let mut prev = Vec::new();
        for i in 0..4 {
            let on = i == 0;
            let mut source = if analog_sources {
                comparator(ComparatorMode::Compare, if on { 15 } else { 0 })
            } else {
                node(NodeType::Lever, NodeState::simple(on))
            };
            source.is_input = true;
            if marked {
                source.annotations.port = Some(port(&format!("in{i}"), true, "Bool"));
            }
            let source = graph.add_node(source);
            let output = if on { 15 } else { 0 };
            let identity = graph.add_node(comparator(ComparatorMode::Compare, output));
            graph.add_edge(source, identity, CompileLink::default(0));
            prev.push((identity, output));
        }
        while prev.len() > 1 {
            let mut next = Vec::new();
            for pair in prev.chunks(2) {
                let output = pair[0].1.max(pair[1].1);
                let merge = graph.add_node(comparator(ComparatorMode::Compare, output));
                graph.add_edge(pair[0].0, merge, CompileLink::default(0));
                graph.add_edge(pair[1].0, merge, CompileLink::default(0));
                next.push((merge, output));
            }
            prev = next;
        }
        let (last, last_out) = prev[0];
        let identity = graph.add_node(comparator(ComparatorMode::Compare, last_out));
        graph.add_edge(last, identity, CompileLink::default(0));
        let mut lamp = node(NodeType::Lamp, NodeState::simple(last_out > 0));
        lamp.is_output = true;
        if marked {
            lamp.annotations.port = Some(port("y", false, "Bool"));
        }
        let lamp = graph.add_node(lamp);
        graph.add_edge(identity, lamp, CompileLink::default(0));
        graph
    }

    #[test]
    fn bool_cone_folds_automatically_and_marked() {
        for marked in [false, true] {
            let mut graph = bool_or_graph(marked, false);
            if marked {
                assert!(try_abstract_cone(&mut graph, LutLimits::default()));
            } else {
                assert_eq!(try_abstract_auto_cones(&mut graph, LutLimits::default()), 1);
            }
            let luts: Vec<_> = graph
                .all_node_weights()
                .filter_map(|node| match &node.ty {
                    NodeType::TypedLut {
                        table,
                        inputs,
                        delay,
                        ..
                    } => Some((table.clone(), inputs.len(), *delay)),
                    _ => None,
                })
                .collect();
            assert_eq!(luts.len(), 1, "marked={marked}");
            assert_eq!(luts[0].1, 4);
            assert_eq!(luts[0].2, 4);
            assert_eq!(luts[0].0.len(), 16);
            for mask in 0..16usize {
                let expected = if mask != 0 { 15 } else { 0 };
                assert_eq!(luts[0].0[mask], expected, "mask {mask}");
            }
        }
        // Marked Bool annotation on analog sources: the OR cone
        // distinguishes strengths inside the Bool group (1 vs 15),
        // so full-enumeration invariance verification rejects it.
        let mut graph = bool_or_graph(true, true);
        assert!(!try_abstract_cone(&mut graph, LutLimits::default()));
    }

    #[test]
    fn typed_4numsys_cone_folds_with_invariance_verification() {
        // f(a,b,c) = 11 unless every input is in the top 4NumSys
        // group [12:15]: level 1 is `11 compare side=input`
        // (11 if input <= 11 else 0), then pairwise max. The
        // function depends only on the group tuple, which full
        // analog enumeration (16^3) verifies.
        let mut graph = CompileGraph::default();
        let mut prev = Vec::new();
        for (i, value) in [13u8, 5, 0].into_iter().enumerate() {
            let mut source = comparator(ComparatorMode::Compare, value);
            source.is_input = true;
            source.annotations.port = Some(port(&format!("in{i}"), true, "4NumSys"));
            let source = graph.add_node(source);
            let constant = graph.add_node(node(NodeType::Constant, NodeState::ss(11)));
            let output = if value <= 11 { 11 } else { 0 };
            let stage = graph.add_node(comparator(ComparatorMode::Compare, output));
            graph.add_edge(constant, stage, CompileLink::default(0));
            graph.add_edge(source, stage, CompileLink::side(0));
            prev.push((stage, output));
        }
        // Merge levels: max of first two, delay the third.
        let merge = graph.add_node(comparator(ComparatorMode::Compare, 11));
        graph.add_edge(prev[0].0, merge, CompileLink::default(0));
        graph.add_edge(prev[1].0, merge, CompileLink::default(0));
        let delay = graph.add_node(comparator(ComparatorMode::Compare, prev[2].1));
        graph.add_edge(prev[2].0, delay, CompileLink::default(0));
        let last = graph.add_node(comparator(ComparatorMode::Compare, 11));
        graph.add_edge(merge, last, CompileLink::default(0));
        graph.add_edge(delay, last, CompileLink::default(0));
        let mut lamp = node(NodeType::Lamp, NodeState::simple(true));
        lamp.is_output = true;
        lamp.annotations.port = Some(port("y", false, "Bool"));
        let lamp = graph.add_node(lamp);
        graph.add_edge(last, lamp, CompileLink::default(0));

        assert!(try_abstract_cone(&mut graph, LutLimits::default()));
        let luts: Vec<_> = graph
            .all_node_weights()
            .filter_map(|node| match &node.ty {
                NodeType::TypedLut { table, inputs, .. } => Some((table.clone(), inputs.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(luts.len(), 1);
        assert_eq!(luts[0].0.len(), 64); // 4^3 entries
        assert!(luts[0].1.iter().all(|input| input.groups == 4));
        // Only the all-top-group entry (3,3,3) is 0.
        for (index, value) in luts[0].0.iter().enumerate() {
            assert_eq!(*value, if index == 63 { 0 } else { 11 }, "index {index}");
        }
    }

    #[test]
    fn lut_limits_change_what_folds() {
        // Bool OR cone (4 inputs, 16 entries): folds by default,
        // rejected when max_inputs or max_entries is lowered, and
        // when the auto-cone minimum size is raised above the
        // interior. Equivalence is preserved either way; only the
        // folded range changes.
        let mut graph = bool_or_graph(false, false);
        assert_eq!(
            try_abstract_auto_cones(
                &mut graph,
                LutLimits {
                    max_inputs: 3,
                    ..Default::default()
                }
            ),
            0
        );
        // max_entries below 16 is clamped to 16 (the 1-input layer
        // LUT size), so the 16-entry Bool cone still folds.
        let mut graph = bool_or_graph(false, false);
        assert_eq!(
            try_abstract_auto_cones(
                &mut graph,
                LutLimits {
                    max_entries: 8,
                    ..Default::default()
                }
            ),
            1
        );
        let mut graph = bool_or_graph(false, false);
        assert_eq!(
            try_abstract_auto_cones(
                &mut graph,
                LutLimits {
                    auto_cone_min_nodes: 64,
                    ..Default::default()
                }
            ),
            0
        );
        // Raising limits folds it again.
        let mut graph = bool_or_graph(false, false);
        assert_eq!(
            try_abstract_auto_cones(
                &mut graph,
                LutLimits {
                    max_entries: 4096,
                    max_inputs: 8,
                    ..Default::default()
                }
            ),
            1
        );
        // Analog 2-input cone (256 entries) is rejected when the
        // entry cap is lowered below 256.
        let (mut graph, _a, _b, _lamp) = sub_cone(9, 5);
        assert!(!try_abstract_cone(
            &mut graph,
            LutLimits {
                max_entries: 64,
                ..Default::default()
            }
        ));
    }
    #[test]
    fn auto_cone_bold_phase_folds_shared_operand() {
        // One shared a-b stage feeding two identity chains to two
        // lamps. The conservative phase treats the fanout stage as
        // a separator and cannot fold the chains alone (too
        // small); the bold phase merges the consumers into one
        // component and folds it after enumeration.
        let mut graph = CompileGraph::default();
        let mut lever_a = node(NodeType::Lever, NodeState::simple(true));
        lever_a.is_input = true;
        let a = graph.add_node(lever_a);
        let mut lever_b = node(NodeType::Lever, NodeState::simple(false));
        lever_b.is_input = true;
        let b = graph.add_node(lever_b);
        let shared = graph.add_node(comparator(ComparatorMode::Subtract, 15));
        graph.add_edge(a, shared, CompileLink::default(0));
        graph.add_edge(b, shared, CompileLink::side(0));
        for _ in 0..2 {
            let mut prev = shared;
            for _ in 0..2 {
                let identity = graph.add_node(comparator(ComparatorMode::Compare, 15));
                graph.add_edge(prev, identity, CompileLink::default(0));
                prev = identity;
            }
            let mut lamp = node(NodeType::Lamp, NodeState::simple(true));
            lamp.is_output = true;
            let lamp = graph.add_node(lamp);
            graph.add_edge(prev, lamp, CompileLink::default(0));
        }
        assert_eq!(try_abstract_auto_cones(&mut graph, LutLimits::default()), 1);
        let luts = graph
            .all_node_weights()
            .filter(|node| matches!(node.ty, NodeType::AnalogLut2 { .. }))
            .count();
        assert_eq!(luts, 2);
    }

    #[test]
    fn auto_cone_bold_bool_guess_is_verified_by_enumeration() {
        // Analog sources feeding an OR cone: the Bool guess is
        // wrong (OR distinguishes 1 from 15), full enumeration
        // refutes it, and nothing folds at the default entry cap.
        let mut graph = bool_or_graph(false, true);
        assert_eq!(try_abstract_auto_cones(&mut graph, LutLimits::default()), 0);
    }
}
