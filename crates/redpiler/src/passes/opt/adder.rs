//! # [`AdderAbstract`]
//!
//! Folds a marker-delimited adder/subtractor into formula nodes
//! (one `NodeType::Adder` per output bit, no table). The boundary
//! is named by port markers following a naming convention on top
//! of the existing `in:<name>:<type>` / `out:<name>:<type>`
//! infrastructure (no format change, fully backward compatible):
//!
//! - inputs `in:<group>_a<i>:Bool`, `in:<group>_b<i>:Bool` for
//!   bit `i` (LSB first) and `in:<group>_cin:Bool`;
//! - outputs `out:<group>_sum<i>:Bool` and `out:<group>_cout:Bool`.
//!
//! The interior must be an acyclic binary circuit (comparators,
//! torches, repeaters, wires, 0/15 constants; every link weight
//! 0, no locking/side inputs to repeaters or torches, no taps to
//! the outside, no feedback from outputs to inputs) fed by
//! provably-binary input ports. The whole input space
//! (`2^(2*width+1)` combinations, capped by the server-configured
//! `adder_max_combinations`) is enumerated bit-parallel and must
//! match `A + B + cin`, `A - B - cin` (borrow out), or
//! `A + !B + cin` (carry out) exactly, including the current
//! settled state. Anything else is left unfolded.
//!
//! Guarantee range: this is a settled-state abstraction, unlike
//! the exact-transient cone/loop folds. Each output node delays
//! every input by its longest path to that output (per-input
//! arrival delay plus a history buffer in the backend), so once
//! the inputs have been stable for the maximum delay the output
//! equals the formula — exactly what the original circuit
//! delivers then. Intermediate glitches are not reproduced: a
//! carry-cancel adder's carry delay is data-dependent, and the
//! replacement deliberately delivers the settled value at the
//! worst-case delay instead of mimicking the glitch train.
//! Circuits that observe adder outputs mid-settling (sampling a
//! glitch) must not be marked.

use crate::compile_graph::{
    AdderMode, Annotations, CompileGraph, CompileLink, CompileNode, Direction, LinkType, NodeIdx,
    NodeState, NodeType,
};
use crate::passes::{AnalysisInfos, Pass};
use crate::{CompilerInput, CompilerOptions, LutLimits};
use mchprs_blocks::blocks::ComparatorMode;
use mchprs_world::World;
use rustc_hash::{FxHashMap, FxHashSet};
use tracing::trace;

pub struct AdderAbstract;

impl<W: World> Pass<W> for AdderAbstract {
    fn run_pass(
        &self,
        graph: &mut CompileGraph,
        options: &CompilerOptions,
        _: &CompilerInput<'_, W>,
        _: &mut AnalysisInfos,
    ) {
        let limits = options.lut_limits.sanitized();
        let folded = try_abstract_adders(graph, limits);
        if folded > 0 {
            trace!("AdderAbstract folded {folded} adder(s)");
        }
    }

    fn status_message(&self) -> &'static str {
        "Abstracting marker-delimited adders"
    }

    fn driver_key(&self) -> &'static str {
        "adder-abstract"
    }
}

#[derive(Default)]
struct Group {
    a: FxHashMap<usize, NodeIdx>,
    b: FxHashMap<usize, NodeIdx>,
    sum: FxHashMap<usize, NodeIdx>,
    cin: Option<NodeIdx>,
    cout: Option<NodeIdx>,
}

/// Split `<group>_<suffix>` where suffix is `a<i>`, `b<i>`,
/// `sum<i>`, `cin`, or `cout`.
fn parse_port_name(name: &str) -> Option<(&str, &str, Option<usize>)> {
    let (group, suffix) = name.rsplit_once('_')?;
    if group.is_empty() {
        return None;
    }
    if suffix == "cin" || suffix == "cout" {
        return Some((group, suffix, None));
    }
    for kind in ["sum", "a", "b"] {
        if let Some(digits) = suffix.strip_prefix(kind)
            && !digits.is_empty()
            && digits.bytes().all(|byte| byte.is_ascii_digit())
        {
            return Some((group, kind, digits.parse().ok()));
        }
    }
    None
}

pub fn try_abstract_adders(graph: &mut CompileGraph, limits: LutLimits) -> usize {
    let limits = limits.sanitized();
    let mut groups: FxHashMap<String, Group> = FxHashMap::default();
    for idx in graph.node_indices() {
        let Some(port) = &graph[idx].annotations.port else {
            continue;
        };
        let Some((group, kind, bit)) = parse_port_name(&port.name) else {
            continue;
        };
        let entry = groups.entry(group.to_string()).or_default();
        match (port.is_input, kind, bit) {
            (true, "a", Some(bit)) => {
                entry.a.insert(bit, idx);
            }
            (true, "b", Some(bit)) => {
                entry.b.insert(bit, idx);
            }
            (true, "cin", None) => entry.cin = Some(idx),
            (false, "sum", Some(bit)) => {
                entry.sum.insert(bit, idx);
            }
            (false, "cout", None) => entry.cout = Some(idx),
            _ => {}
        }
    }
    // Deterministic order by group name.
    let mut names: Vec<String> = groups.keys().cloned().collect();
    names.sort();
    let mut folded = 0;
    for name in names {
        let group = groups.remove(&name).unwrap();
        if try_abstract_adder(graph, &group, limits) {
            folded += 1;
        }
    }
    folded
}

fn node_delay(ty: &NodeType) -> Option<u16> {
    match ty {
        NodeType::Comparator {
            facing_diode: false,
            far_input: None,
            ..
        } => Some(1),
        NodeType::Torch => Some(1),
        NodeType::Repeater {
            delay,
            facing_diode: false,
        } => Some(*delay as u16),
        NodeType::Wire => Some(0),
        NodeType::Constant => Some(0),
        _ => None,
    }
}

fn try_abstract_adder(graph: &mut CompileGraph, group: &Group, limits: LutLimits) -> bool {
    let width = group
        .a
        .keys()
        .chain(group.b.keys())
        .chain(group.sum.keys())
        .max()
        .map(|bit| bit + 1)
        .unwrap_or(0);
    if width == 0 || width > 16 {
        return false;
    }
    let combos = 1usize
        .checked_shl(2 * width as u32 + 1)
        .unwrap_or(usize::MAX);
    if combos > limits.adder_max_combinations {
        return false;
    }
    let (Some(cin), Some(cout)) = (group.cin, group.cout) else {
        return false;
    };
    let mut inputs: Vec<NodeIdx> = Vec::with_capacity(2 * width + 1);
    for bit in 0..width {
        let Some(&idx) = group.a.get(&bit) else {
            return false;
        };
        inputs.push(idx);
    }
    for bit in 0..width {
        let Some(&idx) = group.b.get(&bit) else {
            return false;
        };
        inputs.push(idx);
    }
    inputs.push(cin);
    let mut outputs: Vec<NodeIdx> = Vec::with_capacity(width + 1);
    for bit in 0..width {
        let Some(&idx) = group.sum.get(&bit) else {
            return false;
        };
        outputs.push(idx);
    }
    outputs.push(cout);

    let input_set: FxHashSet<NodeIdx> = inputs.iter().copied().collect();
    let output_set: FxHashSet<NodeIdx> = outputs.iter().copied().collect();
    if !input_set.is_disjoint(&output_set)
        || input_set.len() != inputs.len()
        || output_set.len() != outputs.len()
    {
        return false;
    }
    // Inputs must be provably binary: the formula has no analog
    // meaning for intermediate strengths.
    if inputs.iter().any(|idx| {
        !graph[*idx]
            .ty
            .is_binary_output(graph[*idx].state.output_strength)
    }) {
        return false;
    }

    // Interior: forward-reachable from inputs, backward-reachable
    // to outputs, excluding the ports.
    let mut forward: FxHashSet<NodeIdx> = FxHashSet::default();
    let mut stack: Vec<NodeIdx> = inputs.clone();
    while let Some(idx) = stack.pop() {
        for next in graph.neighbors(idx, Direction::Outgoing) {
            if !input_set.contains(&next) && forward.insert(next) {
                stack.push(next);
            }
        }
    }
    // No feedback: an output reaching an input would make the
    // settled guarantee meaningless (checked below once the
    // interior is known).
    let mut backward: FxHashSet<NodeIdx> = FxHashSet::default();
    let mut stack: Vec<NodeIdx> = outputs.clone();
    while let Some(idx) = stack.pop() {
        for prev in graph.neighbors(idx, Direction::Incoming) {
            if !output_set.contains(&prev) && backward.insert(prev) {
                stack.push(prev);
            }
        }
    }
    {
        // Forward from the outputs: reaching an input or a node
        // that feeds an output is a feedback loop through the
        // adder boundary.
        let mut seen: FxHashSet<NodeIdx> = FxHashSet::default();
        let mut stack: Vec<NodeIdx> = outputs.clone();
        while let Some(idx) = stack.pop() {
            for next in graph.neighbors(idx, Direction::Outgoing) {
                if input_set.contains(&next) {
                    return false;
                }
                if seen.insert(next) {
                    stack.push(next);
                }
            }
        }
        if seen
            .iter()
            .any(|idx| backward.contains(idx) && !output_set.contains(idx))
        {
            return false;
        }
    }
    let interior: FxHashSet<NodeIdx> = forward
        .intersection(&backward)
        .copied()
        .filter(|idx| !input_set.contains(idx) && !output_set.contains(idx))
        .collect();
    if interior.is_empty() {
        return false;
    }

    // Validate interior nodes and boundary edges.
    for &idx in &interior {
        let node = &graph[idx];
        if node.is_input
            || node.is_output
            || node.state.pending_tick
            || node.annotations.port.is_some()
            || node_delay(&node.ty).is_none()
        {
            return false;
        }
        if node.ty == NodeType::Constant
            && node.state.output_strength != 0
            && node.state.output_strength != 15
        {
            return false;
        }
        for edge in graph.edges(idx, Direction::Incoming) {
            let source = edge.source();
            if edge.weight().ss != 0 || edge.weight().slot.is_some() {
                return false;
            }
            // Locking (repeater side) and torch side links are
            // not a pure function of the inputs.
            if edge.weight().ty == LinkType::Side
                && matches!(node.ty, NodeType::Repeater { .. } | NodeType::Torch)
            {
                return false;
            }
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
                return false; // tap to the outside
            }
        }
    }
    // Output boundary: cone contribution comes only from the
    // interior (a direct input-to-output edge has no delay to
    // absorb); external contributions merging at the sink stay.
    for &out in &outputs {
        let mut cone_edges = 0;
        for edge in graph.edges(out, Direction::Incoming) {
            let source = edge.source();
            if interior.contains(&source) {
                if edge.weight().ss != 0 || edge.weight().slot.is_some() {
                    return false;
                }
                cone_edges += 1;
            } else if input_set.contains(&source) {
                return false;
            }
        }
        if cone_edges == 0 {
            return false;
        }
    }

    // Topological order of the interior (cycle = reject), with
    // per-input longest-path delays.
    let slots = inputs.len();
    let mut order: Vec<NodeIdx> = Vec::with_capacity(interior.len());
    let mut dist: FxHashMap<NodeIdx, Vec<i32>> = FxHashMap::default();
    let mut remaining: FxHashSet<NodeIdx> = interior.clone();
    while !remaining.is_empty() {
        let mut progressed = false;
        let ready: Vec<NodeIdx> = remaining
            .iter()
            .copied()
            .filter(|idx| {
                graph.edges(*idx, Direction::Incoming).all(|edge| {
                    let source = edge.source();
                    !interior.contains(&source) || dist.contains_key(&source)
                })
            })
            .collect();
        for idx in ready {
            remaining.remove(&idx);
            progressed = true;
            let delay = node_delay(&graph[idx].ty).unwrap() as i32;
            let mut node_dist = vec![-1i32; slots];
            for edge in graph.edges(idx, Direction::Incoming) {
                let source = edge.source();
                if let Some(slot) = inputs.iter().position(|input| *input == source) {
                    node_dist[slot] = node_dist[slot].max(delay);
                } else if let Some(pred_dist) = dist.get(&source) {
                    for slot in 0..slots {
                        if pred_dist[slot] >= 0 {
                            node_dist[slot] = node_dist[slot].max(pred_dist[slot] + delay);
                        }
                    }
                }
            }
            dist.insert(idx, node_dist);
            order.push(idx);
        }
        if !progressed {
            return false;
        }
    }
    // Per-output per-input delays (at least 1: the backend
    // delivers on a tick).
    let output_delays: Vec<Vec<u8>> = outputs
        .iter()
        .map(|out| {
            let mut delays = vec![1u8; slots];
            for edge in graph.edges(*out, Direction::Incoming) {
                if let Some(pred_dist) = dist.get(&edge.source()) {
                    for slot in 0..slots {
                        if pred_dist[slot] > 0 {
                            delays[slot] = delays[slot].max(pred_dist[slot].min(255) as u8);
                        }
                    }
                }
            }
            delays
        })
        .collect();

    // Bit-parallel full enumeration: 64 input combinations at
    // once, one mask per node. Binary strengths make comparator
    // compare the identity on the default mask and subtract
    // `default & !side`.
    let position: FxHashMap<NodeIdx, usize> = order
        .iter()
        .enumerate()
        .map(|(pos, idx)| (*idx, pos))
        .collect();
    struct Step {
        kind: StepKind,
        default_preds: Vec<Pred>,
        side_preds: Vec<Pred>,
    }
    #[derive(Clone, Copy)]
    enum Pred {
        Slot(usize),
        Node(usize),
    }
    enum StepKind {
        Comparator(ComparatorMode),
        Torch,
        Identity, // repeater / wire
        Constant(bool),
    }
    let mut steps: Vec<Step> = Vec::with_capacity(order.len());
    for &idx in &order {
        let kind = match &graph[idx].ty {
            NodeType::Comparator { mode, .. } => StepKind::Comparator(*mode),
            NodeType::Torch => StepKind::Torch,
            NodeType::Constant => StepKind::Constant(graph[idx].state.output_strength > 0),
            _ => StepKind::Identity,
        };
        let mut default_preds = Vec::new();
        let mut side_preds = Vec::new();
        if !matches!(kind, StepKind::Constant(_)) {
            for edge in graph.edges(idx, Direction::Incoming) {
                let source = edge.source();
                let pred = if let Some(slot) = inputs.iter().position(|input| *input == source) {
                    Pred::Slot(slot)
                } else if let Some(&pos) = position.get(&source) {
                    Pred::Node(pos)
                } else if graph[source].ty == NodeType::Constant {
                    // Constant outside the interior: encode as a
                    // slot-like fixed mask via a dedicated step
                    // is overkill; fold it into the pred list as
                    // Node(usize::MAX) handled below.
                    Pred::Node(usize::MAX)
                } else {
                    return false;
                };
                match edge.weight().ty {
                    LinkType::Default => default_preds.push(pred),
                    LinkType::Side => side_preds.push(pred),
                }
            }
        }
        steps.push(Step {
            kind,
            default_preds,
            side_preds,
        });
    }
    // Constant predecessors outside the interior contribute a
    // fixed mask; record which steps have one per link type.
    let mut const_default = vec![false; order.len()];
    let mut const_side = vec![false; order.len()];
    for (pos, &idx) in order.iter().enumerate() {
        for edge in graph.edges(idx, Direction::Incoming) {
            let source = edge.source();
            if graph[source].ty == NodeType::Constant
                && !interior.contains(&source)
                && graph[source].state.output_strength > 0
            {
                match edge.weight().ty {
                    LinkType::Default => const_default[pos] = true,
                    LinkType::Side => const_side[pos] = true,
                }
            }
        }
    }
    let output_preds: Vec<Vec<usize>> = outputs
        .iter()
        .map(|out| {
            graph
                .edges(*out, Direction::Incoming)
                .filter_map(|edge| position.get(&edge.source()).copied())
                .collect()
        })
        .collect();

    let evaluate_block = |block: usize, masks: &mut Vec<u64>| -> Vec<u64> {
        // Slot masks: combination index bit `slot`.
        let slot_mask = |slot: usize| -> u64 {
            let mut mask = 0u64;
            for lane in 0..64 {
                let combo = block * 64 + lane;
                if combo < combos && combo >> slot & 1 == 1 {
                    mask |= 1 << lane;
                }
            }
            mask
        };
        let slot_masks: Vec<u64> = (0..slots).map(slot_mask).collect();
        masks.clear();
        masks.resize(order.len(), 0);
        for (pos, step) in steps.iter().enumerate() {
            let mut default_mask = if const_default[pos] { u64::MAX } else { 0 };
            let mut side_mask = if const_side[pos] { u64::MAX } else { 0 };
            for pred in &step.default_preds {
                default_mask |= match pred {
                    Pred::Slot(slot) => slot_masks[*slot],
                    Pred::Node(node_pos) if *node_pos == usize::MAX => 0,
                    Pred::Node(node_pos) => masks[*node_pos],
                };
            }
            for pred in &step.side_preds {
                side_mask |= match pred {
                    Pred::Slot(slot) => slot_masks[*slot],
                    Pred::Node(node_pos) if *node_pos == usize::MAX => 0,
                    Pred::Node(node_pos) => masks[*node_pos],
                };
            }
            masks[pos] = match step.kind {
                StepKind::Comparator(ComparatorMode::Compare) => default_mask,
                StepKind::Comparator(ComparatorMode::Subtract) => default_mask & !side_mask,
                StepKind::Torch => !default_mask,
                StepKind::Identity => default_mask,
                StepKind::Constant(value) => {
                    if value {
                        u64::MAX
                    } else {
                        0
                    }
                }
            };
        }
        output_preds
            .iter()
            .map(|preds| preds.iter().fold(0u64, |acc, pos| acc | masks[*pos]))
            .collect()
    };

    // Find the arithmetic mode matching every combination.
    let mut mode_found: Option<AdderMode> = None;
    for mode in [AdderMode::Add, AdderMode::SubBorrow, AdderMode::SubCarry] {
        let mut ok = true;
        let mut masks: Vec<u64> = Vec::new();
        for block in 0..combos.div_ceil(64) {
            let actual = evaluate_block(block, &mut masks);
            let mut expected = vec![0u64; outputs.len()];
            for lane in 0..64 {
                let combo = block * 64 + lane;
                if combo >= combos {
                    break;
                }
                let mask = (1u32 << width) - 1;
                let a = combo as u32 & mask;
                let b = (combo >> width) as u32 & mask;
                let cin_bit = combo >> (2 * width) & 1 == 1;
                let (sum, carry) = mode.evaluate(width as u8, a, b, cin_bit);
                for (bit, entry) in expected.iter_mut().enumerate() {
                    let value = if bit < width {
                        sum >> bit & 1 == 1
                    } else {
                        carry
                    };
                    if value {
                        *entry |= 1 << lane;
                    }
                }
            }
            // Lanes beyond `combos` in the last block are
            // don't-care (torch NOT fills them).
            let valid = if block * 64 + 64 <= combos {
                u64::MAX
            } else {
                (1u64 << (combos - block * 64)) - 1
            };
            if actual
                .iter()
                .zip(expected.iter())
                .any(|(actual, expected)| actual & valid != *expected & valid)
            {
                ok = false;
                break;
            }
        }
        if ok {
            mode_found = Some(mode);
            break;
        }
    }
    let Some(mode) = mode_found else {
        return false;
    };

    // Current settled state must match the formula at the current
    // inputs (no transient in flight).
    let current_bits: Vec<bool> = inputs
        .iter()
        .map(|idx| graph[*idx].state.output_strength > 0)
        .collect();
    let mask = (1u32 << width) - 1;
    let a: u32 = (0..width)
        .filter(|bit| current_bits[*bit])
        .fold(0, |acc, bit| acc | 1 << bit);
    let b: u32 = (0..width)
        .filter(|bit| current_bits[width + bit])
        .fold(0, |acc, bit| acc | 1 << bit);
    let (sum, carry) = mode.evaluate(width as u8, a & mask, b & mask, current_bits[2 * width]);
    let group_id = outputs[0].index() as u32;
    for (bit, out) in outputs.iter().enumerate() {
        let expected = if bit < width {
            sum >> bit & 1 == 1
        } else {
            carry
        };
        let delivered = graph
            .edges(*out, Direction::Incoming)
            .filter(|edge| interior.contains(&edge.source()))
            .map(|edge| graph[edge.source()].state.output_strength)
            .max()
            .unwrap_or(0)
            > 0;
        if delivered != expected {
            return false;
        }
    }

    // Replace: one Adder node per output, typed slot links from
    // every input, then remove the interior.
    for (bit, out) in outputs.iter().enumerate() {
        let expected = if bit < width {
            sum >> bit & 1 == 1
        } else {
            carry
        };
        let adder = graph.add_node(CompileNode {
            ty: NodeType::Adder {
                width: width as u8,
                mode,
                output_bit: bit as u8,
                group: group_id,
                input_delays: output_delays[bit].clone().into_boxed_slice(),
            },
            block: Default::default(),
            name: None,
            state: NodeState::comparator(expected, if expected { 15 } else { 0 }),
            is_input: false,
            is_output: false,
            annotations: Annotations::default(),
        });
        if bit == 0 {
            for (slot, input) in inputs.iter().enumerate() {
                graph.add_edge(*input, adder, CompileLink::typed_input(slot as u8));
            }
        }
        graph.add_edge(adder, *out, CompileLink::default(0));
        if let Some(port) = &mut graph[*out].annotations.port {
            port.verified = Some(true);
        }
    }
    for idx in interior {
        graph.remove_node(idx);
    }
    true
}
