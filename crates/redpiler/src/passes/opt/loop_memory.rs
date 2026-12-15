//! # [`LoopMemory`]
//!
//! This pass abstracts a ring of delay-1 repeaters or comparators (a
//! loop memory) into lazy ports sharing one slot tape. The slot
//! pattern rotates by one position per redstone tick, so simulating
//! every element every tick is wasted work: each tap on the ring
//! becomes a [`NodeType::LoopMemory`] read port that computes its
//! output from the tick generation and only wakes at run boundaries
//! of the pattern.
//!
//! Repeater rings may have external write inputs: a ring repeater fed
//! by outside sources in addition to its predecessor becomes a write
//! port. A write noticed during a tick interval takes effect next
//! tick on the tape cell arriving at that position, merging by
//! maximum (an external input can power the ring repeater, not
//! depower it); a held input writes every tick. A pulse that falls
//! before the effective tick while the repeater is powered is
//! retracted, matching the pending-depower sample.
//!
//! Mixed repeater/torch rings with an odd number of torches invert
//! once per lap, so the pattern period doubles. They fold by a
//! gauge transform: with `c[i]` the parity of torches in `(0, i]`,
//! the expanded tape `E[k] = slots[k] ^ c[k]`, `E[k+P] = !E[k]`
//! rotates as a plain repeater ring, and a tap at position `i`
//! reads offset `i + P*c[i]`. External inputs to a repeater are
//! Set writes; external inputs to a torch force it off, i.e. Clear
//! writes. Even torch counts do not fold (the gauge needs the
//! per-lap inversion).
//!
//! Comparator rings transform values every lap. When every comparator
//! has the same function `h` (same mode, side strength, far input,
//! and predecessor link decay), a slot value passing one element
//! becomes `h(value)`; with only 16 strengths the backend tabulates
//! powers of `h` and evaluates lazily. Constant side inputs are
//! folded into `h`; external inputs become write ports (analog Or
//! on the default input, Subtract on a subtract comparator's side
//! input). A ring may carry many transitions (mismatches between an
//! element's output and `h(predecessor)`), not just one wavefront:
//! comparators tick sequentially at Normal priority, so a ticking
//! element samples its predecessor's current output, and the
//! synchronous-rotation model is exact for any queue order as long
//! as no two mismatches are adjacent — the predecessor of a ticking
//! element is then not ticking itself, so it still holds its
//! previous-tick output. Non-adjacency is preserved by synchronous
//! rotation for any `h` (adjacent mismatches after a step would
//! imply adjacent mismatches before it), so the invariant holds for
//! every later tick. Adjacent mismatches (a run of length 1) are
//! queue-order dependent — the successor may sample the
//! predecessor's new output and the run collapses — and do not
//! fold.
//!
//! Folding is conservative: elements must not face a diode or be
//! inputs/outputs, pending-tick state must be consistent with the
//! rotation (a repeater that would change needs a pending tick; a
//! spurious pending tick that would power a repeater out of rotation
//! rejects the ring), taps must leave the ring, and folding must
//! strictly reduce the node count.

use crate::compile_graph::{
    Annotations, CompileGraph, CompileLink, CompileNode, Direction, LinkType, LoopWriteMode,
    NodeIdx, NodeState, NodeType,
};
use crate::passes::{AnalysisInfos, Pass};
use crate::{CompilerInput, CompilerOptions, LutLimits};
use mchprs_blocks::blocks::ComparatorMode;
use mchprs_world::World;
use rustc_hash::{FxHashMap, FxHashSet};
use tracing::trace;

pub struct LoopMemory;

impl<W: World> Pass<W> for LoopMemory {
    fn run_pass(
        &self,
        graph: &mut CompileGraph,
        options: &CompilerOptions,
        _: &CompilerInput<'_, W>,
        _: &mut AnalysisInfos,
    ) {
        let limits = options.lut_limits.sanitized();
        let mut total = 0;
        // Rings that fail validation are excluded and the search
        // continues, so one malformed ring does not block others.
        let mut excluded: Vec<Vec<NodeIdx>> = Vec::new();
        while try_fold_ring(graph, &mut excluded, limits)
            || try_fold_comparator_ring(graph, &mut excluded, limits)
        {
            total += 1;
        }
        trace!("LoopMemory folded {} rings", total);
    }

    fn status_message(&self) -> &'static str {
        "Abstracting loop memories"
    }

    fn driver_key(&self) -> &'static str {
        "loop-memory"
    }
}

fn is_ring_repeater(graph: &CompileGraph, idx: NodeIdx) -> bool {
    let node = &graph[idx];
    matches!(
        node.ty,
        NodeType::Repeater {
            delay: 1,
            facing_diode: false
        }
    ) && !node.is_input
        && !node.is_output
        && !node.state.repeater_locked
        && node.state.output_strength == if node.state.powered { 15 } else { 0 }
}

fn is_ring_torch(graph: &CompileGraph, idx: NodeIdx) -> bool {
    let node = &graph[idx];
    node.ty == NodeType::Torch
        && !node.is_input
        && !node.is_output
        && node.state.output_strength == if node.state.powered { 15 } else { 0 }
}

fn is_ring_element(graph: &CompileGraph, idx: NodeIdx) -> bool {
    is_ring_repeater(graph, idx) || is_ring_torch(graph, idx)
}

/// The unique ring successor of a repeater: its only outgoing
/// neighbour that is also a ring repeater candidate. Incoming edges
/// are validated by the caller once the ring is known (one
/// predecessor link plus optional external write links, no side
/// inputs).
fn ring_successor(graph: &CompileGraph, idx: NodeIdx) -> Option<NodeIdx> {
    if !is_ring_element(graph, idx) {
        return None;
    }
    if graph
        .edges(idx, Direction::Incoming)
        .any(|edge| edge.weight().ty != LinkType::Default)
    {
        return None;
    }
    let mut successor = None;
    for edge in graph.edges(idx, Direction::Outgoing) {
        if is_ring_element(graph, edge.target()) {
            if successor.is_some() {
                return None;
            }
            successor = Some(edge.target());
        }
    }
    successor
}

/// Find a cycle in a successor functional graph.
fn find_cycle(
    graph: &CompileGraph,
    successor: impl Fn(&CompileGraph, NodeIdx) -> Option<NodeIdx>,
    excluded: &[Vec<NodeIdx>],
) -> Option<Vec<NodeIdx>> {
    let mut visited: FxHashSet<NodeIdx> = FxHashSet::default();
    for start in graph.node_indices().collect::<Vec<_>>() {
        if visited.contains(&start) || successor(graph, start).is_none() {
            continue;
        }
        let mut path = Vec::new();
        let mut positions: FxHashMap<NodeIdx, usize> = FxHashMap::default();
        let mut current = start;
        let ring = loop {
            if let Some(&pos) = positions.get(&current) {
                break Some(path[pos..].to_vec());
            }
            if visited.contains(&current) {
                break None;
            }
            let Some(next) = successor(graph, current) else {
                break None;
            };
            positions.insert(current, path.len());
            path.push(current);
            current = next;
        };
        visited.extend(path);
        if let Some(ring) = ring
            && ring.len() >= 3
            && !excluded
                .iter()
                .any(|bad| bad.len() == ring.len() && bad.iter().all(|idx| ring.contains(idx)))
        {
            return Some(ring);
        }
    }
    None
}

struct Tap {
    offset: usize,
    target: NodeIdx,
    link: CompileLink,
    normal_priority: bool,
}

struct Write {
    offset: usize,
    inputs: Vec<(NodeIdx, CompileLink)>,
    mode: LoopWriteMode,
    pulse_extends: bool,
}

/// Replace a validated ring by read/write ports sharing one group.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn emit_ports(
    graph: &mut CompileGraph,
    ring: &[NodeIdx],
    slots: Box<[u8]>,
    transform: [u8; 16],
    taps: Vec<Tap>,
    writes: Vec<Write>,
    comparator: bool,
    invert_period: u16,
    limits: LutLimits,
) -> bool {
    // Offsets are u16 in the port type; larger rings stay unfolded.
    if taps.is_empty() || taps.len() + writes.len() >= ring.len() || ring.len() > u16::MAX as usize
    {
        return false;
    }
    // Profitability gate. A ring's own cost per tick is its
    // mismatches (elements out of rotation tick and notify);
    // write ports additionally inject transitions that then
    // circulate, so a large ring with writes gets expensive
    // upstream even when its current pattern is quiet. The
    // folded cost is reader wakeups (each boundary passes each
    // reader once per period, at a much higher unit cost than a
    // repeater tick) plus write ports ticking while held. A
    // quiet small ring with many taps or a held write therefore
    // stays unfolded: measured, a 16-ring and a 100-ring with
    // 8 taps both lost several-fold in dense/stable activity,
    // while transition-rich memory rings and large rings win.
    {
        let period = slots.len().max(1) as u64;
        let mismatches = (0..slots.len())
            .filter(|&i| {
                slots[i] != transform[slots[(i + slots.len() - 1) % slots.len()].min(15) as usize]
            })
            .count() as u64;
        let max_run = {
            let mut best = 1usize;
            let mut run = 1usize;
            for i in 1..slots.len() * 2 {
                if slots[i % slots.len()] == slots[(i - 1) % slots.len()] {
                    run += 1;
                    best = best.max(run.min(slots.len()));
                } else {
                    run = 1;
                }
            }
            best
        };
        let old_cost = mismatches * 12 + writes.len() as u64 * period.min(256) / 4;
        let reader_wakes = taps.len() as u64 * mismatches * 60 / period;
        let rechecks = if max_run > 63 { taps.len() as u64 } else { 0 };
        let new_cost = reader_wakes + rechecks + writes.len() as u64 * 40;
        if !limits.profitable(old_cost, new_cost) {
            return false;
        }
    }
    // Bit 31 marks pass-generated groups; bit 30 marks comparator
    // rings (their tick priority is Normal, unlike repeaters).
    let group = ring[0].index() as u32 | 0x8000_0000 | if comparator { 0x4000_0000 } else { 0 };
    for tap in taps {
        let initial_output = slots[tap.offset];
        let read_port = graph.add_node(CompileNode {
            ty: NodeType::LoopMemory {
                slots: slots.clone(),
                offset: tap.offset as u16,
                group,
                write_offset: None,
                transform,
                write_mode: Default::default(),
                write_pulse_extends: false,
                read_normal_priority: tap.normal_priority,
                invert_period,
            },
            block: Default::default(),
            name: None,
            state: NodeState::comparator(initial_output > 0, initial_output),
            is_input: false,
            is_output: false,
            annotations: Annotations::default(),
        });
        graph.add_edge(read_port, tap.target, tap.link);
    }
    for write in writes {
        let initial_output = slots[write.offset];
        let write_port = graph.add_node(CompileNode {
            ty: NodeType::LoopMemory {
                slots: slots.clone(),
                offset: write.offset as u16,
                group,
                write_offset: Some(write.offset as u16),
                transform,
                write_mode: write.mode,
                write_pulse_extends: write.pulse_extends,
                read_normal_priority: false,
                invert_period,
            },
            block: Default::default(),
            name: None,
            state: NodeState::comparator(initial_output > 0, initial_output),
            is_input: false,
            is_output: false,
            annotations: Annotations::default(),
        });
        for (source, link) in write.inputs {
            graph.add_edge(source, write_port, link);
        }
    }
    for idx in ring {
        graph.remove_node(*idx);
    }
    true
}

fn collect_taps(graph: &CompileGraph, ring: &[NodeIdx]) -> Option<Vec<Tap>> {
    let period = ring.len();
    let in_ring: FxHashSet<NodeIdx> = ring.iter().copied().collect();
    let mut taps = Vec::new();
    for (offset, &idx) in ring.iter().enumerate() {
        for edge in graph.edges(idx, Direction::Outgoing) {
            let target = edge.target();
            if target == ring[(offset + 1) % period] {
                continue;
            }
            if in_ring.contains(&target) {
                return None;
            }
            taps.push(Tap {
                offset,
                target,
                link: *edge.weight(),
                normal_priority: is_ring_torch(graph, idx),
            });
        }
    }
    Some(taps)
}

/// Find and fold one repeater ring (with optional write ports).
fn try_fold_ring(
    graph: &mut CompileGraph,
    excluded: &mut Vec<Vec<NodeIdx>>,
    limits: LutLimits,
) -> bool {
    loop {
        let Some(ring) = find_cycle(graph, ring_successor, excluded) else {
            return false;
        };
        if try_fold_ring_inner(graph, &ring, limits) {
            return true;
        }
        excluded.push(ring);
    }
}

fn try_fold_ring_inner(graph: &mut CompileGraph, ring: &[NodeIdx], limits: LutLimits) -> bool {
    let ring = ring.to_vec();
    let ring = &ring;
    let period = ring.len();
    let in_ring: FxHashSet<NodeIdx> = ring.iter().copied().collect();
    let torches: Vec<bool> = ring.iter().map(|idx| is_ring_torch(graph, *idx)).collect();
    let torch_count = torches.iter().filter(|torch| **torch).count();
    // An even, nonzero torch count has no gauge transform (see the
    // module docs); leave those rings unfolded.
    if torch_count % 2 == 0 && torch_count > 0 {
        return false;
    }
    let inverting = torch_count > 0;
    // Gauge parity c[i] = parity of torches in (0, i].
    let mut gauge = Vec::with_capacity(period);
    let mut parity = 0usize;
    for i in 0..period {
        if i > 0 && torches[i] {
            parity ^= 1;
        }
        gauge.push(parity);
    }
    let tape_offset = |offset: usize| {
        if inverting {
            offset + period * gauge[offset]
        } else {
            offset
        }
    };
    let Some(mut taps) = collect_taps(graph, ring) else {
        return false;
    };
    for tap in &mut taps {
        tap.offset = tape_offset(tap.offset);
    }
    let mut writes: Vec<Write> = Vec::new();
    let mut mismatches = 0usize;
    for (offset, &idx) in ring.iter().enumerate() {
        let predecessor = ring[(offset + period - 1) % period];
        let mut predecessor_links = 0;
        let mut write_inputs: Vec<(NodeIdx, CompileLink)> = Vec::new();
        let mut write_powered = false;
        for edge in graph.edges(idx, Direction::Incoming) {
            let source = edge.source();
            if source == predecessor {
                if edge.weight().ss >= 15 {
                    return false; // predecessor can never power this element
                }
                predecessor_links += 1;
            } else if in_ring.contains(&source) {
                return false;
            } else {
                write_powered |= graph[source]
                    .state
                    .output_strength
                    .saturating_sub(edge.weight().ss)
                    > 0;
                write_inputs.push((source, *edge.weight()));
            }
        }
        if predecessor_links == 0 {
            return false;
        }
        // Rotation consistency: next tick this element is powered
        // iff (predecessor or a write input is powered), inverted
        // for a torch.
        let input_powered = graph[predecessor].state.powered || write_powered;
        let expected = if torches[offset] {
            !input_powered
        } else {
            input_powered
        };
        let node = &graph[idx];
        if inverting {
            // Repeaters tick at Higher/High, torches at Normal, so
            // elements sample predecessors that may already have
            // ticked: the synchronous model is only exact with at
            // most one element out of rotation (as for comparator
            // rings), and pending ticks must match mismatches.
            if node.state.powered != expected {
                mismatches += 1;
                if mismatches > 1 || !node.state.pending_tick {
                    return false;
                }
            }
            if node.state.pending_tick && node.state.powered == expected {
                return false;
            }
        } else {
            if node.state.powered != expected && !node.state.pending_tick {
                return false;
            }
            if node.state.pending_tick && !node.state.powered && !expected {
                // A pending tick would power it out of rotation
                // (pulse extension with nothing to extend).
                return false;
            }
        }
        if !write_inputs.is_empty() {
            if inverting {
                // Writes create multiple out-of-rotation elements;
                // repeater (Higher/High) and torch (Normal) ticks
                // then sample already-updated predecessors and the
                // synchronous gauge model diverges. Leave inverting
                // rings with external inputs unfolded.
                return false;
            }
            writes.push(Write {
                offset: tape_offset(offset),
                inputs: write_inputs,
                // External input to a ring repeater forces 15
                // (Set, short pulses extended); external input to
                // a torch forces it off (Clear, sampled at tick).
                mode: if torches[offset] {
                    LoopWriteMode::Clear
                } else {
                    LoopWriteMode::Set
                },
                pulse_extends: !torches[offset],
            });
        }
    }
    let slots: Box<[u8]> = if inverting {
        // Expanded tape E[k] = slots[k] ^ c[k], E[k+P] = !E[k]:
        // period doubles because the pattern inverts every lap.
        let mut expanded = Vec::with_capacity(period * 2);
        for (offset, idx) in ring.iter().enumerate() {
            let powered = graph[*idx].state.powered != (gauge[offset] == 1);
            expanded.push(if powered { 15 } else { 0 });
        }
        for k in 0..period {
            expanded.push(15 - expanded[k]);
        }
        expanded.into_boxed_slice()
    } else {
        ring.iter()
            .map(|idx| if graph[*idx].state.powered { 15 } else { 0 })
            .collect()
    };
    emit_ports(
        graph,
        ring,
        slots,
        core::array::from_fn(|x| x as u8),
        taps,
        writes,
        false,
        if inverting { period as u16 } else { 0 },
        limits,
    )
}

fn is_ring_comparator(graph: &CompileGraph, idx: NodeIdx) -> bool {
    let node = &graph[idx];
    matches!(
        node.ty,
        NodeType::Comparator {
            facing_diode: false,
            ..
        }
    ) && !node.is_input
        && !node.is_output
}

/// Candidate ring successors of a comparator: default-link targets
/// that are themselves ring comparators. A tap on the ring usually
/// feeds another comparator (a buffer, a capture gate), so the
/// successor is not unique the way it is for repeater rings; the
/// ring is one directed cycle among several candidate edges, and
/// only a cycle that passes full validation folds. Candidates are
/// ordered most-ring-like first (same mode and far input as the
/// source, since a ring's transform is uniform) so the depth-first
/// cycle search reaches the ring before wandering into tap logic.
fn comparator_successors(graph: &CompileGraph, idx: NodeIdx) -> Vec<NodeIdx> {
    if !is_ring_comparator(graph, idx) {
        return Vec::new();
    }
    let NodeType::Comparator {
        mode: source_mode,
        far_input: source_far,
        ..
    } = graph[idx].ty
    else {
        return Vec::new();
    };
    let mut successors: Vec<(u8, NodeIdx)> = Vec::new();
    for edge in graph.edges(idx, Direction::Outgoing) {
        let target = edge.target();
        if edge.weight().ty != LinkType::Default || !is_ring_comparator(graph, target) {
            continue;
        }
        let NodeType::Comparator {
            mode, far_input, ..
        } = graph[target].ty
        else {
            continue;
        };
        let rank = u8::from(mode != source_mode) + u8::from(far_input != source_far);
        if !successors.iter().any(|(_, existing)| *existing == target) {
            successors.push((rank, target));
        }
    }
    successors.sort_by_key(|(rank, _)| *rank);
    successors.into_iter().map(|(_, target)| target).collect()
}

/// Find one directed cycle of candidate comparator ring edges that
/// is not in `excluded`, by depth-first search. This is a search,
/// not a proof: a cycle is only a candidate, and
/// `try_fold_comparator_ring_inner` validates it fully before
/// folding. The search is work-bounded; on a graph where tap logic
/// creates a combinatorial number of candidate paths it gives up
/// (conservatively folding nothing) rather than hanging the
/// compile.
fn find_comparator_cycle(graph: &CompileGraph, excluded: &[Vec<NodeIdx>]) -> Option<Vec<NodeIdx>> {
    #[derive(Clone, Copy, PartialEq)]
    enum Color {
        Gray,
        Black,
    }
    let mut colors: FxHashMap<NodeIdx, Color> = FxHashMap::default();
    let mut budget = graph.node_count().saturating_mul(64).max(4096);
    for start in graph.node_indices().collect::<Vec<_>>() {
        if colors.contains_key(&start) || !is_ring_comparator(graph, start) {
            continue;
        }
        // Iterative DFS: stack of (node, successor list, next index).
        let mut path: Vec<NodeIdx> = vec![start];
        let mut positions: FxHashMap<NodeIdx, usize> = FxHashMap::default();
        positions.insert(start, 0);
        colors.insert(start, Color::Gray);
        let mut stack: Vec<(NodeIdx, Vec<NodeIdx>, usize)> =
            vec![(start, comparator_successors(graph, start), 0)];
        while let Some((node, successors, next)) = stack.last_mut() {
            if budget == 0 {
                return None;
            }
            budget -= 1;
            if *next >= successors.len() {
                colors.insert(*node, Color::Black);
                positions.remove(node);
                path.pop();
                stack.pop();
                continue;
            }
            let target = successors[*next];
            *next += 1;
            match colors.get(&target) {
                Some(Color::Gray) => {
                    let Some(&pos) = positions.get(&target) else {
                        continue;
                    };
                    let ring = path[pos..].to_vec();
                    if ring.len() >= 3
                        && !excluded.iter().any(|bad| {
                            bad.len() == ring.len() && bad.iter().all(|idx| ring.contains(idx))
                        })
                    {
                        return Some(ring);
                    }
                }
                Some(Color::Black) => {}
                None => {
                    colors.insert(target, Color::Gray);
                    positions.insert(target, path.len());
                    path.push(target);
                    let successors = comparator_successors(graph, target);
                    stack.push((target, successors, 0));
                }
            }
        }
    }
    None
}

/// One ring comparator's transform plus its external write ports.
struct ComparatorElement {
    transform: [u8; 16],
    writes: Vec<Write>,
    /// Output the element will have next tick given current inputs.
    expected: u8,
}

/// Analyze one ring comparator: the function `h` it applies to its
/// predecessor's output, plus external write ports. External
/// default inputs are analog Or writes (`max(cell, input)`, only
/// when the constant side strength and predecessor decay are 0, so
/// `h` is the identity on the external value too); external side
/// inputs to a subtract comparator are Subtract writes
/// (`max(cell - input, 0)`, input 15 is a clear; only with no
/// constant side input, since side strengths merge by maximum, not
/// addition). Anything else is not ring-shaped.
fn comparator_element(
    graph: &CompileGraph,
    idx: NodeIdx,
    predecessor: NodeIdx,
    offset: usize,
    in_ring: &FxHashSet<NodeIdx>,
) -> Option<ComparatorElement> {
    let NodeType::Comparator {
        mode, far_input, ..
    } = graph[idx].ty
    else {
        return None;
    };
    let mut default_decay: Option<u8> = None;
    let mut side_strength = 0u8;
    let mut external_default: Vec<(NodeIdx, CompileLink)> = Vec::new();
    let mut external_side: Vec<(NodeIdx, CompileLink)> = Vec::new();
    let mut external_default_max = 0u8;
    let mut external_side_max = 0u8;
    for edge in graph.edges(idx, Direction::Incoming) {
        let source = edge.source();
        let delivered = graph[source]
            .state
            .output_strength
            .saturating_sub(edge.weight().ss);
        match edge.weight().ty {
            LinkType::Default => {
                if source == predecessor {
                    if default_decay.is_some() {
                        return None;
                    }
                    default_decay = Some(edge.weight().ss);
                } else if in_ring.contains(&source) {
                    return None;
                } else {
                    external_default_max = external_default_max.max(delivered);
                    external_default.push((source, *edge.weight()));
                }
            }
            LinkType::Side => {
                if graph[source].ty == NodeType::Constant {
                    side_strength = side_strength.max(delivered);
                } else if in_ring.contains(&source) {
                    return None;
                } else {
                    external_side_max = external_side_max.max(delivered);
                    external_side.push((source, *edge.weight()));
                }
            }
        }
    }
    let decay = default_decay?;
    if (!external_default.is_empty() || !external_side.is_empty())
        && (far_input.is_some() || side_strength > 0)
    {
        return None;
    }
    if !external_default.is_empty() && (!external_side.is_empty() || decay > 0) {
        return None;
    }
    if !external_side.is_empty() && mode != ComparatorMode::Subtract {
        return None;
    }
    let transform = core::array::from_fn(|x| {
        let mut input = (x as u8).saturating_sub(decay);
        if let Some(far) = far_input
            && input < 15
        {
            input = far;
        }
        match mode {
            ComparatorMode::Compare => {
                if input >= side_strength {
                    input
                } else {
                    0
                }
            }
            ComparatorMode::Subtract => input.saturating_sub(side_strength),
        }
    });
    let predecessor_output = graph[predecessor].state.output_strength;
    let mut expected = transform[predecessor_output.min(15) as usize];
    let mut writes = Vec::new();
    if !external_default.is_empty() {
        expected = expected.max(external_default_max);
        writes.push(Write {
            offset,
            inputs: external_default,
            mode: LoopWriteMode::Or,
            pulse_extends: false,
        });
    }
    if !external_side.is_empty() {
        expected = expected.saturating_sub(external_side_max);
        writes.push(Write {
            offset,
            inputs: external_side,
            mode: LoopWriteMode::Subtract,
            pulse_extends: false,
        });
    }
    Some(ComparatorElement {
        transform,
        writes,
        expected,
    })
}

/// Find and fold one comparator ring with a uniform transform.
fn try_fold_comparator_ring(
    graph: &mut CompileGraph,
    excluded: &mut Vec<Vec<NodeIdx>>,
    limits: LutLimits,
) -> bool {
    loop {
        let Some(ring) = find_comparator_cycle(graph, excluded) else {
            return false;
        };
        if try_fold_comparator_ring_inner(graph, &ring, limits) {
            return true;
        }
        excluded.push(ring);
    }
}

fn try_fold_comparator_ring_inner(
    graph: &mut CompileGraph,
    ring: &[NodeIdx],
    limits: LutLimits,
) -> bool {
    let ring = ring.to_vec();
    let ring = &ring;
    let period = ring.len();
    let Some(mut taps) = collect_taps(graph, ring) else {
        return false;
    };
    for tap in &mut taps {
        tap.normal_priority = true;
    }
    let in_ring: FxHashSet<NodeIdx> = ring.iter().copied().collect();
    let mut transform: Option<[u8; 16]> = None;
    let mut writes: Vec<Write> = Vec::new();
    let mut mismatches = vec![false; period];
    for (offset, &idx) in ring.iter().enumerate() {
        let predecessor = ring[(offset + period - 1) % period];
        let Some(element) = comparator_element(graph, idx, predecessor, offset, &in_ring) else {
            return false;
        };
        let h = element.transform;
        writes.extend(element.writes);
        match transform {
            None => transform = Some(h),
            Some(existing) if existing != h => return false,
            _ => {}
        }
        // Rotation consistency: output must already be h(predecessor)
        // (plus any external write input), or a pending tick must be
        // on its way to making it so. A spurious pending tick is
        // rejected conservatively: the pending set must be exactly
        // the mismatch set, because a ticking predecessor is what
        // breaks the synchronous model (see below).
        if graph[predecessor].state.output_strength > 15 || graph[idx].state.output_strength > 15 {
            return false;
        }
        let expected = element.expected;
        let node = &graph[idx];
        if node.state.output_strength != expected {
            mismatches[offset] = true;
            if !node.state.pending_tick {
                return false;
            }
        }
        if node.state.pending_tick && node.state.output_strength == expected {
            return false;
        }
    }
    // Comparators tick sequentially at Normal priority, sampling
    // the predecessor's current output. If a mismatch element's
    // predecessor is itself a mismatch, the predecessor may tick
    // first and the element samples the new output instead of the
    // previous tick's, making the result queue-order dependent
    // (a length-1 run collapses or propagates depending on order).
    // With no two mismatches adjacent, every ticking element's
    // predecessor holds its previous-tick output all tick, so any
    // queue order reproduces synchronous rotation; and synchronous
    // rotation preserves non-adjacency for any transform `h`
    // (adjacent mismatches after a step imply adjacent mismatches
    // before it), so this one check covers every later tick.
    if (0..period).any(|offset| mismatches[offset] && mismatches[(offset + period - 1) % period]) {
        return false;
    }
    let slots: Box<[u8]> = ring
        .iter()
        .map(|idx| graph[*idx].state.output_strength)
        .collect();
    emit_ports(
        graph,
        ring,
        slots,
        transform.unwrap(),
        taps,
        writes,
        true,
        0,
        limits,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// A ring of `pattern.len()` repeaters with a lamp tap on offset 0.
    fn ring(pattern: &[bool]) -> (CompileGraph, NodeIdx) {
        let mut graph = CompileGraph::default();
        let lamp = graph.add_node(node(NodeType::Lamp, NodeState::simple(pattern[0])));
        let repeaters: Vec<NodeIdx> = pattern
            .iter()
            .enumerate()
            .map(|(i, powered)| {
                let mut state = NodeState::repeater(*powered, false);
                // Pending wherever the pattern would change next tick.
                state.pending_tick = *powered != pattern[(i + pattern.len() - 1) % pattern.len()];
                graph.add_node(node(
                    NodeType::Repeater {
                        delay: 1,
                        facing_diode: false,
                    },
                    state,
                ))
            })
            .collect();
        for (i, repeater) in repeaters.iter().enumerate() {
            graph.add_edge(
                *repeater,
                repeaters[(i + 1) % repeaters.len()],
                CompileLink::default(0),
            );
        }
        graph.add_edge(repeaters[0], lamp, CompileLink::default(0));
        (graph, lamp)
    }

    fn loop_ports(graph: &CompileGraph) -> Vec<(Box<[u8]>, u16, Option<u16>, [u8; 16])> {
        graph
            .all_node_weights()
            .filter_map(|node| match &node.ty {
                NodeType::LoopMemory {
                    slots,
                    offset,
                    write_offset,
                    transform,
                    ..
                } => Some((slots.clone(), *offset, *write_offset, *transform)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn profitability_gate_rejects_quiet_many_tap_ring() {
        // 16-ring, half/half pattern (2 mismatches), 8 taps and a
        // write lever: measured several-fold slower folded, so
        // the default gate rejects it; disabling the gate (the
        // server-config sentinel) folds it again.
        let pattern: Vec<bool> = (0..16).map(|i| i < 8).collect();
        let build = || {
            let (mut graph, _lamp) = ring(&pattern);
            let repeaters: Vec<NodeIdx> = graph
                .node_indices()
                .filter(|idx| matches!(graph[*idx].ty, NodeType::Repeater { .. }))
                .collect();
            for repeater in repeaters.iter().step_by(2).skip(1) {
                let lamp = graph.add_node(node(
                    NodeType::Lamp,
                    NodeState::simple(graph[*repeater].state.powered),
                ));
                graph.add_edge(*repeater, lamp, CompileLink::default(0));
            }
            let lever = graph.add_node(node(NodeType::Lever, NodeState::simple(false)));
            graph.add_edge(lever, repeaters[0], CompileLink::default(0));
            graph
        };
        let mut graph = build();
        assert!(!try_fold_ring(
            &mut graph,
            &mut Vec::new(),
            LutLimits::default()
        ));
        let mut graph = build();
        assert!(try_fold_ring(
            &mut graph,
            &mut Vec::new(),
            LutLimits {
                profit_min_saving_per_mille: usize::MAX,
                ..Default::default()
            }
        ));
    }

    #[test]
    fn repeater_ring_folds_to_read_port() {
        let (mut graph, _lamp) = ring(&[true, false, false, true]);
        assert!(try_fold_ring(
            &mut graph,
            &mut Vec::new(),
            LutLimits {
                profit_min_saving_per_mille: usize::MAX,
                ..Default::default()
            }
        ));
        let loops = loop_ports(&graph);
        assert_eq!(loops.len(), 1);
        assert_eq!(&*loops[0].0, &[15, 0, 0, 15]);
        assert_eq!(loops[0].1, 0);
        assert_eq!(loops[0].2, None);
        assert_eq!(
            graph
                .all_node_weights()
                .filter(|node| matches!(node.ty, NodeType::Repeater { .. }))
                .count(),
            0
        );
    }

    #[test]
    fn ring_with_write_input_folds_to_write_port() {
        let (mut graph, _lamp) = ring(&[true, false, false, true]);
        // An external lever feeding one ring repeater is a write port.
        let lever = graph.add_node(node(NodeType::Lever, NodeState::simple(false)));
        let repeater = graph
            .node_indices()
            .find(|idx| matches!(graph[*idx].ty, NodeType::Repeater { .. }))
            .unwrap();
        graph.add_edge(lever, repeater, CompileLink::default(0));
        assert!(try_fold_ring(
            &mut graph,
            &mut Vec::new(),
            LutLimits {
                profit_min_saving_per_mille: usize::MAX,
                ..Default::default()
            }
        ));
        let loops = loop_ports(&graph);
        assert_eq!(loops.len(), 2);
        assert_eq!(loops.iter().filter(|port| port.2.is_some()).count(), 1);
        // The lever now feeds the write port.
        let write_port = graph
            .node_indices()
            .find(|idx| {
                matches!(
                    graph[*idx].ty,
                    NodeType::LoopMemory {
                        write_offset: Some(_),
                        ..
                    }
                )
            })
            .unwrap();
        assert!(graph
            .neighbors(write_port, Direction::Incoming)
            .any(|source| source == lever));
    }

    #[test]
    fn ring_without_pending_ticks_is_not_folded() {
        let (mut graph, _lamp) = ring(&[true, false, false, true]);
        for idx in graph.node_indices().collect::<Vec<_>>() {
            graph[idx].state.pending_tick = false;
        }
        assert!(!try_fold_ring(
            &mut graph,
            &mut Vec::new(),
            LutLimits {
                profit_min_saving_per_mille: usize::MAX,
                ..Default::default()
            }
        ));
    }

    #[test]
    fn comparator_ring_folds_with_transform() {
        // Four subtract comparators with constant side strength 1:
        // h(x) = max(x - 1, 0), values decay by 1 per element.
        let mut graph = CompileGraph::default();
        let lamp = graph.add_node(node(NodeType::Lamp, NodeState::simple(true)));
        let constant = graph.add_node(node(NodeType::Constant, NodeState::ss(1)));
        let outputs = [15u8, 14, 13, 12];
        let comparators: Vec<NodeIdx> = outputs
            .iter()
            .enumerate()
            .map(|(i, output)| {
                let mut state = NodeState::comparator(true, *output);
                // Pending only where output != h(predecessor).
                state.pending_tick = i == 0;
                graph.add_node(node(
                    NodeType::Comparator {
                        mode: ComparatorMode::Subtract,
                        far_input: None,
                        facing_diode: false,
                    },
                    state,
                ))
            })
            .collect();
        for (i, comparator) in comparators.iter().enumerate() {
            graph.add_edge(
                *comparator,
                comparators[(i + 1) % comparators.len()],
                CompileLink::default(0),
            );
            graph.add_edge(constant, *comparator, CompileLink::side(0));
        }
        graph.add_edge(comparators[0], lamp, CompileLink::default(0));
        assert!(try_fold_comparator_ring(
            &mut graph,
            &mut Vec::new(),
            LutLimits {
                profit_min_saving_per_mille: usize::MAX,
                ..Default::default()
            }
        ));
        let loops = loop_ports(&graph);
        assert_eq!(loops.len(), 1);
        assert_eq!(&*loops[0].0, &[15, 14, 13, 12]);
        assert_eq!(loops[0].3[15], 14);
        assert_eq!(loops[0].3[0], 0);
    }

    #[test]
    fn comparator_ring_with_external_side_input_is_not_folded() {
        let mut graph = CompileGraph::default();
        let lamp = graph.add_node(node(NodeType::Lamp, NodeState::simple(true)));
        let lever = graph.add_node(node(NodeType::Lever, NodeState::simple(false)));
        let comparators: Vec<NodeIdx> = (0..4)
            .map(|_| {
                let mut state = NodeState::comparator(true, 15);
                state.pending_tick = false;
                graph.add_node(node(
                    NodeType::Comparator {
                        mode: ComparatorMode::Compare,
                        far_input: None,
                        facing_diode: false,
                    },
                    state,
                ))
            })
            .collect();
        for (i, comparator) in comparators.iter().enumerate() {
            graph.add_edge(
                *comparator,
                comparators[(i + 1) % comparators.len()],
                CompileLink::default(0),
            );
        }
        graph.add_edge(lever, comparators[0], CompileLink::side(0));
        graph.add_edge(comparators[0], lamp, CompileLink::default(0));
        assert!(!try_fold_comparator_ring(
            &mut graph,
            &mut Vec::new(),
            LutLimits {
                profit_min_saving_per_mille: usize::MAX,
                ..Default::default()
            }
        ));
    }

    /// Mixed ring R,R,T with pattern 1,1,0 (one mismatch at
    /// element 0): folds to an expanded tape of twice the period.
    fn not_ring(torches: &[bool], pattern: &[bool]) -> CompileGraph {
        let mut graph = CompileGraph::default();
        let lamp = graph.add_node(node(NodeType::Lamp, NodeState::simple(pattern[0])));
        let n = pattern.len();
        let elements: Vec<NodeIdx> = (0..n)
            .map(|i| {
                let expected = pattern[(i + n - 1) % n] != torches[i];
                let mut state = if torches[i] {
                    NodeState::simple(pattern[i])
                } else {
                    NodeState::repeater(pattern[i], false)
                };
                state.pending_tick = pattern[i] != expected;
                graph.add_node(node(
                    if torches[i] {
                        NodeType::Torch
                    } else {
                        NodeType::Repeater {
                            delay: 1,
                            facing_diode: false,
                        }
                    },
                    state,
                ))
            })
            .collect();
        for i in 0..n {
            graph.add_edge(elements[i], elements[(i + 1) % n], CompileLink::default(0));
        }
        graph.add_edge(elements[0], lamp, CompileLink::default(0));
        graph
    }

    #[test]
    fn not_ring_folds_with_doubled_period() {
        let mut graph = not_ring(&[false, false, true], &[true, true, false]);
        assert!(try_fold_ring(
            &mut graph,
            &mut Vec::new(),
            LutLimits {
                profit_min_saving_per_mille: usize::MAX,
                ..Default::default()
            }
        ));
        let loops = loop_ports(&graph);
        assert_eq!(loops.len(), 1);
        // Gauge c = [0,0,1]: E = [1,1,1, 0,0,0] in strengths.
        assert_eq!(&*loops[0].0, &[15, 15, 15, 0, 0, 0]);
        assert_eq!(loops[0].1, 0);
    }

    #[test]
    fn even_torch_ring_is_not_folded() {
        // R,T,R,T pattern 1,0,1,0 is fully consistent but has an
        // even torch count: no gauge transform, no fold.
        let mut graph = not_ring(&[false, true, false, true], &[true, false, true, false]);
        assert!(!try_fold_ring(
            &mut graph,
            &mut Vec::new(),
            LutLimits {
                profit_min_saving_per_mille: usize::MAX,
                ..Default::default()
            }
        ));
    }

    /// Identity compare ring with the given outputs, pending
    /// exactly at mismatches (plus `extra_pending`), tapped at
    /// element 0 by a compare buffer and a subtract NOT gate, the
    /// shape a memory plane presents.
    fn comparator_ring(outputs: &[u8], extra_pending: Option<usize>) -> CompileGraph {
        let mut graph = CompileGraph::default();
        let n = outputs.len();
        let elements: Vec<NodeIdx> = outputs
            .iter()
            .enumerate()
            .map(|(i, output)| {
                let mut state = NodeState::comparator(*output > 0, *output);
                state.pending_tick =
                    *output != outputs[(i + n - 1) % n] || extra_pending == Some(i);
                graph.add_node(node(
                    NodeType::Comparator {
                        mode: ComparatorMode::Compare,
                        far_input: None,
                        facing_diode: false,
                    },
                    state,
                ))
            })
            .collect();
        for i in 0..n {
            graph.add_edge(elements[i], elements[(i + 1) % n], CompileLink::default(0));
        }
        let buffer = graph.add_node(node(
            NodeType::Comparator {
                mode: ComparatorMode::Compare,
                far_input: None,
                facing_diode: false,
            },
            NodeState::comparator(outputs[0] > 0, outputs[0]),
        ));
        graph.add_edge(elements[0], buffer, CompileLink::default(0));
        let constant = graph.add_node(node(NodeType::Constant, NodeState::ss(15)));
        let not = graph.add_node(node(
            NodeType::Comparator {
                mode: ComparatorMode::Subtract,
                far_input: None,
                facing_diode: false,
            },
            NodeState::comparator(outputs[0] < 15, 15 - outputs[0]),
        ));
        graph.add_edge(constant, not, CompileLink::default(0));
        graph.add_edge(elements[0], not, CompileLink::side(0));
        let lamp = graph.add_node(node(NodeType::Lamp, NodeState::simple(outputs[0] > 0)));
        graph.add_edge(buffer, lamp, CompileLink::default(0));
        graph
    }

    #[test]
    fn comparator_ring_multi_transition_folds_with_comparator_taps() {
        // Three transitions, mismatches at 0/3/6, none adjacent.
        let mut graph = comparator_ring(&[7, 7, 7, 10, 10, 10, 2, 2, 2, 2], None);
        assert!(try_fold_comparator_ring(
            &mut graph,
            &mut Vec::new(),
            LutLimits {
                profit_min_saving_per_mille: usize::MAX,
                ..Default::default()
            }
        ));
        let loops = loop_ports(&graph);
        assert_eq!(loops.len(), 2);
        assert_eq!(&*loops[0].0, &[7, 7, 7, 10, 10, 10, 2, 2, 2, 2]);
    }

    #[test]
    fn comparator_ring_adjacent_mismatches_are_not_folded() {
        // Alternating pattern: every mismatch is adjacent to the
        // next, so sequential ticking is queue-order dependent.
        let mut graph = comparator_ring(&[7, 10, 7, 10], None);
        assert!(!try_fold_comparator_ring(
            &mut graph,
            &mut Vec::new(),
            LutLimits {
                profit_min_saving_per_mille: usize::MAX,
                ..Default::default()
            }
        ));
    }

    #[test]
    fn comparator_ring_spurious_pending_is_not_folded() {
        let mut graph = comparator_ring(&[7, 7, 7, 10, 10, 10, 2, 2, 2, 2], Some(1));
        assert!(!try_fold_comparator_ring(
            &mut graph,
            &mut Vec::new(),
            LutLimits {
                profit_min_saving_per_mille: usize::MAX,
                ..Default::default()
            }
        ));
    }

    #[test]
    fn comparator_ring_subtract_side_input_folds_to_subtract_write() {
        // Subtract ring, all 11, external side lever on element 0:
        // a Subtract write port (clear when the lever delivers 15).
        let mut graph = CompileGraph::default();
        let lamp = graph.add_node(node(NodeType::Lamp, NodeState::simple(true)));
        let lever = graph.add_node(node(NodeType::Lever, NodeState::simple(false)));
        let comparators: Vec<NodeIdx> = (0..4)
            .map(|_| {
                graph.add_node(node(
                    NodeType::Comparator {
                        mode: ComparatorMode::Subtract,
                        far_input: None,
                        facing_diode: false,
                    },
                    NodeState::comparator(true, 11),
                ))
            })
            .collect();
        for i in 0..4 {
            graph.add_edge(
                comparators[i],
                comparators[(i + 1) % 4],
                CompileLink::default(0),
            );
        }
        graph.add_edge(lever, comparators[0], CompileLink::side(0));
        graph.add_edge(comparators[1], lamp, CompileLink::default(0));
        assert!(try_fold_comparator_ring(
            &mut graph,
            &mut Vec::new(),
            LutLimits {
                profit_min_saving_per_mille: usize::MAX,
                ..Default::default()
            }
        ));
        let modes: Vec<LoopWriteMode> = graph
            .all_node_weights()
            .filter_map(|node| match &node.ty {
                NodeType::LoopMemory {
                    write_offset: Some(_),
                    write_mode,
                    ..
                } => Some(*write_mode),
                _ => None,
            })
            .collect();
        assert_eq!(modes, vec![LoopWriteMode::Subtract]);
    }
}
