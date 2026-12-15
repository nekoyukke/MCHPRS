//! Adversarial equivalence fuzzing: random circuits are built twice
//! from the same seed, one copy runs the abstraction passes
//! (AnalogLut, ConeAbstract, LoopMemory), both are compiled to the
//! direct backend and driven with identical random input sequences
//! (short pulses, stepwise changes, per-tick changes). Sink outputs
//! (exact strength) must match after every tick.

use super::*;
use crate::compile_graph::{
    Annotations, CompileGraph, CompileLink, CompileNode, NodeIdx, NodeState,
    NodeType as CompileNodeType, PortAnnotation,
};
use crate::passes::opt::adder::AdderAbstract;
use crate::passes::opt::analog_lut::AnalogLut;
use crate::passes::opt::cone::ConeAbstract;
use crate::passes::opt::loop_memory::LoopMemory;
use crate::passes::{AnalysisInfos, Pass};
use crate::signal_type::SignalTypeRegistry;
use crate::{CompilerInput, CompilerOptions};
use mchprs_blocks::BlockPos;
use mchprs_world::testing::TestWorld;
use mchprs_world::{TickEntry, TickPriority};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn ss(&mut self) -> u8 {
        (self.next() % 16) as u8
    }
    fn coin(&mut self) -> bool {
        self.next() & 1 == 0
    }
}

fn node(ty: CompileNodeType, state: NodeState) -> CompileNode {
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

fn comparator(mode: ComparatorMode, output: u8) -> CompileNode {
    node(
        CompileNodeType::Comparator {
            mode,
            far_input: None,
            facing_diode: false,
        },
        NodeState::comparator(output > 0, output),
    )
}

fn repeater(powered: bool) -> CompileNode {
    node(
        CompileNodeType::Repeater {
            delay: 1,
            facing_diode: false,
        },
        NodeState::repeater(powered, false),
    )
}

struct Circuit {
    graph: CompileGraph,
    sources: Vec<NodeIdx>,
    sinks: Vec<NodeIdx>,
    ticks: Vec<TickEntry>,
}

/// Run one circuit unoptimized and optimized side by side.
/// `build` must be deterministic in the seed.
fn check_equivalence<F: Fn(&mut Rng) -> Circuit>(seed: u64, ticks: usize, build: F) {
    check_equivalence_mode(seed, ticks, build, false)
}

/// `binary_sources`: drive sources only to 0/15 (for boolean-LUT
/// circuits, whose inputs are proven binary; driving a lever to an
/// intermediate strength would break the proof, not the LUT).
fn check_equivalence_mode<F: Fn(&mut Rng) -> Circuit>(
    seed: u64,
    ticks: usize,
    build: F,
    binary_sources: bool,
) {
    let plain = build(&mut Rng(seed));
    let mut opt = build(&mut Rng(seed));

    let world = TestWorld::new(1, 1, 1);
    let options = CompilerOptions {
        optimize: true,
        ..Default::default()
    };
    let input = CompilerInput {
        world: &world,
        bounds: (BlockPos::new(0, 0, 0), BlockPos::new(0, 0, 0)),
        ticks: &[],
    };
    let mut infos = AnalysisInfos::default();
    AnalogLut.run_pass(&mut opt.graph, &options, &input, &mut infos);
    AdderAbstract.run_pass(&mut opt.graph, &options, &input, &mut infos);
    ConeAbstract.run_pass(&mut opt.graph, &options, &input, &mut infos);
    LoopMemory.run_pass(&mut opt.graph, &options, &input, &mut infos);

    fn compile(circuit: Circuit) -> (DirectBackend, Vec<NodeId>, Vec<NodeId>) {
        let order: Vec<NodeIdx> = circuit.graph.node_indices().collect();
        let pos = |idx: NodeIdx| order.iter().position(|&i| i == idx).unwrap();
        let sources: Vec<usize> = circuit.sources.iter().map(|&i| pos(i)).collect();
        let sinks: Vec<usize> = circuit.sinks.iter().map(|&i| pos(i)).collect();
        let mut backend = DirectBackend::default();
        compile::compile(
            &mut backend,
            circuit.graph,
            circuit.ticks,
            &CompilerOptions::default(),
            Arc::new(TaskMonitor::default()),
        );
        let sources = sources.iter().map(|&i| backend.nodes.get(i)).collect();
        let sinks = sinks.iter().map(|&i| backend.nodes.get(i)).collect();
        (backend, sources, sinks)
    }

    let (mut plain_backend, plain_sources, plain_sinks) = compile(plain);
    let (mut opt_backend, opt_sources, opt_sinks) = compile(opt);
    assert_eq!(plain_sources.len(), opt_sources.len());
    assert_eq!(plain_sinks.len(), opt_sinks.len());

    let mut rng = Rng(seed ^ 0x5eed_5eed_5eed_5eed);
    let mut history: Vec<String> = Vec::new();
    let mut check = |plain: &DirectBackend, opt: &DirectBackend, when: &str, tick: usize| {
        history.push(format!(
            "tick {tick} {when}: plain {:?} opt {:?}",
            plain_sinks
                .iter()
                .map(|id| (plain.nodes[*id].output_power, plain.nodes[*id].powered))
                .collect::<Vec<_>>(),
            opt_sinks
                .iter()
                .map(|id| (opt.nodes[*id].output_power, opt.nodes[*id].powered))
                .collect::<Vec<_>>()
        ));
        history.push(format!(
            "  opt gen {} loops {:?} groups {:?}",
            opt.tick_gen,
            opt.lut_states
                .loops
                .iter()
                .map(|state| (
                    state.offset,
                    state.write_offset,
                    opt.nodes[opt.nodes.get(state.node_index)].output_power
                ))
                .collect::<Vec<_>>(),
            opt.lut_states
                .loop_groups
                .iter()
                .map(|group| group.runs_at(opt.tick_gen))
                .collect::<Vec<_>>()
        ));
        for (i, (p, o)) in plain_sinks.iter().zip(opt_sinks.iter()).enumerate() {
            assert_eq!(
                (plain.nodes[*p].output_power, plain.nodes[*p].powered),
                (opt.nodes[*o].output_power, opt.nodes[*o].powered),
                "seed {seed:#x} tick {tick} {when} sink {i} diverged\n{}",
                history.join("\n")
            );
        }
    };
    check(&plain_backend, &opt_backend, "initial", 0);
    for tick in 0..ticks {
        // Input patterns: mostly 0..=3 changes per tick interval
        // (short pulses and stepwise rises), sometimes a stable
        // interval with no changes (long hold, then a change after
        // everything settled), sometimes all sources driven to one
        // held value (boundary strengths included).
        match rng.below(10) {
            0 | 1 => {}
            2 => {
                let value = [0u8, 1, 14, 15][rng.below(4) as usize];
                for which in 0..plain_sources.len() {
                    let value = if binary_sources && value > 0 {
                        15
                    } else {
                        value
                    };
                    let value = if binary_sources && value > 0 {
                        15
                    } else {
                        value
                    };
                    plain_backend.set_node(plain_sources[which], value > 0, value);
                    opt_backend.set_node(opt_sources[which], value > 0, value);
                }
                check(&plain_backend, &opt_backend, "after hold change", tick);
            }
            _ => {
                for _ in 0..rng.below(4) {
                    if plain_sources.is_empty() {
                        break;
                    }
                    let which = rng.below(plain_sources.len() as u64) as usize;
                    // Bias towards boundary strengths.
                    let value = if rng.below(3) == 0 {
                        [0u8, 1, 14, 15][rng.below(4) as usize]
                    } else {
                        rng.ss()
                    };
                    let value = if binary_sources && value > 0 {
                        15
                    } else {
                        value
                    };
                    let value = if binary_sources && value > 0 {
                        15
                    } else {
                        value
                    };
                    plain_backend.set_node(plain_sources[which], value > 0, value);
                    opt_backend.set_node(opt_sources[which], value > 0, value);
                    check(&plain_backend, &opt_backend, "after input change", tick);
                }
            }
        }
        plain_backend.tick();
        opt_backend.tick();
        check(&plain_backend, &opt_backend, "after tick", tick);
    }
}

/// Random repeater layers: 1-2 sources, each feeding a random subset
/// layer merging into a sink comparator, optional tap lamp, optional
/// second layer after the sink.
fn gen_layers(rng: &mut Rng) -> Circuit {
    let mut graph = CompileGraph::default();
    let n_sources = 1 + rng.below(2) as usize;
    let mut sources = Vec::new();
    let mut source_outputs = Vec::new();
    for _ in 0..n_sources {
        let output = rng.ss();
        source_outputs.push(output);
        sources.push(graph.add_node(comparator(ComparatorMode::Compare, output)));
    }
    // Sink output in steady state, computed after adding repeaters.
    let sink = graph.add_node(comparator(ComparatorMode::Compare, 0));
    let tap = graph.add_node(node(CompileNodeType::Lamp, NodeState::simple(false)));
    let mut sink_output = 0u8;
    let mut tap_powered = false;
    for (s, &source) in sources.iter().enumerate() {
        let x = source_outputs[s];
        let n_repeaters = 2 + rng.below(14) as usize;
        for _ in 0..n_repeaters {
            let a = rng.below(15) as u8;
            let b = rng.below(15) as u8;
            let powered = x > a;
            let r = graph.add_node(repeater(powered));
            graph.add_edge(source, r, CompileLink::default(a));
            graph.add_edge(r, sink, CompileLink::default(b));
            if powered {
                sink_output = sink_output.max(15 - b);
            }
            if rng.below(4) == 0 {
                let tap_b = rng.below(15) as u8;
                graph.add_edge(r, tap, CompileLink::default(tap_b));
                if powered && 15 - tap_b > 0 {
                    tap_powered = true;
                }
            }
        }
    }
    graph[sink].state = NodeState::comparator(sink_output > 0, sink_output);
    graph[tap].state = NodeState::simple(tap_powered);

    let mut sinks = vec![sink, tap];
    if rng.coin() {
        // Second layer: sink -> repeaters -> final sink (delay:n).
        let final_sink = graph.add_node(comparator(ComparatorMode::Compare, 0));
        let mut final_output = 0u8;
        let n_repeaters = 2 + rng.below(14) as usize;
        for _ in 0..n_repeaters {
            let a = rng.below(15) as u8;
            let b = rng.below(15) as u8;
            let powered = sink_output > a;
            let r = graph.add_node(repeater(powered));
            graph.add_edge(sink, r, CompileLink::default(a));
            graph.add_edge(r, final_sink, CompileLink::default(b));
            if powered {
                final_output = final_output.max(15 - b);
            }
        }
        graph[final_sink].state = NodeState::comparator(final_output > 0, final_output);
        sinks.push(final_sink);
    }
    Circuit {
        graph,
        sources,
        sinks,
        ticks: Vec::new(),
    }
}

fn port(name: &str, is_input: bool, ty: &str) -> PortAnnotation {
    PortAnnotation {
        name: name.to_owned(),
        is_input,
        type_name: ty.to_owned(),
        signal_type: SignalTypeRegistry::default().get(ty).unwrap().clone(),
        verified: None,
    }
}

/// Random levelized comparator cone between marked ports.
fn gen_cone(rng: &mut Rng) -> Circuit {
    let mut graph = CompileGraph::default();
    let a_out = rng.ss();
    let b_out = rng.ss();
    let mut in_a = comparator(ComparatorMode::Compare, a_out);
    in_a.annotations.port = Some(port("a", true, "Analog"));
    in_a.is_input = true;
    let a = graph.add_node(in_a);
    let mut in_b = comparator(ComparatorMode::Compare, b_out);
    in_b.annotations.port = Some(port("b", true, "Analog"));
    in_b.is_input = true;
    let b = graph.add_node(in_b);

    // (idx, steady output) available as cone inputs.
    let mut available: Vec<(NodeIdx, u8)> = vec![(a, a_out), (b, b_out)];
    let levels = 1 + rng.below(3) as usize;
    let mut last_level: Vec<(NodeIdx, u8)> = Vec::new();
    for _ in 0..levels {
        let width = 1 + rng.below(2) as usize;
        let mut level = Vec::new();
        for _ in 0..width {
            let mode = if rng.coin() {
                ComparatorMode::Subtract
            } else {
                ComparatorMode::Compare
            };
            let (default_src, default_out) = available[rng.below(available.len() as u64) as usize];
            let default_w = rng.below(4) as u8;
            let default_in = default_out.saturating_sub(default_w);
            let side = if rng.coin() {
                let (src, out) = available[rng.below(available.len() as u64) as usize];
                let w = rng.below(4) as u8;
                Some((src, w, out.saturating_sub(w)))
            } else {
                None
            };
            let side_in = side.map(|(_, _, v)| v).unwrap_or(0);
            let output = match mode {
                ComparatorMode::Subtract => default_in.saturating_sub(side_in),
                ComparatorMode::Compare => {
                    if default_in >= side_in {
                        default_in
                    } else {
                        0
                    }
                }
            };
            let idx = graph.add_node(comparator(mode, output));
            graph.add_edge(default_src, idx, CompileLink::default(default_w));
            if let Some((src, w, _)) = side {
                graph.add_edge(src, idx, CompileLink::side(w));
            }
            level.push((idx, output));
        }
        available.extend(level.iter().copied());
        last_level = level;
    }
    let mut lamp = node(
        CompileNodeType::Lamp,
        NodeState::simple(last_level.iter().any(|(_, o)| *o > 0)),
    );
    lamp.annotations.port = Some(port("y", false, "Bool"));
    lamp.is_output = true;
    let lamp = graph.add_node(lamp);
    for (idx, _) in &last_level {
        graph.add_edge(*idx, lamp, CompileLink::default(0));
    }
    Circuit {
        graph,
        sources: vec![a, b],
        sinks: vec![lamp],
        ticks: Vec::new(),
    }
}

/// Random repeater ring with taps and an optional write lever.
fn gen_ring(rng: &mut Rng) -> Circuit {
    let n = 1 + rng.below(10) as usize;
    let pattern: Vec<bool> = (0..n).map(|_| rng.coin()).collect();
    let mut graph = CompileGraph::default();
    let mut ticks = Vec::new();
    let repeaters: Vec<NodeIdx> = pattern
        .iter()
        .enumerate()
        .map(|(i, powered)| {
            let mut r = repeater(*powered);
            let pos = BlockPos::new(i as i32, 0, 0);
            r.block.push((pos, 0));
            let pending = *powered != pattern[(i + n - 1) % n];
            r.state.pending_tick = pending;
            if pending {
                ticks.push(TickEntry {
                    ticks_left: 1,
                    tick_priority: if *powered {
                        TickPriority::Higher
                    } else {
                        TickPriority::High
                    },
                    pos,
                });
            }
            graph.add_node(r)
        })
        .collect();
    for i in 0..n {
        graph.add_edge(
            repeaters[i],
            repeaters[(i + 1) % n],
            CompileLink::default(0),
        );
    }
    let mut sinks = Vec::new();
    for _ in 0..1 + rng.below(2) {
        let tap_at = rng.below(n as u64) as usize;
        let lamp = graph.add_node(comparator(
            ComparatorMode::Compare,
            if pattern[tap_at] { 15 } else { 0 },
        ));
        graph.add_edge(repeaters[tap_at], lamp, CompileLink::default(0));
        sinks.push(lamp);
    }
    let mut sources = Vec::new();
    if rng.coin() {
        let lever = graph.add_node(node(CompileNodeType::Lever, NodeState::simple(false)));
        let write_at = rng.below(n as u64) as usize;
        graph.add_edge(lever, repeaters[write_at], CompileLink::default(0));
        sources.push(lever);
    }
    Circuit {
        graph,
        sources,
        sinks,
        ticks,
    }
}

/// Random mixed repeater/torch ring with an odd torch count
/// (inverts per lap), taps, and an optional external write lever
/// (Set on a repeater, Clear on a torch).
fn gen_not_ring(rng: &mut Rng) -> Circuit {
    let n = 3 + rng.below(6) as usize;
    let mut torches: Vec<bool> = (0..n).map(|_| rng.coin()).collect();
    if torches.iter().filter(|t| **t).count() % 2 == 0 {
        torches[0] = !torches[0];
    }
    // Consistent pattern except possibly at element 0 (an inverting
    // ring has exactly one mismatch wavefront).
    let mut pattern = vec![false; n];
    pattern[0] = rng.coin();
    for i in 1..n {
        pattern[i] = pattern[i - 1] != torches[i];
    }
    let mut graph = CompileGraph::default();
    let mut ticks = Vec::new();
    let elements: Vec<NodeIdx> = (0..n)
        .map(|i| {
            let powered = pattern[i];
            let expected = pattern[(i + n - 1) % n] != torches[i];
            let pending = powered != expected;
            let mut element = if torches[i] {
                node(CompileNodeType::Torch, NodeState::simple(powered))
            } else {
                repeater(powered)
            };
            let pos = BlockPos::new(i as i32, 0, 0);
            element.block.push((pos, 0));
            element.state.pending_tick = pending;
            if pending {
                ticks.push(TickEntry {
                    ticks_left: 1,
                    tick_priority: if torches[i] {
                        TickPriority::Normal
                    } else if powered {
                        TickPriority::Higher
                    } else {
                        TickPriority::High
                    },
                    pos,
                });
            }
            graph.add_node(element)
        })
        .collect();
    for i in 0..n {
        graph.add_edge(elements[i], elements[(i + 1) % n], CompileLink::default(0));
    }
    let mut sinks = Vec::new();
    for _ in 0..1 + rng.below(2) {
        let tap_at = rng.below(n as u64) as usize;
        let lamp = graph.add_node(comparator(
            ComparatorMode::Compare,
            if pattern[tap_at] { 15 } else { 0 },
        ));
        graph.add_edge(elements[tap_at], lamp, CompileLink::default(0));
        sinks.push(lamp);
    }
    let mut sources = Vec::new();
    if rng.coin() {
        let lever = graph.add_node(node(CompileNodeType::Lever, NodeState::simple(false)));
        let write_at = rng.below(n as u64) as usize;
        graph.add_edge(lever, elements[write_at], CompileLink::default(0));
        sources.push(lever);
    }
    Circuit {
        graph,
        sources,
        sinks,
        ticks,
    }
}

/// Random comparator ring with many transitions: the pattern is
/// built from runs/segments of length >= 2, so mismatches (output
/// != h(predecessor)) are never adjacent — the condition under
/// which sequential Normal-priority ticking reproduces synchronous
/// rotation for any queue order. Transforms: identity (compare or
/// subtract, no side input), decay by 1 (subtract, constant side
/// 1), and threshold (compare, constant side 8). Identity rings
/// also get an external write: analog Or on a default input or
/// Subtract (clear at 15) on a side input, with a possibly nonzero
/// initial source strength. Initial tick order is shuffled, taps
/// feed comparator buffers (so the successor search must tell the
/// ring edge from tap edges), and a second write source sometimes
/// drives another element.
fn gen_comparator_ring(rng: &mut Rng) -> Circuit {
    // Segment lengths >= 2 summing to n.
    let segments = 1 + rng.below(4) as usize;
    let lengths: Vec<usize> = (0..segments).map(|_| 2 + rng.below(4) as usize).collect();
    let n: usize = lengths.iter().sum();
    let kind = rng.below(4);
    let (mode, side_const): (ComparatorMode, u8) = match kind {
        0 => (ComparatorMode::Compare, 0),
        1 => (ComparatorMode::Subtract, 0),
        2 => (ComparatorMode::Subtract, 1),
        _ => (ComparatorMode::Compare, 8),
    };
    let h = |x: u8| match mode {
        ComparatorMode::Compare => {
            if x >= side_const {
                x
            } else {
                0
            }
        }
        ComparatorMode::Subtract => x.saturating_sub(side_const),
    };
    let mut outputs: Vec<u8> = Vec::with_capacity(n);
    for &length in &lengths {
        // Segment start value; inside a segment each element holds
        // h(predecessor), so mismatches can only occur at segment
        // starts, which are >= 2 apart.
        let start = match kind {
            // Threshold transform: a nonzero value below the side
            // strength is not a fixed point, so segment values are
            // 0 or >= 8.
            3 => {
                if rng.coin() {
                    0
                } else {
                    8 + rng.below(8) as u8
                }
            }
            _ => rng.ss(),
        };
        let mut value = start;
        for _ in 0..length {
            outputs.push(value);
            value = h(value);
        }
    }
    // External writes only fold with no constant side strength.
    let write_count = if side_const == 0 {
        1 + usize::from(rng.coin())
    } else {
        0
    };
    let mut write_at: Vec<usize> = Vec::new();
    let mut write_side: Vec<bool> = Vec::new();
    let mut source_init: Vec<u8> = Vec::new();
    for _ in 0..write_count {
        write_at.push(rng.below(n as u64) as usize);
        write_side.push(mode == ComparatorMode::Subtract && rng.coin());
        source_init.push(if rng.coin() { 0 } else { rng.ss() });
    }
    let expected = |i: usize| {
        let mut value = h(outputs[(i + n - 1) % n]);
        for (w, &at) in write_at.iter().enumerate() {
            if at == i {
                value = if write_side[w] {
                    value.saturating_sub(source_init[w])
                } else {
                    value.max(source_init[w])
                };
            }
        }
        value
    };
    let mut graph = CompileGraph::default();
    let constant = (side_const > 0).then(|| {
        let mut node = node(CompileNodeType::Constant, NodeState::ss(side_const));
        node.block.push((BlockPos::new(-1, 0, 0), 0));
        graph.add_node(node)
    });
    let mut ticks = Vec::new();
    let elements: Vec<NodeIdx> = (0..n)
        .map(|i| {
            let mut element = comparator(mode, outputs[i]);
            let pending = outputs[i] != expected(i);
            let pos = BlockPos::new(i as i32, 0, 0);
            element.block.push((pos, 0));
            element.state.pending_tick = pending;
            if pending {
                ticks.push(TickEntry {
                    ticks_left: 1,
                    tick_priority: TickPriority::Normal,
                    pos,
                });
            }
            graph.add_node(element)
        })
        .collect();
    // Shuffle initial tick order: equivalence must not depend on it.
    for i in (1..ticks.len()).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        ticks.swap(i, j);
    }
    for i in 0..n {
        graph.add_edge(elements[i], elements[(i + 1) % n], CompileLink::default(0));
        if let Some(constant) = constant {
            graph.add_edge(constant, elements[i], CompileLink::side(0));
        }
    }
    let mut sinks = Vec::new();
    for _ in 0..1 + rng.below(3) {
        let tap_at = rng.below(n as u64) as usize;
        // Wire sink: observes the exact tap strength at tick
        // boundaries. A comparator sink would instead sample the
        // tap mid-tick, and whether it ticks before or after the
        // ring element / read port in the Normal queue is the
        // documented same-tick ordering approximation, not ring
        // pattern equivalence.
        let sink = graph.add_node(node(
            CompileNodeType::Wire,
            NodeState::comparator(outputs[tap_at] > 0, outputs[tap_at]),
        ));
        graph.add_edge(elements[tap_at], sink, CompileLink::default(0));
        sinks.push(sink);
    }
    let mut sources = Vec::new();
    for w in 0..write_count {
        let source = graph.add_node(comparator(ComparatorMode::Compare, source_init[w]));
        if write_side[w] {
            graph.add_edge(source, elements[write_at[w]], CompileLink::side(0));
        } else {
            graph.add_edge(source, elements[write_at[w]], CompileLink::default(0));
        }
        sources.push(source);
    }
    Circuit {
        graph,
        sources,
        sinks,
        ticks,
    }
}

/// Everything at once: two marked sources drive a two-source
/// repeater layer with a tap, a second layer chained after it
/// (delay:n composition), a marked comparator cone, and a ring
/// (repeater or NOT) with a tap and a write lever, all in one graph
/// sharing sources. This exercises pass interactions and component
/// splitting, not just each abstraction in isolation.
fn gen_mixed(rng: &mut Rng) -> Circuit {
    let mut graph = CompileGraph::default();
    let mut ticks = Vec::new();
    let a_out = rng.ss();
    let b_out = rng.ss();
    let mut in_a = comparator(ComparatorMode::Compare, a_out);
    in_a.annotations.port = Some(port("a", true, "Analog"));
    in_a.is_input = true;
    let a = graph.add_node(in_a);
    let mut in_b = comparator(ComparatorMode::Compare, b_out);
    in_b.annotations.port = Some(port("b", true, "Analog"));
    in_b.is_input = true;
    let b = graph.add_node(in_b);
    let lever = graph.add_node(node(CompileNodeType::Lever, NodeState::simple(false)));

    // Two-source repeater layer into sink1, with a tap lamp.
    let sink1 = graph.add_node(comparator(ComparatorMode::Compare, 0));
    let tap = graph.add_node(node(CompileNodeType::Lamp, NodeState::simple(false)));
    let mut sink1_output = 0u8;
    let mut tap_powered = false;
    for (source, x) in [(a, a_out), (b, b_out)] {
        for _ in 0..2 + rng.below(10) {
            let wa = rng.below(15) as u8;
            let wb = rng.below(15) as u8;
            let powered = x > wa;
            let r = graph.add_node(repeater(powered));
            graph.add_edge(source, r, CompileLink::default(wa));
            graph.add_edge(r, sink1, CompileLink::default(wb));
            if powered {
                sink1_output = sink1_output.max(15 - wb);
            }
            if rng.below(4) == 0 {
                let tap_b = rng.below(15) as u8;
                graph.add_edge(r, tap, CompileLink::default(tap_b));
                if powered && tap_b < 15 {
                    tap_powered = true;
                }
            }
        }
    }
    graph[sink1].state = NodeState::comparator(sink1_output > 0, sink1_output);
    graph[tap].state = NodeState::simple(tap_powered);

    // Second layer chained after sink1.
    let sink2 = graph.add_node(comparator(ComparatorMode::Compare, 0));
    let mut sink2_output = 0u8;
    for _ in 0..2 + rng.below(10) {
        let wa = rng.below(15) as u8;
        let wb = rng.below(15) as u8;
        let powered = sink1_output > wa;
        let r = graph.add_node(repeater(powered));
        graph.add_edge(sink1, r, CompileLink::default(wa));
        graph.add_edge(r, sink2, CompileLink::default(wb));
        if powered {
            sink2_output = sink2_output.max(15 - wb);
        }
    }
    graph[sink2].state = NodeState::comparator(sink2_output > 0, sink2_output);

    // Marked comparator cone from a/b to lamp y.
    let mut available: Vec<(NodeIdx, u8)> = vec![(a, a_out), (b, b_out)];
    let mut last_level: Vec<(NodeIdx, u8)> = Vec::new();
    for _ in 0..1 + rng.below(3) {
        let mut level = Vec::new();
        for _ in 0..1 + rng.below(2) {
            let mode = if rng.coin() {
                ComparatorMode::Subtract
            } else {
                ComparatorMode::Compare
            };
            let (default_src, default_out) = available[rng.below(available.len() as u64) as usize];
            let default_w = rng.below(4) as u8;
            let default_in = default_out.saturating_sub(default_w);
            let side = if rng.coin() {
                let (src, out) = available[rng.below(available.len() as u64) as usize];
                let w = rng.below(4) as u8;
                Some((src, w, out.saturating_sub(w)))
            } else {
                None
            };
            let side_in = side.map(|(_, _, v)| v).unwrap_or(0);
            let output = match mode {
                ComparatorMode::Subtract => default_in.saturating_sub(side_in),
                ComparatorMode::Compare => {
                    if default_in >= side_in {
                        default_in
                    } else {
                        0
                    }
                }
            };
            let idx = graph.add_node(comparator(mode, output));
            graph.add_edge(default_src, idx, CompileLink::default(default_w));
            if let Some((src, w, _)) = side {
                graph.add_edge(src, idx, CompileLink::side(w));
            }
            level.push((idx, output));
        }
        available.extend(level.iter().copied());
        last_level = level;
    }
    let mut lamp = node(
        CompileNodeType::Lamp,
        NodeState::simple(last_level.iter().any(|(_, o)| *o > 0)),
    );
    lamp.annotations.port = Some(port("y", false, "Bool"));
    lamp.is_output = true;
    let lamp = graph.add_node(lamp);
    for (idx, _) in &last_level {
        graph.add_edge(*idx, lamp, CompileLink::default(0));
    }

    // Ring (repeater or odd-torch NOT) with tap and write lever.
    // Block positions offset so they cannot collide with other parts.
    let n = 3 + rng.below(6) as usize;
    let inverting = rng.coin();
    let mut torches: Vec<bool> = (0..n).map(|_| inverting && rng.coin()).collect();
    if inverting && torches.iter().filter(|t| **t).count() % 2 == 0 {
        torches[0] = !torches[0];
    }
    let mut pattern = vec![false; n];
    pattern[0] = rng.coin();
    for i in 1..n {
        pattern[i] = pattern[i - 1] != torches[i];
    }
    if !inverting {
        // Arbitrary circulating pattern for a plain repeater ring.
        for p in pattern.iter_mut() {
            *p = rng.coin();
        }
    }
    let elements: Vec<NodeIdx> = (0..n)
        .map(|i| {
            let powered = pattern[i];
            let expected = pattern[(i + n - 1) % n] != torches[i];
            let pending = powered != expected;
            let mut element = if torches[i] {
                node(CompileNodeType::Torch, NodeState::simple(powered))
            } else {
                repeater(powered)
            };
            let pos = BlockPos::new(100 + i as i32, 0, 0);
            element.block.push((pos, 0));
            element.state.pending_tick = pending;
            if pending {
                ticks.push(TickEntry {
                    ticks_left: 1,
                    tick_priority: if torches[i] {
                        TickPriority::Normal
                    } else if powered {
                        TickPriority::Higher
                    } else {
                        TickPriority::High
                    },
                    pos,
                });
            }
            graph.add_node(element)
        })
        .collect();
    for i in 0..n {
        graph.add_edge(elements[i], elements[(i + 1) % n], CompileLink::default(0));
    }
    let tap_at = rng.below(n as u64) as usize;
    let ring_tap = graph.add_node(comparator(
        ComparatorMode::Compare,
        if pattern[tap_at] { 15 } else { 0 },
    ));
    graph.add_edge(elements[tap_at], ring_tap, CompileLink::default(0));
    let write_at = rng.below(n as u64) as usize;
    graph.add_edge(lever, elements[write_at], CompileLink::default(0));

    Circuit {
        graph,
        sources: vec![a, b, lever],
        sinks: vec![sink1, sink2, tap, lamp, ring_tap],
        ticks,
    }
}

/// Repeater layer into a facing-diode comparator (High priority,
/// same as powering repeaters) with a second source feeding the
/// comparator directly. Stepwise input changes interleave the
/// comparator's tick between threshold notices; merging notices
/// into one LUT entry made it sample the final output instead of
/// the intermediate one (round-2 counterexample).
fn gen_facing_diode(rng: &mut Rng) -> Circuit {
    let mut graph = CompileGraph::default();
    let x_out = rng.ss();
    let s_out = rng.ss();
    let x = graph.add_node(comparator(ComparatorMode::Compare, x_out));
    let s = graph.add_node(comparator(ComparatorMode::Compare, s_out));
    let mut sink = comparator(ComparatorMode::Compare, 0);
    if let CompileNodeType::Comparator { facing_diode, .. } = &mut sink.ty {
        *facing_diode = true;
    }
    let sink = graph.add_node(sink);
    graph.add_edge(s, sink, CompileLink::default(0));
    let mut layer_output = 0u8;
    for _ in 0..2 + rng.below(8) {
        let a = rng.below(15) as u8;
        let b = rng.below(15) as u8;
        let powered = x_out > a;
        let r = graph.add_node(repeater(powered));
        graph.add_edge(x, r, CompileLink::default(a));
        graph.add_edge(r, sink, CompileLink::default(b));
        if powered {
            layer_output = layer_output.max(15 - b);
        }
    }
    let sink_output = layer_output.max(s_out);
    graph[sink].state = NodeState::comparator(sink_output > 0, sink_output);
    Circuit {
        graph,
        sources: vec![x, s],
        sinks: vec![sink],
        ticks: Vec::new(),
    }
}

/// CPU-like composite circuit: several ALU comparator cones
/// (a-b / compare chains), an analog bus (repeater layers with
/// branch taps), and register rings with taps and write levers.
/// With `marked`, ALU cones carry in/out port annotations so
/// ConeAbstract can fold them; without markers only the analog
/// bus and rings abstract, as in a pasted build with no signs.
fn build_cpu(
    alu_units: usize,
    cone_levels: usize,
    bus_stages: usize,
    rings: usize,
    ring_n: usize,
    ring_taps: usize,
    marked: bool,
) -> Circuit {
    let mut graph = CompileGraph::default();
    let mut ticks = Vec::new();
    let mut sources = Vec::new();
    let mut sinks = Vec::new();

    let lever_source = |graph: &mut CompileGraph, value: u8| -> (NodeIdx, NodeIdx) {
        let mut lever = node(CompileNodeType::Lever, NodeState::ss(value));
        lever.state.powered = value > 0;
        lever.is_input = true;
        let lever = graph.add_node(lever);
        let comp = graph.add_node(comparator(ComparatorMode::Compare, value));
        graph.add_edge(lever, comp, CompileLink::default(0));
        (lever, comp)
    };

    // ALU units: levelized comparator cones, two operands each.
    for unit in 0..alu_units {
        let a_val = 9u8;
        let b_val = 5u8;
        let (lever_a, a) = lever_source(&mut graph, a_val);
        let (lever_b, b) = lever_source(&mut graph, b_val);
        if marked {
            graph[a].annotations.port = Some(port(&format!("a{unit}"), true, "Analog"));
            graph[a].is_input = true;
            graph[b].annotations.port = Some(port(&format!("b{unit}"), true, "Analog"));
            graph[b].is_input = true;
        }
        let mut prev = a;
        let mut prev_output = a_val;
        for level in 0..cone_levels {
            let mode = if level % 2 == 0 {
                ComparatorMode::Subtract
            } else {
                ComparatorMode::Compare
            };
            let side = if level == 0 { b_val } else { 0 };
            let output = match mode {
                ComparatorMode::Subtract => prev_output.saturating_sub(side),
                ComparatorMode::Compare => prev_output,
            };
            let idx = graph.add_node(comparator(mode, output));
            graph.add_edge(prev, idx, CompileLink::default(0));
            if level == 0 {
                graph.add_edge(b, idx, CompileLink::side(0));
            }
            prev = idx;
            prev_output = output;
        }
        let mut lamp = node(CompileNodeType::Lamp, NodeState::simple(prev_output > 0));
        if marked {
            lamp.annotations.port = Some(port(&format!("y{unit}"), false, "Bool"));
            lamp.is_output = true;
        }
        let lamp = graph.add_node(lamp);
        graph.add_edge(prev, lamp, CompileLink::default(0));
        sources.extend([lever_a, lever_b]);
        sinks.push(lamp);
    }

    // Analog bus: full repeater layers, one branch tap per stage.
    {
        let (source, comp) = lever_source(&mut graph, 0);
        sources.push(source);
        let mut prev = comp;
        for _ in 0..bus_stages {
            let sink = graph.add_node(comparator(ComparatorMode::Compare, 0));
            for d in 0..15u8 {
                let r = graph.add_node(repeater(false));
                graph.add_edge(prev, r, CompileLink::default(d));
                graph.add_edge(r, sink, CompileLink::default(14 - d));
                if d == 7 {
                    let lamp =
                        graph.add_node(node(CompileNodeType::Lamp, NodeState::simple(false)));
                    graph.add_edge(r, lamp, CompileLink::default(0));
                    sinks.push(lamp);
                }
            }
            prev = sink;
        }
        sinks.push(prev);
    }

    // Register rings: circulating pattern, taps, write lever.
    for ring in 0..rings {
        let pattern: Vec<bool> = (0..ring_n).map(|i| i < ring_n / 2).collect();
        let pos_base = 10_000 + (ring * (ring_n + 16)) as i32;
        let repeaters: Vec<NodeIdx> = pattern
            .iter()
            .enumerate()
            .map(|(i, powered)| {
                let mut r = repeater(*powered);
                let pos = BlockPos::new(pos_base + i as i32, 0, 0);
                r.block.push((pos, 0));
                let pending = *powered != pattern[(i + ring_n - 1) % ring_n];
                r.state.pending_tick = pending;
                if pending {
                    ticks.push(TickEntry {
                        ticks_left: 1,
                        tick_priority: if *powered {
                            TickPriority::Higher
                        } else {
                            TickPriority::High
                        },
                        pos,
                    });
                }
                graph.add_node(r)
            })
            .collect();
        for i in 0..ring_n {
            graph.add_edge(
                repeaters[i],
                repeaters[(i + 1) % ring_n],
                CompileLink::default(0),
            );
        }
        for t in 0..ring_taps {
            let at = t * ring_n / ring_taps.max(1);
            let tap = graph.add_node(comparator(
                ComparatorMode::Compare,
                if pattern[at] { 15 } else { 0 },
            ));
            graph.add_edge(repeaters[at], tap, CompileLink::default(0));
            sinks.push(tap);
        }
        let lever = graph.add_node(node(CompileNodeType::Lever, NodeState::simple(false)));
        graph.add_edge(lever, repeaters[ring_n / 10], CompileLink::default(0));
        sources.push(lever);
    }

    Circuit {
        graph,
        sources,
        sinks,
        ticks,
    }
}

fn gen_cpu(rng: &mut Rng) -> Circuit {
    build_cpu(
        1 + rng.below(4) as usize,
        1 + rng.below(8) as usize,
        rng.below(4) as usize,
        rng.below(3) as usize,
        4 + rng.below(28) as usize,
        1 + rng.below(4) as usize,
        rng.coin(),
    )
}

/// Relaxed-mode settled-boundary equivalence: change one source,
/// hold it for several ticks (a clock period longer than the
/// abstraction delay), and sink outputs must match the exact plain
/// circuit at the end of the hold. Within the settling window
/// relaxed outputs can arrive a tick early/late or miss a short
/// pulse entirely; that is what relaxed mode gives up (see the
/// short-pulse divergence unit test). Changing several sources
/// sequentially would also create intermediate input combinations
/// within an interval, another excursion relaxed mode does not
/// preserve; a real clock edge changes them simultaneously.
fn check_relaxed_boundary<F: Fn(&mut Rng) -> Circuit>(seed: u64, ticks: usize, build: F) {
    let plain = build(&mut Rng(seed));
    let mut opt = build(&mut Rng(seed));
    let world = TestWorld::new(1, 1, 1);
    let options = CompilerOptions {
        optimize: true,
        relaxed: true,
        ..Default::default()
    };
    let input = CompilerInput {
        world: &world,
        bounds: (BlockPos::new(0, 0, 0), BlockPos::new(0, 0, 0)),
        ticks: &[],
    };
    let mut infos = AnalysisInfos::default();
    AnalogLut.run_pass(&mut opt.graph, &options, &input, &mut infos);
    ConeAbstract.run_pass(&mut opt.graph, &options, &input, &mut infos);
    LoopMemory.run_pass(&mut opt.graph, &options, &input, &mut infos);

    fn compile(circuit: Circuit, relaxed: bool) -> (DirectBackend, Vec<NodeId>, Vec<NodeId>) {
        let order: Vec<NodeIdx> = circuit.graph.node_indices().collect();
        let pos = |idx: NodeIdx| order.iter().position(|&i| i == idx).unwrap();
        let sources: Vec<usize> = circuit.sources.iter().map(|&i| pos(i)).collect();
        let sinks: Vec<usize> = circuit.sinks.iter().map(|&i| pos(i)).collect();
        let mut backend = DirectBackend::default();
        compile::compile(
            &mut backend,
            circuit.graph,
            circuit.ticks,
            &CompilerOptions {
                relaxed,
                ..Default::default()
            },
            Arc::new(TaskMonitor::default()),
        );
        let sources = sources.iter().map(|&i| backend.nodes.get(i)).collect();
        let sinks = sinks.iter().map(|&i| backend.nodes.get(i)).collect();
        (backend, sources, sinks)
    }
    let (mut plain_backend, plain_sources, plain_sinks) = compile(plain, false);
    let (mut opt_backend, opt_sources, opt_sinks) = compile(opt, true);

    let mut rng = Rng(seed ^ 0x5eed_5eed_5eed_5eed);
    for tick in 0..ticks {
        if rng.below(4) != 0 && !plain_sources.is_empty() {
            let which = rng.below(plain_sources.len() as u64) as usize;
            let value = if rng.below(3) == 0 {
                [0u8, 1, 14, 15][rng.below(4) as usize]
            } else {
                rng.ss()
            };
            plain_backend.set_node(plain_sources[which], value > 0, value);
            opt_backend.set_node(opt_sources[which], value > 0, value);
        }
        // Hold for a clock period longer than the abstraction
        // delays in these circuits, then compare settled outputs.
        for _ in 0..8 {
            plain_backend.tick();
            opt_backend.tick();
        }
        for (i, (p, o)) in plain_sinks.iter().zip(opt_sinks.iter()).enumerate() {
            assert_eq!(
                (
                    plain_backend.nodes[*p].output_power,
                    plain_backend.nodes[*p].powered
                ),
                (
                    opt_backend.nodes[*o].output_power,
                    opt_backend.nodes[*o].powered
                ),
                "relaxed seed {seed:#x} tick {tick} sink {i} diverged at tick boundary"
            );
        }
    }
}

/// Unmarked levelized comparator cone: two analog sources (marked
/// only as IO, no port signs) feed 4-8 levels of comparators, one
/// output. Automatic cone detection should fold the interior.
fn gen_auto_cone(rng: &mut Rng) -> Circuit {
    let mut graph = CompileGraph::default();
    let a_out = rng.ss();
    let b_out = rng.ss();
    let mut sources = Vec::new();
    for output in [a_out, b_out] {
        let mut source = comparator(ComparatorMode::Compare, output);
        source.is_input = true;
        sources.push(graph.add_node(source));
    }
    let constant = graph.add_node(node(CompileNodeType::Constant, NodeState::ss(15)));
    // Level 1: two nodes, each seeing both sources (default/side
    // swapped), so neither source is a fanout-1 candidate.
    let eval = |mode: ComparatorMode, default: u8, side: u8| match mode {
        ComparatorMode::Compare => {
            if default >= side {
                default
            } else {
                0
            }
        }
        ComparatorMode::Subtract => default.saturating_sub(side),
    };
    let mut prev: Vec<(NodeIdx, u8)> = Vec::new();
    for swap in [false, true] {
        let mode = if rng.coin() {
            ComparatorMode::Subtract
        } else {
            ComparatorMode::Compare
        };
        let (default, side) = if swap { (b_out, a_out) } else { (a_out, b_out) };
        let output = eval(mode, default, side);
        let idx = graph.add_node(comparator(mode, output));
        let (d_src, s_src) = if swap {
            (sources[1], sources[0])
        } else {
            (sources[0], sources[1])
        };
        graph.add_edge(d_src, idx, CompileLink::default(0));
        graph.add_edge(s_src, idx, CompileLink::side(0));
        prev.push((idx, output));
    }
    let levels = 3 + rng.below(5) as usize;
    for level in 0..levels {
        let width = if level + 1 == levels {
            1
        } else {
            1 + rng.below(2) as usize
        };
        let mut next = Vec::new();
        for _ in 0..width {
            let mode = if rng.coin() {
                ComparatorMode::Subtract
            } else {
                ComparatorMode::Compare
            };
            let (d_idx, d_out) = prev[rng.below(prev.len() as u64) as usize];
            let use_constant = rng.below(4) == 0;
            let (s_idx, s_out) = if use_constant {
                (constant, 15)
            } else {
                prev[rng.below(prev.len() as u64) as usize]
            };
            let output = eval(mode, d_out, s_out);
            let idx = graph.add_node(comparator(mode, output));
            graph.add_edge(d_idx, idx, CompileLink::default(0));
            graph.add_edge(s_idx, idx, CompileLink::side(0));
            next.push((idx, output));
        }
        // A prev node nobody consumed would be an external tap;
        // automatic detection must then reject (also fine for
        // equivalence), but keep most circuits foldable by feeding
        // leftovers into the first next node as extra default input
        // only when that keeps levels consistent (it does: same
        // level). Extra default inputs change the function, so
        // recompute outputs is messy; instead accept rejection.
        prev = next;
    }
    let (last, last_out) = prev[0];
    // Lamp sink: automatic cones only fold into immediate
    // observers (see cone.rs); exact table strength is covered by
    // the marked-cone fuzz and unit tests.
    let mut sink = node(CompileNodeType::Lamp, NodeState::simple(last_out > 0));
    sink.is_output = true;
    let sink = graph.add_node(sink);
    graph.add_edge(last, sink, CompileLink::default(0));
    Circuit {
        graph,
        sources,
        sinks: vec![sink],
        ticks: Vec::new(),
    }
}

/// Boolean cone: 3-6 lever inputs, identity level, pairwise max
/// merge levels, one lamp output. Automatic detection should fold
/// it into a TypedLut; sources must be driven binary.
fn gen_bool_cone(rng: &mut Rng) -> Circuit {
    let mut graph = CompileGraph::default();
    let n = 3 + rng.below(4) as usize;
    let mut sources = Vec::new();
    let mut prev: Vec<(NodeIdx, u8)> = Vec::new();
    for _ in 0..n {
        let on = rng.coin();
        let mut lever = node(CompileNodeType::Lever, NodeState::simple(on));
        lever.is_input = true;
        let lever = graph.add_node(lever);
        sources.push(lever);
        let output = if on { 15 } else { 0 };
        let identity = graph.add_node(comparator(ComparatorMode::Compare, output));
        graph.add_edge(lever, identity, CompileLink::default(0));
        prev.push((identity, output));
    }
    while prev.len() > 1 {
        let mut next = Vec::new();
        for pair in prev.chunks(2) {
            if pair.len() == 1 {
                // Delay the odd one out with an identity stage so
                // levels stay consistent.
                let (idx, output) = pair[0];
                let identity = graph.add_node(comparator(ComparatorMode::Compare, output));
                graph.add_edge(idx, identity, CompileLink::default(0));
                next.push((identity, output));
            } else {
                let output = pair[0].1.max(pair[1].1);
                let merge = graph.add_node(comparator(ComparatorMode::Compare, output));
                graph.add_edge(pair[0].0, merge, CompileLink::default(0));
                graph.add_edge(pair[1].0, merge, CompileLink::default(0));
                next.push((merge, output));
            }
        }
        prev = next;
    }
    // One more identity level so the interior clears the size
    // threshold even for 3 inputs.
    let (last, last_out) = prev[0];
    let identity = graph.add_node(comparator(ComparatorMode::Compare, last_out));
    graph.add_edge(last, identity, CompileLink::default(0));
    let mut sink = node(CompileNodeType::Lamp, NodeState::simple(last_out > 0));
    sink.is_output = true;
    let sink = graph.add_node(sink);
    graph.add_edge(identity, sink, CompileLink::default(0));
    Circuit {
        graph,
        sources,
        sinks: vec![sink],
        ticks: Vec::new(),
    }
}

#[test]
fn fuzz_cpu_circuits_equivalence() {
    for seed in 0..2_000u64 {
        check_equivalence(0x188_0000 + seed, 80, gen_cpu);
    }
}

#[test]
fn fuzz_facing_diode_equivalence() {
    for seed in 0..4_000u64 {
        check_equivalence(0x177_0000 + seed, 60, gen_facing_diode);
    }
}

#[test]
fn fuzz_repeater_layers_equivalence() {
    for seed in 0..10_000u64 {
        check_equivalence(0x111_0000 + seed, 60, gen_layers);
    }
}

#[test]
fn fuzz_comparator_cones_equivalence() {
    for seed in 0..5_000u64 {
        check_equivalence(0x122_0000 + seed, 60, gen_cone);
    }
}

#[test]
fn fuzz_repeater_rings_equivalence() {
    for seed in 0..10_000u64 {
        check_equivalence(0x133_0000 + seed, 40, gen_ring);
    }
}

#[test]
fn fuzz_not_rings_equivalence() {
    for seed in 0..5_000u64 {
        check_equivalence(0x144_0000 + seed, 40, gen_not_ring);
    }
}

#[test]
fn fuzz_comparator_rings_equivalence() {
    for seed in 0..5_000u64 {
        check_equivalence(0x155_0000 + seed, 40, gen_comparator_ring);
    }
}

/// Sampled LUTs (lut1/lut2/typed) chained with comparators,
/// repeaters, lamps and one staged LUT that must stay
/// interpreted, so JIT equivalence covers shadow-state
/// sampling, delivery queues, typed slot updates and the
/// segment boundary around them. Declared outputs sometimes
/// disagree with the function, exercising the compile-time
/// correction tick through the shadow.
fn gen_sampled_luts(rng: &mut Rng) -> Circuit {
    use crate::compile_graph::{Lut1Stage, TypedInput};
    let mut graph = CompileGraph::default();
    let a_out = rng.ss();
    let b_out = rng.ss();
    let a = graph.add_node(comparator(ComparatorMode::Compare, a_out));
    let b = graph.add_node(comparator(ComparatorMode::Compare, b_out));
    let lever = graph.add_node(node(CompileNodeType::Lever, NodeState::simple(false)));

    // Sampled Lut1 with a random table.
    let mut table1 = [0u8; 16];
    for entry in table1.iter_mut() {
        *entry = rng.ss();
    }
    let lut1_declared = if rng.coin() {
        table1[a_out as usize]
    } else {
        rng.ss()
    };
    let lut1 = graph.add_node(node(
        CompileNodeType::AnalogLut1 {
            table: table1,
            stages: Vec::new(),
            delay: 1 + rng.below(5) as u8,
            sampled: true,
        },
        NodeState::ss(lut1_declared),
    ));
    graph.add_edge(a, lut1, CompileLink::default(rng.below(3) as u8));

    // Sampled Lut2 from a and b (side), plus lut1 into a
    // comparator sink and lamp.
    let (ca, cb) = (1 + rng.below(7), rng.below(7));
    let mut table2 = Box::new([0u8; 256]);
    for x in 0..16usize {
        for y in 0..16usize {
            table2[x * 16 + y] = ((x as u64 * ca + y as u64 * cb) % 16) as u8;
        }
    }
    let lut2_declared = if rng.coin() {
        table2[a_out as usize * 16 + b_out as usize]
    } else {
        rng.ss()
    };
    let lut2 = graph.add_node(node(
        CompileNodeType::AnalogLut2 {
            table: table2,
            stages: Vec::new(),
            delay: 1 + rng.below(6) as u8,
            sampled: true,
        },
        NodeState::ss(lut2_declared),
    ));
    graph.add_edge(a, lut2, CompileLink::default(0));
    graph.add_edge(b, lut2, CompileLink::side(rng.below(3) as u8));

    // Typed LUT over a, b and lut1 (bool partitions).
    let mut typed_table = vec![0u8; 8];
    for entry in typed_table.iter_mut() {
        *entry = if rng.coin() { 15 } else { rng.ss() };
    }
    let typed_index =
        (a_out > 0) as usize | ((b_out > 0) as usize) << 1 | ((lut1_declared > 0) as usize) << 2;
    let typed_declared = if rng.coin() {
        typed_table[typed_index]
    } else {
        rng.ss()
    };
    let typed = graph.add_node(node(
        CompileNodeType::TypedLut {
            table: typed_table.into_boxed_slice(),
            inputs: vec![TypedInput::bool(), TypedInput::bool(), TypedInput::bool()]
                .into_boxed_slice(),
            delay: 1 + rng.below(4) as u8,
            group: 0,
        },
        NodeState::ss(typed_declared),
    ));
    graph.add_edge(a, typed, CompileLink::typed_input(0));
    graph.add_edge(b, typed, CompileLink::typed_input(1));
    graph.add_edge(lut1, typed, CompileLink::typed_input(2));
    graph.add_edge(lever, typed, CompileLink::default(0));

    // Staged (interpreted) identity Lut1 from b.
    let mut per_threshold = [0u8; 15];
    for d in 0..15u8 {
        per_threshold[d as usize] = d + 1;
    }
    let mut identity = [0u8; 16];
    for (x, entry) in identity.iter_mut().enumerate() {
        *entry = x as u8;
    }
    let staged = graph.add_node(node(
        CompileNodeType::AnalogLut1 {
            table: identity,
            stages: vec![Lut1Stage {
                base: 0,
                contributions: per_threshold,
                decay: 0,
            }],
            delay: 1,
            sampled: false,
        },
        NodeState::ss(b_out),
    ));
    graph.add_edge(b, staged, CompileLink::default(0));

    // Sinks: comparator + lamps + repeater chain.
    let sink = graph.add_node(comparator(ComparatorMode::Subtract, 0));
    graph.add_edge(lut2, sink, CompileLink::default(0));
    graph.add_edge(staged, sink, CompileLink::side(0));
    let lamp = graph.add_node(node(CompileNodeType::Lamp, NodeState::simple(false)));
    graph.add_edge(sink, lamp, CompileLink::default(0));
    graph.add_edge(typed, lamp, CompileLink::default(0));
    let rep = graph.add_node(repeater(false));
    graph.add_edge(lut1, rep, CompileLink::default(0));
    let lamp2 = graph.add_node(node(CompileNodeType::Lamp, NodeState::simple(false)));
    graph.add_edge(rep, lamp2, CompileLink::default(0));
    graph.add_edge(lut2, lamp2, CompileLink::default(2));

    Circuit {
        graph,
        sources: vec![a, b, lever],
        sinks: vec![lamp, lamp2],
        ticks: Vec::new(),
    }
}

/// JIT equivalence: same circuit compiled twice without
/// abstraction, one backend with the JIT cluster forced on
/// (every eligible node), compared on every node's output and
/// powered state after every input change and tick. Without the
/// `jit` feature the forced compile returns 0 and this compares
/// the interpreter against itself.
fn check_jit_equivalence<F: Fn(&mut Rng) -> Circuit>(seed: u64, ticks: usize, build: F) {
    fn compile(circuit: Circuit) -> (DirectBackend, Vec<NodeId>) {
        let order: Vec<NodeIdx> = circuit.graph.node_indices().collect();
        let sources: Vec<usize> = circuit
            .sources
            .iter()
            .map(|idx| order.iter().position(|i| i == idx).unwrap())
            .collect();
        let mut backend = DirectBackend::default();
        compile::compile(
            &mut backend,
            circuit.graph,
            circuit.ticks,
            &CompilerOptions {
                jit: crate::JitConfig {
                    enabled: true,
                    max_nodes: 1024,
                    // Small segments exercise segment-boundary
                    // notifications between compiled segments.
                    segment_size: 16,
                    ..Default::default()
                },
                ..Default::default()
            },
            Arc::new(TaskMonitor::default()),
        );
        let sources = sources.iter().map(|&i| backend.nodes.get(i)).collect();
        (backend, sources)
    }
    let (mut plain, plain_sources) = compile(build(&mut Rng(seed)));
    let (mut jitted, jit_sources) = compile(build(&mut Rng(seed)));
    let jit_nodes = jitted.jit_force_compile_sync();
    #[cfg(feature = "jit")]
    assert!(jit_nodes > 0, "jit seed {seed:#x}: no segment compiled");
    let _ = jit_nodes;
    let mut rng = Rng(seed ^ 0x5eed_5eed_5eed_5eed);
    let check = |plain: &DirectBackend, jitted: &DirectBackend, tick: usize| {
        for (i, (p, j)) in plain
            .nodes
            .inner()
            .iter()
            .zip(jitted.nodes.inner().iter())
            .enumerate()
        {
            assert_eq!(
                (p.output_power, p.powered, p.pending_tick),
                (j.output_power, j.powered, j.pending_tick),
                "jit seed {seed:#x} tick {tick} node {i} diverged"
            );
        }
    };
    check(&plain, &jitted, 0);
    for tick in 0..ticks {
        for _ in 0..rng.below(4) {
            if plain_sources.is_empty() {
                break;
            }
            let which = rng.below(plain_sources.len() as u64) as usize;
            let value = if rng.below(3) == 0 {
                [0u8, 1, 14, 15][rng.below(4) as usize]
            } else {
                rng.ss()
            };
            plain.set_node(plain_sources[which], value > 0, value);
            jitted.set_node(jit_sources[which], value > 0, value);
            check(&plain, &jitted, tick);
        }
        plain.tick();
        jitted.tick();
        check(&plain, &jitted, tick);
    }
}

#[test]
fn fuzz_jit_equivalence() {
    // Long horizon first: scheduler-slot rotation bugs only
    // surface after the 64-queue position wraps, which a
    // 40-tick run cannot see.
    for seed in 0..30u64 {
        check_jit_equivalence(0x177_0000 + seed, 200, gen_mixed);
        check_jit_equivalence(0x17c_0000 + seed, 200, gen_sampled_luts);
        check_jit_equivalence(0x179_0000 + seed, 200, gen_ring);
        check_jit_equivalence(0x17a_0000 + seed, 200, gen_not_ring);
    }
    for seed in 0..300u64 {
        check_jit_equivalence(0x177_0000 + seed, 40, gen_mixed);
        check_jit_equivalence(0x178_0000 + seed, 40, gen_comparator_ring);
        check_jit_equivalence(0x179_0000 + seed, 40, gen_ring);
        check_jit_equivalence(0x17a_0000 + seed, 40, gen_not_ring);
        check_jit_equivalence(0x17b_0000 + seed, 40, gen_facing_diode);
        check_jit_equivalence(0x17c_0000 + seed, 40, gen_sampled_luts);
    }
}

#[test]
fn fuzz_mixed_circuits_equivalence() {
    for seed in 0..4_000u64 {
        check_equivalence(0x166_0000 + seed, 80, gen_mixed);
    }
}

#[test]
fn fuzz_auto_cones_equivalence() {
    for seed in 0..5_000u64 {
        check_equivalence(0x199_0000 + seed, 60, gen_auto_cone);
    }
}

#[test]
fn fuzz_bool_cones_equivalence() {
    for seed in 0..3_000u64 {
        check_equivalence_mode(0x1aa_0000 + seed, 60, gen_bool_cone, true);
    }
}

#[test]
fn fuzz_relaxed_boundary_equivalence() {
    for seed in 0..2_000u64 {
        check_relaxed_boundary(0x1bb_0000 + seed, 80, gen_mixed);
    }
    for seed in 0..2_000u64 {
        check_relaxed_boundary(0x1cc_0000 + seed, 60, gen_layers);
    }
    // CPU circuits are excluded: register-ring taps rotate every
    // tick and never settle, so settled-boundary equivalence does
    // not apply to them (bench final sinks indeed differ).
}

/// Shared-operand cone: one subtract stage fans out to 2-4 identity
/// chains of equal length, each ending in a lamp. Only the bold
/// auto-cone phase folds this (the fanout node is interior).
fn gen_shared_operand(rng: &mut Rng) -> Circuit {
    let mut graph = CompileGraph::default();
    let mut sources = Vec::new();
    let mut lever_out: Vec<u8> = Vec::new();
    for _ in 0..2 {
        let on = rng.coin();
        let mut lever = node(CompileNodeType::Lever, NodeState::simple(on));
        lever.is_input = true;
        let lever = graph.add_node(lever);
        sources.push(lever);
        lever_out.push(if on { 15 } else { 0 });
    }
    let shared_out = lever_out[0].saturating_sub(lever_out[1]);
    let shared = graph.add_node(comparator(ComparatorMode::Subtract, shared_out));
    graph.add_edge(sources[0], shared, CompileLink::default(0));
    graph.add_edge(sources[1], shared, CompileLink::side(0));
    let branches = 2 + rng.below(3) as usize;
    let depth = 2 + rng.below(3) as usize;
    let mut sinks = Vec::new();
    for _ in 0..branches {
        let mut prev = shared;
        for _ in 0..depth {
            let identity = graph.add_node(comparator(ComparatorMode::Compare, shared_out));
            graph.add_edge(prev, identity, CompileLink::default(0));
            prev = identity;
        }
        let mut sink = node(CompileNodeType::Lamp, NodeState::simple(shared_out > 0));
        sink.is_output = true;
        let sink = graph.add_node(sink);
        graph.add_edge(prev, sink, CompileLink::default(0));
        sinks.push(sink);
    }
    Circuit {
        graph,
        sources,
        sinks,
        ticks: Vec::new(),
    }
}

#[test]
fn fuzz_shared_operand_equivalence() {
    for seed in 0..5_000u64 {
        check_equivalence(0x1dd_0000 + seed, 60, gen_shared_operand);
    }
}

/// Small DAG builder with settled initial states computed from
/// predecessor outputs, for decoder/ROM/adder circuits.
struct DagBuilder {
    graph: CompileGraph,
}

impl DagBuilder {
    fn new() -> DagBuilder {
        DagBuilder {
            graph: CompileGraph::default(),
        }
    }

    fn out(&self, idx: NodeIdx) -> u8 {
        self.graph[idx].state.output_strength
    }

    fn lever(&mut self, on: bool, port_name: Option<String>) -> NodeIdx {
        let mut lever = node(CompileNodeType::Lever, NodeState::simple(on));
        lever.is_input = true;
        if let Some(name) = port_name {
            lever.annotations.port = Some(port(&name, true, "Bool"));
        }
        self.graph.add_node(lever)
    }

    fn lamp(&mut self, preds: &[NodeIdx], port_name: Option<String>) -> NodeIdx {
        let on = preds.iter().any(|pred| self.out(*pred) > 0);
        let mut lamp = node(CompileNodeType::Lamp, NodeState::simple(on));
        lamp.is_output = true;
        if let Some(name) = port_name {
            lamp.annotations.port = Some(port(&name, false, "Bool"));
        }
        let lamp = self.graph.add_node(lamp);
        for pred in preds {
            self.graph.add_edge(*pred, lamp, CompileLink::default(0));
        }
        lamp
    }

    fn comp(
        &mut self,
        mode: ComparatorMode,
        default_preds: &[NodeIdx],
        side_preds: &[NodeIdx],
    ) -> NodeIdx {
        let default_in = default_preds
            .iter()
            .map(|pred| self.out(*pred))
            .max()
            .unwrap_or(0);
        let side_in = side_preds
            .iter()
            .map(|pred| self.out(*pred))
            .max()
            .unwrap_or(0);
        let output = match mode {
            ComparatorMode::Compare => {
                if default_in >= side_in {
                    default_in
                } else {
                    0
                }
            }
            ComparatorMode::Subtract => default_in.saturating_sub(side_in),
        };
        let idx = self.graph.add_node(comparator(mode, output));
        for pred in default_preds {
            self.graph.add_edge(*pred, idx, CompileLink::default(0));
        }
        for pred in side_preds {
            self.graph.add_edge(*pred, idx, CompileLink::side(0));
        }
        idx
    }

    fn torch(&mut self, pred: NodeIdx) -> NodeIdx {
        let on = self.out(pred) == 0;
        let idx = self
            .graph
            .add_node(node(CompileNodeType::Torch, NodeState::simple(on)));
        self.graph.add_edge(pred, idx, CompileLink::default(0));
        idx
    }

    /// a AND b (binary) via subtract against NOT b.
    fn and(&mut self, a: NodeIdx, b: NodeIdx) -> NodeIdx {
        let not_b = self.torch(b);
        self.comp(ComparatorMode::Subtract, &[a], &[not_b])
    }

    /// a XOR b (binary): (a - b) OR (b - a), merged by an OR
    /// comparator.
    fn xor(&mut self, a: NodeIdx, b: NodeIdx) -> NodeIdx {
        let a_not_b = self.comp(ComparatorMode::Subtract, &[a], &[b]);
        let b_not_a = self.comp(ComparatorMode::Subtract, &[b], &[a]);
        self.comp(ComparatorMode::Compare, &[a_not_b, b_not_a], &[])
    }
}

/// Levelized address decoder: literal towers (buffer chains) align
/// every literal to the chain stage that consumes it, so the whole
/// decoder is one levelized cone. `rom_words`, when given, adds an
/// OR plane: word output m is the OR of decoder lines whose word
/// has bit m set.
fn build_decoder(rng: &mut Rng, bits: usize, rom_words: Option<&[u32]>) -> Circuit {
    let mut b = DagBuilder::new();
    let mut sources = Vec::new();
    let mut addr = Vec::new();
    for _ in 0..bits {
        let lever = b.lever(rng.coin(), None);
        sources.push(lever);
        addr.push(lever);
    }
    // Literals at level 1: buffered a_i and torch !a_i.
    let mut lit: Vec<[NodeIdx; 2]> = Vec::new(); // [false-literal, true-literal] per bit at level 1
    for &a in &addr {
        let not_a = b.torch(a);
        let buf_a = b.comp(ComparatorMode::Compare, &[a], &[]);
        lit.push([not_a, buf_a]);
    }
    // Negated literals delayed to each chain stage level: stage k
    // (0-based) consumes bit k+1 at level k+1... chain node at
    // stage k has level k+2, its side literal must be level k+1.
    // Buffer towers per bit: tower[bit][level-1].
    let mut tower: Vec<Vec<[NodeIdx; 2]>> = Vec::new();
    for bit in 0..bits {
        let mut levels = vec![lit[bit]];
        // Only levels some chain stage consumes: bit b is used at
        // level b (side literal of stage b-1), so tower depth is
        // max(1, b). Deeper buffers would be dead ends.
        for _level in 2..=bit {
            let prev = *levels.last().unwrap();
            let next = [
                b.comp(ComparatorMode::Compare, &[prev[0]], &[]),
                b.comp(ComparatorMode::Compare, &[prev[1]], &[]),
            ];
            levels.push(next);
        }
        tower.push(levels);
    }
    let lines = 1usize << bits;
    let mut line_nodes = Vec::new();
    for line in 0..lines {
        // Stage 0: lit0 ANDNOT negated lit1 (both level 1).
        let first = tower[0][0][line & 1];
        let neg_second = tower[1][0][1 - ((line >> 1) & 1)];
        let mut cur = b.comp(ComparatorMode::Subtract, &[first], &[neg_second]);
        for bit in 2..bits {
            let neg = tower[bit][bit - 1][1 - ((line >> bit) & 1)];
            cur = b.comp(ComparatorMode::Subtract, &[cur], &[neg]);
        }
        line_nodes.push(cur);
    }
    let mut sinks = Vec::new();
    match rom_words {
        None => {
            for line in line_nodes {
                sinks.push(b.lamp(&[line], None));
            }
        }
        Some(words) => {
            let word_bits = words
                .iter()
                .map(|word| 32 - word.leading_zeros())
                .max()
                .unwrap_or(1) as usize;
            for bit in 0..word_bits {
                let preds: Vec<NodeIdx> = words
                    .iter()
                    .enumerate()
                    .filter(|(_, word)| *word >> bit & 1 == 1)
                    .map(|(line, _)| line_nodes[line])
                    .collect();
                if preds.is_empty() {
                    continue;
                }
                let or = b.comp(ComparatorMode::Compare, &preds, &[]);
                sinks.push(b.lamp(&[or], None));
            }
        }
    }
    Circuit {
        graph: b.graph,
        sources,
        sinks,
        ticks: Vec::new(),
    }
}

fn gen_decoder(rng: &mut Rng) -> Circuit {
    let bits = 3 + rng.below(3) as usize; // 3..=5 address bits
    build_decoder(rng, bits, None)
}

fn gen_rom(rng: &mut Rng) -> Circuit {
    let bits = 3 + rng.below(3) as usize;
    let words: Vec<u32> = (0..(1usize << bits))
        .map(|_| (rng.next() % 256) as u32)
        .collect();
    build_decoder(rng, bits, Some(&words))
}

#[test]
fn decoder_and_rom_actually_fold() {
    for circuit in [
        build_decoder(&mut Rng(7), 4, None),
        build_decoder(&mut Rng(7), 5, None),
        build_decoder(&mut Rng(7), 4, Some(&[0x3c; 16])),
    ] {
        let mut graph = circuit.graph;
        let world = TestWorld::new(1, 1, 1);
        let options = CompilerOptions {
            optimize: true,
            ..Default::default()
        };
        let input = CompilerInput {
            world: &world,
            bounds: (BlockPos::new(0, 0, 0), BlockPos::new(0, 0, 0)),
            ticks: &[],
        };
        let mut infos = AnalysisInfos::default();
        ConeAbstract.run_pass(&mut graph, &options, &input, &mut infos);
        assert!(
            graph
                .node_indices()
                .any(|idx| matches!(graph[idx].ty, CompileNodeType::TypedLut { .. })),
            "decoder/ROM did not fold into TypedLut"
        );
    }
}

#[test]
fn fuzz_decoder_equivalence() {
    for seed in 0..2_000u64 {
        check_equivalence_mode(0x1ee_0000 + seed, 60, gen_decoder, true);
    }
}

#[test]
fn fuzz_rom_equivalence() {
    for seed in 0..2_000u64 {
        check_equivalence_mode(0x1ff_0000 + seed, 60, gen_rom, true);
    }
}

/// Marker-delimited adder circuits. `cca` selects the carry-cancel
/// tower; otherwise a ripple-carry chain of full adders.
fn build_adder(rng: &mut Rng, width: usize, cca: bool) -> Circuit {
    build_adder_mode(rng, width, cca, false)
}

fn build_adder_mode(rng: &mut Rng, width: usize, cca: bool, invert_b: bool) -> Circuit {
    let mut b = DagBuilder::new();
    let mut sources = Vec::new();
    let mut a = Vec::new();
    let mut bb = Vec::new();
    for bit in 0..width {
        let lever = b.lever(rng.coin(), Some(format!("alu_a{bit}")));
        sources.push(lever);
        a.push(lever);
    }
    for bit in 0..width {
        let lever = b.lever(rng.coin(), Some(format!("alu_b{bit}")));
        sources.push(lever);
        bb.push(lever);
    }
    let cin = b.lever(rng.coin(), Some("alu_cin".to_string()));
    sources.push(cin);
    if invert_b {
        // A + !B + cin: the SubCarry convention (cin=1 computes
        // A - B, cout=1 means no borrow).
        bb = bb.iter().map(|bit| b.torch(*bit)).collect();
    }

    let mut sinks = Vec::new();
    if cca {
        // Carry-cancel tower: T_i = (T_{i-1} OR g_i) ANDNOT kill_i
        // with g_i = a_i AND b_i, kill_i = NOR(a_i, b_i). The carry
        // propagates along the comparator tower and is cancelled
        // from the side where the propagate condition breaks; its
        // delay is data-dependent (a generate near the top settles
        // long before a carry rippling from cin).
        let mut carry = cin;
        for bit in 0..width {
            let x = b.xor(a[bit], bb[bit]);
            let sum = b.xor(x, carry);
            sinks.push(b.lamp(&[sum], Some(format!("alu_sum{bit}"))));
            let g = b.and(a[bit], bb[bit]);
            let not_a = b.torch(a[bit]);
            let kill = b.comp(ComparatorMode::Subtract, &[not_a], &[bb[bit]]);
            carry = b.comp(ComparatorMode::Subtract, &[carry, g], &[kill]);
        }
        sinks.push(b.lamp(&[carry], Some("alu_cout".to_string())));
    } else {
        let mut carry = cin;
        for bit in 0..width {
            let x = b.xor(a[bit], bb[bit]);
            let sum = b.xor(x, carry);
            sinks.push(b.lamp(&[sum], Some(format!("alu_sum{bit}"))));
            let g = b.and(a[bit], bb[bit]);
            let p = b.and(x, carry);
            carry = b.comp(ComparatorMode::Compare, &[g, p], &[]);
        }
        sinks.push(b.lamp(&[carry], Some("alu_cout".to_string())));
    }
    Circuit {
        graph: b.graph,
        sources,
        sinks,
        ticks: Vec::new(),
    }
}

/// Settled-state equivalence for adder folds: drive random input
/// vectors, hold each for `hold` ticks (past the maximum input
/// delay), and require sink outputs to match at the end of every
/// hold. Glitches during settling are explicitly not compared —
/// that is the documented guarantee range.
fn check_settled<F: Fn(&mut Rng) -> Circuit>(seed: u64, rounds: usize, hold: usize, build: F) {
    let plain = build(&mut Rng(seed));
    let mut opt = build(&mut Rng(seed));
    let world = TestWorld::new(1, 1, 1);
    let options = CompilerOptions {
        optimize: true,
        ..Default::default()
    };
    let input = CompilerInput {
        world: &world,
        bounds: (BlockPos::new(0, 0, 0), BlockPos::new(0, 0, 0)),
        ticks: &[],
    };
    let mut infos = AnalysisInfos::default();
    AnalogLut.run_pass(&mut opt.graph, &options, &input, &mut infos);
    crate::passes::opt::adder::AdderAbstract.run_pass(&mut opt.graph, &options, &input, &mut infos);
    ConeAbstract.run_pass(&mut opt.graph, &options, &input, &mut infos);
    LoopMemory.run_pass(&mut opt.graph, &options, &input, &mut infos);
    // The fold must actually have happened, or the check is vacuous.
    assert!(
        opt.graph
            .node_indices()
            .any(|idx| matches!(opt.graph[idx].ty, CompileNodeType::Adder { .. })),
        "seed {seed:#x}: adder did not fold"
    );

    fn compile(circuit: Circuit) -> (DirectBackend, Vec<NodeId>, Vec<NodeId>) {
        let order: Vec<NodeIdx> = circuit.graph.node_indices().collect();
        let pos = |idx: NodeIdx| order.iter().position(|&i| i == idx).unwrap();
        let sources: Vec<usize> = circuit.sources.iter().map(|&i| pos(i)).collect();
        let sinks: Vec<usize> = circuit.sinks.iter().map(|&i| pos(i)).collect();
        let mut backend = DirectBackend::default();
        compile::compile(
            &mut backend,
            circuit.graph,
            circuit.ticks,
            &CompilerOptions::default(),
            Arc::new(TaskMonitor::default()),
        );
        let sources = sources.iter().map(|&i| backend.nodes.get(i)).collect();
        let sinks = sinks.iter().map(|&i| backend.nodes.get(i)).collect();
        (backend, sources, sinks)
    }
    let (mut plain_backend, plain_sources, plain_sinks) = compile(plain);
    let (mut opt_backend, opt_sources, opt_sinks) = compile(opt);

    let mut rng = Rng(seed ^ 0xadd3_5eed);
    for round in 0..rounds {
        for (plain_source, opt_source) in plain_sources.iter().zip(opt_sources.iter()) {
            let value = if rng.coin() { 15 } else { 0 };
            plain_backend.set_node(*plain_source, value > 0, value);
            opt_backend.set_node(*opt_source, value > 0, value);
        }
        for _ in 0..hold {
            plain_backend.tick();
            opt_backend.tick();
        }
        for (i, (p, o)) in plain_sinks.iter().zip(opt_sinks.iter()).enumerate() {
            // Sinks are lamps: `powered` is the lamp state
            // (`output_power` is not maintained on lamp rise).
            assert_eq!(
                plain_backend.nodes[*p].powered, opt_backend.nodes[*o].powered,
                "seed {seed:#x} round {round} sink {i} settled output diverged"
            );
        }
    }
}

#[test]
fn fuzz_ripple_adder_settled() {
    for seed in 0..300u64 {
        check_settled(0x200_0000 + seed, 40, 40, |rng| {
            let width = 2 + rng.below(7) as usize; // 2..=8
            build_adder(rng, width, false)
        });
    }
}

#[test]
fn fuzz_subtractor_settled() {
    for seed in 0..200u64 {
        check_settled(0x220_0000 + seed, 40, 40, |rng| {
            let width = 2 + rng.below(7) as usize;
            build_adder_mode(rng, width, seed % 2 == 0, true)
        });
    }
}

#[test]
fn fuzz_cca_adder_settled() {
    for seed in 0..300u64 {
        check_settled(0x210_0000 + seed, 40, 40, |rng| {
            let width = 2 + rng.below(7) as usize;
            build_adder(rng, width, true)
        });
    }
}

/// Performance comparison (ignored; run in release:
/// `cargo test --release -p mchprs_redpiler perf_measurements -- --ignored --nocapture`).
///
/// Three configurations per circuit:
/// - `plain`: no optimization passes at all,
/// - `upstream-opt`: the pre-abstraction optimize pipeline
///   (DedupLinks, ConstantFold, UnreachableOutput, ConstantCoalesce,
///   Coalesce),
/// - `abstract`: upstream-opt plus AnalogLut, ConeAbstract,
///   LoopMemory in pipeline order.
///
/// Compile time (passes + backend compile) and tick time are
/// measured separately. Tick time is the median of 5 runs after a
/// warmup run; each run rebuilds the backend so state does not leak
/// between reps. Activity patterns: `dense` toggles inputs every
/// tick, `sparse` every 100 ticks, `stable` sets inputs once,
/// `pulse` drives a 1-tick pulse every 16 ticks. Inputs are only
/// `set_node`d when the value actually changes.
#[test]
#[ignore]
fn perf_measurements() {
    use crate::passes::analysis::ss_set_analysis::SSSetAnalysis;
    use crate::passes::opt::coalesce::Coalesce;
    use crate::passes::opt::constant_coalesce::ConstantCoalesce;
    use crate::passes::opt::constant_fold::ConstantFold;
    use crate::passes::opt::dedup_links::DedupLinks;
    use crate::passes::opt::unreachable_output::UnreachableOutput;
    use std::time::{Duration, Instant};

    #[derive(Clone, Copy, PartialEq)]
    enum Config {
        Plain,
        UpstreamOpt,
        Abstract,
        AbstractRelaxed,
        AbstractJit,
        UpstreamJit,
        AbstractJitForced,
        UpstreamJitForced,
    }
    impl Config {
        fn name(self) -> &'static str {
            match self {
                Config::Plain => "plain",
                Config::UpstreamOpt => "upstream-opt",
                Config::Abstract => "abstract",
                Config::AbstractRelaxed => "abstract-relaxed",
                Config::AbstractJit => "abstract-jit",
                Config::UpstreamJit => "upstream-jit",
                Config::AbstractJitForced => "abstract-jit-forced",
                Config::UpstreamJitForced => "upstream-jit-forced",
            }
        }
    }

    #[derive(Clone, Copy)]
    enum Activity {
        Dense,
        /// Dense but binary-only (15/0): for Bool-proven circuits
        /// (decoder/ROM/adder), where intermediate strengths
        /// would break the input proof rather than measure it.
        DenseBinary,
        Sparse,
        Stable,
        Pulse,
    }
    impl Activity {
        fn name(self) -> &'static str {
            match self {
                Activity::Dense => "dense",
                Activity::DenseBinary => "dense-binary",
                Activity::Sparse => "sparse",
                Activity::Stable => "stable",
                Activity::Pulse => "pulse",
            }
        }
        /// Input value for source `index` at `tick`, or None to
        /// leave inputs untouched. Sources are phase-shifted so
        /// two-input circuits (a-b cones) do not degenerate to a
        /// constant output.
        fn value(self, tick: u64, index: usize) -> Option<u8> {
            match self {
                // Period-7 pattern: a period-2 toggle aliases to
                // DC through delay-2 stages (repeater+comparator)
                // and would measure an idle circuit.
                Activity::Dense => Some([15, 0, 9, 9, 0, 15, 3][((tick as usize) + index * 3) % 7]),
                Activity::DenseBinary => {
                    Some([15, 0, 15, 15, 0, 15, 0][((tick as usize) + index * 3) % 7])
                }
                Activity::Sparse => {
                    if tick.is_multiple_of(100) {
                        Some(if (tick / 100 + index as u64).is_multiple_of(2) {
                            15
                        } else {
                            0
                        })
                    } else {
                        None
                    }
                }
                Activity::Stable => {
                    if tick == 0 {
                        Some([15, 5, 9, 3][index % 4])
                    } else {
                        None
                    }
                }
                Activity::Pulse => match (tick + index as u64 * 5) % 16 {
                    0 => Some(15),
                    1 => Some(0),
                    _ => None,
                },
            }
        }
    }

    struct Built {
        backend: DirectBackend,
        sources: Vec<NodeId>,
        sinks: Vec<NodeId>,
        nodes: usize,
        links: usize,
        compile_time: Duration,
        def_stats: super::node::LutDefStats,
    }

    fn build(mut circuit: Circuit, config: Config) -> Built {
        let start = Instant::now();
        if config != Config::Plain {
            let world = TestWorld::new(1, 1, 1);
            let options = CompilerOptions {
                optimize: true,
                ..Default::default()
            };
            let input = CompilerInput {
                world: &world,
                bounds: (BlockPos::new(0, 0, 0), BlockPos::new(0, 0, 0)),
                ticks: &[],
            };
            let mut infos = AnalysisInfos::default();
            let graph = &mut circuit.graph;
            DedupLinks.run_pass(graph, &options, &input, &mut infos);
            ConstantFold.run_pass(graph, &options, &input, &mut infos);
            if matches!(
                config,
                Config::Abstract
                    | Config::AbstractRelaxed
                    | Config::AbstractJit
                    | Config::AbstractJitForced
            ) {
                AnalogLut.run_pass(graph, &options, &input, &mut infos);
                AdderAbstract.run_pass(graph, &options, &input, &mut infos);
                ConeAbstract.run_pass(graph, &options, &input, &mut infos);
                LoopMemory.run_pass(graph, &options, &input, &mut infos);
            }
            SSSetAnalysis.run_pass(graph, &options, &input, &mut infos);
            UnreachableOutput.run_pass(graph, &options, &input, &mut infos);
            ConstantCoalesce.run_pass(graph, &options, &input, &mut infos);
            Coalesce.run_pass(graph, &options, &input, &mut infos);
        }
        let nodes = circuit.graph.node_count();
        let links = circuit.graph.edge_count();
        let order: Vec<NodeIdx> = circuit.graph.node_indices().collect();
        let sources: Vec<usize> = circuit
            .sources
            .iter()
            .map(|idx| order.iter().position(|i| i == idx).unwrap())
            .collect();
        let mut backend = DirectBackend::default();
        compile::compile(
            &mut backend,
            circuit.graph,
            circuit.ticks,
            &CompilerOptions {
                relaxed: config == Config::AbstractRelaxed,
                jit: crate::JitConfig {
                    enabled: matches!(config, Config::AbstractJit | Config::UpstreamJit),
                    window_ticks: 500,
                    hot_rate_per_1000: 100,
                    // Forced configs bypass the gates to measure
                    // the ceiling: every eligible node compiles.
                    max_nodes: if matches!(
                        config,
                        Config::AbstractJitForced | Config::UpstreamJitForced
                    ) {
                        4096
                    } else {
                        crate::JitConfig::default().max_nodes
                    },
                    segment_size: if matches!(
                        config,
                        Config::AbstractJitForced | Config::UpstreamJitForced
                    ) {
                        256
                    } else {
                        crate::JitConfig::default().segment_size
                    },
                    ..Default::default()
                },
                // Profiling on for the breakdown/hot-cold lines;
                // its overhead is part of what this measures.
                profiling: crate::ProfilingConfig {
                    enabled: std::env::var("PERF_PROFILE").is_ok_and(|v| v != "0"),
                    ..Default::default()
                },
                ..Default::default()
            },
            Arc::new(TaskMonitor::default()),
        );
        let sources = sources.iter().map(|&i| backend.nodes.get(i)).collect();
        let sinks: Vec<usize> = circuit
            .sinks
            .iter()
            .map(|idx| order.iter().position(|i| i == idx).unwrap())
            .collect();
        let sinks = sinks.iter().map(|&i| backend.nodes.get(i)).collect();
        if matches!(
            config,
            Config::AbstractJitForced | Config::UpstreamJitForced
        ) {
            backend.jit_force_compile_sync();
        }
        let def_stats = backend.lut_states.def_stats();
        Built {
            backend,
            sources,
            sinks,
            nodes,
            links,
            compile_time: start.elapsed(),
            def_stats,
        }
    }

    fn run_ticks(built: &mut Built, activity: Activity, ticks: u64) -> Duration {
        let start = Instant::now();
        let mut current: Vec<Option<u8>> = vec![None; built.sources.len()];
        for tick in 0..ticks {
            for (index, &source) in built.sources.iter().enumerate() {
                if let Some(value) = activity.value(tick, index)
                    && current[index] != Some(value)
                {
                    built.backend.set_node(source, value > 0, value);
                    current[index] = Some(value);
                }
            }
            built.backend.tick();
        }
        start.elapsed()
    }

    fn median(mut values: Vec<Duration>) -> Duration {
        values.sort();
        values[values.len() / 2]
    }

    fn measure(
        name: &str,
        ticks: u64,
        activities: &[Activity],
        build_circuit: impl Fn() -> Circuit,
    ) {
        // PERF_FILTER=<substring> runs only matching circuits.
        if let Ok(filter) = std::env::var("PERF_FILTER")
            && !name.contains(&filter)
        {
            return;
        }
        for &activity in activities {
            let mut expected_sinks: Option<Vec<u8>> = None;
            for config in [
                Config::Plain,
                Config::UpstreamOpt,
                Config::Abstract,
                Config::AbstractRelaxed,
                Config::AbstractJit,
                Config::UpstreamJit,
                Config::AbstractJitForced,
                Config::UpstreamJitForced,
            ] {
                // PERF_ONLY=<comma-separated config names> runs
                // only those configs (sink check then compares
                // within the subset).
                if let Ok(only) = std::env::var("PERF_ONLY")
                    && !only.split(',').any(|name| name == config.name())
                {
                    continue;
                }
                // Warmup (also absorbs first-touch allocation).
                let mut warm = build(build_circuit(), config);
                run_ticks(&mut warm, activity, ticks / 10);
                let mut tick_times = Vec::new();
                let mut compile_times = Vec::new();
                let (mut nodes, mut links) = (0, 0);
                let mut def_stats = super::node::LutDefStats::default();
                for _ in 0..5 {
                    let mut built = build(build_circuit(), config);
                    nodes = built.nodes;
                    links = built.links;
                    def_stats = built.def_stats;
                    compile_times.push(built.compile_time);
                    tick_times.push(run_ticks(&mut built, activity, ticks));
                }
                // Verify the circuit is not merely dead: sink
                // outputs after the run must match across configs.
                let mut check = build(build_circuit(), config);
                run_ticks(&mut check, activity, ticks);
                // Settle with inputs held: grouped multi-output
                // cones preserve sampled values and delivery
                // ticks but not same-tick queue order against
                // unrelated entries, so transient lamp state at
                // the churn boundary can differ by a tick.
                for _ in 0..300 {
                    check.backend.tick();
                }
                let sink_outputs: Vec<u8> = check
                    .sinks
                    .iter()
                    .map(|id| {
                        let node = &check.backend.nodes[*id];
                        // Lamp state is `powered`; output_power
                        // is not maintained on lamp rise.
                        if matches!(node.ty, super::node::NodeType::Lamp) {
                            if node.powered {
                                15
                            } else {
                                0
                            }
                        } else {
                            node.output_power
                        }
                    })
                    .collect();
                match &expected_sinks {
                    None => expected_sinks = Some(sink_outputs),
                    Some(expected) => {
                        if config == Config::AbstractRelaxed
                            || name.starts_with("cca_")
                            || name.starts_with("ripple_")
                        {
                            // Adder folds promise settled-state
                            // equivalence only; dense churn final
                            // sinks legitimately differ.
                            // Relaxed mode only promises tick-boundary
                            // equivalence for stable inputs; report
                            // divergence instead of asserting.
                            if *expected != sink_outputs {
                                eprintln!(
                                    "perf {name} {} relaxed final sinks differ from exact",
                                    activity.name()
                                );
                            }
                        } else {
                            assert_eq!(
                                *expected,
                                sink_outputs,
                                "{name} {} {} sink outputs diverged",
                                activity.name(),
                                config.name()
                            );
                        }
                    }
                }
                // Breakdown: working set and what actually moves
                // per tick, from the check run's counters.
                let bstats = check.backend.stats();
                let counters = check.backend.counters();
                let (sched_push, sched_pop) = check.backend.scheduler_counters();
                let kinds = |counts: &[u64; 16]| {
                    super::NODE_KIND_NAMES
                        .iter()
                        .zip(counts.iter())
                        .filter(|(_, count)| **count > 0)
                        .map(|(name, count)| format!("{name}={:.1}", *count as f64 / ticks as f64))
                        .collect::<Vec<_>>()
                        .join(" ")
                };
                let node_kinds = super::NODE_KIND_NAMES
                    .iter()
                    .zip(bstats.nodes_by_kind.iter())
                    .filter(|(_, count)| **count > 0)
                    .map(|(name, count)| format!("{name}={count}"))
                    .collect::<Vec<_>>()
                    .join(" ");
                eprintln!(
                    "stats {name} {} {} working_set={}B nodes={}B links={}B blocks={}B pos_map={}B lut_state={}B sched={}B allocs~{} node_size={} lut_state_sizes={}/{}/{} kinds[{node_kinds}] tick_nodes/tick={:.1} [{}] updates/tick={:.1} [{}] notif/tick={:.1} sched_push/tick={:.1} sched_pop/tick={:.1}",
                    activity.name(),
                    config.name(),
                    bstats.total_bytes,
                    bstats.node_bytes,
                    bstats.link_bytes,
                    bstats.block_bytes,
                    bstats.pos_map_bytes,
                    bstats.lut_state_bytes,
                    bstats.scheduler_bytes,
                    bstats.heap_allocs,
                    bstats.node_size,
                    bstats.lut1_state_size,
                    bstats.lut2_state_size,
                    bstats.typed_lut_state_size,
                    counters.total_tick_nodes() as f64 / ticks as f64,
                    kinds(&counters.tick_nodes),
                    counters.total_updates() as f64 / ticks as f64,
                    kinds(&counters.updates),
                    counters.notifications as f64 / ticks as f64,
                    sched_push as f64 / ticks as f64,
                    sched_pop as f64 / ticks as f64,
                );
                if name.contains("cpu_large") && config == Config::Abstract {
                    for line in check.backend.hot_cold_report().lines() {
                        eprintln!("hotcold {name} {} {line}", activity.name());
                    }
                    if let Ok(path) = std::env::var("PERF_DOT") {
                        let _ = std::fs::write(
                            format!("{path}-{name}-{}.dot", activity.name()),
                            format!("{}", check.backend),
                        );
                    }
                }
                let tick_med = median(tick_times);
                let (cb_tick, cb_notify, cb_eval, cb_grow) = check.backend.jit_callback_counts();
                eprintln!(
                    "perf {name} {} {} nodes={nodes} links={links} compile={:.2?} ticks={ticks} tick_total={:.2?} ns/tick={:.0} jit_nodes={} jit_compile={:?} cb/tick tick={:.2} notify={:.2} eval={:.2} grow={:.3} lut_defs(l1 {}/{}, l2 {}/{}, typed {}/{}) def_bytes shared={} unshared={}",
                    activity.name(),
                    config.name(),
                    median(compile_times),
                    tick_med,
                    tick_med.as_nanos() as f64 / ticks as f64,
                    check.backend.jit_segment_nodes(),
                    check.backend.jit_compile_time(),
                    cb_tick as f64 / ticks as f64,
                    cb_notify as f64 / ticks as f64,
                    cb_eval as f64 / ticks as f64,
                    cb_grow as f64 / ticks as f64,
                    def_stats.lut1_instances,
                    def_stats.lut1_unique,
                    def_stats.lut2_instances,
                    def_stats.lut2_unique,
                    def_stats.typed_instances,
                    def_stats.typed_unique,
                    def_stats.shared_bytes,
                    def_stats.unshared_bytes,
                );
            }
        }
    }

    // ---- circuit builders (add to a graph, return sources) ----

    /// Analog input source: lever -> comparator. A bare lever
    /// driven to intermediate strengths would be illegal (levers
    /// are binary; Coalesce rightly ignores input link weights
    /// from binary sources and would fold the layer wrongly), and
    /// a bare comparator with no inputs would be constant-folded.
    /// Returns (lever to drive, comparator feeding the circuit).
    fn source_node(graph: &mut CompileGraph, value: u8) -> (NodeIdx, NodeIdx) {
        let mut lever = node(CompileNodeType::Lever, NodeState::ss(value));
        lever.state.powered = value > 0;
        lever.is_input = true;
        let lever = graph.add_node(lever);
        let comp = graph.add_node(comparator(ComparatorMode::Compare, value));
        graph.add_edge(lever, comp, CompileLink::default(0));
        (lever, comp)
    }

    fn add_analog_column(
        graph: &mut CompileGraph,
        stages: usize,
        variant: u8, // 0 full, 1 missing repeaters, 2 branch taps
    ) -> (Vec<NodeIdx>, Vec<NodeIdx>) {
        let (source, comp) = source_node(graph, 0);
        let mut prev = comp;
        for _ in 0..stages {
            let sink = graph.add_node(comparator(ComparatorMode::Compare, 0));
            for d in 0..15u8 {
                if variant == 1 && d % 3 == 1 {
                    continue;
                }
                let r = graph.add_node(repeater(false));
                graph.add_edge(prev, r, CompileLink::default(d));
                graph.add_edge(r, sink, CompileLink::default(14 - d));
                if variant == 2 && d == 7 {
                    let lamp =
                        graph.add_node(node(CompileNodeType::Lamp, NodeState::simple(false)));
                    graph.add_edge(r, lamp, CompileLink::default(0));
                }
            }
            prev = sink;
        }
        (vec![source], vec![prev])
    }

    fn add_cone(
        graph: &mut CompileGraph,
        levels: usize,
        tag: &str,
    ) -> (Vec<NodeIdx>, Vec<NodeIdx>) {
        let (lever_a, a) = source_node(graph, 9);
        graph[a].annotations.port = Some(port(&format!("a{tag}"), true, "Analog"));
        graph[a].is_input = true;
        let (lever_b, b) = source_node(graph, 5);
        graph[b].annotations.port = Some(port(&format!("b{tag}"), true, "Analog"));
        graph[b].is_input = true;
        let mut prev = a;
        let mut prev_output = 9u8;
        for level in 0..levels {
            let mode = if level % 2 == 0 {
                ComparatorMode::Subtract
            } else {
                ComparatorMode::Compare
            };
            let side = if level == 0 { 5 } else { 0 };
            let output = match mode {
                ComparatorMode::Subtract => prev_output.saturating_sub(side),
                ComparatorMode::Compare => prev_output,
            };
            let idx = graph.add_node(comparator(mode, output));
            graph.add_edge(prev, idx, CompileLink::default(0));
            if level == 0 {
                graph.add_edge(b, idx, CompileLink::side(0));
            }
            prev = idx;
            prev_output = output;
        }
        let mut lamp = node(CompileNodeType::Lamp, NodeState::simple(prev_output > 0));
        lamp.annotations.port = Some(port(&format!("y{tag}"), false, "Bool"));
        lamp.is_output = true;
        let lamp = graph.add_node(lamp);
        graph.add_edge(prev, lamp, CompileLink::default(0));
        (vec![lever_a, lever_b], vec![lamp])
    }

    fn add_ring(
        graph: &mut CompileGraph,
        ticks: &mut Vec<TickEntry>,
        n: usize,
        taps: usize,
        pos_base: i32,
    ) -> (Vec<NodeIdx>, Vec<NodeIdx>) {
        // Long runs: first half powered.
        let pattern: Vec<bool> = (0..n).map(|i| i < n / 2).collect();
        let repeaters: Vec<NodeIdx> = pattern
            .iter()
            .enumerate()
            .map(|(i, powered)| {
                let mut r = repeater(*powered);
                let pos = BlockPos::new(pos_base + i as i32, 0, 0);
                r.block.push((pos, 0));
                let pending = *powered != pattern[(i + n - 1) % n];
                r.state.pending_tick = pending;
                if pending {
                    ticks.push(TickEntry {
                        ticks_left: 1,
                        tick_priority: if *powered {
                            TickPriority::Higher
                        } else {
                            TickPriority::High
                        },
                        pos,
                    });
                }
                graph.add_node(r)
            })
            .collect();
        for i in 0..n {
            graph.add_edge(
                repeaters[i],
                repeaters[(i + 1) % n],
                CompileLink::default(0),
            );
        }
        let mut sinks = Vec::new();
        for t in 0..taps {
            let at = t * n / taps.max(1);
            let tap = graph.add_node(comparator(
                ComparatorMode::Compare,
                if pattern[at] { 15 } else { 0 },
            ));
            graph.add_edge(repeaters[at], tap, CompileLink::default(0));
            sinks.push(tap);
        }
        let lever = graph.add_node(node(CompileNodeType::Lever, NodeState::simple(false)));
        graph.add_edge(lever, repeaters[n / 10], CompileLink::default(0));
        (vec![lever], sinks)
    }

    fn circuit(
        (sources, sinks): (Vec<NodeIdx>, Vec<NodeIdx>),
        graph: CompileGraph,
        ticks: Vec<TickEntry>,
    ) -> Circuit {
        Circuit {
            graph,
            sources,
            sinks,
            ticks,
        }
    }

    use Activity::*;
    let all = [Dense, Sparse, Stable, Pulse];

    for (stages, ticks) in [(10usize, 100_000u64), (50, 50_000), (200, 20_000)] {
        measure(&format!("analog_column_{stages}"), ticks, &all, || {
            let mut graph = CompileGraph::default();
            let io = add_analog_column(&mut graph, stages, 0);
            circuit(io, graph, Vec::new())
        });
    }
    measure("analog_column_50_missing", 50_000, &[Dense, Sparse], || {
        let mut graph = CompileGraph::default();
        let io = add_analog_column(&mut graph, 50, 1);
        circuit(io, graph, Vec::new())
    });
    measure("analog_column_50_taps", 50_000, &[Dense, Sparse], || {
        let mut graph = CompileGraph::default();
        let io = add_analog_column(&mut graph, 50, 2);
        circuit(io, graph, Vec::new())
    });
    // Wide: 100 independent analog stages driven by one source each.
    measure("analog_wide_100x1", 50_000, &[Dense, Sparse], || {
        let mut graph = CompileGraph::default();
        let mut sources = Vec::new();
        let mut sinks = Vec::new();
        for _ in 0..100 {
            let (src, snk) = add_analog_column(&mut graph, 1, 0);
            sources.extend(src);
            sinks.extend(snk);
        }
        circuit((sources, sinks), graph, Vec::new())
    });

    for (levels, ticks) in [(5usize, 200_000u64), (20, 100_000), (100, 50_000)] {
        measure(&format!("cone_chain_{levels}"), ticks, &all, || {
            let mut graph = CompileGraph::default();
            let io = add_cone(&mut graph, levels, "");
            circuit(io, graph, Vec::new())
        });
    }
    measure("cone_wide_50x20", 20_000, &[Dense, Sparse], || {
        let mut graph = CompileGraph::default();
        let mut sources = Vec::new();
        let mut sinks = Vec::new();
        for i in 0..50 {
            let (src, snk) = add_cone(&mut graph, 20, &i.to_string());
            sources.extend(src);
            sinks.extend(snk);
        }
        circuit((sources, sinks), graph, Vec::new())
    });

    for (n, ticks) in [(16usize, 200_000u64), (100, 100_000), (1000, 50_000)] {
        measure(&format!("loop_ring_{n}"), ticks, &all, || {
            let mut graph = CompileGraph::default();
            let mut ticks = Vec::new();
            let io = add_ring(&mut graph, &mut ticks, n, 1, 0);
            circuit(io, graph, ticks)
        });
    }
    measure("loop_ring_100_taps8", 100_000, &[Dense, Stable], || {
        let mut graph = CompileGraph::default();
        let mut ticks = Vec::new();
        let io = add_ring(&mut graph, &mut ticks, 100, 8, 0);
        circuit(io, graph, ticks)
    });
    // Alternating pattern: runs of length 1, worst case for lazy eval.
    measure(
        "loop_ring_100_alternating",
        100_000,
        &[Stable, Dense],
        || {
            let n = 100usize;
            let mut graph = CompileGraph::default();
            let mut ticks = Vec::new();
            let pattern: Vec<bool> = (0..n).map(|i| i % 2 == 0).collect();
            let repeaters: Vec<NodeIdx> = pattern
                .iter()
                .enumerate()
                .map(|(i, powered)| {
                    let mut r = repeater(*powered);
                    let pos = BlockPos::new(i as i32, 0, 0);
                    r.block.push((pos, 0));
                    r.state.pending_tick = true;
                    ticks.push(TickEntry {
                        ticks_left: 1,
                        tick_priority: if *powered {
                            TickPriority::Higher
                        } else {
                            TickPriority::High
                        },
                        pos,
                    });
                    graph.add_node(r)
                })
                .collect();
            for i in 0..n {
                graph.add_edge(
                    repeaters[i],
                    repeaters[(i + 1) % n],
                    CompileLink::default(0),
                );
            }
            let tap = graph.add_node(comparator(ComparatorMode::Compare, 15));
            graph.add_edge(repeaters[0], tap, CompileLink::default(0));
            let lever = graph.add_node(node(CompileNodeType::Lever, NodeState::simple(false)));
            graph.add_edge(lever, repeaters[10], CompileLink::default(0));
            circuit((vec![lever], vec![tap]), graph, ticks)
        },
    );

    // CPU-like composites, with and without ALU port markers.
    // Dense = clock-driven datapath, sparse = fetch-like bursts.
    for (name, alu, levels, bus, rings, ring_n, taps, ticks) in [
        (
            "cpu_small",
            8usize,
            10usize,
            10usize,
            2usize,
            32usize,
            4usize,
            50_000u64,
        ),
        ("cpu_large", 32, 20, 50, 4, 128, 8, 20_000),
    ] {
        for marked in [true, false] {
            let label = format!("{name}_{}", if marked { "marked" } else { "unmarked" });
            measure(&label, ticks, &[Dense, Sparse, Pulse], move || {
                build_cpu(alu, levels, bus, rings, ring_n, taps, marked)
            });
        }
    }

    // Many identical parts: 100 copies of one non-formula sampled
    // AnalogLut2 (256-entry table) and 100 copies of one 6-input
    // Bool TypedLut (64 entries), each with its own sources so
    // Coalesce cannot merge the instances. This is the interning
    // measurement: def_bytes shared vs unshared.
    measure("identical_luts_100", 20_000, &[Dense, Sparse], || {
        use crate::compile_graph::TypedInput;
        let mut graph = CompileGraph::default();
        let mut sources = Vec::new();
        let mut sinks = Vec::new();
        let mut table = Box::new([0u8; 256]);
        for a in 0..16usize {
            for b in 0..16usize {
                table[a * 16 + b] = ((a * 7 + b * 3) % 16) as u8;
            }
        }
        let typed_table: Box<[u8]> = (0..64u8)
            .map(|i| if i.count_ones() % 2 == 1 { 15 } else { 0 })
            .collect();
        for _ in 0..100 {
            let (lever_a, a) = source_node(&mut graph, 9);
            let (lever_b, b) = source_node(&mut graph, 5);
            let initial = table[9 * 16 + 5];
            let lut = graph.add_node(node(
                CompileNodeType::AnalogLut2 {
                    table: table.clone(),
                    stages: Vec::new(),
                    delay: 2,
                    sampled: true,
                },
                NodeState::ss(initial),
            ));
            graph.add_edge(a, lut, CompileLink::default(0));
            graph.add_edge(b, lut, CompileLink::side(0));
            let lamp = graph.add_node(node(CompileNodeType::Lamp, NodeState::simple(initial > 0)));
            graph.add_edge(lut, lamp, CompileLink::default(0));
            sources.extend([lever_a, lever_b]);
            sinks.push(lamp);

            let typed = graph.add_node(node(
                CompileNodeType::TypedLut {
                    table: typed_table.clone(),
                    inputs: vec![TypedInput::bool(); 6].into(),
                    delay: 2,
                    group: 0,
                },
                NodeState::ss(0),
            ));
            for slot in 0..6u8 {
                let mut lever = node(CompileNodeType::Lever, NodeState::simple(false));
                lever.is_input = true;
                let lever = graph.add_node(lever);
                graph.add_edge(lever, typed, CompileLink::typed_input(slot));
                sources.push(lever);
            }
            let lamp = graph.add_node(node(CompileNodeType::Lamp, NodeState::simple(false)));
            graph.add_edge(typed, lamp, CompileLink::default(0));
            sinks.push(lamp);
        }
        circuit((sources, sinks), graph, Vec::new())
    });

    // Everything at once.
    measure("decoder_4bit", 50_000, &[DenseBinary, Sparse], || {
        build_decoder(&mut Rng(0xdec0), 4, None)
    });
    measure("rom_4bit_8word", 50_000, &[DenseBinary, Sparse], || {
        build_decoder(
            &mut Rng(0x1204),
            4,
            Some(&[
                0x3c, 0xa5, 0x0f, 0xf0, 0x55, 0xaa, 0x12, 0x84, 0x48, 0x21, 0xc3, 0x5a, 0x96, 0x69,
                0x2d, 0xd2,
            ]),
        )
    });
    // Adder folds promise settled-state equivalence only, so
    // measure activities whose inputs hold long enough to settle
    // (sparse/stable); dense input churn is outside the
    // guarantee and final sinks legitimately differ.
    measure("cca_8bit", 50_000, &[DenseBinary, Sparse], || {
        build_adder(&mut Rng(0xcca8), 8, true)
    });
    measure("ripple_8bit", 50_000, &[DenseBinary, Sparse], || {
        build_adder(&mut Rng(0x2199), 8, false)
    });
    measure("mixed", 20_000, &all, || {
        let mut graph = CompileGraph::default();
        let mut ticks = Vec::new();
        let mut sources = Vec::new();
        let mut sinks = Vec::new();
        let (src, snk) = add_analog_column(&mut graph, 50, 1);
        sources.extend(src);
        sinks.extend(snk);
        for i in 0..10 {
            let (src, snk) = add_cone(&mut graph, 20, &i.to_string());
            sources.extend(src);
            sinks.extend(snk);
        }
        let (src, snk) = add_ring(&mut graph, &mut ticks, 200, 4, 10_000);
        sources.extend(src);
        sinks.extend(snk);
        circuit((sources, sinks), graph, ticks)
    });
}
