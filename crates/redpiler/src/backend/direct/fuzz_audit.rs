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
        // 0..=3 input changes per tick interval: short pulses and
        // stepwise rises included.
        for _ in 0..rng.below(4) {
            if plain_sources.is_empty() {
                break;
            }
            let which = rng.below(plain_sources.len() as u64) as usize;
            let value = rng.ss();
            plain_backend.set_node(plain_sources[which], value > 0, value);
            opt_backend.set_node(opt_sources[which], value > 0, value);
            check(&plain_backend, &opt_backend, "after input change", tick);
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

/// Random comparator ring (uniform compare/subtract, identity
/// transform) with an external write: analog Or on a default input
/// or Subtract (clear at 15) on a side input.
fn gen_comparator_ring(rng: &mut Rng) -> Circuit {
    let n = 3 + rng.below(6) as usize;
    let mode = if rng.coin() {
        ComparatorMode::Subtract
    } else {
        ComparatorMode::Compare
    };
    let _outputs: Vec<u8> = (0..n).map(|_| rng.ss()).collect();
    let mut graph = CompileGraph::default();
    // Consistent rotation needs outputs[i] == outputs[i-1]; use a
    // single circulating value with one wavefront instead.
    let value = rng.ss();
    let other = rng.ss();
    let wavefront = rng.below(n as u64) as usize;
    let outputs: Vec<u8> = (0..n)
        .map(|i| if i == wavefront { other } else { value })
        .collect();
    let mut ticks = Vec::new();
    let elements: Vec<NodeIdx> = (0..n)
        .map(|i| {
            let mut element = comparator(mode, outputs[i]);
            let expected = outputs[(i + n - 1) % n];
            let pending = outputs[i] != expected;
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
    for i in 0..n {
        graph.add_edge(elements[i], elements[(i + 1) % n], CompileLink::default(0));
    }
    let mut sinks = Vec::new();
    for _ in 0..1 + rng.below(2) {
        let tap_at = rng.below(n as u64) as usize;
        let lamp = graph.add_node(comparator(ComparatorMode::Compare, outputs[tap_at]));
        graph.add_edge(elements[tap_at], lamp, CompileLink::default(0));
        sinks.push(lamp);
    }
    let mut sources = Vec::new();
    let source = graph.add_node(comparator(ComparatorMode::Compare, 0));
    let write_at = rng.below(n as u64) as usize;
    if mode == ComparatorMode::Subtract && rng.coin() {
        graph.add_edge(source, elements[write_at], CompileLink::side(0));
    } else {
        graph.add_edge(source, elements[write_at], CompileLink::default(0));
    }
    sources.push(source);
    Circuit {
        graph,
        sources,
        sinks,
        ticks,
    }
}

#[test]
fn fuzz_repeater_layers_equivalence() {
    for seed in 0..1000u64 {
        check_equivalence(0x1000 + seed, 60, gen_layers);
    }
}

#[test]
fn fuzz_comparator_cones_equivalence() {
    for seed in 0..500u64 {
        check_equivalence(0x2000 + seed, 60, gen_cone);
    }
}

#[test]
fn fuzz_repeater_rings_equivalence() {
    for seed in 0..1000u64 {
        check_equivalence(0x3000 + seed, 40, gen_ring);
    }
}

#[test]
fn fuzz_not_rings_equivalence() {
    for seed in 0..500u64 {
        check_equivalence(0x4000 + seed, 40, gen_not_ring);
    }
}

#[test]
fn fuzz_comparator_rings_equivalence() {
    for seed in 0..500u64 {
        check_equivalence(0x5000 + seed, 40, gen_comparator_ring);
    }
}
