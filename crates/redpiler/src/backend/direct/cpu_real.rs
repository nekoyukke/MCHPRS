//! A real, program-executing CPU built from component-level nodes
//! (repeaters, comparators, torches, lamps, levers, constants) —
//! no abstraction nodes — used to measure what the abstraction
//! passes do to a circuit that actually computes, as opposed to
//! the synthetic composite in `fuzz_audit::build_cpu`.
//!
//! Architecture (see `~/workspace/redpiler-abstraction/CPU.md`):
//! - Memory: 1 Kib loop memory, 16 bit-planes x 64 comparator
//!   ring elements = 64 words x 16 bits, rotating one word per
//!   tick past a fixed read tap. Fetch/load/store wait for the
//!   addressed word to arrive (drum-memory style). Store is
//!   two-pass: clear the low byte (subtract side input), then
//!   set the 1 bits (default input) one lap later.
//! - Registers: 16 x 8 bit SR (torch) latches, two read ports.
//! - ALU: 8 bit ripple add/sub, and/xor/or, zero flag.
//! - Control: 6-state FSM, clock ring generating a write pulse
//!   every `CLK_PERIOD` ticks; memory capture is asynchronous
//!   (match pulse) with a guard window around the clock pulse.
#![allow(clippy::needless_range_loop)]

use super::*;
use crate::compile_graph::{
    Annotations, CompileGraph, CompileLink, CompileNode, LinkType, NodeIdx, NodeState,
    NodeType as CompileNodeType,
};
use crate::passes::opt::analog_lut::AnalogLut;
use crate::passes::opt::coalesce::Coalesce;
use crate::passes::opt::cone::ConeAbstract;
use crate::passes::opt::constant_coalesce::ConstantCoalesce;
use crate::passes::opt::constant_fold::ConstantFold;
use crate::passes::opt::dedup_links::DedupLinks;
use crate::passes::opt::loop_memory::LoopMemory;
use crate::passes::opt::unreachable_output::UnreachableOutput;
use crate::passes::{AnalysisInfos, Pass};
use crate::{CompilerInput, CompilerOptions};
use mchprs_blocks::BlockPos;
use mchprs_world::testing::TestWorld;
use std::collections::HashMap;

/// A signal is a wire: the maximum strength of its driver nodes.
/// Merging wires is free (redstone dust OR); a gate that needs a
/// single node output adds a buffer comparator.
type Sig = Vec<NodeIdx>;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Section {
    Memory,
    Rings,
    Regs,
    Datapath,
    Control,
    Decode,
    Io,
}

impl Section {
    fn base(self) -> (i32, i32, i32) {
        // (x, z, width) of the section's layout region. The layout
        // is a floor plan for the flow graph / hot regions, not a
        // block-by-block Minecraft build.
        match self {
            Section::Memory => (0, 0, 64),
            Section::Rings => (0, 48, 64),
            Section::Regs => (80, 0, 32),
            Section::Datapath => (80, 48, 32),
            Section::Control => (128, 0, 32),
            Section::Decode => (128, 48, 32),
            Section::Io => (176, 0, 16),
        }
    }
}

struct Builder {
    graph: CompileGraph,
    init: Vec<u8>,
    edges: Vec<(NodeIdx, NodeIdx, LinkType)>,
    section_counts: HashMap<Section, i32>,
    const15: Option<Sig>,
    zero: Option<Sig>,
}

impl Builder {
    fn new() -> Self {
        Builder {
            graph: CompileGraph::default(),
            init: Vec::new(),
            edges: Vec::new(),
            section_counts: HashMap::new(),
            const15: None,
            zero: None,
        }
    }

    fn add(&mut self, ty: CompileNodeType, init: u8, section: Section) -> NodeIdx {
        let count = self.section_counts.entry(section).or_insert(0);
        let (bx, bz, width) = section.base();
        let pos = BlockPos::new(bx + *count % width, 0, bz + *count / width);
        *count += 1;
        let mut node = CompileNode {
            ty,
            block: Default::default(),
            name: None,
            state: NodeState {
                powered: init > 0,
                repeater_locked: false,
                output_strength: init,
                pending_tick: false,
            },
            is_input: false,
            is_output: false,
            annotations: Annotations::default(),
        };
        node.block.push((pos, 0));
        let idx = self.graph.add_node(node);
        debug_assert_eq!(idx.index(), self.init.len());
        self.init.push(init);
        idx
    }

    fn link(&mut self, from: &Sig, to: NodeIdx, ty: LinkType) {
        for &driver in from {
            let link = match ty {
                LinkType::Default => CompileLink::default(0),
                LinkType::Side => CompileLink::side(0),
            };
            self.graph.add_edge(driver, to, link);
            self.edges.push((driver, to, ty));
        }
    }

    fn sig_init(&self, sig: &Sig) -> u8 {
        sig.iter().map(|n| self.init[n.index()]).max().unwrap_or(0)
    }

    fn const15(&mut self) -> Sig {
        if let Some(sig) = &self.const15 {
            return sig.clone();
        }
        let idx = self.add(CompileNodeType::Constant, 15, Section::Control);
        let sig = vec![idx];
        self.const15 = Some(sig.clone());
        sig
    }

    fn zero(&mut self) -> Sig {
        if let Some(sig) = &self.zero {
            return sig.clone();
        }
        let idx = self.add(CompileNodeType::Lever, 0, Section::Control);
        self.graph[idx].is_input = true;
        let sig = vec![idx];
        self.zero = Some(sig.clone());
        sig
    }

    fn comparator(
        &mut self,
        mode: ComparatorMode,
        back: &Sig,
        side: &Sig,
        section: Section,
    ) -> Sig {
        let back_init = self.sig_init(back);
        let side_init = self.sig_init(side);
        let init = match mode {
            ComparatorMode::Compare => {
                if back_init >= side_init {
                    back_init
                } else {
                    0
                }
            }
            ComparatorMode::Subtract => back_init.saturating_sub(side_init),
        };
        let idx = self.add(
            CompileNodeType::Comparator {
                mode,
                far_input: None,
                facing_diode: false,
            },
            init,
            section,
        );
        self.link(back, idx, LinkType::Default);
        self.link(side, idx, LinkType::Side);
        vec![idx]
    }

    /// Buffer / OR of a wire into a single node (1 tick).
    fn buffer(&mut self, a: &Sig, section: Section) -> Sig {
        let empty: Sig = Vec::new();
        self.comparator(ComparatorMode::Compare, a, &empty, section)
    }

    fn not(&mut self, a: &Sig, section: Section) -> Sig {
        let c = self.const15();
        self.comparator(ComparatorMode::Subtract, &c, a, section)
    }

    /// `positive AND c1 AND c2 ...` given the complements of the
    /// conditions as wires: one subtract comparator whose side
    /// input is the merge (max) of the complements. 1 tick.
    fn and_cond(&mut self, positive: &Sig, complements: &[Sig], section: Section) -> Sig {
        let side: Sig = complements.iter().flatten().copied().collect();
        self.comparator(ComparatorMode::Subtract, positive, &side, section)
    }

    /// a XOR b as a wire of two subtract comparators (1 tick to
    /// the wire; the merge is dust OR).
    fn xor(&mut self, a: &Sig, b: &Sig, section: Section) -> Sig {
        let d1 = self.comparator(ComparatorMode::Subtract, a, b, section);
        let d2 = self.comparator(ComparatorMode::Subtract, b, a, section);
        let mut out = d1;
        out.extend(d2);
        out
    }

    /// mux(sel, a, b) as a wire (1 tick), given sel and its
    /// complement.
    fn mux(&mut self, sel: &Sig, sel_n: &Sig, a: &Sig, b: &Sig, section: Section) -> Sig {
        let hi = self.and_cond(a, std::slice::from_ref(sel_n), section);
        let lo = self.and_cond(b, std::slice::from_ref(sel), section);
        let mut out = hi;
        out.extend(lo);
        out
    }

    /// One-hot decoder. Returns (onehot, onehot_n) where onehot_n
    /// entries are wires (merge of literal complements), so
    /// AND-ing with a decoded select costs one comparator.
    fn decoder(&mut self, bits: &[Sig], bits_n: &[Sig], section: Section) -> (Vec<Sig>, Vec<Sig>) {
        let n = bits.len();
        let mut onehot = Vec::new();
        let mut onehot_n = Vec::new();
        for value in 0..(1usize << n) {
            let mut complements: Sig = Vec::new();
            for (j, (bit, bit_n)) in bits.iter().zip(bits_n.iter()).enumerate() {
                if (value >> j) & 1 == 1 {
                    complements.extend(bit_n.iter().copied());
                } else {
                    complements.extend(bit.iter().copied());
                }
            }
            let c = self.const15();
            let out = self.comparator(ComparatorMode::Subtract, &c, &complements, section);
            onehot.push(out);
            onehot_n.push(complements);
        }
        (onehot, onehot_n)
    }

    /// Cross-coupled torch SR latch. Set/reset are wires merged
    /// into the torch inputs; a 1-tick set pulse flips it.
    fn sr_latch(&mut self, set: &Sig, reset: &Sig, init: bool, section: Section) -> (Sig, Sig) {
        let q = self.add(CompileNodeType::Torch, if init { 15 } else { 0 }, section);
        let qn = self.add(CompileNodeType::Torch, if init { 0 } else { 15 }, section);
        self.link(reset, q, LinkType::Default);
        self.link(&vec![qn], q, LinkType::Default);
        self.link(set, qn, LinkType::Default);
        self.link(&vec![q], qn, LinkType::Default);
        (vec![q], vec![qn])
    }

    /// Create an SR latch torch pair without set/reset drivers
    /// yet (drivers are linked later, once combinational logic
    /// exists). Returns (q, qn, q_idx, qn_idx).
    fn sr_latch_create(&mut self, init: bool, section: Section) -> (Sig, Sig, NodeIdx, NodeIdx) {
        let q = self.add(CompileNodeType::Torch, if init { 15 } else { 0 }, section);
        let qn = self.add(CompileNodeType::Torch, if init { 0 } else { 15 }, section);
        self.link(&vec![qn], q, LinkType::Default);
        self.link(&vec![q], qn, LinkType::Default);
        (vec![q], vec![qn], q, qn)
    }

    fn sr_latch_drive(&mut self, q_idx: NodeIdx, qn_idx: NodeIdx, set: &Sig, reset: &Sig) {
        self.link(reset, q_idx, LinkType::Default);
        self.link(set, qn_idx, LinkType::Default);
    }

    fn repeater(&mut self, delay: u8, init: u8, section: Section) -> NodeIdx {
        self.add(
            CompileNodeType::Repeater {
                delay,
                facing_diode: false,
            },
            init,
            section,
        )
    }

    /// Stretch a 1-2 tick pulse to a 2-tick pulse starting 2
    /// ticks later (delay-2 repeater pulse extension), so an SR
    /// latch torch reliably samples it.
    fn stretch(&mut self, sig: &Sig, section: Section) -> Sig {
        let rep = self.repeater(2, 0, section);
        self.link(sig, rep, LinkType::Default);
        vec![rep]
    }

    fn lamp(&mut self, input: &Sig, section: Section) -> NodeIdx {
        let init = self.sig_init(input);
        let idx = self.add(CompileNodeType::Lamp, init, section);
        self.graph[idx].is_output = true;
        self.link(input, idx, LinkType::Default);
        idx
    }

    /// Compute pending ticks from initial-state inconsistency:
    /// any node whose output would change next tick given current
    /// inputs gets a scheduled tick, as a settled pasted circuit
    /// with rotating rings would.
    fn finish(mut self) -> (CompileGraph, Vec<TickEntry>) {
        let mut default_in = vec![0u8; self.init.len()];
        let mut side_in = vec![0u8; self.init.len()];
        for (from, to, ty) in &self.edges {
            let strength = self.init[from.index()];
            match ty {
                LinkType::Default => default_in[to.index()] = default_in[to.index()].max(strength),
                LinkType::Side => side_in[to.index()] = side_in[to.index()].max(strength),
            }
        }
        let mut ticks = Vec::new();
        let indices: Vec<NodeIdx> = self.graph.node_indices().collect();
        for idx in indices {
            let node = &self.graph[idx];
            let expected = match node.ty {
                CompileNodeType::Repeater { .. } => {
                    if default_in[idx.index()] > 0 {
                        15
                    } else {
                        0
                    }
                }
                CompileNodeType::Torch => {
                    if default_in[idx.index()] > 0 {
                        0
                    } else {
                        15
                    }
                }
                CompileNodeType::Comparator { mode, .. } => {
                    let (back, side) = (default_in[idx.index()], side_in[idx.index()]);
                    match mode {
                        ComparatorMode::Compare => {
                            if back >= side {
                                back
                            } else {
                                0
                            }
                        }
                        ComparatorMode::Subtract => back.saturating_sub(side),
                    }
                }
                CompileNodeType::Lamp => {
                    if default_in[idx.index()] > 0 {
                        15
                    } else {
                        0
                    }
                }
                _ => self.init[idx.index()],
            };
            if expected != self.init[idx.index()] {
                let priority = match self.graph[idx].ty {
                    CompileNodeType::Repeater { .. } => {
                        if expected == 0 {
                            TickPriority::Higher
                        } else {
                            TickPriority::High
                        }
                    }
                    _ => TickPriority::Normal,
                };
                let pos = self.graph[idx].block[0].0;
                self.graph[idx].state.pending_tick = true;
                ticks.push(TickEntry {
                    ticks_left: 1,
                    tick_priority: priority,
                    pos,
                });
            }
        }
        (self.graph, ticks)
    }
}

fn compile_backend(
    graph: CompileGraph,
    ticks: Vec<TickEntry>,
    options: &CompilerOptions,
) -> DirectBackend {
    let mut backend = DirectBackend::default();
    compile::compile(
        &mut backend,
        graph,
        ticks,
        options,
        Arc::new(TaskMonitor::default()),
    );
    backend
}

// ----------------------------------------------------------------
// CPU construction
// ----------------------------------------------------------------

pub const CLK_PERIOD: usize = 40;
pub const CLK_WIDTH: usize = 3;
pub const MEM_WORDS: usize = 64;
pub const MEM_PLANES: usize = 16;
/// Ring elements per plane: each word duplicated in two
/// consecutive elements, so a 2-tick write assertion hits both
/// copies of exactly one word (see memory_write_offsets test).
pub const RING_LEN: usize = 128;

pub mod op {
    #[allow(dead_code)]
    pub const NOP: u16 = 0;
    pub const LDI: u16 = 1;
    pub const ADD: u16 = 2;
    pub const SUB: u16 = 3;
    pub const AND: u16 = 4;
    pub const XOR: u16 = 5;
    pub const OR: u16 = 6;
    pub const LOAD: u16 = 7;
    pub const STORE: u16 = 8;
    pub const JMP: u16 = 9;
    pub const JZ: u16 = 10;
    pub const JNZ: u16 = 11;
    pub const OUT: u16 = 12;
    pub const HALT: u16 = 13;
}

pub fn enc(opcode: u16, rd: u16, rs: u16, rt: u16) -> u16 {
    (opcode << 12) | (rd << 8) | (rs << 4) | rt
}
pub fn ldi(rd: u16, imm: u16) -> u16 {
    (op::LDI << 12) | (rd << 8) | (imm & 0xff)
}
pub fn load(rd: u16, addr: u16) -> u16 {
    (op::LOAD << 12) | (rd << 8) | (addr & 0x3f)
}
/// STORE source register is in the rd field; the address
/// occupies the low byte (overlapping rs/rt).
pub fn store(rs: u16, addr: u16) -> u16 {
    (op::STORE << 12) | (rs << 8) | (addr & 0x3f)
}
pub fn jmp(addr: u16) -> u16 {
    (op::JMP << 12) | (addr & 0x3f)
}
pub fn jz(addr: u16) -> u16 {
    (op::JZ << 12) | (addr & 0x3f)
}
pub fn jnz(addr: u16) -> u16 {
    (op::JNZ << 12) | (addr & 0x3f)
}
pub fn out(rs: u16) -> u16 {
    (op::OUT << 12) | (rs << 4)
}
pub fn halt() -> u16 {
    op::HALT << 12
}

pub struct CpuCircuit {
    pub graph: CompileGraph,
    pub ticks: Vec<TickEntry>,
    pub out_lamps: [BlockPos; 8],
    pub halt_lamp: BlockPos,
    pub debug_lamps: Vec<(String, BlockPos)>,
}

struct Latch {
    q: Sig,
    qn: Sig,
    q_idx: NodeIdx,
    qn_idx: NodeIdx,
}

impl Latch {
    fn create(b: &mut Builder, init: bool, section: Section) -> Latch {
        let (q, qn, q_idx, qn_idx) = b.sr_latch_create(init, section);
        Latch {
            q,
            qn,
            q_idx,
            qn_idx,
        }
    }
    fn drive(&self, b: &mut Builder, set: &Sig, reset: &Sig) {
        b.sr_latch_drive(self.q_idx, self.qn_idx, set, reset);
    }
}

fn latches(b: &mut Builder, n: usize, init: u32, section: Section) -> Vec<Latch> {
    (0..n)
        .map(|i| Latch::create(b, (init >> i) & 1 == 1, section))
        .collect()
}

fn bits_of(latches: &[Latch]) -> Vec<Sig> {
    latches.iter().map(|l| l.q.clone()).collect()
}
fn bits_n_of(latches: &[Latch]) -> Vec<Sig> {
    latches.iter().map(|l| l.qn.clone()).collect()
}

/// Build the CPU with `words` as initial memory contents
/// (64 words x 16 bits; program and data share the loop memory,
/// store/load access the low byte).
#[allow(clippy::cloned_ref_to_slice_refs)]
pub fn build_cpu(words: &[u16; MEM_WORDS], debug: bool) -> CpuCircuit {
    let mut b = Builder::new();
    let zero = b.zero();
    let const15 = b.const15();

    // ---- Memory planes: 16 comparator rings, descending
    // creation order within each plane so the plain backend's
    // tick order rotates the pattern correctly.
    let mut planes: Vec<Vec<NodeIdx>> = Vec::new();
    for plane in 0..MEM_PLANES {
        let mut elements: Vec<Option<NodeIdx>> = vec![None; RING_LEN];
        for i in (0..RING_LEN).rev() {
            let word = words[i / 2];
            let bit = (word >> plane) & 1 == 1;
            elements[i] = Some(b.add(
                CompileNodeType::Comparator {
                    mode: ComparatorMode::Subtract,
                    far_input: None,
                    facing_diode: false,
                },
                if bit { 15 } else { 0 },
                Section::Memory,
            ));
        }
        let elements: Vec<NodeIdx> = elements.into_iter().map(|e| e.unwrap()).collect();
        for i in 0..RING_LEN {
            let pred = elements[(i + RING_LEN - 1) % RING_LEN];
            b.link(&vec![pred], elements[i], LinkType::Default);
        }
        planes.push(elements);
    }
    // Read tap per plane: element 0 output, delayed/complemented
    // copies for capture gates.
    let mut tap_d: Vec<Sig> = Vec::new();
    let mut tap_n: Vec<Sig> = Vec::new();
    for plane_elements in &planes {
        let tap = vec![plane_elements[0]];
        tap_d.push(b.buffer(&tap, Section::Memory));
        tap_n.push(b.not(&tap, Section::Memory));
    }

    // ---- Phase ring (128 repeaters, two consecutive 1s) and
    // clock ring (40 repeaters, CLK_WIDTH consecutive 1s, first
    // pulse at tick 24).
    let mut phase: Vec<NodeIdx> = Vec::new();
    for i in 0..RING_LEN {
        phase.push(b.repeater(1, if i == 0 || i == 1 { 15 } else { 0 }, Section::Rings));
    }
    for i in 0..RING_LEN {
        let pred = phase[(i + RING_LEN - 1) % RING_LEN];
        b.link(&vec![pred], phase[i], LinkType::Default);
    }
    let mut clock: Vec<NodeIdx> = Vec::new();
    for i in 0..CLK_PERIOD {
        // Ones at positions 14,15,16: tap 0 is high on ticks
        // 24..27, 64..67, ...
        let powered = (14..14 + CLK_WIDTH).contains(&i);
        clock.push(b.repeater(1, if powered { 15 } else { 0 }, Section::Rings));
    }
    for i in 0..CLK_PERIOD {
        let pred = clock[(i + CLK_PERIOD - 1) % CLK_PERIOD];
        b.link(&vec![pred], clock[i], LinkType::Default);
    }
    let clk: Sig = vec![clock[0]];
    let clk_n = b.not(&clk, Section::Rings);
    // Guard: high from 8 ticks before the clock pulse until 7
    // ticks after it ends; memory capture/write assertions are
    // suppressed then (setup-time guard), retrying next lap.
    let guard: Sig = (-8i32..=7)
        .map(|p| clock[p.rem_euclid(CLK_PERIOD as i32) as usize])
        .collect();

    // ---- State latches.
    let state = latches(&mut b, 3, 0, Section::Control); // FETCH=0
    let pc = latches(&mut b, 6, 0, Section::Control);
    let ir = latches(&mut b, 16, 0, Section::Control);
    let regs: Vec<Vec<Latch>> = (0..16)
        .map(|_| latches(&mut b, 8, 0, Section::Regs))
        .collect();
    let load_buf = latches(&mut b, 8, 0, Section::Datapath);
    let z_flag = Latch::create(&mut b, false, Section::Datapath);
    let out_latch = latches(&mut b, 8, 0, Section::Io);
    let halt_latch = Latch::create(&mut b, false, Section::Io);
    let fetch_done = Latch::create(&mut b, false, Section::Control);
    let load_done = Latch::create(&mut b, false, Section::Control);
    let clr_done = Latch::create(&mut b, false, Section::Control);
    let set_done = Latch::create(&mut b, false, Section::Control);

    let state_bits = bits_of(&state);
    let state_bits_n = bits_n_of(&state);
    let pc_bits = bits_of(&pc);
    let pc_bits_n = bits_n_of(&pc);
    let ir_bits = bits_of(&ir);
    let ir_bits_n = bits_n_of(&ir);

    // State one-hot: FETCH 0, EXEC 1, LOAD_WAIT 2, LOAD_WRITE 3,
    // STORE_CLR 4, STORE_SET 5, HALT 6.
    let (state_oh, state_oh_n) = b.decoder(&state_bits, &state_bits_n, Section::Control);
    let (st_fetch, st_exec, _st_load, st_loadw, _st_clr, _st_set, st_halt) = (
        state_oh[0].clone(),
        state_oh[1].clone(),
        state_oh[2].clone(),
        state_oh[3].clone(),
        state_oh[4].clone(),
        state_oh[5].clone(),
        state_oh[6].clone(),
    );
    let (st_fetch_n, st_exec_n, st_load_n, st_clr_n, st_set_n) = (
        state_oh_n[0].clone(),
        state_oh_n[1].clone(),
        state_oh_n[2].clone(),
        state_oh_n[4].clone(),
        state_oh_n[5].clone(),
    );

    // Opcode / register field decoders.
    let (op_oh, op_oh_n) = b.decoder(&ir_bits[12..16], &ir_bits_n[12..16], Section::Decode);
    let (rd_oh, rd_oh_n) = b.decoder(&ir_bits[8..12], &ir_bits_n[8..12], Section::Decode);
    let rs_field: Vec<Sig> = (0..4)
        .map(|i| {
            b.mux(
                &op_oh[op::STORE as usize],
                &op_oh_n[op::STORE as usize],
                &ir_bits[8 + i],
                &ir_bits[4 + i],
                Section::Decode,
            )
        })
        .collect();
    let rs_field_n: Vec<Sig> = rs_field.iter().map(|s| b.not(s, Section::Decode)).collect();
    let (rs_oh, rs_oh_n) = b.decoder(&rs_field, &rs_field_n, Section::Decode);
    let (rt_oh, rt_oh_n) = b.decoder(&ir_bits[0..4], &ir_bits_n[0..4], Section::Decode);
    let _ = (&rd_oh, &rs_oh, &rt_oh);

    let is_alu: Sig = [op::ADD, op::SUB, op::AND, op::XOR, op::OR]
        .iter()
        .flat_map(|o| op_oh[*o as usize].iter().copied())
        .collect();
    let is_ldi = op_oh[op::LDI as usize].clone();
    let is_load = op_oh[op::LOAD as usize].clone();
    let is_store = op_oh[op::STORE as usize].clone();
    let is_halt_op = op_oh[op::HALT as usize].clone();
    let is_out = op_oh[op::OUT as usize].clone();
    let is_sub = op_oh[op::SUB as usize].clone();

    // ---- Register read ports.
    let read_port = |b: &mut Builder, sel_n: &[Sig]| -> Vec<Sig> {
        (0..8)
            .map(|bit| {
                let mut out: Sig = Vec::new();
                for r in 0..16 {
                    let gated = b.and_cond(
                        &regs[r][bit].q,
                        std::slice::from_ref(&sel_n[r]),
                        Section::Regs,
                    );
                    out.extend(gated);
                }
                out
            })
            .collect()
    };
    let port_a = read_port(&mut b, &rs_oh_n);
    let port_b = read_port(&mut b, &rt_oh_n);
    let port_a_n: Vec<Sig> = port_a.iter().map(|s| b.not(s, Section::Datapath)).collect();
    let port_b_n: Vec<Sig> = port_b.iter().map(|s| b.not(s, Section::Datapath)).collect();
    let _ = &port_a_n;

    // ---- ALU.
    let mut sum_bits: Vec<Sig> = Vec::new();
    let mut carry: Sig = is_sub.clone();
    for bit in 0..8 {
        let b_xor = b.xor(&port_b[bit], &is_sub, Section::Datapath);
        let b_xor_n = b.not(&b_xor, Section::Datapath);
        let p = b.xor(&port_a[bit], &b_xor, Section::Datapath);
        let p_n = b.not(&p, Section::Datapath);
        let sum = b.xor(&p, &carry, Section::Datapath);
        let g = b.and_cond(&port_a[bit], &[b_xor_n], Section::Datapath);
        let t = b.and_cond(&carry, &[p_n], Section::Datapath);
        let mut next_carry = g;
        next_carry.extend(t);
        sum_bits.push(sum);
        carry = next_carry;
    }
    let mut alu_result: Vec<Sig> = Vec::new();
    for bit in 0..8 {
        let and_r = b.and_cond(&port_a[bit], &[port_b_n[bit].clone()], Section::Datapath);
        let xor_r = b.xor(&port_a[bit], &port_b[bit], Section::Datapath);
        let mut or_r = port_a[bit].clone();
        or_r.extend(port_b[bit].iter().copied());
        let mut result: Sig = Vec::new();
        // ADD/SUB share the adder result.
        let add_sel_n: Sig = {
            // complement of (ADD or SUB) as a wire: both decoder
            // complement wires merged would be OR of complements
            // (wrong); use a NOT gate on the merged select.
            let mut sel = op_oh[op::ADD as usize].clone();
            sel.extend(op_oh[op::SUB as usize].iter().copied());
            b.not(&sel, Section::Datapath)
        };
        result.extend(b.and_cond(&sum_bits[bit], &[add_sel_n], Section::Datapath));
        result.extend(b.and_cond(
            &and_r,
            &[op_oh_n[op::AND as usize].clone()],
            Section::Datapath,
        ));
        result.extend(b.and_cond(
            &xor_r,
            &[op_oh_n[op::XOR as usize].clone()],
            Section::Datapath,
        ));
        result.extend(b.and_cond(
            &or_r,
            &[op_oh_n[op::OR as usize].clone()],
            Section::Datapath,
        ));
        alu_result.push(result);
    }
    let alu_zero = {
        let all: Sig = alu_result.iter().flatten().copied().collect();
        b.comparator(ComparatorMode::Subtract, &const15, &all, Section::Datapath)
    };
    let alu_nonzero = {
        let all: Sig = alu_result.iter().flatten().copied().collect();
        b.buffer(&all, Section::Datapath)
    };

    // ---- Write data mux: LDI imm / load buffer / ALU result.
    let load_buf_bits = bits_of(&load_buf);
    let mut write_data: Vec<Sig> = Vec::new();
    for bit in 0..8 {
        let imm_or_alu = b.mux(
            &is_ldi,
            &op_oh_n[op::LDI as usize],
            &ir_bits[bit],
            &alu_result[bit],
            Section::Datapath,
        );
        // LOAD_WRITE state selects the load buffer. Complement
        // of the state one-hot is a decoder wire.
        let data = b.mux(
            &st_loadw,
            &state_oh_n[3],
            &load_buf_bits[bit],
            &imm_or_alu,
            Section::Datapath,
        );
        write_data.push(data);
    }
    let write_data_n: Vec<Sig> = write_data
        .iter()
        .map(|s| b.not(s, Section::Datapath))
        .collect();

    // Register write enable: EXEC with ALU/LDI, or LOAD_WRITE.
    let write_en = {
        let mut alu_or_ldi = is_alu.clone();
        alu_or_ldi.extend(is_ldi.iter().copied());
        let term = b.and_cond(&alu_or_ldi, &[st_exec_n.clone()], Section::Control);
        let mut en = term;
        en.extend(st_loadw.iter().copied());
        en
    };
    let write_en_n = b.not(&write_en, Section::Control);
    for r in 0..16 {
        for bit in 0..8 {
            let side = vec![clk_n.clone(), write_en_n.clone(), rd_oh_n[r].clone()];
            let set = b.and_cond(&write_data[bit], &side, Section::Regs);
            let reset = b.and_cond(&write_data_n[bit], &side, Section::Regs);
            regs[r][bit].drive(&mut b, &set, &reset);
        }
    }

    // Z flag, OUT latch, halt latch.
    {
        let flag_wen = b.and_cond(&is_alu, &[st_exec_n.clone()], Section::Control);
        let flag_wen_n = b.not(&flag_wen, Section::Control);
        let side = vec![clk_n.clone(), flag_wen_n];
        let set = b.and_cond(&alu_zero, &side, Section::Datapath);
        let reset = b.and_cond(&alu_nonzero, &side, Section::Datapath);
        z_flag.drive(&mut b, &set, &reset);
    }
    {
        let out_wen = b.and_cond(&is_out, &[st_exec_n.clone()], Section::Control);
        let out_wen_n = b.not(&out_wen, Section::Control);
        for bit in 0..8 {
            let side = vec![clk_n.clone(), out_wen_n.clone()];
            let set = b.and_cond(&port_a[bit], &side, Section::Io);
            let reset = b.and_cond(&port_a_n[bit], &side, Section::Io);
            out_latch[bit].drive(&mut b, &set, &reset);
        }
    }
    {
        let set = b.and_cond(
            &is_halt_op,
            &[clk_n.clone(), st_exec_n.clone()],
            Section::Io,
        );
        halt_latch.drive(&mut b, &set, &zero);
    }

    // ---- PC: incrementer, branch target mux, write enable.
    let branch_taken = {
        let mut taken = op_oh[op::JMP as usize].clone();
        taken.extend(b.and_cond(
            &op_oh[op::JZ as usize],
            &[z_flag.qn.clone()],
            Section::Control,
        ));
        taken.extend(b.and_cond(
            &op_oh[op::JNZ as usize],
            &[z_flag.q.clone()],
            Section::Control,
        ));
        // Only in EXEC (during FETCH the IR still holds the
        // previous instruction).
        b.and_cond(&taken, &[st_exec_n.clone()], Section::Control)
    };
    let branch_taken_n = b.not(&branch_taken, Section::Control);
    let mut pc_inc: Vec<Sig> = Vec::new();
    {
        let mut carry: Sig = const15.clone();
        for bit in 0..6 {
            let inc = b.xor(&pc_bits[bit], &carry, Section::Control);
            let carry_n = b.not(&carry, Section::Control);
            let next_carry = b.and_cond(&pc_bits[bit], &[carry_n], Section::Control);
            pc_inc.push(inc);
            carry = next_carry;
        }
    }
    let pc_wen = {
        let fetch_term = b.and_cond(&fetch_done.q, &[st_fetch_n.clone()], Section::Control);
        let mut en = fetch_term;
        en.extend(branch_taken.iter().copied());
        en
    };
    let pc_wen_n = b.not(&pc_wen, Section::Control);
    for bit in 0..6 {
        let data = b.mux(
            &branch_taken,
            &branch_taken_n,
            &ir_bits[bit],
            &pc_inc[bit],
            Section::Control,
        );
        let data_n = b.not(&data, Section::Control);
        let side = vec![clk_n.clone(), pc_wen_n.clone()];
        let set = b.and_cond(&data, &side, Section::Control);
        let reset = b.and_cond(&data_n, &side, Section::Control);
        pc[bit].drive(&mut b, &set, &reset);
    }
    let _ = &pc_bits_n;

    // ---- FSM next-state logic.
    // Transitions (see CPU.md). Each term is state AND condition.
    let exec_to_fetch_n: Sig = {
        // complement of (load or store or halt) as side wire:
        // AND(state, not-load, not-store, not-halt) via side
        // merge of the three opcode signals.
        let mut side = is_load.clone();
        side.extend(is_store.iter().copied());
        side.extend(is_halt_op.iter().copied());
        side
    };
    let terms: Vec<(usize, Sig)> = vec![
        // FETCH -> EXEC on fetch_done, else stay FETCH
        (
            1,
            b.and_cond(&fetch_done.q, &[st_fetch_n.clone()], Section::Control),
        ),
        (
            0,
            b.and_cond(&fetch_done.qn, &[st_fetch_n.clone()], Section::Control),
        ),
        // EXEC -> LOAD_WAIT / STORE_CLR / HALT / FETCH
        (
            2,
            b.and_cond(&is_load, &[st_exec_n.clone()], Section::Control),
        ),
        (
            4,
            b.and_cond(&is_store, &[st_exec_n.clone()], Section::Control),
        ),
        (
            6,
            b.and_cond(&is_halt_op, &[st_exec_n.clone()], Section::Control),
        ),
        (
            0,
            b.and_cond(&st_exec, &[exec_to_fetch_n], Section::Control),
        ),
        // LOAD_WAIT -> LOAD_WRITE on load_done, else stay
        (
            3,
            b.and_cond(&load_done.q, &[st_load_n.clone()], Section::Control),
        ),
        (
            2,
            b.and_cond(&load_done.qn, &[st_load_n.clone()], Section::Control),
        ),
        // LOAD_WRITE -> FETCH
        (0, st_loadw.clone()),
        // STORE_CLR -> STORE_SET on clr_done, else stay
        (
            5,
            b.and_cond(&clr_done.q, &[st_clr_n.clone()], Section::Control),
        ),
        (
            4,
            b.and_cond(&clr_done.qn, &[st_clr_n.clone()], Section::Control),
        ),
        // STORE_SET -> FETCH on set_done, else stay
        (
            0,
            b.and_cond(&set_done.q, &[st_set_n.clone()], Section::Control),
        ),
        (
            5,
            b.and_cond(&set_done.qn, &[st_set_n.clone()], Section::Control),
        ),
        // HALT -> HALT
        (6, st_halt.clone()),
    ];
    for bit in 0..3 {
        let mut next_bit: Sig = Vec::new();
        for (target, term) in &terms {
            if (target >> bit) & 1 == 1 {
                next_bit.extend(term.iter().copied());
            }
        }
        let next_bit_n = b.not(&next_bit, Section::Control);
        let set = b.and_cond(&next_bit, &[clk_n.clone()], Section::Control);
        let reset = b.and_cond(&next_bit_n, &[clk_n.clone()], Section::Control);
        state[bit].drive(&mut b, &set, &reset);
    }

    // ---- Memory address and match network.
    // Address: PC in FETCH, instruction address field otherwise.
    let mut addr_bits: Vec<Sig> = Vec::new();
    for bit in 0..6 {
        addr_bits.push(b.mux(
            &st_fetch,
            &st_fetch_n,
            &pc_bits[bit],
            &ir_bits[bit],
            Section::Decode,
        ));
    }
    let addr_bits_n: Vec<Sig> = addr_bits
        .iter()
        .map(|s| b.not(s, Section::Decode))
        .collect();
    let (_addr_oh, addr_oh_n) = b.decoder(&addr_bits, &addr_bits_n, Section::Decode);
    // Base match at offset k=127 (clear timing, calibrated in
    // memory_write_offsets); read match is one buffer later
    // (k=0), set match two buffers later (k=1).
    let mut base_match: Sig = Vec::new();
    for a in 0..MEM_WORDS {
        let phase_idx = (RING_LEN - 2 * a + 127) % RING_LEN;
        let gated = b.and_cond(
            &vec![phase[phase_idx]],
            &[addr_oh_n[a].clone()],
            Section::Decode,
        );
        base_match.extend(gated);
    }
    let read_match = b.buffer(&base_match, Section::Decode);
    let set_match = b.buffer(&read_match, Section::Decode);

    // ---- Fetch capture into IR + fetch_done flag.
    {
        let en_side = vec![st_fetch_n.clone(), guard.clone()];
        let mut flag_side = en_side.clone();
        let flag_set = b.and_cond(&read_match, &flag_side, Section::Control);
        flag_side.clear();
        for bit in 0..16 {
            let mut set_side = vec![tap_n[bit].clone()];
            set_side.extend(en_side.iter().cloned());
            let set_and = b.and_cond(&read_match, &set_side, Section::Control);
            let set_sig = b.stretch(&set_and, Section::Control);
            let mut reset_side = vec![tap_d[bit].clone()];
            reset_side.extend(en_side.iter().cloned());
            let reset_and = b.and_cond(&read_match, &reset_side, Section::Control);
            let reset_sig = b.stretch(&reset_and, Section::Control);
            ir[bit].drive(&mut b, &set_sig, &reset_sig);
        }
        // fetch_done cleared in EXEC at the clock pulse.
        let flag_reset = b.and_cond(
            &const15,
            &[clk_n.clone(), st_exec_n.clone()],
            Section::Control,
        );
        fetch_done.drive(&mut b, &flag_set, &flag_reset);
    }

    // ---- Load capture into load buffer + load_done flag.
    {
        let en_side = vec![st_load_n.clone(), guard.clone()];
        let flag_set = b.and_cond(&read_match, &en_side, Section::Control);
        for bit in 0..8 {
            let mut set_side = vec![tap_n[bit].clone()];
            set_side.extend(en_side.iter().cloned());
            let set_and = b.and_cond(&read_match, &set_side, Section::Control);
            let set_sig = b.stretch(&set_and, Section::Control);
            let mut reset_side = vec![tap_d[bit].clone()];
            reset_side.extend(en_side.iter().cloned());
            let reset_and = b.and_cond(&read_match, &reset_side, Section::Control);
            let reset_sig = b.stretch(&reset_and, Section::Control);
            load_buf[bit].drive(&mut b, &set_sig, &reset_sig);
        }
        // load_done cleared in FETCH at the clock pulse.
        let flag_reset = b.and_cond(
            &const15,
            &[clk_n.clone(), st_fetch_n.clone()],
            Section::Control,
        );
        load_done.drive(&mut b, &flag_set, &flag_reset);
    }

    // ---- Store: clear pass then set pass.
    {
        let clear_assert = b.and_cond(
            &base_match,
            &[st_clr_n.clone(), guard.clone()],
            Section::Control,
        );
        for plane in 0..8 {
            let clear_element = planes[plane][2];
            b.link(&clear_assert, clear_element, LinkType::Side);
        }
        let flag_reset = b.and_cond(
            &const15,
            &[clk_n.clone(), st_set_n.clone()],
            Section::Control,
        );
        clr_done.drive(&mut b, &clear_assert, &flag_reset);
    }
    {
        let set_flag_set = b.and_cond(
            &set_match,
            &[st_set_n.clone(), guard.clone()],
            Section::Control,
        );
        for plane in 0..8 {
            let assert = b.and_cond(
                &set_match,
                &[st_set_n.clone(), guard.clone(), port_a_n[plane].clone()],
                Section::Control,
            );
            let set_element = planes[plane][4];
            b.link(&assert, set_element, LinkType::Default);
        }
        let flag_reset = b.and_cond(
            &const15,
            &[clk_n.clone(), st_fetch_n.clone()],
            Section::Control,
        );
        set_done.drive(&mut b, &set_flag_set, &flag_reset);
    }

    // ---- Output lamps and optional debug lamps.
    let mut out_lamps = [BlockPos::new(0, 0, 0); 8];
    for bit in 0..8 {
        let lamp = b.lamp(&out_latch[bit].q, Section::Io);
        out_lamps[bit] = b.graph[lamp].block[0].0;
    }
    let halt_lamp_idx = b.lamp(&halt_latch.q, Section::Io);
    let halt_lamp = b.graph[halt_lamp_idx].block[0].0;
    let mut debug_lamps = Vec::new();
    if debug {
        for bit in 0..16 {
            let lamp = b.lamp(&ir[bit].q, Section::Io);
            debug_lamps.push((format!("ir{bit}"), b.graph[lamp].block[0].0));
        }
        for bit in 0..6 {
            let lamp = b.lamp(&pc[bit].q, Section::Io);
            debug_lamps.push((format!("pc{bit}"), b.graph[lamp].block[0].0));
        }
        for bit in 0..3 {
            let lamp = b.lamp(&state[bit].q, Section::Io);
            debug_lamps.push((format!("state{bit}"), b.graph[lamp].block[0].0));
        }
        for (name, latch) in [
            ("fetch_done", &fetch_done),
            ("load_done", &load_done),
            ("clr_done", &clr_done),
            ("set_done", &set_done),
            ("z", &z_flag),
        ] {
            let lamp = b.lamp(&latch.q, Section::Io);
            debug_lamps.push((name.to_string(), b.graph[lamp].block[0].0));
        }
    }

    let (graph, ticks) = b.finish();
    CpuCircuit {
        graph,
        ticks,
        out_lamps,
        halt_lamp,
        debug_lamps,
    }
}

#[cfg(test)]
mod primitive_tests {
    use super::*;

    /// Does a comparator ring rotate a random pattern correctly
    /// in the plain backend? Element creation order determines
    /// initial tick order; try both.
    #[test]
    fn comparator_ring_rotation() {
        for descending in [false, true] {
            let n = 64usize;
            let mut rng = 0x1234_5678_9abc_def0u64;
            let mut pattern = Vec::new();
            for _ in 0..n {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                pattern.push(rng & 1 == 1);
            }
            let mut b = Builder::new();
            let empty: Sig = Vec::new();
            let mut elements: Vec<Option<NodeIdx>> = vec![None; n];
            let order: Vec<usize> = if descending {
                (0..n).rev().collect()
            } else {
                (0..n).collect()
            };
            for &i in &order {
                let idx = b.add(
                    CompileNodeType::Comparator {
                        mode: ComparatorMode::Subtract,
                        far_input: None,
                        facing_diode: false,
                    },
                    if pattern[i] { 15 } else { 0 },
                    Section::Memory,
                );
                elements[i] = Some(idx);
            }
            let elements: Vec<NodeIdx> = elements.into_iter().map(|e| e.unwrap()).collect();
            for i in 0..n {
                let pred = elements[(i + n - 1) % n];
                b.link(&vec![pred], elements[i], LinkType::Default);
                let _ = &empty;
            }
            let positions: Vec<BlockPos> =
                elements.iter().map(|e| b.graph[*e].block[0].0).collect();
            let (graph, ticks) = b.finish();
            let mut backend = compile_backend(graph, ticks, &CompilerOptions::default());
            let ids: Vec<NodeId> = positions.iter().map(|p| backend.pos_map[p]).collect();
            let mut ok = true;
            for t in 1..=200usize {
                backend.tick();
                for i in 0..n {
                    let expected = pattern[(i + n - (t % n)) % n];
                    let actual = backend.nodes[ids[i]].output_power > 0;
                    if actual != expected {
                        if ok {
                            eprintln!(
                                "descending={descending} first mismatch t={t} i={i} expected {expected} actual {actual}"
                            );
                        }
                        ok = false;
                    }
                }
            }
            eprintln!("comparator ring descending={descending} rotation ok={ok}");
        }
    }

    /// SR latch flips on a 1-tick set pulse and holds.
    #[test]
    fn sr_latch_pulse() {
        let mut b = Builder::new();
        // Pulse source: repeater ring of 16 with a single 1,
        // tapped at position 0 gives a 1-tick pulse every 16.
        let n = 16usize;
        let mut ring = Vec::new();
        for i in 0..n {
            ring.push(b.add(
                CompileNodeType::Repeater {
                    delay: 1,
                    facing_diode: false,
                },
                if i == 8 || i == 9 { 15 } else { 0 },
                Section::Rings,
            ));
        }
        for i in 0..n {
            let pred = ring[(i + n - 1) % n];
            b.link(&vec![pred], ring[i], LinkType::Default);
        }
        let pulse = vec![ring[0]];
        let zero = b.zero();
        let (q, _qn) = b.sr_latch(&pulse, &zero, false, Section::Regs);
        let q_pos = b.graph[q[0]].block[0].0;
        let (graph, ticks) = b.finish();
        let mut backend = compile_backend(graph, ticks, &CompilerOptions::default());
        let q_id = backend.pos_map[&q_pos];
        let mut trace = Vec::new();
        for _ in 0..40 {
            backend.tick();
            trace.push(backend.nodes[q_id].output_power > 0);
        }
        eprintln!("sr latch q trace: {trace:?}");
        assert!(trace[10], "latch should be set after pulse");
        assert!(trace[39], "latch should hold");
    }

    /// Memory plane write timing with duplicated cells: each
    /// word occupies two consecutive ring elements (period 128),
    /// so a 2-tick write assertion clears/sets both copies of
    /// exactly one word. For each match offset k, which word
    /// actually gets cleared/set?
    #[test]
    fn memory_write_offsets() {
        for mode in ["clear", "set"] {
            let mut hits = Vec::new();
            for k in 0..128usize {
                let n = 128usize;
                let target = 5usize;
                let mut b = Builder::new();
                let init_bit = mode == "clear";
                let mut elements: Vec<Option<NodeIdx>> = vec![None; n];
                for i in (0..n).rev() {
                    elements[i] = Some(b.add(
                        CompileNodeType::Comparator {
                            mode: ComparatorMode::Subtract,
                            far_input: None,
                            facing_diode: false,
                        },
                        if init_bit { 15 } else { 0 },
                        Section::Memory,
                    ));
                }
                let elements: Vec<NodeIdx> = elements.into_iter().map(|e| e.unwrap()).collect();
                for i in 0..n {
                    let pred = elements[(i + n - 1) % n];
                    b.link(&vec![pred], elements[i], LinkType::Default);
                }
                // Phase ring: two consecutive 1s (2-tick pulses).
                let mut phase = Vec::new();
                for i in 0..n {
                    phase.push(b.add(
                        CompileNodeType::Repeater {
                            delay: 1,
                            facing_diode: false,
                        },
                        if i == 0 || i == 1 { 15 } else { 0 },
                        Section::Rings,
                    ));
                }
                for i in 0..n {
                    let pred = phase[(i + n - 1) % n];
                    b.link(&vec![pred], phase[i], LinkType::Default);
                }
                let zero = b.zero();
                let phase_idx = (n - 2 * target + k) % n;
                let match_sig = b.and_cond(
                    &vec![phase[phase_idx]],
                    std::slice::from_ref(&zero),
                    Section::Decode,
                );
                let assert_sig = b.and_cond(&match_sig, &[zero], Section::Control);
                if mode == "clear" {
                    b.link(&assert_sig, elements[2], LinkType::Side);
                } else {
                    b.link(&assert_sig, elements[4], LinkType::Default);
                }
                let positions: Vec<BlockPos> =
                    elements.iter().map(|e| b.graph[*e].block[0].0).collect();
                let (graph, ticks) = b.finish();
                let mut backend = compile_backend(graph, ticks, &CompilerOptions::default());
                for _ in 0..260 {
                    backend.tick();
                }
                // At tick 260, element i holds a copy of word
                // ((i - 260) mod 128) / 2.
                let mut changed: Vec<usize> = Vec::new();
                for i in 0..n {
                    let id = backend.pos_map[&positions[i]];
                    let bit = backend.nodes[id].output_power > 0;
                    if bit != init_bit {
                        let word = ((i + n - (260 % n)) % n) / 2;
                        if !changed.contains(&word) {
                            changed.push(word);
                        }
                    }
                }
                changed.sort_unstable();
                if changed == vec![target] {
                    hits.push(k);
                }
            }
            eprintln!("memory {mode}: offsets hitting target word: {hits:?}");
            assert!(!hits.is_empty(), "no offset works for {mode}");
        }
    }
    /// Read capture timing: tap element 0, capture into an SR
    /// latch via AND gates + delay-2 repeater stretchers. Word
    /// pattern distinguishes target from neighbours. Search the
    /// match offset k for both bit values.
    #[test]
    fn memory_read_capture_offsets() {
        for target_bit in [true, false] {
            let mut hits = Vec::new();
            for k in 0..128usize {
                let n = 128usize;
                let target = 5usize;
                let mut b = Builder::new();
                let mut elements: Vec<Option<NodeIdx>> = vec![None; n];
                for i in (0..n).rev() {
                    let word = i / 2;
                    let bit = if word == target {
                        target_bit
                    } else {
                        !target_bit
                    };
                    elements[i] = Some(b.add(
                        CompileNodeType::Comparator {
                            mode: ComparatorMode::Subtract,
                            far_input: None,
                            facing_diode: false,
                        },
                        if bit { 15 } else { 0 },
                        Section::Memory,
                    ));
                }
                let elements: Vec<NodeIdx> = elements.into_iter().map(|e| e.unwrap()).collect();
                for i in 0..n {
                    let pred = elements[(i + n - 1) % n];
                    b.link(&vec![pred], elements[i], LinkType::Default);
                }
                let mut phase = Vec::new();
                for i in 0..n {
                    phase.push(b.add(
                        CompileNodeType::Repeater {
                            delay: 1,
                            facing_diode: false,
                        },
                        if i == 0 || i == 1 { 15 } else { 0 },
                        Section::Rings,
                    ));
                }
                for i in 0..n {
                    let pred = phase[(i + n - 1) % n];
                    b.link(&vec![pred], phase[i], LinkType::Default);
                }
                let zero = b.zero();
                let phase_idx = (n - 2 * target + k) % n;
                let match_sig = b.and_cond(
                    &vec![phase[phase_idx]],
                    std::slice::from_ref(&zero),
                    Section::Decode,
                );
                let tap = vec![elements[0]];
                let tap_d = b.buffer(&tap, Section::Memory);
                let tap_n = b.not(&tap, Section::Memory);
                let set_and = b.and_cond(&match_sig, &[tap_n, zero.clone()], Section::Control);
                let reset_and = b.and_cond(&match_sig, &[tap_d, zero], Section::Control);
                let stretch = |b: &mut Builder, sig: &Sig| -> Sig {
                    let rep = b.add(
                        CompileNodeType::Repeater {
                            delay: 2,
                            facing_diode: false,
                        },
                        0,
                        Section::Control,
                    );
                    b.link(sig, rep, LinkType::Default);
                    vec![rep]
                };
                let set_sig = stretch(&mut b, &set_and);
                let reset_sig = stretch(&mut b, &reset_and);
                let (q, _qn) = b.sr_latch(&set_sig, &reset_sig, !target_bit, Section::Regs);
                let q_pos = b.graph[q[0]].block[0].0;
                let (graph, ticks) = b.finish();
                let mut backend = compile_backend(graph, ticks, &CompilerOptions::default());
                for _ in 0..260 {
                    backend.tick();
                }
                let captured = backend.nodes[backend.pos_map[&q_pos]].output_power > 0;
                if captured == target_bit {
                    hits.push(k);
                }
            }
            eprintln!("memory read target_bit={target_bit}: offsets {hits:?}");
            assert!(!hits.is_empty());
        }
    }
}

#[cfg(test)]
mod cpu_tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum Config {
        Plain,
        UpstreamOpt,
        Abstract,
        AbstractJit,
        AbstractJitForced,
        UpstreamJitForced,
    }

    pub struct BuiltCpu {
        pub backend: DirectBackend,
        pub out_ids: [NodeId; 8],
        pub halt_id: NodeId,
        pub debug_ids: Vec<(String, NodeId)>,
        pub nodes: usize,
        pub links: usize,
        pub compile_time: Duration,
    }

    pub fn build(
        words: &[u16; MEM_WORDS],
        config: Config,
        profiling: bool,
        debug: bool,
    ) -> BuiltCpu {
        let start = Instant::now();
        let circuit = build_cpu(words, debug);
        let mut graph = circuit.graph;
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
            DedupLinks.run_pass(&mut graph, &options, &input, &mut infos);
            ConstantFold.run_pass(&mut graph, &options, &input, &mut infos);
            if matches!(
                config,
                Config::Abstract | Config::AbstractJit | Config::AbstractJitForced
            ) {
                AnalogLut.run_pass(&mut graph, &options, &input, &mut infos);
                ConeAbstract.run_pass(&mut graph, &options, &input, &mut infos);
                LoopMemory.run_pass(&mut graph, &options, &input, &mut infos);
            }
            crate::passes::analysis::ss_set_analysis::SSSetAnalysis
                .run_pass(&mut graph, &options, &input, &mut infos);
            UnreachableOutput.run_pass(&mut graph, &options, &input, &mut infos);
            ConstantCoalesce.run_pass(&mut graph, &options, &input, &mut infos);
            Coalesce.run_pass(&mut graph, &options, &input, &mut infos);
        }
        let nodes = graph.node_count();
        let links = graph.edge_count();
        let options = CompilerOptions {
            profiling: crate::ProfilingConfig {
                enabled: profiling,
                ..Default::default()
            },
            jit: crate::JitConfig {
                enabled: config == Config::AbstractJit,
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
            ..Default::default()
        };
        let mut backend = compile_backend(graph, circuit.ticks, &options);
        if matches!(
            config,
            Config::AbstractJitForced | Config::UpstreamJitForced
        ) {
            backend.jit_force_compile_sync();
        }
        let out_ids = circuit
            .out_lamps
            .map(|pos| *backend.pos_map.get(&pos).expect("out lamp survived passes"));
        let halt_id = *backend
            .pos_map
            .get(&circuit.halt_lamp)
            .expect("halt lamp survived passes");
        let debug_ids = circuit
            .debug_lamps
            .iter()
            .filter_map(|(name, pos)| backend.pos_map.get(pos).map(|id| (name.clone(), *id)))
            .collect();
        BuiltCpu {
            backend,
            out_ids,
            halt_id,
            debug_ids,
            nodes,
            links,
            compile_time: start.elapsed(),
        }
    }

    pub struct RunResult {
        pub out_trace: Vec<(u64, u8)>,
        pub halt_tick: Option<u64>,
        pub ticks_run: u64,
    }

    pub fn run(built: &mut BuiltCpu, max_ticks: u64) -> RunResult {
        let mut out_trace = Vec::new();
        let mut last_out: Option<u8> = None;
        let mut halt_tick = None;
        for tick in 1..=max_ticks {
            built.backend.tick();
            let value = built
                .out_ids
                .iter()
                .enumerate()
                .fold(0u8, |acc, (bit, id)| {
                    if built.backend.nodes[*id].powered {
                        acc | (1 << bit)
                    } else {
                        acc
                    }
                });
            if last_out != Some(value) {
                out_trace.push((tick, value));
                last_out = Some(value);
            }
            if built.backend.nodes[built.halt_id].powered {
                halt_tick = Some(tick);
                break;
            }
        }
        RunResult {
            out_trace,
            halt_tick,
            ticks_run: halt_tick.unwrap_or(max_ticks),
        }
    }

    pub fn words(program: &[u16]) -> [u16; MEM_WORDS] {
        let mut words = [0u16; MEM_WORDS];
        words[..program.len()].copy_from_slice(program);
        words
    }

    fn debug_state(built: &BuiltCpu) -> String {
        let mut ir = 0u32;
        let mut pc = 0u32;
        let mut state = 0u32;
        let mut flags = Vec::new();
        for (name, id) in &built.debug_ids {
            let on = built.backend.nodes[*id].powered;
            if let Some(bit) = name.strip_prefix("ir") {
                if on {
                    ir |= 1 << bit.parse::<u32>().unwrap();
                }
            } else if let Some(bit) = name.strip_prefix("pc") {
                if on {
                    pc |= 1 << bit.parse::<u32>().unwrap();
                }
            } else if let Some(bit) = name.strip_prefix("state") {
                if on {
                    state |= 1 << bit.parse::<u32>().unwrap();
                }
            } else if on {
                flags.push(name.clone());
            }
        }
        format!("ir={ir:#06x} pc={pc} state={state} flags={flags:?}")
    }

    /// Run a program in all three configs; output traces and
    /// halt ticks must match exactly, final output must equal
    /// `expected_out` sequence (values only).
    fn check_program(name: &str, program: &[u16], expected_out: &[u8]) {
        let words = words(program);
        type Trace = (Vec<(u64, u8)>, Option<u64>);
        let mut reference: Option<Trace> = None;
        for config in [
            Config::Plain,
            Config::UpstreamOpt,
            Config::Abstract,
            Config::AbstractJit,
            Config::AbstractJitForced,
            Config::UpstreamJitForced,
        ] {
            if let Ok(only) = std::env::var("PERF_ONLY")
                && !only.split(',').any(|name| name == format!("{config:?}"))
            {
                continue;
            }
            let mut built = build(&words, config, false, true);
            let result = run(&mut built, 200_000);
            eprintln!(
                "{name} {config:?}: nodes={} links={} halt_tick={:?} out={:?} {}",
                built.nodes,
                built.links,
                result.halt_tick,
                result.out_trace,
                debug_state(&built)
            );
            assert!(
                result.halt_tick.is_some(),
                "{name} {config:?} did not halt; {}",
                debug_state(&built)
            );
            let settled: Vec<u8> = result
                .out_trace
                .iter()
                .enumerate()
                .filter(|(i, (tick, _))| {
                    let next = result
                        .out_trace
                        .get(i + 1)
                        .map(|(t, _)| *t)
                        .unwrap_or(tick + 100);
                    next - tick >= 5
                })
                .map(|(_, (_, v))| *v)
                .collect();
            let values: Vec<u8> = settled.into_iter().filter(|v| *v != 0).collect();
            assert_eq!(values, expected_out, "{name} {config:?} output values");
            match &reference {
                None => reference = Some((result.out_trace, result.halt_tick)),
                Some((trace, halt)) => {
                    assert_eq!(&result.out_trace, trace, "{name} {config:?} trace diverged");
                    assert_eq!(
                        result.halt_tick, *halt,
                        "{name} {config:?} halt tick diverged"
                    );
                }
            }
        }
    }

    #[test]
    fn cpu_ldi_out_halt() {
        // r1 = 42; out r1; halt
        check_program("ldi", &[ldi(1, 42), out(1), halt()], &[42]);
    }

    #[test]
    fn cpu_sum_1_to_10() {
        // r1=sum=0, r2=i=1, r3=11, r4=1
        // loop: r1+=r2; r2+=r4; r5=r3-r2; jnz loop; out r1; halt
        let program = [
            ldi(1, 0),
            ldi(2, 1),
            ldi(3, 11),
            ldi(4, 1),
            enc(op::ADD, 1, 1, 2), // 4 loop
            enc(op::ADD, 2, 2, 4),
            enc(op::SUB, 5, 3, 2),
            jnz(4),
            out(1),
            halt(),
        ];
        check_program("sum", &program, &[55]);
    }

    #[test]
    fn cpu_fibonacci() {
        // r1=0, r2=1, r3=counter=10, r4=1
        // loop: r5=r1+r2; r1=r2; r2=r5; r3-=r4; jnz loop; out r2; halt
        let program = [
            ldi(1, 0),
            ldi(2, 1),
            ldi(3, 10),
            ldi(4, 1),
            enc(op::ADD, 5, 1, 2), // 4 loop
            enc(op::OR, 1, 2, 2),
            enc(op::OR, 2, 5, 5),
            enc(op::SUB, 3, 3, 4),
            jnz(4),
            out(2),
            halt(),
        ];
        // After 10 iterations r2 = fib(11) = 89 with fib(1)=1.
        check_program("fib", &program, &[89]);
    }

    #[test]
    fn cpu_logic_ops() {
        // r1=0xca, r2=0xa6; out r1&r2=0x8a; out r1^r2=0x6c;
        // out r1|r2=0xee; out r1-r2=0x24; halt
        let program = [
            ldi(1, 0xca),
            ldi(2, 0xa6),
            enc(op::AND, 3, 1, 2),
            out(3),
            enc(op::XOR, 4, 1, 2),
            out(4),
            enc(op::OR, 5, 1, 2),
            out(5),
            enc(op::SUB, 6, 1, 2),
            out(6),
            halt(),
        ];
        check_program("logic", &program, &[0x82, 0x6c, 0xee, 0x24]);
    }

    #[test]
    fn cpu_memory_store_load() {
        // r1=0xa5; store [60]=r1; r1=0x3c; store [60]=r1
        // (overwrite: clear pass must erase 0xa5); r2=load [60];
        // out r2; store [61]=r2; r3=load [61]; out r3 (same
        // value, not in trace); r4=load [62] (zero); halt.
        // Final distinct output is 0x3c.
        let program = [
            ldi(1, 0xa5),
            store(1, 60),
            ldi(1, 0x3c),
            store(1, 60),
            load(2, 60),
            out(2),
            store(2, 61),
            load(3, 61),
            load(4, 62),
            enc(op::ADD, 5, 3, 4),
            out(5),
            halt(),
        ];
        check_program("memory", &program, &[0x3c]);
    }

    #[test]
    fn cpu_branch_and_jump() {
        // r1=5; r2=5; r3=r1-r2 (zero); jz skip; ldi r4,0xee;
        // skip: jmp end; ldi r4,0xdd; end: ldi r4,0x77; out r4; halt
        let program = [
            ldi(1, 5),
            ldi(2, 5),
            enc(op::SUB, 3, 1, 2),
            jz(5),
            ldi(4, 0xee),
            jmp(7), // 5
            ldi(4, 0xdd),
            ldi(4, 0x77), // 7
            out(4),
            halt(),
        ];
        check_program("branch", &program, &[0x77]);
    }

    #[test]
    #[ignore]
    fn cpu_memory_trace() {
        let program = [
            ldi(1, 0xa5),
            store(1, 60),
            ldi(1, 0x3c),
            store(1, 60),
            load(2, 60),
            out(2),
            halt(),
        ];
        let words = words(&program);
        let mut built = build(&words, Config::Plain, false, true);
        let mut last = String::new();
        for tick in 1..=6000u64 {
            built.backend.tick();
            let now = debug_state(&built);
            if now != last {
                eprintln!("t={tick} {now}");
                last = now;
            }
            if built.backend.nodes[built.halt_id].powered {
                eprintln!("halt at {tick}");
                break;
            }
        }
    }

    #[test]
    #[ignore]
    fn cpu_pass_breakdown() {
        let program = [ldi(1, 42), out(1), halt()];
        let words = words(&program);
        let circuit = build_cpu(&words, false);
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
        let report = |graph: &CompileGraph, label: &str| {
            let mut kinds: std::collections::BTreeMap<String, usize> = Default::default();
            for idx in graph.node_indices() {
                let name = format!("{:?}", graph[idx].ty);
                let name = name.split([' ', '{', '(']).next().unwrap().to_string();
                *kinds.entry(name).or_default() += 1;
            }
            eprintln!(
                "{label}: nodes={} links={} kinds={kinds:?}",
                graph.node_count(),
                graph.edge_count()
            );
        };
        report(&graph, "initial");
        DedupLinks.run_pass(&mut graph, &options, &input, &mut infos);
        report(&graph, "dedup");
        ConstantFold.run_pass(&mut graph, &options, &input, &mut infos);
        report(&graph, "constant_fold");
        AnalogLut.run_pass(&mut graph, &options, &input, &mut infos);
        report(&graph, "analog_lut");
        ConeAbstract.run_pass(&mut graph, &options, &input, &mut infos);
        report(&graph, "cone");
        LoopMemory.run_pass(&mut graph, &options, &input, &mut infos);
        report(&graph, "loop_memory");
        UnreachableOutput.run_pass(&mut graph, &options, &input, &mut infos);
        report(&graph, "unreachable");
        ConstantCoalesce.run_pass(&mut graph, &options, &input, &mut infos);
        report(&graph, "constant_coalesce");
        Coalesce.run_pass(&mut graph, &options, &input, &mut infos);
        report(&graph, "coalesce");
    }

    fn bench_program(name: &str, program: &[u16], fixed_ticks: Option<u64>) {
        let words = words(program);
        for config in [
            Config::Plain,
            Config::UpstreamOpt,
            Config::Abstract,
            Config::AbstractJit,
            Config::AbstractJitForced,
            Config::UpstreamJitForced,
        ] {
            if let Ok(only) = std::env::var("PERF_ONLY")
                && !only.split(',').any(|name| name == format!("{config:?}"))
            {
                continue;
            }
            // Warmup.
            {
                let mut built = build(&words, config, false, false);
                if let Some(t) = fixed_ticks {
                    for _ in 0..t / 10 {
                        built.backend.tick();
                    }
                } else {
                    run(&mut built, 500_000);
                }
            }
            let mut tick_times = Vec::new();
            let mut compile_times = Vec::new();
            let mut ticks_run = 0u64;
            let mut nodes = 0;
            let mut links = 0;
            for _ in 0..5 {
                let mut built = build(&words, config, false, false);
                compile_times.push(built.compile_time);
                nodes = built.nodes;
                links = built.links;
                let start = Instant::now();
                if let Some(t) = fixed_ticks {
                    for _ in 0..t {
                        built.backend.tick();
                    }
                    ticks_run = t;
                } else {
                    let result = run(&mut built, 500_000);
                    ticks_run = result.ticks_run;
                    assert!(result.halt_tick.is_some(), "{name} {config:?} did not halt");
                }
                tick_times.push(start.elapsed());
            }
            tick_times.sort();
            compile_times.sort();
            let tick_med = tick_times[tick_times.len() / 2];
            let compile_med = compile_times[compile_times.len() / 2];
            // Stats + counters + hot/cold from a profiling run.
            let mut built = build(&words, config, true, false);
            if let Some(t) = fixed_ticks {
                for _ in 0..t {
                    built.backend.tick();
                }
            } else {
                run(&mut built, 500_000);
            }
            let stats = built.backend.stats();
            let counters = built.backend.counters();
            let (push, pop) = built.backend.scheduler_counters();
            let kinds = |counts: &[u64; 16]| {
                super::NODE_KIND_NAMES
                    .iter()
                    .zip(counts.iter())
                    .filter(|(_, c)| **c > 0)
                    .map(|(n, c)| format!("{n}={:.1}", *c as f64 / ticks_run as f64))
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            let node_kinds = super::NODE_KIND_NAMES
                .iter()
                .zip(stats.nodes_by_kind.iter())
                .filter(|(_, c)| **c > 0)
                .map(|(n, c)| format!("{n}={c}"))
                .collect::<Vec<_>>()
                .join(" ");
            let (cb_tick, cb_notify, cb_eval, cb_grow) = built.backend.jit_callback_counts();
            eprintln!(
                "bench {name} {config:?} nodes={nodes} links={links} compile={compile_med:.2?} ticks={ticks_run} tick_total={tick_med:.2?} ns/tick={:.0} rtps={:.0} jit_nodes={} jit_compile={:?} cb/tick tick={:.2} notify={:.2} eval={:.2} grow={:.3}",
                tick_med.as_nanos() as f64 / ticks_run as f64,
                ticks_run as f64 / tick_med.as_secs_f64(),
                built.backend.jit_segment_nodes(),
                built.backend.jit_compile_time(),
                cb_tick as f64 / ticks_run as f64,
                cb_notify as f64 / ticks_run as f64,
                cb_eval as f64 / ticks_run as f64,
                cb_grow as f64 / ticks_run as f64
            );
            eprintln!(
                "stats {name} {config:?} working_set={}B lut_state={}B sched={}B kinds[{node_kinds}] tick_nodes/tick={:.1} [{}] updates/tick={:.1} [{}] notif/tick={:.1} sched_push/tick={:.1} sched_pop/tick={:.1}",
                stats.total_bytes,
                stats.lut_state_bytes,
                stats.scheduler_bytes,
                counters.total_tick_nodes() as f64 / ticks_run as f64,
                kinds(&counters.tick_nodes),
                counters.total_updates() as f64 / ticks_run as f64,
                kinds(&counters.updates),
                counters.notifications as f64 / ticks_run as f64,
                push as f64 / ticks_run as f64,
                pop as f64 / ticks_run as f64,
            );
            if config == Config::Abstract {
                for line in built.backend.hot_cold_report().lines() {
                    eprintln!("hotcold {name} {line}");
                }
                if let Ok(path) = std::env::var("CPU_DOT") {
                    let _ = std::fs::write(
                        format!("{path}-{name}-abstract.dot"),
                        format!("{}", built.backend),
                    );
                }
            }
            if config == Config::UpstreamOpt
                && let Ok(path) = std::env::var("CPU_DOT")
            {
                let _ = std::fs::write(
                    format!("{path}-{name}-upstream.dot"),
                    format!("{}", built.backend),
                );
            }
        }
    }

    #[test]
    #[ignore]
    fn cpu_bench() {
        // Dense: ALU loop, sum 1..=255 (wraps mod 256), 255
        // iterations of ADD/ADD/SUB/JNZ.
        let dense = [
            ldi(1, 0),
            ldi(2, 1),
            ldi(3, 0), // limit wraps: stop when i == 0 after 255 increments
            ldi(4, 1),
            enc(op::ADD, 1, 1, 2),
            enc(op::ADD, 2, 2, 4),
            enc(op::SUB, 5, 3, 2),
            jnz(4),
            out(1),
            halt(),
        ];
        bench_program("dense_alu", &dense, None);
        // Sparse: load/increment/store loop, 100 iterations.
        let sparse = [
            ldi(1, 0),
            store(1, 60),
            ldi(2, 100),
            ldi(4, 1),
            load(1, 60), // 4 loop
            enc(op::ADD, 1, 1, 4),
            store(1, 60),
            enc(op::SUB, 2, 2, 4),
            jnz(4),
            load(1, 60),
            out(1),
            halt(),
        ];
        bench_program("sparse_mem", &sparse, None);
        // Idle: halted CPU, rings still rotating.
        bench_program("idle_halt", &[halt()], Some(100_000));
    }
}
