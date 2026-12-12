use crate::analog_formula::AnalogFormula;
use mchprs_blocks::blocks::{ComparatorMode, Instrument};
use mchprs_blocks::BlockPos;
// use petgraph::stable_graph::{NodeIndex, StableGraph};
use smallvec::SmallVec;
use stable_graph::{NodeIndex, StableGraph};

mod stable_graph;

pub use stable_graph::{Direction, EdgeRef};
pub type NodeIdx = NodeIndex<u32>;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum NodeType {
    Repeater {
        delay: u8,
        facing_diode: bool,
    },
    Torch,
    Comparator {
        mode: ComparatorMode,
        far_input: Option<u8>,
        facing_diode: bool,
    },
    Lamp,
    Button,
    Lever,
    PressurePlate,
    Trapdoor,
    Wire,
    Constant,
    NoteBlock {
        instrument: Instrument,
        note: u8,
    },
    /// A one-input analog lookup table, produced by abstraction passes.
    ///
    /// The input is the strongest default input strength (after link decay).
    /// In steady state the output is `table[input]`, produced with a
    /// 1 redstone tick delay. Output strengths are exact; they are never
    /// rounded to a type group.
    ///
    /// The table alone does not determine the transient behaviour of the
    /// repeater layer this abstracts: a repeater whose contribution is
    /// dominated in steady state can still be the only one powered during
    /// a transient, because each repeater notices threshold crossings (and
    /// extends short pulses) independently. `contributions[a]` is therefore
    /// the output contribution of a virtual delay-1 repeater that powers
    /// when the input exceeds `a` (0 if there is none), and the backend
    /// simulates those virtual repeaters. The invariant is
    /// `table[x] == max(table[0], max { contributions[a] : a < x })`, so
    /// `table` is non-decreasing.
    AnalogLut1 {
        table: [u8; 16],
        contributions: [u8; 15],
    },
    /// A two-input analog lookup table. The default input is `a`, the
    /// side input is `b` (the comparator convention), and in steady
    /// state the output is `table[a * 16 + b]` after a 1 redstone tick
    /// delay. When the table exactly matches a known formula
    /// ([`AnalogFormula::fit`]), the backend evaluates the formula
    /// instead of storing the table.
    ///
    /// Transient semantics depend on `contributions`:
    /// - `Some((base, contributions_a, contributions_b))`: the node is
    ///   two merged repeater layers. Each entry is a virtual delay-1
    ///   repeater contribution per input threshold, simulated exactly
    ///   like `AnalogLut1`, and the output is the maximum powered
    ///   contribution (or `base`). The invariant is
    ///   `table[a * 16 + b] == max(base, max { contributions_a[i] : i < a },
    ///   max { contributions_b[i] : i < b })`.
    /// - `None`: each input passes through a bank of threshold
    ///   repeaters (levels 1..=15), so short pulses on either input are
    ///   extended per level, and the delayed levels index the table.
    AnalogLut2 {
        table: Box<[u8; 256]>,
        contributions: Option<(u8, [u8; 15], [u8; 15])>,
    },
    /// A read port of a repeater loop memory: a ring of delay-1
    /// repeaters whose powered pattern rotates by one position per
    /// redstone tick. Instead of simulating the ring, the output is
    /// computed lazily from the tick generation:
    /// `slots[(offset - tick_gen) mod period]`, outputting 15 or 0.
    /// The backend only wakes the node at run boundaries of the slot
    /// pattern. Write ports and comparator loops are not supported yet;
    /// the abstraction pass only folds rings without external inputs.
    LoopMemory {
        slots: Box<[bool]>,
        offset: u16,
    },
}

impl NodeType {
    /// Build an `AnalogLut1` from a steady-state table alone, deriving the
    /// virtual repeaters from the table's record highs. This reproduces
    /// short-pulse extension for the steps of the table, but not transient
    /// contributions of dominated repeaters; abstraction passes that know
    /// the original layer should supply exact `contributions` instead.
    pub fn analog_lut1(table: [u8; 16]) -> NodeType {
        let mut contributions = [0u8; 15];
        let mut highest = table[0];
        for (a, contribution) in contributions.iter_mut().enumerate() {
            if table[a + 1] > highest {
                *contribution = table[a + 1];
                highest = table[a + 1];
            }
        }
        NodeType::AnalogLut1 {
            table,
            contributions,
        }
    }

    /// Build an `AnalogLut2` that computes a known formula, with the
    /// threshold-bank transient semantics.
    pub fn analog_lut2_formula(formula: AnalogFormula) -> NodeType {
        NodeType::AnalogLut2 {
            table: formula.table(),
            contributions: None,
        }
    }

    /// Build an `AnalogLut2` from a steady-state table, with the
    /// threshold-bank transient semantics.
    pub fn analog_lut2_table(table: Box<[u8; 256]>) -> NodeType {
        NodeType::AnalogLut2 {
            table,
            contributions: None,
        }
    }
}

impl NodeType {
    pub fn is_normally_input(&self) -> bool {
        matches!(
            self,
            NodeType::Button | NodeType::Lever | NodeType::PressurePlate
        )
    }

    pub fn is_normally_output(&self) -> bool {
        matches!(
            self,
            NodeType::Trapdoor | NodeType::Lamp | NodeType::NoteBlock { .. }
        )
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NodeState {
    pub powered: bool,
    pub repeater_locked: bool,
    pub output_strength: u8,
    pub pending_tick: bool,
}

impl NodeState {
    pub fn simple(powered: bool) -> NodeState {
        NodeState {
            powered,
            output_strength: if powered { 15 } else { 0 },
            ..Default::default()
        }
    }

    pub fn repeater(powered: bool, locked: bool) -> NodeState {
        NodeState {
            powered,
            repeater_locked: locked,
            output_strength: if powered { 15 } else { 0 },
            ..Default::default()
        }
    }

    pub fn ss(ss: u8) -> NodeState {
        NodeState {
            output_strength: ss,
            ..Default::default()
        }
    }

    pub fn comparator(powered: bool, ss: u8) -> NodeState {
        NodeState {
            powered,
            output_strength: ss,
            ..Default::default()
        }
    }
}

#[derive(Debug, Default)]
pub struct Annotations {}

#[derive(Debug)]
pub struct CompileNode {
    pub ty: NodeType,
    pub block: SmallVec<[(BlockPos, u32); 1]>,
    pub name: Option<String>,
    pub state: NodeState,

    pub is_input: bool,
    pub is_output: bool,
    pub annotations: Annotations,
}

impl CompileNode {
    pub fn is_removable(&self) -> bool {
        !self.is_input && !self.is_output && !self.state.pending_tick
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinkType {
    Default,
    Side,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompileLink {
    pub ty: LinkType,
    pub ss: u8,
}

impl CompileLink {
    pub fn new(ty: LinkType, ss: u8) -> CompileLink {
        CompileLink { ty, ss }
    }

    pub fn default(ss: u8) -> CompileLink {
        CompileLink {
            ty: LinkType::Default,
            ss,
        }
    }

    pub fn side(ss: u8) -> CompileLink {
        CompileLink {
            ty: LinkType::Side,
            ss,
        }
    }
}

pub type CompileGraph = StableGraph<CompileNode, CompileLink, u32>;
