use crate::analog_formula::AnalogFormula;
use mchprs_blocks::blocks::{ComparatorMode, Instrument};
use mchprs_blocks::BlockPos;
// use petgraph::stable_graph::{NodeIndex, StableGraph};
use smallvec::SmallVec;
use stable_graph::{NodeIndex, StableGraph};

mod stable_graph;

pub use stable_graph::{Direction, EdgeRef};
pub type NodeIdx = NodeIndex<u32>;

/// One input of a `TypedLut`: a partition of strengths 0..=15 into
/// `groups` equivalence classes (`group_of[strength]`). Bool is
/// `[0] | [1:15]`, 4NumSys is `[0:3] | [4:7] | [8:11] | [12:15]`,
/// analog would be 16 singleton groups. Table size is the product
/// of group counts, so the partition is what makes n-input LUTs
/// feasible: 2^n for Bool, 4^n for 4NumSys, 16^n for analog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TypedInput {
    pub group_of: [u8; 16],
    pub groups: u8,
}

impl TypedInput {
    pub fn bool() -> TypedInput {
        let mut group_of = [1u8; 16];
        group_of[0] = 0;
        TypedInput {
            group_of,
            groups: 2,
        }
    }

    pub fn from_signal_type(signal_type: &crate::signal_type::SignalType) -> Option<TypedInput> {
        if signal_type.has_empty() || signal_type.groups.len() > 16 {
            return None;
        }
        let mut group_of = [0u8; 16];
        for strength in 0..16u8 {
            group_of[strength as usize] = signal_type.group_of(strength) as u8;
        }
        Some(TypedInput {
            group_of,
            groups: signal_type.groups.len() as u8,
        })
    }

    pub fn analog() -> TypedInput {
        TypedInput {
            group_of: core::array::from_fn(|i| i as u8),
            groups: 16,
        }
    }

    pub fn is_bool(&self) -> bool {
        *self == TypedInput::bool()
    }

    /// Largest strength in `group` (the enumeration representative).
    /// Largest, not smallest: for Bool the nonzero group must be
    /// represented by 15, the value a provably-binary source
    /// actually delivers; for invariance-verified partitions any
    /// representative gives the same output.
    pub fn representative(&self, group: u8) -> u8 {
        (0..16u8)
            .rev()
            .find(|strength| self.group_of[*strength as usize] == group)
            .unwrap_or(0)
    }

    pub fn invariant_ok(&self) -> bool {
        (2..=16).contains(&self.groups)
            && self.group_of.iter().all(|group| *group < self.groups)
            && (0..self.groups).all(|group| self.group_of.contains(&group))
    }
}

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
    /// The input is the strongest default input strength (after link
    /// decay). In steady state the output is `table[input]`, produced
    /// with `delay` redstone ticks of latency. Output strengths are
    /// exact; they are never rounded to a type group.
    ///
    /// Transient semantics come in two forms:
    /// - Staged (`sampled == false`): `stages` is a pipeline of virtual
    ///   repeater layers, one per tick of delay. Each stage's
    ///   `contributions[a]` is the output contribution of a virtual
    ///   delay-1 repeater that powers when the stage input exceeds `a`,
    ///   simulated with exact repeater semantics (short-pulse extension,
    ///   notch swallowing, dominated contributions showing up during
    ///   transients). Composing n repeater layers into one node is
    ///   concatenating their stages, so the table composes as
    ///   `f_n ∘ … ∘ f_1` while the transient behaviour stays exact.
    /// - Sampled (`sampled == true`, `stages` empty): the node models a
    ///   levelized comparator cone. Input changes schedule a tick; at
    ///   the tick the current input is sampled (a pulse that vanished
    ///   before the tick is not extended, like a comparator) and
    ///   `table[sample]` is delivered `delay - 1` ticks later.
    AnalogLut1 {
        table: [u8; 16],
        stages: Vec<Lut1Stage>,
        delay: u8,
        sampled: bool,
    },
    /// A two-input analog lookup table. The default input is `a`, the
    /// side input is `b` (the comparator convention), and in steady
    /// state the output is `table[a * 16 + b]` after `delay` redstone
    /// ticks. When the table exactly matches a known formula
    /// ([`AnalogFormula::fit`]), the backend evaluates the formula
    /// instead of storing the table.
    ///
    /// Staged transient semantics: the first stage is either two merged
    /// repeater layers (`Contributions`, exact per-threshold virtual
    /// repeaters per input) or a threshold bank per input
    /// (`ThresholdBank`, short pulses extended per level, delayed
    /// levels index the table/formula). Further stages are one-input
    /// repeater layers fed by the previous stage's output, which is how
    /// a following `AnalogLut1` composes into this node. Sampled
    /// semantics are as on `AnalogLut1`, for comparator cones.
    AnalogLut2 {
        table: Box<[u8; 256]>,
        stages: Vec<Lut2Stage>,
        delay: u8,
        sampled: bool,
    },
    /// A multi-input typed lookup table (sampled semantics, like a
    /// comparator cone): 3..=8 inputs arrive on links carrying a
    /// slot index (`CompileLink::typed_input`), each input strength
    /// is mapped through its partition (`TypedInput`), and the
    /// mixed-radix group tuple indexes `table` (entry count is the
    /// product of group counts, capped by `LutLimits`). The exact
    /// output strength is delivered `delay` ticks after the input
    /// change interval. Produced only when the cone function is
    /// verified to depend only on the group tuple (full analog
    /// enumeration for <=4 inputs, or provably-binary sources for
    /// Bool inputs), so the table is exact, not an approximation.
    TypedLut {
        table: Box<[u8]>,
        inputs: Box<[TypedInput]>,
        delay: u8,
        /// Outputs of one multi-output cone share a group (same
        /// inputs and delay, different tables); only the first
        /// output carries the typed input links, so an input
        /// change costs one boundary update for the whole cone
        /// instead of one per output. 0 = ungrouped.
        group: u32,
    },
    /// A read or write port of a loop memory: a ring of delay-1
    /// repeaters or comparators whose slot pattern rotates by one
    /// position per redstone tick. Instead of simulating the ring, the
    /// output is computed lazily from the tick generation. Ports of one
    /// ring share `group`; the backend keeps one shared slot state per
    /// group so write ports (`write_offset: Some(..)`, fed by external
    /// inputs, no outgoing links) update the same tape the read ports
    /// observe. `transform[x]` is what a slot value `x` becomes after
    /// passing one ring element: identity for repeater rings, the
    /// comparator function for comparator rings (whose values transform
    /// every lap; signal strength has only 16 values, so iterating the
    /// transform is tabulated). `slots` are the initial slot values in
    /// ring order; every port of a group carries the same copy.
    LoopMemory {
        slots: Box<[u8]>,
        offset: u16,
        group: u32,
        write_offset: Option<u16>,
        transform: [u8; 16],
        /// How a write port merges its input into the tape cell
        /// (ignored for read ports).
        write_mode: LoopWriteMode,
        /// The replaced element was a repeater: a short write pulse
        /// is extended when the element is unpowered, and retracted
        /// when it is powered and pending depower. Comparator/torch
        /// elements sample at the tick, so a fallen pulse retracts.
        write_pulse_extends: bool,
        /// Read port wakes at Normal priority (comparator/torch
        /// element) instead of Higher/High (repeater element).
        read_normal_priority: bool,
        /// Written cells invert every this many ticks (0 = never):
        /// an inverting (odd-torch) ring's expanded tape, where a
        /// bit flips once per lap of the physical ring.
        invert_period: u16,
    },
    /// One output bit of a marker-delimited adder/subtractor
    /// folded by formula (no table). Inputs arrive on typed slot
    /// links: slots `0..width` are A bits (LSB first),
    /// `width..2*width` are B bits, slot `2*width` is carry/borrow
    /// in. `output_bit < width` selects a sum/difference bit,
    /// `output_bit == width` selects carry/borrow out. Each input
    /// has its own arrival delay (`input_delays[slot]`, the
    /// longest path from that input to this output in the
    /// original circuit); the backend keeps a per-input history
    /// buffer so an input change becomes effective for this
    /// output exactly that many ticks later. The guarantee is
    /// settled-state: once inputs have been stable for the
    /// maximum delay, the output equals the formula, exactly as
    /// the original circuit's output does then (verified by full
    /// enumeration at compile time). Intermediate glitches of
    /// the original (e.g. a carry-cancel adder's data-dependent
    /// carry timing) are not reproduced.
    Adder {
        width: u8,
        mode: AdderMode,
        output_bit: u8,
        /// Outputs of one folded adder share a group; only the
        /// `output_bit == 0` node carries the typed input links
        /// (the backend state is shared, so per-output input
        /// duplication would multiply update cost by the width).
        group: u32,
        input_delays: Box<[u8]>,
    },
}

/// Which arithmetic an `Adder` node evaluates. `cin` is carry-in
/// for `Add`, borrow-in for `SubBorrow`, and the inverted borrow
/// (carry) convention for `SubCarry`, where the circuit computes
/// `A + !B + cin` and carry-out is 1 exactly when no borrow
/// occurred.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AdderMode {
    Add,
    SubBorrow,
    SubCarry,
}

impl AdderMode {
    pub fn code(self) -> u32 {
        match self {
            AdderMode::Add => 0,
            AdderMode::SubBorrow => 1,
            AdderMode::SubCarry => 2,
        }
    }

    pub fn from_code(code: u32) -> Option<AdderMode> {
        Some(match code {
            0 => AdderMode::Add,
            1 => AdderMode::SubBorrow,
            2 => AdderMode::SubCarry,
            _ => return None,
        })
    }

    /// Evaluate the full result: returns `(sum, carry_out)` with
    /// `sum` masked to `width` bits.
    pub fn evaluate(self, width: u8, a: u32, b: u32, cin: bool) -> (u32, bool) {
        let mask = if width >= 32 {
            u32::MAX
        } else {
            (1u32 << width) - 1
        };
        let (a, b) = (a & mask, b & mask);
        match self {
            AdderMode::Add => {
                let total = a as u64 + b as u64 + cin as u64;
                ((total as u32) & mask, total > mask as u64)
            }
            AdderMode::SubBorrow => {
                let subtrahend = b as u64 + cin as u64;
                (
                    (a as u64).wrapping_sub(subtrahend) as u32 & mask,
                    (a as u64) < subtrahend,
                )
            }
            AdderMode::SubCarry => {
                let total = a as u64 + (!b & mask) as u64 + cin as u64;
                ((total as u32) & mask, total > mask as u64)
            }
        }
    }
}

/// How a loop-memory write port merges its input into the tape
/// cell arriving at its position next tick.
///
/// Same-tick conflicts on one cell resolve by priority, highest
/// first: `Clear` > `Set` > `Analog` > `Subtract` > `Or`. Within
/// one mode, contributions merge by maximum (for `Subtract`, the
/// largest amount). This is order-independent: the result does not
/// depend on which write port the backend updates first. Reads in
/// the write generation still see the old value; every mode takes
/// effect next tick, like the ring element it replaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LoopWriteMode {
    /// `max(cell, input)`: an external input to a ring repeater
    /// (can power it, not depower it). Input 15 is a set.
    #[default]
    Or,
    /// Force 15 while the input is nonzero (input circuit).
    Set,
    /// Force 0 while the input is nonzero (遮断 / erase circuit).
    Clear,
    /// Force the exact input strength, including 0, every tick
    /// (analog write; the port writes continuously).
    Analog,
    /// `max(cell - input, 0)`: a comparator subtract side input.
    /// Input 15 is a clear.
    Subtract,
}

impl LoopWriteMode {
    /// Conflict priority; higher wins.
    pub fn priority(self) -> u8 {
        match self {
            LoopWriteMode::Or => 0,
            LoopWriteMode::Subtract => 1,
            LoopWriteMode::Analog => 2,
            LoopWriteMode::Set => 3,
            LoopWriteMode::Clear => 4,
        }
    }

    pub fn code(self) -> u32 {
        match self {
            LoopWriteMode::Or => 0,
            LoopWriteMode::Set => 1,
            LoopWriteMode::Clear => 2,
            LoopWriteMode::Analog => 3,
            LoopWriteMode::Subtract => 4,
        }
    }

    pub fn from_code(code: u32) -> Option<LoopWriteMode> {
        Some(match code {
            0 => LoopWriteMode::Or,
            1 => LoopWriteMode::Set,
            2 => LoopWriteMode::Clear,
            3 => LoopWriteMode::Analog,
            4 => LoopWriteMode::Subtract,
            _ => return None,
        })
    }
}

/// One pipeline stage of an `AnalogLut1`: a virtual repeater layer.
/// `contributions[a]` is the contribution of the virtual repeater that
/// powers when the stage input exceeds `a` (0 if there is none); the
/// stage output is the maximum powered contribution, or `base`.
/// `decay` is the link decay between the previous stage's output and
/// this stage's input (ignored for the first stage, whose input decay
/// is the node's incoming link).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Lut1Stage {
    pub base: u8,
    pub contributions: [u8; 15],
    pub decay: u8,
}

impl Lut1Stage {
    /// Steady-state output of this stage for a stage input strength.
    pub fn eval(&self, input: u8) -> u8 {
        self.contributions
            .iter()
            .take(input.min(15) as usize)
            .map(|contribution| (*contribution).min(15))
            .max()
            .unwrap_or(0)
            .max(self.base.min(15))
    }

    fn values_ok(&self) -> bool {
        self.base <= 15 && self.decay <= 15 && self.contributions.iter().all(|value| *value <= 15)
    }

    /// The steady-state table of this stage.
    pub fn table(&self) -> [u8; 16] {
        core::array::from_fn(|x| self.eval(x as u8))
    }
}

/// One pipeline stage of an `AnalogLut2`. Only the first stage may be
/// `Contributions` or `ThresholdBank`; later stages are one-input
/// repeater layers.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Lut2Stage {
    Contributions {
        base: u8,
        contributions_a: [u8; 15],
        contributions_b: [u8; 15],
    },
    /// Threshold bank evaluating the carried first-stage table.
    /// (The node's `table` is the composed steady-state function;
    /// this is the function before later stages apply.)
    ThresholdBank(Box<[u8; 256]>),
    Lut1(Lut1Stage),
}

impl Lut2Stage {
    /// Steady-state output of this stage as a first stage.
    pub fn eval(&self, a: u8, b: u8) -> u8 {
        match self {
            Lut2Stage::Contributions {
                base,
                contributions_a,
                contributions_b,
            } => (*base)
                .min(15)
                .max(
                    contributions_a
                        .iter()
                        .take(a.min(15) as usize)
                        .map(|value| (*value).min(15))
                        .max()
                        .unwrap_or(0),
                )
                .max(
                    contributions_b
                        .iter()
                        .take(b.min(15) as usize)
                        .map(|value| (*value).min(15))
                        .max()
                        .unwrap_or(0),
                ),
            Lut2Stage::ThresholdBank(table) => {
                table[a.min(15) as usize * 16 + b.min(15) as usize].min(15)
            }
            Lut2Stage::Lut1(stage) => stage.eval(a),
        }
    }

    fn values_ok(&self) -> bool {
        match self {
            Lut2Stage::Contributions {
                base,
                contributions_a,
                contributions_b,
            } => {
                *base <= 15
                    && contributions_a.iter().all(|value| *value <= 15)
                    && contributions_b.iter().all(|value| *value <= 15)
            }
            Lut2Stage::ThresholdBank(table) => table.iter().all(|value| *value <= 15),
            Lut2Stage::Lut1(stage) => stage.values_ok(),
        }
    }
}

impl NodeType {
    /// Steady-state table of a staged `AnalogLut1` pipeline.
    pub fn lut1_steady_table(stages: &[Lut1Stage]) -> Option<[u8; 16]> {
        let (first, rest) = stages.split_first()?;
        let mut table = first.table();
        for stage in rest {
            table = core::array::from_fn(|x| stage.eval(table[x].saturating_sub(stage.decay)));
        }
        Some(table)
    }

    /// Steady-state table of a staged `AnalogLut2` pipeline.
    pub fn lut2_steady_table(stages: &[Lut2Stage]) -> Option<Box<[u8; 256]>> {
        let (first, rest) = stages.split_first()?;
        let mut table = Box::new([0u8; 256]);
        for a in 0..16 {
            for b in 0..16 {
                table[a * 16 + b] = first.eval(a as u8, b as u8);
            }
        }
        for stage in rest {
            let Lut2Stage::Lut1(stage) = stage else {
                return None;
            };
            for entry in table.iter_mut() {
                *entry = stage.eval(entry.saturating_sub(stage.decay));
            }
        }
        Some(table)
    }

    /// The LUT invariant every consumer relies on: sampled nodes
    /// carry no stages; staged nodes have one stage per tick of
    /// delay and their `table` is exactly the stages' steady-state
    /// function. Runtime trusts the stages while SSSet analysis,
    /// merging, composition, and RIL dump trust the table, so a
    /// node violating this has two different truths. Non-LUT nodes
    /// trivially satisfy it.
    pub fn lut_invariant_ok(&self) -> bool {
        match self {
            NodeType::AnalogLut1 {
                table,
                stages,
                delay,
                sampled,
            } => {
                table.iter().all(|value| *value <= 15)
                    && stages.iter().all(|stage| stage.values_ok())
                    && if *sampled {
                        *delay >= 1 && stages.is_empty()
                    } else {
                        *delay as usize == stages.len()
                            && Self::lut1_steady_table(stages).as_ref() == Some(table)
                    }
            }
            NodeType::AnalogLut2 {
                table,
                stages,
                delay,
                sampled,
            } => {
                table.iter().all(|value| *value <= 15)
                    && stages.iter().all(|stage| stage.values_ok())
                    && if *sampled {
                        *delay >= 1 && stages.is_empty()
                    } else {
                        *delay as usize == stages.len()
                            && Self::lut2_steady_table(stages).as_deref() == Some(table.as_ref())
                    }
            }
            NodeType::TypedLut {
                table,
                inputs,
                delay,
                ..
            } => {
                (3..=8).contains(&inputs.len())
                    && *delay >= 1
                    && inputs.iter().all(|input| input.invariant_ok())
                    && inputs
                        .iter()
                        .try_fold(1usize, |acc, input| acc.checked_mul(input.groups as usize))
                        .is_some_and(|entries| entries == table.len() && entries <= 4096)
                    && table.iter().all(|value| *value <= 15)
            }
            NodeType::Adder {
                width,
                output_bit,
                input_delays,
                ..
            } => {
                (1..=16).contains(width)
                    && *output_bit <= *width
                    && input_delays.len() == 2 * *width as usize + 1
                    && input_delays.iter().all(|delay| *delay >= 1)
            }
            _ => true,
        }
    }

    /// Whether this node's output strength is always 0 or 15, so it
    /// can feed a Bool `TypedLut` input exactly. `state_output` is the
    /// node's current output (for constants).
    pub fn is_binary_output(&self, state_output: u8) -> bool {
        match self {
            NodeType::Repeater { .. }
            | NodeType::Torch
            | NodeType::Lamp
            | NodeType::Button
            | NodeType::Lever
            | NodeType::PressurePlate
            | NodeType::Trapdoor
            | NodeType::NoteBlock { .. } => true,
            NodeType::Constant => state_output == 0 || state_output == 15,
            NodeType::AnalogLut1 { table, stages, .. } => {
                table.iter().all(|v| *v == 0 || *v == 15)
                    && stages.iter().all(|stage| {
                        (stage.base == 0 || stage.base == 15)
                            && stage.contributions.iter().all(|v| *v == 0 || *v == 15)
                    })
            }
            NodeType::AnalogLut2 { table, stages, .. } => {
                table.iter().all(|v| *v == 0 || *v == 15)
                    && stages.iter().all(|stage| match stage {
                        Lut2Stage::Contributions {
                            base,
                            contributions_a,
                            contributions_b,
                        } => {
                            (*base == 0 || *base == 15)
                                && contributions_a
                                    .iter()
                                    .chain(contributions_b)
                                    .all(|v| *v == 0 || *v == 15)
                        }
                        Lut2Stage::ThresholdBank(table) => {
                            table.iter().all(|v| *v == 0 || *v == 15)
                        }
                        Lut2Stage::Lut1(stage) => {
                            (stage.base == 0 || stage.base == 15)
                                && stage.contributions.iter().all(|v| *v == 0 || *v == 15)
                        }
                    })
            }
            NodeType::TypedLut { table, .. } => table.iter().all(|v| *v == 0 || *v == 15),
            NodeType::Adder { .. } => true,
            NodeType::LoopMemory {
                slots, transform, ..
            } => {
                slots.iter().all(|v| *v == 0 || *v == 15)
                    && transform.iter().all(|v| *v == 0 || *v == 15)
            }
            NodeType::Comparator { .. } | NodeType::Wire => false,
        }
    }

    /// Build an `AnalogLut1` from a steady-state table alone, deriving the
    /// virtual repeaters from the table's record highs. This reproduces
    /// short-pulse extension for the steps of the table, but not transient
    /// contributions of dominated repeaters; abstraction passes that know
    /// the original layer should supply exact `contributions` instead.
    /// A non-monotonic table cannot be a repeater layer at all (stage
    /// output is a maximum of contributions), so it becomes a sampled
    /// node: exact steady state, comparator-like transients, instead
    /// of a staged node whose stages silently disagree with its table.
    pub fn analog_lut1(table: [u8; 16]) -> NodeType {
        let table = table.map(|value| value.min(15));
        if table.windows(2).any(|pair| pair[1] < pair[0]) {
            return NodeType::AnalogLut1 {
                table,
                stages: Vec::new(),
                delay: 1,
                sampled: true,
            };
        }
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
            stages: vec![Lut1Stage {
                base: table[0],
                contributions,
                decay: 0,
            }],
            delay: 1,
            sampled: false,
        }
    }

    /// Build an `AnalogLut2` that computes a known formula, with the
    /// threshold-bank transient semantics.
    pub fn analog_lut2_formula(formula: AnalogFormula) -> NodeType {
        NodeType::AnalogLut2 {
            table: formula.table(),
            stages: vec![Lut2Stage::ThresholdBank(formula.table())],
            delay: 1,
            sampled: false,
        }
    }

    /// Build an `AnalogLut2` from a steady-state table, with the
    /// threshold-bank transient semantics.
    pub fn analog_lut2_table(mut table: Box<[u8; 256]>) -> NodeType {
        for entry in table.iter_mut() {
            *entry = (*entry).min(15);
        }
        NodeType::AnalogLut2 {
            stages: vec![Lut2Stage::ThresholdBank(table.clone())],
            table,
            delay: 1,
            sampled: false,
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

/// A port annotation from a marker sign (`in:<name>:<type>` /
/// `out:<name>:<type>`) attached to a compile node. For an input port
/// the type is a precondition recorded with the node: values in one
/// group are promised indistinguishable to the part. For an output
/// port the type is a classification; `verified` is set by passes
/// that enumerate the part's behaviour and check the output against
/// the type (strengths are classified, never rounded).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortAnnotation {
    pub name: String,
    pub is_input: bool,
    pub type_name: String,
    pub signal_type: crate::signal_type::SignalType,
    pub verified: Option<bool>,
}

#[derive(Debug, Default, Clone)]
pub struct Annotations {
    pub port: Option<PortAnnotation>,
}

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
    /// Input slot index for `TypedLut` inputs; `None` for ordinary
    /// links, whose `ss` is the link decay. Typed links have `ss`
    /// 0: the cone enumeration already accounted for decay inside
    /// the cone, and the input strength is read through its
    /// partition.
    pub slot: Option<u8>,
}

impl CompileLink {
    pub fn new(ty: LinkType, ss: u8) -> CompileLink {
        CompileLink { ty, ss, slot: None }
    }

    pub fn typed_input(slot: u8) -> CompileLink {
        CompileLink {
            ty: LinkType::Default,
            ss: 0,
            slot: Some(slot),
        }
    }

    pub fn default(ss: u8) -> CompileLink {
        CompileLink {
            ty: LinkType::Default,
            ss,
            slot: None,
        }
    }

    pub fn side(ss: u8) -> CompileLink {
        CompileLink {
            ty: LinkType::Side,
            ss,
            slot: None,
        }
    }
}

pub type CompileGraph = StableGraph<CompileNode, CompileLink, u32>;
