use crate::analog_formula::AnalogFormula;
use mchprs_blocks::blocks::ComparatorMode;
use mchprs_world::TickPriority;
use std::num::NonZeroU8;
use std::ops::{Index, IndexMut};

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct NodeId(u32);

impl NodeId {
    pub fn index(self) -> usize {
        self.0 as usize
    }

    /// Safety: index must be within bounds of nodes array
    pub unsafe fn from_index(index: usize) -> NodeId {
        NodeId(index as u32)
    }
}

// This is Pretty Bad:tm: because one can create a NodeId using another instance of Nodes,
// but at least some type system protection is better than none.
#[derive(Default)]
pub struct Nodes {
    pub nodes: Box<[Node]>,
}

impl Nodes {
    pub fn new(nodes: Box<[Node]>) -> Nodes {
        Nodes { nodes }
    }

    pub fn get(&self, idx: usize) -> NodeId {
        if self.nodes.get(idx).is_some() {
            NodeId(idx as u32)
        } else {
            panic!("node index out of bounds: {}", idx)
        }
    }

    pub fn inner(&self) -> &[Node] {
        &self.nodes
    }

    pub fn inner_mut(&mut self) -> &mut [Node] {
        &mut self.nodes
    }

    pub fn into_inner(self) -> Box<[Node]> {
        self.nodes
    }
}

impl Index<NodeId> for Nodes {
    type Output = Node;

    // The index here MUST have been created by this instance, otherwise scary things will happen !
    fn index(&self, index: NodeId) -> &Self::Output {
        unsafe { self.nodes.get_unchecked(index.0 as usize) }
    }
}

impl IndexMut<NodeId> for Nodes {
    fn index_mut(&mut self, index: NodeId) -> &mut Self::Output {
        unsafe { self.nodes.get_unchecked_mut(index.0 as usize) }
    }
}

#[derive(Clone, Copy)]
pub struct ForwardLink {
    data: u32,
}

impl ForwardLink {
    pub fn new(id: NodeId, side: bool, ss: u8) -> Self {
        assert!(id.index() < (1 << 27));
        // the clamp_weights compile pass should ensure ss < 15
        assert!(ss < 15);
        Self {
            data: (id.index() as u32) << 5 | if side { 1 << 4 } else { 0 } | ss as u32,
        }
    }

    pub fn node(self) -> NodeId {
        unsafe {
            // safety: ForwardLink is constructed using a NodeId
            NodeId::from_index((self.data >> 5) as usize)
        }
    }

    pub fn side(self) -> bool {
        self.data & (1 << 4) != 0
    }

    pub fn ss(self) -> u8 {
        (self.data & 0b1111) as u8
    }
}

impl std::fmt::Debug for ForwardLink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ForwardLink")
            .field("node", &self.node())
            .field("side", &self.side())
            .field("ss", &self.ss())
            .finish()
    }
}

#[derive(Clone, Debug, Default)]
pub struct ForwardLinkRange(std::ops::Range<usize>);

impl ForwardLinkRange {
    pub fn len(&self) -> usize {
        self.0.end - self.0.start
    }
}

#[derive(Default)]
pub struct ForwardLinks {
    links: Vec<ForwardLink>,
}

impl ForwardLinks {
    pub fn extend(&mut self, iter: impl IntoIterator<Item = ForwardLink>) -> ForwardLinkRange {
        let start = self.links.len();
        self.links.extend(iter);
        let end = self.links.len();

        ForwardLinkRange(start..end)
    }

    /// The `range` MUST have been created by this instance of ForwardLinks, otherwise this is UB.
    pub fn get(&self, range: &ForwardLinkRange) -> &[ForwardLink] {
        // Safety: there's only one instance of ForwardLinks in the backend
        unsafe { self.links.get_unchecked(range.0.clone()) }
    }

    /// After this point, all existing `ForwardLinkRange`s are invalidated.
    pub fn clear(&mut self) {
        self.links.clear();
    }
}

#[derive(Debug, Clone, Copy)]
pub enum NodeType {
    Repeater {
        delay: u8,
        facing_diode: bool,
    },
    Torch,
    Comparator {
        mode: ComparatorMode,
        far_input: Option<NonMaxU8>,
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
        noteblock_id: u16,
    },
    /// Index into the backend's LUT state storage, so that `Node` stays
    /// small enough to fit in a cache line.
    AnalogLut1 {
        lut_id: u16,
    },
    /// Index into the backend's two-input LUT state storage.
    AnalogLut2 {
        lut_id: u16,
    },
    /// Index into the backend's loop memory state storage.
    LoopMemory {
        loop_id: u16,
    },
}

/// Per-node LUT runtime states, kept out of `Node` so it stays small.
#[derive(Debug, Default)]
pub struct LutStates {
    pub lut1: Vec<LutState>,
    pub lut2: Vec<Lut2State>,
    pub loops: Vec<LoopState>,
}

/// Runtime state of an `AnalogLut1` node: a bank of virtual delay-1
/// repeaters, one per input threshold `a` in `0..15` with a nonzero
/// contribution. Each virtual repeater follows the exact repeater
/// semantics of `update.rs` / `tick.rs`: an update that notices a
/// threshold crossing schedules a tick one redstone tick later (further
/// updates for that threshold are ignored while it is pending), a tick
/// powers the virtual repeater unconditionally and reschedules if the
/// input has already fallen (short-pulse extension), and a tick depowers
/// it only if the input is still below the threshold (short notches are
/// swallowed). The node output is the maximum contribution of the powered
/// virtual repeaters, or `base` if none are powered.
///
/// All virtual repeaters share the node's single scheduler entry, so
/// `due_mask` holds the thresholds whose tick fires at that entry and
/// `next_mask` those noticed during the current tick, whose tick fires
/// one tick later. `due_gen` is the backend tick generation at which the
/// entry fires; it distinguishes thresholds noticed during a tick before
/// the entry fires (due next tick) from those noticed after it fired or
/// between ticks (due at the already scheduled entry).
#[derive(Debug, Clone)]
pub struct LutState {
    base: u8,
    contributions: [u8; 15],
    on_mask: u16,
    due_mask: u16,
    next_mask: u16,
    due_gen: u32,
}

impl LutState {
    pub fn new(base: u8, contributions: [u8; 15], input_power: u8) -> LutState {
        let mut on_mask = 0u16;
        for (a, contribution) in contributions.iter().enumerate() {
            if *contribution > 0 && input_power as usize > a {
                on_mask |= 1 << a;
            }
        }
        LutState {
            base,
            contributions,
            on_mask,
            due_mask: 0,
            next_mask: 0,
            due_gen: 0,
        }
    }

    fn priority_for(&self, mask: u16) -> TickPriority {
        // Depowering (and pulse-extension) repeater ticks use Higher,
        // powering ticks use High. A mixed mask shares one entry, so the
        // powering thresholds fire at Higher along with the rest; the
        // intermediate output between the two priorities is not exposed.
        if mask & self.on_mask != 0 {
            TickPriority::Higher
        } else {
            TickPriority::High
        }
    }

    /// Register an input change. Returns the priority to schedule the
    /// node's tick entry with, if a new entry is needed.
    pub fn update(&mut self, input_power: u8, tick_gen: u32) -> Option<TickPriority> {
        let mut newly = 0u16;
        for (a, contribution) in self.contributions.iter().enumerate() {
            let bit = 1 << a;
            if *contribution == 0 || (self.due_mask | self.next_mask) & bit != 0 {
                continue;
            }
            if (input_power as usize > a) != (self.on_mask & bit != 0) {
                newly |= bit;
            }
        }
        if newly == 0 {
            return None;
        }
        if self.due_mask == 0 && self.next_mask == 0 {
            self.due_mask = newly;
            self.due_gen = tick_gen.wrapping_add(1);
            Some(self.priority_for(newly))
        } else if self.due_gen == tick_gen.wrapping_add(1) {
            // The scheduled entry fires at the upcoming tick, which is
            // also when these thresholds are due. Its priority is kept,
            // even if it is lower than a depowering tick would use.
            self.due_mask |= newly;
            None
        } else {
            // The scheduled entry fires later in the current tick; these
            // thresholds were noticed during the tick, so they are due
            // one tick after it.
            debug_assert_eq!(self.due_gen, tick_gen);
            self.next_mask |= newly;
            None
        }
    }

    /// Fire the due virtual repeater ticks. Returns the new output power
    /// and the priority to schedule the next entry with, if any virtual
    /// repeater is due one tick later (pulse extension or thresholds
    /// noticed during the current tick).
    pub fn tick(&mut self, input_power: u8, tick_gen: u32) -> Option<(u8, Option<TickPriority>)> {
        if self.due_mask == 0 {
            return None;
        }
        debug_assert_eq!(self.due_gen, tick_gen);
        let due = std::mem::take(&mut self.due_mask);
        let mut extension = 0u16;
        for a in 0..15 {
            let bit = 1 << a;
            if due & bit == 0 {
                continue;
            }
            if self.on_mask & bit != 0 {
                if input_power as usize <= a {
                    self.on_mask &= !bit;
                }
            } else {
                self.on_mask |= bit;
                if input_power as usize <= a {
                    extension |= bit;
                }
            }
        }
        self.due_mask = std::mem::take(&mut self.next_mask) | extension;
        let schedule = if self.due_mask != 0 {
            self.due_gen = tick_gen.wrapping_add(1);
            Some(self.priority_for(self.due_mask))
        } else {
            None
        };
        let output_power = self
            .contributions
            .iter()
            .enumerate()
            .filter(|(a, _)| self.on_mask & (1 << a) != 0)
            .map(|(_, contribution)| *contribution)
            .max()
            .unwrap_or(0)
            .max(self.base);
        Some((output_power, schedule))
    }
}

#[repr(align(16))]
#[derive(Debug, Clone, Default)]
pub struct NodeInput {
    pub ss_counts: [u8; 16],
}

#[derive(Debug, Clone, Copy)]
pub struct NonMaxU8(NonZeroU8);

impl NonMaxU8 {
    pub fn new(value: u8) -> Option<Self> {
        NonZeroU8::new(value + 1).map(Self)
    }

    pub fn get(self) -> u8 {
        self.0.get() - 1
    }
}

// The `Node` struct's size is currently 64 bytes which happens to be the same
// size as an L1 cache line on most modern processors. By forcing a 64-byte
// alignment, we make sure that the entire `Node` can fit on one cache line,
// preventing scenarios where we have to fetch 2 cache lines to read a single `Node`.
#[repr(align(64))]
#[derive(Debug, Clone)]
pub struct Node {
    pub ty: NodeType,
    pub default_inputs: NodeInput,
    pub side_inputs: NodeInput,

    pub fwd_link_range: ForwardLinkRange,

    pub is_io: bool,

    /// Powered or lit
    pub powered: bool,
    /// Only for repeaters
    pub locked: bool,
    pub output_power: u8,
    pub changed: bool,
    pub pending_tick: bool,
}

/// Runtime state of an `AnalogLut2` node. Thresholds 0..15 belong to
/// input `a`, thresholds 16..31 to input `b`; each is a virtual delay-1
/// repeater with the semantics described on [`LutState`], sharing the
/// node's single scheduler entry with the same due/next generation
/// scheme. In contributions mode only thresholds with a nonzero
/// contribution exist and the output is their maximum; in table/formula
/// mode every level exists and the highest powered level of each input
/// indexes the function.
#[derive(Debug, Clone)]
pub struct Lut2State {
    function: Lut2Function,
    on_mask: u32,
    due_mask: u32,
    next_mask: u32,
    due_gen: u32,
}

#[derive(Debug, Clone)]
enum Lut2Function {
    Contributions {
        base: u8,
        contributions_a: [u8; 15],
        contributions_b: [u8; 15],
    },
    Formula(AnalogFormula),
    Table(Box<[u8; 256]>),
}

impl Lut2State {
    pub fn new(
        table: &[u8; 256],
        contributions: Option<(u8, [u8; 15], [u8; 15])>,
        input_a: u8,
        input_b: u8,
    ) -> Lut2State {
        let function = match contributions {
            Some((base, contributions_a, contributions_b)) => Lut2Function::Contributions {
                base,
                contributions_a,
                contributions_b,
            },
            None => match AnalogFormula::fit(table) {
                Some(formula) => Lut2Function::Formula(formula),
                None => Lut2Function::Table(Box::new(*table)),
            },
        };
        let mut state = Lut2State {
            function,
            on_mask: 0,
            due_mask: 0,
            next_mask: 0,
            due_gen: 0,
        };
        for threshold in 0..30 {
            if state.threshold_active(threshold)
                && state.threshold_input(threshold, input_a, input_b)
            {
                state.on_mask |= 1 << threshold;
            }
        }
        state
    }

    fn threshold_active(&self, threshold: usize) -> bool {
        match &self.function {
            Lut2Function::Contributions {
                contributions_a,
                contributions_b,
                ..
            } => {
                if threshold < 15 {
                    contributions_a[threshold] > 0
                } else {
                    contributions_b[threshold - 15] > 0
                }
            }
            _ => true,
        }
    }

    fn threshold_input(&self, threshold: usize, input_a: u8, input_b: u8) -> bool {
        if threshold < 15 {
            input_a as usize > threshold
        } else {
            input_b as usize > threshold - 15
        }
    }

    fn priority_for(&self, mask: u32) -> TickPriority {
        if mask & self.on_mask != 0 {
            TickPriority::Higher
        } else {
            TickPriority::High
        }
    }

    pub fn update(&mut self, input_a: u8, input_b: u8, tick_gen: u32) -> Option<TickPriority> {
        let mut newly = 0u32;
        for threshold in 0..30 {
            let bit = 1 << threshold;
            if !self.threshold_active(threshold) || (self.due_mask | self.next_mask) & bit != 0 {
                continue;
            }
            if self.threshold_input(threshold, input_a, input_b) != (self.on_mask & bit != 0) {
                newly |= bit;
            }
        }
        if newly == 0 {
            return None;
        }
        if self.due_mask == 0 && self.next_mask == 0 {
            self.due_mask = newly;
            self.due_gen = tick_gen.wrapping_add(1);
            Some(self.priority_for(newly))
        } else if self.due_gen == tick_gen.wrapping_add(1) {
            self.due_mask |= newly;
            None
        } else {
            debug_assert_eq!(self.due_gen, tick_gen);
            self.next_mask |= newly;
            None
        }
    }

    pub fn tick(
        &mut self,
        input_a: u8,
        input_b: u8,
        tick_gen: u32,
    ) -> Option<(u8, Option<TickPriority>)> {
        if self.due_mask == 0 {
            return None;
        }
        debug_assert_eq!(self.due_gen, tick_gen);
        let due = std::mem::take(&mut self.due_mask);
        let mut extension = 0u32;
        for threshold in 0..30 {
            let bit = 1 << threshold;
            if due & bit == 0 {
                continue;
            }
            if self.on_mask & bit != 0 {
                if !self.threshold_input(threshold, input_a, input_b) {
                    self.on_mask &= !bit;
                }
            } else {
                self.on_mask |= bit;
                if !self.threshold_input(threshold, input_a, input_b) {
                    extension |= bit;
                }
            }
        }
        self.due_mask = std::mem::take(&mut self.next_mask) | extension;
        let schedule = if self.due_mask != 0 {
            self.due_gen = tick_gen.wrapping_add(1);
            Some(self.priority_for(self.due_mask))
        } else {
            None
        };
        Some((self.output(), schedule))
    }

    fn output(&self) -> u8 {
        match &self.function {
            Lut2Function::Contributions {
                base,
                contributions_a,
                contributions_b,
            } => contributions_a
                .iter()
                .enumerate()
                .filter(|(a, _)| self.on_mask & (1 << a) != 0)
                .map(|(_, contribution)| *contribution)
                .chain(
                    contributions_b
                        .iter()
                        .enumerate()
                        .filter(|(b, _)| self.on_mask & (1 << (b + 15)) != 0)
                        .map(|(_, contribution)| *contribution),
                )
                .max()
                .unwrap_or(0)
                .max(*base),
            Lut2Function::Formula(formula) => {
                formula.eval(self.delayed_level(0), self.delayed_level(15))
            }
            Lut2Function::Table(table) => {
                table[self.delayed_level(0) as usize * 16 + self.delayed_level(15) as usize]
            }
        }
    }

    fn delayed_level(&self, offset: usize) -> u8 {
        (0..15)
            .rev()
            .find(|level| self.on_mask & (1 << (offset + level)) != 0)
            .map(|level| level as u8 + 1)
            .unwrap_or(0)
    }
}

/// Runtime state of a `LoopMemory` read port. The slot pattern rotates
/// by one position per tick, so the output at a tick generation is a
/// pure function of the generation; the node only needs to wake at run
/// boundaries where its output changes.
#[derive(Debug, Clone)]
pub struct LoopState {
    slots: Box<[bool]>,
    offset: usize,
    /// Index of the backend node, for initial scheduling at compile time.
    pub node_index: usize,
}

impl LoopState {
    pub fn new(slots: Box<[bool]>, offset: u16, node_index: usize) -> LoopState {
        LoopState {
            slots,
            offset: offset as usize,
            node_index,
        }
    }

    pub fn output_at(&self, tick_gen: u32) -> u8 {
        let period = self.slots.len() as i64;
        if period == 0 {
            return 0;
        }
        let index = (self.offset as i64 - tick_gen as i64).rem_euclid(period);
        if self.slots[index as usize] {
            15
        } else {
            0
        }
    }

    /// Delay and priority of the next wakeup: the next run boundary, or
    /// 15 ticks later (the scheduler queue length limit) if the next
    /// boundary is further away. `None` if the output never changes.
    pub fn next_wakeup(&self, tick_gen: u32) -> Option<(usize, TickPriority)> {
        let current = self.output_at(tick_gen);
        let period = self.slots.len();
        for delay in 1..=period {
            let output = self.output_at(tick_gen.wrapping_add(delay as u32));
            if output != current {
                let priority = if output < current {
                    TickPriority::Higher
                } else {
                    TickPriority::High
                };
                return Some((delay.min(15), priority));
            }
        }
        None
    }
}
