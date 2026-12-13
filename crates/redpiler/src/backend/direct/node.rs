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
    pub loop_groups: Vec<LoopGroupState>,
    pub loop_group_ids: Vec<u32>,
}

/// A tick entry a LUT state wants scheduled: delay in ticks from the
/// current generation, and priority. Depowering virtual-repeater ticks
/// use `Higher` and powering ticks `High`, as separate scheduler
/// entries, so the intermediate output between the two priorities is
/// exposed downstream exactly like the original repeater layer.
pub type Schedule = (usize, TickPriority);

/// One pipeline stage of virtual delay-1 repeaters. Threshold `t`
/// (bit `t` of the masks) powers when the stage input exceeds the
/// threshold value for `t`. Each virtual repeater follows the exact
/// repeater semantics of `update.rs` / `tick.rs`: an update that
/// notices a threshold crossing schedules a tick one redstone tick
/// later (further updates for that threshold are ignored while it is
/// pending), a tick powers the virtual repeater unconditionally and
/// reschedules if the input has already fallen (short-pulse
/// extension), and a tick depowers it only if the input is still
/// below the threshold (short notches are swallowed).
#[derive(Debug, Clone, Default)]
struct BankStage {
    on_mask: u32,
    /// Pending threshold ticks keyed by (generation, depowering).
    pending: std::collections::BTreeMap<(u32, bool), u32>,
}

impl BankStage {
    fn pending_mask(&self) -> u32 {
        self.pending.values().fold(0, |acc, mask| acc | mask)
    }
}

/// Shared scheduling bookkeeping for a staged LUT node: which
/// (generation, priority) scheduler entries already exist, so each is
/// only scheduled once even though many thresholds share it.
#[derive(Debug, Clone, Default)]
struct EntryBook {
    scheduled: std::collections::BTreeSet<(u32, u8)>,
}

impl EntryBook {
    fn schedule(
        &mut self,
        schedules: &mut Vec<Schedule>,
        tick_gen: u32,
        due_gen: u32,
        priority: TickPriority,
    ) {
        if self.scheduled.insert((due_gen, priority as u8)) {
            schedules.push((due_gen.wrapping_sub(tick_gen) as usize, priority));
        }
    }

    fn fired(&mut self, tick_gen: u32, priority: TickPriority) {
        self.scheduled.remove(&(tick_gen, priority as u8));
    }
}

/// Notice threshold crossings in one stage. `active(t)` says whether
/// threshold `t` exists, `input_above(t)` whether the stage input
/// currently exceeds it. Newly noticed thresholds are due next tick,
/// split into depowering (`Higher`) and powering (`High`) entries.
fn notify_stage(
    stage: &mut BankStage,
    book: &mut EntryBook,
    schedules: &mut Vec<Schedule>,
    tick_gen: u32,
    thresholds: u32,
    active: impl Fn(u32) -> bool,
    input_above: impl Fn(u32) -> bool,
) {
    let pending = stage.pending_mask();
    let mut depower = 0u32;
    let mut power = 0u32;
    for t in 0..thresholds {
        let bit = 1 << t;
        if !active(t) || pending & bit != 0 {
            continue;
        }
        let on = stage.on_mask & bit != 0;
        if input_above(t) != on {
            if on {
                depower |= bit;
            } else {
                power |= bit;
            }
        }
    }
    let due = tick_gen.wrapping_add(1);
    if depower != 0 {
        *stage.pending.entry((due, true)).or_default() |= depower;
        book.schedule(schedules, tick_gen, due, TickPriority::Higher);
    }
    if power != 0 {
        *stage.pending.entry((due, false)).or_default() |= power;
        book.schedule(schedules, tick_gen, due, TickPriority::High);
    }
}

/// Fire the thresholds of one stage due at (`tick_gen`, `depowering`).
/// Returns whether any threshold fired. Pulse-extension reschedules
/// are added to `schedules`.
fn fire_stage(
    stage: &mut BankStage,
    book: &mut EntryBook,
    schedules: &mut Vec<Schedule>,
    tick_gen: u32,
    depowering: bool,
    input_above: impl Fn(u32) -> bool,
) -> bool {
    let Some(due) = stage.pending.remove(&(tick_gen, depowering)) else {
        return false;
    };
    let mut extension = 0u32;
    for t in 0..32 {
        let bit = 1 << t;
        if due & bit == 0 {
            continue;
        }
        // A threshold that fires now must not also fire from a stale
        // future entry (noticed earlier in this same tick).
        for mask in stage.pending.values_mut() {
            *mask &= !bit;
        }
        if stage.on_mask & bit != 0 {
            if !input_above(t) {
                stage.on_mask &= !bit;
            }
        } else {
            stage.on_mask |= bit;
            if !input_above(t) {
                extension |= bit;
            }
        }
    }
    stage.pending.retain(|_, mask| *mask != 0);
    if extension != 0 {
        let due = tick_gen.wrapping_add(1);
        *stage.pending.entry((due, true)).or_default() |= extension;
        book.schedule(schedules, tick_gen, due, TickPriority::Higher);
    }
    true
}

/// Sampled (comparator-cone) semantics: input changes schedule a tick
/// at `Normal` priority; at the tick the current input is sampled and
/// the function of the sample is delivered `delay - 1` ticks later.
/// A pulse that vanishes before the sampling tick is not extended.
#[derive(Debug, Clone)]
struct SampledState {
    delay: u8,
    queue: std::collections::VecDeque<(u32, u8)>,
    last_sampled: Option<(u8, u8)>,
    output: u8,
    book: EntryBook,
}

impl SampledState {
    fn new(delay: u8, input: (u8, u8), output: u8) -> SampledState {
        SampledState {
            delay: delay.max(1),
            queue: Default::default(),
            last_sampled: Some(input),
            output,
            book: Default::default(),
        }
    }

    fn update(&mut self, input: (u8, u8), tick_gen: u32) -> Vec<Schedule> {
        let mut schedules = Vec::new();
        if self.last_sampled != Some(input) || !self.queue.is_empty() {
            self.book.schedule(
                &mut schedules,
                tick_gen,
                tick_gen.wrapping_add(1),
                TickPriority::Normal,
            );
        }
        schedules
    }

    /// Sample and deliver. `eval` computes the cone function.
    fn tick(
        &mut self,
        input: (u8, u8),
        tick_gen: u32,
        eval: impl Fn(u8, u8) -> u8,
    ) -> (u8, Vec<Schedule>) {
        self.book.fired(tick_gen, TickPriority::Normal);
        if self.last_sampled != Some(input) {
            self.last_sampled = Some(input);
            let due = tick_gen.wrapping_add(self.delay as u32 - 1);
            self.queue.push_back((due, eval(input.0, input.1)));
        }
        while let Some(&(due, value)) = self.queue.front() {
            if due != tick_gen {
                break;
            }
            self.queue.pop_front();
            self.output = value;
        }
        let mut schedules = Vec::new();
        if !self.queue.is_empty() {
            self.book.schedule(
                &mut schedules,
                tick_gen,
                tick_gen.wrapping_add(1),
                TickPriority::Normal,
            );
        }
        (self.output, schedules)
    }
}

use crate::compile_graph::{LoopWriteMode, Lut1Stage, Lut2Stage};

/// Runtime state of an `AnalogLut1` node: either a pipeline of
/// virtual repeater layer stages (one per tick of delay; composing
/// layers concatenates stages) or sampled comparator-cone semantics.
#[derive(Debug, Clone)]
pub struct LutState {
    table: [u8; 16],
    stages: Vec<(Lut1Stage, BankStage)>,
    sampled: Option<SampledState>,
    book: EntryBook,
}

impl LutState {
    pub fn new(
        table: [u8; 16],
        stages: &[Lut1Stage],
        delay: u8,
        sampled: bool,
        input_power: u8,
    ) -> LutState {
        if sampled {
            return LutState {
                table,
                stages: Vec::new(),
                sampled: Some(SampledState::new(
                    delay,
                    (input_power, 0),
                    table[input_power as usize],
                )),
                book: Default::default(),
            };
        }
        let mut state = LutState {
            table,
            stages: stages
                .iter()
                .map(|stage| (stage.clone(), BankStage::default()))
                .collect(),
            sampled: None,
            book: Default::default(),
        };
        // Seed powered thresholds from the current input, stage by
        // stage, so they match the layers this node replaced.
        let mut stage_input = input_power;
        for index in 0..state.stages.len() {
            if index > 0 {
                stage_input = stage_input.saturating_sub(state.stages[index].0.decay);
            }
            let (stage, bank) = &mut state.stages[index];
            for (a, contribution) in stage.contributions.iter().enumerate() {
                if *contribution > 0 && stage_input as usize > a {
                    bank.on_mask |= 1 << a;
                }
            }
            stage_input = stage.eval(stage_input);
        }
        state
    }

    fn stage_input(&self, index: usize, external: u8) -> u8 {
        if index == 0 {
            external
        } else {
            self.stage_output(index - 1)
                .saturating_sub(self.stages[index].0.decay)
        }
    }

    fn stage_output(&self, index: usize) -> u8 {
        let (stage, bank) = &self.stages[index];
        stage
            .contributions
            .iter()
            .enumerate()
            .filter(|(a, _)| bank.on_mask & (1 << a) != 0)
            .map(|(_, contribution)| *contribution)
            .max()
            .unwrap_or(0)
            .max(stage.base)
    }

    pub fn output(&self) -> u8 {
        if self.stages.is_empty() {
            self.table[0]
        } else {
            self.stage_output(self.stages.len() - 1)
        }
    }

    fn notify(&mut self, index: usize, external: u8, tick_gen: u32, schedules: &mut Vec<Schedule>) {
        let input = self.stage_input(index, external);
        let (stage, bank) = &mut self.stages[index];
        let contributions = stage.contributions;
        notify_stage(
            bank,
            &mut self.book,
            schedules,
            tick_gen,
            15,
            |t| contributions[t as usize] > 0,
            |t| input as u32 > t,
        );
    }

    pub fn update(&mut self, input_power: u8, tick_gen: u32) -> Vec<Schedule> {
        if let Some(sampled) = &mut self.sampled {
            return sampled.update((input_power, 0), tick_gen);
        }
        let mut schedules = Vec::new();
        if !self.stages.is_empty() {
            self.notify(0, input_power, tick_gen, &mut schedules);
        }
        schedules
    }

    pub fn tick(
        &mut self,
        input_power: u8,
        tick_gen: u32,
        priority: TickPriority,
    ) -> Option<(u8, Vec<Schedule>)> {
        if let Some(sampled) = &mut self.sampled {
            let table = self.table;
            return Some(sampled.tick((input_power, 0), tick_gen, |a, _| table[a as usize]));
        }
        self.book.fired(tick_gen, priority);
        let depowering = priority == TickPriority::Higher;
        let mut schedules = Vec::new();
        let mut fired_any = false;
        for index in 0..self.stages.len() {
            let before = self.stage_output(index);
            let input = self.stage_input(index, input_power);
            let (_, bank) = &mut self.stages[index];
            let fired = fire_stage(
                bank,
                &mut self.book,
                &mut schedules,
                tick_gen,
                depowering,
                |t| input as u32 > t,
            );
            fired_any |= fired;
            if fired && self.stage_output(index) != before && index + 1 < self.stages.len() {
                self.notify(index + 1, input_power, tick_gen, &mut schedules);
            }
        }
        if fired_any {
            Some((self.output(), schedules))
        } else if schedules.is_empty() {
            None
        } else {
            Some((self.output(), schedules))
        }
    }
}

/// Runtime state of an `AnalogLut2` node. The first stage has 30
/// thresholds (0..15 for input `a`, 15..30 for input `b`); later
/// stages are one-input repeater layers with 15 thresholds.
#[derive(Debug, Clone)]
pub struct Lut2State {
    function: Lut2Function,
    stages: Vec<(Lut2Stage, BankStage)>,
    sampled: Option<SampledState>,
    book: EntryBook,
}

#[derive(Debug, Clone)]
enum Lut2Function {
    Formula(AnalogFormula),
    Table(Box<[u8; 256]>),
}

impl Lut2State {
    pub fn new(
        table: &[u8; 256],
        stages: &[Lut2Stage],
        delay: u8,
        sampled: bool,
        input_a: u8,
        input_b: u8,
    ) -> Lut2State {
        let function = match AnalogFormula::fit(table) {
            Some(formula) => Lut2Function::Formula(formula),
            None => Lut2Function::Table(Box::new(*table)),
        };
        if sampled {
            return Lut2State {
                function,
                stages: Vec::new(),
                sampled: Some(SampledState::new(
                    delay,
                    (input_a, input_b),
                    table[input_a as usize * 16 + input_b as usize],
                )),
                book: Default::default(),
            };
        }
        let mut state = Lut2State {
            function,
            stages: stages
                .iter()
                .map(|stage| (stage.clone(), BankStage::default()))
                .collect(),
            sampled: None,
            book: Default::default(),
        };
        // Seed powered thresholds stage by stage.
        let mut scalar_input = 0u8;
        for index in 0..state.stages.len() {
            let thresholds = if index == 0 { 30 } else { 15 };
            for t in 0..thresholds {
                if state.threshold_active(index, t)
                    && state.threshold_above(index, t, input_a, input_b, scalar_input)
                {
                    state.stages[index].1.on_mask |= 1 << t;
                }
            }
            scalar_input = state.stage_output(index);
            if index + 1 < state.stages.len() {
                let decay = match &state.stages[index + 1].0 {
                    Lut2Stage::Lut1(stage) => stage.decay,
                    _ => 0,
                };
                scalar_input = scalar_input.saturating_sub(decay);
            }
        }
        state
    }

    fn eval(&self, a: u8, b: u8) -> u8 {
        match &self.function {
            Lut2Function::Formula(formula) => formula.eval(a, b),
            Lut2Function::Table(table) => table[a as usize * 16 + b as usize],
        }
    }

    fn threshold_active(&self, index: usize, t: u32) -> bool {
        match &self.stages[index].0 {
            Lut2Stage::Contributions {
                contributions_a,
                contributions_b,
                ..
            } => {
                if t < 15 {
                    contributions_a[t as usize] > 0
                } else {
                    contributions_b[(t - 15) as usize] > 0
                }
            }
            Lut2Stage::ThresholdBank(_) => true,
            Lut2Stage::Lut1(stage) => t < 15 && stage.contributions[t as usize] > 0,
        }
    }

    fn threshold_above(&self, index: usize, t: u32, a: u8, b: u8, scalar: u8) -> bool {
        if index == 0 {
            if t < 15 {
                a as u32 > t
            } else {
                b as u32 > t - 15
            }
        } else {
            scalar as u32 > t
        }
    }

    fn stage_output(&self, index: usize) -> u8 {
        let (stage, bank) = &self.stages[index];
        match stage {
            Lut2Stage::Contributions {
                base,
                contributions_a,
                contributions_b,
            } => contributions_a
                .iter()
                .enumerate()
                .filter(|(a, _)| bank.on_mask & (1 << a) != 0)
                .map(|(_, contribution)| *contribution)
                .chain(
                    contributions_b
                        .iter()
                        .enumerate()
                        .filter(|(b, _)| bank.on_mask & (1 << (b + 15)) != 0)
                        .map(|(_, contribution)| *contribution),
                )
                .max()
                .unwrap_or(0)
                .max(*base),
            Lut2Stage::ThresholdBank(first_table) => {
                let level = |offset: u32| {
                    (0..15u32)
                        .rev()
                        .find(|level| bank.on_mask & (1 << (offset + level)) != 0)
                        .map(|level| level as u8 + 1)
                        .unwrap_or(0)
                };
                first_table[level(0) as usize * 16 + level(15) as usize]
            }
            Lut2Stage::Lut1(stage) => stage
                .contributions
                .iter()
                .enumerate()
                .filter(|(a, _)| bank.on_mask & (1 << a) != 0)
                .map(|(_, contribution)| *contribution)
                .max()
                .unwrap_or(0)
                .max(stage.base),
        }
    }

    pub fn output(&self) -> u8 {
        if self.stages.is_empty() {
            self.eval(0, 0)
        } else {
            self.stage_output(self.stages.len() - 1)
        }
    }

    fn scalar_input(&self, index: usize) -> u8 {
        if index == 0 {
            0
        } else {
            let decay = match &self.stages[index].0 {
                Lut2Stage::Lut1(stage) => stage.decay,
                _ => 0,
            };
            self.stage_output(index - 1).saturating_sub(decay)
        }
    }

    fn notify(
        &mut self,
        index: usize,
        input_a: u8,
        input_b: u8,
        tick_gen: u32,
        schedules: &mut Vec<Schedule>,
    ) {
        let scalar = self.scalar_input(index);
        let thresholds = if index == 0 { 30 } else { 15 };
        // Collect active/above first to avoid borrow conflicts.
        let active: Vec<bool> = (0..thresholds)
            .map(|t| self.threshold_active(index, t))
            .collect();
        let above: Vec<bool> = (0..thresholds)
            .map(|t| self.threshold_above(index, t, input_a, input_b, scalar))
            .collect();
        let bank = &mut self.stages[index].1;
        notify_stage(
            bank,
            &mut self.book,
            schedules,
            tick_gen,
            thresholds,
            |t| active[t as usize],
            |t| above[t as usize],
        );
    }

    pub fn update(&mut self, input_a: u8, input_b: u8, tick_gen: u32) -> Vec<Schedule> {
        if let Some(sampled) = &mut self.sampled {
            return sampled.update((input_a, input_b), tick_gen);
        }
        let mut schedules = Vec::new();
        if !self.stages.is_empty() {
            self.notify(0, input_a, input_b, tick_gen, &mut schedules);
        }
        schedules
    }

    pub fn tick(
        &mut self,
        input_a: u8,
        input_b: u8,
        tick_gen: u32,
        priority: TickPriority,
    ) -> Option<(u8, Vec<Schedule>)> {
        if let Some(sampled) = &mut self.sampled {
            // Evaluate through a clone of the function to satisfy the
            // borrow checker; formulas are Copy, tables are shared by
            // the closure capturing the evaluated values instead.
            let table: Box<[u8; 256]> = match &self.function {
                Lut2Function::Formula(formula) => formula.table(),
                Lut2Function::Table(table) => table.clone(),
            };
            return Some(sampled.tick((input_a, input_b), tick_gen, |a, b| {
                table[a as usize * 16 + b as usize]
            }));
        }
        self.book.fired(tick_gen, priority);
        let depowering = priority == TickPriority::Higher;
        let mut schedules = Vec::new();
        let mut fired_any = false;
        for index in 0..self.stages.len() {
            let before = self.stage_output(index);
            let scalar = self.scalar_input(index);
            let above: Vec<bool> = (0..32)
                .map(|t| self.threshold_above(index, t, input_a, input_b, scalar))
                .collect();
            let bank = &mut self.stages[index].1;
            let fired = fire_stage(
                bank,
                &mut self.book,
                &mut schedules,
                tick_gen,
                depowering,
                |t| above[t as usize],
            );
            fired_any |= fired;
            if fired && self.stage_output(index) != before && index + 1 < self.stages.len() {
                self.notify(index + 1, input_a, input_b, tick_gen, &mut schedules);
            }
        }
        if fired_any || !schedules.is_empty() {
            Some((self.output(), schedules))
        } else {
            None
        }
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

/// Shared state of one loop-memory ring: the slot tape, its per-element
/// transform, and write overrides. A slot value travels around the
/// ring, applying `transform` once per element it passes, so the
/// value at ring position `offset` at tick generation `tick_gen` is
/// `transform^tick_gen(slots[(offset - tick_gen) mod period])` (identity
/// transform for repeater rings). A write at generation `tick_gen` to ring
/// position `w` sets the tape cell that will be at `w` at generation
/// `tick_gen + 1`; that cell keeps rotating (and transforming) afterwards,
/// so the write is stored as an override on the tape index with its
/// effective generation. Reads at the write generation itself still
/// see the old value: writes take effect next tick, like the ring
/// repeater they replace.
#[derive(Debug, Clone)]
pub struct LoopGroupState {
    slots: Box<[u8]>,
    transform: [u8; 16],
    invert_period: u16,
    /// Powers of the transform: `transform_powers[k]` is transform^k,
    /// tabulated until it cycles (at most a few dozen tables of 16).
    transform_powers: Vec<[u8; 16]>,
    transform_cycle_start: usize,
    /// Tape index -> write override for one effective generation.
    overrides: std::collections::BTreeMap<usize, LoopOverride>,
}

/// Writes landing on one tape cell at one effective generation.
/// Each writer port contributes (mode, input strength); the cell
/// value resolves by mode priority (Clear > Set > Analog >
/// Subtract > Or), then maximum within a mode, so the result is
/// independent of update order. `base` is what the cell would have
/// been without these writes (for retract); `prev` is the previous
/// override, for reads before the effective generation.
#[derive(Debug, Clone)]
struct LoopOverride {
    effective_gen: u32,
    base: u8,
    prev: Option<(u32, u8)>,
    /// Writer -> (mode, input, is counterpart-cell contribution).
    contributions: std::collections::BTreeMap<(usize, bool), (LoopWriteMode, u8, bool)>,
}

impl LoopOverride {
    fn value(&self) -> u8 {
        let mut best: Option<(u8, LoopWriteMode, u8)> = None;
        for &(mode, input, _) in self.contributions.values() {
            let priority = mode.priority();
            match best {
                Some((best_priority, _, best_input))
                    if best_priority > priority
                        || (best_priority == priority && best_input >= input) => {}
                _ => best = Some((priority, mode, input)),
            }
        }
        match best {
            None => self.base,
            Some((_, LoopWriteMode::Or, input)) => self.base.max(input),
            Some((_, LoopWriteMode::Set, _)) => 15,
            Some((_, LoopWriteMode::Clear, _)) => 0,
            Some((_, LoopWriteMode::Analog, input)) => input,
            Some((_, LoopWriteMode::Subtract, input)) => self.base.saturating_sub(input),
        }
    }
}

impl LoopGroupState {
    pub fn new(slots: Box<[u8]>, transform: [u8; 16], invert_period: u16) -> LoopGroupState {
        let identity: [u8; 16] = core::array::from_fn(|x| x as u8);
        let mut powers = vec![identity];
        let cycle_start = loop {
            let last = *powers.last().unwrap();
            let next: [u8; 16] = core::array::from_fn(|x| transform[last[x] as usize]);
            if let Some(pos) = powers.iter().position(|power| *power == next) {
                break pos;
            }
            powers.push(next);
            if powers.len() > 512 {
                break 0;
            }
        };
        LoopGroupState {
            slots,
            transform,
            invert_period,
            transform_powers: powers,
            transform_cycle_start: cycle_start,
            overrides: Default::default(),
        }
    }

    pub fn matches(&self, slots: &[u8], transform: [u8; 16], invert_period: u16) -> bool {
        &*self.slots == slots && self.transform == transform && self.invert_period == invert_period
    }

    /// A written boolean cell on an inverting ring's expanded tape
    /// flips once per physical lap.
    fn flip_written(&self, value: u8, elapsed: u32) -> u8 {
        if self.invert_period > 0
            && (elapsed / self.invert_period as u32) % 2 == 1
            && (value == 0 || value == 15)
        {
            15 - value
        } else {
            value
        }
    }

    pub fn period(&self) -> usize {
        self.slots.len()
    }

    fn apply_transform(&self, value: u8, times: u32) -> u8 {
        let times = times as usize;
        let index = if times < self.transform_powers.len() {
            times
        } else {
            let cycle = self.transform_powers.len() - self.transform_cycle_start;
            self.transform_cycle_start + (times - self.transform_cycle_start) % cycle
        };
        self.transform_powers[index][value as usize]
    }

    /// Value at ring position `offset` at generation `tick_gen`.
    pub fn output_at(&self, offset: usize, tick_gen: u32) -> u8 {
        let period = self.slots.len() as i64;
        if period == 0 {
            return 0;
        }
        let tape = (offset as i64 - tick_gen as i64).rem_euclid(period) as usize;
        if let Some(over) = self.overrides.get(&tape) {
            if tick_gen >= over.effective_gen {
                let elapsed = tick_gen - over.effective_gen;
                return self.apply_transform(self.flip_written(over.value(), elapsed), elapsed);
            }
            // A future write must not hide the cell's current value.
            if let Some((prev_gen, prev_value)) = over.prev
                && tick_gen >= prev_gen
            {
                let elapsed = tick_gen - prev_gen;
                return self.apply_transform(self.flip_written(prev_value, elapsed), elapsed);
            }
        }
        self.apply_transform(self.slots[tape], tick_gen)
    }

    /// Record writer `writer`'s contribution to the cell arriving
    /// at ring position `offset` next tick. Re-recording from the
    /// same writer in the same generation replaces its contribution
    /// (the input changed again before the tick; the ring element
    /// samples at the tick). Returns the tape index written.
    pub fn write(
        &mut self,
        writer: usize,
        offset: usize,
        tick_gen: u32,
        mode: LoopWriteMode,
        value: u8,
    ) -> usize {
        let tape = self.write_inner(writer, offset, tick_gen, mode, value, false);
        // On an inverting ring's expanded tape, the same physical
        // bit reappears one lap later as the counterpart cell
        // (tape + period) with inverted value. A write now must
        // supersede whatever that counterpart cell held, or the
        // bit would resurrect uninverted a lap later.
        let forced = match mode {
            LoopWriteMode::Set => 15,
            LoopWriteMode::Clear => 0,
            _ => value,
        };
        if self.invert_period > 0 && (forced == 0 || forced == 15) {
            let period = self.invert_period as u32;
            self.write_inner(
                writer,
                offset,
                tick_gen.wrapping_add(period),
                LoopWriteMode::Analog,
                15 - forced,
                true,
            );
        }
        tape
    }

    fn write_inner(
        &mut self,
        writer: usize,
        offset: usize,
        tick_gen: u32,
        mode: LoopWriteMode,
        value: u8,
        counterpart: bool,
    ) -> usize {
        let period = self.slots.len() as i64;
        if period == 0 {
            return 0;
        }
        let value = value.min(15);
        let effective_gen = tick_gen.wrapping_add(1);
        let tape = (offset as i64 - effective_gen as i64).rem_euclid(period) as usize;
        let existing = self.overrides.get(&tape);
        if let Some(over) = existing
            && over.effective_gen == effective_gen
        {
            self.overrides
                .get_mut(&tape)
                .unwrap()
                .contributions
                .insert((writer, counterpart), (mode, value, counterpart));
            return tape;
        }
        let base = self.output_at(offset, effective_gen);
        let prev = match existing {
            Some(over) if over.effective_gen <= tick_gen => {
                Some((over.effective_gen, over.value()))
            }
            Some(over) => over.prev,
            None => None,
        };
        let mut contributions = std::collections::BTreeMap::new();
        contributions.insert((writer, counterpart), (mode, value, counterpart));
        self.overrides.insert(
            tape,
            LoopOverride {
                effective_gen,
                base,
                prev,
                contributions,
            },
        );
        tape
    }

    /// Retract writer `writer`'s contribution recorded at
    /// generation `tick_gen` (effective `tick_gen + 1`) at ring
    /// position `offset`, if present. Used when a write input falls
    /// before the effective tick while the ring repeater is powered:
    /// the original repeater, pending depower, samples the fallen
    /// input and depowers, so the provisional write must not inject
    /// a bit. (If the repeater was unpowered, the pulse is extended
    /// and the write stands; the caller decides.) Other writers'
    /// contributions to the same cell are untouched.
    pub fn retract_write(&mut self, writer: usize, offset: usize, tick_gen: u32) {
        let period = self.slots.len() as i64;
        if period == 0 {
            return;
        }
        let effective_gen = tick_gen.wrapping_add(1);
        let tape = (offset as i64 - effective_gen as i64).rem_euclid(period) as usize;
        let had_primary = match self.overrides.get_mut(&tape) {
            Some(over)
                if over.effective_gen == effective_gen
                    && over.contributions.contains_key(&(writer, false)) =>
            {
                over.contributions.remove(&(writer, false));
                true
            }
            _ => false,
        };
        // Also retract the counterpart-cell contribution a lap
        // out, but only if this writer actually made the primary
        // write: the counterpart cell may hold a contribution from
        // a write one lap earlier, which must stand.
        if had_primary && self.invert_period > 0 {
            let period = self.slots.len() as i64;
            let counterpart_gen = effective_gen.wrapping_add(self.invert_period as u32);
            let counterpart_tape =
                (offset as i64 - counterpart_gen as i64).rem_euclid(period) as usize;
            if let Some(over) = self.overrides.get_mut(&counterpart_tape)
                && over.effective_gen == counterpart_gen
                && over.contributions.contains_key(&(writer, true))
            {
                over.contributions.remove(&(writer, true));
            }
        }
    }

    /// Value at ring position `offset` at generation `tick_gen`
    /// ignoring a provisional write effective at `tick_gen + 1` is
    /// not needed; this is the plain current value.
    pub fn value_at(&self, offset: usize, tick_gen: u32) -> u8 {
        self.output_at(offset, tick_gen)
    }

    /// Run-length encoding of the current tape as seen at generation
    /// `tick_gen` (for debugging and tests): consecutive equal slot values
    /// around the ring starting at position 0.
    #[cfg(test)]
    pub fn runs_at(&self, tick_gen: u32) -> Vec<(u8, usize)> {
        let mut runs: Vec<(u8, usize)> = Vec::new();
        for offset in 0..self.slots.len() {
            let value = self.output_at(offset, tick_gen);
            match runs.last_mut() {
                Some((last, count)) if *last == value => *count += 1,
                _ => runs.push((value, 1)),
            }
        }
        runs
    }
}

/// Runtime state of a `LoopMemory` port. Read ports compute their
/// output lazily from the shared group state and only wake at run
/// boundaries. A nonzero write-port input is recorded on the tape
/// immediately (short pulses still write, like the ring repeater
/// would power), effective next tick.
#[derive(Debug, Clone)]
pub struct LoopState {
    pub group: usize,
    pub offset: usize,
    pub write_offset: Option<usize>,
    pub write_mode: LoopWriteMode,
    pub write_pulse_extends: bool,
    /// Index of the backend node, for initial scheduling at compile time.
    pub node_index: usize,
    /// Last generation a write was recorded for (dedupe per interval).
    last_write_gen: Option<u32>,
    last_write_value: Option<u8>,
    /// Comparator rings tick at Normal priority, repeater rings at
    /// Higher (depower) / High (power).
    pub comparator: bool,
    /// Generation of the pending read-port wakeup, if any. Prevents
    /// wakeup chains from multiplying on every write.
    wakeup_gen: Option<u32>,
}

impl LoopState {
    pub fn new(
        group: usize,
        offset: u16,
        write_offset: Option<u16>,
        write_mode: LoopWriteMode,
        write_pulse_extends: bool,
        node_index: usize,
        comparator: bool,
    ) -> LoopState {
        LoopState {
            group,
            offset: offset as usize,
            write_offset: write_offset.map(|offset| offset as usize),
            write_mode,
            write_pulse_extends,
            node_index,
            last_write_gen: None,
            last_write_value: None,
            comparator,
            wakeup_gen: None,
        }
    }

    pub fn is_write(&self) -> bool {
        self.write_offset.is_some()
    }

    /// Register a write noticed at `tick_gen`. Returns true the
    /// first time per generation, so the tape write and reader
    /// wakeups happen once per interval.
    pub fn note_write_input(&mut self, tick_gen: u32, value: u8) -> bool {
        if !self.is_write()
            || (self.last_write_gen == Some(tick_gen) && self.last_write_value == Some(value))
        {
            return false;
        }
        self.last_write_gen = Some(tick_gen);
        self.last_write_value = Some(value);
        true
    }

    /// Forget the write recorded at `tick_gen` (it was retracted),
    /// so a later rise in the same interval records again.
    pub fn clear_write_input(&mut self, tick_gen: u32) {
        if self.last_write_gen == Some(tick_gen) {
            self.last_write_gen = None;
            self.last_write_value = None;
        }
    }

    pub fn last_write_gen(&self) -> Option<u32> {
        self.last_write_gen
    }

    /// Claim a read-port wakeup at generation `gen`. Returns false
    /// if a wakeup at or before `gen` is already pending.
    pub fn claim_wakeup(&mut self, wakeup_gen: u32) -> bool {
        match self.wakeup_gen {
            Some(existing) if existing <= wakeup_gen => false,
            _ => {
                self.wakeup_gen = Some(wakeup_gen);
                true
            }
        }
    }

    pub fn clear_wakeup(&mut self, wakeup_gen: u32) {
        if self.wakeup_gen == Some(wakeup_gen) {
            self.wakeup_gen = None;
        }
    }

    /// Delay and priority of the next read-port wakeup: the next run
    /// boundary, or 15 ticks later (the scheduler queue length limit)
    /// if the next boundary is further away. `None` if the output
    /// never changes. The scan is bounded by the period; overrides
    /// and transforms are part of `output_at`, so boundaries created
    /// by writes are found too.
    pub fn next_wakeup(
        &self,
        group: &LoopGroupState,
        tick_gen: u32,
    ) -> Option<(usize, TickPriority)> {
        if self.is_write() {
            return None;
        }
        let current = group.output_at(self.offset, tick_gen);
        // Values repeat with the period up to transform cycling; scan
        // a generous bound but wake at most 15 ticks out anyway.
        let scan = group.period().saturating_mul(2).max(1);
        for delay in 1..=scan {
            let output = group.output_at(self.offset, tick_gen.wrapping_add(delay as u32));
            if output != current {
                let priority = if self.comparator {
                    TickPriority::Normal
                } else if output < current {
                    TickPriority::Higher
                } else {
                    TickPriority::High
                };
                return Some((delay.min(15), priority));
            }
        }
        // No change within two periods: with a cycling transform the
        // output may still change later; wake periodically to recheck
        // if the transform is not identity on the current value.
        if group.apply_transform(current, 1) != current {
            return Some((
                15,
                if self.comparator {
                    TickPriority::Normal
                } else {
                    TickPriority::High
                },
            ));
        }
        None
    }
}
