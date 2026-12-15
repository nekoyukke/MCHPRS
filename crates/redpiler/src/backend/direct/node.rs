use crate::analog_formula::AnalogFormula;
use crate::compile_graph::{LoopWriteMode, Lut1Stage, Lut2Stage, TypedInput};
use mchprs_blocks::blocks::ComparatorMode;
use mchprs_world::TickPriority;
use rustc_hash::FxHashSet;
use smallvec::SmallVec;
use std::num::NonZeroU8;
use std::ops::{Index, IndexMut};
use std::sync::Arc;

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
        assert!(id.index() < (1 << 25));
        // the clamp_weights compile pass should ensure ss < 15
        assert!(ss < 15);
        Self {
            data: (id.index() as u32) << 7 | if side { 1 << 6 } else { 0 } | ss as u32,
        }
    }

    pub fn node(self) -> NodeId {
        unsafe {
            // safety: ForwardLink is constructed using a NodeId
            NodeId::from_index((self.data >> 7) as usize)
        }
    }

    pub fn side(self) -> bool {
        self.data & (1 << 6) != 0
    }

    pub fn ss(self) -> u8 {
        (self.data & 0b11_1111) as u8
    }

    /// A typed input link (TypedLut or Adder): the ss field
    /// carries the input slot instead of a decay distance (typed
    /// links have no decay; the enumeration accounted for it).
    /// Only meaningful when the target node is a `TypedLut` or
    /// `Adder`, which the update path checks before interpreting
    /// the link. The field is 6 bits so an adder's 33 slots
    /// (16-bit A/B/cin) fit.
    pub fn new_typed(id: NodeId, slot: u8) -> Self {
        assert!(id.index() < (1 << 25));
        assert!(slot < 64);
        Self {
            data: (id.index() as u32) << 7 | (1 << 6) | slot as u32,
        }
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

/// Range into `ForwardLinks`, as a `u32` pair (8 bytes instead of
/// `Range<usize>`'s 16) so `Node` stays compact. Link counts are
/// bounded by the graph size, far below `u32::MAX` in practice;
/// construction saturates instead of wrapping.
#[derive(Clone, Debug, Default)]
pub struct ForwardLinkRange {
    start: u32,
    end: u32,
}

impl ForwardLinkRange {
    pub fn len(&self) -> usize {
        (self.end - self.start) as usize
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

        ForwardLinkRange {
            start: start.min(u32::MAX as usize) as u32,
            end: end.min(u32::MAX as usize) as u32,
        }
    }

    pub fn len(&self) -> usize {
        self.links.len()
    }

    pub fn capacity(&self) -> usize {
        self.links.capacity()
    }

    /// The `range` MUST have been created by this instance of ForwardLinks, otherwise this is UB.
    pub fn get(&self, range: &ForwardLinkRange) -> &[ForwardLink] {
        // Safety: there's only one instance of ForwardLinks in the backend
        unsafe {
            self.links
                .get_unchecked(range.start as usize..range.end as usize)
        }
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
        noteblock_id: u32,
    },
    /// Index into the backend's LUT state storage, so that `Node` stays
    /// small enough to fit in a cache line.
    AnalogLut1 {
        lut_id: u32,
    },
    /// Index into the backend's two-input LUT state storage.
    AnalogLut2 {
        lut_id: u32,
    },
    /// Index into the backend's loop memory state storage.
    LoopMemory {
        loop_id: u32,
    },
    /// Index into the backend's typed LUT state storage.
    TypedLut {
        lut_id: u32,
    },
    /// Index into the backend's adder state storage.
    Adder {
        adder_id: u32,
    },
}

/// Per-node LUT runtime states, kept out of `Node` so it stays small.
///
/// The immutable part of each LUT (table, stage definitions, typed
/// input partitions, sampling delay) is interned by content in the
/// `*_defs` sets: identical subcircuits share one definition and
/// each instance keeps only its mutable state (threshold banks,
/// notification books, current index). The interning key is the
/// whole definition, so anything that affects semantics — table
/// contents, stage contributions/decay, formula, input partitions,
/// sampled-vs-staged mode and its delay — distinguishes definitions,
/// while per-instance state never does.
#[derive(Debug, Default)]
pub struct LutStates {
    pub lut1: Vec<LutState>,
    pub lut2: Vec<Lut2State>,
    pub typed_lut: Vec<TypedLutOutput>,
    pub typed_lut_groups: Vec<TypedLutGroupState>,
    pub typed_lut_group_ids: Vec<u32>,
    pub adder: Vec<AdderOutput>,
    pub adder_groups: Vec<AdderGroupState>,
    pub adder_group_ids: Vec<u32>,
    lut1_defs: FxHashSet<Arc<Lut1Def>>,
    lut2_defs: FxHashSet<Arc<Lut2Def>>,
    typed_lut_defs: FxHashSet<Arc<TypedLutDef>>,
    pub loops: Vec<LoopState>,
    pub loop_groups: Vec<LoopGroupState>,
    pub loop_group_ids: Vec<u32>,
    /// Read-port loop ids per group, built at compile time so a
    /// write wakes its readers without scanning every loop port.
    pub loop_readers: Vec<Vec<usize>>,
}

/// Intern `candidate`, returning the shared definition. The set
/// holds one `Arc` per distinct definition; instances hold another,
/// so definitions live exactly as long as the backend.
fn intern<T: std::hash::Hash + Eq>(set: &mut FxHashSet<Arc<T>>, candidate: T) -> Arc<T> {
    if let Some(existing) = set.get(&candidate) {
        return existing.clone();
    }
    let def = Arc::new(candidate);
    set.insert(def.clone());
    def
}

/// Immutable-definition accounting, for measuring what interning
/// saves on circuits with many identical parts.
#[derive(Debug, Default, Clone, Copy)]
#[allow(dead_code)] // read by the compile trace (Debug) and tests
pub struct LutDefStats {
    pub lut1_instances: usize,
    pub lut1_unique: usize,
    pub lut2_instances: usize,
    pub lut2_unique: usize,
    pub typed_instances: usize,
    pub typed_unique: usize,
    /// Payload bytes of the distinct definitions actually stored.
    pub shared_bytes: usize,
    /// Payload bytes if every instance stored its own definition.
    pub unshared_bytes: usize,
}

impl LutStates {
    #[allow(clippy::too_many_arguments)]
    pub fn push_lut1(
        &mut self,
        table: [u8; 16],
        stages: &[Lut1Stage],
        delay: u8,
        sampled: bool,
        relaxed: bool,
        input_power: u8,
        declared_output: u8,
    ) -> u32 {
        let def = intern(
            &mut self.lut1_defs,
            Lut1Def::new(table, stages, delay, sampled, relaxed),
        );
        let id = self.lut1.len();
        self.lut1
            .push(LutState::from_def(def, input_power, declared_output));
        id as u32
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_lut2(
        &mut self,
        table: &[u8; 256],
        stages: &[Lut2Stage],
        delay: u8,
        sampled: bool,
        relaxed: bool,
        input_a: u8,
        input_b: u8,
        declared_output: u8,
    ) -> u32 {
        let def = intern(
            &mut self.lut2_defs,
            Lut2Def::new(table, stages, delay, sampled, relaxed),
        );
        let id = self.lut2.len();
        self.lut2
            .push(Lut2State::from_def(def, input_a, input_b, declared_output));
        id as u32
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_typed_lut(
        &mut self,
        table: Box<[u8]>,
        inputs: Box<[TypedInput]>,
        delay: u8,
        group: u32,
        initial_strengths: Option<&[u8]>,
        declared_output: u8,
        node_index: usize,
    ) -> u32 {
        let def = intern(
            &mut self.typed_lut_defs,
            TypedLutDef::new(table, inputs, delay),
        );
        let group_index = if group != 0 {
            self.typed_lut_group_ids
                .iter()
                .position(|id| *id == group)
                .filter(|index| self.typed_lut_groups[*index].matches(&def.inputs, def.delay))
        } else {
            None
        };
        let (group_index, pos) = match group_index {
            Some(index) => {
                let pos = self.typed_lut_groups[index].register(
                    def,
                    initial_strengths,
                    declared_output,
                    node_index,
                );
                (index, pos)
            }
            None => {
                self.typed_lut_group_ids.push(group);
                self.typed_lut_groups.push(TypedLutGroupState::new(
                    def,
                    initial_strengths,
                    declared_output,
                    node_index,
                ));
                (self.typed_lut_groups.len() - 1, 0)
            }
        };
        let id = self.typed_lut.len();
        self.typed_lut.push(TypedLutOutput {
            group: group_index,
            pos,
        });
        id as u32
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_adder(
        &mut self,
        width: u8,
        mode: crate::compile_graph::AdderMode,
        output_bit: u8,
        group: u32,
        input_delays: Box<[u8]>,
        initial_strengths: Option<&[u8]>,
        node_index: usize,
    ) -> u32 {
        let group_index = match self
            .adder_group_ids
            .iter()
            .position(|id| *id == group)
            .filter(|index| {
                let state = &self.adder_groups[*index];
                state.width == width && state.mode == mode
            }) {
            Some(index) => index,
            None => {
                self.adder_group_ids.push(group);
                self.adder_groups.push(AdderGroupState::new(width, mode));
                self.adder_groups.len() - 1
            }
        };
        self.adder_groups[group_index].register(
            output_bit,
            node_index,
            &input_delays,
            initial_strengths,
        );
        let id = self.adder.len();
        self.adder.push(AdderOutput {
            group: group_index,
            bit: output_bit,
        });
        id as u32
    }

    pub fn def_stats(&self) -> LutDefStats {
        let mut stats = LutDefStats {
            lut1_instances: self.lut1.len(),
            lut1_unique: self.lut1_defs.len(),
            lut2_instances: self.lut2.len(),
            lut2_unique: self.lut2_defs.len(),
            typed_instances: self.typed_lut.len(),
            typed_unique: self.typed_lut_defs.len(),
            ..Default::default()
        };
        stats.shared_bytes = self
            .lut1_defs
            .iter()
            .map(|def| def.payload_bytes())
            .sum::<usize>()
            + self
                .lut2_defs
                .iter()
                .map(|def| def.payload_bytes())
                .sum::<usize>()
            + self
                .typed_lut_defs
                .iter()
                .map(|def| def.payload_bytes())
                .sum::<usize>();
        stats.unshared_bytes = self
            .lut1
            .iter()
            .map(|state| state.def.payload_bytes())
            .sum::<usize>()
            + self
                .lut2
                .iter()
                .map(|state| state.def.payload_bytes())
                .sum::<usize>()
            + self
                .typed_lut_groups
                .iter()
                .flat_map(|group| group.defs.iter())
                .map(|def| def.payload_bytes())
                .sum::<usize>();
        stats
    }

    /// Approximate heap bytes and allocation count held by all LUT
    /// / loop runtime state, for the backend working-set estimate
    /// (`DirectBackend::stats`). Inline `SmallVec` storage counts
    /// as part of the instance structs, not heap. Definition sets
    /// count one `Arc` allocation per unique definition plus the
    /// set buckets; payload bytes come from `def_stats`.
    pub fn heap_stats(&self) -> (usize, usize) {
        let mut bytes = 0usize;
        let mut allocs = 0usize;
        let mut add = |b: usize, a: usize| {
            bytes += b;
            allocs += a;
        };
        for state in &self.lut1 {
            add(state.heap_bytes(), state.heap_allocs());
        }
        for state in &self.lut2 {
            add(state.heap_bytes(), state.heap_allocs());
        }
        for group in &self.typed_lut_groups {
            for sampled in &group.sampled {
                add(sampled.heap_bytes(), usize::from(sampled.queue.spilled()));
            }
        }
        for group in &self.loop_groups {
            add(group.heap_bytes(), group.heap_allocs());
        }
        // Instance/state vectors themselves.
        for (len, cap, size) in [
            (
                self.lut1.len(),
                self.lut1.capacity(),
                std::mem::size_of::<LutState>(),
            ),
            (
                self.lut2.len(),
                self.lut2.capacity(),
                std::mem::size_of::<Lut2State>(),
            ),
            (
                self.typed_lut.len(),
                self.typed_lut.capacity(),
                std::mem::size_of::<TypedLutOutput>(),
            ),
            (
                self.adder.len(),
                self.adder.capacity(),
                std::mem::size_of::<AdderOutput>(),
            ),
            (
                self.loops.len(),
                self.loops.capacity(),
                std::mem::size_of::<LoopState>(),
            ),
            (
                self.loop_groups.len(),
                self.loop_groups.capacity(),
                std::mem::size_of::<LoopGroupState>(),
            ),
            (self.loop_group_ids.len(), self.loop_group_ids.capacity(), 4),
        ] {
            if cap > 0 {
                add(cap * size, 1);
            }
            let _ = len;
        }
        for readers in &self.loop_readers {
            if readers.capacity() > 0 {
                add(readers.capacity() * 8, 1);
            }
        }
        if self.loop_readers.capacity() > 0 {
            add(self.loop_readers.capacity() * 24, 1);
        }
        // Interned definitions: payload + Arc header per unique def,
        // plus hash-set buckets (approx. 16B/entry at capacity).
        let defs = self.def_stats();
        add(defs.shared_bytes, 0);
        for (unique, capacity) in [
            (defs.lut1_unique, self.lut1_defs.capacity()),
            (defs.lut2_unique, self.lut2_defs.capacity()),
            (defs.typed_unique, self.typed_lut_defs.capacity()),
        ] {
            add(unique * 16, unique);
            if capacity > 0 {
                add(capacity * 16, 1);
            }
        }
        (bytes, allocs)
    }
}

/// A tick entry a LUT state wants scheduled: delay in ticks from the
/// current generation, and priority. Depowering virtual-repeater ticks
/// use `Higher` and powering ticks `High`, as separate scheduler
/// entries, so the intermediate output between the two priorities is
/// exposed downstream exactly like the original repeater layer.
pub type Schedule = (usize, TickPriority);

/// Schedules returned by a LUT state update/tick. Almost always
/// 0-2 entries; inline storage avoids an allocation per event.
pub type Schedules = SmallVec<[Schedule; 2]>;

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
    /// Cached OR of `pending` batch masks, maintained on push/fire
    /// so `notify_stage` does not fold the queue on every update.
    pending_mask: u32,
    /// Pending threshold ticks in notice order. Each batch is the
    /// set of thresholds noticed by one update (or one pulse
    /// extension), and gets its own scheduler entry: merging batches
    /// noticed at different times into one entry would move the
    /// later thresholds to the earlier entry's queue position, where
    /// a same-priority competitor scheduled between the two notices
    /// would sample the merged output instead of the intermediate
    /// one the original repeater layer exposed.
    pending: SmallVec<[PendingBatch; 2]>,
    next_batch_id: u32,
}

/// `id`/`due_gen` are `u32`: batches fire one generation after
/// they are noticed, so live ids/generations are always within a
/// few of each other and wrapping cannot alias a live batch.
#[derive(Debug, Clone, Copy)]
struct PendingBatch {
    id: u32,
    due_gen: u32,
    mask: u32,
    depowering: bool,
}

impl BankStage {
    fn push_batch(&mut self, due_gen: u64, depowering: bool, mask: u32) -> u32 {
        let id = self.next_batch_id;
        self.next_batch_id = self.next_batch_id.wrapping_add(1);
        self.pending_mask |= mask;
        self.pending.push(PendingBatch {
            id,
            due_gen: due_gen as u32,
            mask,
            depowering,
        });
        id
    }

    fn refresh_pending_mask(&mut self) {
        self.pending_mask = self.pending.iter().fold(0, |acc, batch| acc | batch.mask);
    }

    /// Heap bytes held by the pending queue (0 while inline).
    fn heap_bytes(&self) -> usize {
        if self.pending.spilled() {
            self.pending.capacity() * std::mem::size_of::<PendingBatch>()
        } else {
            0
        }
    }
}

/// One scheduler entry belonging to a staged LUT node. Entries are
/// queued in schedule order so `tick` can fire exactly the batch
/// whose entry came up, instead of every threshold due that tick.
#[derive(Debug, Clone, Copy)]
struct LutEntry {
    due_gen: u32,
    /// Stage index, or `u32::MAX` for an externally scheduled tick
    /// (the compile-time initial-state correction), which only
    /// exposes the current internal output.
    stage: u32,
    batch_id: u32,
    priority: u8,
}

#[derive(Debug, Clone, Default)]
struct EntryBook {
    entries: SmallVec<[LutEntry; 2]>,
}

impl EntryBook {
    fn schedule_batch(
        &mut self,
        schedules: &mut Schedules,
        tick_gen: u64,
        due_gen: u64,
        priority: TickPriority,
        stage: usize,
        batch_id: u32,
    ) {
        self.entries.push(LutEntry {
            due_gen: due_gen as u32,
            stage: stage as u32,
            batch_id,
            priority: priority as u8,
        });
        schedules.push((due_gen.wrapping_sub(tick_gen) as usize, priority));
    }

    /// Record a tick scheduled outside the state (compile-time
    /// correction) so it does not consume a batch entry.
    fn note_external(&mut self, due_gen: u64, priority: TickPriority) {
        self.entries.push(LutEntry {
            due_gen: due_gen as u32,
            stage: u32::MAX,
            batch_id: 0,
            priority: priority as u8,
        });
    }

    fn pop_due(&mut self, tick_gen: u64, priority: TickPriority) -> Option<LutEntry> {
        // Entries are queued in schedule order, so the due entry is
        // almost always at the front; check it before scanning.
        let pos = match self.entries.first() {
            Some(entry) if entry.due_gen == tick_gen as u32 && entry.priority == priority as u8 => {
                0
            }
            _ => self.entries.iter().position(|entry| {
                entry.due_gen == tick_gen as u32 && entry.priority == priority as u8
            })?,
        };
        Some(self.entries.remove(pos))
    }

    fn heap_bytes(&self) -> usize {
        if self.entries.spilled() {
            self.entries.capacity() * std::mem::size_of::<LutEntry>()
        } else {
            0
        }
    }
}

/// Scheduling bookkeeping for sampled semantics, where one entry per
/// (generation, priority) is enough: sampling reads the current
/// input, so a second entry would sample the same value.
#[derive(Debug, Clone, Default)]
struct DedupBook {
    /// Latest scheduled (generation, priority). Sampled ticks are
    /// only ever scheduled for the next generation, so generations
    /// are monotonic and remembering the latest is enough to dedup;
    /// a set here allocated a tree node per schedule and made
    /// sampled LUTs slower than the virtual repeaters they replace.
    scheduled: Option<(u64, u8)>,
}

impl DedupBook {
    fn schedule(
        &mut self,
        schedules: &mut Schedules,
        tick_gen: u64,
        due_gen: u64,
        priority: TickPriority,
    ) {
        // Cap at the scheduler horizon: an early wakeup just
        // reschedules for the remaining delay at its tick. The
        // book must record the capped wake generation, not the
        // final due generation, or the reschedule at the early
        // wake dedups against itself and the delivery is lost
        // (sampled delays over 63, e.g. a 100-stage cone).
        let delay = (due_gen.wrapping_sub(tick_gen) as usize).clamp(1, 63);
        let wake_gen = tick_gen.wrapping_add(delay as u64);
        if self.scheduled != Some((wake_gen, priority as u8)) {
            self.scheduled = Some((wake_gen, priority as u8));
            schedules.push((delay, priority));
        }
    }

    fn fired(&mut self, tick_gen: u64, priority: TickPriority) {
        if self.scheduled == Some((tick_gen, priority as u8)) {
            self.scheduled = None;
        }
    }
}

/// Notice threshold crossings in one stage. `active(t)` says whether
/// threshold `t` exists, `input_above(t)` whether the stage input
/// currently exceeds it. Newly noticed thresholds are due next tick,
/// split into depowering (`Higher`) and powering (`High`) batches,
/// one scheduler entry per batch (see `BankStage::pending`).
fn notify_stage(
    stage_index: usize,
    stage: &mut BankStage,
    book: &mut EntryBook,
    schedules: &mut Schedules,
    tick_gen: u64,
    active_mask: u32,
    above_mask: u32,
) {
    // Thresholds that exist, are not already pending, and whose
    // desired state differs from the current one. One mask
    // computation replaces the per-threshold loop this used to be:
    // an analog layer notifies on every input change, so this is
    // the hot path that made dense analog LUTs cost as much as the
    // repeaters they replaced.
    let changed = active_mask & !stage.pending_mask & (stage.on_mask ^ above_mask);
    let depower = changed & stage.on_mask;
    let power = changed & !stage.on_mask;
    let due = tick_gen.wrapping_add(1);
    if depower != 0 {
        let id = stage.push_batch(due, true, depower);
        book.schedule_batch(
            schedules,
            tick_gen,
            due,
            TickPriority::Higher,
            stage_index,
            id,
        );
    }
    if power != 0 {
        let id = stage.push_batch(due, false, power);
        book.schedule_batch(
            schedules,
            tick_gen,
            due,
            TickPriority::High,
            stage_index,
            id,
        );
    }
}

/// Fire one pending batch of a stage. `batch_id` selects the batch
/// whose scheduler entry came up; `None` fires the oldest batch due
/// at (`tick_gen`, `depowering`), for ticks scheduled outside the
/// state. Returns whether a batch fired. Pulse-extension
/// reschedules are added to `schedules` as their own batch/entry,
/// at this tick's queue position, like the original repeater
/// rescheduling itself.
#[allow(clippy::too_many_arguments)]
fn fire_stage(
    stage_index: usize,
    stage: &mut BankStage,
    book: &mut EntryBook,
    schedules: &mut Schedules,
    tick_gen: u64,
    depowering: bool,
    batch_id: Option<u32>,
    above_mask: u32,
) -> bool {
    let Some(pos) = stage.pending.iter().position(|batch| {
        batch.due_gen == tick_gen as u32
            && batch.depowering == depowering
            && batch_id.is_none_or(|id| batch.id == id)
    }) else {
        return false;
    };
    let due = stage.pending.remove(pos).mask;
    // A threshold that fires now must not also fire from a stale
    // future batch (noticed earlier in this same tick).
    for batch in stage.pending.iter_mut() {
        batch.mask &= !due;
    }
    stage.pending.retain(|batch| batch.mask != 0);
    stage.refresh_pending_mask();
    // Powered thresholds depower only if the input fell below them;
    // unpowered ones power unconditionally and reschedule for
    // depower if the input already fell (pulse extension).
    let extension = due & !stage.on_mask & !above_mask;
    stage.on_mask = (stage.on_mask & !(due & !above_mask)) | (due & !stage.on_mask);
    // The line above toggles on every due bit except powered bits
    // whose input is still above (notch absorption); written as
    // mask algebra instead of a per-threshold loop.
    if extension != 0 {
        let due = tick_gen.wrapping_add(1);
        let id = stage.push_batch(due, true, extension);
        book.schedule_batch(
            schedules,
            tick_gen,
            due,
            TickPriority::Higher,
            stage_index,
            id,
        );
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
    queue: SmallVec<[(u64, u8); 2]>,
    /// Function value at the last sample. Only changes to this
    /// value can ever become visible downstream, so input changes
    /// that keep it (a cone whose output does not move) do not
    /// schedule sampling ticks at all.
    last_sampled_output: u8,
    output: u8,
    /// Generation at which an input change requested sampling.
    /// Delivery wakeups (and duplicates of them) must not sample
    /// before it: sampling on an earlier delivery wakeup would
    /// read the input one generation earlier than the cone it
    /// replaced.
    sample_due: Option<u32>,
    book: DedupBook,
}

impl SampledState {
    fn new(delay: u8, last_sampled_output: u8, output: u8) -> SampledState {
        // A declared output disagreeing with the function at the
        // current input (hand-written RIL) repairs itself at the
        // compile-time correction tick, generation 1.
        let mut queue = SmallVec::new();
        if output != last_sampled_output {
            queue.push((1, last_sampled_output));
        }
        SampledState {
            delay: delay.max(1),
            queue,
            last_sampled_output,
            output,
            sample_due: None,
            book: Default::default(),
        }
    }

    #[inline]
    fn update(&mut self, output: u8, tick_gen: u64) -> Schedules {
        // Only a function-output change needs a sampling tick.
        // Queued deliveries already have a wakeup scheduled at
        // their due generation (see `tick`), so waking every tick
        // while the queue is non-empty — the old behaviour — made
        // sampled LUTs tick once per tick for the whole delay,
        // which dominated sparse/pulse activity.
        let mut schedules = Schedules::new();
        if self.last_sampled_output != output {
            let due = tick_gen.wrapping_add(1) as u32;
            self.sample_due = Some(match self.sample_due {
                Some(existing) if existing.wrapping_sub(tick_gen as u32) <= 1 => existing,
                _ => due,
            });
            self.book.schedule(
                &mut schedules,
                tick_gen,
                tick_gen.wrapping_add(1),
                TickPriority::Normal,
            );
        }
        schedules
    }

    fn heap_bytes(&self) -> usize {
        if self.queue.spilled() {
            self.queue.capacity() * std::mem::size_of::<(u64, u8)>()
        } else {
            0
        }
    }

    /// Sample (the caller evaluated the function at the current
    /// input) and deliver due queue entries.
    #[inline]
    fn tick(&mut self, sampled_output: u8, tick_gen: u64) -> (u8, Schedules) {
        self.book.fired(tick_gen, TickPriority::Normal);
        if self
            .sample_due
            .is_some_and(|due| (tick_gen as u32).wrapping_sub(due) < (1 << 31))
        {
            self.sample_due = None;
            if self.last_sampled_output != sampled_output {
                self.last_sampled_output = sampled_output;
                let due = tick_gen.wrapping_add(self.delay as u64 - 1);
                self.queue.push((due, sampled_output));
            }
        }
        while let Some(&(due, value)) = self.queue.first() {
            if due > tick_gen {
                break;
            }
            self.queue.remove(0);
            self.output = value;
        }
        let mut schedules = Schedules::new();
        if let Some(&(due, _)) = self.queue.first() {
            // Wake one tick before the next delivery, then again
            // at the delivery itself. Scheduling the delivery
            // entry directly from the sampling tick would put it
            // ahead of same-priority entries created by the
            // previous delivery (e.g. a lamp's depower tick two
            // generations later), changing same-tick order versus
            // the cone this replaces; creating the delivery entry
            // one tick out keeps it behind them, as the old
            // wake-every-tick behaviour did.
            let wake = if due > tick_gen.wrapping_add(1) {
                due - 1
            } else {
                due
            };
            self.book
                .schedule(&mut schedules, tick_gen, wake, TickPriority::Normal);
        }
        (self.output, schedules)
    }
}

/// Point-in-time copy of a sampled LUT's mutable state, used
/// to seed the JIT shadow state at segment installation. The
/// shadow is authoritative while segments are installed
/// (every update/tick path routes natively); the Rust state
/// is only read again after a reset discards both.
#[derive(Debug, Clone)]
pub struct SampledSnapshot {
    pub delay: u8,
    pub queue: Vec<(u64, u8)>,
    pub last_sampled_output: u8,
    pub output: u8,
    pub sample_due: Option<u32>,
    pub book_scheduled: Option<(u64, u8)>,
}

impl SampledState {
    pub(crate) fn snapshot(&self) -> SampledSnapshot {
        SampledSnapshot {
            delay: self.delay,
            queue: self.queue.iter().copied().collect(),
            last_sampled_output: self.last_sampled_output,
            output: self.output,
            sample_due: self.sample_due,
            book_scheduled: self.book.scheduled,
        }
    }
}

/// Mask of thresholds `t` in `0..15` with `input > t`.
fn above_mask_15(input: u8) -> u32 {
    (1u32 << input.min(15)) - 1
}

/// Active-threshold mask of a one-input stage.
fn lut1_active_mask(stage: &Lut1Stage) -> u32 {
    stage
        .contributions
        .iter()
        .enumerate()
        .fold(0, |acc, (t, c)| if *c > 0 { acc | (1 << t) } else { acc })
}

/// Immutable definition of an `AnalogLut1` node, interned by
/// content in `LutStates` so identical parts share one copy.
/// `sampled_delay: Some(delay)` is sampled (comparator-cone, or
/// relaxed-mode) semantics with no stages; `None` is a staged
/// virtual-repeater pipeline whose length is the delay. The
/// effective mode is baked in at construction, so a relaxed staged
/// pipeline and a sampled cone with the same table and delay —
/// semantically identical — share a definition.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct Lut1Def {
    table: [u8; 16],
    stages: Box<[Lut1Stage]>,
    /// Per-stage active-threshold masks, derived from `stages`
    /// (so equality/hash stay consistent) and precomputed so the
    /// notify hot path is pure mask algebra.
    active_masks: Box<[u32]>,
    sampled_delay: Option<u8>,
}

impl Lut1Def {
    fn new(
        table: [u8; 16],
        stages: &[Lut1Stage],
        delay: u8,
        sampled: bool,
        relaxed: bool,
    ) -> Lut1Def {
        if sampled || relaxed {
            // Relaxed mode runs staged pipelines as sampled table
            // lookups with the same total delay: tick-boundary
            // outputs match when inputs are stable across each
            // interval, short pulses are not extended.
            let delay = if sampled {
                delay
            } else {
                stages.len().max(1) as u8
            };
            Lut1Def {
                table,
                stages: Box::new([]),
                active_masks: Box::new([]),
                sampled_delay: Some(delay.max(1)),
            }
        } else {
            Lut1Def {
                table,
                active_masks: stages.iter().map(lut1_active_mask).collect(),
                stages: stages.into(),
                sampled_delay: None,
            }
        }
    }

    fn payload_bytes(&self) -> usize {
        self.table.len() + self.stages.len() * std::mem::size_of::<Lut1Stage>()
    }
}

/// Runtime state of an `AnalogLut1` node: a shared definition plus
/// this instance's threshold banks / sampled queue / entry book.
#[derive(Debug, Clone)]
pub struct LutState {
    def: Arc<Lut1Def>,
    banks: SmallVec<[BankStage; 1]>,
    sampled: Option<SampledState>,
    book: EntryBook,
}

impl LutState {
    /// Unshared convenience constructor (tests); the backend goes
    /// through `LutStates::push_lut1` so definitions intern.
    #[cfg(test)]
    pub fn new(
        table: [u8; 16],
        stages: &[Lut1Stage],
        delay: u8,
        sampled: bool,
        relaxed: bool,
        input_power: u8,
        declared_output: u8,
    ) -> LutState {
        LutState::from_def(
            Arc::new(Lut1Def::new(table, stages, delay, sampled, relaxed)),
            input_power,
            declared_output,
        )
    }

    fn from_def(def: Arc<Lut1Def>, input_power: u8, declared_output: u8) -> LutState {
        if let Some(delay) = def.sampled_delay {
            return LutState {
                sampled: Some(SampledState::new(
                    delay,
                    def.table[input_power.min(15) as usize],
                    declared_output,
                )),
                def,
                banks: SmallVec::new(),
                book: Default::default(),
            };
        }
        let mut state = LutState {
            banks: def.stages.iter().map(|_| BankStage::default()).collect(),
            def,
            sampled: None,
            book: Default::default(),
        };
        // Seed powered thresholds from the current input, stage by
        // stage, so they match the layers this node replaced.
        let mut stage_input = input_power;
        for index in 0..state.def.stages.len() {
            if index > 0 {
                stage_input = stage_input.saturating_sub(state.def.stages[index].decay);
            }
            let stage = &state.def.stages[index];
            let bank = &mut state.banks[index];
            for (a, contribution) in stage.contributions.iter().enumerate() {
                if *contribution > 0 && stage_input as usize > a {
                    bank.on_mask |= 1 << a;
                }
            }
            stage_input = stage.eval(stage_input);
        }
        state
    }

    fn heap_bytes(&self) -> usize {
        let banks = if self.banks.spilled() {
            self.banks.capacity() * std::mem::size_of::<BankStage>()
        } else {
            0
        };
        banks
            + self.banks.iter().map(BankStage::heap_bytes).sum::<usize>()
            + self.book.heap_bytes()
            + self.sampled.as_ref().map_or(0, SampledState::heap_bytes)
    }

    fn heap_allocs(&self) -> usize {
        usize::from(self.banks.spilled())
            + self.banks.iter().filter(|b| b.pending.spilled()).count()
            + usize::from(self.book.entries.spilled())
            + self
                .sampled
                .as_ref()
                .map_or(0, |s| usize::from(s.queue.spilled()))
    }

    #[cfg(test)]
    pub fn shares_def_with(&self, other: &LutState) -> bool {
        Arc::ptr_eq(&self.def, &other.def)
    }

    fn stage_input(&self, index: usize, external: u8) -> u8 {
        if index == 0 {
            external
        } else {
            self.stage_output(index - 1)
                .saturating_sub(self.def.stages[index].decay)
        }
    }

    fn stage_output(&self, index: usize) -> u8 {
        let stage = &self.def.stages[index];
        let mut mask = self.banks[index].on_mask;
        let mut output = stage.base;
        while mask != 0 {
            let t = mask.trailing_zeros() as usize;
            output = output.max(stage.contributions[t]);
            mask &= mask - 1;
        }
        output
    }

    pub fn output(&self) -> u8 {
        if let Some(sampled) = &self.sampled {
            sampled.output
        } else if self.banks.is_empty() {
            self.def.table[0]
        } else {
            self.stage_output(self.banks.len() - 1)
        }
    }

    /// Function value at the given input, for compile-time
    /// initial-state correction of sampled/relaxed nodes.
    pub fn function_output(&self, input_power: u8) -> u8 {
        self.def.table[input_power.min(15) as usize]
    }

    pub fn is_sampled(&self) -> bool {
        self.sampled.is_some()
    }

    /// Sampled table + state snapshot for JIT compilation, if
    /// this instance runs sampled semantics.
    pub fn sampled_jit(&self) -> Option<([u8; 16], SampledSnapshot)> {
        self.sampled
            .as_ref()
            .map(|sampled| (self.def.table, sampled.snapshot()))
    }

    /// Record the compile-time correction tick (due generation 1)
    /// so it exposes the internal output without consuming a batch.
    pub fn note_correction_tick(&mut self, priority: TickPriority) {
        self.note_external_tick(1, priority);
    }

    /// Record a tick scheduled outside the state (saved world tick
    /// landing on a hand-built LUT) so entry order stays aligned.
    pub fn note_external_tick(&mut self, due_gen: u64, priority: TickPriority) {
        if self.sampled.is_none() {
            self.book.note_external(due_gen, priority);
        }
    }

    fn notify(&mut self, index: usize, external: u8, tick_gen: u64, schedules: &mut Schedules) {
        let input = self.stage_input(index, external);
        let active = self.def.active_masks[index];
        let bank = &mut self.banks[index];
        notify_stage(
            index,
            bank,
            &mut self.book,
            schedules,
            tick_gen,
            active,
            above_mask_15(input),
        );
    }

    pub fn update(&mut self, input_power: u8, tick_gen: u64) -> Schedules {
        if let Some(sampled) = &mut self.sampled {
            return sampled.update(self.def.table[input_power as usize], tick_gen);
        }
        let mut schedules = Schedules::new();
        if !self.banks.is_empty() {
            self.notify(0, input_power, tick_gen, &mut schedules);
        }
        schedules
    }

    pub fn tick(
        &mut self,
        input_power: u8,
        tick_gen: u64,
        priority: TickPriority,
    ) -> Option<(u8, Schedules)> {
        if let Some(sampled) = &mut self.sampled {
            let table = self.def.table;
            return Some(sampled.tick(table[input_power.min(15) as usize], tick_gen));
        }
        // Staged LUTs only tick at Higher (depowering) and High
        // (powering). A tick at any other priority can only come
        // from a hand-built graph; treating it as powering would
        // fire thresholds early, so just expose the output.
        if priority != TickPriority::Higher && priority != TickPriority::High {
            return Some((self.output(), Schedules::new()));
        }
        let depowering = priority == TickPriority::Higher;
        let mut schedules = Schedules::new();
        // Fire only the batch whose scheduler entry came up, so a
        // same-priority competitor scheduled between two notices
        // samples the intermediate output. An externally scheduled
        // tick (initial-state correction) fires nothing; an unknown
        // tick fires the oldest due batch so thresholds cannot stick.
        let entry = self.book.pop_due(tick_gen, priority);
        let target = match entry {
            Some(entry) if entry.stage != u32::MAX => {
                Some((entry.stage as usize, Some(entry.batch_id)))
            }
            Some(_) => None,
            None => (0..self.banks.len())
                .find(|&index| {
                    self.banks[index].pending.iter().any(|batch| {
                        batch.due_gen == tick_gen as u32 && batch.depowering == depowering
                    })
                })
                .map(|index| (index, None)),
        };
        if let Some((index, batch_id)) = target
            && index < self.banks.len()
        {
            let before = self.stage_output(index);
            let input = self.stage_input(index, input_power);
            let bank = &mut self.banks[index];
            let fired = fire_stage(
                index,
                bank,
                &mut self.book,
                &mut schedules,
                tick_gen,
                depowering,
                batch_id,
                above_mask_15(input),
            );
            if fired && self.stage_output(index) != before && index + 1 < self.banks.len() {
                self.notify(index + 1, input_power, tick_gen, &mut schedules);
            }
        }
        Some((self.output(), schedules))
    }
}

/// Immutable definition of an `AnalogLut2` node, interned by
/// content like `Lut1Def`. The function is the fitted formula when
/// one matches (no table stored), else the 256-entry table; stage
/// definitions (including a `ThresholdBank` first-stage table) and
/// the effective sampled delay are part of the key.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct Lut2Def {
    function: Lut2Function,
    stages: Box<[Lut2Stage]>,
    /// Per-stage active-threshold masks (see `Lut1Def`).
    active_masks: Box<[u32]>,
    sampled_delay: Option<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Lut2Function {
    Formula(AnalogFormula),
    Table(Box<[u8; 256]>),
}

impl Lut2Def {
    fn new(
        table: &[u8; 256],
        stages: &[Lut2Stage],
        delay: u8,
        sampled: bool,
        relaxed: bool,
    ) -> Lut2Def {
        let function = match AnalogFormula::fit(table) {
            Some(formula) => Lut2Function::Formula(formula),
            None => Lut2Function::Table(Box::new(*table)),
        };
        if sampled || relaxed {
            let delay = if sampled {
                delay
            } else {
                stages.len().max(1) as u8
            };
            Lut2Def {
                function,
                stages: Box::new([]),
                active_masks: Box::new([]),
                sampled_delay: Some(delay.max(1)),
            }
        } else {
            Lut2Def {
                function,
                active_masks: stages
                    .iter()
                    .map(|stage| match stage {
                        Lut2Stage::Contributions {
                            contributions_a,
                            contributions_b,
                            ..
                        } => {
                            lut1_active_mask(&Lut1Stage {
                                base: 0,
                                contributions: *contributions_a,
                                decay: 0,
                            }) | (lut1_active_mask(&Lut1Stage {
                                base: 0,
                                contributions: *contributions_b,
                                decay: 0,
                            }) << 15)
                        }
                        Lut2Stage::ThresholdBank(_) => (1 << 30) - 1,
                        Lut2Stage::Lut1(stage) => lut1_active_mask(stage),
                    })
                    .collect(),
                stages: stages.into(),
                sampled_delay: None,
            }
        }
    }

    fn payload_bytes(&self) -> usize {
        let function = match &self.function {
            Lut2Function::Formula(_) => 0,
            Lut2Function::Table(table) => table.len(),
        };
        let stages: usize = self
            .stages
            .iter()
            .map(|stage| {
                std::mem::size_of::<Lut2Stage>()
                    + match stage {
                        Lut2Stage::ThresholdBank(table) => table.len(),
                        _ => 0,
                    }
            })
            .sum();
        function + stages
    }
}

/// Runtime state of an `AnalogLut2` node: a shared definition plus
/// this instance's banks. The first stage has 30 thresholds
/// (0..15 for input `a`, 15..30 for input `b`); later stages are
/// one-input repeater layers with 15 thresholds.
#[derive(Debug, Clone)]
pub struct Lut2State {
    def: Arc<Lut2Def>,
    banks: SmallVec<[BankStage; 1]>,
    sampled: Option<SampledState>,
    book: EntryBook,
}

impl Lut2State {
    /// Unshared convenience constructor (tests); the backend goes
    /// through `LutStates::push_lut2` so definitions intern.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        table: &[u8; 256],
        stages: &[Lut2Stage],
        delay: u8,
        sampled: bool,
        relaxed: bool,
        input_a: u8,
        input_b: u8,
        declared_output: u8,
    ) -> Lut2State {
        Lut2State::from_def(
            Arc::new(Lut2Def::new(table, stages, delay, sampled, relaxed)),
            input_a,
            input_b,
            declared_output,
        )
    }

    fn from_def(def: Arc<Lut2Def>, input_a: u8, input_b: u8, declared_output: u8) -> Lut2State {
        if let Some(delay) = def.sampled_delay {
            let initial = match &def.function {
                Lut2Function::Formula(formula) => formula.eval(input_a.min(15), input_b.min(15)),
                Lut2Function::Table(table) => {
                    table[input_a.min(15) as usize * 16 + input_b.min(15) as usize]
                }
            };
            return Lut2State {
                sampled: Some(SampledState::new(delay, initial, declared_output)),
                def,
                banks: SmallVec::new(),
                book: Default::default(),
            };
        }
        let mut state = Lut2State {
            banks: def.stages.iter().map(|_| BankStage::default()).collect(),
            def,
            sampled: None,
            book: Default::default(),
        };
        // Seed powered thresholds stage by stage.
        let mut scalar_input = 0u8;
        for index in 0..state.banks.len() {
            let thresholds = if index == 0 { 30 } else { 15 };
            for t in 0..thresholds {
                if state.threshold_active(index, t)
                    && state.threshold_above(index, t, input_a, input_b, scalar_input)
                {
                    state.banks[index].on_mask |= 1 << t;
                }
            }
            scalar_input = state.stage_output(index);
            if index + 1 < state.banks.len() {
                let decay = match &state.def.stages[index + 1] {
                    Lut2Stage::Lut1(stage) => stage.decay,
                    _ => 0,
                };
                scalar_input = scalar_input.saturating_sub(decay);
            }
        }
        state
    }

    fn heap_bytes(&self) -> usize {
        let banks = if self.banks.spilled() {
            self.banks.capacity() * std::mem::size_of::<BankStage>()
        } else {
            0
        };
        banks
            + self.banks.iter().map(BankStage::heap_bytes).sum::<usize>()
            + self.book.heap_bytes()
            + self.sampled.as_ref().map_or(0, SampledState::heap_bytes)
    }

    fn heap_allocs(&self) -> usize {
        usize::from(self.banks.spilled())
            + self.banks.iter().filter(|b| b.pending.spilled()).count()
            + usize::from(self.book.entries.spilled())
            + self
                .sampled
                .as_ref()
                .map_or(0, |s| usize::from(s.queue.spilled()))
    }

    #[cfg(test)]
    pub fn shares_def_with(&self, other: &Lut2State) -> bool {
        Arc::ptr_eq(&self.def, &other.def)
    }

    fn eval(&self, a: u8, b: u8) -> u8 {
        match &self.def.function {
            Lut2Function::Formula(formula) => formula.eval(a, b),
            Lut2Function::Table(table) => table[a as usize * 16 + b as usize],
        }
    }

    fn threshold_active(&self, index: usize, t: u32) -> bool {
        match &self.def.stages[index] {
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
        let stage = &self.def.stages[index];
        let bank = &self.banks[index];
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
        if let Some(sampled) = &self.sampled {
            sampled.output
        } else if self.banks.is_empty() {
            self.eval(0, 0)
        } else {
            self.stage_output(self.banks.len() - 1)
        }
    }

    fn scalar_input(&self, index: usize) -> u8 {
        if index == 0 {
            0
        } else {
            let decay = match &self.def.stages[index] {
                Lut2Stage::Lut1(stage) => stage.decay,
                _ => 0,
            };
            self.stage_output(index - 1).saturating_sub(decay)
        }
    }

    /// Function value at the given inputs, for compile-time
    /// initial-state correction of sampled/relaxed nodes.
    pub fn function_output(&self, input_a: u8, input_b: u8) -> u8 {
        self.eval(input_a.min(15), input_b.min(15))
    }

    pub fn is_sampled(&self) -> bool {
        self.sampled.is_some()
    }

    /// Sampled table (materialized from the formula when
    /// needed) + state snapshot for JIT compilation.
    pub fn sampled_jit(&self) -> Option<([u8; 256], SampledSnapshot)> {
        self.sampled.as_ref().map(|sampled| {
            let mut table = [0u8; 256];
            for a in 0..16u8 {
                for b in 0..16u8 {
                    table[a as usize * 16 + b as usize] = self.function_output(a, b);
                }
            }
            (table, sampled.snapshot())
        })
    }

    pub fn note_correction_tick(&mut self, priority: TickPriority) {
        self.note_external_tick(1, priority);
    }

    /// Record a tick scheduled outside the state (saved world tick
    /// landing on a hand-built LUT) so entry order stays aligned.
    pub fn note_external_tick(&mut self, due_gen: u64, priority: TickPriority) {
        if self.sampled.is_none() {
            self.book.note_external(due_gen, priority);
        }
    }

    fn notify(
        &mut self,
        index: usize,
        input_a: u8,
        input_b: u8,
        tick_gen: u64,
        schedules: &mut Schedules,
    ) {
        let scalar = self.scalar_input(index);
        let above = if index == 0 {
            above_mask_15(input_a) | (above_mask_15(input_b) << 15)
        } else {
            above_mask_15(scalar)
        };
        let active = self.def.active_masks[index];
        let bank = &mut self.banks[index];
        notify_stage(
            index,
            bank,
            &mut self.book,
            schedules,
            tick_gen,
            active,
            above,
        );
    }

    pub fn update(&mut self, input_a: u8, input_b: u8, tick_gen: u64) -> Schedules {
        if self.sampled.is_some() {
            let output = self.eval(input_a, input_b);
            if let Some(sampled) = &mut self.sampled {
                return sampled.update(output, tick_gen);
            }
        }
        let mut schedules = Schedules::new();
        if !self.banks.is_empty() {
            self.notify(0, input_a, input_b, tick_gen, &mut schedules);
        }
        schedules
    }

    pub fn tick(
        &mut self,
        input_a: u8,
        input_b: u8,
        tick_gen: u64,
        priority: TickPriority,
    ) -> Option<(u8, Schedules)> {
        if self.sampled.is_some() {
            let output = self.eval(input_a, input_b);
            if let Some(sampled) = &mut self.sampled {
                return Some(sampled.tick(output, tick_gen));
            }
        }
        if priority != TickPriority::Higher && priority != TickPriority::High {
            return Some((self.output(), Schedules::new()));
        }
        let depowering = priority == TickPriority::Higher;
        let mut schedules = Schedules::new();
        // Fire only the batch whose scheduler entry came up (see
        // `LutState::tick`).
        let entry = self.book.pop_due(tick_gen, priority);
        let target = match entry {
            Some(entry) if entry.stage != u32::MAX => {
                Some((entry.stage as usize, Some(entry.batch_id)))
            }
            Some(_) => None,
            None => (0..self.banks.len())
                .find(|&index| {
                    self.banks[index].pending.iter().any(|batch| {
                        batch.due_gen == tick_gen as u32 && batch.depowering == depowering
                    })
                })
                .map(|index| (index, None)),
        };
        if let Some((index, batch_id)) = target
            && index < self.banks.len()
        {
            let before = self.stage_output(index);
            let scalar = self.scalar_input(index);
            let above = if index == 0 {
                above_mask_15(input_a) | (above_mask_15(input_b) << 15)
            } else {
                above_mask_15(scalar)
            };
            let bank = &mut self.banks[index];
            let fired = fire_stage(
                index,
                bank,
                &mut self.book,
                &mut schedules,
                tick_gen,
                depowering,
                batch_id,
                above,
            );
            if fired && self.stage_output(index) != before && index + 1 < self.banks.len() {
                self.notify(index + 1, input_a, input_b, tick_gen, &mut schedules);
            }
        }
        Some((self.output(), schedules))
    }
}

/// Immutable definition of a `TypedLut` node, interned by content
/// like `Lut1Def`: table, input partitions, mixed-radix strides
/// (derived from the partitions) and sampling delay.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct TypedLutDef {
    table: Box<[u8]>,
    inputs: Box<[TypedInput]>,
    strides: Box<[usize]>,
    delay: u8,
}

impl TypedLutDef {
    fn new(table: Box<[u8]>, inputs: Box<[TypedInput]>, delay: u8) -> TypedLutDef {
        let mut strides = Vec::with_capacity(inputs.len());
        let mut stride = 1usize;
        for input in &inputs {
            strides.push(stride);
            stride *= input.groups.max(1) as usize;
        }
        TypedLutDef {
            table,
            inputs,
            strides: strides.into(),
            delay,
        }
    }

    fn payload_bytes(&self) -> usize {
        self.table.len()
            + self.inputs.len() * std::mem::size_of::<TypedInput>()
            + self.strides.len() * std::mem::size_of::<usize>()
    }
}

/// One output node of a grouped `TypedLut`: shared group state
/// index plus position within the group.
#[derive(Debug, Clone, Copy)]
pub struct TypedLutOutput {
    pub group: usize,
    pub pos: usize,
}

/// Shared runtime state of one multi-output typed cone (decoder,
/// ROM, shared-operand logic): one group tuple / table index for
/// all outputs, one sampled queue per output. Only the first
/// output node carries the typed input links, so an input change
/// costs one boundary update for the whole cone instead of one
/// per output (a 4-bit decoder otherwise receives 16 updates per
/// address change, 55 of its 57 updates/tick under dense churn).
/// Single-output cones are groups of one and behave exactly as
/// before.
#[derive(Debug, Clone)]
pub struct TypedLutGroupState {
    defs: Vec<Arc<TypedLutDef>>,
    sampled: Vec<SampledState>,
    pub(crate) node_indices: Vec<usize>,
    groups: SmallVec<[u8; 8]>,
    index: usize,
}

impl TypedLutGroupState {
    fn new(
        def: Arc<TypedLutDef>,
        initial_strengths: Option<&[u8]>,
        declared_output: u8,
        node_index: usize,
    ) -> TypedLutGroupState {
        let strengths = initial_strengths.unwrap_or(&[]);
        let groups: SmallVec<[u8; 8]> = def
            .inputs
            .iter()
            .enumerate()
            .map(|(i, input)| {
                input.group_of[strengths.get(i).copied().unwrap_or(0).min(15) as usize]
            })
            .collect();
        let index = groups
            .iter()
            .zip(def.strides.iter())
            .map(|(group, stride)| *group as usize * stride)
            .sum::<usize>()
            .min(def.table.len().saturating_sub(1));
        let sampled = SampledState::new(def.delay, def.table[index], declared_output);
        TypedLutGroupState {
            defs: vec![def],
            sampled: vec![sampled],
            node_indices: vec![node_index],
            groups,
            index,
        }
    }

    fn register(
        &mut self,
        def: Arc<TypedLutDef>,
        initial_strengths: Option<&[u8]>,
        declared_output: u8,
        node_index: usize,
    ) -> usize {
        if let Some(strengths) = initial_strengths {
            // The link-carrying output seeds the shared tuple.
            for (i, input) in def.inputs.iter().enumerate() {
                if i < self.groups.len() {
                    self.groups[i] =
                        input.group_of[strengths.get(i).copied().unwrap_or(0).min(15) as usize];
                }
            }
            self.index = self
                .groups
                .iter()
                .zip(def.strides.iter())
                .map(|(group, stride)| *group as usize * stride)
                .sum::<usize>()
                .min(def.table.len().saturating_sub(1));
        }
        let index = self.index.min(def.table.len().saturating_sub(1));
        self.sampled.push(SampledState::new(
            def.delay,
            def.table[index],
            declared_output,
        ));
        self.defs.push(def);
        self.node_indices.push(node_index);
        self.defs.len() - 1
    }

    fn matches(&self, inputs: &[TypedInput], delay: u8) -> bool {
        self.defs[0].delay == delay && &*self.defs[0].inputs == inputs
    }

    pub fn outputs_len(&self) -> usize {
        self.defs.len()
    }

    pub fn inputs_len(&self) -> usize {
        self.defs[0].inputs.len()
    }

    pub fn function_output(&self, pos: usize) -> u8 {
        let def = &self.defs[pos];
        def.table[self.index.min(def.table.len().saturating_sub(1))]
    }

    #[cfg(test)]
    pub fn shares_def_with(&self, other: &TypedLutGroupState) -> bool {
        Arc::ptr_eq(&self.defs[0], &other.defs[0])
    }

    /// Snapshot for JIT compilation (single-output groups only;
    /// grouped cones stay interpreted so one tick can set every
    /// sibling output).
    #[allow(clippy::type_complexity)]
    pub fn typed_jit(
        &self,
        pos: usize,
    ) -> (
        Vec<u8>,
        Vec<[u8; 16]>,
        Vec<u32>,
        SampledSnapshot,
        Vec<u8>,
        usize,
    ) {
        let def = &self.defs[pos];
        (
            def.table.to_vec(),
            def.inputs.iter().map(|input| input.group_of).collect(),
            def.strides.iter().map(|stride| *stride as u32).collect(),
            self.sampled[pos].snapshot(),
            self.groups.to_vec(),
            self.index,
        )
    }

    /// One boundary update for the whole cone. Returns the
    /// per-output sampling schedules: each output keeps its own
    /// tick entry (and therefore its own position in the tick
    /// queue), because merging them into one carrier tick moved
    /// sampling/delivery across same-tick upstream changes and
    /// lamp depower entries and broke exact equivalence
    /// (decoder fuzz counterexample). The saving is the update
    /// fanout, which was the dominant term.
    pub fn update(&mut self, slot: u8, strength: u8, tick_gen: u64) -> Vec<(usize, Schedules)> {
        let slot = slot as usize;
        let def = &self.defs[0];
        if slot >= def.inputs.len() {
            return Vec::new();
        }
        let group = def.inputs[slot].group_of[strength.min(15) as usize];
        if group == self.groups[slot] {
            return Vec::new();
        }
        self.index = self.index - self.groups[slot] as usize * def.strides[slot]
            + group as usize * def.strides[slot];
        self.groups[slot] = group;
        let mut schedules = Vec::new();
        for pos in 0..self.defs.len() {
            let output = self.function_output(pos);
            let pos_schedules = self.sampled[pos].update(output, tick_gen);
            if !pos_schedules.is_empty() {
                schedules.push((pos, pos_schedules));
            }
        }
        schedules
    }

    pub fn tick_pos(&mut self, pos: usize, tick_gen: u64) -> (u8, Schedules) {
        let function = self.function_output(pos);
        self.sampled[pos].tick(function, tick_gen)
    }
}

/// One output node of a folded adder: which shared group state it
/// belongs to, which bit it drives, and its backend node index
/// (so a group tick can set sibling outputs).
#[derive(Debug, Clone, Copy)]
pub struct AdderOutput {
    pub group: usize,
    pub bit: u8,
}

/// Shared runtime state of one folded adder/subtractor. All
/// output bits share one state and only the first output node
/// receives the typed input links, so an input change costs one
/// update for the whole adder instead of one per output bit
/// (per-output duplication made the fold a pessimization: 9
/// outputs x 17 inputs). Per output bit, applied input bits are
/// a mask over the `2*width+1` slots; an input change is queued
/// per output with its due generation
/// (`change_gen + delays[bit][slot]`) — the history buffer that
/// absorbs per-input delay skew without physical late repeaters.
/// At a tick, every due entry is applied and each output's
/// formula bit is evaluated. Pulses keep their width, shifted by
/// the slot's delay. Settled guarantee: inputs stable for the
/// maximum delay give the exact formula output; the original
/// circuit's intermediate glitches are not reproduced (see
/// `compile_graph::NodeType::Adder`).
#[derive(Debug, Clone)]
pub struct AdderGroupState {
    width: u8,
    mode: crate::compile_graph::AdderMode,
    /// Per output bit (0..=width): per-slot arrival delays.
    delays: Vec<SmallVec<[u8; 17]>>,
    applied: Vec<u32>,
    /// Applied bits with every queued change folded in, per
    /// output bit: update coalescing without scanning the queue.
    latest: Vec<u32>,
    /// Pending changes bucketed by due generation modulo 128:
    /// (due generation, output bit, slot, value). A flat queue
    /// made every tick scan ~1000 entries under dense input
    /// churn (17 inputs x 9 outputs queued per tick).
    pending: Vec<Vec<(u64, u8, u8, bool)>>,
    /// Bitmask of due generations (mod 128) with a tick already
    /// scheduled, so many changes landing on the same due
    /// generation schedule one tick, not one each.
    scheduled: [u64; 2],
    /// Backend node index per output bit, if registered.
    outputs: Vec<Option<usize>>,
}

impl AdderGroupState {
    fn new(width: u8, mode: crate::compile_graph::AdderMode) -> AdderGroupState {
        let outputs = width as usize + 1;
        AdderGroupState {
            width,
            mode,
            delays: vec![SmallVec::new(); outputs],
            applied: vec![0; outputs],
            latest: vec![0; outputs],
            pending: vec![Vec::new(); 128],
            scheduled: [0; 2],
            outputs: vec![None; outputs],
        }
    }

    fn register(
        &mut self,
        bit: u8,
        node_index: usize,
        input_delays: &[u8],
        initial_strengths: Option<&[u8]>,
    ) {
        let bit = bit as usize;
        if bit >= self.outputs.len() {
            return;
        }
        self.outputs[bit] = Some(node_index);
        self.delays[bit] = input_delays.iter().copied().collect();
        if let Some(strengths) = initial_strengths {
            let mut applied = 0u32;
            for (slot, strength) in strengths.iter().enumerate() {
                if *strength > 0 && slot < 32 {
                    applied |= 1 << slot;
                }
            }
            for entry in self.applied.iter_mut() {
                *entry = applied;
            }
            for entry in self.latest.iter_mut() {
                *entry = applied;
            }
        }
    }

    pub fn function_output(&self, bit: u8) -> u8 {
        let width = self.width as usize;
        let applied = self.applied.get(bit as usize).copied().unwrap_or(0);
        let mask = if width >= 32 {
            u32::MAX
        } else {
            (1u32 << width) - 1
        };
        let a = applied & mask;
        let b = (applied >> width) & mask;
        let cin = applied >> (2 * width) & 1 == 1;
        let (sum, carry) = self.mode.evaluate(self.width, a, b, cin);
        let value = if (bit as usize) < width {
            sum >> bit & 1 == 1
        } else {
            carry
        };
        if value {
            15
        } else {
            0
        }
    }

    pub fn update(&mut self, slot: u8, strength: u8, tick_gen: u64) -> Schedules {
        let mut schedules = Schedules::new();
        let value = strength > 0;
        // Dependency pruning: sum bit i depends only on a_j/b_j
        // for j <= i and cin; carry-out on everything. Queueing
        // every output for every slot multiplied the work.
        let width = self.width as usize;
        let first_bit = if (slot as usize) < width {
            slot as usize
        } else if (slot as usize) < 2 * width {
            slot as usize - width
        } else {
            0
        };
        for bit in first_bit..self.outputs.len() {
            if (self.latest[bit] >> slot & 1 == 1) == value {
                continue;
            }
            if value {
                self.latest[bit] |= 1 << slot;
            } else {
                self.latest[bit] &= !(1 << slot);
            }
            let delay = self.delays[bit]
                .get(slot as usize)
                .copied()
                .unwrap_or(1)
                .max(1) as u64;
            let due = tick_gen.wrapping_add(delay);
            self.pending[(due % 128) as usize].push((due, bit as u8, slot, value));
            let mask_bit = due % 128;
            if self.scheduled[(mask_bit / 64) as usize] >> (mask_bit % 64) & 1 == 0 {
                self.scheduled[(mask_bit / 64) as usize] |= 1 << (mask_bit % 64);
                schedules.push((delay.min(63) as usize, mchprs_world::TickPriority::Normal));
            }
        }
        schedules
    }

    /// Apply due entries; returns `(node_index, strength)` for
    /// every registered output plus reschedules.
    pub fn tick(&mut self, tick_gen: u64) -> (Vec<(usize, u8)>, Schedules) {
        let mut schedules = Schedules::new();
        let mask_bit = tick_gen % 128;
        self.scheduled[(mask_bit / 64) as usize] &= !(1 << (mask_bit % 64));
        // Drain this generation's bucket. Entries due a whole
        // bucket cycle later (delay > 128) stay for their tick.
        let bucket = std::mem::take(&mut self.pending[(tick_gen % 128) as usize]);
        let mut next_due: Option<u64> = None;
        let mut dirty: u32 = 0;
        for (due, bit, slot, value) in bucket {
            if due <= tick_gen {
                dirty |= 1 << bit;
                if value {
                    self.applied[bit as usize] |= 1 << slot;
                } else {
                    self.applied[bit as usize] &= !(1 << slot);
                }
            } else {
                next_due = Some(next_due.map_or(due, |next: u64| next.min(due)));
                self.pending[(tick_gen % 128) as usize].push((due, bit, slot, value));
            }
        }
        if let Some(next_due) = next_due {
            let mask_bit = next_due % 128;
            if self.scheduled[(mask_bit / 64) as usize] >> (mask_bit % 64) & 1 == 0 {
                self.scheduled[(mask_bit / 64) as usize] |= 1 << (mask_bit % 64);
                let delay = next_due.saturating_sub(tick_gen).clamp(1, 63) as usize;
                schedules.push((delay, mchprs_world::TickPriority::Normal));
            }
        }
        let outputs = self
            .outputs
            .iter()
            .enumerate()
            .filter(|(bit, _)| dirty >> bit & 1 == 1)
            .filter_map(|(bit, node_index)| {
                node_index.map(|node_index| (node_index, self.function_output(bit as u8)))
            })
            .collect();
        (outputs, schedules)
    }
}

#[repr(align(16))]
#[derive(Debug, Clone, Default)]
pub struct NodeInput {
    pub ss_counts: [u16; 16],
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

// `Node` was 64 bytes (one cache line) when `ss_counts` was
// `[u8; 16]`; with `[u16; 16]` fan-in counts it is larger, so the
// old 64-byte alignment only padded the array stride without
// keeping a node on one line. The layout is measured by
// `DirectBackend::stats` instead of assumed here.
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
    /// Cached maxima of the input count buckets. Maintained by
    /// the interpreter notification path so a notification that
    /// cannot change the effective input can skip evaluation
    /// without scanning all 16 buckets. Native JIT code does
    /// not maintain these; the host refreshes them from the
    /// buckets before trusting them while segments are installed.
    pub default_input_power: u8,
    pub side_input_power: u8,
    /// Measurement kind index (see `node_kind_index`), cached
    /// so the notification path does not match on the type.
    pub kind_index: u8,
    /// Evaluation-skip class for notifications (see
    /// `DirectBackend::apply_input_change`): 0 always evaluate,
    /// 1 torch, 2 repeater, 3 comparator, 4 lamp, 5 bool sink
    /// (trapdoor/noteblock), 6 exact default (wire/lut1),
    /// 7 exact both (lut2).
    pub skip_class: u8,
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
    /// Binary powers of the transform: `transform_pow2[k]` is
    /// transform^(2^k). Exact for any tick count by composing bits;
    /// no cycle-length assumption (a 16-value function's power
    /// sequence need not cycle within any small bound).
    transform_pow2: Vec<[u8; 16]>,
    /// Tape index -> write override for one effective generation.
    /// A flat vector for ordinary ring sizes: `output_at` runs on
    /// every reader wakeup and a hash lookup per call (times the
    /// 63-step wakeup scan) dominated idle activity. Very large
    /// rings keep a hash map so the vector cannot blow up memory.
    overrides: OverrideStore,
    /// Materialized future tape for identity-transform,
    /// non-inverting rings: `values[tape]` is what the cell will
    /// read once every recorded write is effective (writes are
    /// recorded one generation ahead, so this is exactly the
    /// value at every future generation). Run boundaries are
    /// maintained incrementally, so a reader's next wakeup is a
    /// binary search instead of a 63-step scan of `output_at`,
    /// and a write that does not change the future tape does not
    /// wake readers at all. `None` for transforming/inverting
    /// rings, whose cell values depend on elapsed time.
    effective: Option<EffectiveTape>,
    /// `Some(v)` if every slot holds `v` (computed once; slots
    /// never change, writes live in `overrides`). `is_constant`
    /// runs on every reader wakeup and must not scan the tape.
    slots_constant: Option<u8>,
    transform_is_identity: bool,
    /// Write ports in this group, counted at compile time. A
    /// held write that is a no-op (every cell already satisfies
    /// it) only needs to keep ticking when another writer could
    /// break that state; a sole writer can stop ticking until
    /// its input changes.
    pub writers: usize,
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
    effective_gen: u64,
    base: u8,
    /// Base was corrected to the predecessor's new output
    /// (predecessor-first sampling); if the predecessor cell's
    /// own write changes later in the same generation, the base
    /// must follow it.
    base_corrected: bool,
    prev: Option<(u64, u8)>,
    /// (writer, is counterpart-cell contribution, mode, input).
    /// A small vector: writers per cell are few, and a tree node
    /// allocation per held-write tick was a measurable cost.
    contributions: SmallVec<[(usize, bool, LoopWriteMode, u8); 2]>,
}

impl LoopOverride {
    fn contribution(&self, writer: usize, counterpart: bool) -> Option<(LoopWriteMode, u8)> {
        self.contributions
            .iter()
            .find(|(w, c, _, _)| *w == writer && *c == counterpart)
            .map(|(_, _, mode, input)| (*mode, *input))
    }

    fn set_contribution(
        &mut self,
        writer: usize,
        counterpart: bool,
        mode: LoopWriteMode,
        input: u8,
    ) {
        if let Some(entry) = self
            .contributions
            .iter_mut()
            .find(|(w, c, _, _)| *w == writer && *c == counterpart)
        {
            entry.2 = mode;
            entry.3 = input;
        } else {
            self.contributions.push((writer, counterpart, mode, input));
        }
    }

    fn remove_contribution(&mut self, writer: usize, counterpart: bool) -> bool {
        match self
            .contributions
            .iter()
            .position(|(w, c, _, _)| *w == writer && *c == counterpart)
        {
            Some(pos) => {
                self.contributions.remove(pos);
                true
            }
            None => false,
        }
    }
}

/// Override storage: flat vector indexed by tape position for
/// rings up to 8192 cells, hash map beyond that.
#[derive(Debug, Clone)]
enum OverrideStore {
    Vec(Vec<Option<LoopOverride>>),
    Map(rustc_hash::FxHashMap<usize, LoopOverride>),
}

impl OverrideStore {
    fn new(period: usize) -> OverrideStore {
        if period <= 8192 {
            OverrideStore::Vec(vec![None; period])
        } else {
            OverrideStore::Map(Default::default())
        }
    }

    fn get(&self, tape: usize) -> Option<&LoopOverride> {
        match self {
            OverrideStore::Vec(slots) => slots.get(tape).and_then(Option::as_ref),
            OverrideStore::Map(map) => map.get(&tape),
        }
    }

    fn get_mut(&mut self, tape: usize) -> Option<&mut LoopOverride> {
        match self {
            OverrideStore::Vec(slots) => slots.get_mut(tape).and_then(Option::as_mut),
            OverrideStore::Map(map) => map.get_mut(&tape),
        }
    }

    fn insert(&mut self, tape: usize, over: LoopOverride) {
        match self {
            OverrideStore::Vec(slots) => {
                if let Some(slot) = slots.get_mut(tape) {
                    *slot = Some(over);
                }
            }
            OverrideStore::Map(map) => {
                map.insert(tape, over);
            }
        }
    }

    fn len(&self) -> usize {
        match self {
            OverrideStore::Vec(slots) => slots.iter().filter(|slot| slot.is_some()).count(),
            OverrideStore::Map(map) => map.len(),
        }
    }

    fn is_empty(&self) -> bool {
        match self {
            OverrideStore::Vec(slots) => slots.iter().all(Option::is_none),
            OverrideStore::Map(map) => map.is_empty(),
        }
    }

    fn heap_bytes(&self) -> usize {
        match self {
            OverrideStore::Vec(slots) => {
                slots.capacity() * std::mem::size_of::<Option<LoopOverride>>()
            }
            OverrideStore::Map(map) => map.len() * (std::mem::size_of::<LoopOverride>() + 32),
        }
    }
}

/// Future tape of an identity-transform ring (see
/// `LoopGroupState::effective`): cell values once recorded
/// writes are effective, the set of run boundaries
/// (`values[b] != values[b - 1]`), and per-value cell counts
/// for uniform/min/max queries.
#[derive(Debug, Clone)]
struct EffectiveTape {
    values: Box<[u8]>,
    /// Run-boundary bitset (bit b set iff values[b] !=
    /// values[b-1]). A bitset, not a tree set: a held write
    /// updates two boundaries per tick and tree node
    /// allocation dominated that path.
    boundaries: Box<[u64]>,
    counts: [usize; 16],
}

impl EffectiveTape {
    fn new(slots: &[u8]) -> EffectiveTape {
        let period = slots.len();
        let mut boundaries = vec![0u64; period.div_ceil(64)].into_boxed_slice();
        let mut counts = [0usize; 16];
        for (i, &value) in slots.iter().enumerate() {
            counts[value.min(15) as usize] += 1;
            if period > 1 && value != slots[(i + period - 1) % period] {
                boundaries[i / 64] |= 1 << (i % 64);
            }
        }
        EffectiveTape {
            values: slots.into(),
            boundaries,
            counts,
        }
    }

    /// Set one cell's future value; returns whether it changed.
    fn set(&mut self, tape: usize, value: u8) -> bool {
        let period = self.values.len();
        if period == 0 || tape >= period {
            return false;
        }
        let value = value.min(15);
        let old = self.values[tape];
        if old == value {
            return false;
        }
        self.values[tape] = value;
        self.counts[old.min(15) as usize] -= 1;
        self.counts[value as usize] += 1;
        if period > 1 {
            for boundary in [tape, (tape + 1) % period] {
                let prev = self.values[(boundary + period - 1) % period];
                if self.values[boundary] != prev {
                    self.boundaries[boundary / 64] |= 1 << (boundary % 64);
                } else {
                    self.boundaries[boundary / 64] &= !(1 << (boundary % 64));
                }
            }
        }
        true
    }

    fn greatest_boundary_le(&self, index: usize) -> Option<usize> {
        let mut word = index / 64;
        let mask = if index % 64 == 63 {
            u64::MAX
        } else {
            (1u64 << (index % 64 + 1)) - 1
        };
        let mut bits = self.boundaries.get(word).copied().unwrap_or(0) & mask;
        loop {
            if bits != 0 {
                return Some(word * 64 + 63 - bits.leading_zeros() as usize);
            }
            if word == 0 {
                return None;
            }
            word -= 1;
            bits = self.boundaries[word];
        }
    }

    fn uniform(&self) -> Option<u8> {
        (0..16u8).find(|&value| self.counts[value as usize] == self.values.len())
    }

    fn min_value(&self) -> u8 {
        (0..16u8)
            .find(|&value| self.counts[value as usize] > 0)
            .unwrap_or(0)
    }

    fn max_value(&self) -> u8 {
        (0..16u8)
            .rev()
            .find(|&value| self.counts[value as usize] > 0)
            .unwrap_or(0)
    }

    /// Smallest delay `d >= 1` at which a reader whose current
    /// tape index is `tape0` and whose current output is
    /// `current` sees a different value: the first position
    /// going backward from `tape0 - 1` whose future value is not
    /// `current`. `None` when every future value is `current`
    /// (the reader never needs to wake until a write changes
    /// the tape, and writes wake readers themselves).
    fn next_change_delay(&self, tape0: usize, current: u8) -> Option<usize> {
        let period = self.values.len();
        if period == 0 {
            return None;
        }
        let tape0 = tape0 % period;
        if let Some(uniform) = self.uniform() {
            return if uniform == current { None } else { Some(1) };
        }
        let prev = (tape0 + period - 1) % period;
        if self.values[prev] != current {
            return Some(1);
        }
        // The run of `current` containing `prev` starts at the
        // greatest boundary at or before `prev`, wrapping to the
        // greatest boundary overall when the run crosses index 0.
        // The change is one position before the run start.
        let start = self
            .greatest_boundary_le(prev)
            .or_else(|| self.greatest_boundary_le(period - 1))?;
        // Change position is one before the run start; delay is
        // the backward distance from `tape0` to it, in 1..=period.
        let change = (start + period - 1) % period;
        let delay = (tape0 + period - change) % period;
        Some(if delay == 0 { period } else { delay })
    }
}

impl LoopOverride {
    fn value(&self) -> u8 {
        let mut best: Option<(u8, LoopWriteMode, u8)> = None;
        for &(_, _, mode, input) in &self.contributions {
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
    pub fn new(mut slots: Box<[u8]>, transform: [u8; 16], invert_period: u16) -> LoopGroupState {
        for slot in slots.iter_mut() {
            *slot = (*slot).min(15);
        }
        let transform = transform.map(|value| value.min(15));
        let transform_is_identity = transform.iter().enumerate().all(|(x, y)| x as u8 == *y);
        // Identity rings never consult the power table
        // (`apply_transform` returns early); building 64 tables
        // per group was pure working-set waste.
        let mut pow2 = Vec::new();
        if !transform_is_identity {
            pow2.push(transform);
            for _ in 1..64 {
                let last = *pow2.last().unwrap();
                pow2.push(core::array::from_fn(|x| last[last[x] as usize]));
            }
        }
        let slots_constant = match slots.first() {
            Some(&first) if slots.iter().all(|slot| *slot == first) => Some(first),
            _ => None,
        };
        let effective = if transform_is_identity && invert_period == 0 {
            Some(EffectiveTape::new(&slots))
        } else {
            None
        };
        let overrides = OverrideStore::new(slots.len());
        LoopGroupState {
            slots,
            transform,
            invert_period,
            transform_pow2: pow2,
            overrides,
            effective,
            slots_constant,
            writers: 0,
            transform_is_identity,
        }
    }

    fn heap_bytes(&self) -> usize {
        self.slots.len()
            + self.transform_pow2.capacity() * 16
            + self.overrides.heap_bytes()
            + self
                .effective
                .as_ref()
                .map_or(0, |tape| tape.values.len() + tape.boundaries.len() * 8)
    }

    fn heap_allocs(&self) -> usize {
        1 + usize::from(self.transform_pow2.capacity() > 0)
            + self.overrides.len()
            + usize::from(self.effective.is_some())
    }

    /// Record a cell's future value in the effective tape;
    /// returns whether it changed. Without an effective tape
    /// (transforming/inverting ring) every write counts as a
    /// change, so readers wake exactly as before.
    fn note_effective(&mut self, tape: usize, value: u8) -> bool {
        match &mut self.effective {
            Some(effective) => effective.set(tape, value),
            None => true,
        }
    }

    /// Whether a held write of `mode`/`value` can no longer
    /// change the tape: every cell already satisfies it. The
    /// write port still ticks every generation while held (a
    /// foreign write could make the tape non-uniform again, and
    /// the held input must force the next arriving cell), but
    /// it skips the tape write and the reader-wake scan.
    pub fn held_write_noop(&self, mode: LoopWriteMode, value: u8) -> bool {
        let Some(effective) = &self.effective else {
            return false;
        };
        match mode {
            LoopWriteMode::Set => effective.uniform() == Some(15),
            LoopWriteMode::Clear => effective.uniform() == Some(0),
            LoopWriteMode::Analog => effective.uniform() == Some(value.min(15)),
            LoopWriteMode::Or => effective.min_value() >= value.min(15),
            LoopWriteMode::Subtract => value == 0 || effective.max_value() == 0,
        }
    }

    pub fn matches(&self, slots: &[u8], transform: [u8; 16], invert_period: u16) -> bool {
        &*self.slots == slots && self.transform == transform && self.invert_period == invert_period
    }

    /// A written boolean cell on an inverting ring's expanded tape
    /// flips once per physical lap.
    fn flip_written(&self, value: u8, elapsed: u64) -> u8 {
        if self.invert_period > 0
            && (elapsed / self.invert_period as u64) % 2 == 1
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

    /// The per-element transform `h`.
    pub fn transform_value(&self, value: u8) -> u8 {
        self.transform[value.min(15) as usize]
    }

    /// Whether every read port output is `value` forever (no writes
    /// pending, transform fixes the value, all slots hold it). An
    /// inverting ring flips written cells, so it is never constant
    /// unless the value cannot flip.
    pub fn is_constant(&self, value: u8) -> bool {
        self.overrides.is_empty()
            && self.transform[value.min(15) as usize] == value
            && self.slots_constant == Some(value)
            && (self.invert_period == 0 || (value != 0 && value != 15))
    }

    pub fn is_inverting(&self) -> bool {
        self.invert_period > 0
    }

    fn apply_transform(&self, value: u8, times: u64) -> u8 {
        let mut value = value.min(15);
        if self.transform_is_identity {
            return value;
        }
        let mut times = times;
        while times != 0 {
            let bit = times.trailing_zeros() as usize;
            value = self.transform_pow2[bit][value as usize];
            times &= times - 1;
        }
        value
    }

    /// Value at ring position `offset` at generation `tick_gen`.
    pub fn output_at(&self, offset: usize, tick_gen: u64) -> u8 {
        let period = self.slots.len() as i64;
        if period == 0 {
            return 0;
        }
        let tape = (offset as i64 - (tick_gen % period as u64) as i64).rem_euclid(period) as usize;
        if let Some(over) = self.overrides.get(tape) {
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
    /// samples at the tick). Returns whether the future tape
    /// changed; when it did not, readers need no wakeup (their
    /// boundary chain already accounts for the tape, and a
    /// constant tape needs no wakeup at all). Transforming and
    /// inverting rings always report a change.
    pub fn write(
        &mut self,
        writer: usize,
        offset: usize,
        tick_gen: u64,
        mode: LoopWriteMode,
        value: u8,
        predecessor_first: bool,
    ) -> bool {
        let mut changed = self.write_inner(
            writer,
            offset,
            tick_gen,
            mode,
            value,
            false,
            predecessor_first,
        );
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
            let period = self.invert_period as u64;
            changed |= self.write_inner(
                writer,
                offset,
                tick_gen.wrapping_add(period),
                LoopWriteMode::Analog,
                15 - forced,
                true,
                false,
            );
        }
        changed
    }

    #[allow(clippy::too_many_arguments)]
    fn write_inner(
        &mut self,
        writer: usize,
        offset: usize,
        tick_gen: u64,
        mode: LoopWriteMode,
        value: u8,
        counterpart: bool,
        predecessor_first: bool,
    ) -> bool {
        let period = self.slots.len() as i64;
        if period == 0 {
            return false;
        }
        let value = value.min(15);
        let effective_gen = tick_gen.wrapping_add(1);
        let tape =
            (offset as i64 - (effective_gen % period as u64) as i64).rem_euclid(period) as usize;
        let existing = self.overrides.get(tape);
        // Held idempotent write (Set/Clear/Analog with the same
        // value) rewriting a cell this writer already forced on an
        // earlier lap: the resolved value cannot change, so skip
        // replacing the override (a BTreeMap insert plus a fresh
        // contributions map every tick for a held write input).
        // Or/Subtract are not idempotent across laps, and a
        // transform/inversion makes elapsed time matter.
        if self.transform_is_identity
            && self.invert_period == 0
            && !counterpart
            && matches!(
                mode,
                LoopWriteMode::Set | LoopWriteMode::Clear | LoopWriteMode::Analog
            )
            && let Some(over) = existing
            && over.effective_gen <= tick_gen
            && over.contributions.len() == 1
            && over.contribution(writer, false) == Some((mode, value))
        {
            return false;
        }
        // Base for Or/Subtract resolution. The original element
        // samples its predecessor at the effective tick; if the
        // predecessor is itself a mismatch ticking that tick, it
        // was scheduled before this write was noticed (the write
        // is what schedules the element, unless it was already
        // pending), so it ticks first and the element samples the
        // predecessor's new output, not the previous tick's. That
        // is `transform[output_at(predecessor, effective_gen)]`.
        // When the predecessor is not a mismatch this equals the
        // synchronous base `output_at(offset, effective_gen)`, so
        // the correction only bites exactly in the adjacent-
        // mismatch case a write can create. (If the element was
        // already pending before the write was noticed, queue
        // order against the predecessor is not recorded; that
        // remains a same-tick ordering approximation.)
        let corrected_base = if predecessor_first
            && matches!(mode, LoopWriteMode::Or | LoopWriteMode::Subtract)
            && !counterpart
            && period > 1
        {
            let predecessor = (offset + period as usize - 1) % period as usize;
            Some(self.transform[self.output_at(predecessor, effective_gen).min(15) as usize])
        } else {
            None
        };
        if let Some(over) = existing
            && over.effective_gen == effective_gen
        {
            let over = self.overrides.get_mut(tape).unwrap();
            if let Some(base) = corrected_base {
                over.base = base;
                over.base_corrected = true;
            }
            over.set_contribution(writer, counterpart, mode, value);
            let value = over.value();
            let changed = self.note_effective(tape, value);
            changed | self.refresh_successor_base(tape, offset, effective_gen)
        } else {
            let base = corrected_base.unwrap_or_else(|| self.output_at(offset, effective_gen));
            let prev = match existing {
                Some(over) if over.effective_gen <= tick_gen => {
                    Some((over.effective_gen, over.value()))
                }
                Some(over) => over.prev,
                None => None,
            };
            let mut over = LoopOverride {
                effective_gen,
                base,
                base_corrected: predecessor_first,
                prev,
                contributions: SmallVec::new(),
            };
            over.set_contribution(writer, counterpart, mode, value);
            let value = over.value();
            self.overrides.insert(tape, over);
            let changed = self.note_effective(tape, value);
            changed | self.refresh_successor_base(tape, offset, effective_gen)
        }
    }

    /// If the successor cell's override for the same effective
    /// generation carries a predecessor-first corrected base, that
    /// base is this cell's new output; refresh it after this
    /// cell's write changes.
    fn refresh_successor_base(&mut self, tape: usize, offset: usize, effective_gen: u64) -> bool {
        let period = self.slots.len();
        if period <= 1 {
            return false;
        }
        // Tape index is (offset - effective_gen) mod period, so
        // the successor offset's cell is tape + 1.
        let successor_tape = (tape + 1) % period;
        let needs_refresh = self
            .overrides
            .get(successor_tape)
            .is_some_and(|over| over.base_corrected && over.effective_gen == effective_gen);
        if needs_refresh {
            let base = self.transform[self.output_at(offset, effective_gen).min(15) as usize];
            if let Some(over) = self.overrides.get_mut(successor_tape) {
                over.base = base;
                let value = over.value();
                return self.note_effective(successor_tape, value);
            }
        }
        false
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
    /// Returns whether the future tape changed (see `write`).
    pub fn retract_write(&mut self, writer: usize, offset: usize, tick_gen: u64) -> bool {
        let period = self.slots.len() as i64;
        if period == 0 {
            return false;
        }
        let effective_gen = tick_gen.wrapping_add(1);
        let tape =
            (offset as i64 - (effective_gen % period as u64) as i64).rem_euclid(period) as usize;
        let mut changed = false;
        let had_primary = match self.overrides.get_mut(tape) {
            Some(over) if over.effective_gen == effective_gen => {
                let removed = over.remove_contribution(writer, false);
                if removed {
                    let value = over.value();
                    changed = self.note_effective(tape, value);
                }
                removed
            }
            _ => false,
        };
        // Also retract the counterpart-cell contribution a lap
        // out, but only if this writer actually made the primary
        // write: the counterpart cell may hold a contribution from
        // a write one lap earlier, which must stand.
        if had_primary && self.invert_period > 0 {
            let period = self.slots.len() as i64;
            let counterpart_gen = effective_gen.wrapping_add(self.invert_period as u64);
            let counterpart_tape = (offset as i64 - (counterpart_gen % period as u64) as i64)
                .rem_euclid(period) as usize;
            if let Some(over) = self.overrides.get_mut(counterpart_tape)
                && over.effective_gen == counterpart_gen
            {
                over.remove_contribution(writer, true);
            }
        }
        if had_primary {
            changed |= self.refresh_successor_base(tape, offset, effective_gen);
        }
        changed
    }

    /// Value at ring position `offset` at generation `tick_gen`
    /// ignoring a provisional write effective at `tick_gen + 1` is
    /// not needed; this is the plain current value.
    pub fn value_at(&self, offset: usize, tick_gen: u64) -> u8 {
        self.output_at(offset, tick_gen)
    }

    /// Run-length encoding of the current tape as seen at generation
    /// `tick_gen` (for debugging and tests): consecutive equal slot values
    /// around the ring starting at position 0.
    #[cfg(test)]
    pub fn runs_at(&self, tick_gen: u64) -> Vec<(u8, usize)> {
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
    last_write_gen: Option<u64>,
    last_write_value: Option<u8>,
    /// Current write input strength as last seen by an update
    /// (0 until the first update or a held write at compile).
    current_input: u8,
    /// Generation for which a write change scheduled the ring
    /// element behind a pending predecessor (predecessor-first
    /// base correction). Latched for the whole generation: later
    /// input changes in the same interval find the element
    /// already pending, but the queue order was decided by the
    /// first change that scheduled it.
    predecessor_first_gen: Option<u64>,
    /// Whether the ring element was already pending at the first
    /// write-input change of `element_pending_gen`. Derived from
    /// output vs expected under the held input at that moment;
    /// later changes in the same interval can mask it (an
    /// intermediate input making expected equal the output does
    /// not unschedule the element).
    element_pending_gen: Option<u64>,
    element_pending: bool,
    /// Generation at which the element ticks because a write
    /// change scheduled it in the previous interval.
    scheduled_gen: Option<u64>,
    /// Input held at the start of the generation in which it
    /// first changed, for deriving pending status as of the
    /// interval start.
    input_at_gen_start: Option<(u64, u8)>,
    /// Comparator rings tick at Normal priority, repeater rings at
    /// Higher (depower) / High (power).
    pub comparator: bool,
    /// Generation of the pending read-port wakeup, if any. Prevents
    /// wakeup chains from multiplying on every write.
    wakeup_gen: Option<u64>,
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
            current_input: 0,
            predecessor_first_gen: None,
            element_pending_gen: None,
            element_pending: false,
            scheduled_gen: None,
            input_at_gen_start: None,
            comparator,
            wakeup_gen: None,
        }
    }

    pub fn is_write(&self) -> bool {
        self.write_offset.is_some()
    }

    /// Priority at which this read port wakes when its output is
    /// about to become `next` (currently `current`): comparator and
    /// torch elements tick at Normal, repeater elements at Higher
    /// when depowering and High when powering.
    pub fn wake_priority(&self, next: u8, current: u8) -> TickPriority {
        if self.comparator {
            TickPriority::Normal
        } else if next < current {
            TickPriority::Higher
        } else {
            TickPriority::High
        }
    }

    /// Register a write noticed at `tick_gen`. Returns true the
    /// first time per generation, so the tape write and reader
    /// wakeups happen once per interval.
    pub fn note_write_input(&mut self, tick_gen: u64, value: u8) -> bool {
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
    pub fn clear_write_input(&mut self, tick_gen: u64) {
        if self.last_write_gen == Some(tick_gen) {
            self.last_write_gen = None;
            self.last_write_value = None;
        }
    }

    pub fn last_write_gen(&self) -> Option<u64> {
        self.last_write_gen
    }

    pub fn current_input(&self) -> u8 {
        self.current_input
    }

    pub fn set_current_input(&mut self, value: u8) {
        self.current_input = value;
    }

    pub fn predecessor_first_gen(&self) -> Option<u64> {
        self.predecessor_first_gen
    }

    pub fn set_predecessor_first_gen(&mut self, generation: u64) {
        self.predecessor_first_gen = Some(generation);
    }

    pub fn element_pending_at(&self, generation: u64) -> Option<bool> {
        (self.element_pending_gen == Some(generation)).then_some(self.element_pending)
    }

    pub fn set_element_pending(&mut self, generation: u64, pending: bool) {
        self.element_pending_gen = Some(generation);
        self.element_pending = pending;
    }

    pub fn scheduled_at(&self, generation: u64) -> bool {
        self.scheduled_gen == Some(generation)
    }

    pub fn set_scheduled(&mut self, generation: u64) {
        self.scheduled_gen = Some(generation);
    }

    pub fn held_input_at(&self, generation: u64) -> u8 {
        match self.input_at_gen_start {
            Some((start_gen, input)) if start_gen == generation => input,
            _ => self.current_input,
        }
    }

    pub fn note_input_at_gen_start(&mut self, generation: u64, input: u8) {
        if self.input_at_gen_start.map(|(start_gen, _)| start_gen) != Some(generation) {
            self.input_at_gen_start = Some((generation, input));
        }
    }

    /// Claim a read-port wakeup at generation `gen`. Returns false
    /// if a wakeup at or before `gen` is already pending.
    pub fn claim_wakeup(&mut self, wakeup_gen: u64) -> bool {
        match self.wakeup_gen {
            Some(existing) if existing <= wakeup_gen => false,
            _ => {
                self.wakeup_gen = Some(wakeup_gen);
                true
            }
        }
    }

    pub fn wakeup_gen(&self) -> Option<u64> {
        self.wakeup_gen
    }

    /// Delay at which this read port should wake for a write at
    /// `write_offset` recorded at `tick_gen`, or `None` if an
    /// already-claimed wakeup will observe it in time. The written
    /// cell reaches this reader after
    /// `1 + (offset - write_offset) mod period` ticks; waking
    /// every reader next tick (the old behaviour) made a held
    /// write tick every reader every tick. An existing wakeup at
    /// or before the arrival recomputes the next boundary and
    /// chains, and arrivals beyond the 15-tick scheduler horizon
    /// are caught by the periodic recheck chain. Inverting rings
    /// keep the conservative next-tick wakeup (the counterpart
    /// cell can change the reader earlier than the direct arrival).
    pub fn write_wake_delay(
        &self,
        group: &LoopGroupState,
        write_offset: usize,
        tick_gen: u64,
        cap: usize,
    ) -> Option<usize> {
        let period = group.period();
        if period == 0 || group.is_inverting() {
            return Some(1);
        }
        let arrival = 1 + (self.offset % period + period - write_offset % period) % period;
        if let Some(existing) = self.wakeup_gen {
            if existing.wrapping_sub(tick_gen) <= arrival as u64 {
                return None;
            }
            if arrival > cap {
                return None;
            }
        }
        Some(arrival.min(cap))
    }

    pub fn clear_wakeup(&mut self, wakeup_gen: u64) {
        if self.wakeup_gen == Some(wakeup_gen) {
            self.wakeup_gen = None;
        }
    }

    /// Delay and priority of the next read-port wakeup: the next run
    /// boundary, or `cap` ticks later (the scheduler horizon)
    /// if the next boundary is further away. `None` if the output
    /// never changes. The scan is bounded by the period; overrides
    /// and transforms are part of `output_at`, so boundaries created
    /// by writes are found too.
    pub fn next_wakeup(
        &self,
        group: &LoopGroupState,
        tick_gen: u64,
        cap: usize,
    ) -> Option<(usize, TickPriority)> {
        if self.is_write() {
            return None;
        }
        let current = group.output_at(self.offset, tick_gen);
        // Identity-transform rings maintain the future tape and
        // its run boundaries incrementally, so the next change
        // is a binary search. This runs on every reader wakeup;
        // the old 63-step `output_at` scan (hash lookup per
        // step once writes existed) dominated idle activity.
        // A constant future tape needs no wakeup at all: the
        // next write that changes it wakes readers itself.
        if let Some(effective) = &group.effective {
            let period = group.slots.len();
            if period == 0 {
                return None;
            }
            let tape = (self.offset as i64 - (tick_gen % period as u64) as i64)
                .rem_euclid(period as i64) as usize;
            return match effective.next_change_delay(tape, current) {
                None => None,
                Some(delay) if delay <= cap => {
                    let output = effective.values[(tape + period - delay % period) % period];
                    Some((delay, self.wake_priority(output, current)))
                }
                Some(_) => Some((cap, self.wake_priority(current, current))),
            };
        }
        // Scanning past the scheduler horizon only to learn the
        // direction of a later change is wasted work (the priority
        // of a no-change wakeup does not matter, it reschedules).
        // The horizon is the scheduler queue length; scanning
        // further only to learn a later change's direction is
        // wasted work.
        for delay in 1..=cap {
            let output = group.output_at(self.offset, tick_gen.wrapping_add(delay as u64));
            if output != current {
                return Some((delay, self.wake_priority(output, current)));
            }
        }
        // No change within the horizon. Wake periodically to recheck
        // unless the output is provably constant forever: every slot
        // holds the current value, the transform fixes it, and no
        // write overrides are pending.
        if group.is_constant(current) {
            None
        } else {
            Some((cap, self.wake_priority(current, current)))
        }
    }
}

#[cfg(test)]
mod effective_tape_tests {
    use super::EffectiveTape;

    /// next_change_delay against a brute-force backward scan,
    /// over random tapes, point updates, and current values
    /// (including currents that disagree with the tape, the
    /// not-yet-effective write case).
    #[test]
    fn next_change_delay_matches_brute_force() {
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut rng = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..2000 {
            let period = 1 + (rng() % 40) as usize;
            let slots: Vec<u8> = (0..period).map(|_| (rng() % 4) as u8).collect();
            let mut tape = EffectiveTape::new(&slots);
            for _ in 0..20 {
                let at = (rng() as usize) % period;
                tape.set(at, (rng() % 4) as u8);
            }
            for tape0 in 0..period {
                for current in 0..4u8 {
                    let brute = (1..=period).find(|&delay| {
                        tape.values[(tape0 + period - delay % period) % period] != current
                    });
                    assert_eq!(
                        tape.next_change_delay(tape0, current),
                        brute,
                        "period {period} tape0 {tape0} current {current} values {:?}",
                        tape.values
                    );
                }
            }
            // Counts and boundaries stay consistent after updates.
            let mut counts = [0usize; 16];
            for &value in tape.values.iter() {
                counts[value as usize] += 1;
            }
            assert_eq!(tape.counts, counts);
            if period > 1 {
                for boundary in 0..period {
                    assert_eq!(
                        tape.boundaries[boundary / 64] >> (boundary % 64) & 1 == 1,
                        tape.values[boundary] != tape.values[(boundary + period - 1) % period]
                    );
                }
            }
        }
    }
}
#[cfg(test)]
mod sampled_delay_tests {
    use super::*;

    #[test]
    fn sampled_delivery_beyond_scheduler_horizon() {
        // Delay 100 > scheduler horizon 63: the capped early
        // wakeup must reschedule, not dedup against itself.
        let mut sampled = SampledState::new(100, 0, 0);
        let schedules = sampled.update(15, 0);
        assert_eq!(schedules.len(), 1);
        // Sample tick at gen 1, then follow reschedules.
        let mut tick_gen = 1u64;
        let mut output = 0;
        for _ in 0..10 {
            let (out, schedules) = sampled.tick(15, tick_gen);
            output = out;
            if schedules.is_empty() {
                break;
            }
            tick_gen += schedules[0].0 as u64;
        }
        assert_eq!(output, 15);
        assert_eq!(tick_gen, 100);
    }
}
