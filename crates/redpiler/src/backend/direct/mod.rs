//! The direct backend does not do code generation and operates on the `CompileNode` graph directly

mod compile;
#[cfg(test)]
mod cpu_real;
#[cfg(test)]
mod fuzz_audit;
mod jit;
mod node;
mod tick;
mod update;

use super::JITBackend;
use crate::backend::direct::node::ForwardLinks;
use crate::compile_graph::CompileGraph;
use crate::task_monitor::TaskMonitor;
use crate::{block_powered_mut, CompilerOptions};
use mchprs_blocks::block_entities::BlockEntity;
use mchprs_blocks::blocks::{Block, ComparatorMode, Instrument};
use mchprs_blocks::BlockPos;
use mchprs_redstone::{bool_to_ss, noteblock};
use mchprs_world::{TickEntry, TickPriority, World};
use node::{Lut2State, LutState, LutStates, Node, NodeId, NodeType, Nodes};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use std::fmt::Write;
use std::sync::Arc;
use std::{fmt, mem};
use tracing::{debug, warn};

/// One tick's scheduled entries, packed as `(node_index << 2) |
/// priority` in a single `Vec`. Four per-priority `Vec`s (the old
/// layout) retained four power-of-two capacities per queue slot,
/// which dominated the scheduler footprint at 64 slots; one
/// packed vec retains one. Drain order is priority-major, then
/// schedule order within a priority, exactly as before.
#[derive(Default, Clone)]
struct Queues(Vec<u32>);

struct TickScheduler {
    queues_deque: [Queues; Self::NUM_QUEUES],
    pos: usize,
    pending: usize,
    /// Measurement counters (see `RuntimeCounters`).
    pushes: u64,
    pops: u64,
    counters_enabled: bool,
    /// Per-node scheduler pushes for hot/cold profiling; empty
    /// unless profiling is enabled (see `ProfilingConfig`).
    pushes_by_node: Vec<u32>,
    /// Persistent native JIT queue slots (absolute queue
    /// index) while segments are installed, as an address so
    /// the backend stays `Send`; zero otherwise. Interpreted
    /// scheduling keeps the slot for its queue in sync so
    /// native appends and interpreted pushes never overwrite
    /// each other.
    jit_slots: usize,
}

impl Default for TickScheduler {
    fn default() -> Self {
        Self {
            queues_deque: std::array::from_fn(|_| Queues::default()),
            pos: 0,
            pending: 0,
            pushes: 0,
            pops: 0,
            counters_enabled: false,
            pushes_by_node: Vec::new(),
            jit_slots: 0,
        }
    }
}

impl TickScheduler {
    const NUM_PRIORITIES: usize = 4;
    /// Schedule delays are capped below this so ticks never
    /// alias. 64 (was 16) lets loop-memory read ports sleep until
    /// their next run boundary instead of waking every 15 ticks
    /// to recheck, which dominated sparse activity; the queue
    /// array itself is 64 x 4 empty `Vec`s.
    const NUM_QUEUES: usize = 64;

    fn reset<W: World>(&mut self, world: &mut W, blocks: &NodeBlocks) {
        for (idx, queues) in self.queues_deque.iter().enumerate() {
            let delay = if self.pos >= idx {
                idx + Self::NUM_QUEUES
            } else {
                idx
            } - self.pos;
            for entry in queues.0.iter() {
                let priority = Self::priorities()[(entry & 0b11) as usize];
                // Safety: entries are packed from a NodeId.
                let node = unsafe { NodeId::from_index((entry >> 2) as usize) };
                {
                    let node_blocks = blocks.get(node.index());
                    if node_blocks.is_empty() {
                        warn!("Cannot schedule tick for node {:?} because block information is missing", node);
                        continue;
                    };
                    for (pos, _) in node_blocks.iter().copied() {
                        world.schedule_tick(pos, delay as u32, priority);
                    }
                }
            }
        }
        for queues in self.queues_deque.iter_mut() {
            queues.0.clear();
        }
        self.pending = 0;
        self.pushes = 0;
        self.pops = 0;
        self.pushes_by_node.clear();
    }

    fn queue_capacity_bytes(&self) -> usize {
        self.queues_deque
            .iter()
            .map(|queues| queues.0.capacity() * 4)
            .sum::<usize>()
            + self.pushes_by_node.capacity() * 4
    }

    fn schedule_tick(&mut self, node: NodeId, delay: usize, priority: TickPriority) {
        debug_assert!(delay < Self::NUM_QUEUES);
        self.pending += 1;
        if self.counters_enabled {
            self.pushes += 1;
        }
        if let Some(count) = self.pushes_by_node.get_mut(node.index()) {
            *count = count.saturating_add(1);
        }
        let index = (self.pos + delay) % Self::NUM_QUEUES;
        self.queues_deque[index]
            .0
            .push(((node.index() as u32) << 2) | priority as u32);
        if self.jit_slots != 0 {
            let vec = &mut self.queues_deque[index].0;
            // Safety: jit_slots points at the host slot array
            // for the duration of the native call, and the
            // caller synchronized native appends into the Vec
            // before interpreted code could schedule.
            unsafe {
                *(self.jit_slots as *mut jit::QueueSlot).add(index) = jit::QueueSlot {
                    ptr: vec.as_mut_ptr(),
                    len: vec.len() as u64,
                    cap: vec.capacity() as u64,
                };
            }
        }
    }

    fn queues_this_tick(&mut self) -> Queues {
        self.pos = (self.pos + 1) % Self::NUM_QUEUES;
        let queues = mem::take(&mut self.queues_deque[self.pos]);
        let popped = queues.0.len();
        self.pending -= popped;
        if self.counters_enabled {
            self.pops += popped as u64;
        }
        queues
    }

    fn end_tick(&mut self, queues: Queues) {
        self.queues_deque[self.pos % Self::NUM_QUEUES] = queues;
    }

    fn priorities() -> [TickPriority; Self::NUM_PRIORITIES] {
        [
            TickPriority::Highest,
            TickPriority::Higher,
            TickPriority::High,
            TickPriority::Normal,
        ]
    }

    fn has_pending_ticks(&self) -> bool {
        self.pending > 0
    }
}

/// Per-node block lists as one flat arena plus a `(start, end)`
/// range per node (8 bytes/node), instead of a `SmallVec` per
/// node (64 bytes/node of mostly-empty inline storage). This is
/// cold data — only flush/reset/inspect touch it — but on a huge
/// plot it was a large share of the compiled footprint.
#[derive(Default)]
struct NodeBlocks {
    entries: Vec<(BlockPos, Block)>,
    ranges: Vec<(u32, u32)>,
}

impl NodeBlocks {
    fn build<'a>(lists: impl Iterator<Item = &'a [(BlockPos, u32)]>) -> NodeBlocks {
        let mut blocks = NodeBlocks::default();
        for list in lists {
            let start = blocks.entries.len();
            blocks
                .entries
                .extend(list.iter().map(|(pos, id)| (*pos, Block::from_id(*id))));
            blocks
                .ranges
                .push((start as u32, blocks.entries.len() as u32));
        }
        blocks
    }

    fn get(&self, node: usize) -> &[(BlockPos, Block)] {
        match self.ranges.get(node) {
            Some(&(start, end)) => &self.entries[start as usize..end as usize],
            None => &[],
        }
    }

    fn get_mut(&mut self, node: usize) -> &mut [(BlockPos, Block)] {
        match self.ranges.get(node).copied() {
            Some((start, end)) => &mut self.entries[start as usize..end as usize],
            None => &mut [],
        }
    }

    fn len(&self) -> usize {
        self.ranges.len()
    }

    fn bytes(&self) -> usize {
        self.entries.capacity() * std::mem::size_of::<(BlockPos, Block)>()
            + self.ranges.capacity() * 8
    }

    fn allocs(&self) -> usize {
        usize::from(self.entries.capacity() > 0) + usize::from(self.ranges.capacity() > 0)
    }
}

struct NoteBlockInfo {
    positions: SmallVec<[BlockPos; 1]>,
    instrument: Instrument,
    note: u8,
    pending: bool,
}

/// Node-kind index for measurement arrays.
pub(crate) fn node_kind_index(ty: &NodeType) -> usize {
    match ty {
        NodeType::Repeater { .. } => 0,
        NodeType::Torch => 1,
        NodeType::Comparator { .. } => 2,
        NodeType::Lamp => 3,
        NodeType::Button => 4,
        NodeType::Lever => 5,
        NodeType::PressurePlate => 6,
        NodeType::Trapdoor => 7,
        NodeType::Wire => 8,
        NodeType::Constant => 9,
        NodeType::NoteBlock { .. } => 10,
        NodeType::AnalogLut1 { .. } => 11,
        NodeType::AnalogLut2 { .. } => 12,
        NodeType::LoopMemory { .. } => 13,
        NodeType::TypedLut { .. } => 14,
        NodeType::Adder { .. } => 15,
    }
}

pub(crate) const NODE_KIND_NAMES: [&str; 16] = [
    "repeater",
    "torch",
    "comparator",
    "lamp",
    "button",
    "lever",
    "pressure_plate",
    "trapdoor",
    "wire",
    "constant",
    "noteblock",
    "analog_lut1",
    "analog_lut2",
    "loop_memory",
    "typed_lut",
    "adder",
];

/// Runtime measurement counters (maintained only when
/// profiling or JIT measurement is enabled): one array increment
/// per event, no allocation, no semantic effect. They answer
/// "what actually moves per tick" on a real circuit — node ticks
/// and downstream updates by kind, forward-link notifications,
/// and scheduler pushes/pops — which is what decides whether
/// abstraction can help (folding a part only saves the updates
/// that part used to receive and emit). Read via
/// `DirectBackend::counters`; reset at compile and reset.
#[derive(Debug, Default, Clone, Copy)]
pub struct RuntimeCounters {
    pub tick_nodes: [u64; 16],
    pub updates: [u64; 16],
    pub notifications: u64,
}

impl RuntimeCounters {
    pub fn total_tick_nodes(&self) -> u64 {
        self.tick_nodes.iter().sum()
    }

    pub fn total_updates(&self) -> u64 {
        self.updates.iter().sum()
    }
}

/// Compile-time working-set estimate of the compiled backend:
/// node counts by kind and approximate bytes per storage area.
/// Byte figures are capacity-based estimates (hash-map buckets
/// and BTree nodes are approximated), meant for comparing
/// configurations and judging cache fit, not exact accounting.
#[derive(Debug, Default, Clone)]
pub struct BackendStats {
    pub nodes_by_kind: [usize; 16],
    pub nodes: usize,
    pub links: usize,
    pub node_bytes: usize,
    pub link_bytes: usize,
    pub block_bytes: usize,
    pub pos_map_bytes: usize,
    pub lut_state_bytes: usize,
    pub scheduler_bytes: usize,
    pub noteblock_bytes: usize,
    pub total_bytes: usize,
    pub heap_allocs: usize,
    pub node_size: usize,
    pub lut1_state_size: usize,
    pub lut2_state_size: usize,
    pub typed_lut_state_size: usize,
}

/// Per-node activity for hot/cold profiling. Separate cold
/// storage, allocated only when profiling is enabled.
#[derive(Debug, Default, Clone, Copy)]
pub struct NodeActivity {
    pub ticks: u32,
    pub updates: u32,
    pub output_changes: u32,
}

impl NodeActivity {
    pub fn total(&self, pushes: u32) -> u64 {
        self.ticks as u64 + self.updates as u64 + self.output_changes as u64 + pushes as u64
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Heat {
    Hot,
    Cold,
    Neither,
}

/// Boxed queue-slot array for compiled code. The slots hold
/// raw pointers into the scheduler's queue `Vec`s, which the
/// backend owns; they are only dereferenced on the thread
/// running the backend, like the `jit_ctx` address.
// The field is only read through the raw `jit_slots` pointer
// handed to compiled code; owning it here keeps it alive.
#[allow(dead_code)]
struct JitSlotArray(Box<[jit::QueueSlot; TickScheduler::NUM_QUEUES]>);

// Safety: see the type comment; the array moves with the
// backend and its pointers are refreshed by scheduling.
unsafe impl Send for JitSlotArray {}

#[derive(Default)]
pub struct DirectBackend {
    nodes: Nodes,
    forward_links: ForwardLinks,
    blocks: NodeBlocks,
    pos_map: FxHashMap<BlockPos, NodeId>,
    scheduler: TickScheduler,
    noteblock_info: Vec<NoteBlockInfo>,
    /// Per-node state for LUT nodes.
    lut_states: LutStates,
    counters: RuntimeCounters,
    /// Counter gating: runtime counters are only maintained
    /// when profiling or JIT measurement is enabled. Always-on
    /// increments cost more than the evaluation skip saves on
    /// a real CPU (measured); `counters()` reads zero otherwise.
    counters_enabled: bool,
    profiling: crate::ProfilingConfig,
    jit_config: crate::JitConfig,
    jit_segments: Option<jit::CompiledSegments>,
    jit_pending: Option<jit::PendingSegments>,
    /// Active JIT context during a native tick call, so host
    /// callbacks and boundary notifications reuse it, as an
    /// address so the backend stays `Send`. Zero outside
    /// native execution.
    jit_ctx: usize,
    /// 0 = measuring window, 1 = compiling, 2 = installed/failed.
    jit_phase: u8,
    jit_ticks: u64,
    /// Predecessor links per node including constant sources
    /// (which have no forward links), built at compile time only
    /// when JIT is enabled.
    jit_predecessors: Vec<Vec<(usize, u8, bool)>>,
    /// Boundary-crossing counts while compiled code drives the
    /// tick loop: host tick callbacks, host notify callbacks,
    /// boundary update evaluations into a segment, and queue
    /// slot grow callbacks. Diagnostics for where JIT time goes;
    /// incremented only on those paths.
    jit_host_ticks: u64,
    jit_host_notifies: u64,
    jit_boundary_evals: u64,
    jit_grows: u64,
    /// Scratch for partitioning one tick's queue into priority
    /// order before handing it to compiled code (its dirty
    /// lists); capacity is reused across ticks.
    jit_scratch: Vec<u32>,
    /// Persistent queue slots for compiled code, installed
    /// with the segments and kept in sync by interpreted
    /// scheduling; `scheduler.jit_slots` points into this.
    jit_slot_array: Option<JitSlotArray>,
    /// Sampled-LUT shadow states for installed segments, in
    /// shadow order; authoritative while segments are
    /// installed (see `jit::SampledShadow`).
    jit_shadows: Vec<jit::SampledShadow>,
    activity: Vec<NodeActivity>,
    /// Nodes whose block state changed since the last flush, in
    /// first-change order. Flush used to scan every node (858us
    /// on a 151k-node real CPU, called after every tick batch);
    /// this list is appended only on a false->true transition of
    /// `Node::changed`, so it holds each dirty node once.
    /// Native JIT code sets `Node::changed` directly, so flush
    /// rescans for those while segments are installed (JIT is
    /// opt-in and gate-limited; the interpreter path never scans).
    changed_nodes: Vec<u32>,
    /// Ticks since compile (or since the profiling window reset).
    profile_ticks: u64,
    /// Relaxed tick-boundary semantics (see `CompilerOptions`).
    relaxed: bool,
    /// Tick generation, incremented at the start of every `tick`. Used by
    /// `LutState` to tell thresholds due later in the current tick from
    /// thresholds due at the next tick.
    tick_gen: u64,
}

impl DirectBackend {
    fn schedule_tick(&mut self, node_id: NodeId, delay: usize, priority: TickPriority) {
        self.scheduler.schedule_tick(node_id, delay, priority);
    }

    #[inline(always)]
    fn mark_changed(&mut self, node_id: NodeId) {
        if !self.nodes[node_id].changed {
            self.nodes[node_id].changed = true;
            self.changed_nodes.push(node_id.index() as u32);
        }
    }

    #[inline(always)]
    fn record_update(&mut self, node_id: NodeId) {
        if self.counters_enabled {
            self.counters.updates[self.nodes[node_id].kind_index as usize] += 1;
        }
        if !self.activity.is_empty() {
            let activity = &mut self.activity[node_id.index()];
            activity.updates = activity.updates.saturating_add(1);
        }
    }

    /// Apply one link notification to the target's input counts
    /// and decide whether evaluating the target can change
    /// anything. Most notifications on a real CPU cannot: a
    /// torch whose boolean input did not flip, a locked or
    /// pending repeater, a pending comparator, or any node
    /// whose effective input maximum did not move evaluates to
    /// a no-op (measured: 62-63% of all updates on Frostbyte /
    /// BatPU-2). Counts and counters are maintained either way,
    /// so later notifications and hot/cold accounting see the
    /// same state; only the evaluation call is skipped. The
    /// guards also cover inconsistent initial state: if the
    /// node's current output disagrees with what an evaluation
    /// would schedule, the evaluation runs.
    ///
    /// Boolean classes (torch/repeater/lamp/bool sink) only ever
    /// read bucket 0 (`u16::MAX - nonzero_count`), so only that
    /// bucket is maintained for them: a notification that does
    /// not cross zero changes no maintained state at all, and a
    /// crossing one is a single saturating step. The nonzero
    /// buckets of a boolean node are stale after compile; no
    /// reader consults them (tick/update read the boolean, JIT
    /// code reads bucket 0 for these kinds and maintains all
    /// buckets on its own notifications, which keeps bucket 0
    /// exact either way). Exact classes (comparator/wire/LUT)
    /// maintain all buckets and the cached maxima.
    ///
    /// For torch/repeater/comparator/lamp the evaluation is a
    /// single schedule (or the lamp's immediate turn-on) whose
    /// condition the skip decision has already computed, so
    /// decision and evaluation merge into this one pass instead
    /// of re-deriving everything in `update_node`; the return
    /// value then reports that nothing is left for the caller.
    /// Boundary notifications into a JIT segment
    /// (`force_evaluate`) never merge: native code evaluates.
    #[inline(always)]
    fn apply_input_change(
        &mut self,
        update: NodeId,
        side: bool,
        old_decayed: u8,
        new_decayed: u8,
        force_evaluate: bool,
    ) -> bool {
        enum Merged {
            Noop,
            Schedule(usize, TickPriority),
            Repeater {
                locked: bool,
                schedule: Option<(usize, TickPriority)>,
            },
            LampOn,
        }
        let (evaluate, merged) = {
            let node = &mut self.nodes[update];
            let class = node.skip_class;
            // Boolean flip is only possible when this link
            // crosses zero; only then can bucket 0 move.
            let crossing = (old_decayed == 0) != (new_decayed == 0);
            if matches!(class, 1 | 2 | 4 | 5) {
                let inputs = if side {
                    &mut node.side_inputs
                } else {
                    &mut node.default_inputs
                };
                let bool_before = inputs.ss_counts[0] != u16::MAX;
                if crossing {
                    // Bucket 0 encodes `MAX - nonzero_count`.
                    if old_decayed == 0 {
                        inputs.ss_counts[0] = inputs.ss_counts[0].saturating_sub(1);
                    } else {
                        inputs.ss_counts[0] = inputs.ss_counts[0].saturating_add(1);
                    }
                }
                let bool_after = inputs.ss_counts[0] != u16::MAX;
                let bool_changed = crossing && bool_before != bool_after;
                // The decision reads the default boolean; on a
                // side notification that is the other bucket.
                let default_bool = if side {
                    node.default_inputs.ss_counts[0] != u16::MAX
                } else {
                    bool_after
                };
                let evaluate = force_evaluate
                    || match class {
                        // Torch: boolean input flip, unless
                        // pending; the powered check covers
                        // inconsistent initial state.
                        1 => {
                            !node.pending_tick
                                && ((!side && bool_changed) || node.powered == default_bool)
                        }
                        2 => {
                            if side {
                                bool_changed
                                    || (!node.locked
                                        && !node.pending_tick
                                        && node.powered != default_bool)
                            } else {
                                !node.locked
                                    && !node.pending_tick
                                    && (bool_changed || node.powered != default_bool)
                            }
                        }
                        // Lamp / bool sink: lit state must match
                        // the boolean input; evaluating while lit
                        // with input off schedules the (duplicate)
                        // depower, as the interpreter always did.
                        _ => node.powered != default_bool,
                    };
                let merged = if !evaluate || force_evaluate {
                    None
                } else {
                    match class {
                        1 => Some(if node.powered != !default_bool {
                            Merged::Schedule(1, TickPriority::Normal)
                        } else {
                            Merged::Noop
                        }),
                        2 => {
                            let side_bool = if side {
                                bool_after
                            } else {
                                node.side_inputs.ss_counts[0] != u16::MAX
                            };
                            let schedule =
                                if !side_bool && !node.pending_tick && node.powered != default_bool
                                {
                                    let (delay, facing_diode) = match node.ty {
                                        NodeType::Repeater {
                                            delay,
                                            facing_diode,
                                        } => (delay as usize, facing_diode),
                                        _ => (1, false),
                                    };
                                    let priority = if facing_diode {
                                        TickPriority::Highest
                                    } else if !default_bool {
                                        TickPriority::Higher
                                    } else {
                                        TickPriority::High
                                    };
                                    Some((delay, priority))
                                } else {
                                    None
                                };
                            Some(Merged::Repeater {
                                locked: side_bool,
                                schedule,
                            })
                        }
                        4 => {
                            if node.powered && !default_bool {
                                Some(Merged::Schedule(2, TickPriority::Normal))
                            } else if !node.powered && default_bool {
                                Some(Merged::LampOn)
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                };
                (evaluate, merged)
            } else {
                // Native JIT code maintains the count buckets
                // but not the cached maxima; refresh before
                // trusting them.
                if class >= 3 && self.jit_segments.is_some() {
                    node.default_input_power =
                        last_index_positive(&node.default_inputs.ss_counts) as u8;
                    node.side_input_power = last_index_positive(&node.side_inputs.ss_counts) as u8;
                }
                let cached_max = if class >= 3 {
                    if side {
                        node.side_input_power
                    } else {
                        node.default_input_power
                    }
                } else {
                    0
                };
                let inputs = if side {
                    &mut node.side_inputs
                } else {
                    &mut node.default_inputs
                };
                // Saturating: counts cap at u16::MAX for absurd
                // fan-in (see compile.rs); never wrap or panic
                // here. Decayed strengths are at most 15 by
                // construction (`saturating_sub` of a strength),
                // so the bucket index is in bounds.
                debug_assert!(old_decayed <= 15 && new_decayed <= 15);
                // Safety: see above.
                unsafe {
                    let count = inputs.ss_counts.get_unchecked_mut(old_decayed as usize);
                    *count = count.saturating_sub(1);
                    let count = inputs.ss_counts.get_unchecked_mut(new_decayed as usize);
                    *count = count.saturating_add(1);
                }
                // Effective maximum after the change, from the
                // cache: only a fall of the unique maximum needs
                // a bucket scan.
                let max_changed = if class < 3 {
                    false
                } else {
                    let (max_after, changed) = if new_decayed > cached_max {
                        (new_decayed, true)
                    } else if old_decayed == cached_max && new_decayed < old_decayed {
                        if inputs.ss_counts[old_decayed as usize] > 0 {
                            (cached_max, false)
                        } else {
                            (last_index_positive(&inputs.ss_counts) as u8, true)
                        }
                    } else {
                        (cached_max, false)
                    };
                    if side {
                        node.side_input_power = max_after;
                    } else {
                        node.default_input_power = max_after;
                    }
                    changed
                };
                // Comparator evaluation only schedules when the
                // computed output differs, so compare exactly
                // instead of evaluating on every maximum move
                // (about half of comparator evaluations on a
                // real CPU scheduled nothing).
                let comparator_schedule = if class == 3 && !node.pending_tick {
                    match node.ty {
                        NodeType::Comparator {
                            mode,
                            far_input,
                            facing_diode,
                        } => {
                            let mut input = node.default_input_power;
                            if let Some(far) = far_input
                                && input < 15
                            {
                                input = far.get();
                            }
                            (calculate_comparator_output(mode, input, node.side_input_power)
                                != node.output_power)
                                .then_some(if facing_diode {
                                    TickPriority::High
                                } else {
                                    TickPriority::Normal
                                })
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let evaluate = force_evaluate
                    || match class {
                        3 => comparator_schedule.is_some(),
                        // Wire ignores side inputs; a staged LUT's
                        // update bookkeeping is generation-dependent,
                        // so side notifications to it still evaluate.
                        6 => {
                            if node.kind_index == 8 {
                                !side
                                    && (max_changed
                                        || node.output_power != node.default_input_power)
                            } else {
                                side || max_changed
                            }
                        }
                        7 => max_changed,
                        _ => true,
                    };
                let merged = if evaluate && !force_evaluate {
                    comparator_schedule.map(|priority| Merged::Schedule(1, priority))
                } else {
                    None
                };
                (evaluate, merged)
            }
        };
        // Counter gating: skipped notifications are not counted
        // as updates (notifications are counted separately at
        // the call site); counting every skipped notification
        // cost more than the evaluation it saved.
        if evaluate {
            self.record_update(update);
        }
        match merged {
            Some(Merged::Noop) => false,
            Some(Merged::Schedule(delay, priority)) => {
                self.nodes[update].pending_tick = true;
                self.scheduler.schedule_tick(update, delay, priority);
                false
            }
            Some(Merged::Repeater { locked, schedule }) => {
                self.nodes[update].locked = locked;
                if let Some((delay, priority)) = schedule {
                    self.nodes[update].pending_tick = true;
                    self.scheduler.schedule_tick(update, delay, priority);
                }
                false
            }
            Some(Merged::LampOn) => {
                let node = &mut self.nodes[update];
                node.powered = true;
                if !node.changed {
                    node.changed = true;
                    self.changed_nodes.push(update.index() as u32);
                }
                false
            }
            None => evaluate,
        }
    }

    /// Run the interpreter update for a target whose evaluation
    /// was not skipped, recording a newly-changed node for flush.
    #[inline(always)]
    fn run_update(&mut self, update: NodeId, typed_input: Option<(u8, u8)>) {
        let was_changed = self.nodes[update].changed;
        update::update_node(
            &mut self.scheduler,
            &mut self.noteblock_info,
            &mut self.lut_states.lut1,
            &mut self.lut_states.lut2,
            &self.lut_states.typed_lut,
            &mut self.lut_states.typed_lut_groups,
            &self.lut_states.adder,
            &mut self.lut_states.adder_groups,
            &mut self.lut_states.loops,
            &mut self.lut_states.loop_groups,
            &self.lut_states.loop_readers,
            self.tick_gen,
            &mut self.nodes,
            update,
            typed_input,
        );
        if !was_changed && self.nodes[update].changed {
            self.changed_nodes.push(update.index() as u32);
        }
    }

    /// Tick-loop JIT lifecycle, driven at tick boundaries:
    /// measure activity for the configured window, compile dense
    /// hot segments asynchronously, install them when ready
    /// within budget. Any failure leaves the interpreter running
    /// everything.
    fn jit_poll(&mut self) {
        if !self.jit_config.enabled || self.jit_phase == 2 {
            return;
        }
        if self.jit_phase == 1 {
            match self.jit_pending.as_ref().map(|pending| pending.poll()) {
                Some(jit::Poll::Ready(compiled)) => {
                    debug!(
                        "jit segments installed: {} segments, {} nodes, compiled in {:?}",
                        compiled.segments,
                        compiled.nodes.len(),
                        compiled.compile_time
                    );
                    self.jit_install(compiled);
                    self.jit_pending = None;
                    self.jit_phase = 2;
                }
                Some(jit::Poll::Failed) | None => {
                    self.jit_pending = None;
                    self.jit_phase = 2;
                    self.jit_drop_activity();
                }
                Some(jit::Poll::Waiting) => {}
            }
            return;
        }
        self.jit_ticks += 1;
        if self.jit_ticks < self.jit_config.window_ticks {
            return;
        }
        let segments = self.jit_select_segments(false);
        if segments.is_empty() {
            self.jit_phase = 2;
            self.jit_drop_activity();
            return;
        }
        self.jit_pending = Some(jit::PendingSegments::spawn(
            segments,
            Self::node_layout(),
            self.nodes.inner().len(),
            // Activity arrays survive installation only when
            // profiling is on; bake that into the code.
            self.profiling.enabled,
            jit_host_tick,
            jit_host_notify,
            jit_host_grow,
            self.jit_config.compile_budget_ms,
        ));
        self.jit_phase = 1;
    }

    /// Install compiled segments: build the persistent queue
    /// slots (pre-reserving the queues compiled code can
    /// append to from the current position) and drop activity
    /// recording unless profiling keeps it.
    fn jit_install(&mut self, compiled: jit::CompiledSegments) -> bool {
        // Seed sampled-LUT shadows from the current Rust
        // state; from here on the shadows are authoritative.
        let mut shadows = Vec::with_capacity(compiled.lut_nodes.len());
        for &(tag, lut_id) in &compiled.lut_nodes {
            let snapshot = match tag {
                0 => self.lut_states.lut1[lut_id as usize]
                    .sampled_jit()
                    .map(|(_, snapshot)| (snapshot, Vec::new(), 0)),
                1 => self.lut_states.lut2[lut_id as usize]
                    .sampled_jit()
                    .map(|(_, snapshot)| (snapshot, Vec::new(), 0)),
                _ => {
                    let output = self.lut_states.typed_lut[lut_id as usize];
                    let (_, _, _, snapshot, groups, index) =
                        self.lut_states.typed_lut_groups[output.group].typed_jit(output.pos);
                    Some((snapshot, groups, index))
                }
            };
            let Some((snapshot, groups, index)) = snapshot else {
                // State changed shape since selection; stay on
                // the interpreter.
                return false;
            };
            let mut shadow = jit::SampledShadow {
                delay: snapshot.delay as u32,
                queue_len: snapshot.queue.len() as u32,
                last_sampled: snapshot.last_sampled_output as u32,
                output: snapshot.output as u32,
                sample_due: snapshot.sample_due.map(|due| due as i64).unwrap_or(-1),
                book_gen: snapshot
                    .book_scheduled
                    .map(|(due_gen, _)| due_gen as i64)
                    .unwrap_or(-1),
                book_prio: snapshot
                    .book_scheduled
                    .map(|(_, prio)| prio as u32)
                    .unwrap_or(0),
                typed_index: index as u32,
                ..Default::default()
            };
            for (slot, (due_gen, value)) in snapshot.queue.iter().enumerate() {
                shadow.queue[slot] = (*due_gen, *value as u32);
            }
            for (slot, group) in groups.iter().enumerate() {
                shadow.typed_groups[slot] = *group;
            }
            shadows.push(shadow);
        }
        let mut slots = Box::new([jit::QueueSlot::default(); TickScheduler::NUM_QUEUES]);
        for (index, queue) in self.scheduler.queues_deque.iter_mut().enumerate() {
            let delay = (index + TickScheduler::NUM_QUEUES - self.scheduler.pos)
                % TickScheduler::NUM_QUEUES;
            if (1..=compiled.max_delay).contains(&delay)
                && queue.0.capacity() < queue.0.len() + compiled.reserve
            {
                queue.0.reserve(compiled.reserve);
            }
            slots[index] = jit::QueueSlot {
                ptr: queue.0.as_mut_ptr(),
                len: queue.0.len() as u64,
                cap: queue.0.capacity() as u64,
            };
        }
        self.scheduler.jit_slots = slots.as_mut_ptr() as usize;
        self.jit_slot_array = Some(JitSlotArray(slots));
        self.jit_shadows = shadows;
        self.jit_segments = Some(compiled);
        self.jit_drop_activity();
        true
    }

    /// Activity recording is only needed until segment
    /// selection finishes; dropping it removes the per-event
    /// increments from both execution paths. Profiling keeps
    /// its own recording.
    fn jit_drop_activity(&mut self) {
        if !self.profiling.enabled {
            self.activity.clear();
            self.scheduler.pushes_by_node.clear();
        }
    }

    fn node_layout() -> jit::NodeLayout {
        let node = Node {
            ty: NodeType::Wire,
            default_inputs: Default::default(),
            side_inputs: Default::default(),
            fwd_link_range: Default::default(),
            is_io: false,
            powered: false,
            locked: false,
            output_power: 0,
            changed: false,
            pending_tick: false,
            default_input_power: 0,
            side_input_power: 0,
            kind_index: 0,
            skip_class: 0,
        };
        let base = &node as *const Node as usize;
        let offset = |ptr: *const bool| ptr as usize - base;
        jit::NodeLayout {
            stride: std::mem::size_of::<Node>(),
            output_power: offset(&node.output_power as *const u8 as *const bool),
            powered: offset(&node.powered),
            locked: offset(&node.locked),
            changed: offset(&node.changed),
            pending_tick: offset(&node.pending_tick),
            default_counts: offset(node.default_inputs.ss_counts.as_ptr() as *const bool),
            side_counts: offset(node.side_inputs.ss_counts.as_ptr() as *const bool),
        }
    }

    fn jit_eligible(&self, index: usize) -> bool {
        match self.nodes.inner()[index].ty {
            NodeType::Comparator { .. }
            | NodeType::Torch
            | NodeType::Lamp
            | NodeType::Trapdoor
            | NodeType::Wire => true,
            // Sampled LUTs only; staged banks and loop memory
            // stay interpreted.
            NodeType::AnalogLut1 { lut_id } => self.lut_states.lut1[lut_id as usize].is_sampled(),
            NodeType::AnalogLut2 { lut_id } => self.lut_states.lut2[lut_id as usize].is_sampled(),
            NodeType::TypedLut { lut_id } => {
                let output = self.lut_states.typed_lut[lut_id as usize];
                let group = &self.lut_states.typed_lut_groups[output.group];
                group.outputs_len() == 1 && group.inputs_len() <= 16
            }
            // Native schedule slots are indexed by delay and
            // capped at the scheduler horizon.
            NodeType::Repeater { delay, .. } => (1..=63).contains(&delay),
            _ => false,
        }
    }

    fn jit_node_spec(&self, index: usize, in_segment: &[bool]) -> jit::JitNodeSpec {
        let node = &self.nodes.inner()[index];
        let kind = match node.ty {
            NodeType::Comparator {
                mode,
                far_input,
                facing_diode,
            } => jit::JitKind::Comparator {
                mode,
                far: far_input.map(|far| far.get()),
                facing_diode,
            },
            NodeType::Torch => jit::JitKind::Torch,
            NodeType::Lamp => jit::JitKind::Lamp,
            NodeType::Trapdoor => jit::JitKind::Trapdoor,
            NodeType::Wire => jit::JitKind::Wire,
            NodeType::Repeater {
                delay,
                facing_diode,
            } => jit::JitKind::Repeater {
                delay,
                facing_diode,
            },
            NodeType::AnalogLut1 { lut_id } => {
                let (table, snapshot) = self.lut_states.lut1[lut_id as usize]
                    .sampled_jit()
                    .expect("eligible lut1 is sampled");
                jit::JitKind::Lut1Sampled {
                    lut_id,
                    table,
                    delay: snapshot.delay,
                }
            }
            NodeType::AnalogLut2 { lut_id } => {
                let (table, snapshot) = self.lut_states.lut2[lut_id as usize]
                    .sampled_jit()
                    .expect("eligible lut2 is sampled");
                jit::JitKind::Lut2Sampled {
                    lut_id,
                    table: Box::new(table),
                    delay: snapshot.delay,
                }
            }
            NodeType::TypedLut { lut_id } => {
                let output = self.lut_states.typed_lut[lut_id as usize];
                let (table, group_of, strides, snapshot, _, _) =
                    self.lut_states.typed_lut_groups[output.group].typed_jit(output.pos);
                jit::JitKind::TypedSampled {
                    lut_id,
                    table,
                    group_of,
                    strides,
                    delay: snapshot.delay,
                }
            }
            _ => unreachable!("jit spec for ineligible node"),
        };
        let links = self
            .forward_links
            .get(&node.fwd_link_range)
            .iter()
            .map(|link| {
                let target = link.node().index();
                jit::JitLink {
                    target,
                    distance: link.ss(),
                    side: link.side(),
                    target_kind: node_kind_index(&self.nodes.inner()[target].ty) as u8,
                    target_in_segment: in_segment.get(target).copied().unwrap_or(false),
                }
            })
            .collect();
        jit::JitNodeSpec { index, kind, links }
    }

    /// Select dense hot segments. With `force_all`, every
    /// eligible node is chunked into segments (tests and
    /// benchmarks); otherwise clusters grow from the hottest
    /// eligible nodes through hot eligible neighbours and must
    /// pass the size and internal-edge density gates, because
    /// sparse-density segments lose to boundary callbacks.
    fn jit_select_segments(&self, force_all: bool) -> Vec<Vec<jit::JitNodeSpec>> {
        let total = self.nodes.inner().len();
        if force_all {
            let eligible: Vec<usize> = (0..total)
                .filter(|&index| self.jit_eligible(index))
                .take(self.jit_config.max_nodes)
                .collect();
            let mut in_segment = vec![false; total];
            for &index in &eligible {
                in_segment[index] = true;
            }
            return eligible
                .chunks(self.jit_config.segment_size)
                .map(|chunk| {
                    chunk
                        .iter()
                        .map(|&index| self.jit_node_spec(index, &in_segment))
                        .collect()
                })
                .collect();
        }
        let window = self.jit_ticks.max(1);
        let events = |index: usize| -> u64 {
            self.activity.get(index).map_or(0, |activity| {
                activity.updates as u64 + activity.ticks as u64
            })
        };
        let hot = |index: usize| -> bool {
            self.jit_eligible(index)
                && events(index) * 1000 >= self.jit_config.hot_rate_per_1000 * window
        };
        // Pack segments from hot components: grow a component
        // from the hottest remaining seed through eligible
        // neighbours, then keep packing further components
        // into the same segment until it reaches the size cap.
        // Independent subcircuits (fifty cones, say) never form
        // one connected cluster, but a segment is just a node
        // set, so packing them is what lets dense wide
        // circuits compile at all. Selection runs inside one
        // tick, so it must stay cheap even when thousands of
        // nodes are hot: membership uses generation stamps, the
        // frontier picks its hottest entry by linear scan, and
        // failed segments are capped.
        let total_ticks: u64 = self
            .activity
            .iter()
            .map(|activity| activity.ticks as u64)
            .sum();
        let mut assigned = vec![false; total];
        let mut tried = vec![false; total];
        let mut in_segment_stamp = vec![0u32; total];
        let mut in_frontier_stamp = vec![0u32; total];
        let mut generation = 0u32;
        let mut segments: Vec<Vec<usize>> = Vec::new();
        let mut compiled_nodes = 0usize;
        let mut failed_segments = 0usize;
        let mut seeds: Vec<usize> = (0..total).filter(|&index| hot(index)).collect();
        seeds.sort_by_key(|&index| std::cmp::Reverse(events(index)));
        let mut seed_cursor = 0usize;
        while segments.len() < self.jit_config.max_segments
            && compiled_nodes < self.jit_config.max_nodes
            && failed_segments < 8
        {
            let cap = self
                .jit_config
                .segment_size
                .min(self.jit_config.max_nodes - compiled_nodes);
            generation += 1;
            if generation == u32::MAX {
                in_segment_stamp.fill(0);
                in_frontier_stamp.fill(0);
                generation = 1;
            }
            let mut segment: Vec<usize> = Vec::new();
            let mut segment_seeds: Vec<usize> = Vec::new();
            while segment.len() < cap {
                // Next hot seed not already taken.
                let mut seed = None;
                while seed_cursor < seeds.len() {
                    let candidate = seeds[seed_cursor];
                    seed_cursor += 1;
                    if !assigned[candidate]
                        && !tried[candidate]
                        && in_segment_stamp[candidate] != generation
                    {
                        seed = Some(candidate);
                        break;
                    }
                }
                let Some(seed) = seed else {
                    break;
                };
                segment_seeds.push(seed);
                // Grow this seed's component into the segment.
                let mut frontier: Vec<usize> = Vec::new();
                let push_neighbours = |index: usize,
                                       frontier: &mut Vec<usize>,
                                       in_segment_stamp: &[u32],
                                       in_frontier_stamp: &mut [u32],
                                       assigned: &[bool]| {
                    if let Some(predecessors) = self.jit_predecessors.get(index) {
                        for &(from, _, _) in predecessors {
                            if self.jit_eligible(from)
                                && in_segment_stamp[from] != generation
                                && in_frontier_stamp[from] != generation
                                && !assigned[from]
                            {
                                in_frontier_stamp[from] = generation;
                                frontier.push(from);
                            }
                        }
                    }
                    let node = &self.nodes.inner()[index];
                    for link in self.forward_links.get(&node.fwd_link_range) {
                        let target = link.node().index();
                        if self.jit_eligible(target)
                            && in_segment_stamp[target] != generation
                            && in_frontier_stamp[target] != generation
                            && !assigned[target]
                        {
                            in_frontier_stamp[target] = generation;
                            frontier.push(target);
                        }
                    }
                };
                in_segment_stamp[seed] = generation;
                segment.push(seed);
                push_neighbours(
                    seed,
                    &mut frontier,
                    &in_segment_stamp,
                    &mut in_frontier_stamp,
                    &assigned,
                );
                while segment.len() < cap && !frontier.is_empty() {
                    let hottest = frontier
                        .iter()
                        .enumerate()
                        .max_by_key(|&(_, &index)| events(index))
                        .map(|(position, _)| position)
                        .unwrap_or(0);
                    let next = frontier.swap_remove(hottest);
                    if in_segment_stamp[next] == generation || assigned[next] {
                        continue;
                    }
                    in_segment_stamp[next] = generation;
                    segment.push(next);
                    push_neighbours(
                        next,
                        &mut frontier,
                        &in_segment_stamp,
                        &mut in_frontier_stamp,
                        &assigned,
                    );
                }
            }
            if segment.is_empty() {
                break;
            }
            // Density gate: internal directed edges over all
            // edges incident to the segment (internal edges
            // counted once, external in/out edges once each).
            // Edges to other selected segments count as
            // internal: notifications between segments stay
            // native.
            let mut internal = 0usize;
            let mut external = 0usize;
            for &index in &segment {
                let node = &self.nodes.inner()[index];
                for link in self.forward_links.get(&node.fwd_link_range) {
                    let target = link.node().index();
                    if in_segment_stamp[target] == generation || assigned[target] {
                        internal += 1;
                    } else {
                        external += 1;
                    }
                }
                if let Some(predecessors) = self.jit_predecessors.get(index) {
                    for &(from, _, _) in predecessors {
                        if in_segment_stamp[from] != generation && !assigned[from] {
                            external += 1;
                        }
                    }
                }
            }
            let incident = internal + external;
            let density_ok = incident == 0
                || (internal as u64) * 1000 >= self.jit_config.density_per_mille * incident as u64;
            let segment_ticks: u64 = segment
                .iter()
                .map(|&index| {
                    self.activity
                        .get(index)
                        .map_or(0, |activity| activity.ticks as u64)
                })
                .sum();
            let tick_rate_ok = segment_ticks * 1000
                >= self.jit_config.tick_rate_per_1000 * window * segment.len() as u64;
            let events_ok =
                segment_ticks * 1000 >= self.jit_config.min_tick_events_per_1000 * window;
            if segment.len() < self.jit_config.min_segment_nodes
                || !density_ok
                || !tick_rate_ok
                || !events_ok
            {
                for seed in segment_seeds {
                    tried[seed] = true;
                }
                failed_segments += 1;
                // Seeds consumed while packing this failed
                // segment may still seed a later one; rewind
                // past the ones not marked tried by rescanning
                // from the start is quadratic, so instead only
                // the segment seeds are excluded and the cursor
                // stays: other hot nodes in the failed segment
                // were already passed as seeds only if they
                // were the hottest remaining, which the tried
                // marks cover.
                continue;
            }
            for &index in &segment {
                assigned[index] = true;
            }
            compiled_nodes += segment.len();
            segments.push(segment);
        }
        // Coverage gate over all selected segments together:
        // non-segment queue entries call back into the
        // interpreter from compiled code, so what matters is
        // the aggregate share of tick events compiled, not any
        // one segment's share.
        let selected_ticks: u64 = segments
            .iter()
            .flat_map(|segment| segment.iter())
            .map(|&index| {
                self.activity
                    .get(index)
                    .map_or(0, |activity| activity.ticks as u64)
            })
            .sum();
        if total_ticks > 0
            && selected_ticks * 1000 < self.jit_config.coverage_per_mille * total_ticks
        {
            return Vec::new();
        }
        let mut in_segment = vec![false; total];
        for segment in &segments {
            for &index in segment {
                in_segment[index] = true;
            }
        }
        segments
            .into_iter()
            .map(|segment| {
                segment
                    .into_iter()
                    .map(|index| self.jit_node_spec(index, &in_segment))
                    .collect()
            })
            .collect()
    }

    /// Compile and install segments synchronously, selecting
    /// every eligible node up to the cap. Test and benchmark
    /// hook; production selection is asynchronous and
    /// activity-driven. Returns the compiled node count, 0 on
    /// failure.
    pub fn jit_force_compile_sync(&mut self) -> usize {
        let segments = self.jit_select_segments(true);
        match jit::compile_segments(
            segments,
            Self::node_layout(),
            self.nodes.inner().len(),
            self.profiling.enabled,
            jit_host_tick,
            jit_host_notify,
            jit_host_grow,
        ) {
            Some(compiled) => {
                let size = compiled.nodes.len();
                let installed = self.jit_install(compiled);
                self.jit_phase = 2;
                if installed {
                    size
                } else {
                    0
                }
            }
            None => 0,
        }
    }

    pub fn jit_segment_nodes(&self) -> usize {
        self.jit_segments
            .as_ref()
            .map(|compiled| compiled.nodes.len())
            .unwrap_or(0)
    }

    pub fn jit_compile_time(&self) -> Option<std::time::Duration> {
        self.jit_segments
            .as_ref()
            .map(|compiled| compiled.compile_time)
    }

    /// (host tick callbacks, host notify callbacks, boundary
    /// update evaluations, queue grow callbacks) since compile.
    pub fn jit_callback_counts(&self) -> (u64, u64, u64, u64) {
        (
            self.jit_host_ticks,
            self.jit_host_notifies,
            self.jit_boundary_evals,
            self.jit_grows,
        )
    }

    /// Build the shared context for one native call. O(1):
    /// queue slots are persistent and already in sync.
    fn jit_build_ctx(
        &mut self,
        queue: *const u32,
        queue_len: u64,
        position: *const i32,
        max_delay: usize,
    ) -> jit::JitCtx {
        jit::JitCtx {
            nodes: self.nodes.inner_mut().as_mut_ptr() as *mut u8,
            queue,
            queue_len,
            position,
            slots: self.scheduler.jit_slots as *mut jit::QueueSlot,
            sched_pos: self.scheduler.pos as u64,
            max_delay: max_delay as u64,
            pending: &mut self.scheduler.pending as *mut usize as *mut u64,
            pushes: &mut self.scheduler.pushes,
            tick_nodes: self.counters.tick_nodes.as_mut_ptr(),
            updates: self.counters.updates.as_mut_ptr(),
            notifications: &mut self.counters.notifications,
            activity: if self.activity.is_empty() {
                std::ptr::null_mut()
            } else {
                self.activity.as_mut_ptr() as *mut u32
            },
            pushes_by_node: if self.scheduler.pushes_by_node.is_empty() {
                std::ptr::null_mut()
            } else {
                self.scheduler.pushes_by_node.as_mut_ptr()
            },
            shadows: if self.jit_shadows.is_empty() {
                std::ptr::null_mut()
            } else {
                self.jit_shadows.as_mut_ptr() as *mut u8
            },
            tick_gen: self.tick_gen,
            host: self as *mut DirectBackend as *mut std::ffi::c_void,
            dirty_mask: 0,
        }
    }

    /// Expose native queue-slot appends (dirty mask) to the
    /// scheduler `Vec`s. Only slots compiled code appended to
    /// are touched.
    fn jit_sync_dirty(&mut self, ctx: &mut jit::JitCtx) {
        let mut mask = ctx.dirty_mask;
        if mask == 0 {
            return;
        }
        ctx.dirty_mask = 0;
        while mask != 0 {
            let index = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            // Safety: slots are the persistent array; native
            // appends stayed within the reserved capacity (or
            // went through the grow callback).
            let len = unsafe { (*(ctx.slots.add(index))).len } as usize;
            let vec = &mut self.scheduler.queues_deque[index].0;
            debug_assert!(len <= vec.capacity());
            // Safety: entries are plain u32 written by compiled
            // code within capacity.
            unsafe { vec.set_len(len) };
        }
    }

    /// Run one segment node's update decision from interpreted
    /// code (boundary notification; input counts already
    /// maintained by the caller). `pos` is the segment
    /// position from the compiled position table.
    fn jit_eval_update(&mut self, pos: usize) {
        self.jit_boundary_evals += 1;
        // Copy the scalars out so no segment clone (the
        // position table alone is kilobytes) happens per
        // boundary notification.
        let Some((func, max_delay, position)) = self.jit_segments.as_ref().map(|compiled| {
            (
                compiled.func,
                compiled.max_delay,
                compiled.position.as_ptr(),
            )
        }) else {
            return;
        };
        if self.jit_ctx != 0 {
            // Safety: the active context points at live backend
            // state for the duration of the native tick call.
            unsafe { func(self.jit_ctx as *mut jit::JitCtx, 1, pos as u64) };
            return;
        }
        let mut ctx = self.jit_build_ctx(std::ptr::null(), 0, position, max_delay);
        let previous = self.jit_ctx;
        self.jit_ctx = &mut ctx as *mut jit::JitCtx as usize;
        // Safety: ctx outlives the call and points at this
        // backend's live state.
        unsafe { func(&mut ctx, 1, pos as u64) };
        self.jit_ctx = previous;
        self.jit_sync_dirty(&mut ctx);
    }

    /// Run one typed-LUT segment node's slot update from
    /// interpreted code (boundary notification).
    fn jit_eval_typed(&mut self, pos: usize, slot: u8, value: u8) {
        self.jit_boundary_evals += 1;
        let Some((func, max_delay, position)) = self.jit_segments.as_ref().map(|compiled| {
            (
                compiled.func,
                compiled.max_delay,
                compiled.position.as_ptr(),
            )
        }) else {
            return;
        };
        let arg = pos as u64 | ((slot as u64) << 32) | ((value as u64) << 40);
        if self.jit_ctx != 0 {
            // Safety: active context, as in jit_eval_update.
            unsafe { func(self.jit_ctx as *mut jit::JitCtx, 2, arg) };
            return;
        }
        let mut ctx = self.jit_build_ctx(std::ptr::null(), 0, position, max_delay);
        let previous = self.jit_ctx;
        self.jit_ctx = &mut ctx as *mut jit::JitCtx as usize;
        // Safety: ctx outlives the call and points at live state.
        unsafe { func(&mut ctx, 2, arg) };
        self.jit_ctx = previous;
        self.jit_sync_dirty(&mut ctx);
    }

    pub fn counters(&self) -> RuntimeCounters {
        self.counters
    }

    pub fn scheduler_counters(&self) -> (u64, u64) {
        (self.scheduler.pushes, self.scheduler.pops)
    }

    pub fn reset_counters(&mut self) {
        self.counters = RuntimeCounters::default();
        self.scheduler.pushes = 0;
        self.scheduler.pops = 0;
        for activity in &mut self.activity {
            *activity = NodeActivity::default();
        }
        self.scheduler.pushes_by_node.fill(0);
        self.profile_ticks = 0;
    }

    #[inline]
    fn bump_tick(&mut self, node: NodeId) {
        if !self.activity.is_empty() {
            let activity = &mut self.activity[node.index()];
            activity.ticks = activity.ticks.saturating_add(1);
        }
    }

    #[inline]
    fn bump_output_change(&mut self, node: NodeId) {
        if !self.activity.is_empty() {
            let activity = &mut self.activity[node.index()];
            activity.output_changes = activity.output_changes.saturating_add(1);
        }
    }

    fn node_events(&self, node: usize) -> u64 {
        let pushes = self
            .scheduler
            .pushes_by_node
            .get(node)
            .copied()
            .unwrap_or(0);
        self.activity
            .get(node)
            .map_or(pushes as u64, |activity| activity.total(pushes))
    }

    fn classify(&self, events: u64) -> Heat {
        let ticks = self.profile_ticks.max(1);
        let rate_per_1000 = events * 1000 / ticks;
        let cfg = &self.profiling;
        if rate_per_1000 >= cfg.hot_rate_per_1000 || (cfg.hot_count > 0 && events >= cfg.hot_count)
        {
            Heat::Hot
        } else if rate_per_1000 <= cfg.cold_rate_per_1000
            && (cfg.cold_count == 0 || events <= cfg.cold_count)
        {
            Heat::Cold
        } else {
            Heat::Neither
        }
    }

    /// Hot/cold report: summary, hottest nodes, hottest regions
    /// (16x16 block columns, when nodes carry positions), and the
    /// cold share by kind. Cold parts are where abstraction or a
    /// faster backend cannot help; hot parts are where it can.
    pub fn hot_cold_report(&self) -> String {
        if !self.profiling.enabled {
            return "profiling is disabled: set redpiler_profiling_enabled = true in Config.toml and recompile".to_string();
        }
        let nodes = self.nodes.inner().len();
        let ticks = self.profile_ticks.max(1);
        let events: Vec<u64> = (0..nodes).map(|i| self.node_events(i)).collect();
        let total_events: u64 = events.iter().sum();
        let mut hot = 0usize;
        let mut cold = 0usize;
        let mut cold_by_kind = [0usize; 16];
        for (i, node) in self.nodes.inner().iter().enumerate() {
            match self.classify(events[i]) {
                Heat::Hot => hot += 1,
                Heat::Cold => {
                    cold += 1;
                    cold_by_kind[node_kind_index(&node.ty)] += 1;
                }
                Heat::Neither => {}
            }
        }
        let mut order: Vec<usize> = (0..nodes).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(events[i]));
        let top_n = self.profiling.top_n.min(nodes);
        let top_events: u64 = order.iter().take(top_n).map(|&i| events[i]).sum();
        let mut out = String::new();
        out.push_str(&format!(
            "hot/cold over {} ticks: {} nodes, {} hot, {} cold ({:.1}%), {} neither; top {} nodes = {:.1}% of {} events\n",
            self.profile_ticks,
            nodes,
            hot,
            cold,
            cold as f64 * 100.0 / nodes.max(1) as f64,
            nodes - hot - cold,
            top_n,
            top_events as f64 * 100.0 / total_events.max(1) as f64,
            total_events,
        ));
        for (rank, &i) in order.iter().take(top_n).enumerate() {
            let node = &self.nodes.inner()[i];
            let activity = self.activity.get(i).copied().unwrap_or_default();
            let pushes = self.scheduler.pushes_by_node.get(i).copied().unwrap_or(0);
            let pos = self
                .blocks
                .get(i)
                .first()
                .map(|(pos, _)| format!(" ({},{},{})", pos.x, pos.y, pos.z))
                .unwrap_or_default();
            out.push_str(&format!(
                "#{} {} node{}{} events={} rate={:.2}/tick ticks={} updates={} out={} pushes={}\n",
                rank + 1,
                NODE_KIND_NAMES[node_kind_index(&node.ty)],
                i,
                pos,
                events[i],
                events[i] as f64 / ticks as f64,
                activity.ticks,
                activity.updates,
                activity.output_changes,
                pushes,
            ));
        }
        // Region ranking by 16x16 column.
        let mut regions: FxHashMap<(i32, i32), (u64, usize, usize)> = FxHashMap::default();
        for (i, &node_events) in events.iter().enumerate() {
            if let Some((pos, _)) = self.blocks.get(i).first() {
                let entry = regions.entry((pos.x >> 4, pos.z >> 4)).or_default();
                entry.0 += node_events;
                entry.1 += 1;
                if self.classify(node_events) == Heat::Hot {
                    entry.2 += 1;
                }
            }
        }
        if !regions.is_empty() {
            let mut regions: Vec<_> = regions.into_iter().collect();
            regions.sort_by_key(|(_, (events, _, _))| std::cmp::Reverse(*events));
            out.push_str("hot regions (16x16 columns):\n");
            for ((rx, rz), (events, count, hot_count)) in regions.iter().take(top_n) {
                out.push_str(&format!(
                    "region ({},{}) blocks x {}..{} z {}..{} events={} rate={:.2}/tick nodes={} hot={}\n",
                    rx,
                    rz,
                    rx * 16,
                    rx * 16 + 15,
                    rz * 16,
                    rz * 16 + 15,
                    events,
                    *events as f64 / ticks as f64,
                    count,
                    hot_count,
                ));
            }
        }
        let cold_kinds = NODE_KIND_NAMES
            .iter()
            .zip(cold_by_kind.iter())
            .filter(|(_, count)| **count > 0)
            .map(|(name, count)| format!("{name}={count}"))
            .collect::<Vec<_>>()
            .join(" ");
        out.push_str(&format!("cold by kind: {cold_kinds}"));
        out
    }

    /// Working-set estimate; see `BackendStats`.
    pub fn stats(&self) -> BackendStats {
        let mut stats = BackendStats {
            node_size: std::mem::size_of::<Node>(),
            lut1_state_size: std::mem::size_of::<LutState>(),
            lut2_state_size: std::mem::size_of::<Lut2State>(),
            typed_lut_state_size: std::mem::size_of::<node::TypedLutGroupState>(),
            ..Default::default()
        };
        for node in self.nodes.inner() {
            stats.nodes_by_kind[node_kind_index(&node.ty)] += 1;
        }
        stats.nodes = self.nodes.inner().len();
        stats.links = self.forward_links.len();
        stats.node_bytes = stats.nodes * stats.node_size;
        stats.link_bytes = self.forward_links.capacity() * std::mem::size_of::<node::ForwardLink>();
        // Per-node block lists: the SmallVec array itself plus any
        // spilled entries. This is cold storage (flush/reset only)
        // but it is part of the footprint a huge plot carries.
        stats.block_bytes = self.blocks.bytes();
        stats.pos_map_bytes = self.pos_map.capacity()
            * (std::mem::size_of::<BlockPos>() + std::mem::size_of::<NodeId>() + 1);
        let (lut_bytes, lut_allocs) = self.lut_states.heap_stats();
        stats.lut_state_bytes =
            lut_bytes + self.activity.capacity() * std::mem::size_of::<NodeActivity>();
        stats.scheduler_bytes = self.scheduler.queue_capacity_bytes();
        stats.noteblock_bytes =
            self.noteblock_info.capacity() * std::mem::size_of::<NoteBlockInfo>();
        stats.heap_allocs = lut_allocs
            + usize::from(stats.nodes > 0)
            + usize::from(self.forward_links.capacity() > 0)
            + self.blocks.allocs()
            + usize::from(self.pos_map.capacity() > 0);
        stats.total_bytes = stats.node_bytes
            + stats.link_bytes
            + stats.block_bytes
            + stats.pos_map_bytes
            + stats.lut_state_bytes
            + stats.scheduler_bytes
            + stats.noteblock_bytes;
        stats
    }

    fn set_node(&mut self, node_id: NodeId, powered: bool, new_power: u8) {
        if self.nodes[node_id].output_power != new_power {
            self.bump_output_change(node_id);
        }
        self.mark_changed(node_id);
        let node = &mut self.nodes[node_id];
        let old_power = node.output_power;

        node.powered = powered;
        node.output_power = new_power;

        // Raw slice: forward links are immutable after compile,
        // and the loop body needs `&mut self` for boundary JIT
        // evaluation, which a borrowed slice would forbid.
        let links = self.forward_links.get(&node.fwd_link_range);
        let links: &[node::ForwardLink] =
            unsafe { std::slice::from_raw_parts(links.as_ptr(), links.len()) };
        for forward_link in links {
            if self.counters_enabled {
                self.counters.notifications += 1;
            }
            if self.nodes[forward_link.node()].kind_index >= 14 {
                // Typed links encode the input slot in the ss
                // field; the state ignores changes within a group.
                if old_power == new_power {
                    continue;
                }
                if self.nodes[forward_link.node()].kind_index == 14
                    && let Some(pos) = self.jit_segments.as_ref().and_then(|compiled| {
                        compiled
                            .position
                            .get(forward_link.node().index())
                            .copied()
                            .filter(|&pos| pos >= 0)
                    })
                {
                    self.record_update(forward_link.node());
                    self.jit_eval_typed(pos as usize, forward_link.ss(), new_power);
                    continue;
                }
                self.record_update(forward_link.node());
                self.run_update(forward_link.node(), Some((forward_link.ss(), new_power)));
                continue;
            }
            let side = forward_link.side();
            let distance = forward_link.ss();
            let update = forward_link.node();
            let old_power = old_power.saturating_sub(distance);
            let new_power = new_power.saturating_sub(distance);
            if old_power == new_power {
                continue;
            }
            let jit_pos = self.jit_segments.as_ref().and_then(|compiled| {
                compiled
                    .position
                    .get(update.index())
                    .copied()
                    .filter(|&pos| pos >= 0)
            });
            if !self.apply_input_change(update, side, old_power, new_power, jit_pos.is_some()) {
                continue;
            }
            if let Some(pos) = jit_pos {
                // Boundary notification into a segment: counts
                // and counters are already maintained above; the
                // compiled update decision runs natively.
                self.jit_eval_update(pos as usize);
                continue;
            }
            self.run_update(update, None);
        }
    }
}

impl JITBackend for DirectBackend {
    fn inspect(&mut self, pos: BlockPos) {
        let Some(node_id) = self.pos_map.get(&pos) else {
            debug!("could not find node at pos {}", pos);
            return;
        };

        debug!("Node {:?}: {:#?}", node_id, self.nodes[*node_id]);
    }

    fn reset<W: World>(&mut self, world: &mut W, io_only: bool) {
        self.scheduler.reset(world, &self.blocks);

        let nodes = std::mem::take(&mut self.nodes);

        for (i, node) in nodes.into_inner().iter().enumerate() {
            for (pos, block) in self.blocks.get(i).iter().copied() {
                if matches!(node.ty, NodeType::Comparator { .. }) {
                    let block_entity = BlockEntity::Comparator {
                        output_strength: node.output_power,
                    };
                    world.set_block_entity(pos, block_entity);
                }

                if io_only && !node.is_io {
                    world.set_block(pos, block);
                }
            }
        }

        self.forward_links.clear();
        self.pos_map.clear();
        self.noteblock_info.clear();
        self.lut_states = LutStates::default();
        self.counters = RuntimeCounters::default();
        self.activity.clear();
        self.changed_nodes.clear();
        self.profile_ticks = 0;
        self.tick_gen = 0;
        self.jit_segments = None;
        self.jit_pending = None;
        self.jit_phase = 0;
        self.jit_ticks = 0;
        self.jit_ctx = 0;
        self.jit_slot_array = None;
        self.jit_shadows.clear();
        self.scheduler.jit_slots = 0;
    }

    fn on_use_block(&mut self, pos: BlockPos) {
        let node_id = self.pos_map[&pos];
        let node = &self.nodes[node_id];
        match node.ty {
            NodeType::Button => {
                if node.powered {
                    return;
                }
                self.schedule_tick(node_id, 10, TickPriority::Normal);
                self.set_node(node_id, true, 15);
            }
            NodeType::Lever => {
                self.set_node(node_id, !node.powered, bool_to_ss(!node.powered));
            }
            _ => warn!("Tried to use a {:?} redpiler node", node.ty),
        }
    }

    fn set_pressure_plate(&mut self, pos: BlockPos, powered: bool) {
        let node_id = self.pos_map[&pos];
        let node = &self.nodes[node_id];
        match node.ty {
            NodeType::PressurePlate => {
                self.set_node(node_id, powered, bool_to_ss(powered));
            }
            _ => warn!("Tried to set pressure plate state for a {:?}", node.ty),
        }
    }

    fn tick(&mut self) {
        self.jit_poll();
        if self.profiling.enabled {
            if self.profiling.window_ticks > 0 && self.profile_ticks >= self.profiling.window_ticks
            {
                self.reset_counters();
            }
            self.profile_ticks += 1;
        }
        self.tick_gen = self.tick_gen.wrapping_add(1);
        let mut queues = self.scheduler.queues_this_tick();
        // The drained queue's Vec moved out of the scheduler;
        // its persistent slot must not keep the stale length,
        // or a later native append to that index (after the
        // position rotates around) would resurrect old entries.
        if self.scheduler.jit_slots != 0 {
            // Safety: jit_slots is the persistent slot array.
            unsafe {
                *(self.scheduler.jit_slots as *mut jit::QueueSlot).add(self.scheduler.pos) =
                    jit::QueueSlot::default();
            }
        }

        if let Some((func, max_delay, position)) = self.jit_segments.as_ref().map(|compiled| {
            (
                compiled.func,
                compiled.max_delay,
                compiled.position.as_ptr(),
            )
        }) {
            // Partition this tick's queue into per-priority
            // dirty lists (stable within a priority) so compiled
            // code scans it once in exact priority/schedule
            // order instead of once per priority.
            let queue_len = queues.0.len();
            self.jit_scratch.resize(queue_len, 0);
            let mut offsets = [0usize; TickScheduler::NUM_PRIORITIES];
            for entry in queues.0.iter() {
                offsets[(entry & 0b11) as usize] += 1;
            }
            let mut running = 0usize;
            for offset in offsets.iter_mut() {
                let count = *offset;
                *offset = running;
                running += count;
            }
            for entry in queues.0.iter() {
                let priority = (entry & 0b11) as usize;
                self.jit_scratch[offsets[priority]] = *entry;
                offsets[priority] += 1;
            }
            let mut ctx = self.jit_build_ctx(
                self.jit_scratch.as_ptr(),
                queue_len as u64,
                position,
                max_delay,
            );
            let previous = self.jit_ctx;
            self.jit_ctx = &mut ctx as *mut jit::JitCtx as usize;
            // Safety: ctx and the queue outlive the call and
            // point at this backend's live state; compiled code
            // was built for these node indices and layout.
            unsafe { func(&mut ctx, 0, 0) };
            self.jit_ctx = previous;
            self.jit_sync_dirty(&mut ctx);
            queues.0.clear();
        } else {
            // Partition into per-priority dirty lists (stable
            // within a priority) and scan once, instead of
            // scanning the packed queue once per priority. Only
            // for large queues: at real-CPU queue sizes (~14)
            // the partition bookkeeping costs more than the
            // extra scans; small queues use a stack partition.
            if queues.0.len() <= 128 {
                // Single-pass stack partition (stable within a
                // priority), then tick in priority order.
                let mut buckets: [std::mem::MaybeUninit<[u32; 128]>;
                    TickScheduler::NUM_PRIORITIES] =
                    [std::mem::MaybeUninit::uninit(); TickScheduler::NUM_PRIORITIES];
                let mut counts = [0usize; TickScheduler::NUM_PRIORITIES];
                for entry in queues.0.iter() {
                    let priority = (entry & 0b11) as usize;
                    // Safety: counts[priority] <= queue length <= 128.
                    unsafe {
                        buckets[priority].assume_init_mut()[counts[priority]] = *entry;
                    }
                    counts[priority] += 1;
                }
                queues.0.clear();
                for (priority_index, priority) in
                    TickScheduler::priorities().into_iter().enumerate()
                {
                    // Safety: first counts[priority_index] entries
                    // were initialized above.
                    let bucket = unsafe {
                        std::slice::from_raw_parts(
                            buckets[priority_index].as_ptr() as *const u32,
                            counts[priority_index],
                        )
                    };
                    for entry in bucket {
                        // Safety: entries are packed from a NodeId.
                        let node_id = unsafe { NodeId::from_index((entry >> 2) as usize) };
                        self.tick_node(node_id, priority);
                    }
                }
            } else {
                let queue_len = queues.0.len();
                let mut scratch = std::mem::take(&mut self.jit_scratch);
                if scratch.len() < queue_len {
                    scratch.resize(queue_len, 0);
                }
                let mut offsets = [0usize; TickScheduler::NUM_PRIORITIES];
                for entry in queues.0.iter() {
                    offsets[(entry & 0b11) as usize] += 1;
                }
                let mut starts = [0usize; TickScheduler::NUM_PRIORITIES];
                let mut running = 0usize;
                for (start, offset) in starts.iter_mut().zip(offsets.iter_mut()) {
                    *start = running;
                    let count = *offset;
                    *offset = running;
                    running += count;
                }
                for entry in queues.0.iter() {
                    let priority = (entry & 0b11) as usize;
                    scratch[offsets[priority]] = *entry;
                    offsets[priority] += 1;
                }
                queues.0.clear();
                for (priority_index, priority) in
                    TickScheduler::priorities().into_iter().enumerate()
                {
                    let end = if priority_index + 1 < TickScheduler::NUM_PRIORITIES {
                        starts[priority_index + 1]
                    } else {
                        queue_len
                    };
                    for index in starts[priority_index]..end {
                        let entry = scratch[index];
                        // Safety: entries are packed from a NodeId.
                        let node_id = unsafe { NodeId::from_index((entry >> 2) as usize) };
                        self.tick_node(node_id, priority);
                    }
                }
                self.jit_scratch = scratch;
            }
        }

        self.scheduler.end_tick(queues);
        // Refresh the drained queue's slot from the returned
        // (cleared) Vec so future native appends start at its
        // real length and capacity.
        if self.scheduler.jit_slots != 0 {
            let vec = &mut self.scheduler.queues_deque[self.scheduler.pos].0;
            // Safety: jit_slots is the persistent slot array.
            unsafe {
                *(self.scheduler.jit_slots as *mut jit::QueueSlot).add(self.scheduler.pos) =
                    jit::QueueSlot {
                        ptr: vec.as_mut_ptr(),
                        len: vec.len() as u64,
                        cap: vec.capacity() as u64,
                    };
            }
        }
    }

    fn flush<W: World>(&mut self, world: &mut W, io_only: bool) {
        // Native JIT code sets `changed` directly without going
        // through the changed list; collect those first. This
        // scan only happens while segments are installed.
        if self.jit_segments.is_some() {
            for (i, node) in self.nodes.inner().iter().enumerate() {
                if node.changed && !self.changed_nodes.contains(&(i as u32)) {
                    self.changed_nodes.push(i as u32);
                }
            }
        }
        let changed = std::mem::take(&mut self.changed_nodes);
        for i in changed {
            let i = i as usize;
            let node = &mut self.nodes.inner_mut()[i];
            if !node.changed {
                continue;
            }
            if io_only && !node.is_io {
                // Keep it dirty for a later full flush.
                self.changed_nodes.push(i as u32);
                continue;
            }
            node.changed = false;
            let (powered, output_power, locked) = (node.powered, node.output_power, node.locked);
            for (pos, block) in self.blocks.get_mut(i) {
                if let Some(p) = block_powered_mut(block) {
                    *p = powered;
                }
                if let Block::IronTrapdoor { open, .. } = block {
                    *open = powered;
                }
                if let Block::RedstoneWire(wire) = block {
                    wire.power = output_power;
                }
                if let Block::Repeater(repeater) = block {
                    repeater.locked = locked;
                }
                world.set_block(*pos, *block);
            }
        }
        for info in &mut self.noteblock_info {
            if mem::take(&mut info.pending) {
                for pos in info.positions.iter().copied() {
                    noteblock::play_note(world, pos, info.instrument, info.note);
                }
            }
        }
    }

    fn compile(
        &mut self,
        graph: CompileGraph,
        ticks: Vec<TickEntry>,
        options: &CompilerOptions,
        monitor: Arc<TaskMonitor>,
    ) {
        compile::compile(self, graph, ticks, options, monitor);
    }

    fn has_pending_ticks(&self) -> bool {
        self.scheduler.has_pending_ticks()
    }
}

/// Synchronize native queue slots with the scheduler `Vec`s
/// around a host callback: expose native appends to the `Vec`s
/// before interpreted code may schedule, then refresh slot
/// pointers/lengths/capacities afterwards.
fn jit_sync_slots_around<F: FnOnce(&mut DirectBackend)>(
    backend: &mut DirectBackend,
    ctx: *mut jit::JitCtx,
    f: F,
) {
    // Safety: ctx is the active context built by the host for
    // this native call; slots point at the host's slot array.
    // Only slots compiled code appended to (dirty mask) need
    // their lengths exposed to the scheduler Vecs before
    // interpreted code may schedule into them. Interpreted
    // scheduling keeps slots in sync itself (see
    // `TickScheduler::schedule_tick`), and native appends
    // during the callback set the mask again for the next sync.
    unsafe {
        let mut mask = (*ctx).dirty_mask;
        if mask != 0 {
            (*ctx).dirty_mask = 0;
            let slots = (*ctx).slots;
            while mask != 0 {
                let index = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let len = (*slots.add(index)).len as usize;
                backend.scheduler.queues_deque[index].0.set_len(len);
            }
        }
    }
    f(backend);
}

fn jit_backend<'a>(ctx: *mut jit::JitCtx) -> &'a mut DirectBackend {
    // Safety: ctx.host is the backend that built the context,
    // valid for the duration of the native call, and callbacks
    // run on the same thread as the caller.
    unsafe { &mut *((*ctx).host as *mut DirectBackend) }
}

/// Host callback: tick a non-segment node through the exact
/// interpreter path.
unsafe extern "C" fn jit_host_tick(ctx: *mut jit::JitCtx, node: u32, priority: u32) {
    let backend = jit_backend(ctx);
    backend.jit_host_ticks += 1;
    let priority = TickScheduler::priorities()[priority as usize & 0b11];
    jit_sync_slots_around(backend, ctx, |backend| {
        // Safety: queue entries are packed from a NodeId.
        let node_id = unsafe { NodeId::from_index(node as usize) };
        backend.tick_node(node_id, priority);
    });
}

/// Host callback: notify a non-segment target of a segment
/// node's output change. Mirrors the link handling in
/// `DirectBackend::set_node` (the notification counter was
/// already incremented by compiled code).
unsafe extern "C" fn jit_host_notify(
    ctx: *mut jit::JitCtx,
    _from: u32,
    to: u32,
    side: u32,
    distance: u32,
    old_power: u32,
    new_power: u32,
) {
    let backend = jit_backend(ctx);
    backend.jit_host_notifies += 1;
    jit_sync_slots_around(backend, ctx, |backend| {
        // Safety: link targets are backend node indices.
        let update = unsafe { NodeId::from_index(to as usize) };
        let (old_power, new_power) = (old_power as u8, new_power as u8);
        if matches!(
            backend.nodes[update].ty,
            NodeType::TypedLut { .. } | NodeType::Adder { .. }
        ) {
            if old_power == new_power {
                return;
            }
            backend.record_update(update);
            backend.run_update(update, Some((distance as u8, new_power)));
            return;
        }
        let old_decayed = old_power.saturating_sub(distance as u8);
        let new_decayed = new_power.saturating_sub(distance as u8);
        if old_decayed == new_decayed {
            return;
        }
        if backend.apply_input_change(update, side != 0, old_decayed, new_decayed, false) {
            backend.run_update(update, None);
        }
    });
}

/// Host callback: append a packed entry to a full queue slot
/// (absolute queue index). Pending/push counters were already
/// incremented by compiled code.
unsafe extern "C" fn jit_host_grow(ctx: *mut jit::JitCtx, index: u32, packed: u32) {
    let backend = jit_backend(ctx);
    backend.jit_grows += 1;
    let index = index as usize % TickScheduler::NUM_QUEUES;
    // Safety: ctx.slots is the host slot array for this call.
    let slots = unsafe { (*ctx).slots };
    let vec = &mut backend.scheduler.queues_deque[index].0;
    // Safety: expose native appends before pushing.
    unsafe { vec.set_len((*slots.add(index)).len as usize) };
    vec.push(packed);
    // Safety: refresh the slot after possible reallocation.
    unsafe {
        *slots.add(index) = jit::QueueSlot {
            ptr: vec.as_mut_ptr(),
            len: vec.len() as u64,
            cap: vec.capacity() as u64,
        };
    }
}

/// Set node for use in `update`. None of the nodes here have usable output power,
/// so this function does not set that.
fn set_node(node: &mut Node, powered: bool) {
    node.powered = powered;
    node.changed = true;
}

fn set_node_locked(node: &mut Node, locked: bool) {
    node.locked = locked;
    node.changed = true;
}

fn schedule_tick(
    scheduler: &mut TickScheduler,
    node_id: NodeId,
    node: &mut Node,
    delay: usize,
    priority: TickPriority,
) {
    node.pending_tick = true;
    scheduler.schedule_tick(node_id, delay, priority);
}

fn get_bool_input(node: &Node) -> bool {
    // During compilation its ensured all signal strength buckets add up to 65535
    // So if and only if the zero bucket contains 65535 is the input zero
    node.default_inputs.ss_counts[0] != u16::MAX
}

fn get_bool_side(node: &Node) -> bool {
    node.side_inputs.ss_counts[0] != u16::MAX
}

fn last_index_positive(array: &[u16; 16]) -> u32 {
    array.iter().rposition(|count| *count > 0).unwrap_or(0) as u32
}

fn get_all_input(node: &Node) -> (u8, u8) {
    let input_power = last_index_positive(&node.default_inputs.ss_counts) as u8;

    let side_input_power = last_index_positive(&node.side_inputs.ss_counts) as u8;

    (input_power, side_input_power)
}

// This function is optimized for input values from 0 to 15 and does not work correctly outside that
// range
fn calculate_comparator_output(mode: ComparatorMode, input_strength: u8, power_on_sides: u8) -> u8 {
    let difference = input_strength.wrapping_sub(power_on_sides);
    if difference <= 15 {
        match mode {
            ComparatorMode::Compare => input_strength,
            ComparatorMode::Subtract => difference,
        }
    } else {
        0
    }
}

impl fmt::Display for DirectBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "digraph {{")?;
        for (id, node) in self.nodes.inner().iter().enumerate() {
            if matches!(node.ty, NodeType::Wire) {
                continue;
            }
            let label = match node.ty {
                NodeType::Repeater { delay, .. } => format!("Repeater({})", delay),
                NodeType::Torch => "Torch".to_string(),
                NodeType::Comparator { mode, .. } => format!(
                    "Comparator({})",
                    match mode {
                        ComparatorMode::Compare => "Cmp",
                        ComparatorMode::Subtract => "Sub",
                    }
                ),
                NodeType::Lamp => "Lamp".to_string(),
                NodeType::Button => "Button".to_string(),
                NodeType::Lever => "Lever".to_string(),
                NodeType::PressurePlate => "PressurePlate".to_string(),
                NodeType::Trapdoor => "Trapdoor".to_string(),
                NodeType::Wire => "Wire".to_string(),
                NodeType::Constant => format!("Constant({})", node.output_power),
                NodeType::NoteBlock { .. } => "NoteBlock".to_string(),
                NodeType::AnalogLut1 { lut_id } => format!("AnalogLut1({})", lut_id),
                NodeType::AnalogLut2 { lut_id } => format!("AnalogLut2({})", lut_id),
                NodeType::LoopMemory { loop_id } => format!("LoopMemory({})", loop_id),
                NodeType::TypedLut { lut_id } => format!("TypedLut({})", lut_id),
                NodeType::Adder { adder_id } => format!("Adder({})", adder_id),
            };
            let pos = if !self.blocks.get(id).is_empty() {
                let mut string = String::new();
                for (idx, (pos, _)) in self.blocks.get(id).iter().enumerate() {
                    if idx != 0 {
                        write!(&mut string, "; ")?;
                    }
                    write!(&mut string, "{}, {}, {}", pos.x, pos.y, pos.z)?;
                }
                string
            } else {
                "No Pos".to_string()
            };
            if self.profiling.enabled {
                let events = self.node_events(id);
                let (color, penwidth) = match self.classify(events) {
                    Heat::Hot => (", color=\"red\"", ", penwidth=3"),
                    Heat::Cold => (", color=\"lightblue\"", ""),
                    Heat::Neither => ("", ""),
                };
                writeln!(
                    f,
                    "    n{} [ label = \"{}\\n({})\\nevents={} rate={:.2}/tick\"{}{} ];",
                    id,
                    label,
                    pos,
                    events,
                    events as f64 / self.profile_ticks.max(1) as f64,
                    color,
                    penwidth
                )?;
            } else {
                writeln!(f, "    n{} [ label = \"{}\\n({})\" ];", id, label, pos)?;
            }
            for link in self.forward_links.get(&node.fwd_link_range) {
                let out_index = link.node().index();
                let distance = link.ss();
                let color = if link.side() { ",color=\"blue\"" } else { "" };
                writeln!(
                    f,
                    "    n{} -> n{} [ label = \"{}\"{} ];",
                    id, out_index, distance, color
                )?;
            }
        }
        writeln!(f, "}}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile_graph::{
        Annotations, CompileGraph, CompileLink, CompileNode, LoopWriteMode, NodeState,
        NodeType as CompileNodeType,
    };

    fn compile_node(ty: CompileNodeType, state: NodeState) -> CompileNode {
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

    /// Build source -> AnalogLut1 -> lamp, where the LUT abstracts the
    /// repeater layer with the given (input weight, output weight)
    /// contributions. Returns (backend, source, lut, lamp).
    fn lut_backend(contributions: &[(u8, u8)]) -> (DirectBackend, NodeId, NodeId, NodeId) {
        lut_backend_relaxed(contributions, false)
    }

    fn lut_backend_relaxed(
        contributions: &[(u8, u8)],
        relaxed: bool,
    ) -> (DirectBackend, NodeId, NodeId, NodeId) {
        let mut per_threshold = [0u8; 15];
        for (a, b) in contributions {
            let contribution = &mut per_threshold[*a as usize];
            *contribution = (*contribution).max(15 - b);
        }
        let table: [u8; 16] =
            core::array::from_fn(|x| per_threshold.iter().take(x).copied().max().unwrap_or(0));
        let mut graph = CompileGraph::default();
        let source = graph.add_node(compile_node(
            CompileNodeType::Comparator {
                mode: ComparatorMode::Compare,
                far_input: None,
                facing_diode: false,
            },
            NodeState::comparator(false, 0),
        ));
        let lut = graph.add_node(compile_node(
            CompileNodeType::AnalogLut1 {
                table,
                stages: vec![crate::compile_graph::Lut1Stage {
                    base: 0,
                    contributions: per_threshold,
                    decay: 0,
                }],
                delay: 1,
                sampled: false,
            },
            NodeState::comparator(false, 0),
        ));
        let lamp = graph.add_node(compile_node(
            CompileNodeType::Lamp,
            NodeState::simple(false),
        ));
        graph.add_edge(source, lut, CompileLink::default(0));
        graph.add_edge(lut, lamp, CompileLink::default(0));

        let mut backend = DirectBackend::default();
        compile::compile(
            &mut backend,
            graph,
            Vec::new(),
            &CompilerOptions {
                relaxed,
                ..Default::default()
            },
            Arc::new(TaskMonitor::default()),
        );
        let ids = (
            backend.nodes.get(0),
            backend.nodes.get(1),
            backend.nodes.get(2),
        );
        (backend, ids.0, ids.1, ids.2)
    }

    fn identity_contributions() -> Vec<(u8, u8)> {
        (0..15u8).map(|d| (d, 14 - d)).collect()
    }

    #[test]
    fn analog_lut1_ticks_with_exact_output_strength() {
        let (mut backend, source_id, lut_id, lamp_id) = lut_backend(&identity_contributions());

        // Source rises to 9; the LUT must follow one tick later with the
        // exact strength, lighting the lamp.
        backend.set_node(source_id, true, 9);
        assert_eq!(backend.nodes[lut_id].output_power, 0);
        backend.tick();
        assert_eq!(backend.nodes[lut_id].output_power, 9);
        assert!(backend.nodes[lamp_id].powered);

        // And back down.
        backend.set_node(source_id, false, 0);
        backend.tick();
        assert_eq!(backend.nodes[lut_id].output_power, 0);
    }

    #[test]
    fn analog_lut1_extends_short_pulses() {
        let (mut backend, source_id, lut_id, _) = lut_backend(&identity_contributions());

        // A pulse that disappears before the tick is extended to a full
        // tick at the pulsed strength, like a repeater layer would.
        backend.set_node(source_id, true, 9);
        backend.set_node(source_id, false, 0);
        backend.tick();
        assert_eq!(backend.nodes[lut_id].output_power, 9);
        backend.tick();
        assert_eq!(backend.nodes[lut_id].output_power, 0);
    }

    #[test]
    fn relaxed_lut_matches_exact_at_tick_boundaries_for_stable_inputs() {
        // Clock-driven: one input change per interval, held through
        // the tick. Relaxed (sampled) and exact (virtual repeater)
        // outputs must agree after every tick.
        let (mut exact, exact_source, exact_lut, _) =
            lut_backend_relaxed(&identity_contributions(), false);
        let (mut relaxed, relaxed_source, relaxed_lut, _) =
            lut_backend_relaxed(&identity_contributions(), true);
        let mut seed = 0x1234_5678u32;
        for _ in 0..1_000 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let value = ((seed >> 16) % 16) as u8;
            exact.set_node(exact_source, value > 0, value);
            relaxed.set_node(relaxed_source, value > 0, value);
            exact.tick();
            relaxed.tick();
            assert_eq!(
                exact.nodes[exact_lut].output_power,
                relaxed.nodes[relaxed_lut].output_power
            );
        }
    }

    #[test]
    fn relaxed_lut_does_not_extend_short_pulses() {
        // The documented divergence: a pulse that vanishes before
        // the sampling tick is extended by exact semantics and
        // missed by relaxed semantics.
        let (mut exact, exact_source, exact_lut, _) =
            lut_backend_relaxed(&identity_contributions(), false);
        let (mut relaxed, relaxed_source, relaxed_lut, _) =
            lut_backend_relaxed(&identity_contributions(), true);
        for (backend, source) in [(&mut exact, exact_source), (&mut relaxed, relaxed_source)] {
            backend.set_node(source, true, 9);
            backend.set_node(source, false, 0);
            backend.tick();
        }
        assert_eq!(exact.nodes[exact_lut].output_power, 9);
        assert_eq!(relaxed.nodes[relaxed_lut].output_power, 0);
    }

    #[test]
    fn analog_lut1_swallows_short_notches_and_tracks_stepwise_rises() {
        let (mut backend, source_id, lut_id, _) = lut_backend(&identity_contributions());

        // Stepwise rise within one tick interval: each threshold notices
        // its own crossing, so the output reaches 15 in one tick rather
        // than latching the first step.
        backend.set_node(source_id, true, 5);
        backend.set_node(source_id, true, 15);
        backend.tick();
        assert_eq!(backend.nodes[lut_id].output_power, 15);

        // A notch that recovers before the tick is swallowed.
        backend.set_node(source_id, false, 0);
        backend.set_node(source_id, true, 15);
        backend.tick();
        assert_eq!(backend.nodes[lut_id].output_power, 15);
    }

    #[test]
    fn analog_lut1_matches_repeater_layer_over_random_sequences() {
        // Includes dominated contributions (threshold 9 -> 2 and
        // threshold 12 -> 3, under the record threshold 1 -> 11), which
        // only show up during transients.
        let contributions: Vec<(u8, u8)> = vec![(9, 13), (12, 12), (1, 4), (1, 7), (5, 9)];
        let (mut backend, source_id, lut_id, _) = lut_backend(&contributions);

        // Direct simulation of the original repeater layer. Updates are
        // applied between ticks, several per tick interval.
        struct Repeater {
            input_weight: u8,
            contribution: u8,
            powered: bool,
            pending: bool,
        }
        let mut layer: Vec<Repeater> = contributions
            .iter()
            .map(|(a, b)| Repeater {
                input_weight: *a,
                contribution: 15 - b,
                powered: false,
                pending: false,
            })
            .collect();
        let layer_output = |layer: &[Repeater]| {
            layer
                .iter()
                .filter(|r| r.powered)
                .map(|r| r.contribution)
                .max()
                .unwrap_or(0)
        };

        let mut seed = 0x9e37_79b9u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 16
        };
        let mut x = 0u8;
        for _ in 0..10_000 {
            for _ in 0..(next() % 4) {
                x = (next() % 16) as u8;
                backend.set_node(source_id, x > 0, x);
                for repeater in &mut layer {
                    if !repeater.pending && (x > repeater.input_weight) != repeater.powered {
                        repeater.pending = true;
                    }
                }
                assert_eq!(backend.nodes[lut_id].output_power, layer_output(&layer));
            }
            backend.tick();
            for repeater in &mut layer {
                if repeater.pending {
                    repeater.pending = false;
                    if repeater.powered {
                        if x <= repeater.input_weight {
                            repeater.powered = false;
                        }
                    } else {
                        repeater.powered = true;
                        if x <= repeater.input_weight {
                            // Pulse extension: tick again next tick.
                            repeater.pending = true;
                        }
                    }
                }
            }
            assert_eq!(backend.nodes[lut_id].output_power, layer_output(&layer));
        }
    }

    #[test]
    fn lut_state_defers_thresholds_noticed_during_a_tick() {
        // Identity contributions: threshold a contributes a + 1.
        let contributions: [u8; 15] = core::array::from_fn(|a| a as u8 + 1);
        let table: [u8; 16] = core::array::from_fn(|x| x as u8);
        let stage = crate::compile_graph::Lut1Stage {
            base: 0,
            contributions,
            decay: 0,
        };
        let mut state = LutState::new(table, &[stage], 1, false, false, 0, table[0]);

        // Between ticks (generation 0), a rise to 5 schedules generation 1.
        assert!(!state.update(5, 0).is_empty());
        // During generation 1, before the entry fires, a further rise to
        // 15 is noticed: thresholds above 5 are due at generation 2, not
        // at the entry firing now.
        assert_eq!(&*state.update(15, 1), &[(1, TickPriority::High)]);
        let (output, schedule) = state.tick(15, 1, TickPriority::High).unwrap();
        assert_eq!(output, 5);
        assert!(schedule.is_empty());
        let (output, schedule) = state.tick(15, 2, TickPriority::High).unwrap();
        assert_eq!(output, 15);
        assert!(schedule.is_empty());
    }
    #[test]
    fn analog_lut2_formula_adds_with_pulse_extension() {
        use crate::analog_formula::AnalogFormula;
        let mut graph = CompileGraph::default();
        let source_a = graph.add_node(compile_node(
            CompileNodeType::Comparator {
                mode: ComparatorMode::Compare,
                far_input: None,
                facing_diode: false,
            },
            NodeState::comparator(false, 0),
        ));
        let source_b = graph.add_node(compile_node(
            CompileNodeType::Comparator {
                mode: ComparatorMode::Compare,
                far_input: None,
                facing_diode: false,
            },
            NodeState::comparator(false, 0),
        ));
        let lut = graph.add_node(compile_node(
            CompileNodeType::analog_lut2_formula(AnalogFormula::AddCap),
            NodeState::comparator(false, 0),
        ));
        graph.add_edge(source_a, lut, CompileLink::default(0));
        graph.add_edge(source_b, lut, CompileLink::side(0));

        let mut backend = DirectBackend::default();
        compile::compile(
            &mut backend,
            graph,
            Vec::new(),
            &CompilerOptions::default(),
            Arc::new(TaskMonitor::default()),
        );
        let a_id = backend.nodes.get(0);
        let b_id = backend.nodes.get(1);
        let lut_id = backend.nodes.get(2);

        // a + b, capped at 15, one tick later.
        backend.set_node(a_id, true, 9);
        backend.set_node(b_id, true, 5);
        backend.tick();
        assert_eq!(backend.nodes[lut_id].output_power, 14);

        // A short pulse on a is extended per level: a briefly rises to
        // 15 and falls back to 9 before the tick, so the sum saturates
        // for one tick and then returns to 14.
        backend.set_node(a_id, true, 15);
        backend.set_node(a_id, true, 9);
        backend.tick();
        assert_eq!(backend.nodes[lut_id].output_power, 15);
        backend.tick();
        assert_eq!(backend.nodes[lut_id].output_power, 14);
    }
    #[test]
    fn lut_batches_keep_notice_order_against_facing_diode() {
        // Layer A (threshold 5 -> 8) and B (threshold 10 -> 15)
        // folded into one LUT feeding a facing-diode comparator C
        // (High priority); source S also feeds C. Stepwise rise
        // x: 0->7 (A noticed), S: 0->3 (C noticed), x: 7->15
        // (B noticed). C must sample the intermediate 8, as it
        // would between the two repeater ticks; merging A+B into
        // one entry made C sample 15.
        let mut contributions = [0u8; 15];
        contributions[5] = 8;
        contributions[10] = 15;
        let table: [u8; 16] =
            core::array::from_fn(|x| contributions.iter().take(x).copied().max().unwrap_or(0));
        let mut graph = CompileGraph::default();
        let source = graph.add_node(compile_node(
            CompileNodeType::Comparator {
                mode: ComparatorMode::Compare,
                far_input: None,
                facing_diode: false,
            },
            NodeState::comparator(false, 0),
        ));
        let other = graph.add_node(compile_node(
            CompileNodeType::Comparator {
                mode: ComparatorMode::Compare,
                far_input: None,
                facing_diode: false,
            },
            NodeState::comparator(false, 0),
        ));
        let lut = graph.add_node(compile_node(
            CompileNodeType::AnalogLut1 {
                table,
                stages: vec![crate::compile_graph::Lut1Stage {
                    base: 0,
                    contributions,
                    decay: 0,
                }],
                delay: 1,
                sampled: false,
            },
            NodeState::comparator(false, 0),
        ));
        let sink = graph.add_node(compile_node(
            CompileNodeType::Comparator {
                mode: ComparatorMode::Compare,
                far_input: None,
                facing_diode: true,
            },
            NodeState::comparator(false, 0),
        ));
        graph.add_edge(source, lut, CompileLink::default(0));
        graph.add_edge(lut, sink, CompileLink::default(0));
        graph.add_edge(other, sink, CompileLink::default(0));
        let mut backend = DirectBackend::default();
        compile::compile(
            &mut backend,
            graph,
            Vec::new(),
            &CompilerOptions::default(),
            Arc::new(TaskMonitor::default()),
        );
        let source_id = backend.nodes.get(0);
        let other_id = backend.nodes.get(1);
        let lut_id = backend.nodes.get(2);
        let sink_id = backend.nodes.get(3);
        backend.set_node(source_id, true, 7);
        backend.set_node(other_id, true, 3);
        backend.set_node(source_id, true, 15);
        backend.tick();
        assert_eq!(backend.nodes[lut_id].output_power, 15);
        assert_eq!(backend.nodes[sink_id].output_power, 8);
        backend.tick();
        assert_eq!(backend.nodes[sink_id].output_power, 15);
    }

    #[test]
    fn lut_initial_state_mismatch_self_repairs() {
        // Identity LUT, source already 9, declared output 0: the
        // correction tick repairs it next generation even though
        // the input never changes.
        let identity: [u8; 16] = core::array::from_fn(|x| x as u8);
        let stage = crate::compile_graph::Lut1Stage {
            base: 0,
            contributions: core::array::from_fn(|a| a as u8 + 1),
            decay: 0,
        };
        let mut graph = CompileGraph::default();
        let source = graph.add_node(compile_node(
            CompileNodeType::Comparator {
                mode: ComparatorMode::Compare,
                far_input: None,
                facing_diode: false,
            },
            NodeState::comparator(true, 9),
        ));
        let lut = graph.add_node(compile_node(
            CompileNodeType::AnalogLut1 {
                table: identity,
                stages: vec![stage],
                delay: 1,
                sampled: false,
            },
            NodeState::comparator(false, 0),
        ));
        graph.add_edge(source, lut, CompileLink::default(0));
        let mut backend = DirectBackend::default();
        compile::compile(
            &mut backend,
            graph,
            Vec::new(),
            &CompilerOptions::default(),
            Arc::new(TaskMonitor::default()),
        );
        let lut_id = backend.nodes.get(1);
        assert_eq!(backend.nodes[lut_id].output_power, 0);
        backend.tick();
        assert_eq!(backend.nodes[lut_id].output_power, 9);
    }

    #[test]
    fn non_monotonic_analog_lut1_is_sampled_and_exact() {
        // table[1] = 15, table[2] = 0 cannot be a repeater layer;
        // the constructor must not produce stages that disagree
        // with the table.
        let mut table = [0u8; 16];
        table[1] = 15;
        let ty = CompileNodeType::analog_lut1(table);
        assert!(ty.lut_invariant_ok());
        assert!(matches!(
            ty,
            CompileNodeType::AnalogLut1 { sampled: true, .. }
        ));
    }

    #[test]
    fn loop_memory_rotates_lazily() {
        let mut graph = CompileGraph::default();
        let loop_node = graph.add_node(compile_node(
            CompileNodeType::LoopMemory {
                slots: vec![15, 0, 0, 15].into_boxed_slice(),
                offset: 0,
                group: 0,
                write_offset: None,
                transform: core::array::from_fn(|x| x as u8),
                write_mode: Default::default(),
                write_pulse_extends: false,
                read_normal_priority: false,
                invert_period: 0,
            },
            NodeState::comparator(true, 15),
        ));
        let lamp = graph.add_node(compile_node(CompileNodeType::Lamp, NodeState::simple(true)));
        graph.add_edge(loop_node, lamp, CompileLink::default(0));

        let mut backend = DirectBackend::default();
        compile::compile(
            &mut backend,
            graph,
            Vec::new(),
            &CompilerOptions::default(),
            Arc::new(TaskMonitor::default()),
        );
        let loop_id = backend.nodes.get(0);
        // Pattern at offset 0 over generations: 1,1,0,0,1,1,0,0,...
        // (slots[(0 - gen) mod 4]).
        let expected = [15, 15, 0, 0, 15, 15, 0, 0, 15];
        assert_eq!(backend.nodes[loop_id].output_power, expected[0]);
        for want in &expected[1..] {
            backend.tick();
            assert_eq!(backend.nodes[loop_id].output_power, *want);
        }
    }

    #[test]
    fn analog_lut1_delay2_stage_pipeline_extends_pulse_once() {
        // Two identity stages in one node: a 1-tick pulse emerges
        // 2 ticks later with length 1 (not extended to length 2).
        let mut graph = CompileGraph::default();
        let source = graph.add_node(compile_node(
            CompileNodeType::Comparator {
                mode: ComparatorMode::Compare,
                far_input: None,
                facing_diode: false,
            },
            NodeState::comparator(false, 0),
        ));
        let identity: [u8; 16] = core::array::from_fn(|x| x as u8);
        let stage = crate::compile_graph::Lut1Stage {
            base: 0,
            contributions: core::array::from_fn(|a| a as u8 + 1),
            decay: 0,
        };
        let lut = graph.add_node(compile_node(
            CompileNodeType::AnalogLut1 {
                table: identity,
                stages: vec![stage.clone(), stage],
                delay: 2,
                sampled: false,
            },
            NodeState::comparator(false, 0),
        ));
        graph.add_edge(source, lut, CompileLink::default(0));
        let mut backend = DirectBackend::default();
        compile::compile(
            &mut backend,
            graph,
            Vec::new(),
            &CompilerOptions::default(),
            Arc::new(TaskMonitor::default()),
        );
        let source_id = backend.nodes.get(0);
        let lut_id = backend.nodes.get(1);
        backend.set_node(source_id, true, 9);
        backend.set_node(source_id, false, 0);
        backend.tick();
        assert_eq!(backend.nodes[lut_id].output_power, 0);
        backend.tick();
        assert_eq!(backend.nodes[lut_id].output_power, 9);
        backend.tick();
        assert_eq!(backend.nodes[lut_id].output_power, 0);
    }

    #[test]
    fn lut_definitions_are_interned_and_instances_stay_independent() {
        use crate::compile_graph::{Lut1Stage, Lut2Stage, TypedInput};

        let mut states = LutStates::default();

        // Three identical staged AnalogLut1 (identity layer), one
        // with a different table, one sampled with the same table,
        // and one relaxed staged (effective semantics = sampled
        // delay 1, so it shares with the sampled one).
        let identity_stage = Lut1Stage {
            base: 0,
            contributions: core::array::from_fn(|a| a as u8 + 1),
            decay: 0,
        };
        let identity_table: [u8; 16] = core::array::from_fn(|x| x as u8);
        for _ in 0..3 {
            states.push_lut1(
                identity_table,
                std::slice::from_ref(&identity_stage),
                1,
                false,
                false,
                0,
                0,
            );
        }
        let mut other_table = identity_table;
        other_table[15] = 14;
        states.push_lut1(
            other_table,
            std::slice::from_ref(&identity_stage),
            1,
            false,
            false,
            0,
            0,
        );
        states.push_lut1(identity_table, &[], 1, true, false, 0, 0);
        states.push_lut1(
            identity_table,
            std::slice::from_ref(&identity_stage),
            1,
            false,
            true,
            0,
            0,
        );
        assert!(states.lut1[0].shares_def_with(&states.lut1[1]));
        assert!(states.lut1[0].shares_def_with(&states.lut1[2]));
        assert!(!states.lut1[0].shares_def_with(&states.lut1[3]));
        assert!(!states.lut1[0].shares_def_with(&states.lut1[4]));
        assert!(states.lut1[4].shares_def_with(&states.lut1[5]));

        // Instances sharing a definition keep independent state:
        // driving one to 9 leaves the other at 0.
        let (first, rest) = states.lut1.split_at_mut(1);
        first[0].update(9, 0);
        let (output, _) = first[0].tick(9, 1, TickPriority::High).unwrap();
        assert_eq!(output, 9);
        assert_eq!(rest[0].output(), 0);
        rest[0].update(3, 0);
        let (output, _) = rest[0].tick(3, 1, TickPriority::High).unwrap();
        assert_eq!(output, 3);
        assert_eq!(first[0].output(), 9);

        // AnalogLut2: identical contribution stages share, a
        // different stage does not.
        let mut contributions = [0u8; 15];
        contributions[10] = 15;
        let mut table = [0u8; 256];
        for a in 0..16 {
            for b in 0..16 {
                table[a * 16 + b] = if a > 10 || b > 10 { 15 } else { 0 };
            }
        }
        let stage = Lut2Stage::Contributions {
            base: 0,
            contributions_a: contributions,
            contributions_b: contributions,
        };
        for _ in 0..2 {
            states.push_lut2(
                &table,
                std::slice::from_ref(&stage),
                1,
                false,
                false,
                0,
                0,
                0,
            );
        }
        let mut other_contributions = contributions;
        other_contributions[10] = 14;
        let other_stage = Lut2Stage::Contributions {
            base: 0,
            contributions_a: other_contributions,
            contributions_b: contributions,
        };
        states.push_lut2(&table, &[other_stage], 1, false, false, 0, 0, 0);
        assert!(states.lut2[0].shares_def_with(&states.lut2[1]));
        assert!(!states.lut2[0].shares_def_with(&states.lut2[2]));

        // TypedLut: same table/partitions/delay share, a different
        // delay does not; group state is per-instance.
        let xor_table: Box<[u8]> = Box::new([0, 15, 15, 0]);
        let bool_inputs: Box<[TypedInput]> = Box::new([TypedInput::bool(), TypedInput::bool()]);
        for i in 0..2 {
            states.push_typed_lut(
                xor_table.clone(),
                bool_inputs.clone(),
                1,
                0,
                Some(&[0, 0]),
                0,
                i,
            );
        }
        states.push_typed_lut(xor_table, bool_inputs, 2, 0, Some(&[0, 0]), 0, 2);
        assert!(states.typed_lut_groups[0].shares_def_with(&states.typed_lut_groups[1]));
        assert!(!states.typed_lut_groups[0].shares_def_with(&states.typed_lut_groups[2]));
        states.typed_lut_groups[0].update(0, 15, 0);
        let (output, _) = states.typed_lut_groups[0].tick_pos(0, 1);
        assert_eq!(output, 15);
        assert_eq!(states.typed_lut_groups[1].function_output(0), 0);

        let stats = states.def_stats();
        assert_eq!(stats.lut1_instances, 6);
        assert_eq!(stats.lut1_unique, 3);
        assert_eq!(stats.lut2_instances, 3);
        assert_eq!(stats.lut2_unique, 2);
        assert_eq!(stats.typed_instances, 3);
        assert_eq!(stats.typed_unique, 2);
        assert!(stats.shared_bytes < stats.unshared_bytes);
    }

    #[test]
    fn analog_lut2_depower_fires_before_power_same_tick() {
        // Two merged layers: a threshold 10 -> 15, b threshold 10 -> 15.
        // a falls and b rises in one interval: the depowering tick
        // (Higher) fires before the powering tick (High), exposing the
        // intermediate output 0, as the original layers would.
        let mut contributions = [0u8; 15];
        contributions[10] = 15;
        let mut table = Box::new([0u8; 256]);
        for a in 0..16 {
            for b in 0..16 {
                table[a * 16 + b] = if a > 10 || b > 10 { 15 } else { 0 };
            }
        }
        let stage = crate::compile_graph::Lut2Stage::Contributions {
            base: 0,
            contributions_a: contributions,
            contributions_b: contributions,
        };
        let mut state = Lut2State::new(&table, &[stage], 1, false, false, 15, 0, table[15 * 16]);
        assert_eq!(state.output(), 15);
        let schedules = state.update(0, 15, 0);
        assert!(schedules.contains(&(1, TickPriority::Higher)));
        assert!(schedules.contains(&(1, TickPriority::High)));
        let (output, _) = state.tick(0, 15, 1, TickPriority::Higher).unwrap();
        assert_eq!(output, 0);
        let (output, _) = state.tick(0, 15, 1, TickPriority::High).unwrap();
        assert_eq!(output, 15);
    }

    #[test]
    fn sampled_lut2_does_not_extend_pulses_and_delays() {
        // Sampled add_cap with delay 2 (comparator cone semantics):
        // a pulse that vanishes before the sampling tick is lost.
        use crate::analog_formula::AnalogFormula;
        let mut graph = CompileGraph::default();
        let source_a = graph.add_node(compile_node(
            CompileNodeType::Comparator {
                mode: ComparatorMode::Compare,
                far_input: None,
                facing_diode: false,
            },
            NodeState::comparator(false, 0),
        ));
        let source_b = graph.add_node(compile_node(
            CompileNodeType::Comparator {
                mode: ComparatorMode::Compare,
                far_input: None,
                facing_diode: false,
            },
            NodeState::comparator(false, 0),
        ));
        let lut = graph.add_node(compile_node(
            CompileNodeType::AnalogLut2 {
                table: AnalogFormula::AddCap.table(),
                stages: Vec::new(),
                delay: 2,
                sampled: true,
            },
            NodeState::comparator(false, 0),
        ));
        graph.add_edge(source_a, lut, CompileLink::default(0));
        graph.add_edge(source_b, lut, CompileLink::side(0));
        let mut backend = DirectBackend::default();
        compile::compile(
            &mut backend,
            graph,
            Vec::new(),
            &CompilerOptions::default(),
            Arc::new(TaskMonitor::default()),
        );
        let a_id = backend.nodes.get(0);
        let b_id = backend.nodes.get(1);
        let lut_id = backend.nodes.get(2);

        // Pulse on a that vanishes before the tick: sampled as 0.
        backend.set_node(a_id, true, 15);
        backend.set_node(a_id, false, 0);
        backend.tick();
        backend.tick();
        assert_eq!(backend.nodes[lut_id].output_power, 0);

        // Steady a=9, b=5: sampled next tick, delivered one tick
        // after that (delay 2 from the change).
        backend.set_node(a_id, true, 9);
        backend.set_node(b_id, true, 5);
        backend.tick();
        assert_eq!(backend.nodes[lut_id].output_power, 0);
        backend.tick();
        assert_eq!(backend.nodes[lut_id].output_power, 14);
    }

    #[test]
    fn loop_memory_write_port_writes_tape() {
        // Empty 4-slot ring, read port and write port at offset 0,
        // lever feeding the write port.
        let mut graph = CompileGraph::default();
        let lever = graph.add_node(compile_node(
            CompileNodeType::Lever,
            NodeState::simple(false),
        ));
        let identity: [u8; 16] = core::array::from_fn(|x| x as u8);
        let _read = graph.add_node(compile_node(
            CompileNodeType::LoopMemory {
                slots: vec![0, 0, 0, 0].into_boxed_slice(),
                offset: 0,
                group: 7,
                write_offset: None,
                transform: identity,
                write_mode: Default::default(),
                write_pulse_extends: false,
                read_normal_priority: false,
                invert_period: 0,
            },
            NodeState::comparator(false, 0),
        ));
        let write = graph.add_node(compile_node(
            CompileNodeType::LoopMemory {
                slots: vec![0, 0, 0, 0].into_boxed_slice(),
                offset: 0,
                group: 7,
                write_offset: Some(0),
                transform: identity,
                write_mode: Default::default(),
                write_pulse_extends: false,
                read_normal_priority: false,
                invert_period: 0,
            },
            NodeState::comparator(false, 0),
        ));
        graph.add_edge(lever, write, CompileLink::default(0));
        let mut backend = DirectBackend::default();
        compile::compile(
            &mut backend,
            graph,
            Vec::new(),
            &CompilerOptions::default(),
            Arc::new(TaskMonitor::default()),
        );
        let lever_id = backend.nodes.get(0);
        let read_id = backend.nodes.get(1);
        assert_eq!(backend.nodes[read_id].output_power, 0);
        // Lever on: the ring repeater at offset 0 powers next tick,
        // so the read port sees the written cell then (not a tick
        // later).
        backend.set_node(lever_id, true, 15);
        backend.tick();
        assert_eq!(backend.nodes[read_id].output_power, 15);
        backend.set_node(lever_id, false, 0);
        // The written cell rotates away and comes back after a period.
        backend.tick();
        assert_eq!(backend.nodes[read_id].output_power, 0);
        backend.tick();
        backend.tick();
        backend.tick();
        assert_eq!(backend.nodes[read_id].output_power, 15);
        // Run-length view of the tape at this generation.
        let group = &backend.lut_states.loop_groups[0];
        assert_eq!(group.runs_at(backend.tick_gen), vec![(15, 1), (0, 3)]);
    }

    #[test]
    fn loop_memory_comparator_transform_decays_each_lap() {
        // Slots [15,0,0,0], transform h(x) = max(x-1, 0): the 15
        // returns to offset 0 after one lap as 11.
        let mut graph = CompileGraph::default();
        let _read = graph.add_node(compile_node(
            CompileNodeType::LoopMemory {
                slots: vec![15, 0, 0, 0].into_boxed_slice(),
                offset: 0,
                group: 3,
                write_offset: None,
                transform: core::array::from_fn(|x| (x as u8).saturating_sub(1)),
                write_mode: Default::default(),
                write_pulse_extends: false,
                read_normal_priority: false,
                invert_period: 0,
            },
            NodeState::comparator(true, 15),
        ));
        let mut backend = DirectBackend::default();
        compile::compile(
            &mut backend,
            graph,
            Vec::new(),
            &CompilerOptions::default(),
            Arc::new(TaskMonitor::default()),
        );
        let read_id = backend.nodes.get(0);
        assert_eq!(backend.nodes[read_id].output_power, 15);
        for _ in 0..3 {
            backend.tick();
            assert_eq!(backend.nodes[read_id].output_power, 0);
        }
        backend.tick();
        assert_eq!(backend.nodes[read_id].output_power, 11);
    }

    #[test]
    fn loop_memory_write_modes_and_conflict_priority() {
        // Read port plus Clear/Set/Analog write ports, all at
        // offset 0 of an all-15 tape. Same-tick conflicts resolve
        // Clear > Set > Analog regardless of update order.
        let mut graph = CompileGraph::default();
        let identity: [u8; 16] = core::array::from_fn(|x| x as u8);
        let port = |write_offset: Option<u16>, write_mode: LoopWriteMode| {
            compile_node(
                CompileNodeType::LoopMemory {
                    slots: vec![15, 15, 15, 15].into_boxed_slice(),
                    offset: 0,
                    group: 9,
                    write_offset,
                    transform: identity,
                    write_mode,
                    write_pulse_extends: false,
                    read_normal_priority: false,
                    invert_period: 0,
                },
                NodeState::comparator(true, 15),
            )
        };
        let _read = graph.add_node(port(None, LoopWriteMode::Or));
        let mut sources = Vec::new();
        for mode in [
            LoopWriteMode::Clear,
            LoopWriteMode::Set,
            LoopWriteMode::Analog,
        ] {
            let source = graph.add_node(compile_node(
                CompileNodeType::Comparator {
                    mode: ComparatorMode::Compare,
                    far_input: None,
                    facing_diode: false,
                },
                NodeState::comparator(false, 0),
            ));
            let write = graph.add_node(port(Some(0), mode));
            graph.add_edge(source, write, CompileLink::default(0));
            sources.push(source);
        }
        let mut backend = DirectBackend::default();
        compile::compile(
            &mut backend,
            graph,
            Vec::new(),
            &CompilerOptions::default(),
            Arc::new(TaskMonitor::default()),
        );
        // Node order: read, clear src, clear, set src, set, analog src, analog.
        let read_id = backend.nodes.get(0);
        let clear_id = backend.nodes.get(1);
        let set_id = backend.nodes.get(3);
        let analog_id = backend.nodes.get(5);
        // All three write at once: Clear wins over Set and Analog(7).
        backend.set_node(analog_id, true, 7);
        backend.set_node(set_id, true, 15);
        backend.set_node(clear_id, true, 15);
        backend.tick();
        assert_eq!(backend.nodes[read_id].output_power, 0);
        // Clear released; held Set wins over held Analog.
        backend.set_node(clear_id, false, 0);
        backend.tick();
        assert_eq!(backend.nodes[read_id].output_power, 15);
        // Set released; Analog writes its exact value, updated
        // mid-interval.
        backend.set_node(set_id, false, 0);
        backend.set_node(analog_id, true, 9);
        backend.tick();
        assert_eq!(backend.nodes[read_id].output_power, 9);
        // Analog writes 0 too (continuous exact write).
        backend.set_node(analog_id, false, 0);
        backend.tick();
        assert_eq!(backend.nodes[read_id].output_power, 0);
    }
    #[test]
    fn hot_cold_report_classifies_by_config_thresholds() {
        let (mut backend, source, _lut, _lamp) = lut_backend(&[(0, 0)]);
        // Profiling off by default: report explains how to enable.
        assert!(backend.hot_cold_report().contains("disabled"));
        backend.profiling = crate::ProfilingConfig {
            enabled: true,
            hot_rate_per_1000: 500,
            cold_rate_per_1000: 10,
            top_n: 2,
            ..Default::default()
        }
        .sanitized();
        backend.activity = vec![NodeActivity::default(); backend.nodes.inner().len()];
        backend.scheduler.pushes_by_node = vec![0; backend.nodes.inner().len()];
        for tick in 0..100 {
            backend.set_node(source, tick % 2 == 0, if tick % 2 == 0 { 15 } else { 0 });
            backend.tick();
        }
        let report = backend.hot_cold_report();
        assert!(report.contains("hot/cold over 100 ticks"), "{report}");
        assert!(report.contains("#1"), "{report}");
        // Config sanitization: cold cannot exceed hot, top_n bounded.
        let cfg = crate::ProfilingConfig::from_config_values(true, 100, 9999, -1, -1, 9999, -5);
        assert_eq!(cfg.cold_rate_per_1000, 100);
        assert_eq!(cfg.top_n, 200);
        assert_eq!(cfg.window_ticks, 0);
        // DOT annotation carries activity and heat color.
        let dot = format!("{backend}");
        assert!(dot.contains("events="), "{dot}");
    }
}
