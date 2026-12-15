//! Tick-loop JIT for dense hot segments.
//!
//! The interpreter remains the semantic reference and runs
//! everything by default. When enabled in server config, the
//! backend measures per-node activity for a window, picks dense
//! hot segments of comparator/torch/repeater nodes, and compiles
//! native code that *drives* execution: one call per tick scans
//! the tick queue in exact priority/schedule order, executes
//! segment nodes natively (tick logic, downstream notification,
//! input-count maintenance, update decisions, scheduling), and
//! calls back into the interpreter for every non-segment node.
//! Boundary notifications from interpreted nodes into a segment
//! enter through a second entry mode (one call per boundary
//! notification; the density gate keeps those rare relative to
//! internal edges).
//!
//! This replaces the earlier node-unit JIT, which compiled only
//! the update decision and was called per notification: that
//! measured ~1.6x *slower* on the real CPU, because the call
//! and dispatch cost exceeded the decision cost while
//! notification/scheduler work stayed interpreted. Driving the
//! tick loop from compiled code removes the per-node call.
//!
//! Eligible node kinds: Comparator (compare/subtract, far-input
//! override, facing-diode priority), Torch, and Repeater
//! (including locking repeaters: locked state is maintained
//! natively). LUT, LoopMemory, lamp, wire, trapdoor, noteblock
//! and IO nodes are never JIT-compiled; they run through the
//! host callbacks, so their state (LUT stages, loop tapes,
//! noteblock pending) is untouched by compiled code.
//!
//! Compilation is asynchronous: a worker thread builds the
//! code while the interpreter keeps running; the result is
//! installed at a tick boundary if it arrives within the compile
//! budget, and discarded otherwise. Any failure falls back to
//! the interpreter permanently for that compile. Compiled code
//! is cached process-wide by structural hash (bounded cache;
//! modules are intentionally leaked so cached code stays valid,
//! at most `CACHE_CAP` modules).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use mchprs_blocks::blocks::ComparatorMode;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum JitKind {
    Comparator {
        mode: ComparatorMode,
        far: Option<u8>,
        facing_diode: bool,
    },
    Torch,
    Repeater {
        delay: u8,
        facing_diode: bool,
    },
    /// Cheap sink kinds: including them keeps boundary
    /// notifications native instead of calling back per lamp.
    Lamp,
    Trapdoor,
    Wire,
    /// Sampled-semantics LUTs (comparator cones, relaxed
    /// pipelines, typed cones). Staged virtual-repeater LUTs
    /// and loop memory stay interpreted: their bank/tape
    /// state machines are not replicated natively. The table
    /// is the immutable definition, baked into the compiled
    /// code's tables; mutable sampled state lives in a
    /// per-backend shadow (see `SampledShadow`) seeded from
    /// the Rust state at installation.
    Lut1Sampled {
        lut_id: u32,
        table: [u8; 16],
        delay: u8,
    },
    Lut2Sampled {
        lut_id: u32,
        table: Box<[u8; 256]>,
        delay: u8,
    },
    TypedSampled {
        lut_id: u32,
        table: Vec<u8>,
        group_of: Vec<[u8; 16]>,
        strides: Vec<u32>,
        delay: u8,
    },
}

impl JitKind {
    /// (tag, lut_id) for sampled LUT kinds: tag 0/1/2 =
    /// lut1/lut2/typed, used to seed shadow state at install.
    pub fn lut_ref(&self) -> Option<(u8, u32)> {
        match self {
            JitKind::Lut1Sampled { lut_id, .. } => Some((0, *lut_id)),
            JitKind::Lut2Sampled { lut_id, .. } => Some((1, *lut_id)),
            JitKind::TypedSampled { lut_id, .. } => Some((2, *lut_id)),
            _ => None,
        }
    }
}

impl JitKind {
    /// Largest schedule delay this kind can emit.
    pub fn max_delay(&self) -> usize {
        match self {
            JitKind::Repeater { delay, .. } => (*delay as usize).clamp(1, 63),
            JitKind::Lamp => 2,
            JitKind::Lut1Sampled { delay, .. }
            | JitKind::Lut2Sampled { delay, .. }
            | JitKind::TypedSampled { delay, .. } => (*delay as usize).clamp(1, 63),
            _ => 1,
        }
    }
}

/// One forward link of a segment node. `target_kind` is the
/// counter-array kind index of the target, used only when the
/// target is also in a segment (native notification path).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct JitLink {
    pub target: usize,
    pub distance: u8,
    pub side: bool,
    pub target_kind: u8,
    pub target_in_segment: bool,
}

/// One segment node: backend node index, kind, forward links.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct JitNodeSpec {
    pub index: usize,
    pub kind: JitKind,
    pub links: Vec<JitLink>,
}

/// Byte layout of the backend `Node` fields compiled code
/// touches, baked in at compile time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeLayout {
    pub stride: usize,
    pub output_power: usize,
    pub powered: usize,
    pub locked: usize,
    pub changed: usize,
    pub pending_tick: usize,
    pub default_counts: usize,
    pub side_counts: usize,
}

/// One scheduler queue slot as seen by compiled code. The host
/// synchronizes these with the scheduler `Vec`s around calls
/// and callbacks (see the parent module).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QueueSlot {
    pub ptr: *mut u32,
    pub len: u64,
    pub cap: u64,
}

impl Default for QueueSlot {
    fn default() -> Self {
        QueueSlot {
            ptr: std::ptr::null_mut(),
            len: 0,
            cap: 0,
        }
    }
}

/// Mutable sampled-LUT state as compiled code sees it: a
/// fixed-layout mirror of the Rust `SampledState` (plus typed
/// group tuple/index), seeded from a snapshot at segment
/// installation and authoritative while segments are
/// installed. The delivery queue is a 256-entry ring; its
/// length is bounded by the sampling delay (at most one push
/// per tick, delivered `delay - 1` ticks later), and delay is
/// a `u8`, so the ring cannot overflow.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SampledShadow {
    pub delay: u32,
    pub queue_head: u32,
    pub queue_len: u32,
    pub last_sampled: u32,
    pub output: u32,
    /// Generation at which sampling was requested, as a
    /// zero-extended `u32`; -1 when none.
    pub sample_due: i64,
    /// Dedup book: latest scheduled generation, -1 when none.
    pub book_gen: i64,
    pub book_prio: u32,
    pub typed_index: u32,
    pub typed_groups: [u8; 16],
    /// (due generation, value) ring entries.
    pub queue: [(u64, u32); 256],
}

impl Default for SampledShadow {
    fn default() -> Self {
        SampledShadow {
            delay: 1,
            queue_head: 0,
            queue_len: 0,
            last_sampled: 0,
            output: 0,
            sample_due: -1,
            book_gen: -1,
            book_prio: 0,
            typed_index: 0,
            typed_groups: [0; 16],
            queue: [(0, 0); 256],
        }
    }
}

/// Shared context passed to compiled code. All pointers are
/// valid only for the duration of one call (or one boundary
/// evaluation); the host rebuilds this every tick.
#[repr(C)]
pub struct JitCtx {
    pub nodes: *mut u8,
    /// This tick's queue entries, already partitioned by the
    /// host into priority order (schedule order within a
    /// priority): compiled code scans it once instead of once
    /// per priority.
    pub queue: *const u32,
    pub queue_len: u64,
    /// Backend node index -> segment position, -1 when the node
    /// is not in a segment. Queue dispatch is one load through
    /// this table (a switch over segment node indices was a
    /// binary search per queue entry).
    pub position: *const i32,
    /// Persistent queue slots indexed by absolute queue
    /// index, maintained by the host across calls (interpreted
    /// scheduling keeps them in sync), so building a context
    /// is O(1) regardless of the largest schedule delay.
    pub slots: *mut QueueSlot,
    /// Scheduler position of the current tick (queue index that
    /// was just drained); schedule delay `d` appends to slot
    /// `(sched_pos + d) % 64`.
    pub sched_pos: u64,
    /// Largest delay compiled code may schedule; the host
    /// synchronizes slots `sched_pos+1 ..= sched_pos+max_delay`
    /// around callbacks.
    pub max_delay: u64,
    pub pending: *mut u64,
    pub pushes: *mut u64,
    pub tick_nodes: *mut u64,
    pub updates: *mut u64,
    pub notifications: *mut u64,
    /// Per-node activity, 3 saturating u32 per node
    /// (ticks, updates, output_changes); null when not tracked.
    pub activity: *mut u32,
    /// Per-node scheduler pushes; null when not tracked.
    pub pushes_by_node: *mut u32,
    /// Sampled-LUT shadow states, indexed by the shadow
    /// index baked into each LUT node's spec; null when the
    /// segment has no sampled LUTs.
    pub shadows: *mut u8,
    /// Current tick generation, for sampled-LUT bookkeeping.
    pub tick_gen: u64,
    /// Opaque host pointer (the backend) for callbacks.
    pub host: *mut c_void,
    /// Bitmask (bit = absolute queue index) of queue slots
    /// compiled code appended to since the host last
    /// synchronized them into the scheduler `Vec`s. Lets host
    /// callbacks skip slot synchronization when nothing was
    /// appended, and bounds the end-of-call sync to slots that
    /// actually changed.
    pub dirty_mask: u64,
}

// Field offsets inside JitCtx, baked into compiled code.
// Only read by codegen, which is stubbed without `jit`.
#[allow(dead_code)]
mod ctx_off {
    use super::JitCtx;
    pub const NODES: i32 = std::mem::offset_of!(JitCtx, nodes) as i32;
    pub const QUEUE: i32 = std::mem::offset_of!(JitCtx, queue) as i32;
    pub const QUEUE_LEN: i32 = std::mem::offset_of!(JitCtx, queue_len) as i32;
    pub const POSITION: i32 = std::mem::offset_of!(JitCtx, position) as i32;
    pub const SCHED_POS: i32 = std::mem::offset_of!(JitCtx, sched_pos) as i32;
    pub const SLOTS: i32 = std::mem::offset_of!(JitCtx, slots) as i32;
    pub const PENDING: i32 = std::mem::offset_of!(JitCtx, pending) as i32;
    pub const PUSHES: i32 = std::mem::offset_of!(JitCtx, pushes) as i32;
    pub const TICK_NODES: i32 = std::mem::offset_of!(JitCtx, tick_nodes) as i32;
    pub const UPDATES: i32 = std::mem::offset_of!(JitCtx, updates) as i32;
    pub const NOTIFICATIONS: i32 = std::mem::offset_of!(JitCtx, notifications) as i32;
    pub const ACTIVITY: i32 = std::mem::offset_of!(JitCtx, activity) as i32;
    pub const PUSHES_BY_NODE: i32 = std::mem::offset_of!(JitCtx, pushes_by_node) as i32;
    pub const DIRTY_MASK: i32 = std::mem::offset_of!(JitCtx, dirty_mask) as i32;
    pub const SHADOWS: i32 = std::mem::offset_of!(JitCtx, shadows) as i32;
    pub const TICK_GEN: i32 = std::mem::offset_of!(JitCtx, tick_gen) as i32;
}

/// Host callbacks imported by compiled code. Implemented in the
/// parent module; registered as JIT symbols at compile time.
pub mod host {
    use super::JitCtx;
    /// Tick a non-segment node (exact interpreter path).
    pub type TickFn = unsafe extern "C" fn(*mut JitCtx, u32, u32);
    /// Notify a non-segment target of a segment node's output
    /// change. The notification counter is already incremented
    /// by compiled code; the host maintains input counts and
    /// runs the update decision.
    pub type NotifyFn = unsafe extern "C" fn(*mut JitCtx, u32, u32, u32, u32, u32, u32);
    /// Append a packed scheduler entry to a full queue slot
    /// (absolute queue index). Pending/push counters are
    /// already incremented by compiled code.
    pub type GrowFn = unsafe extern "C" fn(*mut JitCtx, u32, u32);
}

/// Entry point: mode 0 = drive one tick over `ctx.queue`;
/// mode 1 = run the update decision for the segment node at
/// position `arg` (input counts already maintained by the
/// host, which knows the position from its own table);
/// mode 2 = typed-LUT boundary update, `arg` packing
/// position | slot << 32 | value << 40.
pub type JitFn = unsafe extern "C" fn(*mut JitCtx, u64, u64);

#[derive(Clone)]
pub struct CompiledSegments {
    pub func: JitFn,
    /// Backend node indices in all segments.
    pub nodes: Vec<usize>,
    /// Backend node index -> position in `nodes`, -1 if absent.
    pub position: Vec<i32>,
    pub segments: usize,
    /// Sampled-LUT nodes in shadow order: (tag, lut_id) with
    /// tag 0/1/2 = lut1/lut2/typed. The host seeds one
    /// `SampledShadow` per entry at installation.
    pub lut_nodes: Vec<(u8, u32)>,
    pub max_delay: usize,
    /// Upper bound on native schedules per tick, used to
    /// pre-reserve scheduler queue capacity.
    pub reserve: usize,
    pub compile_time: Duration,
}

const CACHE_CAP: usize = 8;

fn structural_hash(segments: &[Vec<JitNodeSpec>], layout: &NodeLayout) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    layout.hash(&mut hasher);
    segments.hash(&mut hasher);
    hasher.finish()
}

fn cache() -> &'static Mutex<HashMap<u64, (JitFn, Duration)>> {
    static CACHE: std::sync::OnceLock<Mutex<HashMap<u64, (JitFn, Duration)>>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Compile segments synchronously. Returns `None` on any
/// failure (including the `jit` feature being off), in which
/// case the caller stays on the interpreter.
pub fn compile_segments(
    segments: Vec<Vec<JitNodeSpec>>,
    layout: NodeLayout,
    total_nodes: usize,
    track_activity: bool,
    host_tick: host::TickFn,
    host_notify: host::NotifyFn,
    host_grow: host::GrowFn,
) -> Option<CompiledSegments> {
    let nodes: Vec<usize> = segments
        .iter()
        .flat_map(|segment| segment.iter().map(|node| node.index))
        .collect();
    if nodes.is_empty() {
        return None;
    }
    let key = structural_hash(&segments, &layout)
        ^ (track_activity as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let (func, compile_time) = match cache().lock().ok().and_then(|c| c.get(&key).copied()) {
        Some(hit) => hit,
        None => {
            let start = Instant::now();
            let func = codegen(
                &segments,
                &layout,
                track_activity,
                host_tick,
                host_notify,
                host_grow,
            )?;
            let compile_time = start.elapsed();
            if let Ok(mut cache) = cache().lock()
                && cache.len() < CACHE_CAP
            {
                cache.insert(key, (func, compile_time));
            }
            (func, compile_time)
        }
    };
    let position_len = total_nodes.max(nodes.iter().max().map(|max| max + 1).unwrap_or(0));
    let mut position = vec![-1i32; position_len];
    for (pos, index) in nodes.iter().enumerate() {
        position[*index] = pos as i32;
    }
    let max_delay = segments
        .iter()
        .flat_map(|segment| segment.iter())
        .map(|node| node.kind.max_delay())
        .max()
        .unwrap_or(1)
        .min(63);
    let lut_nodes: Vec<(u8, u32)> = segments
        .iter()
        .flat_map(|segment| segment.iter())
        .filter_map(|node| node.kind.lut_ref())
        .collect();
    // Each native schedule follows a notification into a segment
    // node or a segment tick; total incident links plus nodes is
    // a safe per-tick bound for pre-reserving queue capacity.
    // Capped: pre-reserving the full bound in every queue slot
    // bloats the scheduler working set; overflow goes through
    // the host grow callback.
    let reserve = (nodes.len()
        + segments
            .iter()
            .flat_map(|segment| segment.iter())
            .map(|node| node.links.len())
            .sum::<usize>())
    .min(64);
    Some(CompiledSegments {
        func,
        segments: segments.len(),
        lut_nodes,
        nodes,
        position,
        max_delay,
        reserve,
        compile_time,
    })
}

/// Asynchronous compilation handle. Poll at tick boundaries.
pub struct PendingSegments {
    receiver: Receiver<Option<CompiledSegments>>,
    started: Instant,
    budget: Duration,
}

impl PendingSegments {
    #[allow(clippy::too_many_arguments)]
    pub fn spawn(
        segments: Vec<Vec<JitNodeSpec>>,
        layout: NodeLayout,
        total_nodes: usize,
        track_activity: bool,
        host_tick: host::TickFn,
        host_notify: host::NotifyFn,
        host_grow: host::GrowFn,
        budget_ms: u64,
    ) -> PendingSegments {
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = sender.send(compile_segments(
                segments,
                layout,
                total_nodes,
                track_activity,
                host_tick,
                host_notify,
                host_grow,
            ));
        });
        PendingSegments {
            receiver,
            started: Instant::now(),
            budget: Duration::from_millis(budget_ms),
        }
    }

    pub fn poll(&self) -> Poll {
        match self.receiver.try_recv() {
            Ok(Some(compiled)) => {
                if self.started.elapsed() <= self.budget {
                    Poll::Ready(compiled)
                } else {
                    Poll::Failed
                }
            }
            Ok(None) | Err(TryRecvError::Disconnected) => Poll::Failed,
            Err(TryRecvError::Empty) => {
                if self.started.elapsed() > self.budget {
                    Poll::Failed
                } else {
                    Poll::Waiting
                }
            }
        }
    }
}

pub enum Poll {
    Waiting,
    Ready(CompiledSegments),
    Failed,
}

#[cfg(not(feature = "jit"))]
fn codegen(
    _segments: &[Vec<JitNodeSpec>],
    _layout: &NodeLayout,
    _track_activity: bool,
    _host_tick: host::TickFn,
    _host_notify: host::NotifyFn,
    _host_grow: host::GrowFn,
) -> Option<JitFn> {
    None
}

#[cfg(feature = "jit")]
fn codegen(
    segments: &[Vec<JitNodeSpec>],
    layout: &NodeLayout,
    track_activity: bool,
    host_tick: host::TickFn,
    host_notify: host::NotifyFn,
    host_grow: host::GrowFn,
) -> Option<JitFn> {
    use cranelift_codegen::ir::condcodes::IntCC;
    use cranelift_codegen::ir::{types, AbiParam, FuncRef, InstBuilder, MemFlags, Value};
    use cranelift_codegen::settings::{self, Configurable};
    use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
    use cranelift_jit::{JITBuilder, JITModule};
    use cranelift_module::{Linkage, Module};

    // Compact code generation: one shared tick function, one
    // shared update function, one shared set_node/schedule/
    // expected helper, all driven by leaked spec/link tables.
    // Unrolling per node and per link (the first version)
    // produced hundreds of KB of code for a 128-node segment
    // and lost to instruction-cache pressure; the table-driven
    // form is a few KB regardless of segment size.
    // Packed tables: the link table is the hot working set of
    // the notification loop, so entries are small and fields
    // are direct loads. SpecEntry (16B): index, link_start,
    // link_count, and a packed word (kind 0..4, delay 4..10,
    // facing 10, comparator mode 11, far+1 12..17 with 0 =
    // no far input, counter kind 17..21, shadow index
    // 21..32). LinkEntry (16B): target, target_pos (-1 =
    // external), and a packed word (distance/slot 0..4, side
    // 4, target_kind 5..9, typed flag 9). A single packed u64
    // link word was tried and lost on high-fan-out circuits:
    // five shift/mask decodes per link cost more than the
    // extra table footprint saved. LutSpecEntry (32B, one per
    // sampled LUT in shadow order) points at the leaked
    // definition tables.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SpecEntry {
        index: u32,
        link_start: u32,
        link_count: u32,
        packed: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct LinkEntry {
        target: u32,
        target_pos: i32,
        packed: u32,
        _pad: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct LutSpecEntry {
        table_ptr: u64,
        group_ptr: u64,
        stride_ptr: u64,
        inputs: u32,
        _pad: u32,
    }
    let nodes: Vec<&JitNodeSpec> = segments.iter().flat_map(|s| s.iter()).collect();
    if nodes.len() > 4096 {
        return None;
    }
    let position: HashMap<usize, usize> = nodes
        .iter()
        .enumerate()
        .map(|(pos, node)| (node.index, pos))
        .collect();
    let mut spec_table: Vec<SpecEntry> = Vec::new();
    let mut link_table: Vec<LinkEntry> = Vec::new();
    let mut lut_table: Vec<LutSpecEntry> = Vec::new();
    for spec in &nodes {
        let link_start = link_table.len() as u32;
        for link in &spec.links {
            link_table.push(LinkEntry {
                target: link.target as u32,
                target_pos: if link.target_in_segment {
                    position[&link.target] as i32
                } else {
                    -1
                },
                packed: (link.distance as u32 & 0xf)
                    | ((link.side as u32) << 4)
                    | ((link.target_kind as u32 & 0xf) << 5)
                    // Typed-LUT targets take slot updates, not
                    // input-count maintenance (counter kind 14).
                    | if link.target_kind == 14 { 1 << 9 } else { 0 },
                _pad: 0,
            });
        }
        // (kind, delay, facing, far_plus1, mode, counter_kind)
        let (kind, delay, facing, far_plus1, mode, counter_kind) = match &spec.kind {
            JitKind::Repeater {
                delay,
                facing_diode,
            } => (0u32, (*delay as u32).min(63), *facing_diode as u32, 0, 0, 0),
            JitKind::Torch => (1, 1, 0, 0, 0, 1),
            JitKind::Lamp => (3, 2, 0, 0, 0, 3),
            JitKind::Trapdoor => (4, 1, 0, 0, 0, 7),
            JitKind::Wire => (5, 1, 0, 0, 0, 8),
            JitKind::Comparator {
                mode,
                far,
                facing_diode,
            } => (
                2,
                1,
                *facing_diode as u32,
                far.map(|far| far as u32 + 1).unwrap_or(0),
                match mode {
                    ComparatorMode::Compare => 0,
                    ComparatorMode::Subtract => 1,
                },
                2,
            ),
            JitKind::Lut1Sampled { .. } => (6, 1, 0, 0, 0, 11),
            JitKind::Lut2Sampled { .. } => (7, 1, 0, 0, 0, 12),
            JitKind::TypedSampled { .. } => (8, 1, 0, 0, 0, 14),
        };
        let shadow_idx = if spec.kind.lut_ref().is_some() {
            let idx = lut_table.len();
            if idx > 2047 {
                // Shadow index field width; fall back to the
                // interpreter rather than truncate.
                return None;
            }
            let entry = match &spec.kind {
                JitKind::Lut1Sampled { table, .. } => LutSpecEntry {
                    table_ptr: Box::leak(Box::new(*table)).as_ptr() as u64,
                    group_ptr: 0,
                    stride_ptr: 0,
                    inputs: 0,
                    _pad: 0,
                },
                JitKind::Lut2Sampled { table, .. } => LutSpecEntry {
                    table_ptr: Box::leak(table.clone()).as_ptr() as u64,
                    group_ptr: 0,
                    stride_ptr: 0,
                    inputs: 0,
                    _pad: 0,
                },
                JitKind::TypedSampled {
                    table,
                    group_of,
                    strides,
                    ..
                } => LutSpecEntry {
                    table_ptr: Box::leak(table.clone().into_boxed_slice()).as_ptr() as u64,
                    group_ptr: Box::leak(group_of.clone().into_boxed_slice()).as_ptr() as u64,
                    stride_ptr: Box::leak(strides.clone().into_boxed_slice()).as_ptr() as u64,
                    inputs: group_of.len() as u32,
                    _pad: 0,
                },
                _ => unreachable!("lut_ref without lut kind"),
            };
            lut_table.push(entry);
            idx as u32
        } else {
            0
        };
        spec_table.push(SpecEntry {
            index: spec.index as u32,
            link_start,
            link_count: spec.links.len() as u32,
            packed: kind
                | (delay << 4)
                | (facing << 10)
                | (mode << 11)
                | (far_plus1 << 12)
                | (counter_kind << 17)
                | (shadow_idx << 21),
        });
    }
    // Leaked for the process lifetime, like the module itself;
    // bounded by the compile cache for repeated structures.
    let spec_ptr = Box::leak(spec_table.into_boxed_slice()).as_ptr() as i64;
    let link_ptr = Box::leak(link_table.into_boxed_slice()).as_ptr() as i64;
    let lut_ptr = Box::leak(lut_table.into_boxed_slice()).as_ptr() as i64;

    let mut flags = settings::builder();
    flags.set("opt_level", "speed").ok()?;
    flags.set("is_pic", "false").ok()?;
    let isa = cranelift_native::builder()
        .ok()?
        .finish(settings::Flags::new(flags))
        .ok()?;
    let mut builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
    builder.symbol("jit_host_tick", host_tick as *const u8);
    builder.symbol("jit_host_notify", host_notify as *const u8);
    builder.symbol("jit_host_grow", host_grow as *const u8);
    let mut module = JITModule::new(builder);

    let sig = |params: &[types::Type]| {
        let mut sig = module.make_signature();
        sig.params = params.iter().map(|ty| AbiParam::new(*ty)).collect();
        sig
    };
    let sig_main = sig(&[types::I64, types::I64, types::I64]);
    let sig_ctx_pos = sig(&[types::I64, types::I32]);
    // update(ctx, pos, slot, value); slot/value only for typed.
    let sig_ctx_update = sig(&[types::I64, types::I32, types::I32, types::I32]);
    let sig_host_tick = sig(&[types::I64, types::I32, types::I32]);
    let sig_host_notify = sig(&[
        types::I64,
        types::I32,
        types::I32,
        types::I32,
        types::I32,
        types::I32,
        types::I32,
    ]);
    let sig_host_grow = sig(&[types::I64, types::I32, types::I32]);

    let declare = |module: &mut JITModule,
                   name: &str,
                   linkage: Linkage,
                   sig: &cranelift_codegen::ir::Signature| {
        module.declare_function(name, linkage, sig).ok()
    };
    let host_tick_id = declare(
        &mut module,
        "jit_host_tick",
        Linkage::Import,
        &sig_host_tick,
    )?;
    let host_notify_id = declare(
        &mut module,
        "jit_host_notify",
        Linkage::Import,
        &sig_host_notify,
    )?;
    let host_grow_id = declare(
        &mut module,
        "jit_host_grow",
        Linkage::Import,
        &sig_host_grow,
    )?;
    let update_id = declare(&mut module, "jit_update", Linkage::Local, &sig_ctx_update)?;
    let tick_id = declare(&mut module, "jit_tick_node", Linkage::Local, &sig_ctx_pos)?;
    let main_id = declare(&mut module, "jit_tick_loop", Linkage::Export, &sig_main)?;

    struct Cg<'a> {
        fb: FunctionBuilder<'a>,
        ctx: Value,
        layout: &'a NodeLayout,
        spec_ptr: i64,
        lut_ptr: i64,
        /// Bake activity maintenance in or out: activity arrays
        /// only survive segment installation when profiling is
        /// on, so the common case pays no null checks.
        track_activity: bool,
    }
    impl Cg<'_> {
        fn c32(&mut self, value: i64) -> Value {
            self.fb.ins().iconst(types::I32, value)
        }
        fn c64(&mut self, value: i64) -> Value {
            self.fb.ins().iconst(types::I64, value)
        }
        fn ctx_ptr(&mut self, offset: i32) -> Value {
            self.fb
                .ins()
                .load(types::I64, MemFlags::trusted(), self.ctx, offset)
        }
        fn spec_entry(&mut self, pos: Value) -> Value {
            let table = self.c64(self.spec_ptr);
            let pos64 = self.fb.ins().uextend(types::I64, pos);
            let offset = self.fb.ins().ishl_imm(pos64, 4);
            self.fb.ins().iadd(table, offset)
        }
        fn spec_packed(&mut self, entry: Value) -> Value {
            self.spec_field(entry, 12)
        }
        fn packed_kind(&mut self, packed: Value) -> Value {
            self.fb.ins().band_imm(packed, 0xf)
        }
        fn packed_delay(&mut self, packed: Value) -> Value {
            let shifted = self.fb.ins().ushr_imm(packed, 4);
            self.fb.ins().band_imm(shifted, 63)
        }
        fn packed_facing(&mut self, packed: Value) -> Value {
            let shifted = self.fb.ins().ushr_imm(packed, 10);
            self.fb.ins().band_imm(shifted, 1)
        }
        fn packed_counter_kind(&mut self, packed: Value) -> Value {
            let shifted = self.fb.ins().ushr_imm(packed, 17);
            self.fb.ins().band_imm(shifted, 0xf)
        }
        fn packed_shadow_idx(&mut self, packed: Value) -> Value {
            self.fb.ins().ushr_imm(packed, 21)
        }
        /// Base pointer of this node's sampled-LUT shadow.
        fn shadow_base(&mut self, packed: Value) -> Value {
            let shadows = self.ctx_ptr(ctx_off::SHADOWS);
            let idx = self.packed_shadow_idx(packed);
            let idx64 = self.fb.ins().uextend(types::I64, idx);
            let stride = self.c64(std::mem::size_of::<SampledShadow>() as i64);
            let offset = self.fb.ins().imul(idx64, stride);
            self.fb.ins().iadd(shadows, offset)
        }
        /// Base pointer of this node's LutSpecEntry.
        fn lut_spec_base(&mut self, packed: Value) -> Value {
            let table = self.c64(self.lut_ptr);
            let idx = self.packed_shadow_idx(packed);
            let idx64 = self.fb.ins().uextend(types::I64, idx);
            let offset = self.fb.ins().ishl_imm(idx64, 5);
            self.fb.ins().iadd(table, offset)
        }
        fn load_u32(&mut self, base: Value, offset: usize) -> Value {
            self.fb
                .ins()
                .load(types::I32, MemFlags::trusted(), base, offset as i32)
        }
        fn store_u32(&mut self, base: Value, offset: usize, value: Value) {
            self.fb
                .ins()
                .store(MemFlags::trusted(), value, base, offset as i32);
        }
        fn load_i64(&mut self, base: Value, offset: usize) -> Value {
            self.fb
                .ins()
                .load(types::I64, MemFlags::trusted(), base, offset as i32)
        }
        fn store_i64(&mut self, base: Value, offset: usize, value: Value) {
            self.fb
                .ins()
                .store(MemFlags::trusted(), value, base, offset as i32);
        }
        fn tick_gen(&mut self) -> Value {
            self.fb
                .ins()
                .load(types::I64, MemFlags::trusted(), self.ctx, ctx_off::TICK_GEN)
        }
        /// Table byte at `index` for a sampled LUT.
        fn lut_table_byte(&mut self, lut_spec: Value, index: Value) -> Value {
            let table = self.load_i64(lut_spec, 0);
            let index64 = self.fb.ins().uextend(types::I64, index);
            let addr = self.fb.ins().iadd(table, index64);
            let byte = self.fb.ins().load(types::I8, MemFlags::trusted(), addr, 0);
            self.fb.ins().uextend(types::I32, byte)
        }
        fn spec_field(&mut self, entry: Value, offset: i32) -> Value {
            self.fb
                .ins()
                .load(types::I32, MemFlags::trusted(), entry, offset)
        }
        fn node_base(&mut self, index: Value) -> Value {
            let nodes = self.ctx_ptr(ctx_off::NODES);
            let index64 = self.fb.ins().uextend(types::I64, index);
            let stride = self.c64(self.layout.stride as i64);
            let offset = self.fb.ins().imul(index64, stride);
            self.fb.ins().iadd(nodes, offset)
        }
        fn load_byte(&mut self, base: Value, offset: usize) -> Value {
            let raw = self
                .fb
                .ins()
                .load(types::I8, MemFlags::trusted(), base, offset as i32);
            self.fb.ins().uextend(types::I32, raw)
        }
        fn store_byte(&mut self, base: Value, offset: usize, value: Value) {
            let byte = if self.fb.func.dfg.value_type(value) == types::I8 {
                value
            } else {
                self.fb.ins().ireduce(types::I8, value)
            };
            self.fb
                .ins()
                .store(MemFlags::trusted(), byte, base, offset as i32);
        }
        fn store_byte_imm(&mut self, base: Value, offset: usize, value: i64) {
            let v = self.c32(value);
            self.store_byte(base, offset, v);
        }
        fn inc_counter(&mut self, field: i32, index: Value) {
            let ptr = self.ctx_ptr(field);
            self.inc_counter_at(ptr, index);
        }
        fn inc_counter_at(&mut self, ptr: Value, index: Value) {
            let index64 = self.fb.ins().uextend(types::I64, index);
            let offset = {
                let eight = self.c64(8);
                self.fb.ins().imul(index64, eight)
            };
            let addr = self.fb.ins().iadd(ptr, offset);
            let value = self.fb.ins().load(types::I64, MemFlags::trusted(), addr, 0);
            let one = self.c64(1);
            let value = self.fb.ins().iadd(value, one);
            self.fb.ins().store(MemFlags::trusted(), value, addr, 0);
        }
        fn inc_node_u32(&mut self, field: i32, index: Value, sub: Option<i64>) {
            if !self.track_activity {
                return;
            }
            let ptr = self.ctx_ptr(field);
            let is_null = self.fb.ins().icmp_imm(IntCC::Equal, ptr, 0);
            let do_block = self.fb.create_block();
            let done_block = self.fb.create_block();
            self.fb.ins().brif(is_null, done_block, &[], do_block, &[]);
            self.fb.switch_to_block(do_block);
            self.fb.seal_block(do_block);
            let elem = match sub {
                Some(sub) => {
                    let three = self.c32(3);
                    let scaled = self.fb.ins().imul(index, three);
                    let sub = self.c32(sub);
                    self.fb.ins().iadd(scaled, sub)
                }
                None => index,
            };
            let elem64 = self.fb.ins().uextend(types::I64, elem);
            let offset = {
                let four = self.c64(4);
                self.fb.ins().imul(elem64, four)
            };
            let addr = self.fb.ins().iadd(ptr, offset);
            let value = self.fb.ins().load(types::I32, MemFlags::trusted(), addr, 0);
            let one = self.c32(1);
            let incremented = self.fb.ins().iadd(value, one);
            let wrapped = self.fb.ins().icmp_imm(IntCC::Equal, incremented, 0);
            let max = self.c32(u32::MAX as i64);
            let value = self.fb.ins().select(wrapped, max, incremented);
            self.fb.ins().store(MemFlags::trusted(), value, addr, 0);
            self.fb.ins().jump(done_block, &[]);
            self.fb.switch_to_block(done_block);
            self.fb.seal_block(done_block);
        }
        fn bool_input(&mut self, base: Value, counts_offset: usize) -> Value {
            let zero_count =
                self.fb
                    .ins()
                    .load(types::I16, MemFlags::trusted(), base, counts_offset as i32);
            let zero_count = self.fb.ins().uextend(types::I32, zero_count);
            self.fb
                .ins()
                .icmp_imm(IntCC::NotEqual, zero_count, u16::MAX as i64)
        }
        fn max_input(&mut self, base: Value, counts_offset: usize) -> Value {
            // Highest nonzero u16 lane of the 16-lane count
            // array. Whole u64 chunks are skipped when zero
            // (the common side-input case), then lanes inside
            // the hit chunk are scanned from the top, so a
            // saturated input (max = 15) costs two loads. A
            // pure mask+clz form measured slower here: the
            // mask algebra runs even when the top lane hits.
            let done = self.fb.create_block();
            let result = self.fb.append_block_param(done, types::I32);
            for chunk in (0..4usize).rev() {
                let word = self.fb.ins().load(
                    types::I64,
                    MemFlags::trusted(),
                    base,
                    (counts_offset + chunk * 8) as i32,
                );
                let nonzero = self.fb.ins().icmp_imm(IntCC::NotEqual, word, 0);
                let hit = self.fb.create_block();
                let next = self.fb.create_block();
                self.fb.ins().brif(nonzero, hit, &[], next, &[]);
                self.fb.switch_to_block(hit);
                self.fb.seal_block(hit);
                for lane in (0..4usize).rev() {
                    let ss = chunk * 4 + lane;
                    let count = self.fb.ins().load(
                        types::I16,
                        MemFlags::trusted(),
                        base,
                        (counts_offset + ss * 2) as i32,
                    );
                    let count = self.fb.ins().uextend(types::I32, count);
                    let nonzero = self.fb.ins().icmp_imm(IntCC::NotEqual, count, 0);
                    let next_lane = self.fb.create_block();
                    let ss_value = self.c32(ss as i64);
                    self.fb
                        .ins()
                        .brif(nonzero, done, &[ss_value], next_lane, &[]);
                    self.fb.switch_to_block(next_lane);
                    self.fb.seal_block(next_lane);
                }
                // Unreachable (the chunk was nonzero), but the
                // block needs a terminator.
                let zero = self.c32(0);
                self.fb.ins().jump(done, &[zero]);
                self.fb.switch_to_block(next);
                self.fb.seal_block(next);
            }
            let zero = self.c32(0);
            self.fb.ins().jump(done, &[zero]);
            self.fb.switch_to_block(done);
            self.fb.seal_block(done);
            result
        }
        fn is_nonzero(&mut self, value: Value) -> Value {
            self.fb.ins().icmp_imm(IntCC::NotEqual, value, 0)
        }
        /// Branch to one of the kind blocks (packed kind codes
        /// in order) by packed kind; the last block is the
        /// fallthrough.
        fn dispatch_kind(&mut self, kind: Value, blocks: &[cranelift_codegen::ir::Block]) {
            for (code, block) in blocks.iter().enumerate().take(blocks.len() - 1) {
                let matches = self.fb.ins().icmp_imm(IntCC::Equal, kind, code as i64);
                let next = self.fb.create_block();
                self.fb.ins().brif(matches, *block, &[], next, &[]);
                self.fb.switch_to_block(next);
                self.fb.seal_block(next);
            }
            self.fb.ins().jump(blocks[blocks.len() - 1], &[]);
        }
    }
    // Inline helpers: separate native functions for these
    // measured slower than the interpreter (call layers per
    // node), so they are emitted at each call site.
    impl Cg<'_> {
        fn emit_schedule(
            &mut self,
            index: Value,
            delay: Value,
            priority: Value,
            host_grow: FuncRef,
        ) {
            let base = self.node_base(index);
            self.store_byte_imm(base, self.layout.pending_tick, 1);
            let zero = self.c32(0);
            self.inc_counter(ctx_off::PENDING, zero);
            self.inc_counter(ctx_off::PUSHES, zero);
            self.inc_node_u32(ctx_off::PUSHES_BY_NODE, index, None);
            let sched_pos = self.fb.ins().load(
                types::I64,
                MemFlags::trusted(),
                self.ctx,
                ctx_off::SCHED_POS,
            );
            let delay64 = self.fb.ins().uextend(types::I64, delay);
            let sum = self.fb.ins().iadd(sched_pos, delay64);
            let over = self
                .fb
                .ins()
                .icmp_imm(IntCC::UnsignedGreaterThanOrEqual, sum, 64);
            let wrapped = self.fb.ins().iadd_imm(sum, -64);
            let slot_index = self.fb.ins().select(over, wrapped, sum);
            {
                let mask = self.fb.ins().load(
                    types::I64,
                    MemFlags::trusted(),
                    self.ctx,
                    ctx_off::DIRTY_MASK,
                );
                let one = self.c64(1);
                let bit = self.fb.ins().ishl(one, slot_index);
                let mask = self.fb.ins().bor(mask, bit);
                self.fb
                    .ins()
                    .store(MemFlags::trusted(), mask, self.ctx, ctx_off::DIRTY_MASK);
            }
            let slots = self.ctx_ptr(ctx_off::SLOTS);
            let slot_offset = {
                let stride = self.c64(24);
                self.fb.ins().imul(slot_index, stride)
            };
            let slot = self.fb.ins().iadd(slots, slot_offset);
            let len = self.fb.ins().load(types::I64, MemFlags::trusted(), slot, 8);
            let cap = self
                .fb
                .ins()
                .load(types::I64, MemFlags::trusted(), slot, 16);
            let packed = {
                let shifted = self.fb.ins().ishl_imm(index, 2);
                self.fb.ins().bor(shifted, priority)
            };
            let full = self
                .fb
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, len, cap);
            let grow_block = self.fb.create_block();
            let append_block = self.fb.create_block();
            let done_block = self.fb.create_block();
            self.fb.ins().brif(full, grow_block, &[], append_block, &[]);
            self.fb.switch_to_block(append_block);
            self.fb.seal_block(append_block);
            let ptr = self.fb.ins().load(types::I64, MemFlags::trusted(), slot, 0);
            let byte_offset = {
                let four = self.c64(4);
                self.fb.ins().imul(len, four)
            };
            let entry_addr = self.fb.ins().iadd(ptr, byte_offset);
            self.fb
                .ins()
                .store(MemFlags::trusted(), packed, entry_addr, 0);
            let new_len = self.fb.ins().iadd_imm(len, 1);
            self.fb.ins().store(MemFlags::trusted(), new_len, slot, 8);
            self.fb.ins().jump(done_block, &[]);
            self.fb.switch_to_block(grow_block);
            self.fb.seal_block(grow_block);
            let slot32 = self.fb.ins().ireduce(types::I32, slot_index);
            let ctx_value = self.ctx;
            self.fb.ins().call(host_grow, &[ctx_value, slot32, packed]);
            self.fb.ins().jump(done_block, &[]);
            self.fb.switch_to_block(done_block);
            self.fb.seal_block(done_block);
        }
        fn emit_expected(&mut self, pos: Value, index: Value) -> Value {
            let entry_ptr = self.spec_entry(pos);
            let packed = self.spec_packed(entry_ptr);
            let far_plus1 = {
                let shifted = self.fb.ins().ushr_imm(packed, 12);
                self.fb.ins().band_imm(shifted, 31)
            };
            let far = self.fb.ins().iadd_imm(far_plus1, -1);
            let mode = {
                let shifted = self.fb.ins().ushr_imm(packed, 11);
                self.fb.ins().band_imm(shifted, 1)
            };
            let base = self.node_base(index);
            let back = self.max_input(base, self.layout.default_counts);
            let side = self.max_input(base, self.layout.side_counts);
            // Far override applies only when far >= 0 and back < 15.
            let has_far = self
                .fb
                .ins()
                .icmp_imm(IntCC::SignedGreaterThanOrEqual, far, 0);
            let below = self.fb.ins().icmp_imm(IntCC::SignedLessThan, back, 15);
            let use_far = self.fb.ins().band(has_far, below);
            let back = self.fb.ins().select(use_far, far, back);
            let compare_result = {
                let over = self.fb.ins().icmp(IntCC::SignedGreaterThan, side, back);
                let zero = self.c32(0);
                self.fb.ins().select(over, zero, back)
            };
            let subtract_result = {
                let diff = self.fb.ins().isub(back, side);
                let positive = self.fb.ins().icmp_imm(IntCC::SignedGreaterThan, diff, 0);
                let zero = self.c32(0);
                self.fb.ins().select(positive, diff, zero)
            };
            let is_subtract = self.fb.ins().icmp_imm(IntCC::NotEqual, mode, 0);
            self.fb
                .ins()
                .select(is_subtract, subtract_result, compare_result)
        }

        /// Dedup-book schedule, mirroring `DedupBook::schedule`:
        /// one entry per (generation, priority), delay clamped
        /// to the scheduler horizon.
        fn emit_book_schedule(
            &mut self,
            shadow: Value,
            index: Value,
            due_gen: Value,
            priority: i64,
            host_grow: FuncRef,
        ) {
            let book_gen_off = std::mem::offset_of!(SampledShadow, book_gen);
            let book_prio_off = std::mem::offset_of!(SampledShadow, book_prio);
            let book_gen = self.load_i64(shadow, book_gen_off);
            let book_prio = self.load_u32(shadow, book_prio_off);
            let same = {
                let same_gen = self.fb.ins().icmp(IntCC::Equal, book_gen, due_gen);
                let same_prio = self.fb.ins().icmp_imm(IntCC::Equal, book_prio, priority);
                self.fb.ins().band(same_gen, same_prio)
            };
            let do_block = self.fb.create_block();
            let done_block = self.fb.create_block();
            self.fb.ins().brif(same, done_block, &[], do_block, &[]);
            self.fb.switch_to_block(do_block);
            self.fb.seal_block(do_block);
            self.store_i64(shadow, book_gen_off, due_gen);
            let prio_value = self.c32(priority);
            self.store_u32(shadow, book_prio_off, prio_value);
            let tick_gen_value = self.tick_gen();
            let delay = self.fb.ins().isub(due_gen, tick_gen_value);
            let delay = {
                let below = self.fb.ins().icmp_imm(IntCC::SignedLessThan, delay, 1);
                let one = self.c64(1);
                let clamped = self.fb.ins().select(below, one, delay);
                let above = self
                    .fb
                    .ins()
                    .icmp_imm(IntCC::SignedGreaterThan, clamped, 63);
                let max = self.c64(63);
                self.fb.ins().select(above, max, clamped)
            };
            let delay32 = self.fb.ins().ireduce(types::I32, delay);
            self.emit_schedule(index, delay32, prio_value, host_grow);
            self.fb.ins().jump(done_block, &[]);
            self.fb.switch_to_block(done_block);
            self.fb.seal_block(done_block);
        }

        /// Sampled update, mirroring `SampledState::update`:
        /// only a function-output change requests a sampling
        /// tick next generation.
        fn emit_sampled_update(
            &mut self,
            shadow: Value,
            index: Value,
            output: Value,
            host_grow: FuncRef,
        ) {
            let last_off = std::mem::offset_of!(SampledShadow, last_sampled);
            let last = self.load_u32(shadow, last_off);
            let differs = self.fb.ins().icmp(IntCC::NotEqual, last, output);
            let do_block = self.fb.create_block();
            let done_block = self.fb.create_block();
            self.fb.ins().brif(differs, do_block, &[], done_block, &[]);
            self.fb.switch_to_block(do_block);
            self.fb.seal_block(do_block);
            let tick_gen_value = self.tick_gen();
            let due = self.fb.ins().iadd_imm(tick_gen_value, 1);
            // sample_due keeps an existing request due within
            // one generation (wrapping u32 arithmetic).
            let sample_due_off = std::mem::offset_of!(SampledShadow, sample_due);
            let existing = self.load_i64(shadow, sample_due_off);
            let has = self
                .fb
                .ins()
                .icmp_imm(IntCC::SignedGreaterThanOrEqual, existing, 0);
            let keep = {
                let existing32 = self.fb.ins().ireduce(types::I32, existing);
                let gen32 = self.fb.ins().ireduce(types::I32, tick_gen_value);
                let diff = self.fb.ins().isub(existing32, gen32);
                let within = self
                    .fb
                    .ins()
                    .icmp_imm(IntCC::UnsignedLessThanOrEqual, diff, 1);
                self.fb.ins().band(has, within)
            };
            let due32 = {
                let due32 = self.fb.ins().ireduce(types::I32, due);
                self.fb.ins().uextend(types::I64, due32)
            };
            let new_due = self.fb.ins().select(keep, existing, due32);
            self.store_i64(shadow, sample_due_off, new_due);
            let normal = 3i64;
            self.emit_book_schedule(shadow, index, due, normal, host_grow);
            self.fb.ins().jump(done_block, &[]);
            self.fb.switch_to_block(done_block);
            self.fb.seal_block(done_block);
        }

        /// Sampled tick, mirroring `SampledState::tick`: fire
        /// the dedup book, sample when due, deliver due queue
        /// entries, and wake before the next delivery. Returns
        /// the (possibly unchanged) output strength.
        fn emit_sampled_tick(
            &mut self,
            shadow: Value,
            index: Value,
            sampled_output: Value,
            host_grow: FuncRef,
        ) -> Value {
            let tick_gen_value = self.tick_gen();
            let book_gen_off = std::mem::offset_of!(SampledShadow, book_gen);
            let book_prio_off = std::mem::offset_of!(SampledShadow, book_prio);
            // book.fired(tick_gen_value, Normal)
            {
                let book_gen = self.load_i64(shadow, book_gen_off);
                let book_prio = self.load_u32(shadow, book_prio_off);
                let fired = {
                    let same_gen = self.fb.ins().icmp(IntCC::Equal, book_gen, tick_gen_value);
                    let same_prio = self.fb.ins().icmp_imm(IntCC::Equal, book_prio, 3);
                    self.fb.ins().band(same_gen, same_prio)
                };
                let clear_block = self.fb.create_block();
                let after_block = self.fb.create_block();
                self.fb
                    .ins()
                    .brif(fired, clear_block, &[], after_block, &[]);
                self.fb.switch_to_block(clear_block);
                self.fb.seal_block(clear_block);
                let none = self.c64(-1);
                self.store_i64(shadow, book_gen_off, none);
                self.fb.ins().jump(after_block, &[]);
                self.fb.switch_to_block(after_block);
                self.fb.seal_block(after_block);
            }
            // Sampling.
            let sample_due_off = std::mem::offset_of!(SampledShadow, sample_due);
            {
                let sample_due = self.load_i64(shadow, sample_due_off);
                let has = self
                    .fb
                    .ins()
                    .icmp_imm(IntCC::SignedGreaterThanOrEqual, sample_due, 0);
                let due_reached = {
                    let gen32 = self.fb.ins().ireduce(types::I32, tick_gen_value);
                    let due32 = self.fb.ins().ireduce(types::I32, sample_due);
                    let diff = self.fb.ins().isub(gen32, due32);
                    self.fb
                        .ins()
                        .icmp_imm(IntCC::UnsignedLessThan, diff, 1 << 31)
                };
                let should_sample = self.fb.ins().band(has, due_reached);
                let sample_block = self.fb.create_block();
                let after_block = self.fb.create_block();
                self.fb
                    .ins()
                    .brif(should_sample, sample_block, &[], after_block, &[]);
                self.fb.switch_to_block(sample_block);
                self.fb.seal_block(sample_block);
                let none = self.c64(-1);
                self.store_i64(shadow, sample_due_off, none);
                let last_off = std::mem::offset_of!(SampledShadow, last_sampled);
                let last = self.load_u32(shadow, last_off);
                let differs = self.fb.ins().icmp(IntCC::NotEqual, last, sampled_output);
                let push_block = self.fb.create_block();
                self.fb
                    .ins()
                    .brif(differs, push_block, &[], after_block, &[]);
                self.fb.switch_to_block(push_block);
                self.fb.seal_block(push_block);
                self.store_u32(shadow, last_off, sampled_output);
                let head_off = std::mem::offset_of!(SampledShadow, queue_head);
                let len_off = std::mem::offset_of!(SampledShadow, queue_len);
                let queue_off = std::mem::offset_of!(SampledShadow, queue);
                let head = self.load_u32(shadow, head_off);
                let len = self.load_u32(shadow, len_off);
                let tail = {
                    let sum = self.fb.ins().iadd(head, len);
                    self.fb.ins().band_imm(sum, 255)
                };
                let entry = {
                    let tail64 = self.fb.ins().uextend(types::I64, tail);
                    let offset = self.fb.ins().ishl_imm(tail64, 4);
                    let base = self.fb.ins().iadd_imm(shadow, queue_off as i64);
                    self.fb.ins().iadd(base, offset)
                };
                let delay = self.load_u32(shadow, std::mem::offset_of!(SampledShadow, delay));
                let delay64 = self.fb.ins().uextend(types::I64, delay);
                let due = {
                    let sum = self.fb.ins().iadd(tick_gen_value, delay64);
                    self.fb.ins().iadd_imm(sum, -1)
                };
                self.store_i64(entry, 0, due);
                self.store_u32(entry, 8, sampled_output);
                let new_len = self.fb.ins().iadd_imm(len, 1);
                self.store_u32(shadow, len_off, new_len);
                self.fb.ins().jump(after_block, &[]);
                self.fb.switch_to_block(after_block);
                self.fb.seal_block(after_block);
            }
            // Delivery loop over the ring front.
            let head_off = std::mem::offset_of!(SampledShadow, queue_head);
            let len_off = std::mem::offset_of!(SampledShadow, queue_len);
            let queue_off = std::mem::offset_of!(SampledShadow, queue);
            let output_off = std::mem::offset_of!(SampledShadow, output);
            let header = self.fb.create_block();
            let head = self.fb.append_block_param(header, types::I32);
            let len = self.fb.append_block_param(header, types::I32);
            let output = self.fb.append_block_param(header, types::I32);
            let body = self.fb.create_block();
            let deliver_done = self.fb.create_block();
            let done_head = self.fb.append_block_param(deliver_done, types::I32);
            let done_len = self.fb.append_block_param(deliver_done, types::I32);
            let done_output = self.fb.append_block_param(deliver_done, types::I32);
            {
                let head0 = self.load_u32(shadow, head_off);
                let len0 = self.load_u32(shadow, len_off);
                let output0 = self.load_u32(shadow, output_off);
                self.fb.ins().jump(header, &[head0, len0, output0]);
            }
            self.fb.switch_to_block(header);
            let empty = self.fb.ins().icmp_imm(IntCC::Equal, len, 0);
            self.fb
                .ins()
                .brif(empty, deliver_done, &[head, len, output], body, &[]);
            self.fb.switch_to_block(body);
            self.fb.seal_block(body);
            let entry = {
                let head64 = self.fb.ins().uextend(types::I64, head);
                let offset = self.fb.ins().ishl_imm(head64, 4);
                let base = self.fb.ins().iadd_imm(shadow, queue_off as i64);
                self.fb.ins().iadd(base, offset)
            };
            let due = self.load_i64(entry, 0);
            let not_due = self
                .fb
                .ins()
                .icmp(IntCC::SignedGreaterThan, due, tick_gen_value);
            let deliver_block = self.fb.create_block();
            self.fb.ins().brif(
                not_due,
                deliver_done,
                &[head, len, output],
                deliver_block,
                &[],
            );
            self.fb.switch_to_block(deliver_block);
            self.fb.seal_block(deliver_block);
            let value = self.load_u32(entry, 8);
            let next_head = {
                let incremented = self.fb.ins().iadd_imm(head, 1);
                self.fb.ins().band_imm(incremented, 255)
            };
            let next_len = self.fb.ins().iadd_imm(len, -1);
            self.fb.ins().jump(header, &[next_head, next_len, value]);
            self.fb.seal_block(header);
            self.fb.switch_to_block(deliver_done);
            self.fb.seal_block(deliver_done);
            self.store_u32(shadow, head_off, done_head);
            self.store_u32(shadow, len_off, done_len);
            self.store_u32(shadow, output_off, done_output);
            // Wake before the next delivery.
            let nonempty = self.is_nonzero(done_len);
            let wake_block = self.fb.create_block();
            let result_block = self.fb.create_block();
            self.fb
                .ins()
                .brif(nonempty, wake_block, &[], result_block, &[]);
            self.fb.switch_to_block(wake_block);
            self.fb.seal_block(wake_block);
            let front_due = {
                let head64 = self.fb.ins().uextend(types::I64, done_head);
                let offset = self.fb.ins().ishl_imm(head64, 4);
                let base = self.fb.ins().iadd_imm(shadow, queue_off as i64);
                let entry = self.fb.ins().iadd(base, offset);
                self.load_i64(entry, 0)
            };
            let wake = {
                let gen_plus1 = self.fb.ins().iadd_imm(tick_gen_value, 1);
                let far = self
                    .fb
                    .ins()
                    .icmp(IntCC::SignedGreaterThan, front_due, gen_plus1);
                let early = self.fb.ins().iadd_imm(front_due, -1);
                self.fb.ins().select(far, early, front_due)
            };
            self.emit_book_schedule(shadow, index, wake, 3, host_grow);
            self.fb.ins().jump(result_block, &[]);
            self.fb.switch_to_block(result_block);
            self.fb.seal_block(result_block);
            done_output
        }

        fn emit_set_node(
            &mut self,
            pos: Value,
            powered: Value,
            new_power: Value,
            update: FuncRef,
            host_notify: FuncRef,
            link_ptr: i64,
        ) {
            let entry_ptr = self.spec_entry(pos);
            let index = self.spec_field(entry_ptr, 0);
            let link_start = self.spec_field(entry_ptr, 4);
            let link_count = self.spec_field(entry_ptr, 8);
            let base = self.node_base(index);
            let old_power = self.load_byte(base, self.layout.output_power);
            // The notification counter advances by the whole
            // fan-out at once; the interpreter increments it per
            // link, but nothing observes it mid-loop, and the
            // total is identical.
            {
                let notifications_ptr = self.ctx_ptr(ctx_off::NOTIFICATIONS);
                let current =
                    self.fb
                        .ins()
                        .load(types::I64, MemFlags::trusted(), notifications_ptr, 0);
                let count64 = self.fb.ins().uextend(types::I64, link_count);
                let total = self.fb.ins().iadd(current, count64);
                self.fb
                    .ins()
                    .store(MemFlags::trusted(), total, notifications_ptr, 0);
            }
            let done = self.fb.create_block();
            let changed_power = self.fb.ins().icmp(IntCC::NotEqual, old_power, new_power);
            let changed_block = self.fb.create_block();
            let unchanged_block = self.fb.create_block();
            self.fb
                .ins()
                .brif(changed_power, changed_block, &[], unchanged_block, &[]);
            // Output unchanged: every link notification is a
            // no-op beyond the counter (decayed values are
            // equal, external callbacks are skipped), so only
            // the node fields are stored.
            self.fb.switch_to_block(unchanged_block);
            self.fb.seal_block(unchanged_block);
            self.store_byte_imm(base, self.layout.changed, 1);
            self.store_byte(base, self.layout.powered, powered);
            self.store_byte(base, self.layout.output_power, new_power);
            self.fb.ins().jump(done, &[]);
            self.fb.switch_to_block(changed_block);
            self.fb.seal_block(changed_block);
            self.inc_node_u32(ctx_off::ACTIVITY, index, Some(2));
            self.store_byte_imm(base, self.layout.changed, 1);
            self.store_byte(base, self.layout.powered, powered);
            self.store_byte(base, self.layout.output_power, new_power);
            let updates_ptr = self.ctx_ptr(ctx_off::UPDATES);
            let links_base = self.c64(link_ptr);
            // Loop over forward links in order.
            let header = self.fb.create_block();
            let i = self.fb.append_block_param(header, types::I32);
            let body = self.fb.create_block();
            let increment = self.fb.create_block();
            let zero = self.c32(0);
            self.fb.ins().jump(header, &[zero]);
            self.fb.switch_to_block(header);
            let exhausted = self
                .fb
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, i, link_count);
            self.fb.ins().brif(exhausted, done, &[], body, &[]);
            self.fb.switch_to_block(body);
            self.fb.seal_block(body);
            let link_entry = {
                let link_index = self.fb.ins().iadd(link_start, i);
                let link_index64 = self.fb.ins().uextend(types::I64, link_index);
                let offset = self.fb.ins().ishl_imm(link_index64, 4);
                self.fb.ins().iadd(links_base, offset)
            };
            let target = self.spec_field(link_entry, 0);
            let target_pos = self.spec_field(link_entry, 4);
            let link_packed = self.spec_field(link_entry, 8);
            let distance = self.fb.ins().band_imm(link_packed, 0xf);
            let side = {
                let shifted = self.fb.ins().ushr_imm(link_packed, 4);
                self.fb.ins().band_imm(shifted, 1)
            };
            let target_kind = {
                let shifted = self.fb.ins().ushr_imm(link_packed, 5);
                self.fb.ins().band_imm(shifted, 0xf)
            };
            let is_segment = self
                .fb
                .ins()
                .icmp_imm(IntCC::SignedGreaterThanOrEqual, target_pos, 0);
            let segment_block = self.fb.create_block();
            let external_block = self.fb.create_block();
            self.fb
                .ins()
                .brif(is_segment, segment_block, &[], external_block, &[]);

            // Segment target: typed-LUT slot update, or decay +
            // count maintenance + update decision.
            self.fb.switch_to_block(segment_block);
            self.fb.seal_block(segment_block);
            let typed_flag = {
                let shifted = self.fb.ins().ushr_imm(link_packed, 9);
                self.fb.ins().band_imm(shifted, 1)
            };
            let is_typed = self.is_nonzero(typed_flag);
            let typed_block = self.fb.create_block();
            let normal_block = self.fb.create_block();
            self.fb
                .ins()
                .brif(is_typed, typed_block, &[], normal_block, &[]);
            self.fb.switch_to_block(typed_block);
            self.fb.seal_block(typed_block);
            self.inc_counter_at(updates_ptr, target_kind);
            self.inc_node_u32(ctx_off::ACTIVITY, target, Some(1));
            let ctx_value = self.ctx;
            // distance carries the typed input slot.
            self.fb
                .ins()
                .call(update, &[ctx_value, target_pos, distance, new_power]);
            self.fb.ins().jump(increment, &[]);
            self.fb.switch_to_block(normal_block);
            self.fb.seal_block(normal_block);
            let decay = |cg: &mut Cg, power: Value| -> Value {
                let sub = cg.fb.ins().isub(power, distance);
                let positive = cg.fb.ins().icmp_imm(IntCC::SignedGreaterThan, sub, 0);
                let zero = cg.c32(0);
                cg.fb.ins().select(positive, sub, zero)
            };
            let old_decayed = decay(self, old_power);
            let new_decayed = decay(self, new_power);
            let same = self.fb.ins().icmp(IntCC::Equal, old_decayed, new_decayed);
            let notify_block = self.fb.create_block();
            self.fb.ins().brif(same, increment, &[], notify_block, &[]);
            self.fb.switch_to_block(notify_block);
            self.fb.seal_block(notify_block);
            let target_base = self.node_base(target);
            let counts_offset = {
                let side_bool = self.is_nonzero(side);
                let default_offset = self.c64(self.layout.default_counts as i64);
                let side_offset = self.c64(self.layout.side_counts as i64);
                self.fb.ins().select(side_bool, side_offset, default_offset)
            };
            for (bucket, delta) in [(old_decayed, -1i64), (new_decayed, 1i64)] {
                let bucket64 = self.fb.ins().uextend(types::I64, bucket);
                let byte_offset = {
                    let two = self.c64(2);
                    self.fb.ins().imul(bucket64, two)
                };
                let addr = {
                    let addr = self.fb.ins().iadd(target_base, counts_offset);
                    self.fb.ins().iadd(addr, byte_offset)
                };
                let count = self.fb.ins().load(types::I16, MemFlags::trusted(), addr, 0);
                let count = self.fb.ins().uextend(types::I32, count);
                let adjusted = if delta < 0 {
                    let nonzero = self.is_nonzero(count);
                    let decremented = self.fb.ins().iadd_imm(count, -1);
                    self.fb.ins().select(nonzero, decremented, count)
                } else {
                    let not_full = self
                        .fb
                        .ins()
                        .icmp_imm(IntCC::NotEqual, count, u16::MAX as i64);
                    let incremented = self.fb.ins().iadd_imm(count, 1);
                    self.fb.ins().select(not_full, incremented, count)
                };
                let stored = self.fb.ins().ireduce(types::I16, adjusted);
                self.fb.ins().store(MemFlags::trusted(), stored, addr, 0);
            }
            self.inc_counter_at(updates_ptr, target_kind);
            self.inc_node_u32(ctx_off::ACTIVITY, target, Some(1));
            // Comparator/torch updates early-return while
            // pending; skip the call in that common case.
            // Other kinds must run (repeater locking, lamp
            // duplicate depower schedules, LUT sampling).
            // target_kind is the node-kind index: torch=1,
            // comparator=2.
            let pending = self.load_byte(target_base, self.layout.pending_tick);
            let skip = {
                let is_pending = self.is_nonzero(pending);
                let early_return = {
                    let is_torch = self.fb.ins().icmp_imm(IntCC::Equal, target_kind, 1);
                    let is_comparator = self.fb.ins().icmp_imm(IntCC::Equal, target_kind, 2);
                    self.fb.ins().bor(is_torch, is_comparator)
                };
                self.fb.ins().band(is_pending, early_return)
            };
            let call_block = self.fb.create_block();
            self.fb.ins().brif(skip, increment, &[], call_block, &[]);
            self.fb.switch_to_block(call_block);
            self.fb.seal_block(call_block);
            let ctx_value = self.ctx;
            let zero_slot = self.c32(0);
            self.fb
                .ins()
                .call(update, &[ctx_value, target_pos, zero_slot, zero_slot]);
            self.fb.ins().jump(increment, &[]);

            // External target: host callback. (The unchanged
            // output case returned above, matching set_node's
            // skip.)
            self.fb.switch_to_block(external_block);
            self.fb.seal_block(external_block);
            let ctx_value = self.ctx;
            self.fb.ins().call(
                host_notify,
                &[
                    ctx_value, index, target, side, distance, old_power, new_power,
                ],
            );
            self.fb.ins().jump(increment, &[]);

            self.fb.switch_to_block(increment);
            self.fb.seal_block(increment);
            let incremented = self.fb.ins().iadd_imm(i, 1);
            self.fb.ins().jump(header, &[incremented]);
            self.fb.seal_block(header);
            self.fb.switch_to_block(done);
            self.fb.seal_block(done);
        }
    }

    // ---- update(ctx, pos, slot, value)
    {
        let mut ctx = module.make_context();
        ctx.func.signature = sig_ctx_update.clone();
        let mut fb_ctx = FunctionBuilderContext::new();
        {
            let mut fb = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
            let entry = fb.create_block();
            fb.append_block_params_for_function_params(entry);
            fb.switch_to_block(entry);
            fb.seal_block(entry);
            let params = fb.block_params(entry).to_vec();
            let host_grow: FuncRef = module.declare_func_in_func(host_grow_id, fb.func);
            let mut cg = Cg {
                fb,
                ctx: params[0],
                layout,
                spec_ptr,
                lut_ptr,
                track_activity,
            };
            let pos = params[1];
            let slot = params[2];
            let slot_value = params[3];
            let entry_ptr = cg.spec_entry(pos);
            let index = cg.spec_field(entry_ptr, 0);
            let packed = cg.spec_packed(entry_ptr);
            let kind = cg.packed_kind(packed);
            let base = cg.node_base(index);
            let done = cg.fb.create_block();
            let repeater_block = cg.fb.create_block();
            let torch_block = cg.fb.create_block();
            let comparator_block = cg.fb.create_block();
            let lamp_block = cg.fb.create_block();
            let trapdoor_block = cg.fb.create_block();
            let wire_block = cg.fb.create_block();
            let lut1_block = cg.fb.create_block();
            let lut2_block = cg.fb.create_block();
            let typed_block = cg.fb.create_block();
            cg.dispatch_kind(
                kind,
                &[
                    repeater_block,
                    torch_block,
                    comparator_block,
                    lamp_block,
                    trapdoor_block,
                    wire_block,
                    lut1_block,
                    lut2_block,
                    typed_block,
                ],
            );

            // Repeater: locking maintenance, then power decision.
            cg.fb.switch_to_block(repeater_block);
            cg.fb.seal_block(repeater_block);
            let should_locked = cg.bool_input(base, layout.side_counts);
            let locked = cg.load_byte(base, layout.locked);
            let locked_bool = cg.is_nonzero(locked);
            let lock_changed = cg
                .fb
                .ins()
                .icmp(IntCC::NotEqual, should_locked, locked_bool);
            let set_lock = cg.fb.create_block();
            let after_lock = cg.fb.create_block();
            cg.fb
                .ins()
                .brif(lock_changed, set_lock, &[], after_lock, &[]);
            cg.fb.switch_to_block(set_lock);
            cg.fb.seal_block(set_lock);
            cg.store_byte(base, layout.locked, should_locked);
            cg.store_byte_imm(base, layout.changed, 1);
            cg.fb.ins().jump(after_lock, &[]);
            cg.fb.switch_to_block(after_lock);
            cg.fb.seal_block(after_lock);
            let locked = cg.load_byte(base, layout.locked);
            let pending = cg.load_byte(base, layout.pending_tick);
            let blocked = {
                let l = cg.is_nonzero(locked);
                let p = cg.is_nonzero(pending);
                cg.fb.ins().bor(l, p)
            };
            let decide = cg.fb.create_block();
            cg.fb.ins().brif(blocked, done, &[], decide, &[]);
            cg.fb.switch_to_block(decide);
            cg.fb.seal_block(decide);
            let should = cg.bool_input(base, layout.default_counts);
            let powered = cg.load_byte(base, layout.powered);
            let powered_bool = cg.is_nonzero(powered);
            let differs = cg.fb.ins().icmp(IntCC::NotEqual, should, powered_bool);
            let schedule_block = cg.fb.create_block();
            cg.fb.ins().brif(differs, schedule_block, &[], done, &[]);
            cg.fb.switch_to_block(schedule_block);
            cg.fb.seal_block(schedule_block);
            let delay = cg.packed_delay(packed);
            let facing = cg.packed_facing(packed);
            // Priority: facing Highest(0), depower Higher(1),
            // power High(2).
            let priority = {
                let power_priority = cg.c32(2);
                let depower_priority = cg.c32(1);
                let by_power = cg.fb.ins().select(should, power_priority, depower_priority);
                let facing_bool = cg.is_nonzero(facing);
                let highest = cg.c32(0);
                cg.fb.ins().select(facing_bool, highest, by_power)
            };
            cg.emit_schedule(index, delay, priority, host_grow);
            cg.fb.ins().jump(done, &[]);

            // Torch.
            cg.fb.switch_to_block(torch_block);
            cg.fb.seal_block(torch_block);
            let pending = cg.load_byte(base, layout.pending_tick);
            let is_pending = cg.is_nonzero(pending);
            let decide = cg.fb.create_block();
            cg.fb.ins().brif(is_pending, done, &[], decide, &[]);
            cg.fb.switch_to_block(decide);
            cg.fb.seal_block(decide);
            let input = cg.bool_input(base, layout.default_counts);
            let should = cg.fb.ins().bxor_imm(input, 1);
            let powered = cg.load_byte(base, layout.powered);
            let powered_bool = cg.is_nonzero(powered);
            let differs = cg.fb.ins().icmp(IntCC::NotEqual, should, powered_bool);
            let schedule_block = cg.fb.create_block();
            cg.fb.ins().brif(differs, schedule_block, &[], done, &[]);
            cg.fb.switch_to_block(schedule_block);
            cg.fb.seal_block(schedule_block);
            let one = cg.c32(1);
            let normal = cg.c32(3);
            cg.emit_schedule(index, one, normal, host_grow);
            cg.fb.ins().jump(done, &[]);

            // Comparator.
            cg.fb.switch_to_block(comparator_block);
            cg.fb.seal_block(comparator_block);
            let pending = cg.load_byte(base, layout.pending_tick);
            let is_pending = cg.is_nonzero(pending);
            let decide = cg.fb.create_block();
            cg.fb.ins().brif(is_pending, done, &[], decide, &[]);
            cg.fb.switch_to_block(decide);
            cg.fb.seal_block(decide);
            let expected_value = cg.emit_expected(pos, index);
            let output = cg.load_byte(base, layout.output_power);
            let differs = cg.fb.ins().icmp(IntCC::NotEqual, expected_value, output);
            let schedule_block = cg.fb.create_block();
            cg.fb.ins().brif(differs, schedule_block, &[], done, &[]);
            cg.fb.switch_to_block(schedule_block);
            cg.fb.seal_block(schedule_block);
            let facing = cg.packed_facing(packed);
            let priority = {
                let facing_bool = cg.is_nonzero(facing);
                let high = cg.c32(2);
                let normal = cg.c32(3);
                cg.fb.ins().select(facing_bool, high, normal)
            };
            let one = cg.c32(1);
            cg.emit_schedule(index, one, priority, host_grow);
            cg.fb.ins().jump(done, &[]);

            // Lamp update, mirroring update.rs: depower is
            // scheduled (again, even while pending) two ticks
            // out; powering is immediate and does not change
            // output_power.
            cg.fb.switch_to_block(lamp_block);
            cg.fb.seal_block(lamp_block);
            let should = cg.bool_input(base, layout.default_counts);
            let lit = cg.load_byte(base, layout.powered);
            let is_lit = cg.is_nonzero(lit);
            let depower = {
                let not_should = cg.fb.ins().bxor_imm(should, 1);
                cg.fb.ins().band(is_lit, not_should)
            };
            let depower_block = cg.fb.create_block();
            let lamp_rest = cg.fb.create_block();
            cg.fb
                .ins()
                .brif(depower, depower_block, &[], lamp_rest, &[]);
            cg.fb.switch_to_block(depower_block);
            cg.fb.seal_block(depower_block);
            let two = cg.c32(2);
            let normal = cg.c32(3);
            cg.emit_schedule(index, two, normal, host_grow);
            cg.fb.ins().jump(done, &[]);
            cg.fb.switch_to_block(lamp_rest);
            cg.fb.seal_block(lamp_rest);
            let power = {
                let not_lit = cg.fb.ins().bxor_imm(is_lit, 1);
                cg.fb.ins().band(not_lit, should)
            };
            let power_block = cg.fb.create_block();
            cg.fb.ins().brif(power, power_block, &[], done, &[]);
            cg.fb.switch_to_block(power_block);
            cg.fb.seal_block(power_block);
            cg.store_byte_imm(base, layout.powered, 1);
            cg.store_byte_imm(base, layout.changed, 1);
            cg.fb.ins().jump(done, &[]);

            // Trapdoor update: powered follows the input, no
            // downstream notification (mirrors update.rs).
            cg.fb.switch_to_block(trapdoor_block);
            cg.fb.seal_block(trapdoor_block);
            let should = cg.bool_input(base, layout.default_counts);
            let powered = cg.load_byte(base, layout.powered);
            let powered_bool = cg.is_nonzero(powered);
            let differs = cg.fb.ins().icmp(IntCC::NotEqual, should, powered_bool);
            let set_block = cg.fb.create_block();
            cg.fb.ins().brif(differs, set_block, &[], done, &[]);
            cg.fb.switch_to_block(set_block);
            cg.fb.seal_block(set_block);
            cg.store_byte(base, layout.powered, should);
            cg.store_byte_imm(base, layout.changed, 1);
            cg.fb.ins().jump(done, &[]);

            // Wire update: output_power follows the max input,
            // no powered change, no notification.
            cg.fb.switch_to_block(wire_block);
            cg.fb.seal_block(wire_block);
            let input = cg.max_input(base, layout.default_counts);
            let output = cg.load_byte(base, layout.output_power);
            let differs = cg.fb.ins().icmp(IntCC::NotEqual, input, output);
            let set_block = cg.fb.create_block();
            cg.fb.ins().brif(differs, set_block, &[], done, &[]);
            cg.fb.switch_to_block(set_block);
            cg.fb.seal_block(set_block);
            cg.store_byte(base, layout.output_power, input);
            cg.store_byte_imm(base, layout.changed, 1);
            cg.fb.ins().jump(done, &[]);

            // Sampled LUT1 update: function of the max input.
            cg.fb.switch_to_block(lut1_block);
            cg.fb.seal_block(lut1_block);
            {
                let input = cg.max_input(base, layout.default_counts);
                let lut_spec = cg.lut_spec_base(packed);
                let output = cg.lut_table_byte(lut_spec, input);
                let shadow = cg.shadow_base(packed);
                cg.emit_sampled_update(shadow, index, output, host_grow);
            }
            cg.fb.ins().jump(done, &[]);

            // Sampled LUT2 update: function of (default, side).
            cg.fb.switch_to_block(lut2_block);
            cg.fb.seal_block(lut2_block);
            {
                let input_a = cg.max_input(base, layout.default_counts);
                let input_b = cg.max_input(base, layout.side_counts);
                let table_index = {
                    let shifted = cg.fb.ins().ishl_imm(input_a, 4);
                    cg.fb.ins().iadd(shifted, input_b)
                };
                let lut_spec = cg.lut_spec_base(packed);
                let output = cg.lut_table_byte(lut_spec, table_index);
                let shadow = cg.shadow_base(packed);
                cg.emit_sampled_update(shadow, index, output, host_grow);
            }
            cg.fb.ins().jump(done, &[]);

            // Typed LUT slot update, mirroring
            // TypedLutState::update: same-group changes are
            // no-ops; otherwise the mixed-radix index moves
            // and the sampled function value is re-evaluated.
            cg.fb.switch_to_block(typed_block);
            cg.fb.seal_block(typed_block);
            {
                let lut_spec = cg.lut_spec_base(packed);
                let inputs = cg.load_u32(lut_spec, 24);
                let in_range = cg.fb.ins().icmp(IntCC::UnsignedLessThan, slot, inputs);
                let typed_body = cg.fb.create_block();
                cg.fb.ins().brif(in_range, typed_body, &[], done, &[]);
                cg.fb.switch_to_block(typed_body);
                cg.fb.seal_block(typed_body);
                let shadow = cg.shadow_base(packed);
                let group_ptr = cg.load_i64(lut_spec, 8);
                let group = {
                    let clamped = {
                        let over = cg
                            .fb
                            .ins()
                            .icmp_imm(IntCC::UnsignedGreaterThan, slot_value, 15);
                        let fifteen = cg.c32(15);
                        cg.fb.ins().select(over, fifteen, slot_value)
                    };
                    let slot64 = cg.fb.ins().uextend(types::I64, slot);
                    let row = cg.fb.ins().ishl_imm(slot64, 4);
                    let clamped64 = cg.fb.ins().uextend(types::I64, clamped);
                    let offset = cg.fb.ins().iadd(row, clamped64);
                    let addr = cg.fb.ins().iadd(group_ptr, offset);
                    let byte = cg.fb.ins().load(types::I8, MemFlags::trusted(), addr, 0);
                    cg.fb.ins().uextend(types::I32, byte)
                };
                let groups_off = std::mem::offset_of!(SampledShadow, typed_groups);
                let old_group = {
                    let slot64 = cg.fb.ins().uextend(types::I64, slot);
                    let base_addr = cg.fb.ins().iadd_imm(shadow, groups_off as i64);
                    let addr = cg.fb.ins().iadd(base_addr, slot64);
                    let byte = cg.fb.ins().load(types::I8, MemFlags::trusted(), addr, 0);
                    cg.fb.ins().uextend(types::I32, byte)
                };
                let changed = cg.fb.ins().icmp(IntCC::NotEqual, group, old_group);
                let apply_block = cg.fb.create_block();
                cg.fb.ins().brif(changed, apply_block, &[], done, &[]);
                cg.fb.switch_to_block(apply_block);
                cg.fb.seal_block(apply_block);
                let stride = {
                    let stride_ptr = cg.load_i64(lut_spec, 16);
                    let slot64 = cg.fb.ins().uextend(types::I64, slot);
                    let offset = cg.fb.ins().ishl_imm(slot64, 2);
                    let addr = cg.fb.ins().iadd(stride_ptr, offset);
                    cg.load_u32(addr, 0)
                };
                let index_off = std::mem::offset_of!(SampledShadow, typed_index);
                let current_index = cg.load_u32(shadow, index_off);
                let new_index = {
                    let old_part = cg.fb.ins().imul(old_group, stride);
                    let new_part = cg.fb.ins().imul(group, stride);
                    let diff = cg.fb.ins().isub(new_part, old_part);
                    cg.fb.ins().iadd(current_index, diff)
                };
                cg.store_u32(shadow, index_off, new_index);
                {
                    let slot64 = cg.fb.ins().uextend(types::I64, slot);
                    let base_addr = cg.fb.ins().iadd_imm(shadow, groups_off as i64);
                    let addr = cg.fb.ins().iadd(base_addr, slot64);
                    let byte = cg.fb.ins().ireduce(types::I8, group);
                    cg.fb.ins().store(MemFlags::trusted(), byte, addr, 0);
                }
                let output = cg.lut_table_byte(lut_spec, new_index);
                cg.emit_sampled_update(shadow, index, output, host_grow);
            }
            cg.fb.ins().jump(done, &[]);

            cg.fb.switch_to_block(done);
            cg.fb.seal_block(done);
            cg.fb.ins().return_(&[]);
            cg.fb.finalize();
        }
        module.define_function(update_id, &mut ctx).ok()?;
        module.clear_context(&mut ctx);
    }

    // ---- tick_node(ctx, pos)
    {
        let mut ctx = module.make_context();
        ctx.func.signature = sig_ctx_pos.clone();
        let mut fb_ctx = FunctionBuilderContext::new();
        {
            let mut fb = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
            let entry = fb.create_block();
            fb.append_block_params_for_function_params(entry);
            fb.switch_to_block(entry);
            fb.seal_block(entry);
            let params = fb.block_params(entry).to_vec();
            let host_grow: FuncRef = module.declare_func_in_func(host_grow_id, fb.func);
            let host_notify: FuncRef = module.declare_func_in_func(host_notify_id, fb.func);
            let update: FuncRef = module.declare_func_in_func(update_id, fb.func);
            let mut cg = Cg {
                fb,
                ctx: params[0],
                layout,
                spec_ptr,
                lut_ptr,
                track_activity,
            };
            let pos = params[1];
            let entry_ptr = cg.spec_entry(pos);
            let index = cg.spec_field(entry_ptr, 0);
            let packed = cg.spec_packed(entry_ptr);
            let kind = cg.packed_kind(packed);
            let counter_kind = cg.packed_counter_kind(packed);
            cg.inc_counter(ctx_off::TICK_NODES, counter_kind);
            cg.inc_node_u32(ctx_off::ACTIVITY, index, Some(0));
            let base = cg.node_base(index);
            cg.store_byte_imm(base, layout.pending_tick, 0);
            let done = cg.fb.create_block();
            let repeater_block = cg.fb.create_block();
            let torch_block = cg.fb.create_block();
            let comparator_block = cg.fb.create_block();
            let lamp_block = cg.fb.create_block();
            let trapdoor_block = cg.fb.create_block();
            let wire_block = cg.fb.create_block();
            let lut1_block = cg.fb.create_block();
            let lut2_block = cg.fb.create_block();
            let typed_block = cg.fb.create_block();
            cg.dispatch_kind(
                kind,
                &[
                    repeater_block,
                    torch_block,
                    comparator_block,
                    lamp_block,
                    trapdoor_block,
                    wire_block,
                    lut1_block,
                    lut2_block,
                    typed_block,
                ],
            );

            // Repeater tick, mirroring tick.rs.
            cg.fb.switch_to_block(repeater_block);
            cg.fb.seal_block(repeater_block);
            let locked = cg.load_byte(base, layout.locked);
            let is_locked = cg.is_nonzero(locked);
            let body = cg.fb.create_block();
            cg.fb.ins().brif(is_locked, done, &[], body, &[]);
            cg.fb.switch_to_block(body);
            cg.fb.seal_block(body);
            let should = cg.bool_input(base, layout.default_counts);
            let powered = cg.load_byte(base, layout.powered);
            let is_powered = cg.is_nonzero(powered);
            let depower = cg.fb.create_block();
            let power = cg.fb.create_block();
            cg.fb.ins().brif(is_powered, depower, &[], power, &[]);
            cg.fb.switch_to_block(depower);
            cg.fb.seal_block(depower);
            let depower_do = cg.fb.create_block();
            cg.fb.ins().brif(should, done, &[], depower_do, &[]);
            cg.fb.switch_to_block(depower_do);
            cg.fb.seal_block(depower_do);
            let zero = cg.c32(0);
            cg.emit_set_node(pos, zero, zero, update, host_notify, link_ptr);
            cg.fb.ins().jump(done, &[]);
            cg.fb.switch_to_block(power);
            cg.fb.seal_block(power);
            let extend = cg.fb.create_block();
            let power_do = cg.fb.create_block();
            cg.fb.ins().brif(should, power_do, &[], extend, &[]);
            cg.fb.switch_to_block(extend);
            cg.fb.seal_block(extend);
            let delay = cg.packed_delay(packed);
            let higher = cg.c32(1);
            cg.emit_schedule(index, delay, higher, host_grow);
            cg.fb.ins().jump(power_do, &[]);
            cg.fb.switch_to_block(power_do);
            cg.fb.seal_block(power_do);
            let one = cg.c32(1);
            let fifteen = cg.c32(15);
            cg.emit_set_node(pos, one, fifteen, update, host_notify, link_ptr);
            cg.fb.ins().jump(done, &[]);

            // Torch tick.
            cg.fb.switch_to_block(torch_block);
            cg.fb.seal_block(torch_block);
            let input = cg.bool_input(base, layout.default_counts);
            let should = cg.fb.ins().bxor_imm(input, 1);
            let powered = cg.load_byte(base, layout.powered);
            let powered_bool = cg.is_nonzero(powered);
            let differs = cg.fb.ins().icmp(IntCC::NotEqual, should, powered_bool);
            let do_block = cg.fb.create_block();
            cg.fb.ins().brif(differs, do_block, &[], done, &[]);
            cg.fb.switch_to_block(do_block);
            cg.fb.seal_block(do_block);
            let fifteen = cg.c32(15);
            let zero = cg.c32(0);
            let power = cg.fb.ins().select(should, fifteen, zero);
            let should32 = cg.fb.ins().uextend(types::I32, should);
            cg.emit_set_node(pos, should32, power, update, host_notify, link_ptr);
            cg.fb.ins().jump(done, &[]);

            // Comparator tick.
            cg.fb.switch_to_block(comparator_block);
            cg.fb.seal_block(comparator_block);
            let expected_value = cg.emit_expected(pos, index);
            let output = cg.load_byte(base, layout.output_power);
            let differs = cg.fb.ins().icmp(IntCC::NotEqual, expected_value, output);
            let do_block = cg.fb.create_block();
            cg.fb.ins().brif(differs, do_block, &[], done, &[]);
            cg.fb.switch_to_block(do_block);
            cg.fb.seal_block(do_block);
            let powered = cg.is_nonzero(expected_value);
            let powered32 = cg.fb.ins().uextend(types::I32, powered);
            cg.emit_set_node(
                pos,
                powered32,
                expected_value,
                update,
                host_notify,
                link_ptr,
            );
            cg.fb.ins().jump(done, &[]);

            // Lamp tick: depower if the input fell.
            cg.fb.switch_to_block(lamp_block);
            cg.fb.seal_block(lamp_block);
            let should = cg.bool_input(base, layout.default_counts);
            let powered = cg.load_byte(base, layout.powered);
            let is_powered = cg.is_nonzero(powered);
            let depower = {
                let not_should = cg.fb.ins().bxor_imm(should, 1);
                cg.fb.ins().band(is_powered, not_should)
            };
            let depower_block = cg.fb.create_block();
            cg.fb.ins().brif(depower, depower_block, &[], done, &[]);
            cg.fb.switch_to_block(depower_block);
            cg.fb.seal_block(depower_block);
            let zero = cg.c32(0);
            cg.emit_set_node(pos, zero, zero, update, host_notify, link_ptr);
            cg.fb.ins().jump(done, &[]);

            // Trapdoor/wire ticks do nothing beyond the
            // prologue (pending clear + counters), mirroring
            // tick.rs's fallthrough arm.
            cg.fb.switch_to_block(trapdoor_block);
            cg.fb.seal_block(trapdoor_block);
            cg.fb.ins().jump(done, &[]);
            cg.fb.switch_to_block(wire_block);
            cg.fb.seal_block(wire_block);
            cg.fb.ins().jump(done, &[]);

            // Sampled LUT ticks: sample the function value,
            // deliver due entries, notify on output change
            // (schedules are emitted before the notification,
            // mirroring tick.rs).
            cg.fb.switch_to_block(lut1_block);
            cg.fb.seal_block(lut1_block);
            {
                let input = cg.max_input(base, layout.default_counts);
                let lut_spec = cg.lut_spec_base(packed);
                let sampled_output = cg.lut_table_byte(lut_spec, input);
                let shadow = cg.shadow_base(packed);
                let new_strength = cg.emit_sampled_tick(shadow, index, sampled_output, host_grow);
                let output = cg.load_byte(base, layout.output_power);
                let differs = cg.fb.ins().icmp(IntCC::NotEqual, new_strength, output);
                let set_block = cg.fb.create_block();
                cg.fb.ins().brif(differs, set_block, &[], done, &[]);
                cg.fb.switch_to_block(set_block);
                cg.fb.seal_block(set_block);
                let powered = cg.is_nonzero(new_strength);
                let powered32 = cg.fb.ins().uextend(types::I32, powered);
                cg.emit_set_node(pos, powered32, new_strength, update, host_notify, link_ptr);
            }
            cg.fb.ins().jump(done, &[]);

            cg.fb.switch_to_block(lut2_block);
            cg.fb.seal_block(lut2_block);
            {
                let input_a = cg.max_input(base, layout.default_counts);
                let input_b = cg.max_input(base, layout.side_counts);
                let table_index = {
                    let shifted = cg.fb.ins().ishl_imm(input_a, 4);
                    cg.fb.ins().iadd(shifted, input_b)
                };
                let lut_spec = cg.lut_spec_base(packed);
                let sampled_output = cg.lut_table_byte(lut_spec, table_index);
                let shadow = cg.shadow_base(packed);
                let new_strength = cg.emit_sampled_tick(shadow, index, sampled_output, host_grow);
                let output = cg.load_byte(base, layout.output_power);
                let differs = cg.fb.ins().icmp(IntCC::NotEqual, new_strength, output);
                let set_block = cg.fb.create_block();
                cg.fb.ins().brif(differs, set_block, &[], done, &[]);
                cg.fb.switch_to_block(set_block);
                cg.fb.seal_block(set_block);
                let powered = cg.is_nonzero(new_strength);
                let powered32 = cg.fb.ins().uextend(types::I32, powered);
                cg.emit_set_node(pos, powered32, new_strength, update, host_notify, link_ptr);
            }
            cg.fb.ins().jump(done, &[]);

            cg.fb.switch_to_block(typed_block);
            cg.fb.seal_block(typed_block);
            {
                let lut_spec = cg.lut_spec_base(packed);
                let shadow = cg.shadow_base(packed);
                let current_index =
                    cg.load_u32(shadow, std::mem::offset_of!(SampledShadow, typed_index));
                let sampled_output = cg.lut_table_byte(lut_spec, current_index);
                let new_strength = cg.emit_sampled_tick(shadow, index, sampled_output, host_grow);
                let output = cg.load_byte(base, layout.output_power);
                let differs = cg.fb.ins().icmp(IntCC::NotEqual, new_strength, output);
                let set_block = cg.fb.create_block();
                cg.fb.ins().brif(differs, set_block, &[], done, &[]);
                cg.fb.switch_to_block(set_block);
                cg.fb.seal_block(set_block);
                let powered = cg.is_nonzero(new_strength);
                let powered32 = cg.fb.ins().uextend(types::I32, powered);
                cg.emit_set_node(pos, powered32, new_strength, update, host_notify, link_ptr);
            }
            cg.fb.ins().jump(done, &[]);

            cg.fb.switch_to_block(done);
            cg.fb.seal_block(done);
            cg.fb.ins().return_(&[]);
            cg.fb.finalize();
        }
        module.define_function(tick_id, &mut ctx).ok()?;
        module.clear_context(&mut ctx);
    }

    // ---- main(ctx, mode, arg)
    {
        let mut ctx = module.make_context();
        ctx.func.signature = sig_main.clone();
        let mut fb_ctx = FunctionBuilderContext::new();
        {
            let mut fb = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
            let entry = fb.create_block();
            fb.append_block_params_for_function_params(entry);
            fb.switch_to_block(entry);
            fb.seal_block(entry);
            let params = fb.block_params(entry).to_vec();
            let (ctx_value, mode, arg) = (params[0], params[1], params[2]);
            let host_tick: FuncRef = module.declare_func_in_func(host_tick_id, fb.func);
            let update: FuncRef = module.declare_func_in_func(update_id, fb.func);
            let tick_node: FuncRef = module.declare_func_in_func(tick_id, fb.func);
            let done = fb.create_block();
            let is_tick = fb.ins().icmp_imm(IntCC::Equal, mode, 0);
            let eval_block = fb.create_block();
            let tick_block = fb.create_block();
            fb.ins().brif(is_tick, tick_block, &[], eval_block, &[]);

            // Modes 1/2: boundary update. The host passes the
            // segment position directly (mode 2 packs typed
            // slot/value above it); no dispatch search.
            fb.switch_to_block(eval_block);
            fb.seal_block(eval_block);
            let arg32 = fb.ins().ireduce(types::I32, arg);
            let slot = {
                let shifted = fb.ins().ushr_imm(arg, 32);
                let masked = fb.ins().band_imm(shifted, 0xff);
                fb.ins().ireduce(types::I32, masked)
            };
            let value = {
                let shifted = fb.ins().ushr_imm(arg, 40);
                let masked = fb.ins().band_imm(shifted, 0xff);
                fb.ins().ireduce(types::I32, masked)
            };
            fb.ins().call(update, &[ctx_value, arg32, slot, value]);
            fb.ins().jump(done, &[]);

            // Mode 0: the host partitioned the queue into
            // priority order, so one scan in entry order is
            // exact priority/schedule order. Segment dispatch
            // is one position-table load per entry.
            fb.switch_to_block(tick_block);
            fb.seal_block(tick_block);
            let queue = fb
                .ins()
                .load(types::I64, MemFlags::trusted(), ctx_value, ctx_off::QUEUE);
            let queue_len = fb.ins().load(
                types::I64,
                MemFlags::trusted(),
                ctx_value,
                ctx_off::QUEUE_LEN,
            );
            let position = fb.ins().load(
                types::I64,
                MemFlags::trusted(),
                ctx_value,
                ctx_off::POSITION,
            );
            let header = fb.create_block();
            let index = fb.append_block_param(header, types::I64);
            let body = fb.create_block();
            let increment = fb.create_block();
            let zero = fb.ins().iconst(types::I64, 0);
            fb.ins().jump(header, &[zero]);
            fb.switch_to_block(header);
            let exhausted = fb
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, index, queue_len);
            fb.ins().brif(exhausted, done, &[], body, &[]);
            fb.switch_to_block(body);
            fb.seal_block(body);
            let entry_addr = {
                let offset = fb.ins().ishl_imm(index, 2);
                fb.ins().iadd(queue, offset)
            };
            let entry = fb
                .ins()
                .load(types::I32, MemFlags::trusted(), entry_addr, 0);
            let node = fb.ins().ushr_imm(entry, 2);
            let pos_addr = {
                let node64 = fb.ins().uextend(types::I64, node);
                let offset = fb.ins().ishl_imm(node64, 2);
                fb.ins().iadd(position, offset)
            };
            let pos = fb.ins().load(types::I32, MemFlags::trusted(), pos_addr, 0);
            let in_segment = fb.ins().icmp_imm(IntCC::SignedGreaterThanOrEqual, pos, 0);
            let segment_block = fb.create_block();
            let host_block = fb.create_block();
            fb.ins()
                .brif(in_segment, segment_block, &[], host_block, &[]);
            fb.switch_to_block(segment_block);
            fb.seal_block(segment_block);
            fb.ins().call(tick_node, &[ctx_value, pos]);
            fb.ins().jump(increment, &[]);
            fb.switch_to_block(host_block);
            fb.seal_block(host_block);
            let priority = fb.ins().band_imm(entry, 0b11);
            fb.ins().call(host_tick, &[ctx_value, node, priority]);
            fb.ins().jump(increment, &[]);
            fb.switch_to_block(increment);
            fb.seal_block(increment);
            let incremented = fb.ins().iadd_imm(index, 1);
            fb.ins().jump(header, &[incremented]);
            fb.seal_block(header);
            fb.switch_to_block(done);
            fb.seal_block(done);
            fb.ins().return_(&[]);
            fb.finalize();
        }
        module.define_function(main_id, &mut ctx).ok()?;
        module.clear_context(&mut ctx);
    }
    module.finalize_definitions().ok()?;
    let ptr = module.get_finalized_function(main_id);
    // Keep the code alive for the process lifetime (bounded by
    // CACHE_CAP for cached entries; uncached compilations are
    // one per backend compile).
    Box::leak(Box::new(module));
    // SAFETY: the finalized function matches the JitFn signature.
    Some(unsafe { std::mem::transmute::<*const u8, JitFn>(ptr) })
}
