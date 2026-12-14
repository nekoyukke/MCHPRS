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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
}

impl JitKind {
    /// Largest schedule delay this kind can emit.
    pub fn max_delay(self) -> usize {
        match self {
            JitKind::Repeater { delay, .. } => (delay as usize).clamp(1, 63),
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

/// Shared context passed to compiled code. All pointers are
/// valid only for the duration of one call (or one boundary
/// evaluation); the host rebuilds this every tick.
#[repr(C)]
pub struct JitCtx {
    pub nodes: *mut u8,
    pub queue: *const u32,
    pub queue_len: u64,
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
    /// Opaque host pointer (the backend) for callbacks.
    pub host: *mut c_void,
    /// Bitmask of queue slots compiled code appended to since
    /// the host last synchronized them into the scheduler
    /// `Vec`s. Lets host callbacks skip slot synchronization
    /// when nothing was appended.
    pub dirty_mask: u64,
}

// Field offsets inside JitCtx, baked into compiled code.
mod ctx_off {
    use super::JitCtx;
    pub const NODES: i32 = std::mem::offset_of!(JitCtx, nodes) as i32;
    pub const QUEUE: i32 = std::mem::offset_of!(JitCtx, queue) as i32;
    pub const QUEUE_LEN: i32 = std::mem::offset_of!(JitCtx, queue_len) as i32;
    pub const SLOTS: i32 = std::mem::offset_of!(JitCtx, slots) as i32;
    pub const SCHED_POS: i32 = std::mem::offset_of!(JitCtx, sched_pos) as i32;
    pub const PENDING: i32 = std::mem::offset_of!(JitCtx, pending) as i32;
    pub const PUSHES: i32 = std::mem::offset_of!(JitCtx, pushes) as i32;
    pub const TICK_NODES: i32 = std::mem::offset_of!(JitCtx, tick_nodes) as i32;
    pub const UPDATES: i32 = std::mem::offset_of!(JitCtx, updates) as i32;
    pub const NOTIFICATIONS: i32 = std::mem::offset_of!(JitCtx, notifications) as i32;
    pub const ACTIVITY: i32 = std::mem::offset_of!(JitCtx, activity) as i32;
    pub const PUSHES_BY_NODE: i32 = std::mem::offset_of!(JitCtx, pushes_by_node) as i32;
    pub const DIRTY_MASK: i32 = std::mem::offset_of!(JitCtx, dirty_mask) as i32;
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
    /// Append a packed scheduler entry to a full queue slot.
    /// Pending/push counters are already incremented by
    /// compiled code.
    pub type GrowFn = unsafe extern "C" fn(*mut JitCtx, u32, u32);
}

/// Entry point: mode 0 = drive one tick over `ctx.queue`;
/// mode 1 = run the update decision for segment node `arg`
/// (input counts already maintained by the host).
pub type JitFn = unsafe extern "C" fn(*mut JitCtx, u64, u64);

#[derive(Clone)]
pub struct CompiledSegments {
    pub func: JitFn,
    /// Backend node indices in all segments.
    pub nodes: Vec<usize>,
    /// Backend node index -> position in `nodes`, -1 if absent.
    pub position: Vec<i32>,
    pub segments: usize,
    pub max_delay: usize,
    /// Upper bound on native schedules per tick, used to
    /// pre-reserve scheduler queue capacity.
    pub reserve: usize,
    pub compile_time: Duration,
}

impl CompiledSegments {
    /// Drive one tick. The host must have filled `ctx` (queue,
    /// slots, counters) and synchronizes queue slots afterwards.
    ///
    /// # Safety
    /// `ctx` must point at live backend state matching the
    /// layout and node indices this code was compiled for.
    pub unsafe fn run_tick(&self, ctx: *mut JitCtx) {
        unsafe { (self.func)(ctx, 0, 0) }
    }

    /// Run one segment node's update decision.
    ///
    /// # Safety
    /// Same requirements as `run_tick`; `node` must be a
    /// segment node.
    pub unsafe fn eval_update(&self, ctx: *mut JitCtx, node: usize) {
        unsafe { (self.func)(ctx, 1, node as u64) }
    }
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
    let key = structural_hash(&segments, &layout);
    let (func, compile_time) = match cache().lock().ok().and_then(|c| c.get(&key).copied()) {
        Some(hit) => hit,
        None => {
            let start = Instant::now();
            let func = codegen(&segments, &layout, host_tick, host_notify, host_grow)?;
            let compile_time = start.elapsed();
            if let Ok(mut cache) = cache().lock()
                && cache.len() < CACHE_CAP
            {
                cache.insert(key, (func, compile_time));
            }
            (func, compile_time)
        }
    };
    let mut position = vec![-1i32; nodes.iter().max().map(|max| max + 1).unwrap_or(0)];
    for (pos, index) in nodes.iter().enumerate() {
        position[*index] = pos as i32;
    }
    let max_delay = segments
        .iter()
        .flat_map(|segment| segment.iter())
        .map(|node| node.kind.max_delay())
        .max()
        .unwrap_or(1);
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
    pub fn spawn(
        segments: Vec<Vec<JitNodeSpec>>,
        layout: NodeLayout,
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
    host_tick: host::TickFn,
    host_notify: host::NotifyFn,
    host_grow: host::GrowFn,
) -> Option<JitFn> {
    use cranelift_codegen::ir::condcodes::IntCC;
    use cranelift_codegen::ir::{types, AbiParam, FuncRef, InstBuilder, MemFlags, Value};
    use cranelift_codegen::settings::{self, Configurable};
    use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Switch};
    use cranelift_jit::{JITBuilder, JITModule};
    use cranelift_module::{Linkage, Module};

    // Compact code generation: one shared tick function, one
    // shared update function, one shared set_node/schedule/
    // expected helper, all driven by leaked spec/link tables.
    // Unrolling per node and per link (the first version)
    // produced hundreds of KB of code for a 128-node segment
    // and lost to instruction-cache pressure; the table-driven
    // form is a few KB regardless of segment size.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SpecEntry {
        index: u32,
        kind: u32, // 0 repeater, 1 torch, 2 comparator
        delay: u32,
        facing: u32,
        far: i32,  // -1 = none
        mode: u32, // comparator: 0 compare, 1 subtract
        link_start: u32,
        link_count: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct LinkEntry {
        target: u32,
        distance: u32,
        side: u32,
        target_kind: u32,
        target_pos: i32, // -1 = external
        _pad: u32,
    }
    let nodes: Vec<&JitNodeSpec> = segments.iter().flat_map(|s| s.iter()).collect();
    let position: HashMap<usize, usize> = nodes
        .iter()
        .enumerate()
        .map(|(pos, node)| (node.index, pos))
        .collect();
    let mut spec_table: Vec<SpecEntry> = Vec::new();
    let mut link_table: Vec<LinkEntry> = Vec::new();
    for spec in &nodes {
        let link_start = link_table.len() as u32;
        for link in &spec.links {
            link_table.push(LinkEntry {
                target: link.target as u32,
                distance: link.distance as u32,
                side: link.side as u32,
                target_kind: link.target_kind as u32,
                target_pos: if link.target_in_segment {
                    position[&link.target] as i32
                } else {
                    -1
                },
                _pad: 0,
            });
        }
        let (kind, delay, facing, far, mode) = match spec.kind {
            JitKind::Repeater {
                delay,
                facing_diode,
            } => (0, delay as u32, facing_diode as u32, -1, 0),
            JitKind::Torch => (1, 1, 0, -1, 0),
            JitKind::Comparator {
                mode,
                far,
                facing_diode,
            } => (
                2,
                1,
                facing_diode as u32,
                far.map(|far| far as i32).unwrap_or(-1),
                match mode {
                    ComparatorMode::Compare => 0,
                    ComparatorMode::Subtract => 1,
                },
            ),
        };
        spec_table.push(SpecEntry {
            index: spec.index as u32,
            kind,
            delay,
            facing,
            far,
            mode,
            link_start,
            link_count: spec.links.len() as u32,
        });
    }
    // Leaked for the process lifetime, like the module itself;
    // bounded by the compile cache for repeated structures.
    let spec_ptr = Box::leak(spec_table.into_boxed_slice()).as_ptr() as i64;
    let link_ptr = Box::leak(link_table.into_boxed_slice()).as_ptr() as i64;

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
    let update_id = declare(&mut module, "jit_update", Linkage::Local, &sig_ctx_pos)?;
    let tick_id = declare(&mut module, "jit_tick_node", Linkage::Local, &sig_ctx_pos)?;
    let main_id = declare(&mut module, "jit_tick_loop", Linkage::Export, &sig_main)?;

    struct Cg<'a> {
        fb: FunctionBuilder<'a>,
        ctx: Value,
        layout: &'a NodeLayout,
        spec_ptr: i64,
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
            let offset = {
                let stride = self.c64(32);
                self.fb.ins().imul(pos64, stride)
            };
            self.fb.ins().iadd(table, offset)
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
            // Descending scan with early exit, like the
            // interpreter's rposition.
            let done = self.fb.create_block();
            let result = self.fb.append_block_param(done, types::I32);
            for ss in (1..=15usize).rev() {
                let count = self.fb.ins().load(
                    types::I16,
                    MemFlags::trusted(),
                    base,
                    (counts_offset + ss * 2) as i32,
                );
                let count = self.fb.ins().uextend(types::I32, count);
                let nonzero = self.fb.ins().icmp_imm(IntCC::NotEqual, count, 0);
                let next = self.fb.create_block();
                let ss_value = self.c32(ss as i64);
                self.fb.ins().brif(nonzero, done, &[ss_value], next, &[]);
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
            let far = self.spec_field(entry_ptr, 16);
            let mode = self.spec_field(entry_ptr, 20);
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
            let link_start = self.spec_field(entry_ptr, 24);
            let link_count = self.spec_field(entry_ptr, 28);
            let base = self.node_base(index);
            let old_power = self.load_byte(base, self.layout.output_power);
            let changed_power = self.fb.ins().icmp(IntCC::NotEqual, old_power, new_power);
            let bump_block = self.fb.create_block();
            let after_bump = self.fb.create_block();
            self.fb
                .ins()
                .brif(changed_power, bump_block, &[], after_bump, &[]);
            self.fb.switch_to_block(bump_block);
            self.fb.seal_block(bump_block);
            self.inc_node_u32(ctx_off::ACTIVITY, index, Some(2));
            self.fb.ins().jump(after_bump, &[]);
            self.fb.switch_to_block(after_bump);
            self.fb.seal_block(after_bump);
            self.store_byte_imm(base, self.layout.changed, 1);
            self.store_byte(base, self.layout.powered, powered);
            self.store_byte(base, self.layout.output_power, new_power);
            let notifications_ptr = self.ctx_ptr(ctx_off::NOTIFICATIONS);
            let updates_ptr = self.ctx_ptr(ctx_off::UPDATES);
            let links_base = self.c64(link_ptr);
            // Loop over forward links in order.
            let header = self.fb.create_block();
            let i = self.fb.append_block_param(header, types::I32);
            let body = self.fb.create_block();
            let increment = self.fb.create_block();
            let done = self.fb.create_block();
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
            self.inc_counter_at(notifications_ptr, zero);
            let link_entry = {
                let link_index = self.fb.ins().iadd(link_start, i);
                let link_index64 = self.fb.ins().uextend(types::I64, link_index);
                let stride = self.c64(24);
                let offset = self.fb.ins().imul(link_index64, stride);
                self.fb.ins().iadd(links_base, offset)
            };
            let target = self.spec_field(link_entry, 0);
            let distance = self.spec_field(link_entry, 4);
            let side = self.spec_field(link_entry, 8);
            let target_kind = self.spec_field(link_entry, 12);
            let target_pos = self.spec_field(link_entry, 16);
            let is_segment = self
                .fb
                .ins()
                .icmp_imm(IntCC::SignedGreaterThanOrEqual, target_pos, 0);
            let segment_block = self.fb.create_block();
            let external_block = self.fb.create_block();
            self.fb
                .ins()
                .brif(is_segment, segment_block, &[], external_block, &[]);

            // Segment target: decay, count maintenance, update.
            self.fb.switch_to_block(segment_block);
            self.fb.seal_block(segment_block);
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
            // pending; skip the call in that common case
            // (repeaters still need locking maintenance).
            let pending = self.load_byte(target_base, self.layout.pending_tick);
            let skip = {
                let is_pending = self.is_nonzero(pending);
                let not_repeater = self.fb.ins().icmp_imm(IntCC::NotEqual, target_kind, 0);
                self.fb.ins().band(is_pending, not_repeater)
            };
            let call_block = self.fb.create_block();
            self.fb.ins().brif(skip, increment, &[], call_block, &[]);
            self.fb.switch_to_block(call_block);
            self.fb.seal_block(call_block);
            let ctx_value = self.ctx;
            self.fb.ins().call(update, &[ctx_value, target_pos]);
            self.fb.ins().jump(increment, &[]);

            // External target: host callback (skipped when the
            // output did not change, matching set_node).
            self.fb.switch_to_block(external_block);
            self.fb.seal_block(external_block);
            let same = self.fb.ins().icmp(IntCC::Equal, old_power, new_power);
            let call_block = self.fb.create_block();
            self.fb.ins().brif(same, increment, &[], call_block, &[]);
            self.fb.switch_to_block(call_block);
            self.fb.seal_block(call_block);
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

    // ---- update(ctx, pos)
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
            let mut cg = Cg {
                fb,
                ctx: params[0],
                layout,
                spec_ptr,
            };
            let pos = params[1];
            let entry_ptr = cg.spec_entry(pos);
            let index = cg.spec_field(entry_ptr, 0);
            let kind = cg.spec_field(entry_ptr, 4);
            let base = cg.node_base(index);
            let done = cg.fb.create_block();
            let repeater_block = cg.fb.create_block();
            let torch_block = cg.fb.create_block();
            let comparator_block = cg.fb.create_block();
            let is_repeater = cg.fb.ins().icmp_imm(IntCC::Equal, kind, 0);
            let not_repeater = cg.fb.create_block();
            cg.fb
                .ins()
                .brif(is_repeater, repeater_block, &[], not_repeater, &[]);
            cg.fb.switch_to_block(not_repeater);
            cg.fb.seal_block(not_repeater);
            let is_torch = cg.fb.ins().icmp_imm(IntCC::Equal, kind, 1);
            cg.fb
                .ins()
                .brif(is_torch, torch_block, &[], comparator_block, &[]);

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
            let delay = cg.spec_field(entry_ptr, 8);
            let facing = cg.spec_field(entry_ptr, 12);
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
            let facing = cg.spec_field(entry_ptr, 12);
            let priority = {
                let facing_bool = cg.is_nonzero(facing);
                let high = cg.c32(2);
                let normal = cg.c32(3);
                cg.fb.ins().select(facing_bool, high, normal)
            };
            let one = cg.c32(1);
            cg.emit_schedule(index, one, priority, host_grow);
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
            };
            let pos = params[1];
            let entry_ptr = cg.spec_entry(pos);
            let index = cg.spec_field(entry_ptr, 0);
            let kind = cg.spec_field(entry_ptr, 4);
            cg.inc_counter(ctx_off::TICK_NODES, kind);
            cg.inc_node_u32(ctx_off::ACTIVITY, index, Some(0));
            let base = cg.node_base(index);
            cg.store_byte_imm(base, layout.pending_tick, 0);
            let done = cg.fb.create_block();
            let repeater_block = cg.fb.create_block();
            let torch_block = cg.fb.create_block();
            let comparator_block = cg.fb.create_block();
            let is_repeater = cg.fb.ins().icmp_imm(IntCC::Equal, kind, 0);
            let not_repeater = cg.fb.create_block();
            cg.fb
                .ins()
                .brif(is_repeater, repeater_block, &[], not_repeater, &[]);
            cg.fb.switch_to_block(not_repeater);
            cg.fb.seal_block(not_repeater);
            let is_torch = cg.fb.ins().icmp_imm(IntCC::Equal, kind, 1);
            cg.fb
                .ins()
                .brif(is_torch, torch_block, &[], comparator_block, &[]);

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
            let delay = cg.spec_field(entry_ptr, 8);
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
            let is_eval = fb.ins().icmp_imm(IntCC::NotEqual, mode, 0);
            let eval_block = fb.create_block();
            let tick_block = fb.create_block();
            fb.ins().brif(is_eval, eval_block, &[], tick_block, &[]);

            // Mode 1: dispatch to the shared update function.
            fb.switch_to_block(eval_block);
            fb.seal_block(eval_block);
            let arg32 = fb.ins().ireduce(types::I32, arg);
            let mut switch = Switch::new();
            let eval_blocks: Vec<_> = nodes.iter().map(|_| fb.create_block()).collect();
            for (spec, block) in nodes.iter().zip(eval_blocks.iter()) {
                switch.set_entry(spec.index as u128, *block);
            }
            switch.emit(&mut fb, arg32, done);
            for (pos, block) in eval_blocks.iter().enumerate() {
                fb.switch_to_block(*block);
                fb.seal_block(*block);
                let pos_value = fb.ins().iconst(types::I32, pos as i64);
                fb.ins().call(update, &[ctx_value, pos_value]);
                fb.ins().jump(done, &[]);
            }

            // Mode 0: priority-major queue scan, schedule order
            // within a priority, exactly like `Queues::drain_each`.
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
            for priority in 0..4i64 {
                let header = fb.create_block();
                let index = fb.append_block_param(header, types::I64);
                let body = fb.create_block();
                let increment = fb.create_block();
                let next_priority = fb.create_block();
                let zero = fb.ins().iconst(types::I64, 0);
                fb.ins().jump(header, &[zero]);
                fb.switch_to_block(header);
                let exhausted = fb
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, index, queue_len);
                fb.ins().brif(exhausted, next_priority, &[], body, &[]);
                fb.switch_to_block(body);
                fb.seal_block(body);
                let entry_addr = {
                    let offset = fb.ins().ishl_imm(index, 2);
                    fb.ins().iadd(queue, offset)
                };
                let entry = fb
                    .ins()
                    .load(types::I32, MemFlags::trusted(), entry_addr, 0);
                let entry_priority = fb.ins().band_imm(entry, 0b11);
                let matches = fb.ins().icmp_imm(IntCC::Equal, entry_priority, priority);
                let dispatch = fb.create_block();
                fb.ins().brif(matches, dispatch, &[], increment, &[]);
                fb.switch_to_block(dispatch);
                fb.seal_block(dispatch);
                let node = fb.ins().ushr_imm(entry, 2);
                let mut switch = Switch::new();
                let node_blocks: Vec<_> = nodes.iter().map(|_| fb.create_block()).collect();
                for (spec, block) in nodes.iter().zip(node_blocks.iter()) {
                    switch.set_entry(spec.index as u128, *block);
                }
                let host_block = fb.create_block();
                switch.emit(&mut fb, node, host_block);
                for (pos, block) in node_blocks.iter().enumerate() {
                    fb.switch_to_block(*block);
                    fb.seal_block(*block);
                    let pos_value = fb.ins().iconst(types::I32, pos as i64);
                    fb.ins().call(tick_node, &[ctx_value, pos_value]);
                    fb.ins().jump(increment, &[]);
                }
                fb.switch_to_block(host_block);
                fb.seal_block(host_block);
                let priority_value = fb.ins().iconst(types::I32, priority);
                fb.ins().call(host_tick, &[ctx_value, node, priority_value]);
                fb.ins().jump(increment, &[]);
                fb.switch_to_block(increment);
                fb.seal_block(increment);
                let incremented = fb.ins().iadd_imm(index, 1);
                fb.ins().jump(header, &[incremented]);
                fb.seal_block(header);
                fb.switch_to_block(next_priority);
                fb.seal_block(next_priority);
            }
            fb.ins().jump(done, &[]);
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
