pub mod analog_formula;
pub mod backend;
pub mod compile_graph;
pub mod passes;
pub mod ril;
pub mod signal_type;
pub mod string_replacer;
pub mod task_monitor;

use backend::{BackendDispatcher, JITBackend};
use mchprs_blocks::blocks::Block;
use mchprs_blocks::BlockPos;
use mchprs_world::{for_each_block_mut_optimized, TickEntry, World};
use std::sync::Arc;
use std::time::Instant;
use tracing::{debug, error, trace, warn};

pub use task_monitor::TaskMonitor;

use crate::{compile_graph::CompileGraph, passes::PassRegistry};

fn block_powered_mut(block: &mut Block) -> Option<&mut bool> {
    Some(match block {
        Block::Comparator(comparator) => &mut comparator.powered,
        Block::RedstoneTorch { lit } => lit,
        Block::RedstoneWallTorch { lit, .. } => lit,
        Block::Repeater(repeater) => &mut repeater.powered,
        Block::Lever { powered, .. } => powered,
        Block::StoneButton { powered, .. } => powered,
        Block::RedstoneLamp { lit } => lit,
        Block::IronTrapdoor { powered, .. } => powered,
        Block::NoteBlock { powered, .. } => powered,
        _ => return block.get_pressure_plate_powered(),
    })
}

/// Limits for n-input LUT abstraction. Table size is determined by
/// the input type partitions (analog 16^n, Bool 2^n, 4NumSys 4^n
/// entries), so the entry cap is the main knob: the default 256
/// entries is the measured sweet spot (analog 2 inputs, Bool 6-8
/// inputs, 4-value 4 inputs) where enumeration compile cost and
/// table cache footprint stay small. Larger tables fold bigger
/// cones but enumeration cost grows with entries x interior size
/// and real circuits usually decompose into smaller cones anyway.
/// Server-configurable (see `redpiler_lut_max_entries` etc. in
/// Config.toml); deliberately not player-settable via compile
/// flags, since a huge cap would let a player make compilation
/// enumerate enormous tables.
#[derive(PartialEq, Eq, Debug, Clone, Copy)]
pub struct LutLimits {
    /// Maximum table entries for one LUT (default 256).
    pub max_entries: usize,
    /// Maximum inputs for a typed (partition) LUT (default 8:
    /// 8 Bool inputs are 256 entries, the same table size as a
    /// 2-input analog LUT, and address decoders / ROMs need the
    /// full byte; the entry cap still bounds the table).
    pub max_inputs: usize,
    /// Automatic cone detection: minimum interior nodes (default 4;
    /// smaller cones do not pay off the sampled-LUT fixed cost).
    pub auto_cone_min_nodes: usize,
    /// Automatic cone detection: maximum interior nodes (default
    /// 1024; bounds enumeration compile cost).
    pub auto_cone_max_nodes: usize,
    /// Automatic cone detection: maximum outputs (default 32, so a
    /// 5-bit address decoder's 32 one-hot lines can fold; the
    /// profitability gate still decides whether it should).
    pub auto_cone_max_outputs: usize,
    /// Profitability gate: an unmarked fold (analog layer,
    /// automatic cone, loop ring) only happens when the estimated
    /// event cost after folding is at most
    /// `(1000 - profit_min_saving_per_mille) / 1000` of the
    /// estimated cost before. Folding replaces many cheap node
    /// events with fewer, more expensive abstraction events; when
    /// the event count barely drops (many taps, a quiet ring, a
    /// cone with almost as many outputs as interior nodes) the
    /// fold loses and is skipped. Marker-delimited folds are the
    /// user's explicit boundary choice and bypass the gate.
    /// Default 100 (require an estimated 10% saving); 0 folds
    /// whenever the estimate does not get worse.
    pub profit_min_saving_per_mille: usize,
    /// Marker-delimited adder folding: maximum input combinations
    /// enumerated for verification (default 131072 = 2^17, an
    /// 8-bit adder's A/B/cin). Enumeration is bit-parallel, so
    /// this bounds compile time, not table size (the adder node
    /// stores no table).
    pub adder_max_combinations: usize,
    /// Abstraction search budget in milliseconds (default 1000).
    /// A deterministic work budget derived from this value plus
    /// a wall-clock deadline bound cone detection on huge
    /// plots; exhausting either only stops further folding, so
    /// equivalence is preserved. Server-configurable as
    /// `redpiler_abstract_budget_ms`; not a player flag.
    pub abstract_budget_ms: u64,
}

impl Default for LutLimits {
    fn default() -> Self {
        LutLimits {
            max_entries: 256,
            max_inputs: 8,
            auto_cone_min_nodes: 4,
            auto_cone_max_nodes: 1024,
            auto_cone_max_outputs: 32,
            profit_min_saving_per_mille: 100,
            adder_max_combinations: 131_072,
            abstract_budget_ms: 1000,
        }
    }
}

impl LutLimits {
    /// Clamp to safe ranges: 0 or absurd values from config cannot
    /// disable the 1-input layer LUT (16 entries), force unbounded
    /// enumeration, or make the auto-cone thresholds incoherent.
    /// Equivalence is preserved for every value; only how much
    /// folds changes.
    pub fn sanitized(self) -> LutLimits {
        let max_entries = self.max_entries.clamp(16, 4096);
        let max_inputs = self.max_inputs.clamp(2, 8);
        let auto_cone_min_nodes = self.auto_cone_min_nodes.clamp(2, 64);
        let auto_cone_max_nodes = self.auto_cone_max_nodes.clamp(auto_cone_min_nodes, 8192);
        LutLimits {
            max_entries,
            max_inputs,
            auto_cone_min_nodes,
            auto_cone_max_nodes,
            auto_cone_max_outputs: self.auto_cone_max_outputs.clamp(1, 64),
            // 900 per mille (require a 90% estimated saving) is
            // already "almost never fold"; beyond that the gate
            // would just be a broken-looking abstraction switch.
            // `usize::MAX` is the gate-disabled sentinel (a
            // negative server-config value).
            profit_min_saving_per_mille: if self.profit_min_saving_per_mille == usize::MAX {
                usize::MAX
            } else {
                self.profit_min_saving_per_mille.min(900)
            },
            adder_max_combinations: self.adder_max_combinations.clamp(16, 1_048_576),
            abstract_budget_ms: if self.abstract_budget_ms == 0 {
                1000
            } else {
                self.abstract_budget_ms.clamp(10, 60_000)
            },
        }
    }

    /// The profitability gate itself: `new_cost` and `old_cost`
    /// are estimated event costs in the same arbitrary units
    /// (see the passes for how each fold estimates them). Costs
    /// are scaled by 1000 internally so small folds keep
    /// resolution; a zero old cost never folds.
    pub fn profitable(&self, old_cost: u64, new_cost: u64) -> bool {
        let saving = self.sanitized().profit_min_saving_per_mille;
        if saving == usize::MAX {
            return true;
        }
        let saving = saving as u64;
        old_cost > 0 && new_cost.saturating_mul(1000) <= old_cost.saturating_mul(1000 - saving)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_config_values(
        max_entries: i64,
        max_inputs: i64,
        auto_cone_min_nodes: i64,
        auto_cone_max_nodes: i64,
        auto_cone_max_outputs: i64,
        profit_min_saving_per_mille: i64,
        adder_max_combinations: i64,
        abstract_budget_ms: i64,
    ) -> LutLimits {
        LutLimits {
            max_entries: max_entries.max(0) as usize,
            max_inputs: max_inputs.max(0) as usize,
            auto_cone_min_nodes: auto_cone_min_nodes.max(0) as usize,
            auto_cone_max_nodes: auto_cone_max_nodes.max(0) as usize,
            auto_cone_max_outputs: auto_cone_max_outputs.max(0) as usize,
            profit_min_saving_per_mille: if profit_min_saving_per_mille < 0 {
                usize::MAX
            } else {
                profit_min_saving_per_mille as usize
            },
            adder_max_combinations: adder_max_combinations.max(0) as usize,
            abstract_budget_ms: abstract_budget_ms.max(0) as u64,
        }
        .sanitized()
    }
}

/// Hot/cold activity profiling: per-node counters (ticks,
/// updates received, output changes, scheduler pushes) collected
/// while the compiled circuit runs, reported by `/rp hot` and
/// annotated onto the exported flow graph. Server-configurable
/// (see `redpiler_profiling_*` in Config.toml); deliberately not
/// player-settable via compile flags. Disabled by default: the
/// activity array is separate cold storage, but incrementing it
/// touches a cache line per event, which is exactly what a huge
/// circuit cannot afford while merely running.
#[derive(PartialEq, Eq, Debug, Clone, Copy)]
pub struct ProfilingConfig {
    pub enabled: bool,
    /// Hot threshold: activity events per 1000 ticks at or above
    /// this rate count as hot (default 500 = 0.5 events/tick).
    pub hot_rate_per_1000: u64,
    /// Cold threshold: at or below this rate counts as cold
    /// (default 10 = 0.01 events/tick).
    pub cold_rate_per_1000: u64,
    /// Absolute hot threshold in total events; 0 disables it.
    /// A node is hot if either threshold is met.
    pub hot_count: u64,
    /// Absolute cold threshold in total events; 0 disables it.
    /// A node is cold only if every enabled cold test passes.
    pub cold_count: u64,
    /// Rows in the hot-node / hot-region rankings (default 20).
    pub top_n: usize,
    /// Aggregation window in ticks; 0 = since compile. With a
    /// window, counters reset every `window_ticks` so the report
    /// describes recent activity.
    pub window_ticks: u64,
}

impl Default for ProfilingConfig {
    fn default() -> Self {
        ProfilingConfig {
            enabled: false,
            hot_rate_per_1000: 500,
            cold_rate_per_1000: 10,
            hot_count: 0,
            cold_count: 0,
            top_n: 20,
            window_ticks: 0,
        }
    }
}

impl ProfilingConfig {
    /// Clamp to safe ranges so a bad config cannot make the
    /// report unbounded or the thresholds incoherent (cold above
    /// hot would classify everything as both).
    pub fn sanitized(self) -> ProfilingConfig {
        let hot_rate_per_1000 = self.hot_rate_per_1000.clamp(1, 1_000_000);
        ProfilingConfig {
            enabled: self.enabled,
            hot_rate_per_1000,
            cold_rate_per_1000: self.cold_rate_per_1000.min(hot_rate_per_1000),
            hot_count: self.hot_count,
            cold_count: self.cold_count,
            top_n: self.top_n.clamp(1, 200),
            window_ticks: self.window_ticks.min(10_000_000),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_config_values(
        enabled: bool,
        hot_rate_per_1000: i64,
        cold_rate_per_1000: i64,
        hot_count: i64,
        cold_count: i64,
        top_n: i64,
        window_ticks: i64,
    ) -> ProfilingConfig {
        ProfilingConfig {
            enabled,
            hot_rate_per_1000: hot_rate_per_1000.max(0) as u64,
            cold_rate_per_1000: cold_rate_per_1000.max(0) as u64,
            hot_count: hot_count.max(0) as u64,
            cold_count: cold_count.max(0) as u64,
            top_n: top_n.max(0) as usize,
            window_ticks: window_ticks.max(0) as u64,
        }
        .sanitized()
    }
}

/// Tick-loop JIT settings: after a measurement window, dense
/// hot segments of comparator/torch/repeater nodes are compiled
/// to native code that drives the whole tick loop (queue scan,
/// tick execution, downstream notification, input-count
/// maintenance, update decisions and scheduling) for those
/// nodes in one call per tick; everything else stays on the
/// interpreter via host callbacks, which also runs until
/// compilation finishes and on any failure. Calling a compiled
/// update decision per notification was measured slower than
/// the interpreter (call overhead exceeded the decision cost),
/// so the compiled code drives execution instead.
/// Server-configurable (see `redpiler_jit_*` in
/// Config.toml); deliberately not player-settable via compile
/// flags, so players cannot make the server generate code.
/// Disabled by default.
#[derive(PartialEq, Eq, Debug, Clone, Copy)]
pub struct JitConfig {
    pub enabled: bool,
    /// Measurement window in ticks before hot-node selection.
    pub window_ticks: u64,
    /// Hot threshold: update events per 1000 ticks.
    pub hot_rate_per_1000: u64,
    /// Maximum total nodes across all compiled segments.
    pub max_nodes: usize,
    /// Nodes per segment (one native tick/update function pair
    /// per node; segment size caps compile time per segment).
    pub segment_size: usize,
    /// Maximum number of segments compiled.
    pub max_segments: usize,
    /// Minimum internal-edge density of a segment, per mille:
    /// internal directed edges over all edges incident to the
    /// segment. Sparse-density segments lose to the interpreter
    /// (boundary callbacks dominate), so they are not compiled.
    pub density_per_mille: u64,
    /// Minimum segment size; smaller clusters are not worth
    /// compiling.
    pub min_segment_nodes: usize,
    /// Minimum average tick rate per segment node, per 1000
    /// ticks. Segments whose nodes are mostly notified but
    /// rarely tick (match networks) lose to boundary-call
    /// overhead, so they are not compiled.
    pub tick_rate_per_1000: u64,
    /// Minimum share of all tick events the segment must
    /// account for, per mille. Non-segment queue entries call
    /// back into the interpreter from compiled code, so a
    /// segment covering only a small share of tick events
    /// loses to callback overhead.
    pub coverage_per_mille: u64,
    /// Minimum segment tick events per 1000 ticks. A segment
    /// in an otherwise quiet circuit cannot amortize the
    /// per-tick native call and context setup.
    pub min_tick_events_per_1000: u64,
    /// Compile-time budget in milliseconds; compilation is
    /// asynchronous and a result arriving after the budget is
    /// discarded.
    pub compile_budget_ms: u64,
}

impl Default for JitConfig {
    fn default() -> Self {
        JitConfig {
            enabled: false,
            window_ticks: 2000,
            hot_rate_per_1000: 500,
            max_nodes: 2048,
            segment_size: 256,
            max_segments: 8,
            density_per_mille: 500,
            min_segment_nodes: 16,
            tick_rate_per_1000: 400,
            coverage_per_mille: 600,
            min_tick_events_per_1000: 64_000,
            compile_budget_ms: 2000,
        }
    }
}

impl JitConfig {
    pub fn sanitized(self) -> JitConfig {
        JitConfig {
            enabled: self.enabled,
            window_ticks: self.window_ticks.clamp(1, 10_000_000),
            hot_rate_per_1000: self.hot_rate_per_1000.clamp(1, 1_000_000),
            max_nodes: self.max_nodes.clamp(16, 4096),
            segment_size: self.segment_size.clamp(16, 256),
            max_segments: self.max_segments.clamp(1, 16),
            density_per_mille: self.density_per_mille.min(1000),
            min_segment_nodes: self.min_segment_nodes.clamp(1, 256),
            tick_rate_per_1000: self.tick_rate_per_1000.min(100_000),
            coverage_per_mille: self.coverage_per_mille.min(1000),
            min_tick_events_per_1000: self.min_tick_events_per_1000.min(10_000_000),
            compile_budget_ms: self.compile_budget_ms.clamp(1, 60_000),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_config_values(
        enabled: bool,
        window_ticks: i64,
        hot_rate_per_1000: i64,
        max_nodes: i64,
        segment_size: i64,
        max_segments: i64,
        density_per_mille: i64,
        min_segment_nodes: i64,
        tick_rate_per_1000: i64,
        coverage_per_mille: i64,
        min_tick_events_per_1000: i64,
        compile_budget_ms: i64,
    ) -> JitConfig {
        JitConfig {
            enabled,
            window_ticks: window_ticks.max(0) as u64,
            hot_rate_per_1000: hot_rate_per_1000.max(0) as u64,
            max_nodes: max_nodes.max(0) as usize,
            segment_size: segment_size.max(0) as usize,
            max_segments: max_segments.max(0) as usize,
            density_per_mille: density_per_mille.max(0) as u64,
            min_segment_nodes: min_segment_nodes.max(0) as usize,
            tick_rate_per_1000: tick_rate_per_1000.max(0) as u64,
            coverage_per_mille: coverage_per_mille.max(0) as u64,
            min_tick_events_per_1000: min_tick_events_per_1000.max(0) as u64,
            compile_budget_ms: compile_budget_ms.max(0) as u64,
        }
        .sanitized()
    }
}

#[derive(Default, PartialEq, Eq, Debug, Clone)]
pub struct CompilerOptions {
    /// Enable optimization passes which may significantly increase compile times.
    pub optimize: bool,
    /// Relaxed tick-boundary semantics for abstraction LUTs: staged
    /// virtual-repeater pipelines run as sampled table lookups, so
    /// short pulses that vanish before the sampling tick are not
    /// extended and intra-tick intermediate outputs are not exposed.
    /// Outputs at tick boundaries still match when inputs are stable
    /// across each tick interval (clock-driven circuits). Opt-in;
    /// the default is exact transient semantics.
    pub relaxed: bool,
    /// Only flush lamp, button, lever, pressure plate, or trapdoor updates.
    pub io_only: bool,
    /// Update all blocks in the input region after reset.
    pub update: bool,
    /// Export a dot file of the graph after backend compile (backend
    /// dependent). API/rilc only: deliberately not settable from
    /// compile flags, so players cannot make the server write files.
    pub export_dot_graph: bool,
    /// Consider a redstone dot to be an output block (for color screens)
    pub wire_dot_out: bool,
    /// Consider "illegal" redstone wires to be an output block (for sprite screens)
    pub illegal_states_out: bool,
    /// Consider a redstone cross to be an output block (for sprite screens without illegal wire states)
    pub wire_cross_out: bool,
    /// Print out the RIL circuit after every redpiler pass.
    /// API/rilc only, not a compile flag (log flooding).
    pub print_after_all: bool,
    /// Print out the RIL circuit before starting backend compile.
    /// API/rilc only, not a compile flag (log flooding).
    pub print_before_backend: bool,
    /// The backend variant to be used after compilation
    pub backend_variant: BackendVariant,
    /// A comma separated list of passes to run. API/rilc only: not
    /// settable from compile flags.
    pub passes: Option<String>,
    /// Signal type definitions for port markers. Built by the caller
    /// from schematic-embedded definitions overridden by the server
    /// config file. Deliberately not settable from compile flags:
    /// players must not make the server read arbitrary files.
    pub signal_types: signal_type::SignalTypeRegistry,
    /// Explicit port markers (position, marker), in addition to marker
    /// signs found in the world. Used by schematic paste and tests.
    pub port_markers: Vec<(BlockPos, signal_type::PortMarker)>,
    /// n-input LUT / automatic cone limits. Set by the caller from
    /// server config; not settable from compile flags.
    pub lut_limits: LutLimits,
    /// Hot/cold profiling settings. Set by the caller from server
    /// config; not settable from compile flags.
    pub profiling: ProfilingConfig,
    /// Hybrid JIT settings. Set by the caller from server config;
    /// not settable from compile flags.
    pub jit: JitConfig,
}

#[derive(Debug, Default, PartialEq, Eq, Clone, Copy)]
pub enum BackendVariant {
    #[default]
    Direct,
}

impl CompilerOptions {
    fn parse_option(&mut self, option: &str) {
        self.parse_option_inner(option, false);
    }

    fn parse_option_inner(&mut self, option: &str, trusted: bool) {
        if option.starts_with("--") {
            // Debug/file/pass-selection flags are only accepted
            // from trusted input (RIL test args / rilc): the plain
            // parser is player-reachable through /rp compile, and
            // those flags would let a player write files, flood
            // logs, or select arbitrary pass pipelines.
            if trusted {
                if let Some(passes_str) = option.strip_prefix("--passes=") {
                    self.passes = Some(passes_str.to_owned());
                    return;
                }
                match option {
                    "--export-dot" => {
                        self.export_dot_graph = true;
                        return;
                    }
                    "--print-after-all" => {
                        self.print_after_all = true;
                        return;
                    }
                    "--print-before-backend" => {
                        self.print_before_backend = true;
                        return;
                    }
                    _ => {}
                }
            }
            match option {
                "--optimize" => self.optimize = true,
                "--relaxed" => self.relaxed = true,
                "--io-only" => self.io_only = true,
                "--update" => self.update = true,
                "--wire-dot-out" => self.wire_dot_out = true,
                "--illegal-states-out" => self.illegal_states_out = true,
                "--wire-cross-out" => self.wire_cross_out = true,
                // FIXME: use actual error handling
                _ => warn!("Unrecognized option: {}", option),
            }
        } else if let Some(str) = option.strip_prefix('-') {
            for c in str.chars() {
                let lower = c.to_lowercase().to_string();
                match lower.as_str() {
                    "o" => self.optimize = true,
                    "r" => self.relaxed = true,
                    "i" => self.io_only = true,
                    "u" => self.update = true,
                    "d" => self.wire_dot_out = true,
                    "l" => self.illegal_states_out = true,
                    "c" => self.wire_cross_out = true,
                    // FIXME: use actual error handling
                    _ => warn!("Unrecognized option: -{}", c),
                }
            }
        } else {
            // FIXME: use actual error handling
            warn!("Unrecognized option: {}", option);
        }
    }

    /// Player-reachable flag parsing (/rp compile): debug, file,
    /// and pass-selection flags are ignored.
    pub fn parse(str: &str) -> CompilerOptions {
        let mut co: CompilerOptions = Default::default();
        for option in str.split_whitespace() {
            co.parse_option(option);
        }
        co
    }

    /// Trusted flag parsing for RIL test args and rilc, where
    /// --passes=/--export-dot/--print-* are legitimate.
    pub fn parse_trusted(str: &str) -> CompilerOptions {
        let mut co: CompilerOptions = Default::default();
        for option in str.split_whitespace() {
            co.parse_option_inner(option, true);
        }
        co
    }
}

#[derive(Default)]
pub struct Compiler {
    is_active: bool,
    backend: Option<BackendDispatcher>,
    options: CompilerOptions,
}

impl Compiler {
    pub fn is_active(&self) -> bool {
        self.is_active
    }

    pub fn current_flags(&self) -> Option<&CompilerOptions> {
        match self.is_active {
            true => Some(&self.options),
            false => None,
        }
    }

    /// Switches the currently active backend to the one specified by `backend`.
    /// Requires recompilation to take effect.
    pub fn use_backend(&mut self, backend: BackendDispatcher) {
        self.backend = Some(backend);
    }

    pub fn compile<W: World>(
        &mut self,
        world: &W,
        bounds: (BlockPos, BlockPos),
        options: CompilerOptions,
        ticks: Vec<TickEntry>,
        monitor: Arc<TaskMonitor>,
    ) {
        debug!("Starting compile");
        let start = Instant::now();

        let input = CompilerInput {
            world,
            bounds,
            ticks: &ticks,
        };
        let registry = PassRegistry::default();
        let pass_pipeline = passes::build_pass_pipeline::<W>(&registry, &options);
        let graph =
            pass_pipeline.run_passes(&options, &input, CompileGraph::default(), monitor.clone());

        if monitor.cancelled() {
            return;
        }

        let replace_backend = match self.backend {
            Some(BackendDispatcher::DirectBackend(_)) => {
                options.backend_variant != BackendVariant::Direct
            }
            None => true,
        };
        if replace_backend {
            debug!("Switching backend to {:?}", options.backend_variant);
            let backend = match options.backend_variant {
                BackendVariant::Direct => BackendDispatcher::DirectBackend(Default::default()),
            };
            self.use_backend(backend);
        }

        if let Some(backend) = &mut self.backend {
            trace!("Compiling backend");
            monitor.set_message("Compiling backend".to_string());
            let start = Instant::now();

            backend.compile(graph, ticks, &options, monitor.clone());

            monitor.inc_progress();
            trace!("Backend compiled in {:?}", start.elapsed());
        } else {
            error!("Cannot compile without backend variant selected");
        }

        self.options = options;
        self.is_active = true;
        debug!("Compile completed in {:?}", start.elapsed());
    }

    pub fn reset<W: World>(&mut self, world: &mut W, bounds: (BlockPos, BlockPos)) {
        if self.is_active {
            self.is_active = false;
            if let Some(backend) = &mut self.backend {
                backend.reset(world, self.options.io_only)
            }
        }

        if self.options.update {
            let (first_pos, second_pos) = bounds;
            for_each_block_mut_optimized(world, first_pos, second_pos, |world, pos| {
                let block = world.get_block(pos);
                mchprs_redstone::update(block, world, pos);
            });
        }
        self.options = Default::default();
    }

    fn backend(&mut self) -> &mut BackendDispatcher {
        assert!(
            self.is_active,
            "tried to get redpiler backend when inactive"
        );
        if let Some(backend) = &mut self.backend {
            backend
        } else {
            panic!("redpiler is active but is missing backend");
        }
    }

    pub fn tick(&mut self) {
        self.backend().tick();
    }

    pub fn tickn(&mut self, ticks: u64) {
        self.backend().tickn(ticks);
    }

    pub fn on_use_block(&mut self, pos: BlockPos) {
        self.backend().on_use_block(pos);
    }

    pub fn set_pressure_plate(&mut self, pos: BlockPos, powered: bool) {
        self.backend().set_pressure_plate(pos, powered);
    }

    pub fn flush<W: World>(&mut self, world: &mut W) {
        let io_only = self.options.io_only;
        self.backend().flush(world, io_only);
    }

    pub fn inspect(&mut self, pos: BlockPos) {
        if let Some(backend) = &mut self.backend {
            backend.inspect(pos);
        } else {
            debug!("cannot inspect when backend is not running");
        }
    }

    pub fn has_pending_ticks(&mut self) -> bool {
        self.backend().has_pending_ticks()
    }

    /// Hot/cold activity report (see `ProfilingConfig`); a short
    /// explanation when profiling is disabled or not running.
    pub fn hot_cold_report(&mut self) -> String {
        if !self.is_active {
            return "redpiler is not running".to_string();
        }
        match self.backend() {
            BackendDispatcher::DirectBackend(backend) => backend.hot_cold_report(),
        }
    }
}

pub struct CompilerInput<'w, W: World> {
    pub world: &'w W,
    pub bounds: (BlockPos, BlockPos),
    pub ticks: &'w [TickEntry],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_options() {
        let input = "-io --update";
        let expected_options = CompilerOptions {
            io_only: true,
            optimize: true,
            relaxed: false,
            lut_limits: LutLimits::default(),
            update: true,
            export_dot_graph: false,
            wire_dot_out: false,
            illegal_states_out: false,
            wire_cross_out: false,
            print_after_all: false,
            print_before_backend: false,
            backend_variant: BackendVariant::default(),
            passes: None,
            signal_types: signal_type::SignalTypeRegistry::default(),
            port_markers: Vec::new(),
            profiling: ProfilingConfig::default(),
            jit: JitConfig::default(),
        };
        let options = CompilerOptions::parse(input);

        assert_eq!(options, expected_options);
    }

    #[test]
    fn player_flags_cannot_write_files_or_select_passes() {
        let options = CompilerOptions::parse(
            "--export-dot --print-after-all --print-before-backend --passes=analog-lut --types-file=/etc/passwd -o",
        );
        assert!(options.optimize);
        assert!(!options.export_dot_graph);
        assert!(!options.print_after_all);
        assert!(!options.print_before_backend);
        assert_eq!(options.passes, None);
        // Trusted parsing (RIL test args) still accepts them.
        assert!(CompilerOptions::parse("-or").relaxed);
        assert!(CompilerOptions::parse("--relaxed").relaxed);
        assert!(!CompilerOptions::parse("-o").relaxed);
        // LutLimits clamping: 0 and huge config values are safe.
        let limits = LutLimits::from_config_values(0, 0, 0, 0, 0, -5, 0, 0);
        assert_eq!(limits.max_entries, 16);
        assert_eq!(limits.max_inputs, 2);
        assert_eq!(limits.auto_cone_min_nodes, 2);
        assert!(limits.auto_cone_max_nodes >= limits.auto_cone_min_nodes);
        let limits = LutLimits::from_config_values(
            i64::MAX,
            100,
            100,
            i64::MAX,
            i64::MAX,
            i64::MAX,
            i64::MAX,
            i64::MAX,
        );
        assert_eq!(limits.max_entries, 4096);
        assert_eq!(limits.max_inputs, 8);
        assert_eq!(limits.auto_cone_min_nodes, 64);
        assert_eq!(limits.auto_cone_max_nodes, 8192);
        assert_eq!(limits.auto_cone_max_outputs, 64);
        assert_eq!(limits.profit_min_saving_per_mille, 900);
        assert_eq!(limits.adder_max_combinations, 1_048_576);
        assert_eq!(limits.abstract_budget_ms, 60_000);
        assert_eq!(LutLimits::default().max_entries, 256);
        assert_eq!(LutLimits::default().max_inputs, 8);
        // Profitability gate: default requires an estimated 10%
        // saving; 0 per mille folds on any non-worse estimate.
        assert!(LutLimits::default().profitable(100, 90));
        assert!(!LutLimits::default().profitable(100, 91));
        assert!(!LutLimits::default().profitable(0, 0));
        let trusted = CompilerOptions::parse_trusted("--passes=analog-lut --print-after-all");
        assert_eq!(trusted.passes.as_deref(), Some("analog-lut"));
        assert!(trusted.print_after_all);
    }
}
