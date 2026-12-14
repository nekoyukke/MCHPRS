//! The direct backend does not do code generation and operates on the `CompileNode` graph directly

mod compile;
#[cfg(test)]
mod cpu_real;
#[cfg(test)]
mod fuzz_audit;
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

impl Queues {
    #[inline(always)]
    fn drain_each<F: FnMut(NodeId, TickPriority)>(&mut self, mut f: F) {
        for (priority_index, priority) in TickScheduler::priorities().into_iter().enumerate() {
            for entry in self.0.iter() {
                if (entry & 0b11) as usize == priority_index {
                    // Safety: entries are packed from a NodeId.
                    f(
                        unsafe { NodeId::from_index((entry >> 2) as usize) },
                        priority,
                    );
                }
            }
        }
        self.0.clear();
    }
}

struct TickScheduler {
    queues_deque: [Queues; Self::NUM_QUEUES],
    pos: usize,
    pending: usize,
    /// Measurement counters (see `RuntimeCounters`).
    pushes: u64,
    pops: u64,
    /// Per-node scheduler pushes for hot/cold profiling; empty
    /// unless profiling is enabled (see `ProfilingConfig`).
    pushes_by_node: Vec<u32>,
}

impl Default for TickScheduler {
    fn default() -> Self {
        Self {
            queues_deque: std::array::from_fn(|_| Queues::default()),
            pos: 0,
            pending: 0,
            pushes: 0,
            pops: 0,
            pushes_by_node: Vec::new(),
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
        self.pushes += 1;
        if let Some(count) = self.pushes_by_node.get_mut(node.index()) {
            *count = count.saturating_add(1);
        }
        self.queues_deque[(self.pos + delay) % Self::NUM_QUEUES]
            .0
            .push(((node.index() as u32) << 2) | priority as u32);
    }

    fn queues_this_tick(&mut self) -> Queues {
        self.pos = (self.pos + 1) % Self::NUM_QUEUES;
        let queues = mem::take(&mut self.queues_deque[self.pos]);
        let popped = queues.0.len();
        self.pending -= popped;
        self.pops += popped as u64;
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
    }
}

pub(crate) const NODE_KIND_NAMES: [&str; 15] = [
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
];

/// Always-on runtime measurement counters: one array increment
/// per event, no allocation, no semantic effect. They answer
/// "what actually moves per tick" on a real circuit — node ticks
/// and downstream updates by kind, forward-link notifications,
/// and scheduler pushes/pops — which is what decides whether
/// abstraction can help (folding a part only saves the updates
/// that part used to receive and emit). Read via
/// `DirectBackend::counters`; reset at compile and reset.
#[derive(Debug, Default, Clone, Copy)]
pub struct RuntimeCounters {
    pub tick_nodes: [u64; 15],
    pub updates: [u64; 15],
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
    pub nodes_by_kind: [usize; 15],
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
    profiling: crate::ProfilingConfig,
    activity: Vec<NodeActivity>,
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
        if let Some(activity) = self.activity.get_mut(node.index()) {
            activity.ticks = activity.ticks.saturating_add(1);
        }
    }

    #[inline]
    fn bump_output_change(&mut self, node: NodeId) {
        if let Some(activity) = self.activity.get_mut(node.index()) {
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
        let mut cold_by_kind = [0usize; 15];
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
            typed_lut_state_size: std::mem::size_of::<node::TypedLutState>(),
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
        let node = &mut self.nodes[node_id];
        let old_power = node.output_power;

        node.changed = true;
        node.powered = powered;
        node.output_power = new_power;

        for forward_link in self.forward_links.get(&node.fwd_link_range) {
            self.counters.notifications += 1;
            if matches!(
                self.nodes[forward_link.node()].ty,
                NodeType::TypedLut { .. }
            ) {
                // Typed links encode the input slot in the ss
                // field; the state ignores changes within a group.
                if old_power == new_power {
                    continue;
                }
                self.counters.updates[node_kind_index(&NodeType::TypedLut { lut_id: 0 })] += 1;
                if let Some(activity) = self.activity.get_mut(forward_link.node().index()) {
                    activity.updates = activity.updates.saturating_add(1);
                }
                update::update_node(
                    &mut self.scheduler,
                    &mut self.noteblock_info,
                    &mut self.lut_states.lut1,
                    &mut self.lut_states.lut2,
                    &mut self.lut_states.typed_lut,
                    &mut self.lut_states.loops,
                    &mut self.lut_states.loop_groups,
                    &self.lut_states.loop_readers,
                    self.tick_gen,
                    &mut self.nodes,
                    forward_link.node(),
                    Some((forward_link.ss(), new_power)),
                );
                continue;
            }
            let side = forward_link.side();
            let distance = forward_link.ss();
            let update = forward_link.node();

            let update_ref = &mut self.nodes[update];
            let inputs = if side {
                &mut update_ref.side_inputs
            } else {
                &mut update_ref.default_inputs
            };

            let old_power = old_power.saturating_sub(distance);
            let new_power = new_power.saturating_sub(distance);

            if old_power == new_power {
                continue;
            }

            // Saturating: counts cap at u16::MAX for absurd fan-in
            // (see compile.rs); never wrap or panic here.
            if let Some(count) = inputs.ss_counts.get_mut(old_power as usize) {
                *count = count.saturating_sub(1);
            }
            if let Some(count) = inputs.ss_counts.get_mut(new_power as usize) {
                *count = count.saturating_add(1);
            }

            self.counters.updates[node_kind_index(&self.nodes[update].ty)] += 1;
            if let Some(activity) = self.activity.get_mut(update.index()) {
                activity.updates = activity.updates.saturating_add(1);
            }
            update::update_node(
                &mut self.scheduler,
                &mut self.noteblock_info,
                &mut self.lut_states.lut1,
                &mut self.lut_states.lut2,
                &mut self.lut_states.typed_lut,
                &mut self.lut_states.loops,
                &mut self.lut_states.loop_groups,
                &self.lut_states.loop_readers,
                self.tick_gen,
                &mut self.nodes,
                update,
                None,
            );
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
        self.profile_ticks = 0;
        self.tick_gen = 0;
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
        if self.profiling.enabled {
            if self.profiling.window_ticks > 0 && self.profile_ticks >= self.profiling.window_ticks
            {
                self.reset_counters();
            }
            self.profile_ticks += 1;
        }
        self.tick_gen = self.tick_gen.wrapping_add(1);
        let mut queues = self.scheduler.queues_this_tick();

        queues.drain_each(|node_id, priority| {
            self.tick_node(node_id, priority);
        });

        self.scheduler.end_tick(queues);
    }

    fn flush<W: World>(&mut self, world: &mut W, io_only: bool) {
        for (i, node) in self.nodes.inner_mut().iter_mut().enumerate() {
            if !node.changed || (io_only && !node.is_io) {
                continue;
            }
            node.changed = false;
            for (pos, block) in self.blocks.get_mut(i) {
                if let Some(powered) = block_powered_mut(block) {
                    *powered = node.powered
                }
                if let Block::IronTrapdoor { open, .. } = block {
                    *open = node.powered;
                }
                if let Block::RedstoneWire(wire) = block {
                    wire.power = node.output_power
                };
                if let Block::Repeater(repeater) = block {
                    repeater.locked = node.locked;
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
        for _ in 0..2 {
            states.push_typed_lut(xor_table.clone(), bool_inputs.clone(), 1, &[0, 0], 0);
        }
        states.push_typed_lut(xor_table, bool_inputs, 2, &[0, 0], 0);
        assert!(states.typed_lut[0].shares_def_with(&states.typed_lut[1]));
        assert!(!states.typed_lut[0].shares_def_with(&states.typed_lut[2]));
        let (first, rest) = states.typed_lut.split_at_mut(1);
        first[0].update(0, 15, 0);
        let (output, _) = first[0].tick(1);
        assert_eq!(output, 15);
        assert_eq!(rest[0].function_output(), 0);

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
