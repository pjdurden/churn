//! The discrete-event engine. Owns the clock, the entities, the network, the RNG,
//! the event queue, and the trace. Drives the DiLoCo round loop, consulting the
//! `Policy` for every decision. Single-threaded; the run loop is the only mutator
//! of the clock.

use std::collections::BTreeMap;

use crate::event::Event;
use crate::ids::WorkerId;
use crate::membership::Membership;
use crate::metrics::Metrics;
use crate::network::Network;
use crate::policy::Policy;
use crate::queue::{EventQueue, Op};
use crate::rng::DetRng;
use crate::scenario::{Inject, Scenario};
use crate::time::Time;
use crate::trace::Trace;
use crate::worker::Worker;

pub struct Simulator {
    clock: Time,
    rng: DetRng,
    workers: BTreeMap<WorkerId, Worker>,
    membership: Membership,
    network: Network,
    queue: EventQueue,
    trace: Trace,
    metrics: Metrics,
    scenario: Scenario,
    // --- round state (Task 14) ---
    /// The outer-step round currently being computed.
    current_round: u64,
    /// Inner steps each worker has completed in `current_round`.
    inner_progress: BTreeMap<WorkerId, u32>,
    /// Workers that have reached the open barrier, in arrival order.
    arrived: Vec<WorkerId>,
    /// When each member in `arrived` reached the barrier this round.
    arrived_at: BTreeMap<WorkerId, Time>,
    /// Duration of each worker's in-flight inner step, credited to
    /// `compute_busy_time` only when that step completes in its own round.
    step_duration: BTreeMap<WorkerId, u64>,
    /// Time the current round's first inner step started (for stall accounting).
    round_started_at: Time,
    /// Time the barrier opened (first arrival), if it has.
    barrier_opened_at: Option<Time>,
    /// True once the current round has resolved, so a late `BarrierDeadline` op (or
    /// any other re-entry) cannot resolve the same round twice. Reset each round.
    barrier_resolved: bool,
    /// Late joiners whose fetch has completed, waiting to be admitted at the next
    /// outer-step boundary (DiLoCo: enter the outer step, don't stall the swarm).
    pending_joins: Vec<WorkerId>,
}

impl Simulator {
    /// Build a simulator from a scenario. Schedules the initial joins and all
    /// injects but does not run.
    pub fn new(scenario: Scenario) -> Self {
        let rng = DetRng::from_seed(scenario.seed);
        let network = Network::new(scenario.base_latency, scenario.bandwidth_bpus);
        let mut sim = Simulator {
            clock: Time::ZERO,
            rng,
            workers: BTreeMap::new(),
            membership: Membership::new(),
            network,
            queue: EventQueue::new(),
            trace: Trace::new(),
            metrics: Metrics::new(),
            scenario,
            current_round: 0,
            barrier_resolved: false,
            pending_joins: Vec::new(),
            inner_progress: BTreeMap::new(),
            arrived: Vec::new(),
            arrived_at: BTreeMap::new(),
            step_duration: BTreeMap::new(),
            round_started_at: Time::ZERO,
            barrier_opened_at: None,
        };
        sim.seed_workers();
        sim.schedule_injects();
        sim
    }

    fn seed_workers(&mut self) {
        for i in 0..self.scenario.workers.len() {
            // Copy the (all-Copy) scalar fields out so the immutable borrow of
            // `self.scenario` is released before we mutate `self.workers`/`self.queue`.
            let spec = &self.scenario.workers[i];
            let (id, join_at, mean, jitter) = (
                spec.id,
                spec.join_at,
                spec.inner_step_mean,
                spec.inner_step_jitter,
            );
            self.workers.insert(id, Worker::new(id, mean, jitter));
            // The initial cohort (join_at == 0) has no shared state to fetch yet, so
            // it is admitted directly (byte-identical to before). A late joiner
            // (join_at > 0) goes through a bandwidth-modeled state fetch first.
            if join_at == Time::ZERO {
                self.queue.schedule(join_at, Op::JoinFetchComplete { id });
            } else {
                self.queue.schedule(join_at, Op::JoinFetchStart { id });
            }
        }
    }

    fn schedule_injects(&mut self) {
        for (index, inject) in self.scenario.injects.iter().enumerate() {
            self.queue.schedule(inject.at(), Op::Inject { index });
        }
    }

    fn emit(&mut self, e: Event) {
        self.trace.push(e);
    }

    /// Apply scenario inject `index` at the current clock.
    fn apply_inject(&mut self, index: usize) {
        let inject = self.scenario.injects[index].clone();
        match inject {
            Inject::Crash { id, .. } => {
                // A crash is a *silent* death: the worker stops responding but stays
                // in membership until the heartbeat monitor detects the silence and
                // evicts it (mirrors PRIME). Graceful `Leave` is what removes a
                // member immediately.
                if let Some(w) = self.workers.get_mut(&id) {
                    w.crash();
                }
                self.emit(Event::WorkerCrashed { at: self.clock, id });
            }
            Inject::Leave { id, .. } => {
                if let Some(w) = self.workers.get_mut(&id) {
                    w.leave();
                }
                self.membership.remove(id);
                self.emit(Event::WorkerLeft { at: self.clock, id });
            }
            Inject::Slow { id, factor, .. } => {
                if let Some(w) = self.workers.get_mut(&id) {
                    w.make_slow(factor);
                }
                self.emit(Event::WorkerSlowed {
                    at: self.clock,
                    id,
                    factor,
                });
            }
            Inject::Partition { groups, .. } => {
                self.network.set_partition(groups);
                self.emit(Event::PartitionSet { at: self.clock });
            }
            Inject::ClearPartition { .. } => {
                self.network.clear_partition();
                self.emit(Event::PartitionCleared { at: self.clock });
            }
            Inject::Restore { id, .. } => {
                if let Some(w) = self.workers.get_mut(&id) {
                    w.restore();
                }
                self.emit(Event::WorkerRestored { at: self.clock, id });
            }
        }
    }

    pub fn trace(&self) -> &Trace {
        &self.trace
    }

    pub fn metrics(&self) -> &Metrics {
        &self.metrics
    }

    /// Schedule the next inner step for a worker if it is participating and has
    /// inner steps left this round.
    fn schedule_inner_step(&mut self, id: WorkerId) {
        let Some(w) = self.workers.get(&id) else {
            return;
        };
        if !w.is_participating() {
            return;
        }
        let done = *self.inner_progress.get(&id).unwrap_or(&0);
        if done >= self.scenario.inner_steps {
            return;
        }
        let mean = w.inner_step_mean;
        let jitter = w.inner_step_jitter;
        let dur = self.rng.duration(mean, jitter);
        self.step_duration.insert(id, dur);
        let at = self.clock.saturating_add(dur);
        self.queue.schedule(
            at,
            Op::InnerStepComplete {
                id,
                round: self.current_round,
            },
        );
    }

    /// A late joiner begins fetching shared state (bandwidth-modeled). Charge the
    /// fetch latency to `joiner_stall_time`, mark it in the trace, and schedule the
    /// fetch to complete that much later.
    fn on_join_fetch_start(&mut self, id: WorkerId) {
        // A worker crashed or removed (via an inject) before its join time can never
        // join — don't charge a fetch or emit a fetch event for it.
        if !self.workers.get(&id).is_some_and(|w| w.is_alive()) {
            return;
        }
        let dur = self.network.transfer_duration(self.scenario.state_bytes);
        self.metrics.joiner_stall_time += dur.0;
        self.emit(Event::JoinFetchStarted { at: self.clock, id });
        self.queue.schedule(
            self.clock.saturating_add(dur.0),
            Op::JoinFetchComplete { id },
        );
    }

    /// A worker's shared-state fetch finished. The initial cohort (clock 0, no round
    /// in flight) is admitted immediately; a late joiner is held pending and admitted
    /// at the next outer-step boundary so membership never changes mid-round.
    fn on_join_fetch_complete(&mut self, id: WorkerId, policy: &mut dyn Policy) {
        let _ = policy; // baseline ignores joins; kept for symmetry with phase 2
        let Some(w) = self.workers.get(&id) else {
            return;
        };
        if !w.is_alive() {
            return;
        }
        self.emit(Event::WorkerJoined { at: self.clock, id });
        if self.clock == Time::ZERO {
            self.admit_worker(id);
        } else {
            self.pending_joins.push(id);
        }
    }

    /// Bring a worker into the active membership for the current round: activate,
    /// refresh its heartbeat, insert into membership, schedule its heartbeat tick and
    /// first inner step, and emit `WorkerActivated`. (`WorkerJoined` is emitted by the
    /// caller when the fetch completes.)
    fn admit_worker(&mut self, id: WorkerId) {
        let Some(w) = self.workers.get_mut(&id) else {
            return;
        };
        if !w.is_alive() {
            return;
        }
        w.activate();
        w.last_heartbeat = self.clock;
        self.membership.insert(id);
        let hb_at = self.clock.saturating_add(self.scenario.heartbeat_period);
        self.queue.schedule(hb_at, Op::HeartbeatTick { id });
        self.emit(Event::WorkerActivated { at: self.clock, id });
        self.inner_progress.entry(id).or_insert(0);
        if self.round_started_at == Time::ZERO {
            self.round_started_at = self.clock;
        }
        self.schedule_inner_step(id);
    }

    /// Handle a finished inner step: record progress; if this worker has finished
    /// all `H` inner steps it arrives at the barrier, else schedule the next step.
    fn on_inner_step_complete(&mut self, id: WorkerId, round: u64, policy: &mut dyn Policy) {
        if round != self.current_round {
            return; // stale event from a prior round
        }
        let Some(w) = self.workers.get(&id) else {
            return;
        };
        if !w.is_participating() {
            return;
        }
        self.metrics.compute_busy_time += self.step_duration.remove(&id).unwrap_or(0);
        let step = {
            let p = self.inner_progress.entry(id).or_insert(0);
            *p += 1;
            *p
        };
        self.emit(Event::InnerStepDone {
            at: self.clock,
            id,
            round,
            step: step - 1,
        });
        if step < self.scenario.inner_steps {
            self.schedule_inner_step(id);
        } else {
            self.arrive_at_barrier(id, policy);
        }
    }

    /// Record a barrier arrival; open the barrier on first arrival; resolve once
    /// all current participants have arrived (baseline: full quorum).
    fn arrive_at_barrier(&mut self, id: WorkerId, policy: &mut dyn Policy) {
        if self.barrier_opened_at.is_none() {
            self.barrier_opened_at = Some(self.clock);
            let plan = policy.on_barrier_open(&self.membership, self.clock);
            let deadline = plan.deadline;
            self.emit(Event::BarrierOpened {
                at: self.clock,
                round: self.current_round,
                deadline,
            });
            if let Some(d) = deadline {
                self.queue.schedule(
                    d,
                    Op::BarrierDeadline {
                        round: self.current_round,
                    },
                );
            }
        }
        self.arrived.push(id);
        self.arrived_at.insert(id, self.clock);
        self.emit(Event::MemberArrived {
            at: self.clock,
            id,
            round: self.current_round,
        });
        // Phase 1: BaselinePolicy always returns Action::None here. The Evict/
        // Sideline actions on arrival are a Phase-2 (StragglerPolicy) seam — wiring
        // them into the engine is deferred with the rest of the straggler policy.
        let _ = policy.on_member_arrived(id, self.clock);
        // Baseline resolves when every current participant has arrived. A soft
        // quorum cutoff (BarrierPlan.quorum) is enforced by the policy itself at the
        // deadline via on_deadline -> RoundResolution, not by the engine here; for
        // the no-deadline baseline that reduces to "wait for everyone".
        let participants = self.membership.len();
        if self.arrived.len() >= participants && participants > 0 {
            self.resolve_round(policy);
        }
    }

    /// Resolve the outer step: evict the policy's named slow nodes, sideline the
    /// remaining non-participants, attribute straggler stall, emit the resolution,
    /// and schedule the modeled collective.
    fn resolve_round(&mut self, policy: &mut dyn Policy) {
        // A round resolves at most once: if all members arrive before the soft
        // deadline, the full-arrival path resolves here and the later `BarrierDeadline`
        // op must be a no-op (it still references this round, which has not yet
        // advanced). Guard before consulting the policy so `on_deadline` is not
        // invoked twice for one round.
        if self.barrier_resolved {
            return;
        }
        // Drop any arrivals that are no longer members (a graceful `Leave`, or an
        // eviction while the barrier was open) so the policy never sees a phantom
        // arrival in its quorum math or resolves with a non-member participant.
        self.arrived.retain(|a| self.membership.contains(*a));
        let (participants, evict) = match policy.on_deadline(&self.arrived, &self.membership) {
            crate::policy::RoundResolution::Resolve {
                participants,
                evict,
            } => (participants, evict),
            crate::policy::RoundResolution::Wait => return,
        };
        self.barrier_resolved = true;
        // Evict persistently-slow nodes the policy named (no barrier re-resolve —
        // we are already resolving this round).
        for id in &evict {
            self.record_eviction(*id);
        }
        // Sideline = members still present that are not participating this round.
        let sidelined: Vec<WorkerId> = self
            .membership
            .ids()
            .iter()
            .copied()
            .filter(|id| !participants.contains(id))
            .collect();
        for id in sidelined {
            self.metrics.sidelines += 1;
            self.emit(Event::WorkerSidelined {
                at: self.clock,
                id,
                round: self.current_round,
            });
        }
        // Straggler stall = time from barrier open to resolution (everyone past
        // the barrier idled waiting for the slowest arrival or the deadline).
        // Every arrived worker waits from its own arrival, so the stall is summed
        // over workers. That puts it in the same unit as `compute_busy_time`.
        for id in &self.arrived {
            if let Some(at) = self.arrived_at.get(id) {
                self.metrics.straggler_stall_time += self.clock.0.saturating_sub(at.0);
            }
        }
        self.emit(Event::OuterStepResolved {
            at: self.clock,
            round: self.current_round,
            participants: participants.clone(),
        });
        let bytes = self.scenario.state_bytes;
        let dur = self.network.collective_duration(participants.len(), bytes);
        let at = self.clock.saturating_add(dur.0);
        self.queue.schedule(
            at,
            Op::CollectiveComplete {
                round: self.current_round,
            },
        );
    }

    /// Remove a worker from membership, count the eviction, and emit the event —
    /// WITHOUT the barrier re-resolve check. Used by `resolve_round` (already
    /// resolving) and by `evict` (which adds the heartbeat-path re-resolve).
    fn record_eviction(&mut self, id: WorkerId) {
        if !self.membership.contains(id) {
            return;
        }
        self.membership.remove(id);
        self.metrics.evictions += 1;
        self.emit(Event::WorkerEvicted { at: self.clock, id });
    }

    /// The collective finished: advance to the next round and restart inner steps.
    fn on_collective_complete(&mut self, round: u64) {
        if round != self.current_round {
            return;
        }
        self.metrics.outer_steps_completed += 1;
        self.metrics.wall_clock = self.clock;
        self.current_round += 1;
        self.arrived.clear();
        self.arrived_at.clear();
        self.barrier_opened_at = None;
        self.barrier_resolved = false;
        self.round_started_at = self.clock;
        for id in &self.inner_progress.keys().copied().collect::<Vec<_>>() {
            self.inner_progress.insert(*id, 0);
        }
        let ids: Vec<WorkerId> = self.membership.ids().to_vec();
        for id in ids {
            self.schedule_inner_step(id);
        }
        // Admit joiners whose fetch completed during the round that just finished —
        // they enter here, at the outer-step boundary, in fetch-completion order.
        let pending: Vec<WorkerId> = std::mem::take(&mut self.pending_joins);
        for id in pending {
            self.admit_worker(id);
        }
    }

    /// Run the simulation to the target outer step count or the horizon.
    pub fn run(&mut self, policy: &mut dyn Policy) {
        while let Some((time, op)) = self.queue.pop() {
            if time > self.scenario.horizon {
                self.clock = self.scenario.horizon;
                break;
            }
            self.clock = time;
            if self.metrics.outer_steps_completed >= self.scenario.target_outer_steps {
                break;
            }
            match op {
                Op::JoinFetchComplete { id } => self.on_join_fetch_complete(id, policy),
                Op::JoinFetchStart { id } => self.on_join_fetch_start(id),
                Op::InnerStepComplete { id, round } => {
                    self.on_inner_step_complete(id, round, policy)
                }
                Op::Inject { index } => self.apply_inject(index),
                Op::CollectiveComplete { round } => self.on_collective_complete(round),
                Op::BarrierDeadline { round } => self.on_barrier_deadline(round, policy),
                Op::HeartbeatTick { id } => self.on_heartbeat_tick(id, policy),
            }
        }
        // On the target-reached path, `wall_clock` already holds the time the
        // target outer step's collective completed (set in `on_collective_complete`);
        // do not clobber it with the clock of the next popped event. Only set it
        // here when the target was never met (horizon hit, or the queue drained).
        if self.metrics.outer_steps_completed < self.scenario.target_outer_steps {
            self.metrics.wall_clock = self.clock;
        }
    }

    /// Baseline has no soft deadline, so a deadline op should not normally fire;
    /// if a future policy schedules one, resolve with whoever has arrived.
    fn on_barrier_deadline(&mut self, round: u64, policy: &mut dyn Policy) {
        if round != self.current_round || self.barrier_opened_at.is_none() {
            return;
        }
        self.resolve_round(policy);
    }

    /// Periodic heartbeat monitor tick for one worker. A living member refreshes
    /// its heartbeat and reschedules the next tick. A silent-but-still-present
    /// member is evicted once the silence crosses the miss window; until then the
    /// monitor keeps re-checking on each tick so detection is guaranteed. Workers
    /// no longer in membership (evicted or departed) stop being monitored.
    fn on_heartbeat_tick(&mut self, id: WorkerId, policy: &mut dyn Policy) {
        let period = self.scenario.heartbeat_period;
        let threshold = self.scenario.heartbeat_miss_threshold as u64;
        // Stop monitoring workers that have left membership (evicted or departed).
        if !self.membership.contains(id) {
            return;
        }
        let (alive, last_heartbeat) = match self.workers.get(&id) {
            Some(w) => (w.is_alive(), w.last_heartbeat),
            None => return,
        };
        if alive {
            if let Some(w) = self.workers.get_mut(&id) {
                w.last_heartbeat = self.clock;
            }
            self.queue
                .schedule(self.clock.saturating_add(period), Op::HeartbeatTick { id });
            return;
        }
        // Silent but still a member: once the silence crosses the miss window,
        // report it and let the policy decide. Either way keep monitoring on the
        // next tick — if the policy evicts, that next tick simply no-ops via the
        // membership check above; if it does NOT evict (e.g. a future policy that
        // sidelines rather than evicts), monitoring and re-detection continue
        // instead of stopping forever.
        let silent_for = self.clock.0.saturating_sub(last_heartbeat.0);
        if silent_for >= period.saturating_mul(threshold) {
            self.emit(Event::HeartbeatMiss { at: self.clock, id });
            if let crate::policy::Action::Evict(victim) = policy.on_heartbeat_miss(id) {
                self.evict(victim, policy);
            }
        }
        self.queue
            .schedule(self.clock.saturating_add(period), Op::HeartbeatTick { id });
    }

    /// Remove a worker from membership and record the eviction. If a barrier is
    /// open, removing a member may complete the quorum and resolve the round.
    fn evict(&mut self, id: WorkerId, policy: &mut dyn Policy) {
        if !self.membership.contains(id) {
            return;
        }
        self.record_eviction(id);
        if self.barrier_opened_at.is_some() {
            let participants = self.membership.len();
            let arrived_live = self
                .arrived
                .iter()
                .filter(|a| self.membership.contains(**a))
                .count();
            if arrived_live >= participants && participants > 0 {
                // Drop any arrivals that are no longer members, then resolve.
                self.arrived.retain(|a| self.membership.contains(*a));
                self.resolve_round(policy);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenario::WorkerSpec;
    use crate::worker::WorkerState;

    fn one_worker_scenario() -> Scenario {
        Scenario {
            seed: 1,
            workers: vec![WorkerSpec {
                id: WorkerId(0),
                join_at: Time::ZERO,
                inner_step_mean: 1000,
                inner_step_jitter: 0,
            }],
            injects: vec![Inject::Crash {
                id: WorkerId(0),
                at: Time(5000),
            }],
            inner_steps: 2,
            target_outer_steps: 1,
            horizon: Time(1_000_000),
            heartbeat_period: 1000,
            heartbeat_miss_threshold: 3,
            base_latency: 100,
            bandwidth_bpus: 10,
            state_bytes: 100,
        }
    }

    #[test]
    fn new_seeds_workers_into_the_map() {
        let sim = Simulator::new(one_worker_scenario());
        assert_eq!(sim.workers.len(), 1);
        assert_eq!(sim.workers[&WorkerId(0)].state, WorkerState::Joining);
        assert!(sim.trace().is_empty());
    }

    fn two_worker_scenario() -> Scenario {
        Scenario {
            seed: 1,
            workers: vec![
                WorkerSpec {
                    id: WorkerId(0),
                    join_at: Time::ZERO,
                    inner_step_mean: 1000,
                    inner_step_jitter: 0,
                },
                WorkerSpec {
                    id: WorkerId(1),
                    join_at: Time::ZERO,
                    inner_step_mean: 1000,
                    inner_step_jitter: 0,
                },
            ],
            injects: vec![],
            inner_steps: 2,
            target_outer_steps: 1,
            horizon: Time(1_000_000),
            heartbeat_period: 100_000,
            heartbeat_miss_threshold: 3,
            base_latency: 100,
            bandwidth_bpus: 10,
            state_bytes: 100,
        }
    }

    #[test]
    fn two_workers_resolve_one_outer_step() {
        use crate::policy::BaselinePolicy;
        let mut sim = Simulator::new(two_worker_scenario());
        let mut policy = BaselinePolicy::new();
        sim.run(&mut policy);
        assert_eq!(sim.metrics().outer_steps_completed, 1);
        // wall_clock is the time the target outer step's collective COMPLETED, not
        // the clock of whatever event was popped next. Both workers (mean 1000, 2
        // inner steps) arrive at the barrier at t=2000; the n=2 collective adds
        // depth-1 latency (100) + bandwidth (100/10=10) = 110, completing at 2110.
        assert_eq!(sim.metrics().wall_clock, Time(2110));
        // The last event of round 0 must be its resolution with both members.
        let resolved = sim.trace().events().iter().any(|e| {
            matches!(e,
                Event::OuterStepResolved { round: 0, participants, .. }
                if participants.len() == 2)
        });
        assert!(resolved, "expected round 0 to resolve with both workers");
    }

    fn crash_scenario() -> Scenario {
        // Two workers; worker 1 crashes early. Heartbeat must evict it so the
        // round can resolve with the survivor.
        Scenario {
            seed: 1,
            workers: vec![
                WorkerSpec {
                    id: WorkerId(0),
                    join_at: Time::ZERO,
                    inner_step_mean: 1000,
                    inner_step_jitter: 0,
                },
                WorkerSpec {
                    id: WorkerId(1),
                    join_at: Time::ZERO,
                    inner_step_mean: 1000,
                    inner_step_jitter: 0,
                },
            ],
            injects: vec![Inject::Crash {
                id: WorkerId(1),
                at: Time(500),
            }],
            inner_steps: 2,
            target_outer_steps: 1,
            horizon: Time(1_000_000),
            heartbeat_period: 1000,
            heartbeat_miss_threshold: 2,
            base_latency: 100,
            bandwidth_bpus: 10,
            state_bytes: 100,
        }
    }

    #[test]
    fn crashed_worker_is_evicted_and_round_resolves() {
        use crate::policy::BaselinePolicy;
        let mut sim = Simulator::new(crash_scenario());
        let mut policy = BaselinePolicy::new();
        sim.run(&mut policy);
        assert_eq!(sim.metrics().evictions, 1);
        assert_eq!(sim.metrics().outer_steps_completed, 1);
        let evicted = sim
            .trace()
            .events()
            .iter()
            .any(|e| matches!(e, Event::WorkerEvicted { id, .. } if *id == WorkerId(1)));
        assert!(evicted, "worker 1 should have been evicted");
    }

    fn late_joiner_scenario() -> Scenario {
        // Three-worker cohort; worker 3 joins mid-run (during round 1).
        Scenario {
            seed: 1,
            workers: vec![
                WorkerSpec {
                    id: WorkerId(0),
                    join_at: Time::ZERO,
                    inner_step_mean: 1000,
                    inner_step_jitter: 0,
                },
                WorkerSpec {
                    id: WorkerId(1),
                    join_at: Time::ZERO,
                    inner_step_mean: 1000,
                    inner_step_jitter: 0,
                },
                WorkerSpec {
                    id: WorkerId(2),
                    join_at: Time::ZERO,
                    inner_step_mean: 1000,
                    inner_step_jitter: 0,
                },
                WorkerSpec {
                    id: WorkerId(3),
                    join_at: Time(3000),
                    inner_step_mean: 1000,
                    inner_step_jitter: 0,
                },
            ],
            injects: vec![],
            inner_steps: 2,
            target_outer_steps: 4,
            horizon: Time(1_000_000),
            heartbeat_period: 100_000,
            heartbeat_miss_threshold: 5,
            base_latency: 100,
            bandwidth_bpus: 10,
            state_bytes: 100,
        }
    }

    #[test]
    fn late_joiner_pays_fetch_latency() {
        use crate::policy::BaselinePolicy;
        let mut sim = Simulator::new(late_joiner_scenario());
        let mut policy = BaselinePolicy::new();
        sim.run(&mut policy);
        // transfer_duration(state_bytes=100) = base_latency(100) + 100/bw(10) = 110.
        assert_eq!(sim.metrics().joiner_stall_time, 110);
        let started = sim
            .trace()
            .events()
            .iter()
            .find_map(|e| match e {
                Event::JoinFetchStarted { at, id } if *id == WorkerId(3) => Some(at.0),
                _ => None,
            })
            .expect("JoinFetchStarted for w3");
        let joined = sim
            .trace()
            .events()
            .iter()
            .find_map(|e| match e {
                Event::WorkerJoined { at, id } if *id == WorkerId(3) => Some(at.0),
                _ => None,
            })
            .expect("WorkerJoined for w3");
        assert_eq!(started, 3000);
        assert_eq!(joined - started, 110);
    }

    #[test]
    fn late_joiner_crashed_before_join_does_not_fetch() {
        use crate::policy::BaselinePolicy;
        let mut sc = late_joiner_scenario();
        // Crash worker 3 before its join time (3000) — it can never join.
        sc.injects.push(Inject::Crash {
            id: WorkerId(3),
            at: Time(1000),
        });
        let mut sim = Simulator::new(sc);
        let mut policy = BaselinePolicy::new();
        sim.run(&mut policy);
        assert_eq!(
            sim.metrics().joiner_stall_time,
            0,
            "a crashed pre-join worker must not fetch"
        );
        let started = sim
            .trace()
            .events()
            .iter()
            .any(|e| matches!(e, Event::JoinFetchStarted { id, .. } if *id == WorkerId(3)));
        assert!(
            !started,
            "no JoinFetchStarted for a crashed pre-join worker"
        );
    }

    #[test]
    fn late_joiner_enters_at_outer_step_boundary() {
        use crate::policy::BaselinePolicy;
        let mut sim = Simulator::new(late_joiner_scenario());
        let mut policy = BaselinePolicy::new();
        sim.run(&mut policy);
        // w3's fetch completes mid-round-1, so it enters only at the round-1→2
        // boundary: it must appear in resolutions of round >= 2, never round 0 or 1.
        let mut w3_rounds: Vec<u64> = sim
            .trace()
            .events()
            .iter()
            .filter_map(|e| match e {
                Event::OuterStepResolved {
                    round,
                    participants,
                    ..
                } if participants.contains(&WorkerId(3)) => Some(*round),
                _ => None,
            })
            .collect();
        w3_rounds.sort_unstable();
        assert!(
            !w3_rounds.is_empty(),
            "w3 should participate in at least one round"
        );
        assert!(
            w3_rounds.iter().all(|&r| r >= 2),
            "w3 entered too early: {w3_rounds:?}"
        );
        let activated = sim
            .trace()
            .events()
            .iter()
            .any(|e| matches!(e, Event::WorkerActivated { id, .. } if *id == WorkerId(3)));
        assert!(activated, "w3 should be activated at the boundary");
    }

    #[test]
    fn apply_inject_crash_marks_crashed_but_keeps_membership() {
        let mut sim = Simulator::new(one_worker_scenario());
        sim.membership.insert(WorkerId(0));
        sim.clock = Time(5000);
        sim.apply_inject(0);
        // A crash marks the worker dead but does NOT remove it from membership —
        // the heartbeat monitor evicts it later once the silence is detected.
        assert_eq!(sim.workers[&WorkerId(0)].state, WorkerState::Crashed);
        assert!(sim.membership.contains(WorkerId(0)));
        assert_eq!(
            sim.trace().events(),
            &[Event::WorkerCrashed {
                at: Time(5000),
                id: WorkerId(0)
            }]
        );
    }
}
