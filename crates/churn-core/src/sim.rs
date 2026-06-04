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
use crate::worker::{Worker, WorkerState};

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
        };
        sim.seed_workers();
        sim.schedule_injects();
        sim
    }

    fn seed_workers(&mut self) {
        for spec in &self.scenario.workers.clone() {
            let w = Worker::new(spec.id, spec.inner_step_mean, spec.inner_step_jitter);
            self.workers.insert(spec.id, w);
            // Initial cohort (join_at == 0) starts a state fetch immediately;
            // later joiners are scheduled at their join time.
            self.queue.schedule(spec.join_at, Op::JoinFetchComplete { id: spec.id });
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
                if let Some(w) = self.workers.get_mut(&id) {
                    w.crash();
                }
                self.membership.remove(id);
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
                self.emit(Event::WorkerSlowed { at: self.clock, id, factor });
            }
            Inject::Partition { groups, .. } => {
                self.network.set_partition(groups);
                self.emit(Event::PartitionSet { at: self.clock });
            }
            Inject::ClearPartition { .. } => {
                self.network.clear_partition();
                self.emit(Event::PartitionCleared { at: self.clock });
            }
        }
    }

    pub fn trace(&self) -> &Trace {
        &self.trace
    }

    pub fn metrics(&self) -> &Metrics {
        &self.metrics
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenario::WorkerSpec;

    fn one_worker_scenario() -> Scenario {
        Scenario {
            seed: 1,
            workers: vec![WorkerSpec {
                id: WorkerId(0),
                join_at: Time::ZERO,
                inner_step_mean: 1000,
                inner_step_jitter: 0,
            }],
            injects: vec![Inject::Crash { id: WorkerId(0), at: Time(5000) }],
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

    #[test]
    fn apply_inject_crash_records_event_and_removes_membership() {
        let mut sim = Simulator::new(one_worker_scenario());
        sim.membership.insert(WorkerId(0));
        sim.clock = Time(5000);
        sim.apply_inject(0);
        assert_eq!(sim.workers[&WorkerId(0)].state, WorkerState::Crashed);
        assert!(!sim.membership.contains(WorkerId(0)));
        assert_eq!(
            sim.trace().events(),
            &[Event::WorkerCrashed { at: Time(5000), id: WorkerId(0) }]
        );
    }
}
