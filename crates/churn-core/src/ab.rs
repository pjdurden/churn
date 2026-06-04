//! A/B harness: run the SAME scenario + seed under both policies and report the
//! delta. Same seed ⇒ deterministic, directly comparable.

use crate::metrics::Metrics;
use crate::policy::BaselinePolicy;
use crate::scenario::Scenario;
use crate::sim::Simulator;
use crate::straggler::{StragglerConfig, StragglerPolicy};

/// Both runs' metrics plus convenience deltas.
#[derive(Debug, Clone)]
pub struct AbResult {
    pub baseline: Metrics,
    pub straggler: Metrics,
}

impl AbResult {
    /// Baseline wall-clock ÷ straggler wall-clock (>1.0 means the straggler policy
    /// finished sooner). 1.0 if the straggler took zero time.
    pub fn wall_clock_speedup(&self) -> f64 {
        if self.straggler.wall_clock.0 == 0 {
            return 1.0;
        }
        self.baseline.wall_clock.0 as f64 / self.straggler.wall_clock.0 as f64
    }

    /// Straggler utilization − baseline utilization (>0 means improvement).
    pub fn utilization_gain(&self) -> f64 {
        self.straggler.utilization() - self.baseline.utilization()
    }

    /// Baseline stall − straggler stall (µs saved at the barrier).
    pub fn stall_reduction(&self) -> i64 {
        self.baseline.straggler_stall_time as i64 - self.straggler.straggler_stall_time as i64
    }
}

/// Run `scenario` under `BaselinePolicy` and `StragglerPolicy::new(cfg)`.
pub fn ab_compare(scenario: &Scenario, cfg: StragglerConfig) -> AbResult {
    let mut base_sim = Simulator::new(scenario.clone());
    let mut base = BaselinePolicy::new();
    base_sim.run(&mut base);

    let mut strag_sim = Simulator::new(scenario.clone());
    let mut strag = StragglerPolicy::new(cfg);
    strag_sim.run(&mut strag);

    AbResult {
        baseline: base_sim.metrics().clone(),
        straggler: strag_sim.metrics().clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::WorkerId;
    use crate::scenario::{Inject, WorkerSpec};
    use crate::time::Time;

    fn tiny_scenario() -> Scenario {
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
            injects: Vec::<Inject>::new(),
            inner_steps: 1,
            target_outer_steps: 1,
            horizon: Time(1_000_000),
            heartbeat_period: 100_000,
            heartbeat_miss_threshold: 5,
            base_latency: 100,
            bandwidth_bpus: 10,
            state_bytes: 100,
        }
    }

    #[test]
    fn ab_compare_runs_both_and_is_deterministic() {
        let s = tiny_scenario();
        let a = ab_compare(&s, StragglerConfig::default());
        let b = ab_compare(&s, StragglerConfig::default());
        // No straggler in this scenario: both finish one outer step identically.
        assert_eq!(a.baseline.outer_steps_completed, 1);
        assert_eq!(a.straggler.outer_steps_completed, 1);
        assert_eq!(a.baseline.wall_clock, b.baseline.wall_clock);
        assert_eq!(a.straggler.wall_clock, b.straggler.wall_clock);
    }
}
