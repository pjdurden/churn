//! Run summary. Phase 1 is for relative comparison between policies, not absolute
//! throughput — these numbers are meaningful as A/B deltas on identical seeds.

use crate::time::Time;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Metrics {
    /// Logical time the target-th outer step resolved (or the horizon if unmet).
    pub wall_clock: Time,
    pub outer_steps_completed: u64,
    /// Worker-time spent on inner steps that completed in their own round. Steps
    /// still in flight when a round moves on, or when the run ends, do not count.
    pub compute_busy_time: u64,
    /// Worker-time blocked at barriers waiting on the slowest arrivals, summed over
    /// the workers waiting (three workers idle for 1 ms is 3 ms).
    pub straggler_stall_time: u64,
    /// Time spent waiting on joiners fetching shared state.
    pub joiner_stall_time: u64,
    pub evictions: u64,
    /// Number of WorkerSidelined events (late-but-alive exclusions, not evictions).
    pub sidelines: u64,
}

impl Metrics {
    pub fn new() -> Self {
        Metrics {
            wall_clock: Time::ZERO,
            outer_steps_completed: 0,
            compute_busy_time: 0,
            straggler_stall_time: 0,
            joiner_stall_time: 0,
            evictions: 0,
            sidelines: 0,
        }
    }

    /// Fraction of (busy + straggler-stall) worker-time spent doing compute. 1.0
    /// means no stall. Collective time and discarded steps are not included, so this
    /// is a barrier-idleness measure. Returns 1.0 when no time has elapsed.
    pub fn utilization(&self) -> f64 {
        let denom = self.compute_busy_time + self.straggler_stall_time;
        if denom == 0 {
            return 1.0;
        }
        self.compute_busy_time as f64 / denom as f64
    }
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utilization_is_one_when_no_stall() {
        let mut m = Metrics::new();
        m.compute_busy_time = 1000;
        assert_eq!(m.utilization(), 1.0);
    }

    #[test]
    fn utilization_drops_with_straggler_stall() {
        let mut m = Metrics::new();
        m.compute_busy_time = 750;
        m.straggler_stall_time = 250;
        assert_eq!(m.utilization(), 0.75);
    }

    #[test]
    fn empty_metrics_utilization_is_one() {
        assert_eq!(Metrics::new().utilization(), 1.0);
    }

    #[test]
    fn new_metrics_has_zero_sidelines() {
        assert_eq!(Metrics::new().sidelines, 0);
    }
}
