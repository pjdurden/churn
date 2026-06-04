//! A simulated worker: its lifecycle state, per-inner-step timing, and heartbeat clock.

use crate::ids::WorkerId;
use crate::time::Time;
use serde::{Deserialize, Serialize};

/// Worker lifecycle. The legal transitions are enforced by [`Worker`] methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkerState {
    /// Fetching shared state before its first outer step.
    Joining,
    /// Participating normally.
    Active,
    /// Alive but its inner steps are running slow.
    Slow,
    /// Stopped responding (no more inner steps, no more heartbeats).
    Crashed,
    /// Gracefully departed.
    Left,
}

#[derive(Debug, Clone)]
pub struct Worker {
    pub id: WorkerId,
    pub state: WorkerState,
    /// Mean inner-step duration (microseconds).
    pub inner_step_mean: u64,
    /// Original mean before any slowdown, so `restore` is exact.
    pub base_inner_step_mean: u64,
    /// Uniform jitter (± microseconds) around the mean.
    pub inner_step_jitter: u64,
    /// Logical time of the last heartbeat this worker emitted.
    pub last_heartbeat: Time,
}

impl Worker {
    pub fn new(id: WorkerId, inner_step_mean: u64, inner_step_jitter: u64) -> Self {
        Worker {
            id,
            state: WorkerState::Joining,
            inner_step_mean,
            base_inner_step_mean: inner_step_mean,
            inner_step_jitter,
            last_heartbeat: Time::ZERO,
        }
    }

    /// True while the worker emits heartbeats and makes progress.
    pub fn is_alive(&self) -> bool {
        matches!(
            self.state,
            WorkerState::Active | WorkerState::Slow | WorkerState::Joining
        )
    }

    /// True if the worker counts toward the current participant set.
    pub fn is_participating(&self) -> bool {
        matches!(self.state, WorkerState::Active | WorkerState::Slow)
    }

    pub fn activate(&mut self) {
        if self.state == WorkerState::Joining {
            self.state = WorkerState::Active;
        }
    }

    /// Apply a slowdown by setting the mean to `factor ×` the base mean.
    pub fn make_slow(&mut self, factor: u32) {
        self.inner_step_mean = self.base_inner_step_mean.saturating_mul(factor as u64);
        if self.is_alive() {
            self.state = WorkerState::Slow;
        }
    }

    /// Undo a slowdown: restore the base mean and return a `Slow` worker to `Active`.
    pub fn restore(&mut self) {
        self.inner_step_mean = self.base_inner_step_mean;
        if self.state == WorkerState::Slow {
            self.state = WorkerState::Active;
        }
    }

    pub fn crash(&mut self) {
        self.state = WorkerState::Crashed;
    }

    pub fn leave(&mut self) {
        self.state = WorkerState::Left;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w() -> Worker {
        Worker::new(WorkerId(0), 1000, 100)
    }

    #[test]
    fn new_worker_is_joining_and_alive() {
        let w = w();
        assert_eq!(w.state, WorkerState::Joining);
        assert!(w.is_alive());
        assert!(!w.is_participating());
    }

    #[test]
    fn activate_moves_joining_to_active() {
        let mut w = w();
        w.activate();
        assert_eq!(w.state, WorkerState::Active);
        assert!(w.is_participating());
    }

    #[test]
    fn make_slow_multiplies_mean_and_flags_state() {
        let mut w = w();
        w.activate();
        w.make_slow(5);
        assert_eq!(w.inner_step_mean, 5000);
        assert_eq!(w.state, WorkerState::Slow);
    }

    #[test]
    fn crashed_worker_is_not_alive() {
        let mut w = w();
        w.crash();
        assert!(!w.is_alive());
        assert!(!w.is_participating());
    }

    #[test]
    fn restore_undoes_make_slow() {
        let mut w = w();
        w.activate();
        w.make_slow(5);
        assert_eq!(w.inner_step_mean, 5000);
        assert_eq!(w.state, WorkerState::Slow);
        w.restore();
        assert_eq!(w.inner_step_mean, 1000);
        assert_eq!(w.state, WorkerState::Active);
    }
}
