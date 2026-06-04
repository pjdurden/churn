//! Declarative description of a run: who starts, their timing, the timed
//! membership/fault injects, and the DiLoCo + network parameters. Serde-loadable
//! from JSON so the `scenarios/` library is data, not code.

use crate::ids::WorkerId;
use crate::time::Time;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerSpec {
    pub id: WorkerId,
    /// When the worker joins (`Time(0)` for the initial cohort).
    pub join_at: Time,
    pub inner_step_mean: u64,
    pub inner_step_jitter: u64,
}

/// A timed change to membership or the network.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op")]
pub enum Inject {
    Crash {
        id: WorkerId,
        at: Time,
    },
    Leave {
        id: WorkerId,
        at: Time,
    },
    Slow {
        id: WorkerId,
        at: Time,
        factor: u32,
    },
    Partition {
        at: Time,
        groups: Vec<Vec<WorkerId>>,
    },
    ClearPartition {
        at: Time,
    },
    Restore {
        id: WorkerId,
        at: Time,
    },
}

impl Inject {
    pub fn at(&self) -> Time {
        match self {
            Inject::Crash { at, .. }
            | Inject::Leave { at, .. }
            | Inject::Slow { at, .. }
            | Inject::Partition { at, .. }
            | Inject::ClearPartition { at }
            | Inject::Restore { at, .. } => *at,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Scenario {
    pub seed: u64,
    pub workers: Vec<WorkerSpec>,
    #[serde(default)]
    pub injects: Vec<Inject>,
    /// Inner steps per outer step (the DiLoCo `H`).
    pub inner_steps: u32,
    /// Stop after this many resolved outer steps.
    pub target_outer_steps: u64,
    /// Hard stop if the target is never reached.
    pub horizon: Time,
    pub heartbeat_period: u64,
    pub heartbeat_miss_threshold: u32,
    pub base_latency: u64,
    /// Bytes per microsecond of aggregate bandwidth.
    pub bandwidth_bpus: u64,
    /// Payload size (bytes) of the per-round collective. Phase 1 uses this only for
    /// the collective's bandwidth term; it does NOT yet model joiner state-fetch
    /// duration (that, via `Network::transfer_duration`, is deferred — see the plan's
    /// "joiner-stall modeling" follow-up).
    pub state_bytes: u64,
}

impl Scenario {
    pub fn from_json(s: &str) -> Result<Scenario, serde_json::Error> {
        serde_json::from_str(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inject_at_returns_time() {
        assert_eq!(
            Inject::Crash {
                id: WorkerId(1),
                at: Time(50)
            }
            .at(),
            Time(50)
        );
    }

    #[test]
    fn restore_inject_parses() {
        let j = r#"{"op":"Restore","id":3,"at":14000}"#;
        let inj: Inject = serde_json::from_str(j).unwrap();
        assert_eq!(
            inj,
            Inject::Restore {
                id: WorkerId(3),
                at: Time(14000)
            }
        );
        assert_eq!(inj.at(), Time(14000));
    }

    #[test]
    fn scenario_parses_from_json() {
        let json = r#"{
            "seed": 7,
            "workers": [
                {"id": 0, "join_at": 0, "inner_step_mean": 1000, "inner_step_jitter": 0}
            ],
            "injects": [{"op": "Crash", "id": 0, "at": 5000}],
            "inner_steps": 4,
            "target_outer_steps": 2,
            "horizon": 1000000,
            "heartbeat_period": 1000,
            "heartbeat_miss_threshold": 3,
            "base_latency": 100,
            "bandwidth_bpus": 10,
            "state_bytes": 1000
        }"#;
        let s = Scenario::from_json(json).unwrap();
        assert_eq!(s.seed, 7);
        assert_eq!(s.workers.len(), 1);
        assert_eq!(
            s.injects[0],
            Inject::Crash {
                id: WorkerId(0),
                at: Time(5000)
            }
        );
        assert_eq!(s.inner_steps, 4);
    }
}
