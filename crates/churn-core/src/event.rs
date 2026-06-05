//! The typed trace events the simulator emits. The ordered list of these IS the
//! golden-test artifact and the thing diffed between policies. Every variant
//! carries the logical time it occurred at.

use crate::ids::WorkerId;
use crate::time::Time;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum Event {
    WorkerJoined {
        at: Time,
        id: WorkerId,
    },
    JoinFetchStarted {
        at: Time,
        id: WorkerId,
    },
    WorkerActivated {
        at: Time,
        id: WorkerId,
    },
    WorkerLeft {
        at: Time,
        id: WorkerId,
    },
    WorkerCrashed {
        at: Time,
        id: WorkerId,
    },
    WorkerSlowed {
        at: Time,
        id: WorkerId,
        factor: u32,
    },
    InnerStepDone {
        at: Time,
        id: WorkerId,
        round: u64,
        step: u32,
    },
    BarrierOpened {
        at: Time,
        round: u64,
        deadline: Option<Time>,
    },
    MemberArrived {
        at: Time,
        id: WorkerId,
        round: u64,
    },
    HeartbeatMiss {
        at: Time,
        id: WorkerId,
    },
    WorkerEvicted {
        at: Time,
        id: WorkerId,
    },
    WorkerSidelined {
        at: Time,
        id: WorkerId,
        round: u64,
    },
    WorkerRestored {
        at: Time,
        id: WorkerId,
    },
    PartitionSet {
        at: Time,
    },
    PartitionCleared {
        at: Time,
    },
    OuterStepResolved {
        at: Time,
        round: u64,
        participants: Vec<WorkerId>,
    },
}

impl Event {
    pub fn at(&self) -> Time {
        match self {
            Event::WorkerJoined { at, .. }
            | Event::JoinFetchStarted { at, .. }
            | Event::WorkerActivated { at, .. }
            | Event::WorkerLeft { at, .. }
            | Event::WorkerCrashed { at, .. }
            | Event::WorkerSlowed { at, .. }
            | Event::InnerStepDone { at, .. }
            | Event::BarrierOpened { at, .. }
            | Event::MemberArrived { at, .. }
            | Event::HeartbeatMiss { at, .. }
            | Event::WorkerEvicted { at, .. }
            | Event::WorkerSidelined { at, .. }
            | Event::WorkerRestored { at, .. }
            | Event::PartitionSet { at }
            | Event::PartitionCleared { at }
            | Event::OuterStepResolved { at, .. } => *at,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn at_returns_event_time() {
        let e = Event::WorkerJoined {
            at: Time(42),
            id: WorkerId(1),
        };
        assert_eq!(e.at(), Time(42));
    }

    #[test]
    fn round_trips_through_json() {
        let e = Event::OuterStepResolved {
            at: Time(1000),
            round: 3,
            participants: vec![WorkerId(0), WorkerId(1)],
        };
        let json = serde_json::to_string(&e).unwrap();
        let back: Event = serde_json::from_str(&json).unwrap();
        assert_eq!(e, back);
        assert!(json.contains("\"kind\":\"OuterStepResolved\""));
    }

    #[test]
    fn sidelined_round_trips_through_json() {
        let e = Event::WorkerSidelined {
            at: Time(500),
            id: WorkerId(3),
            round: 2,
        };
        let json = serde_json::to_string(&e).unwrap();
        assert!(json.contains("\"kind\":\"WorkerSidelined\""));
        assert_eq!(serde_json::from_str::<Event>(&json).unwrap(), e);
        assert_eq!(e.at(), Time(500));
    }

    #[test]
    fn join_fetch_started_round_trips_through_json() {
        let e = Event::JoinFetchStarted {
            at: Time(3000),
            id: WorkerId(3),
        };
        let json = serde_json::to_string(&e).unwrap();
        assert!(json.contains("\"kind\":\"JoinFetchStarted\""));
        assert_eq!(serde_json::from_str::<Event>(&json).unwrap(), e);
        assert_eq!(e.at(), Time(3000));
    }
}
