//! The single pluggable seam. The engine owns time/membership/network/events;
//! a `Policy` owns only the round decisions. Phase 1 ships [`BaselinePolicy`],
//! which mirrors PRIME/PCCL today: the barrier waits for everyone, dead nodes
//! are evicted by heartbeat, and stragglers block the round.

use crate::ids::WorkerId;
use crate::membership::Membership;
use crate::time::Time;

/// What the policy decides when a barrier opens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BarrierPlan {
    /// Soft deadline; `None` means "wait indefinitely for full membership". The
    /// quorum/partial-participation decision is made by the policy in `on_deadline`,
    /// so the engine only needs the deadline here.
    pub deadline: Option<Time>,
}

/// What the policy asks the engine to do to one worker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// Do nothing.
    None,
    /// Remove the worker from membership (same path as a dead node).
    Evict(WorkerId),
    /// Exclude from this round only; keep in membership.
    Sideline(WorkerId),
}

/// How the round resolves when the deadline fires.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RoundResolution {
    /// Resolve the outer step with exactly `participants`; evict each id in
    /// `evict` (persistently-slow nodes). The engine derives the sidelined set as
    /// `membership − participants − evict` and emits `WorkerSidelined` for them.
    Resolve {
        participants: Vec<WorkerId>,
        evict: Vec<WorkerId>,
    },
    /// Keep waiting (quorum not yet met).
    Wait,
}

pub trait Policy {
    /// Called when all current members have finished their inner steps and the
    /// barrier opens. Returns the deadline + quorum for this round.
    fn on_barrier_open(&mut self, m: &Membership, clock: Time) -> BarrierPlan;

    /// Called as each member arrives at the open barrier.
    fn on_member_arrived(&mut self, id: WorkerId, clock: Time) -> Action;

    /// Called when a worker misses the heartbeat threshold.
    fn on_heartbeat_miss(&mut self, id: WorkerId) -> Action;

    /// Called when the round's deadline fires. `arrived` lists who reached the
    /// barrier in arrival order.
    fn on_deadline(&mut self, arrived: &[WorkerId], m: &Membership) -> RoundResolution;
}

/// Phase-1 baseline mirroring PRIME/PCCL: no soft deadline, full quorum, evict on
/// heartbeat miss, stragglers block (the round resolves only once everyone arrives).
#[derive(Debug, Default)]
pub struct BaselinePolicy;

impl BaselinePolicy {
    pub fn new() -> Self {
        BaselinePolicy
    }
}

impl Policy for BaselinePolicy {
    fn on_barrier_open(&mut self, _m: &Membership, _clock: Time) -> BarrierPlan {
        BarrierPlan { deadline: None }
    }

    fn on_member_arrived(&mut self, _id: WorkerId, _clock: Time) -> Action {
        Action::None
    }

    fn on_heartbeat_miss(&mut self, id: WorkerId) -> Action {
        Action::Evict(id)
    }

    fn on_deadline(&mut self, arrived: &[WorkerId], m: &Membership) -> RoundResolution {
        // Baseline has no soft deadline, so this only fires when membership is
        // already complete (the engine resolves on full arrival). Require all,
        // and never evict or sideline.
        if arrived.len() >= m.len() && !m.is_empty() {
            RoundResolution::Resolve {
                participants: arrived.to_vec(),
                evict: Vec::new(),
            }
        } else {
            RoundResolution::Wait
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn membership(n: u32) -> Membership {
        let mut m = Membership::new();
        for i in 0..n {
            m.insert(WorkerId(i));
        }
        m
    }

    #[test]
    fn baseline_waits_for_everyone_with_no_deadline() {
        let mut p = BaselinePolicy::new();
        let plan = p.on_barrier_open(&membership(3), Time(0));
        assert_eq!(plan.deadline, None);
    }

    #[test]
    fn baseline_evicts_on_heartbeat_miss() {
        let mut p = BaselinePolicy::new();
        assert_eq!(p.on_heartbeat_miss(WorkerId(2)), Action::Evict(WorkerId(2)));
    }

    #[test]
    fn baseline_resolves_only_when_all_arrived() {
        let mut p = BaselinePolicy::new();
        let m = membership(3);
        assert_eq!(
            p.on_deadline(&[WorkerId(0), WorkerId(1)], &m),
            RoundResolution::Wait
        );
        let all = vec![WorkerId(0), WorkerId(1), WorkerId(2)];
        assert_eq!(
            p.on_deadline(&all, &m),
            RoundResolution::Resolve {
                participants: all,
                evict: Vec::new(),
            }
        );
    }
}
