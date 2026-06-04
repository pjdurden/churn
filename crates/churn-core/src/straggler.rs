//! `StragglerPolicy` (phase 2): the missing middle between PRIME's "alive vs dead".
//! It estimates a per-round soft deadline from a rolling history of arrival offsets
//! (`median + k·MAD`, robust to the slow outlier), and at the deadline resolves the
//! round with a quorum — sidelining late-but-alive nodes and evicting persistently
//! slow ones. A pure `Policy` impl: it owns only the decisions, never touches time,
//! membership, the network, or the trace.

use std::collections::{BTreeMap, VecDeque};

use crate::ids::WorkerId;
use crate::membership::Membership;
use crate::policy::{Action, BarrierPlan, Policy, RoundResolution};
use crate::time::Time;

/// Tunables. Scenarios stay policy-agnostic; the harness picks the config.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StragglerConfig {
    /// MAD multiplier in the deadline estimate (`median + k·MAD`).
    pub k: f64,
    /// Fraction of current membership required to resolve at the deadline.
    pub quorum: f64,
    /// Consecutive sidelines before a node is evicted.
    pub max_sidelines: u32,
    /// Rolling window length, in rounds, for the arrival-offset distribution.
    pub history: usize,
    /// Floor (µs) on the deadline offset, so it is always `> 0`.
    pub min_deadline: u64,
}

impl Default for StragglerConfig {
    fn default() -> Self {
        StragglerConfig {
            k: 3.0,
            quorum: 0.75,
            max_sidelines: 3,
            history: 8,
            min_deadline: 1,
        }
    }
}

#[derive(Debug)]
pub struct StragglerPolicy {
    cfg: StragglerConfig,
    /// Clock at which the current round's barrier opened.
    barrier_open: Time,
    /// This round's per-arrival offsets (`clock − barrier_open`).
    round_offsets: Vec<u64>,
    /// One entry per recent round (that round's offsets); capped at `history` rounds.
    offset_history: VecDeque<Vec<u64>>,
    /// Per-worker count of consecutive rounds sidelined.
    consecutive_sidelines: BTreeMap<WorkerId, u32>,
}

impl StragglerPolicy {
    pub fn new(cfg: StragglerConfig) -> Self {
        StragglerPolicy {
            cfg,
            barrier_open: Time::ZERO,
            round_offsets: Vec::new(),
            offset_history: VecDeque::new(),
            consecutive_sidelines: BTreeMap::new(),
        }
    }

    /// Median of a non-empty slice (copies + sorts; integer, deterministic).
    fn median(values: &[u64]) -> u64 {
        debug_assert!(!values.is_empty());
        let mut v = values.to_vec();
        v.sort_unstable();
        let n = v.len();
        if n % 2 == 1 {
            v[n / 2]
        } else {
            // saturating: offsets are bounded microseconds in practice, but this
            // keeps the median arithmetic correct even on pathological inputs.
            (v[n / 2 - 1].saturating_add(v[n / 2])) / 2
        }
    }

    /// Deadline offset estimate `median + k·MAD` over the flattened history, floored
    /// at `min_deadline`. `None` if there is no history yet (cold start).
    fn deadline_offset(&self) -> Option<u64> {
        let flat: Vec<u64> = self.offset_history.iter().flatten().copied().collect();
        if flat.is_empty() {
            return None;
        }
        let med = Self::median(&flat);
        let devs: Vec<u64> = flat.iter().map(|&x| x.abs_diff(med)).collect();
        let mad = Self::median(&devs);
        // Round to the nearest µs (not truncate). `k.max(0.0)` clamps a negative or
        // NaN `k` to 0 (f64::max returns the non-NaN operand), so an invalid config
        // simply disables the MAD widening rather than behaving surprisingly.
        let widening = (self.cfg.k.max(0.0) * mad as f64).round() as u64;
        let off = med.saturating_add(widening);
        Some(off.max(self.cfg.min_deadline))
    }
}

impl Policy for StragglerPolicy {
    fn on_barrier_open(&mut self, _m: &Membership, clock: Time) -> BarrierPlan {
        self.barrier_open = clock;
        self.round_offsets.clear();
        match self.deadline_offset() {
            Some(off) => BarrierPlan {
                deadline: Some(clock.saturating_add(off)),
            },
            None => BarrierPlan { deadline: None },
        }
    }

    fn on_member_arrived(&mut self, _id: WorkerId, clock: Time) -> Action {
        self.round_offsets
            .push(clock.0.saturating_sub(self.barrier_open.0));
        Action::None
    }

    fn on_heartbeat_miss(&mut self, id: WorkerId) -> Action {
        Action::Evict(id)
    }

    fn on_deadline(&mut self, arrived: &[WorkerId], m: &Membership) -> RoundResolution {
        let need = m.quorum_size(self.cfg.quorum);
        if m.is_empty() || arrived.len() < need {
            // Not enough yet — keep waiting and keep accumulating arrivals; fold the
            // offsets into history only when the round actually resolves.
            return RoundResolution::Wait;
        }
        // Resolving: fold this round's offsets into the rolling history.
        self.offset_history
            .push_back(std::mem::take(&mut self.round_offsets));
        while self.offset_history.len() > self.cfg.history {
            self.offset_history.pop_front();
        }
        // Graduated response over the (sorted) membership: timely arrivals reset
        // their counter; the rest are sidelined, and evicted once they reach M.
        // A BTreeSet gives O(log n) arrival lookups (no HashSet → determinism-clean).
        let arrived_set: std::collections::BTreeSet<WorkerId> = arrived.iter().copied().collect();
        let mut evict = Vec::new();
        for id in m.ids() {
            if arrived_set.contains(id) {
                self.consecutive_sidelines.remove(id);
            } else {
                let c = self.consecutive_sidelines.entry(*id).or_insert(0);
                *c += 1;
                if *c >= self.cfg.max_sidelines {
                    evict.push(*id);
                    self.consecutive_sidelines.remove(id);
                }
            }
        }
        RoundResolution::Resolve {
            participants: arrived.to_vec(),
            evict,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(n: u32) -> Membership {
        let mut m = Membership::new();
        for i in 0..n {
            m.insert(WorkerId(i));
        }
        m
    }

    #[test]
    fn cold_start_has_no_deadline() {
        let mut p = StragglerPolicy::new(StragglerConfig::default());
        assert_eq!(p.on_barrier_open(&m(3), Time(1000)).deadline, None);
    }

    #[test]
    fn median_handles_odd_and_even() {
        assert_eq!(StragglerPolicy::median(&[5, 1, 3]), 3);
        assert_eq!(StragglerPolicy::median(&[1, 3, 5, 9]), 4); // (3+5)/2
    }

    #[test]
    fn deadline_offset_is_median_plus_k_mad_floored() {
        let mut p = StragglerPolicy::new(StragglerConfig {
            k: 2.0,
            min_deadline: 1,
            ..StragglerConfig::default()
        });
        // history: one round with offsets [10, 12, 14, 100]
        p.offset_history.push_back(vec![10, 12, 14, 100]);
        // median([10,12,14,100]) = (12+14)/2 = 13
        // devs = [3,1,1,87] -> median = (1+3)/2 = 2 ; off = 13 + 2*2 = 17
        assert_eq!(p.deadline_offset(), Some(17));
        let plan = p.on_barrier_open(&m(4), Time(1000));
        assert_eq!(plan.deadline, Some(Time(1017)));
    }

    #[test]
    fn deadline_offset_respects_min_floor() {
        let mut p = StragglerPolicy::new(StragglerConfig {
            k: 3.0,
            min_deadline: 50,
            ..StragglerConfig::default()
        });
        // all-equal offsets -> median = v, MAD = 0 -> off = v, floored to 50
        p.offset_history.push_back(vec![0, 0, 0]);
        assert_eq!(p.deadline_offset(), Some(50));
    }

    #[test]
    fn below_quorum_waits() {
        let mut p = StragglerPolicy::new(StragglerConfig::default());
        // 4 members, quorum 0.75 -> need ceil(3.0) = 3; only 2 arrived
        let r = p.on_deadline(&[WorkerId(0), WorkerId(1)], &m(4));
        assert_eq!(r, RoundResolution::Wait);
    }

    #[test]
    fn quorum_resolves_and_sidelines_the_absent() {
        let mut p = StragglerPolicy::new(StragglerConfig::default());
        // 4 members, 3 arrived -> resolve with those 3, no eviction (first sideline)
        let arrived = vec![WorkerId(0), WorkerId(1), WorkerId(2)];
        let r = p.on_deadline(&arrived, &m(4));
        assert_eq!(
            r,
            RoundResolution::Resolve {
                participants: arrived,
                evict: Vec::new()
            }
        );
        assert_eq!(p.consecutive_sidelines.get(&WorkerId(3)), Some(&1));
    }

    #[test]
    fn graduated_eviction_after_max_sidelines() {
        let mut p = StragglerPolicy::new(StragglerConfig {
            max_sidelines: 3,
            ..StragglerConfig::default()
        });
        let arrived = vec![WorkerId(0), WorkerId(1), WorkerId(2)];
        // sideline w3 three times: rounds 1 & 2 sideline, round 3 evicts
        let r1 = p.on_deadline(&arrived, &m(4));
        assert!(matches!(r1, RoundResolution::Resolve { ref evict, .. } if evict.is_empty()));
        let r2 = p.on_deadline(&arrived, &m(4));
        assert!(matches!(r2, RoundResolution::Resolve { ref evict, .. } if evict.is_empty()));
        let r3 = p.on_deadline(&arrived, &m(4));
        assert_eq!(
            r3,
            RoundResolution::Resolve {
                participants: arrived,
                evict: vec![WorkerId(3)],
            }
        );
    }

    #[test]
    fn timely_arrival_resets_the_sideline_counter() {
        let mut p = StragglerPolicy::new(StragglerConfig::default());
        let three = vec![WorkerId(0), WorkerId(1), WorkerId(2)];
        let all = vec![WorkerId(0), WorkerId(1), WorkerId(2), WorkerId(3)];
        p.on_deadline(&three, &m(4)); // w3 sidelined -> count 1
        assert_eq!(p.consecutive_sidelines.get(&WorkerId(3)), Some(&1));
        p.on_deadline(&all, &m(4)); // w3 timely -> counter cleared
        assert_eq!(p.consecutive_sidelines.get(&WorkerId(3)), None);
    }

    #[test]
    fn config_round_trips_through_json() {
        let cfg = StragglerConfig {
            k: 2.5,
            quorum: 0.8,
            max_sidelines: 4,
            history: 6,
            min_deadline: 2,
        };
        let json = serde_json::to_string(&cfg).unwrap();
        let back: StragglerConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back.k, 2.5);
        assert_eq!(back.quorum, 0.8);
        assert_eq!(back.max_sidelines, 4);
        assert_eq!(back.history, 6);
        assert_eq!(back.min_deadline, 2);
    }
}
