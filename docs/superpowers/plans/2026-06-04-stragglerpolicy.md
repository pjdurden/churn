# StragglerPolicy (Phase 2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `StragglerPolicy` to `churn-core` — adaptive deadline + partial-participation quorum + graduated slow-node response — and an A/B harness proving it beats `BaselinePolicy` (wall-clock + utilization) under slow-node scenarios, in the deterministic simulator.

**Architecture:** Extend the existing `Policy` seam with a richer `RoundResolution` (participants + evict) and a `WorkerSidelined` event, then implement `StragglerPolicy` as a pure `Policy` impl that estimates a per-round deadline from a rolling history of arrival offsets and, at the deadline, resolves with a quorum while sidelining/evicting slow nodes. An `ab_compare` helper runs the same scenario under both policies for the A/B.

**Tech Stack:** Rust 2021, existing `churn-core` crate (no new deps). Determinism preserved: integer logical time, sorted `WorkerId`s, seeded RNG; the only float (`StragglerConfig.k`) scales an integer threshold and never affects event ordering.

**Spec:** `docs/superpowers/specs/2026-06-04-stragglerpolicy-design.md`.

**Branch:** Work happens on `feat/straggler-policy` (already created off the merged `master`). Commit each task with `--no-gpg-sign` (the user re-signs with a hardware key — never change git config).

---

## File Structure

```
crates/churn-core/src/
  event.rs        # modify: add WorkerSidelined + WorkerRestored variants
  metrics.rs      # modify: add `sidelines` field
  policy.rs       # modify: BarrierPlan{deadline}; RoundResolution{participants,evict}; BaselinePolicy
  worker.rs       # modify: base_inner_step_mean + restore()
  scenario.rs     # modify: Inject::Restore
  sim.rs          # modify: resolve_round (record_eviction, evict list, sideline emit); apply Inject::Restore
  straggler.rs    # NEW: StragglerConfig + StragglerPolicy + unit tests
  ab.rs           # NEW: AbResult + ab_compare
  lib.rs          # modify: wire straggler + ab modules
  bin/run-scenario.rs  # modify: --compare flag
crates/churn-core/tests/
  determinism.rs  # extend: StragglerPolicy determinism
  golden.rs       # add: straggler_persistent golden + behavior assertion
  golden/straggler_persistent.jsonl  # NEW (generated, reviewed, committed)
scenarios/
  persistent_straggler.json  # NEW
  transient_straggler.json   # NEW
```

---

### Task 1: Add `WorkerSidelined` + `WorkerRestored` trace events

**Files:**
- Modify: `crates/churn-core/src/event.rs`

- [ ] **Step 1: Add the two variants**

In `crates/churn-core/src/event.rs`, inside `pub enum Event { ... }`, add these two variants immediately after the `WorkerEvicted { at, id }` variant:

```rust
    WorkerSidelined {
        at: Time,
        id: WorkerId,
        round: u64,
    },
    WorkerRestored {
        at: Time,
        id: WorkerId,
    },
```

- [ ] **Step 2: Add them to `at()`**

In the `impl Event { pub fn at(&self) -> Time { match self { ... } } }`, add the two new arms to the match chain (e.g. right after `Event::WorkerEvicted { at, .. }`):

```rust
            | Event::WorkerSidelined { at, .. }
            | Event::WorkerRestored { at, .. }
```

- [ ] **Step 3: Add a serde round-trip test**

In `event.rs`'s `#[cfg(test)] mod tests`, add:

```rust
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
```

- [ ] **Step 4: Run the test**

Run: `cd ~/churn && cargo test -p churn-core event::`
Expected: PASS (the existing 2 event tests + the new one).

- [ ] **Step 5: Commit**

```bash
cd ~/churn && git add crates/churn-core/src/event.rs && git commit --no-gpg-sign -m "feat(core): add WorkerSidelined and WorkerRestored events"
```

---

### Task 2: Add `Metrics.sidelines`

**Files:**
- Modify: `crates/churn-core/src/metrics.rs`

- [ ] **Step 1: Add the field**

In `crates/churn-core/src/metrics.rs`, in `pub struct Metrics`, add a field after `pub evictions: u64,`:

```rust
    /// Number of WorkerSidelined events (late-but-alive exclusions, not evictions).
    pub sidelines: u64,
```

- [ ] **Step 2: Initialize it**

In `Metrics::new()`, add `sidelines: 0,` after `evictions: 0,`.

- [ ] **Step 3: Add a test**

In `metrics.rs`'s `#[cfg(test)] mod tests`, add:

```rust
    #[test]
    fn new_metrics_has_zero_sidelines() {
        assert_eq!(Metrics::new().sidelines, 0);
    }
```

- [ ] **Step 4: Run the test**

Run: `cd ~/churn && cargo test -p churn-core metrics::`
Expected: PASS (existing 3 + the new one).

- [ ] **Step 5: Commit**

```bash
cd ~/churn && git add crates/churn-core/src/metrics.rs && git commit --no-gpg-sign -m "feat(core): add sidelines metric"
```

---

### Task 3: `BarrierPlan { deadline }` — drop the unused `quorum`

**Files:**
- Modify: `crates/churn-core/src/policy.rs`

The `quorum` field was never read by the engine (quorum is enforced in `on_deadline`). Removing it resolves the PR-review note.

- [ ] **Step 1: Change the struct**

In `crates/churn-core/src/policy.rs`, replace:

```rust
/// What the policy decides when a barrier opens.
#[derive(Debug, Clone, PartialEq)]
pub struct BarrierPlan {
    /// Soft deadline; `None` means "wait indefinitely for full membership".
    pub deadline: Option<Time>,
    /// Fraction of current membership required to resolve the round.
    pub quorum: f64,
}
```

with:

```rust
/// What the policy decides when a barrier opens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BarrierPlan {
    /// Soft deadline; `None` means "wait indefinitely for full membership". The
    /// quorum/partial-participation decision is made by the policy in `on_deadline`,
    /// so the engine only needs the deadline here.
    pub deadline: Option<Time>,
}
```

- [ ] **Step 2: Update `BaselinePolicy::on_barrier_open`**

In `impl Policy for BaselinePolicy`, replace:

```rust
    fn on_barrier_open(&mut self, _m: &Membership, _clock: Time) -> BarrierPlan {
        BarrierPlan {
            deadline: None,
            quorum: 1.0,
        }
    }
```

with:

```rust
    fn on_barrier_open(&mut self, _m: &Membership, _clock: Time) -> BarrierPlan {
        BarrierPlan { deadline: None }
    }
```

- [ ] **Step 3: Fix the policy test that asserted `quorum`**

In `policy.rs`'s `#[cfg(test)] mod tests`, replace the body of `baseline_waits_for_everyone_with_no_deadline`:

```rust
    #[test]
    fn baseline_waits_for_everyone_with_no_deadline() {
        let mut p = BaselinePolicy::new();
        let plan = p.on_barrier_open(&membership(3), Time(0));
        assert_eq!(plan.deadline, None);
    }
```

- [ ] **Step 4: Build (sim.rs reads only `plan.deadline`, so it is unaffected)**

Run: `cd ~/churn && cargo test -p churn-core policy::`
Expected: PASS. If `cargo build` complains anywhere about `quorum`, it means a construction site was missed — search with `grep -rn "quorum:" crates/churn-core/src` and remove the field there.

- [ ] **Step 5: Commit**

```bash
cd ~/churn && git add crates/churn-core/src/policy.rs && git commit --no-gpg-sign -m "refactor(core): drop unused BarrierPlan.quorum"
```

---

### Task 4: `RoundResolution::Resolve { participants, evict }` + engine sideline/evict

This is the engine seam. `on_deadline` now also returns who to evict; the engine evicts them, emits `WorkerSidelined` for the remaining non-participants, then resolves. Re-entrancy is avoided by extracting a `record_eviction` helper that does NOT re-resolve the barrier.

**Files:**
- Modify: `crates/churn-core/src/policy.rs`
- Modify: `crates/churn-core/src/sim.rs`

- [ ] **Step 1: Change `RoundResolution` + `BaselinePolicy::on_deadline`**

In `policy.rs`, replace:

```rust
/// How the round resolves when the deadline fires.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RoundResolution {
    /// Resolve the outer step with exactly these participants.
    Resolve { participants: Vec<WorkerId> },
    /// Keep waiting (no quorum yet).
    Wait,
}
```

with:

```rust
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
```

Then update `BaselinePolicy::on_deadline` to return the new shape:

```rust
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
```

- [ ] **Step 2: Update the `baseline_resolves_only_when_all_arrived` test**

In `policy.rs` tests, replace that test with:

```rust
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
```

- [ ] **Step 3: Refactor `sim.rs` — extract `record_eviction`, rewrite `resolve_round`**

In `sim.rs`, replace the whole `resolve_round` method:

```rust
    /// Resolve the outer step: attribute straggler stall, emit the resolution,
    /// and schedule the modeled collective.
    fn resolve_round(&mut self, policy: &mut dyn Policy) {
        let resolution = policy.on_deadline(&self.arrived, &self.membership);
        let participants = match resolution {
            crate::policy::RoundResolution::Resolve { participants } => participants,
            crate::policy::RoundResolution::Wait => return,
        };
        // Straggler stall = time from barrier open to last arrival (everyone past
        // the barrier idled waiting for the slowest).
        if let Some(opened) = self.barrier_opened_at {
            self.metrics.straggler_stall_time += self.clock.0.saturating_sub(opened.0);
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
```

with this (handles the `evict` list and emits `WorkerSidelined`):

```rust
    /// Resolve the outer step: evict the policy's named slow nodes, sideline the
    /// remaining non-participants, attribute straggler stall, emit the resolution,
    /// and schedule the modeled collective.
    fn resolve_round(&mut self, policy: &mut dyn Policy) {
        let (participants, evict) = match policy.on_deadline(&self.arrived, &self.membership) {
            crate::policy::RoundResolution::Resolve { participants, evict } => (participants, evict),
            crate::policy::RoundResolution::Wait => return,
        };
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
        if let Some(opened) = self.barrier_opened_at {
            self.metrics.straggler_stall_time += self.clock.0.saturating_sub(opened.0);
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
```

- [ ] **Step 4: Make `evict` reuse `record_eviction`**

In `sim.rs`, replace the body of `evict` so it no longer duplicates the removal:

```rust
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
```

- [ ] **Step 5: Run the full crate (baseline behavior must be unchanged)**

Run: `cd ~/churn && cargo test -p churn-core`
Expected: ALL pass, including the existing golden tests (`golden_slow_node`, `golden_crash_evict`) — `BaselinePolicy` returns `evict: vec![]` and full participants, so it never sidelines and the traces are byte-identical.

- [ ] **Step 6: Commit**

```bash
cd ~/churn && git add crates/churn-core/src/policy.rs crates/churn-core/src/sim.rs && git commit --no-gpg-sign -m "feat(core): RoundResolution evict list + engine sideline/evict"
```

---

### Task 5: Transient recovery — `Worker::restore` + `Inject::Restore`

Needed for the transient-straggler scenario: a node slowed, then recovered. The worker remembers its base mean so `restore` is exact.

**Files:**
- Modify: `crates/churn-core/src/worker.rs`
- Modify: `crates/churn-core/src/scenario.rs`
- Modify: `crates/churn-core/src/sim.rs`

- [ ] **Step 1: Worker remembers its base mean; add `restore`**

In `worker.rs`, add a field to `pub struct Worker` after `pub inner_step_mean: u64,`:

```rust
    /// Original mean before any slowdown, so `restore` is exact.
    pub base_inner_step_mean: u64,
```

In `Worker::new`, set it from the argument — replace the struct literal:

```rust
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
```

Replace `make_slow` so it scales the **base** (idempotent, and the inverse of `restore`):

```rust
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
```

- [ ] **Step 2: Worker test for restore**

In `worker.rs` tests, add:

```rust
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
```

Run: `cd ~/churn && cargo test -p churn-core worker::`
Expected: PASS (existing worker tests still pass — `make_slow(5)` on base 1000 still gives 5000 — plus the new one).

- [ ] **Step 3: Add `Inject::Restore`**

In `scenario.rs`, add a variant to `pub enum Inject` after `ClearPartition { at }`:

```rust
    Restore {
        id: WorkerId,
        at: Time,
    },
```

And add its arm to `Inject::at()`:

```rust
            | Inject::Restore { at, .. } => *at,
```

(Insert it into the existing `match` chain, e.g. after `Inject::ClearPartition { at } => *at,` by turning that into part of the chain.)

Concretely, replace the `at()` body:

```rust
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
```

- [ ] **Step 4: Scenario serde test for Restore**

In `scenario.rs` tests, add:

```rust
    #[test]
    fn restore_inject_parses() {
        let j = r#"{"op":"Restore","id":3,"at":14000}"#;
        let inj: Inject = serde_json::from_str(j).unwrap();
        assert_eq!(inj, Inject::Restore { id: WorkerId(3), at: Time(14000) });
        assert_eq!(inj.at(), Time(14000));
    }
```

Run: `cd ~/churn && cargo test -p churn-core scenario::`
Expected: PASS.

- [ ] **Step 5: Apply `Inject::Restore` in the engine**

In `sim.rs`, in `apply_inject`, add a new arm to the `match inject { ... }` after the `Inject::ClearPartition { .. }` arm:

```rust
            Inject::Restore { id, .. } => {
                if let Some(w) = self.workers.get_mut(&id) {
                    w.restore();
                }
                self.emit(Event::WorkerRestored { at: self.clock, id });
            }
```

- [ ] **Step 6: Run the crate**

Run: `cd ~/churn && cargo test -p churn-core`
Expected: ALL pass (baseline goldens still unchanged — no scenario uses `Restore` yet).

- [ ] **Step 7: Commit**

```bash
cd ~/churn && git add crates/churn-core/src/worker.rs crates/churn-core/src/scenario.rs crates/churn-core/src/sim.rs && git commit --no-gpg-sign -m "feat(core): worker restore + Inject::Restore for transient recovery"
```

---

### Task 6: `StragglerConfig` + `StragglerPolicy` (state, median/MAD, deadline)

**Files:**
- Create: `crates/churn-core/src/straggler.rs`
- Modify: `crates/churn-core/src/lib.rs`

- [ ] **Step 1: Create the file with config, struct, helpers, and `on_barrier_open`**

Create `crates/churn-core/src/straggler.rs`:

```rust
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
#[derive(Debug, Clone)]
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
            (v[n / 2 - 1] + v[n / 2]) / 2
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
        let devs: Vec<u64> = flat
            .iter()
            .map(|&x| if x >= med { x - med } else { med - x })
            .collect();
        let mad = Self::median(&devs);
        let off = med.saturating_add((self.cfg.k * mad as f64) as u64);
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

    fn on_deadline(&mut self, _arrived: &[WorkerId], _m: &Membership) -> RoundResolution {
        // Implemented in Task 7.
        RoundResolution::Wait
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
}
```

- [ ] **Step 2: Wire the module**

In `crates/churn-core/src/lib.rs`, add:

```rust
pub mod straggler;
pub use straggler::{StragglerConfig, StragglerPolicy};
```

- [ ] **Step 3: Run the tests**

Run: `cd ~/churn && cargo test -p churn-core straggler::`
Expected: PASS (4 tests).

- [ ] **Step 4: Commit**

```bash
cd ~/churn && git add crates/churn-core/src/straggler.rs crates/churn-core/src/lib.rs && git commit --no-gpg-sign -m "feat(core): StragglerPolicy config + adaptive deadline estimate"
```

---

### Task 7: `StragglerPolicy::on_deadline` — quorum + graduated sideline/evict

**Files:**
- Modify: `crates/churn-core/src/straggler.rs`

- [ ] **Step 1: Replace the `on_deadline` stub**

In `straggler.rs`, replace:

```rust
    fn on_deadline(&mut self, _arrived: &[WorkerId], _m: &Membership) -> RoundResolution {
        // Implemented in Task 7.
        RoundResolution::Wait
    }
```

with:

```rust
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
        let mut evict = Vec::new();
        for id in m.ids() {
            if arrived.contains(id) {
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
```

- [ ] **Step 2: Add behavior unit tests**

In `straggler.rs` tests, add:

```rust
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
            RoundResolution::Resolve { participants: arrived, evict: Vec::new() }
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
```

- [ ] **Step 3: Run the tests**

Run: `cd ~/churn && cargo test -p churn-core straggler::`
Expected: PASS (8 tests total).

- [ ] **Step 4: Commit**

```bash
cd ~/churn && git add crates/churn-core/src/straggler.rs && git commit --no-gpg-sign -m "feat(core): StragglerPolicy quorum + graduated sideline/evict"
```

---

### Task 8: `ab_compare` harness

**Files:**
- Create: `crates/churn-core/src/ab.rs`
- Modify: `crates/churn-core/src/lib.rs`

- [ ] **Step 1: Create the file**

Create `crates/churn-core/src/ab.rs`:

```rust
//! A/B harness: run the SAME scenario + seed under both policies and report the
//! delta. Same seed ⇒ deterministic, directly comparable.

use crate::metrics::Metrics;
use crate::policy::BaselinePolicy;
use crate::scenario::Scenario;
use crate::straggler::{StragglerConfig, StragglerPolicy};
use crate::sim::Simulator;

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
                WorkerSpec { id: WorkerId(0), join_at: Time::ZERO, inner_step_mean: 1000, inner_step_jitter: 0 },
                WorkerSpec { id: WorkerId(1), join_at: Time::ZERO, inner_step_mean: 1000, inner_step_jitter: 0 },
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
```

- [ ] **Step 2: Wire the module**

In `crates/churn-core/src/lib.rs`, add:

```rust
pub mod ab;
pub use ab::{ab_compare, AbResult};
```

Note: `ab.rs` uses `crate::sim::Simulator`. `Simulator` is already `pub use`d at the crate root, but `ab.rs` imports it via the module path `crate::sim::Simulator`, which is valid because `sim` is `pub mod`. If the compiler objects, change the import to `use crate::Simulator;`.

- [ ] **Step 3: Run the test**

Run: `cd ~/churn && cargo test -p churn-core ab::`
Expected: PASS.

- [ ] **Step 4: Commit**

```bash
cd ~/churn && git add crates/churn-core/src/ab.rs crates/churn-core/src/lib.rs && git commit --no-gpg-sign -m "feat(core): ab_compare A/B harness"
```

---

### Task 9: Straggler scenarios + A/B assertion test + transient behavior test

**Files:**
- Create: `scenarios/persistent_straggler.json`
- Create: `scenarios/transient_straggler.json`
- Create: `crates/churn-core/tests/straggler_ab.rs`

The scenarios use 4 workers so `quorum = 0.75` admits exactly one straggler (`ceil(0.75 · 4) = 3`).

- [ ] **Step 1: Create `scenarios/persistent_straggler.json`**

```json
{
  "seed": 42,
  "workers": [
    {"id": 0, "join_at": 0, "inner_step_mean": 1000, "inner_step_jitter": 0},
    {"id": 1, "join_at": 0, "inner_step_mean": 1000, "inner_step_jitter": 0},
    {"id": 2, "join_at": 0, "inner_step_mean": 1000, "inner_step_jitter": 0},
    {"id": 3, "join_at": 0, "inner_step_mean": 1000, "inner_step_jitter": 0}
  ],
  "injects": [
    {"op": "Slow", "id": 3, "at": 0, "factor": 10}
  ],
  "inner_steps": 2,
  "target_outer_steps": 5,
  "horizon": 5000000,
  "heartbeat_period": 1000,
  "heartbeat_miss_threshold": 5,
  "base_latency": 100,
  "bandwidth_bpus": 10,
  "state_bytes": 100
}
```

- [ ] **Step 2: Create `scenarios/transient_straggler.json`**

Same as persistent, but worker 3 recovers via a `Restore` inject (so it is sidelined a few times then rejoins, never reaching `max_sidelines`):

```json
{
  "seed": 42,
  "workers": [
    {"id": 0, "join_at": 0, "inner_step_mean": 1000, "inner_step_jitter": 0},
    {"id": 1, "join_at": 0, "inner_step_mean": 1000, "inner_step_jitter": 0},
    {"id": 2, "join_at": 0, "inner_step_mean": 1000, "inner_step_jitter": 0},
    {"id": 3, "join_at": 0, "inner_step_mean": 1000, "inner_step_jitter": 0}
  ],
  "injects": [
    {"op": "Slow", "id": 3, "at": 0, "factor": 10},
    {"op": "Restore", "id": 3, "at": 14000}
  ],
  "inner_steps": 2,
  "target_outer_steps": 6,
  "horizon": 5000000,
  "heartbeat_period": 1000,
  "heartbeat_miss_threshold": 5,
  "base_latency": 100,
  "bandwidth_bpus": 10,
  "state_bytes": 100
}
```

- [ ] **Step 3: Write the A/B + transient tests**

Create `crates/churn-core/tests/straggler_ab.rs`:

```rust
//! End-to-end proof of the StragglerPolicy win and the transient-recovery behavior.

use churn_core::event::Event;
use churn_core::ids::WorkerId;
use churn_core::scenario::Scenario;
use churn_core::straggler::{StragglerConfig, StragglerPolicy};
use churn_core::{ab_compare, Simulator};
use std::path::Path;

fn load(name: &str) -> Scenario {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../scenarios")
        .join(name);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    Scenario::from_json(&text).expect("valid scenario")
}

#[test]
fn straggler_beats_baseline_on_persistent_straggler() {
    let s = load("persistent_straggler.json");
    let r = ab_compare(&s, StragglerConfig::default());
    // The headline success criterion: faster wall-clock AND higher utilization.
    assert!(
        r.straggler.wall_clock < r.baseline.wall_clock,
        "expected straggler wall_clock {} < baseline {}",
        r.straggler.wall_clock.0,
        r.baseline.wall_clock.0
    );
    assert!(
        r.straggler.utilization() > r.baseline.utilization(),
        "expected straggler utilization {} > baseline {}",
        r.straggler.utilization(),
        r.baseline.utilization()
    );
    // The persistent straggler is eventually evicted by the graduated response.
    assert!(r.straggler.evictions >= 1, "expected the slow node to be evicted");
    assert!(r.straggler.sidelines >= 1, "expected sidelines before eviction");
}

#[test]
fn transient_straggler_rejoins_and_is_not_evicted() {
    let s = load("transient_straggler.json");
    let mut sim = Simulator::new(s);
    let mut policy = StragglerPolicy::new(StragglerConfig::default());
    sim.run(&mut policy);
    let events = sim.trace().events();

    let sidelined_w3 = events
        .iter()
        .any(|e| matches!(e, Event::WorkerSidelined { id, .. } if *id == WorkerId(3)));
    let evicted_w3 = events
        .iter()
        .any(|e| matches!(e, Event::WorkerEvicted { id, .. } if *id == WorkerId(3)));
    let rejoined_w3 = events.iter().any(|e| matches!(e,
        Event::OuterStepResolved { participants, .. } if participants.contains(&WorkerId(3))));

    assert!(sidelined_w3, "transient straggler should be sidelined at least once");
    assert!(!evicted_w3, "transient straggler should NOT be evicted");
    assert!(rejoined_w3, "transient straggler should rejoin a later round");
}
```

- [ ] **Step 4: Run the tests**

Run: `cd ~/churn && cargo test -p churn-core --test straggler_ab -- --nocapture`
Expected: both PASS.

If `transient_straggler_rejoins_and_is_not_evicted` fails because worker 3 was evicted before recovering (it reached `max_sidelines` first) or never rejoined, the `Restore` time is mistuned: lower the `"at"` of the `Restore` inject in `scenarios/transient_straggler.json` (e.g. `14000` → `11500`) so worker 3 recovers after ≤2 sidelines and rejoins before `max_sidelines = 3`. Re-run until both assertions hold. The asserted behavior (sidelined ≥1, never evicted, rejoins) is the contract; the exact timestamp is a tuning knob.

- [ ] **Step 5: Commit**

```bash
cd ~/churn && git add scenarios/persistent_straggler.json scenarios/transient_straggler.json crates/churn-core/tests/straggler_ab.rs && git commit --no-gpg-sign -m "test(core): straggler scenarios + A/B win + transient-recovery tests"
```

---

### Task 10: Golden trace for `StragglerPolicy`

**Files:**
- Modify: `crates/churn-core/tests/golden.rs`
- Create: `crates/churn-core/tests/golden/straggler_persistent.jsonl` (generated, reviewed, committed)

- [ ] **Step 1: Add the golden + behavior test to `golden.rs`**

In `crates/churn-core/tests/golden.rs`, add at the top (near the other `use`s) whatever imports are missing — it needs `StragglerPolicy`/`StragglerConfig`. Then append these helpers + tests (the file already has `run_trace`, `assert_golden`, and scenario builders; mirror their style):

```rust
fn run_straggler_trace(scenario: Scenario) -> String {
    let mut sim = Simulator::new(scenario);
    let mut policy = StragglerPolicy::new(StragglerConfig::default());
    sim.run(&mut policy);
    sim.trace().to_jsonl()
}

fn persistent_straggler_scenario() -> Scenario {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../scenarios/persistent_straggler.json");
    Scenario::from_json(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn golden_straggler_persistent() {
    assert_golden(
        "straggler_persistent.jsonl",
        run_straggler_trace(persistent_straggler_scenario()),
    );
}

#[test]
fn straggler_sidelines_then_evicts_without_unbounded_wait() {
    // Behavior assertion independent of the exact golden bytes.
    let mut sim = Simulator::new(persistent_straggler_scenario());
    let mut policy = StragglerPolicy::new(StragglerConfig::default());
    sim.run(&mut policy);
    let m = sim.metrics();
    assert!(m.sidelines >= 1, "expected at least one sideline");
    assert_eq!(m.evictions, 1, "expected the persistent straggler evicted once");
    // Bounded stall: round 0 is a cold start (no deadline history yet) so it waits
    // for the from-start straggler ≈9000µs to seed the estimate; every round after
    // pays only a ~1µs deadline stall. That stays an order of magnitude below the
    // baseline, which pays ≈18000µs EVERY round. (If you make the straggler emerge
    // after round 0 instead, this drops to a few µs — but the scenario here has it
    // slow from t=0, so accept the one cold-start round.)
    assert!(
        m.straggler_stall_time < 12_000,
        "expected bounded straggler stall, got {}",
        m.straggler_stall_time
    );
}
```

Ensure the top of `golden.rs` imports `StragglerPolicy` and `StragglerConfig` (add to the existing `use churn_core::{...}` line, e.g. `use churn_core::{BaselinePolicy, Scenario, Simulator, StragglerConfig, StragglerPolicy};`).

- [ ] **Step 2: Confirm the golden is missing (test fails as expected)**

Run: `cd ~/churn && cargo test -p churn-core --test golden golden_straggler_persistent`
Expected: FAIL with "missing golden straggler_persistent.jsonl". The `straggler_sidelines_then_evicts_without_unbounded_wait` test should PASS.

- [ ] **Step 3: Generate, then INSPECT before trusting**

Run: `cd ~/churn && UPDATE_GOLDEN=1 cargo test -p churn-core --test golden golden_straggler_persistent`
Then read `crates/churn-core/tests/golden/straggler_persistent.jsonl` and confirm: at least one `BarrierOpened` with a non-null `deadline`, one or more `WorkerSidelined` events for `id: 3`, exactly one `WorkerEvicted` for `id: 3`, and 5 `OuterStepResolved` events. Quote a few lines in your report.

- [ ] **Step 4: Re-run without the env var**

Run: `cd ~/churn && cargo test -p churn-core --test golden`
Expected: all golden tests PASS (the two baseline goldens still pass unchanged).

- [ ] **Step 5: Commit**

```bash
cd ~/churn && git add crates/churn-core/tests/golden.rs crates/churn-core/tests/golden/straggler_persistent.jsonl && git commit --no-gpg-sign -m "test(core): golden trace for StragglerPolicy persistent straggler"
```

---

### Task 11: Determinism coverage for `StragglerPolicy`

**Files:**
- Modify: `crates/churn-core/tests/determinism.rs`

- [ ] **Step 1: Add a StragglerPolicy determinism property**

In `crates/churn-core/tests/determinism.rs`, add a second runner + property using the existing `arb_scenario()` generator. Add the import for the straggler types to the top `use` block, then append:

```rust
fn run_straggler_to_jsonl(scenario: Scenario) -> String {
    let mut sim = Simulator::new(scenario);
    let mut policy = churn_core::StragglerPolicy::new(churn_core::StragglerConfig::default());
    sim.run(&mut policy);
    sim.trace().to_jsonl()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]
    #[test]
    fn straggler_same_seed_same_trace(scenario in arb_scenario()) {
        let a = run_straggler_to_jsonl(scenario.clone());
        let b = run_straggler_to_jsonl(scenario);
        prop_assert_eq!(a, b);
    }
}
```

- [ ] **Step 2: Run the determinism tests**

Run: `cd ~/churn && cargo test -p churn-core --test determinism`
Expected: PASS (the existing baseline property + the new straggler property, 200 cases each).

- [ ] **Step 3: Commit**

```bash
cd ~/churn && git add crates/churn-core/tests/determinism.rs && git commit --no-gpg-sign -m "test(core): determinism property for StragglerPolicy"
```

---

### Task 12: `run-scenario --compare`

**Files:**
- Modify: `crates/churn-core/src/bin/run-scenario.rs`

- [ ] **Step 1: Rewrite the CLI to support `--compare`**

Replace the entire contents of `crates/churn-core/src/bin/run-scenario.rs`:

```rust
//! `run-scenario [--compare] <scenario.json>`
//!
//! Default: run the scenario under `BaselinePolicy`, print the event trace as
//! JSONL on stdout and metrics JSON on stderr.
//!
//! `--compare`: run the scenario under BOTH `BaselinePolicy` and `StragglerPolicy`
//! and print a baseline-vs-straggler-vs-delta metrics summary on stderr (the
//! StragglerPolicy trace still goes to stdout).

use churn_core::{ab_compare, BaselinePolicy, Scenario, Simulator, StragglerConfig, StragglerPolicy};
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut compare = false;
    let mut path: Option<String> = None;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--compare" => compare = true,
            _ => path = Some(arg),
        }
    }
    let Some(path) = path else {
        eprintln!("usage: run-scenario [--compare] <scenario.json>");
        return ExitCode::from(2);
    };
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: cannot read {path}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let scenario = match Scenario::from_json(&text) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: invalid scenario {path}: {e}");
            return ExitCode::FAILURE;
        }
    };

    if compare {
        let r = ab_compare(&scenario, StragglerConfig::default());
        // Straggler trace to stdout for inspection.
        let mut strag_sim = Simulator::new(scenario);
        let mut strag = StragglerPolicy::new(StragglerConfig::default());
        strag_sim.run(&mut strag);
        print!("{}", strag_sim.trace().to_jsonl());
        eprintln!("=== baseline ===");
        eprintln!("{}", serde_json::to_string_pretty(&r.baseline).unwrap());
        eprintln!("=== straggler ===");
        eprintln!("{}", serde_json::to_string_pretty(&r.straggler).unwrap());
        eprintln!("=== delta ===");
        eprintln!(
            "wall_clock_speedup={:.3}  utilization_gain={:+.3}  stall_reduction={}us",
            r.wall_clock_speedup(),
            r.utilization_gain(),
            r.stall_reduction()
        );
        return ExitCode::SUCCESS;
    }

    let mut sim = Simulator::new(scenario);
    let mut policy = BaselinePolicy::new();
    sim.run(&mut policy);
    print!("{}", sim.trace().to_jsonl());
    let metrics_json = serde_json::to_string_pretty(sim.metrics()).expect("metrics serialize");
    eprintln!("{metrics_json}");
    ExitCode::SUCCESS
}
```

- [ ] **Step 2: Verify default mode unchanged + compare mode works**

Run: `cd ~/churn && cargo run -q -p churn-core --bin run-scenario -- scenarios/slow_node.json >/dev/null 2>/tmp/m.txt && grep -q '"outer_steps_completed": 2' /tmp/m.txt && echo "default OK"`
Expected: prints `default OK`.

Run: `cd ~/churn && cargo run -q -p churn-core --bin run-scenario -- --compare scenarios/persistent_straggler.json >/dev/null 2>/tmp/c.txt && grep -q "wall_clock_speedup" /tmp/c.txt && echo "compare OK" && grep "wall_clock_speedup" /tmp/c.txt`
Expected: prints `compare OK` and a line where `wall_clock_speedup` is clearly `> 1.0`.

- [ ] **Step 3: Commit**

```bash
cd ~/churn && git add crates/churn-core/src/bin/run-scenario.rs && git commit --no-gpg-sign -m "feat(core): run-scenario --compare A/B mode"
```

---

### Task 13: Final verification + lint

**Files:** none (verification only)

- [ ] **Step 1: Full test suite**

Run: `cd ~/churn && cargo test --workspace`
Expected: ALL pass — unit tests, both determinism properties, all golden tests (baseline goldens unchanged + new straggler golden), the A/B + transient tests.

- [ ] **Step 2: Clippy clean**

Run: `cd ~/churn && cargo clippy --workspace --all-targets -- -D warnings`
Expected: no warnings. Fix any minimally (no behavior changes; do not touch golden files). Re-run until clean.

- [ ] **Step 3: Format**

Run: `cd ~/churn && cargo fmt --all && git diff --stat`
Expected: formatting only. Review the diff is cosmetic.

- [ ] **Step 4: Commit any lint/format fixes (skip if none)**

```bash
cd ~/churn && git add -A && git commit --no-gpg-sign -m "chore(core): clippy + rustfmt pass for StragglerPolicy"
```

---

## Self-Review

**Spec coverage** (against `2026-06-04-stragglerpolicy-design.md`):

- `BarrierPlan { deadline }` (drop quorum) → Task 3 ✓
- `RoundResolution { participants, evict }` + engine sideline/evict + `WorkerSidelined` → Tasks 1, 4 ✓
- `Metrics.sidelines` → Task 2 ✓
- `StragglerConfig` defaults (k=3, q=0.75, M=3, history=8, min_deadline=1) → Task 6 ✓
- Cross-round rolling deadline `median + k·MAD`, cold-start = no deadline → Task 6 ✓
- `on_member_arrived` records offsets; `on_deadline` quorum gate + graduated sideline/evict → Tasks 6, 7 ✓
- `offset_history` as per-round entries, folded only on resolve → Task 7 ✓
- Reuse `Membership::quorum_size` → Task 7 ✓
- `ab_compare` + `AbResult` deltas → Task 8 ✓
- `persistent_straggler` / `transient_straggler` scenarios + `Inject::Restore` + `WorkerRestored` → Tasks 5, 9 ✓
- A/B assertion test (wall_clock + utilization) → Task 9 ✓
- Transient: sidelined-then-rejoin, never evicted → Task 9 ✓
- `straggler_persistent` golden + bounded-stall behavior assertion → Task 10 ✓
- Determinism extended to StragglerPolicy → Task 11 ✓
- `run-scenario --compare` → Task 12 ✓
- Baseline goldens unchanged (regression) → asserted in Tasks 4, 5, 10, 13 ✓

**Placeholder scan:** No `TODO`/`TBD`/"add error handling". The only deliberate stub (Task 6's `on_deadline`) is named and fully replaced in Task 7 with complete code shown. The Task 9 `Restore`-timing note gives a concrete fallback value and an explicit success contract — not a placeholder.

**Type consistency:** `RoundResolution::Resolve { participants, evict }` is used identically in `policy.rs` (Baseline), `straggler.rs`, and destructured in `sim.rs`. `Event::WorkerSidelined { at, id, round }` and `WorkerRestored { at, id }` match between `event.rs`, `sim.rs`, and the tests. `StragglerConfig` fields (`k`, `quorum`, `max_sidelines`, `history`, `min_deadline`) are consistent across Tasks 6–9 and 12. `ab_compare(&Scenario, StragglerConfig) -> AbResult` matches its call sites in Tasks 9 and 12. `record_eviction` (new) and `evict` (refactored) are consistent in `sim.rs`.

**Out of scope (unchanged):** PyO3 wheel, joiner-stall modeling, pseudo-gradient normalization, PCCL calibration — none touched.
