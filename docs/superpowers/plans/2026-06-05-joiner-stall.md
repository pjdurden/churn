# Joiner-stall Modeling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Model the shared-state fetch latency a *late* joiner (`join_at > 0`) pays before it can participate, populate the wired-but-unused `joiner_stall_time` metric, and admit joiners at outer-step boundaries (DiLoCo-faithful) — without disturbing the round/barrier logic or any existing golden trace.

**Architecture:** A late joiner is scheduled via a new `Op::JoinFetchStart` at `join_at`; the engine charges `Network::transfer_duration(state_bytes)` to `joiner_stall_time`, emits a `JoinFetchStarted` event, and schedules `JoinFetchComplete` that much later. When that fetch completes mid-round, the worker is held in a `pending_joins` queue and admitted to membership at the next `on_collective_complete` (the outer-step boundary). The initial cohort (`join_at == 0`) keeps its existing instant-admit path byte-for-byte.

**Tech Stack:** Rust 2021, `churn-core` only (no Python/maturin in this plan). `proptest` for the determinism property.

**Spec:** `docs/superpowers/specs/2026-06-05-joiner-stall-design.md`.

**Branch:** `feat/joiner-stall` (already created off `master`). Commit each task with `--no-gpg-sign` (the user re-signs with a hardware key — never change git config).

**Key invariant to protect:** the three existing golden traces (`slow_node.jsonl`, `crash_evict.jsonl`, `straggler_persistent.jsonl`) MUST stay byte-identical — none use late joiners, and the `join_at == 0` path is unchanged. Several tasks re-assert this.

---

## File Structure

```
crates/churn-core/src/event.rs    # MODIFY: add Event::JoinFetchStarted + at() arm
crates/churn-core/src/queue.rs    # MODIFY: add Op::JoinFetchStart
crates/churn-core/src/sim.rs      # MODIFY: seed_workers split; on_join_fetch_start;
                                  #   pending_joins field; admit_worker helper; split
                                  #   on_join_fetch_complete; drain in on_collective_complete
crates/churn-core/tests/golden.rs            # MODIFY: late_joiner golden + behavior assertion
crates/churn-core/tests/golden/late_joiner.jsonl  # NEW (generated, reviewed, committed)
crates/churn-core/tests/determinism.rs       # MODIFY: late-joiner determinism property
scenarios/late_joiner.json        # NEW
```

---

### Task 1: Add `Event::JoinFetchStarted`

**Files:**
- Modify: `crates/churn-core/src/event.rs`

- [ ] **Step 1: Add the variant**

In `crates/churn-core/src/event.rs`, inside `pub enum Event { ... }`, add this variant immediately after the `WorkerJoined { at, id }` variant:

```rust
    JoinFetchStarted {
        at: Time,
        id: WorkerId,
    },
```

- [ ] **Step 2: Add it to `at()`**

In `impl Event { pub fn at(&self) -> Time { match self { ... } } }`, add this arm to the match chain (e.g. right after the `Event::WorkerJoined { at, .. }` arm):

```rust
            | Event::JoinFetchStarted { at, .. }
```

- [ ] **Step 3: Add a serde round-trip test**

In `event.rs`'s `#[cfg(test)] mod tests`, add:

```rust
    #[test]
    fn join_fetch_started_round_trips_through_json() {
        let e = Event::JoinFetchStarted { at: Time(3000), id: WorkerId(3) };
        let json = serde_json::to_string(&e).unwrap();
        assert!(json.contains("\"kind\":\"JoinFetchStarted\""));
        assert_eq!(serde_json::from_str::<Event>(&json).unwrap(), e);
        assert_eq!(e.at(), Time(3000));
    }
```

- [ ] **Step 4: Run the test**

Run: `cd ~/churn && cargo test -p churn-core event::`
Expected: PASS (existing event tests + the new one).

- [ ] **Step 5: Commit**

```bash
cd ~/churn && git add crates/churn-core/src/event.rs && git commit --no-gpg-sign -m "feat(core): add JoinFetchStarted event"
```

---

### Task 2: Fetch latency — `Op::JoinFetchStart` + `on_join_fetch_start` + metric

This adds the modeled fetch duration and populates `joiner_stall_time`. Late joiners are still admitted by the (unchanged) `on_join_fetch_complete` at this stage — boundary entry comes in Task 3. No existing scenario has a late joiner, so existing tests/goldens are unaffected.

**Files:**
- Modify: `crates/churn-core/src/queue.rs`
- Modify: `crates/churn-core/src/sim.rs`

- [ ] **Step 1: Add the `Op` variant**

In `crates/churn-core/src/queue.rs`, inside `pub enum Op { ... }`, add this variant after `JoinFetchComplete { id: WorkerId },`:

```rust
    /// A late joiner begins fetching shared state from a peer (bandwidth-modeled).
    JoinFetchStart { id: WorkerId },
```

- [ ] **Step 2: Split `seed_workers` so only late joiners fetch**

In `crates/churn-core/src/sim.rs`, replace the `seed_workers` body's scheduling line. The current method ends with:

```rust
            self.workers.insert(id, Worker::new(id, mean, jitter));
            // Initial cohort (join_at == 0) starts a state fetch immediately;
            // later joiners are scheduled at their join time.
            self.queue.schedule(join_at, Op::JoinFetchComplete { id });
```

Replace those three lines (the comment + the `schedule` call) with:

```rust
            self.workers.insert(id, Worker::new(id, mean, jitter));
            // The initial cohort (join_at == 0) has no shared state to fetch yet, so
            // it is admitted directly (byte-identical to before). A late joiner
            // (join_at > 0) goes through a bandwidth-modeled state fetch first.
            if join_at == Time::ZERO {
                self.queue.schedule(join_at, Op::JoinFetchComplete { id });
            } else {
                self.queue.schedule(join_at, Op::JoinFetchStart { id });
            }
```

- [ ] **Step 3: Add the `on_join_fetch_start` handler**

In `sim.rs`, add this method inside `impl Simulator` (place it right before `fn on_join_fetch_complete`):

```rust
    /// A late joiner begins fetching shared state (bandwidth-modeled). Charge the
    /// fetch latency to `joiner_stall_time`, mark it in the trace, and schedule the
    /// fetch to complete that much later.
    fn on_join_fetch_start(&mut self, id: WorkerId) {
        let dur = self.network.transfer_duration(self.scenario.state_bytes);
        self.metrics.joiner_stall_time += dur.0;
        self.emit(Event::JoinFetchStarted { at: self.clock, id });
        self.queue
            .schedule(self.clock.saturating_add(dur.0), Op::JoinFetchComplete { id });
    }
```

- [ ] **Step 4: Dispatch the new op in `run`**

In `sim.rs`, in the `match op { ... }` inside `run`, add this arm (e.g. right after the `Op::JoinFetchComplete { id } => ...` arm):

```rust
                Op::JoinFetchStart { id } => self.on_join_fetch_start(id),
```

- [ ] **Step 5: Add the fetch-latency unit test + scenario helper**

In `sim.rs`'s `#[cfg(test)] mod tests`, add this scenario helper and test:

```rust
    fn late_joiner_scenario() -> Scenario {
        // Three-worker cohort; worker 3 joins mid-run (during round 1).
        Scenario {
            seed: 1,
            workers: vec![
                WorkerSpec { id: WorkerId(0), join_at: Time::ZERO, inner_step_mean: 1000, inner_step_jitter: 0 },
                WorkerSpec { id: WorkerId(1), join_at: Time::ZERO, inner_step_mean: 1000, inner_step_jitter: 0 },
                WorkerSpec { id: WorkerId(2), join_at: Time::ZERO, inner_step_mean: 1000, inner_step_jitter: 0 },
                WorkerSpec { id: WorkerId(3), join_at: Time(3000), inner_step_mean: 1000, inner_step_jitter: 0 },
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
```

- [ ] **Step 6: Run the test + the whole crate**

Run: `cd ~/churn && cargo test -p churn-core sim::tests::late_joiner_pays_fetch_latency`
Expected: PASS.

Run: `cd ~/churn && cargo test -p churn-core`
Expected: ALL pass, including the three existing golden tests (no late joiners in those scenarios; the `join_at == 0` path is unchanged). If a golden test fails, STOP and report BLOCKED — the initial-cohort path was altered.

- [ ] **Step 7: Commit**

```bash
cd ~/churn && git add crates/churn-core/src/queue.rs crates/churn-core/src/sim.rs && git commit --no-gpg-sign -m "feat(core): model late-joiner state-fetch latency + joiner_stall_time"
```

---

### Task 3: Boundary entry — `pending_joins` + `admit_worker`

Hold late joiners until the next outer-step boundary so membership never changes mid-round.

**Files:**
- Modify: `crates/churn-core/src/sim.rs`

- [ ] **Step 1: Add the `pending_joins` field**

In `sim.rs`, in `pub struct Simulator { ... }`, add this field after `barrier_resolved: bool,`:

```rust
    /// Late joiners whose fetch has completed, waiting to be admitted at the next
    /// outer-step boundary (DiLoCo: enter the outer step, don't stall the swarm).
    pending_joins: Vec<WorkerId>,
```

- [ ] **Step 2: Initialize it in `Simulator::new`**

In the struct literal inside `Simulator::new`, add after `barrier_resolved: false,`:

```rust
            pending_joins: Vec::new(),
```

- [ ] **Step 3: Split `on_join_fetch_complete` and add `admit_worker`**

In `sim.rs`, replace the entire current `on_join_fetch_complete` method:

```rust
    /// Handle a finished state fetch: activate the worker, add to membership,
    /// and kick off its inner steps for the current round.
    fn on_join_fetch_complete(&mut self, id: WorkerId, policy: &mut dyn Policy) {
        let _ = policy; // baseline ignores joins; kept for symmetry with phase 2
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
        self.emit(Event::WorkerJoined { at: self.clock, id });
        self.emit(Event::WorkerActivated { at: self.clock, id });
        self.inner_progress.entry(id).or_insert(0);
        if self.round_started_at == Time::ZERO {
            self.round_started_at = self.clock;
        }
        self.schedule_inner_step(id);
    }
```

with these two methods:

```rust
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
```

Note: this preserves the exact emit order for the initial cohort (`WorkerJoined` then `WorkerActivated`) and the exact queue operations (heartbeat schedule, then inner-step schedule), so the existing golden traces stay byte-identical. The only reordering is between non-emitting operations and the `WorkerJoined` emit, which does not touch the queue or the trace order.

- [ ] **Step 4: Drain `pending_joins` at the outer-step boundary**

In `sim.rs`, in `on_collective_complete`, the method currently ends with this loop:

```rust
        let ids: Vec<WorkerId> = self.membership.ids().to_vec();
        for id in ids {
            self.schedule_inner_step(id);
        }
    }
```

Add the drain immediately after that loop, before the closing brace:

```rust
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
```

- [ ] **Step 5: Add the boundary-entry unit test**

In `sim.rs`'s `tests` module (the `late_joiner_scenario` helper from Task 2 is reused), add:

```rust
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
                Event::OuterStepResolved { round, participants, .. }
                    if participants.contains(&WorkerId(3)) =>
                {
                    Some(*round)
                }
                _ => None,
            })
            .collect();
        w3_rounds.sort_unstable();
        assert!(!w3_rounds.is_empty(), "w3 should participate in at least one round");
        assert!(w3_rounds.iter().all(|&r| r >= 2), "w3 entered too early: {w3_rounds:?}");
        let activated = sim
            .trace()
            .events()
            .iter()
            .any(|e| matches!(e, Event::WorkerActivated { id, .. } if *id == WorkerId(3)));
        assert!(activated, "w3 should be activated at the boundary");
    }
```

- [ ] **Step 6: Run the tests + the whole crate**

Run: `cd ~/churn && cargo test -p churn-core sim::tests::late_joiner_enters_at_outer_step_boundary`
Expected: PASS.

Run: `cd ~/churn && cargo test -p churn-core`
Expected: ALL pass, including `late_joiner_pays_fetch_latency` (still holds) and the three existing golden tests (still byte-identical). If a golden fails, STOP and report BLOCKED.

- [ ] **Step 7: Commit**

```bash
cd ~/churn && git add crates/churn-core/src/sim.rs && git commit --no-gpg-sign -m "feat(core): admit late joiners at the outer-step boundary"
```

---

### Task 4: Scenario file + golden trace

**Files:**
- Create: `scenarios/late_joiner.json`
- Modify: `crates/churn-core/tests/golden.rs`
- Create: `crates/churn-core/tests/golden/late_joiner.jsonl` (generated, reviewed, committed)

- [ ] **Step 1: Create the scenario file**

Create `scenarios/late_joiner.json` (mirrors the unit-test scenario):

```json
{
  "seed": 1,
  "workers": [
    {"id": 0, "join_at": 0, "inner_step_mean": 1000, "inner_step_jitter": 0},
    {"id": 1, "join_at": 0, "inner_step_mean": 1000, "inner_step_jitter": 0},
    {"id": 2, "join_at": 0, "inner_step_mean": 1000, "inner_step_jitter": 0},
    {"id": 3, "join_at": 3000, "inner_step_mean": 1000, "inner_step_jitter": 0}
  ],
  "injects": [],
  "inner_steps": 2,
  "target_outer_steps": 4,
  "horizon": 1000000,
  "heartbeat_period": 100000,
  "heartbeat_miss_threshold": 5,
  "base_latency": 100,
  "bandwidth_bpus": 10,
  "state_bytes": 100
}
```

- [ ] **Step 2: Add the golden test + behavior assertion to `golden.rs`**

In `crates/churn-core/tests/golden.rs`, append these helpers + tests (mirror the existing `run_trace`/`assert_golden`/scenario-builder style already in the file):

```rust
fn late_joiner_scenario_file() -> Scenario {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenarios/late_joiner.json");
    Scenario::from_json(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn golden_late_joiner() {
    assert_golden("late_joiner.jsonl", run_trace(late_joiner_scenario_file()));
}

#[test]
fn late_joiner_stall_and_boundary_entry() {
    // Behavior independent of the exact golden bytes.
    let mut sim = Simulator::new(late_joiner_scenario_file());
    let mut policy = BaselinePolicy::new();
    sim.run(&mut policy);
    assert_eq!(sim.metrics().joiner_stall_time, 110, "one late joiner fetch = 110us");
    let has_started = sim
        .trace()
        .events()
        .iter()
        .any(|e| matches!(e, churn_core::event::Event::JoinFetchStarted { id, .. } if *id == churn_core::ids::WorkerId(3)));
    assert!(has_started, "expected a JoinFetchStarted for w3");
}
```

If `golden.rs`'s top `use` line does not already import `BaselinePolicy`, ensure it does (it is used by the existing baseline goldens, so it should already be imported).

- [ ] **Step 3: Confirm the golden is missing (test fails as expected)**

Run: `cd ~/churn && cargo test -p churn-core --test golden golden_late_joiner`
Expected: FAIL with "missing golden late_joiner.jsonl". The `late_joiner_stall_and_boundary_entry` test should PASS.

- [ ] **Step 4: Generate, then INSPECT before trusting**

Run: `cd ~/churn && UPDATE_GOLDEN=1 cargo test -p churn-core --test golden golden_late_joiner`
Then read `crates/churn-core/tests/golden/late_joiner.jsonl` and confirm: a `JoinFetchStarted` for `id:3` at `at:3000`, a later `WorkerJoined` for `id:3` at `at:3110` (110µs later), a `WorkerActivated` for `id:3` at a later outer-step boundary, and that `id:3` appears in `OuterStepResolved.participants` only for `round` ≥ 2. Quote the `JoinFetchStarted`, `WorkerJoined` (w3), and first `OuterStepResolved` containing `3` in your report. If it does not match, STOP and report BLOCKED.

- [ ] **Step 5: Re-run without the env var**

Run: `cd ~/churn && cargo test -p churn-core --test golden`
Expected: all golden tests PASS — the three existing goldens unchanged + the new `late_joiner` golden.

- [ ] **Step 6: Commit**

```bash
cd ~/churn && git add scenarios/late_joiner.json crates/churn-core/tests/golden.rs crates/churn-core/tests/golden/late_joiner.jsonl && git commit --no-gpg-sign -m "test(core): late-joiner scenario + golden trace"
```

---

### Task 5: Determinism property for late joiners

**Files:**
- Modify: `crates/churn-core/tests/determinism.rs`

- [ ] **Step 1: Add a late-joiner determinism property**

In `crates/churn-core/tests/determinism.rs`, add a generator that always includes one late joiner, plus a property asserting two runs are byte-identical. Append:

```rust
prop_compose! {
    fn arb_late_joiner_scenario()(
        seed in any::<u64>(),
        n in 2u32..5,            // initial cohort size
        mean in 500u64..3000,
        join_at in 500u64..6000, // the late joiner's arrival
        state_bytes in 50u64..2000,
    ) -> Scenario {
        let mut workers: Vec<WorkerSpec> = (0..n).map(|i| WorkerSpec {
            id: WorkerId(i),
            join_at: Time::ZERO,
            inner_step_mean: mean,
            inner_step_jitter: 0,
        }).collect();
        workers.push(WorkerSpec {
            id: WorkerId(n),               // the late joiner
            join_at: Time(join_at),
            inner_step_mean: mean,
            inner_step_jitter: 0,
        });
        Scenario {
            seed,
            workers,
            injects: vec![],
            inner_steps: 2,
            target_outer_steps: 4,
            horizon: Time(5_000_000),
            heartbeat_period: 100_000,
            heartbeat_miss_threshold: 5,
            base_latency: 100,
            bandwidth_bpus: 10,
            state_bytes,
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]
    #[test]
    fn late_joiner_same_seed_same_trace(scenario in arb_late_joiner_scenario()) {
        let a = run_to_jsonl(scenario.clone());
        let b = run_to_jsonl(scenario);
        prop_assert_eq!(a, b);
    }
}
```

This reuses the existing `run_to_jsonl` helper (baseline policy) already defined in `determinism.rs`. If the imports `WorkerSpec`, `Time`, `WorkerId`, `Scenario` are not already in scope at the top of the file, they are needed (the existing `arb_scenario` already uses them, so they should be imported).

- [ ] **Step 2: Run the determinism tests**

Run: `cd ~/churn && cargo test -p churn-core --test determinism`
Expected: PASS — the existing baseline + straggler determinism properties + the new `late_joiner_same_seed_same_trace` (200 cases).

- [ ] **Step 3: Commit**

```bash
cd ~/churn && git add crates/churn-core/tests/determinism.rs && git commit --no-gpg-sign -m "test(core): determinism property for late joiners"
```

---

### Task 6: Final verification

**Files:** none (verification only)

- [ ] **Step 1: Full suite**

Run: `cd ~/churn && cargo test --workspace`
Expected: ALL pass — engine unit tests (incl. the two new late-joiner tests), determinism (3 properties), golden tests (3 existing + late_joiner), and the unchanged straggler/ab tests.

- [ ] **Step 2: Confirm the three pre-existing goldens are byte-identical to master**

Run: `cd ~/churn && git diff master -- crates/churn-core/tests/golden/slow_node.jsonl crates/churn-core/tests/golden/crash_evict.jsonl crates/churn-core/tests/golden/straggler_persistent.jsonl && echo "GOLDENS UNCHANGED"`
Expected: empty diff, then `GOLDENS UNCHANGED`. If any differ, STOP and report BLOCKED — the initial-cohort path regressed.

- [ ] **Step 3: Clippy + fmt**

Run: `cd ~/churn && cargo clippy --workspace --all-targets -- -D warnings && cargo fmt --all && git diff --stat`
Expected: clippy clean; fmt cosmetic only. Commit any fixes:

```bash
cd ~/churn && git add -A && git commit --no-gpg-sign -m "chore(core): clippy + rustfmt pass" 2>/dev/null || echo "nothing to commit"
```

- [ ] **Step 4: Spot-check the metric from the CLI**

Run: `cd ~/churn && cargo run -q -p churn-core --bin run-scenario -- scenarios/late_joiner.json 2>&1 >/dev/null | grep joiner_stall_time`
Expected: `"joiner_stall_time": 110,`.

---

## Self-Review

**Spec coverage** (against `2026-06-05-joiner-stall-design.md`):

- Late joiner pays bandwidth-modeled fetch latency → Task 2 (`on_join_fetch_start` + `transfer_duration`) ✓
- `joiner_stall_time` accumulates fetch latencies → Task 2 ✓
- `Event::JoinFetchStarted` marks fetch start → Task 1 ✓
- Joiner admitted at outer-step boundary, membership constant within a round → Task 3 (`pending_joins` + drain) ✓
- Initial-cohort path byte-identical → Tasks 2 (seed_workers split keeps `join_at==0` on direct `JoinFetchComplete`) & 3 (emit order + queue ops preserved); re-asserted Tasks 2/3/4/6 ✓
- `admit_worker` DRY helper → Task 3 ✓
- Scenario + golden + behavior assertion → Task 4 ✓
- Determinism for late joiners → Task 5 ✓
- Existing goldens unchanged (regression) → Tasks 2, 3, 4, 6 ✓
- Success criteria (`joiner_stall_time == transfer_duration`; `JoinFetchStarted`→`WorkerJoined` gap; joiner only in round ≥ 2) → Tasks 2, 3, 4 ✓

**Note on the spec deviation:** the spec described routing *all* joins through `JoinFetchStart` with a `clock==0` instant branch. The plan instead keeps `join_at==0` on the direct `JoinFetchComplete` schedule (Task 2 Step 2). This achieves the spec's stated success criterion ("initial-cohort path byte-identical") more reliably: routing the t=0 cohort through `JoinFetchStart` would shift event-queue sequence numbers and reorder t=0 injects (e.g. the straggler scenario's `Slow` at `t=0`) relative to the joins, changing the `straggler_persistent` golden. The chosen approach preserves all three existing goldens.

**Placeholder scan:** none — every code step has complete code; the Task-2 intermediate state (late joiner still admitted mid-round before Task 3) is explicitly described, and its test asserts only the fetch-latency facts, which hold regardless.

**Type consistency:** `Op::JoinFetchStart { id }` (Task 2) matches its `run` arm and `on_join_fetch_start` (Task 2). `Event::JoinFetchStarted { at, id }` (Task 1) is used identically in Tasks 2/4 and the tests. `pending_joins: Vec<WorkerId>` (Task 3) matches the drain. `admit_worker(&mut self, id: WorkerId)` (Task 3) matches both call sites (initial-cohort admit + drain). `transfer_duration(state_bytes) == 110` for `base_latency=100, bandwidth_bpus=10, state_bytes=100` is consistent across Tasks 2/4 and the CLI spot-check.
