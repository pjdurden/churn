# StragglerPolicy (Phase 2) — Design Spec

**Date:** 2026-06-04
**Status:** Approved design, pre-implementation
**Builds on:** the Phase-1 `churn-core` engine (merged to `master`) and its `Policy` seam.
**Parent spec:** `2026-06-04-churn-design.md` (§ "The straggler policy (phase 2)").

## One-line thesis

PRIME/PCCL handle *dead* nodes (heartbeat eviction) but not *slow-but-alive* ones, which drag
the whole DiLoCo round. `StragglerPolicy` is a second `Policy` impl — adaptive deadline +
partial-participation quorum + graduated slow-node response — A/B'd against `BaselinePolicy` in
the deterministic simulator to prove a measurable utilization / wall-clock win.

## Goals / non-goals

### Goals
- A `StragglerPolicy` implementing the three graduated mechanisms from the parent spec:
  adaptive per-round deadline, partial-participation outer step with quorum + sidelining, and
  graduated slow-node response (transient slow → rejoin; persistently slow → evict).
- An A/B harness that runs the **same** scenario + seed under both policies and reports the delta.
- Golden traces + an asserting test proving `StragglerPolicy` does **not** exhibit the baseline
  "one slow node drags the round" pathology, and improves wall-clock + utilization.

### Non-goals (unchanged from the parent spec)
- No gradient math / tensors. Sideline and evict are **membership + timing** decisions only.
- No new network layer, framework, or credits system.
- Phase 2 does not predict absolute throughput — it is for **policy logic and relative comparison**.

### Explicitly deferred (stay deferred, per the Phase-1 plan)
- PyO3 / Python wheel.
- **Joiner-stall modeling** — a sidelined node "re-syncs shared state next round if it has drifted
  past a revision threshold" is modeled here only as membership/timing; the *fetch-duration* cost
  (via `Network::transfer_duration`) remains deferred.
- Pseudo-gradient normalization-by-participant-count correctness.
- Real-PCCL calibration.

## Success criteria

- On a persistent-straggler scenario, `StragglerPolicy.wall_clock < BaselinePolicy.wall_clock`
  and `StragglerPolicy.utilization > BaselinePolicy.utilization` on identical seeds (asserted in CI).
- The persistent straggler is eventually **evicted** (after `M` consecutive sidelines); a transient
  straggler is **not** evicted and rejoins once it keeps up.
- Determinism invariant holds for `StragglerPolicy` (same seed + scenario ⇒ byte-identical trace).

## Engine / `Policy` trait changes (small, additive)

The engine already supports partial resolution: the deadline path
(`on_barrier_deadline → resolve_round → Policy::on_deadline`) resolves with whatever participant
set the policy returns, and stale late arrivals from sidelined nodes are dropped by the
`round != current_round` guard. Three targeted changes complete the seam:

1. **`BarrierPlan` becomes `{ deadline: Option<Time> }`** — drop the unused `quorum` field.
   Quorum is enforced by the policy inside `on_deadline`, so the engine never reads it. This also
   resolves the PR-review note that `BarrierPlan.quorum` was silently ignored.

2. **`RoundResolution::Resolve { participants: Vec<WorkerId>, evict: Vec<WorkerId> }`.**
   `on_deadline` now also returns who to evict (persistently-slow nodes). In `resolve_round` the
   engine:
   - evicts each id in `evict` via the existing `evict()` path (emits `WorkerEvicted`, bumps
     `metrics.evictions`);
   - emits a new **`Event::WorkerSidelined { at, id, round }`** for each id in
     `membership − participants − evict` (the late-but-alive nodes excluded from this round);
   - resolves the outer step with `participants` (emits `OuterStepResolved`, schedules the
     collective sized by `participants.len()`), exactly as today.
   `BaselinePolicy` returns `Resolve { participants: <all arrived>, evict: vec![] }` — byte-for-byte
   unchanged behavior, never sidelines.

3. **`Metrics` gains `sidelines: u64`** (count of `WorkerSidelined` events). `straggler_stall_time`
   keeps its definition (barrier-open → resolution time) but becomes the win signal: baseline
   accrues open→last-arrival each round, `StragglerPolicy` accrues only open→deadline (bounded).

`Policy::on_member_arrived` keeps returning `Action` but the engine continues to treat it as
informational (it stays `Action::None` for both policies); `StragglerPolicy` uses the callback only
to record arrival times. No new wiring there — every sideline/evict decision happens at the deadline.

### Determinism

All policy inputs are sorted `WorkerId`s and integer logical `Time`. The only float is the
`StragglerConfig.k` multiplier, used to scale an **integer** threshold computed identically every
run; it never participates in event ordering. The engine's `(time, seq)` queue is unchanged.

## `StragglerPolicy` algorithm

A pure `Policy` impl in `crates/churn-core/src/straggler.rs`. It holds its own state and config and
needs no engine knowledge beyond the trait.

### Config — `StragglerConfig`

Passed to `StragglerPolicy::new(cfg)`; scenarios stay **policy-agnostic** (a `Scenario` is the
workload; the harness chooses policy + config — this is what makes the A/B clean).

| field | default | meaning |
|-------|---------|---------|
| `k` (f64) | `3.0` | MAD multiplier in the deadline estimate |
| `quorum` (f64) | `0.75` | fraction of current membership required to resolve at the deadline |
| `max_sidelines` (u32) | `3` | consecutive sidelines (`M`) before a node is evicted |
| `history` (usize) | `8` | rolling window length (rounds) for the arrival-offset distribution |
| `min_deadline` (u64) | `1` | floor (µs) on the deadline offset, so it is always `> 0` |

`StragglerConfig::default()` returns the table above.

### Per-round state

- `barrier_open: Time` — set each round in `on_barrier_open`.
- `round_offsets: Vec<u64>` — this round's per-arrival offsets (`clock − barrier_open`), reset each
  round.
- `offset_history: VecDeque<Vec<u64>>` — one entry per recent round (that round's `round_offsets`),
  capped at `history` rounds (oldest round dropped when full). The deadline estimate is computed
  over the **flattened** offsets of all retained rounds. Storing per-round entries (not a flat
  buffer) makes the window length unambiguous and independent of membership size.
- `consecutive_sidelines: BTreeMap<WorkerId, u32>` — per-worker count of consecutive rounds sidelined.

### Callbacks

- **`on_barrier_open(m, clock) -> BarrierPlan`**
  - `barrier_open = clock`; `round_offsets.clear()`.
  - If `offset_history` is empty (cold start / round 0): return `BarrierPlan { deadline: None }`
    (behave like baseline this round to seed the estimate).
  - Else compute `off = max(min_deadline, median(history) + k·MAD(history))` and return
    `BarrierPlan { deadline: Some(clock + off) }`. `median` and `MAD` (median absolute deviation)
    are computed on a sorted copy of the history; `k·MAD` rounds to integer µs.

- **`on_member_arrived(id, clock) -> Action`**
  - push `clock − barrier_open` into `round_offsets`; return `Action::None`.

- **`on_deadline(arrived, m) -> RoundResolution`**
  - Fold `round_offsets` into `offset_history` (push as one round entry; drop the oldest if over
    `history` rounds).
  - `need = m.quorum_size(quorum)` (reuse the existing `Membership::quorum_size`, which is
    `ceil(quorum · m.len())`).
  - If `arrived.len() < need` → `RoundResolution::Wait` (engine keeps waiting; a later full arrival
    or a heartbeat eviction resolves it — same as baseline behavior under no quorum).
  - Else: let `sidelined = m.ids() − arrived`. For each sidelined id, increment
    `consecutive_sidelines`; for each arrived id, reset it to 0. `evict = { id ∈ sidelined :
    consecutive_sidelines[id] ≥ max_sidelines }` (and clear their counters). Return
    `RoundResolution::Resolve { participants: arrived.to_vec(), evict }`.

The engine derives the actual `WorkerSidelined` set (`membership − participants − evict`) and emits
the events, so the policy never touches the trace.

## A/B harness

`crates/churn-core/src/ab.rs`:

```
pub struct AbResult { pub baseline: Metrics, pub straggler: Metrics }
impl AbResult { /* wall_clock_speedup(), utilization_gain(), stall_reduction() */ }
pub fn ab_compare(scenario: &Scenario, cfg: StragglerConfig) -> AbResult
```

`ab_compare` clones the `Scenario`, runs it once under `BaselinePolicy` and once under
`StragglerPolicy::new(cfg)`, and returns both `Metrics`. Same seed ⇒ deterministic, comparable.

## Scenarios (the workloads that prove the win)

Two committed, policy-agnostic files under `scenarios/`:

- **`persistent_straggler.json`** — N workers, one slowed ~10× for the whole run. Baseline blocks
  every round on it; `StragglerPolicy` sidelines it each round and evicts it after `M` consecutive
  sidelines. Expect a large wall-clock win and the slow node eventually evicted.
- **`transient_straggler.json`** — a node slowed for a bounded window then recovered (a later
  inject restores its speed, or its slowdown is scoped). `StragglerPolicy` sidelines it during the
  window (count never reaches `M`) and it rejoins freely once timely — proving the "transient slow
  → rejoin, not evict" middle ground.

(To support `transient_straggler`, add an `Inject::Restore { id, at }` that resets a worker's
`inner_step_mean` to its original value and clears the `Slow` state — small, symmetric with
`Inject::Slow`. If a recovered worker is simpler to express another way during implementation, the
plan may choose it, but the scenario must demonstrate transient-slow-then-recover.)

## CLI

Extend `run-scenario` with a **`--compare`** flag:
`run-scenario --compare <scenario.json>` runs `ab_compare` and prints baseline vs straggler vs
delta `Metrics` to stderr (trace still to stdout for the straggler run). Without the flag it stays
single-policy (baseline), as today. One binary, no new entrypoint.

## Golden traces

- **`straggler_persistent.jsonl`** — `StragglerPolicy` on `persistent_straggler.json`: shows
  `BarrierOpened` with a `deadline`, `WorkerSidelined` events, and eventually `WorkerEvicted`, with
  no unbounded straggler wait.
- Existing baseline goldens (`slow_node.jsonl`, `crash_evict.jsonl`) are untouched — `BaselinePolicy`
  behavior is byte-for-byte unchanged.

## Testing strategy

- **Policy unit tests:** deadline estimate over a known history (median + k·MAD); cold-start ⇒
  `deadline: None`; quorum gating in `on_deadline` (below quorum ⇒ `Wait`); graduated counter
  increments on sideline, resets on timely arrival, evicts at `M`.
- **A/B assertion test:** on `persistent_straggler.json`, assert
  `straggler.wall_clock < baseline.wall_clock` **and** `straggler.utilization > baseline.utilization`
  (the headline success criterion, as a regression guard).
- **Golden test** for `straggler_persistent.jsonl`, plus a behavior assertion (bounded straggler
  stall, ≥1 sideline, eventual eviction) independent of the exact bytes.
- **Determinism:** extend the existing proptest so `StragglerPolicy` runs are also byte-identical
  across two runs of the same seed + scenario.
- **Baseline regression:** the existing baseline goldens must still pass unchanged (proves the trait
  changes didn't alter baseline behavior).

## File structure

```
crates/churn-core/src/
  policy.rs        # modify: BarrierPlan{deadline}, RoundResolution{participants,evict}, BaselinePolicy
  straggler.rs     # new: StragglerConfig + StragglerPolicy + its unit tests
  ab.rs            # new: AbResult + ab_compare
  event.rs         # modify: add WorkerSidelined
  metrics.rs       # modify: add sidelines
  scenario.rs      # modify: add Inject::Restore (for transient recovery)
  sim.rs           # modify: resolve_round (evict + sideline emit); apply Inject::Restore
  bin/run-scenario.rs  # modify: --compare flag
crates/churn-core/tests/
  golden.rs            # add straggler golden + behavior assertion
  golden/straggler_persistent.jsonl   # new (generated, reviewed, committed)
  determinism.rs       # extend to cover StragglerPolicy
scenarios/
  persistent_straggler.json   # new
  transient_straggler.json    # new
```

## Open questions / risks

- **Tuning the win:** scenario parameters (slowdown factor, `H`, `k`, `quorum`) must be chosen so
  the win is unambiguous and the golden is stable. The plan fixes concrete values and commits the
  reviewed golden; CI then guards against drift.
- **Stall metric semantics:** `straggler_stall_time` is the comparison axis; if a clearer
  utilization definition emerges during implementation, keep `Metrics::utilization()` consistent
  across both policies so the A/B stays apples-to-apples.
- **Sidelined-node compute accounting:** a sidelined node restarts its inner steps each round
  (`compute_busy_time` is charged at schedule time, as in Phase 1), so it is charged ~one inner step
  per sidelined round — strictly *less* than baseline (which runs all `H` steps for it every round).
  This makes `StragglerPolicy` utilization compare *favorably*, so the headline A/B claim is robust;
  the exact compute figure is a known Phase-1-style modeling simplification, not a precise FLOP count.
