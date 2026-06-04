# churn-core Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `churn-core`, a deterministic discrete-event simulator of elastic-membership DiLoCo-style training with a pluggable `Policy` trait and a `BaselinePolicy` that mirrors PRIME/PCCL today, driven by a small Rust CLI and proven by determinism property tests + golden traces.

**Architecture:** Single-threaded discrete-event engine: one logical clock, one event queue ordered by `(time, seq)`, all randomness from a seeded `ChaCha8Rng`. The engine owns time/membership/network/events; a `Policy` trait owns only the round decisions. Same seed + scenario ⇒ byte-identical trace — determinism is an invariant enforced by tests.

**Tech Stack:** Rust 2021, `rand` + `rand_chacha` (seeded RNG), `serde` + `serde_json` (scenario + trace serialization), `proptest` (determinism property test). No PyO3/maturin in this plan (deferred to a follow-up plan).

**Scope note:** This plan covers `crates/churn-core` only — the pure-Rust engine, `BaselinePolicy`, scenarios, metrics, golden traces, and a `run-scenario` CLI binary. The PyO3/Python wheel and the phase-2 `StragglerPolicy` are deferred to separate plans.

---

## File Structure

```
churn/
├─ Cargo.toml                      # workspace manifest
└─ crates/
   └─ churn-core/
      ├─ Cargo.toml
      ├─ src/
      │  ├─ lib.rs                 # module wiring + re-exports
      │  ├─ time.rs                # Time logical-clock newtype
      │  ├─ rng.rs                 # seeded ChaCha8 RNG wrapper + samplers
      │  ├─ ids.rs                 # WorkerId
      │  ├─ worker.rs              # Worker + WorkerState lifecycle
      │  ├─ membership.rs          # Membership set + quorum
      │  ├─ network.rs             # latency/bandwidth model + partitions
      │  ├─ event.rs               # Event (trace) enum
      │  ├─ trace.rs               # Trace = Vec<Event> + JSONL (de)serialization
      │  ├─ policy.rs              # Policy trait + BarrierPlan/Action/RoundResolution + BaselinePolicy
      │  ├─ scenario.rs            # Scenario + WorkerSpec + Inject (declarative, serde)
      │  ├─ metrics.rs             # Metrics struct
      │  ├─ queue.rs               # EventQueue (BinaryHeap, (time, seq) order) + Op
      │  ├─ sim.rs                 # Simulator: clock, run loop, round logic
      │  └─ bin/
      │     └─ run-scenario.rs     # CLI: load scenario JSON → run → emit trace + metrics
      └─ tests/
         ├─ determinism.rs         # proptest: same seed+scenario → identical trace
         ├─ golden.rs              # golden-trace assertions
         └─ golden/
            ├─ slow_node.jsonl     # committed expected trace (slow-node pathology)
            └─ crash_evict.jsonl   # committed expected trace (crash → eviction)
```

Each `src/*.rs` file has one responsibility. `sim.rs` is the only file that ties entities together; everything else is independently unit-testable.

---

### Task 0: Workspace + crate skeleton

**Files:**
- Create: `Cargo.toml` (workspace root)
- Create: `crates/churn-core/Cargo.toml`
- Create: `crates/churn-core/src/lib.rs`

- [ ] **Step 1: Create the workspace manifest**

Create `Cargo.toml`:

```toml
[workspace]
resolver = "2"
members = ["crates/churn-core"]

[workspace.package]
edition = "2021"
license = "MIT OR Apache-2.0"
repository = "https://github.com/pjdurden/churn"

[workspace.dependencies]
rand = "0.8"
rand_chacha = "0.3"
serde = { version = "1", features = ["derive"] }
serde_json = "1"
proptest = "1"
```

- [ ] **Step 2: Create the crate manifest**

Create `crates/churn-core/Cargo.toml`:

```toml
[package]
name = "churn-core"
version = "0.1.0"
edition.workspace = true
license.workspace = true
repository.workspace = true
description = "Deterministic discrete-event simulator for elastic-membership DiLoCo training"

[dependencies]
rand.workspace = true
rand_chacha.workspace = true
serde.workspace = true
serde_json.workspace = true

[dev-dependencies]
proptest.workspace = true

[[bin]]
name = "run-scenario"
path = "src/bin/run-scenario.rs"
```

- [ ] **Step 3: Create a minimal lib.rs so the crate compiles**

Create `crates/churn-core/src/lib.rs`:

```rust
//! `churn-core` — a deterministic discrete-event simulator of elastic-membership
//! DiLoCo-style training. The engine owns time, membership, network, and events;
//! a [`Policy`] owns only the round decisions. Same seed + scenario ⇒ identical trace.

// Modules are added task-by-task; see docs/superpowers/plans for the build order.
```

- [ ] **Step 4: Create a placeholder bin so the `[[bin]]` target resolves**

Create `crates/churn-core/src/bin/run-scenario.rs`:

```rust
fn main() {
    // Implemented in the final task.
    eprintln!("run-scenario: not yet implemented");
    std::process::exit(1);
}
```

- [ ] **Step 5: Verify the workspace builds**

Run: `cd ~/churn && cargo build`
Expected: compiles with no errors (warnings about unused code are fine at this stage).

- [ ] **Step 6: Commit**

```bash
cd ~/churn
git add Cargo.toml crates/churn-core/Cargo.toml crates/churn-core/src/lib.rs crates/churn-core/src/bin/run-scenario.rs
git commit -m "chore: scaffold churn workspace and churn-core crate"
```

---

### Task 1: `Time` logical clock

**Files:**
- Create: `crates/churn-core/src/time.rs`
- Modify: `crates/churn-core/src/lib.rs`

- [ ] **Step 1: Write the failing test**

Append to `crates/churn-core/src/time.rs`:

```rust
//! Logical simulation time in microseconds. No wall-clock is ever read.

use serde::{Deserialize, Serialize};

/// A point on (or span of) the logical clock, measured in microseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Time(pub u64);

impl Time {
    pub const ZERO: Time = Time(0);

    pub fn saturating_add(self, micros: u64) -> Time {
        Time(self.0.saturating_add(micros))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordering_is_by_micros() {
        assert!(Time(1) < Time(2));
        assert_eq!(Time::ZERO, Time(0));
    }

    #[test]
    fn saturating_add_does_not_overflow() {
        assert_eq!(Time(u64::MAX).saturating_add(10), Time(u64::MAX));
        assert_eq!(Time(5).saturating_add(10), Time(15));
    }
}
```

- [ ] **Step 2: Wire the module**

Add to `crates/churn-core/src/lib.rs`:

```rust
pub mod time;
pub use time::Time;
```

- [ ] **Step 3: Run the test**

Run: `cd ~/churn && cargo test -p churn-core time::`
Expected: PASS (2 tests).

- [ ] **Step 4: Commit**

```bash
cd ~/churn
git add crates/churn-core/src/time.rs crates/churn-core/src/lib.rs
git commit -m "feat(core): add Time logical clock newtype"
```

---

### Task 2: Seeded RNG wrapper

**Files:**
- Create: `crates/churn-core/src/rng.rs`
- Modify: `crates/churn-core/src/lib.rs`

- [ ] **Step 1: Write the failing test**

Create `crates/churn-core/src/rng.rs`:

```rust
//! All simulator randomness flows through this seeded wrapper so that a given
//! seed produces an identical stream of draws across runs and platforms.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Deterministic RNG. Construct from a `u64` seed; identical seeds yield
/// identical draw sequences.
#[derive(Debug, Clone)]
pub struct DetRng {
    inner: ChaCha8Rng,
}

impl DetRng {
    pub fn from_seed(seed: u64) -> Self {
        DetRng {
            inner: ChaCha8Rng::seed_from_u64(seed),
        }
    }

    /// Sample a duration (microseconds) around `mean` with uniform `± jitter`.
    /// Returns at least 1 so durations never collapse to zero.
    pub fn duration(&mut self, mean: u64, jitter: u64) -> u64 {
        if jitter == 0 {
            return mean.max(1);
        }
        let lo = mean.saturating_sub(jitter);
        let hi = mean.saturating_add(jitter);
        self.inner.gen_range(lo..=hi).max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_same_stream() {
        let mut a = DetRng::from_seed(42);
        let mut b = DetRng::from_seed(42);
        for _ in 0..100 {
            assert_eq!(a.duration(1000, 250), b.duration(1000, 250));
        }
    }

    #[test]
    fn different_seed_different_stream() {
        let mut a = DetRng::from_seed(1);
        let mut b = DetRng::from_seed(2);
        let sa: Vec<u64> = (0..50).map(|_| a.duration(1000, 250)).collect();
        let sb: Vec<u64> = (0..50).map(|_| b.duration(1000, 250)).collect();
        assert_ne!(sa, sb);
    }

    #[test]
    fn duration_is_at_least_one() {
        let mut r = DetRng::from_seed(7);
        assert!(r.duration(0, 0) >= 1);
        for _ in 0..100 {
            assert!(r.duration(1, 5) >= 1);
        }
    }
}
```

- [ ] **Step 2: Wire the module**

Add to `crates/churn-core/src/lib.rs`:

```rust
pub mod rng;
pub use rng::DetRng;
```

- [ ] **Step 3: Run the test**

Run: `cd ~/churn && cargo test -p churn-core rng::`
Expected: PASS (3 tests).

- [ ] **Step 4: Commit**

```bash
cd ~/churn
git add crates/churn-core/src/rng.rs crates/churn-core/src/lib.rs
git commit -m "feat(core): add seeded DetRng wrapper"
```

---

### Task 3: `WorkerId`

**Files:**
- Create: `crates/churn-core/src/ids.rs`
- Modify: `crates/churn-core/src/lib.rs`

- [ ] **Step 1: Write the failing test**

Create `crates/churn-core/src/ids.rs`:

```rust
//! Stable identifiers for simulation entities.

use serde::{Deserialize, Serialize};

/// Identifies a worker. Stable for the worker's whole lifetime, including across
/// leave/rejoin (a rejoin reuses the same id).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct WorkerId(pub u32);

impl std::fmt::Display for WorkerId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "w{}", self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_is_prefixed() {
        assert_eq!(WorkerId(3).to_string(), "w3");
    }

    #[test]
    fn ids_sort_numerically() {
        let mut ids = vec![WorkerId(2), WorkerId(0), WorkerId(1)];
        ids.sort();
        assert_eq!(ids, vec![WorkerId(0), WorkerId(1), WorkerId(2)]);
    }
}
```

- [ ] **Step 2: Wire the module**

Add to `crates/churn-core/src/lib.rs`:

```rust
pub mod ids;
pub use ids::WorkerId;
```

- [ ] **Step 3: Run the test**

Run: `cd ~/churn && cargo test -p churn-core ids::`
Expected: PASS (2 tests).

- [ ] **Step 4: Commit**

```bash
cd ~/churn
git add crates/churn-core/src/ids.rs crates/churn-core/src/lib.rs
git commit -m "feat(core): add WorkerId"
```

---

### Task 4: `Worker` + lifecycle

**Files:**
- Create: `crates/churn-core/src/worker.rs`
- Modify: `crates/churn-core/src/lib.rs`

- [ ] **Step 1: Write the failing test**

Create `crates/churn-core/src/worker.rs`:

```rust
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
            inner_step_jitter,
            last_heartbeat: Time::ZERO,
        }
    }

    /// True while the worker emits heartbeats and makes progress.
    pub fn is_alive(&self) -> bool {
        matches!(self.state, WorkerState::Active | WorkerState::Slow | WorkerState::Joining)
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

    /// Apply a slowdown by multiplying the mean inner-step duration.
    pub fn make_slow(&mut self, factor: u32) {
        self.inner_step_mean = self.inner_step_mean.saturating_mul(factor as u64);
        if self.is_alive() {
            self.state = WorkerState::Slow;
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
}
```

- [ ] **Step 2: Wire the module**

Add to `crates/churn-core/src/lib.rs`:

```rust
pub mod worker;
pub use worker::{Worker, WorkerState};
```

- [ ] **Step 3: Run the test**

Run: `cd ~/churn && cargo test -p churn-core worker::`
Expected: PASS (4 tests).

- [ ] **Step 4: Commit**

```bash
cd ~/churn
git add crates/churn-core/src/worker.rs crates/churn-core/src/lib.rs
git commit -m "feat(core): add Worker lifecycle"
```

---

### Task 5: `Membership` + quorum

**Files:**
- Create: `crates/churn-core/src/membership.rs`
- Modify: `crates/churn-core/src/lib.rs`

- [ ] **Step 1: Write the failing test**

Create `crates/churn-core/src/membership.rs`:

```rust
//! The current participant set the round policy reasons over. Always kept sorted
//! so that iteration order is deterministic.

use crate::ids::WorkerId;

#[derive(Debug, Clone, Default)]
pub struct Membership {
    members: Vec<WorkerId>,
}

impl Membership {
    pub fn new() -> Self {
        Membership { members: Vec::new() }
    }

    /// Add a participant. No-op if already present. Keeps the set sorted.
    pub fn insert(&mut self, id: WorkerId) {
        if let Err(pos) = self.members.binary_search(&id) {
            self.members.insert(pos, id);
        }
    }

    /// Remove a participant. No-op if absent.
    pub fn remove(&mut self, id: WorkerId) {
        if let Ok(pos) = self.members.binary_search(&id) {
            self.members.remove(pos);
        }
    }

    pub fn contains(&self, id: WorkerId) -> bool {
        self.members.binary_search(&id).is_ok()
    }

    pub fn len(&self) -> usize {
        self.members.len()
    }

    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// Members in ascending id order.
    pub fn ids(&self) -> &[WorkerId] {
        &self.members
    }

    /// Smallest count that satisfies the quorum fraction `q` of the current set,
    /// rounded up. `quorum_size(1.0)` == `len()`.
    pub fn quorum_size(&self, q: f64) -> usize {
        let n = self.members.len() as f64;
        (n * q).ceil() as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_is_idempotent_and_sorted() {
        let mut m = Membership::new();
        m.insert(WorkerId(2));
        m.insert(WorkerId(0));
        m.insert(WorkerId(2));
        assert_eq!(m.ids(), &[WorkerId(0), WorkerId(2)]);
        assert_eq!(m.len(), 2);
    }

    #[test]
    fn remove_absent_is_noop() {
        let mut m = Membership::new();
        m.insert(WorkerId(1));
        m.remove(WorkerId(9));
        assert_eq!(m.len(), 1);
        m.remove(WorkerId(1));
        assert!(m.is_empty());
    }

    #[test]
    fn quorum_size_rounds_up() {
        let mut m = Membership::new();
        for i in 0..4 {
            m.insert(WorkerId(i));
        }
        assert_eq!(m.quorum_size(1.0), 4);
        assert_eq!(m.quorum_size(0.75), 3);
        assert_eq!(m.quorum_size(0.5), 2);
        // 4 * 0.6 = 2.4 -> ceil 3
        assert_eq!(m.quorum_size(0.6), 3);
    }
}
```

- [ ] **Step 2: Wire the module**

Add to `crates/churn-core/src/lib.rs`:

```rust
pub mod membership;
pub use membership::Membership;
```

- [ ] **Step 3: Run the test**

Run: `cd ~/churn && cargo test -p churn-core membership::`
Expected: PASS (3 tests).

- [ ] **Step 4: Commit**

```bash
cd ~/churn
git add crates/churn-core/src/membership.rs crates/churn-core/src/lib.rs
git commit -m "feat(core): add Membership set with quorum"
```

---

### Task 6: `Network` latency/bandwidth + partitions

**Files:**
- Create: `crates/churn-core/src/network.rs`
- Modify: `crates/churn-core/src/lib.rs`

- [ ] **Step 1: Write the failing test**

Create `crates/churn-core/src/network.rs`:

```rust
//! A coarse latency + bandwidth model. Phase 1 does not predict absolute
//! throughput; this exists to make collective and state-transfer durations a
//! deterministic function of membership size and byte volume, and to express
//! partitions (groups that cannot deliver to each other).

use crate::ids::WorkerId;
use crate::time::Time;

#[derive(Debug, Clone)]
pub struct Network {
    /// One-way base latency (microseconds) between any two reachable peers.
    base_latency: u64,
    /// Aggregate bandwidth in bytes per microsecond used for byte-volume transfers.
    bandwidth_bpus: u64,
    /// Active partition: a list of disjoint groups. Two workers can communicate
    /// only if they share a group. Empty ⇒ fully connected.
    partition: Vec<Vec<WorkerId>>,
}

impl Network {
    pub fn new(base_latency: u64, bandwidth_bpus: u64) -> Self {
        Network {
            base_latency,
            bandwidth_bpus: bandwidth_bpus.max(1),
            partition: Vec::new(),
        }
    }

    pub fn set_partition(&mut self, groups: Vec<Vec<WorkerId>>) {
        self.partition = groups;
    }

    pub fn clear_partition(&mut self) {
        self.partition.clear();
    }

    /// Can `a` deliver a message to `b` under the current partition?
    pub fn reachable(&self, a: WorkerId, b: WorkerId) -> bool {
        if a == b {
            return true;
        }
        if self.partition.is_empty() {
            return true;
        }
        self.partition
            .iter()
            .any(|g| g.contains(&a) && g.contains(&b))
    }

    /// Duration of an all-reduce-style collective over `n` participants moving
    /// `bytes` of payload: a `log2(n)`-depth latency term plus a bandwidth term.
    pub fn collective_duration(&self, n: usize, bytes: u64) -> Time {
        let depth = if n <= 1 { 0 } else { (usize::BITS - (n - 1).leading_zeros()) as u64 };
        let latency_term = self.base_latency.saturating_mul(depth.max(1));
        let bw_term = bytes / self.bandwidth_bpus;
        Time(latency_term.saturating_add(bw_term))
    }

    /// Duration for a joiner to fetch `bytes` of shared state from one peer.
    pub fn transfer_duration(&self, bytes: u64) -> Time {
        Time(self.base_latency.saturating_add(bytes / self.bandwidth_bpus))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fully_connected_by_default() {
        let net = Network::new(100, 10);
        assert!(net.reachable(WorkerId(0), WorkerId(1)));
    }

    #[test]
    fn partition_blocks_cross_group_delivery() {
        let mut net = Network::new(100, 10);
        net.set_partition(vec![vec![WorkerId(0), WorkerId(1)], vec![WorkerId(2)]]);
        assert!(net.reachable(WorkerId(0), WorkerId(1)));
        assert!(!net.reachable(WorkerId(0), WorkerId(2)));
        assert!(net.reachable(WorkerId(2), WorkerId(2)));
        net.clear_partition();
        assert!(net.reachable(WorkerId(0), WorkerId(2)));
    }

    #[test]
    fn collective_duration_grows_with_n_and_bytes() {
        let net = Network::new(100, 10); // 10 bytes/us
        let d1 = net.collective_duration(2, 0); // depth 1 -> 100us
        let d2 = net.collective_duration(8, 0); // depth 3 -> 300us
        assert!(d2 > d1);
        let d3 = net.collective_duration(2, 1000); // +1000/10 = +100us
        assert_eq!(d3.0, d1.0 + 100);
    }

    #[test]
    fn transfer_duration_includes_latency_and_bandwidth() {
        let net = Network::new(100, 10);
        assert_eq!(net.transfer_duration(1000), Time(100 + 100));
    }
}
```

- [ ] **Step 2: Wire the module**

Add to `crates/churn-core/src/lib.rs`:

```rust
pub mod network;
pub use network::Network;
```

- [ ] **Step 3: Run the test**

Run: `cd ~/churn && cargo test -p churn-core network::`
Expected: PASS (4 tests).

- [ ] **Step 4: Commit**

```bash
cd ~/churn
git add crates/churn-core/src/network.rs crates/churn-core/src/lib.rs
git commit -m "feat(core): add Network latency/bandwidth model with partitions"
```

---

### Task 7: `Event` (trace) enum

**Files:**
- Create: `crates/churn-core/src/event.rs`
- Modify: `crates/churn-core/src/lib.rs`

- [ ] **Step 1: Write the failing test**

Create `crates/churn-core/src/event.rs`:

```rust
//! The typed trace events the simulator emits. The ordered list of these IS the
//! golden-test artifact and the thing diffed between policies. Every variant
//! carries the logical time it occurred at.

use crate::ids::WorkerId;
use crate::time::Time;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum Event {
    WorkerJoined { at: Time, id: WorkerId },
    WorkerActivated { at: Time, id: WorkerId },
    WorkerLeft { at: Time, id: WorkerId },
    WorkerCrashed { at: Time, id: WorkerId },
    WorkerSlowed { at: Time, id: WorkerId, factor: u32 },
    InnerStepDone { at: Time, id: WorkerId, round: u64, step: u32 },
    BarrierOpened { at: Time, round: u64, deadline: Option<Time> },
    MemberArrived { at: Time, id: WorkerId, round: u64 },
    HeartbeatMiss { at: Time, id: WorkerId },
    WorkerEvicted { at: Time, id: WorkerId },
    PartitionSet { at: Time },
    PartitionCleared { at: Time },
    OuterStepResolved { at: Time, round: u64, participants: Vec<WorkerId> },
}

impl Event {
    pub fn at(&self) -> Time {
        match self {
            Event::WorkerJoined { at, .. }
            | Event::WorkerActivated { at, .. }
            | Event::WorkerLeft { at, .. }
            | Event::WorkerCrashed { at, .. }
            | Event::WorkerSlowed { at, .. }
            | Event::InnerStepDone { at, .. }
            | Event::BarrierOpened { at, .. }
            | Event::MemberArrived { at, .. }
            | Event::HeartbeatMiss { at, .. }
            | Event::WorkerEvicted { at, .. }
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
        let e = Event::WorkerJoined { at: Time(42), id: WorkerId(1) };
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
}
```

- [ ] **Step 2: Wire the module**

Add to `crates/churn-core/src/lib.rs`:

```rust
pub mod event;
pub use event::Event;
```

- [ ] **Step 3: Run the test**

Run: `cd ~/churn && cargo test -p churn-core event::`
Expected: PASS (2 tests).

- [ ] **Step 4: Commit**

```bash
cd ~/churn
git add crates/churn-core/src/event.rs crates/churn-core/src/lib.rs
git commit -m "feat(core): add typed trace Event enum"
```

---

### Task 8: `Trace` + JSONL serialization

**Files:**
- Create: `crates/churn-core/src/trace.rs`
- Modify: `crates/churn-core/src/lib.rs`

- [ ] **Step 1: Write the failing test**

Create `crates/churn-core/src/trace.rs`:

```rust
//! An ordered list of trace events plus newline-delimited-JSON (JSONL) read/write
//! used for committed golden files. One event per line keeps git diffs readable.

use crate::event::Event;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Trace {
    events: Vec<Event>,
}

impl Trace {
    pub fn new() -> Self {
        Trace { events: Vec::new() }
    }

    pub fn push(&mut self, e: Event) {
        self.events.push(e);
    }

    pub fn events(&self) -> &[Event] {
        &self.events
    }

    pub fn len(&self) -> usize {
        self.events.len()
    }

    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Serialize to newline-delimited JSON (one event per line, trailing newline).
    pub fn to_jsonl(&self) -> String {
        let mut out = String::new();
        for e in &self.events {
            out.push_str(&serde_json::to_string(e).expect("Event serializes"));
            out.push('\n');
        }
        out
    }

    /// Parse newline-delimited JSON. Blank lines are ignored.
    pub fn from_jsonl(s: &str) -> Result<Trace, serde_json::Error> {
        let mut t = Trace::new();
        for line in s.lines() {
            if line.trim().is_empty() {
                continue;
            }
            t.push(serde_json::from_str(line)?);
        }
        Ok(t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::WorkerId;
    use crate::time::Time;

    #[test]
    fn jsonl_round_trips() {
        let mut t = Trace::new();
        t.push(Event::WorkerJoined { at: Time(0), id: WorkerId(0) });
        t.push(Event::OuterStepResolved { at: Time(10), round: 0, participants: vec![WorkerId(0)] });
        let text = t.to_jsonl();
        assert_eq!(text.lines().count(), 2);
        let back = Trace::from_jsonl(&text).unwrap();
        assert_eq!(t, back);
    }

    #[test]
    fn from_jsonl_ignores_blank_lines() {
        let text = "\n\n";
        assert!(Trace::from_jsonl(text).unwrap().is_empty());
    }
}
```

- [ ] **Step 2: Wire the module**

Add to `crates/churn-core/src/lib.rs`:

```rust
pub mod trace;
pub use trace::Trace;
```

- [ ] **Step 3: Run the test**

Run: `cd ~/churn && cargo test -p churn-core trace::`
Expected: PASS (2 tests).

- [ ] **Step 4: Commit**

```bash
cd ~/churn
git add crates/churn-core/src/trace.rs crates/churn-core/src/lib.rs
git commit -m "feat(core): add Trace with JSONL serialization"
```

---

### Task 9: `Policy` trait + `BaselinePolicy`

**Files:**
- Create: `crates/churn-core/src/policy.rs`
- Modify: `crates/churn-core/src/lib.rs`

- [ ] **Step 1: Write the failing test**

Create `crates/churn-core/src/policy.rs`:

```rust
//! The single pluggable seam. The engine owns time/membership/network/events;
//! a `Policy` owns only the round decisions. Phase 1 ships [`BaselinePolicy`],
//! which mirrors PRIME/PCCL today: the barrier waits for everyone, dead nodes
//! are evicted by heartbeat, and stragglers block the round.

use crate::ids::WorkerId;
use crate::membership::Membership;
use crate::time::Time;

/// What the policy decides when a barrier opens.
#[derive(Debug, Clone, PartialEq)]
pub struct BarrierPlan {
    /// Soft deadline; `None` means "wait indefinitely for full membership".
    pub deadline: Option<Time>,
    /// Fraction of current membership required to resolve the round.
    pub quorum: f64,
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
    /// Resolve the outer step with exactly these participants.
    Resolve { participants: Vec<WorkerId> },
    /// Keep waiting (no quorum yet).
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
        BarrierPlan { deadline: None, quorum: 1.0 }
    }

    fn on_member_arrived(&mut self, _id: WorkerId, _clock: Time) -> Action {
        Action::None
    }

    fn on_heartbeat_miss(&mut self, id: WorkerId) -> Action {
        Action::Evict(id)
    }

    fn on_deadline(&mut self, arrived: &[WorkerId], m: &Membership) -> RoundResolution {
        // Baseline has no soft deadline, so this only fires when membership is
        // already complete (the engine resolves on full arrival). Require all.
        if arrived.len() >= m.len() && !m.is_empty() {
            RoundResolution::Resolve { participants: arrived.to_vec() }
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
        assert_eq!(plan.quorum, 1.0);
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
            RoundResolution::Resolve { participants: all }
        );
    }
}
```

- [ ] **Step 2: Wire the module**

Add to `crates/churn-core/src/lib.rs`:

```rust
pub mod policy;
pub use policy::{Action, BarrierPlan, BaselinePolicy, Policy, RoundResolution};
```

- [ ] **Step 3: Run the test**

Run: `cd ~/churn && cargo test -p churn-core policy::`
Expected: PASS (3 tests).

- [ ] **Step 4: Commit**

```bash
cd ~/churn
git add crates/churn-core/src/policy.rs crates/churn-core/src/lib.rs
git commit -m "feat(core): add Policy trait and BaselinePolicy"
```

---

### Task 10: `Scenario` declarative model

**Files:**
- Create: `crates/churn-core/src/scenario.rs`
- Modify: `crates/churn-core/src/lib.rs`

- [ ] **Step 1: Write the failing test**

Create `crates/churn-core/src/scenario.rs`:

```rust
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
    Crash { id: WorkerId, at: Time },
    Leave { id: WorkerId, at: Time },
    Slow { id: WorkerId, at: Time, factor: u32 },
    Partition { at: Time, groups: Vec<Vec<WorkerId>> },
    ClearPartition { at: Time },
}

impl Inject {
    pub fn at(&self) -> Time {
        match self {
            Inject::Crash { at, .. }
            | Inject::Leave { at, .. }
            | Inject::Slow { at, .. }
            | Inject::Partition { at, .. }
            | Inject::ClearPartition { at } => *at,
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
    /// Shared-state size a joiner fetches, and the collective payload size.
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
        assert_eq!(Inject::Crash { id: WorkerId(1), at: Time(50) }.at(), Time(50));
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
        assert_eq!(s.injects[0], Inject::Crash { id: WorkerId(0), at: Time(5000) });
        assert_eq!(s.inner_steps, 4);
    }
}
```

Note: `WorkerId(0)` serializes as the bare integer `0` because `WorkerId` is a newtype tuple struct — that is why the JSON uses `"id": 0`.

- [ ] **Step 2: Wire the module**

Add to `crates/churn-core/src/lib.rs`:

```rust
pub mod scenario;
pub use scenario::{Inject, Scenario, WorkerSpec};
```

- [ ] **Step 3: Run the test**

Run: `cd ~/churn && cargo test -p churn-core scenario::`
Expected: PASS (2 tests).

- [ ] **Step 4: Commit**

```bash
cd ~/churn
git add crates/churn-core/src/scenario.rs crates/churn-core/src/lib.rs
git commit -m "feat(core): add declarative Scenario model"
```

---

### Task 11: `Metrics`

**Files:**
- Create: `crates/churn-core/src/metrics.rs`
- Modify: `crates/churn-core/src/lib.rs`

- [ ] **Step 1: Write the failing test**

Create `crates/churn-core/src/metrics.rs`:

```rust
//! Run summary. Phase 1 is for relative comparison between policies, not absolute
//! throughput — these numbers are meaningful as A/B deltas on identical seeds.

use crate::time::Time;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Metrics {
    /// Logical time the target-th outer step resolved (or the horizon if unmet).
    pub wall_clock: Time,
    pub outer_steps_completed: u64,
    /// Sum of inner-step durations actually executed.
    pub compute_busy_time: u64,
    /// Time workers spent blocked at barriers waiting on the slowest arrivals.
    pub straggler_stall_time: u64,
    /// Time spent waiting on joiners fetching shared state.
    pub joiner_stall_time: u64,
    pub evictions: u64,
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
        }
    }

    /// Fraction of (busy + straggler-stall) time spent doing compute. 1.0 means no
    /// stall. Returns 1.0 when no time has elapsed.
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
}
```

- [ ] **Step 2: Wire the module**

Add to `crates/churn-core/src/lib.rs`:

```rust
pub mod metrics;
pub use metrics::Metrics;
```

- [ ] **Step 3: Run the test**

Run: `cd ~/churn && cargo test -p churn-core metrics::`
Expected: PASS (3 tests).

- [ ] **Step 4: Commit**

```bash
cd ~/churn
git add crates/churn-core/src/metrics.rs crates/churn-core/src/lib.rs
git commit -m "feat(core): add Metrics summary"
```

---

### Task 12: `EventQueue` + internal `Op`

**Files:**
- Create: `crates/churn-core/src/queue.rs`
- Modify: `crates/churn-core/src/lib.rs`

This is the deterministic ordering core: scheduled internal operations ordered by `(time, seq)`, where `seq` is a monotonically increasing insertion counter so ties break by insertion order — never by address or hash.

- [ ] **Step 1: Write the failing test**

Create `crates/churn-core/src/queue.rs`:

```rust
//! The min-ordered queue of scheduled internal operations. Ordering key is
//! `(time, seq)`: earliest time first, ties broken by insertion order. This is
//! the heart of determinism — no wall-clock, no hashing, no address ordering.

use crate::ids::WorkerId;
use crate::time::Time;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// An internal scheduled operation (distinct from a trace `Event`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Op {
    /// A worker finished one inner step of the given round.
    InnerStepComplete { id: WorkerId, round: u64 },
    /// A worker's shared-state fetch finished; it can enter the outer step.
    JoinFetchComplete { id: WorkerId },
    /// Periodic heartbeat tick for a worker.
    HeartbeatTick { id: WorkerId },
    /// The round's barrier deadline fired.
    BarrierDeadline { round: u64 },
    /// The modeled collective for a resolved round finished.
    CollectiveComplete { round: u64 },
    /// Apply scenario inject number `index`.
    Inject { index: usize },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Scheduled {
    time: Time,
    seq: u64,
    op: Op,
}

impl Ord for Scheduled {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap is a max-heap; invert so the *smallest* (time, seq) pops first.
        other
            .time
            .cmp(&self.time)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

impl PartialOrd for Scheduled {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Default)]
pub struct EventQueue {
    heap: BinaryHeap<Scheduled>,
    next_seq: u64,
}

impl EventQueue {
    pub fn new() -> Self {
        EventQueue { heap: BinaryHeap::new(), next_seq: 0 }
    }

    /// Schedule `op` to run at `time`. Insertion order is recorded so equal-time
    /// ops pop in the order they were scheduled.
    pub fn schedule(&mut self, time: Time, op: Op) {
        let seq = self.next_seq;
        self.next_seq += 1;
        self.heap.push(Scheduled { time, seq, op });
    }

    /// Pop the earliest `(time, op)` or `None` if empty.
    pub fn pop(&mut self) -> Option<(Time, Op)> {
        self.heap.pop().map(|s| (s.time, s.op))
    }

    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pops_in_time_order() {
        let mut q = EventQueue::new();
        q.schedule(Time(30), Op::HeartbeatTick { id: WorkerId(0) });
        q.schedule(Time(10), Op::HeartbeatTick { id: WorkerId(1) });
        q.schedule(Time(20), Op::HeartbeatTick { id: WorkerId(2) });
        let times: Vec<Time> = std::iter::from_fn(|| q.pop().map(|(t, _)| t)).collect();
        assert_eq!(times, vec![Time(10), Time(20), Time(30)]);
    }

    #[test]
    fn ties_break_by_insertion_order() {
        let mut q = EventQueue::new();
        q.schedule(Time(10), Op::InnerStepComplete { id: WorkerId(0), round: 0 });
        q.schedule(Time(10), Op::InnerStepComplete { id: WorkerId(1), round: 0 });
        q.schedule(Time(10), Op::InnerStepComplete { id: WorkerId(2), round: 0 });
        let ids: Vec<WorkerId> = std::iter::from_fn(|| {
            q.pop().map(|(_, op)| match op {
                Op::InnerStepComplete { id, .. } => id,
                _ => unreachable!(),
            })
        })
        .collect();
        assert_eq!(ids, vec![WorkerId(0), WorkerId(1), WorkerId(2)]);
    }

    #[test]
    fn empty_pops_none() {
        let mut q = EventQueue::new();
        assert!(q.is_empty());
        assert_eq!(q.pop(), None);
    }
}
```

- [ ] **Step 2: Wire the module**

Add to `crates/churn-core/src/lib.rs`:

```rust
pub mod queue;
pub use queue::{EventQueue, Op};
```

- [ ] **Step 3: Run the test**

Run: `cd ~/churn && cargo test -p churn-core queue::`
Expected: PASS (3 tests).

- [ ] **Step 4: Commit**

```bash
cd ~/churn
git add crates/churn-core/src/queue.rs crates/churn-core/src/lib.rs
git commit -m "feat(core): add deterministic EventQueue with (time, seq) ordering"
```

---

### Task 13: `Simulator` — construction + scenario injects

This task builds the engine skeleton: it holds all entities, seeds the workers, schedules the initial joins and the injects, and processes membership/fault injects into trace events. The round loop is added in Tasks 14–15.

**Files:**
- Create: `crates/churn-core/src/sim.rs`
- Modify: `crates/churn-core/src/lib.rs`

- [ ] **Step 1: Write the failing test**

Create `crates/churn-core/src/sim.rs`:

```rust
//! The discrete-event engine. Owns the clock, the entities, the network, the RNG,
//! the event queue, and the trace. Drives the DiLoCo round loop, consulting the
//! `Policy` for every decision. Single-threaded; the run loop is the only mutator
//! of the clock.

use std::collections::BTreeMap;

use crate::event::Event;
use crate::ids::WorkerId;
use crate::membership::Membership;
use crate::metrics::Metrics;
use crate::network::Network;
use crate::policy::Policy;
use crate::queue::{EventQueue, Op};
use crate::rng::DetRng;
use crate::scenario::{Inject, Scenario};
use crate::time::Time;
use crate::trace::Trace;
use crate::worker::{Worker, WorkerState};

pub struct Simulator {
    clock: Time,
    rng: DetRng,
    workers: BTreeMap<WorkerId, Worker>,
    membership: Membership,
    network: Network,
    queue: EventQueue,
    trace: Trace,
    metrics: Metrics,
    scenario: Scenario,
}

impl Simulator {
    /// Build a simulator from a scenario. Schedules the initial joins and all
    /// injects but does not run.
    pub fn new(scenario: Scenario) -> Self {
        let rng = DetRng::from_seed(scenario.seed);
        let network = Network::new(scenario.base_latency, scenario.bandwidth_bpus);
        let mut sim = Simulator {
            clock: Time::ZERO,
            rng,
            workers: BTreeMap::new(),
            membership: Membership::new(),
            network,
            queue: EventQueue::new(),
            trace: Trace::new(),
            metrics: Metrics::new(),
            scenario,
        };
        sim.seed_workers();
        sim.schedule_injects();
        sim
    }

    fn seed_workers(&mut self) {
        for spec in &self.scenario.workers.clone() {
            let w = Worker::new(spec.id, spec.inner_step_mean, spec.inner_step_jitter);
            self.workers.insert(spec.id, w);
            // Initial cohort (join_at == 0) starts a state fetch immediately;
            // later joiners are scheduled at their join time.
            self.queue.schedule(spec.join_at, Op::JoinFetchComplete { id: spec.id });
        }
    }

    fn schedule_injects(&mut self) {
        for (index, inject) in self.scenario.injects.iter().enumerate() {
            self.queue.schedule(inject.at(), Op::Inject { index });
        }
    }

    fn emit(&mut self, e: Event) {
        self.trace.push(e);
    }

    /// Apply scenario inject `index` at the current clock.
    fn apply_inject(&mut self, index: usize) {
        let inject = self.scenario.injects[index].clone();
        match inject {
            Inject::Crash { id, .. } => {
                // A crash is a *silent* death: the worker stops responding but stays
                // in membership until the heartbeat monitor detects the silence and
                // evicts it (mirrors PRIME). Graceful `Leave` is what removes a
                // member immediately.
                if let Some(w) = self.workers.get_mut(&id) {
                    w.crash();
                }
                self.emit(Event::WorkerCrashed { at: self.clock, id });
            }
            Inject::Leave { id, .. } => {
                if let Some(w) = self.workers.get_mut(&id) {
                    w.leave();
                }
                self.membership.remove(id);
                self.emit(Event::WorkerLeft { at: self.clock, id });
            }
            Inject::Slow { id, factor, .. } => {
                if let Some(w) = self.workers.get_mut(&id) {
                    w.make_slow(factor);
                }
                self.emit(Event::WorkerSlowed { at: self.clock, id, factor });
            }
            Inject::Partition { groups, .. } => {
                self.network.set_partition(groups);
                self.emit(Event::PartitionSet { at: self.clock });
            }
            Inject::ClearPartition { .. } => {
                self.network.clear_partition();
                self.emit(Event::PartitionCleared { at: self.clock });
            }
        }
    }

    pub fn trace(&self) -> &Trace {
        &self.trace
    }

    pub fn metrics(&self) -> &Metrics {
        &self.metrics
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenario::WorkerSpec;

    fn one_worker_scenario() -> Scenario {
        Scenario {
            seed: 1,
            workers: vec![WorkerSpec {
                id: WorkerId(0),
                join_at: Time::ZERO,
                inner_step_mean: 1000,
                inner_step_jitter: 0,
            }],
            injects: vec![Inject::Crash { id: WorkerId(0), at: Time(5000) }],
            inner_steps: 2,
            target_outer_steps: 1,
            horizon: Time(1_000_000),
            heartbeat_period: 1000,
            heartbeat_miss_threshold: 3,
            base_latency: 100,
            bandwidth_bpus: 10,
            state_bytes: 100,
        }
    }

    #[test]
    fn new_seeds_workers_into_the_map() {
        let sim = Simulator::new(one_worker_scenario());
        assert_eq!(sim.workers.len(), 1);
        assert_eq!(sim.workers[&WorkerId(0)].state, WorkerState::Joining);
        assert!(sim.trace().is_empty());
    }

    #[test]
    fn apply_inject_crash_marks_crashed_but_keeps_membership() {
        let mut sim = Simulator::new(one_worker_scenario());
        sim.membership.insert(WorkerId(0));
        sim.clock = Time(5000);
        sim.apply_inject(0);
        // A crash marks the worker dead but does NOT remove it from membership —
        // the heartbeat monitor evicts it later once the silence is detected.
        assert_eq!(sim.workers[&WorkerId(0)].state, WorkerState::Crashed);
        assert!(sim.membership.contains(WorkerId(0)));
        assert_eq!(
            sim.trace().events(),
            &[Event::WorkerCrashed { at: Time(5000), id: WorkerId(0) }]
        );
    }
}
```

- [ ] **Step 2: Wire the module**

Add to `crates/churn-core/src/lib.rs`:

```rust
pub mod sim;
pub use sim::Simulator;
```

- [ ] **Step 3: Run the test**

Run: `cd ~/churn && cargo test -p churn-core sim::`
Expected: PASS (2 tests).

- [ ] **Step 4: Commit**

```bash
cd ~/churn
git add crates/churn-core/src/sim.rs crates/churn-core/src/lib.rs
git commit -m "feat(core): add Simulator skeleton with scenario injects"
```

---

### Task 14: Round loop — inner steps, barrier, collective (baseline resolution)

This task adds the DiLoCo round machinery to `Simulator`: a joiner fetch completes → the worker activates and starts inner steps → after `H` inner steps it arrives at the barrier → when all participating members have arrived the round resolves via the policy → a modeled collective runs → the next round's inner steps begin. Heartbeats/eviction are Task 15.

**Files:**
- Modify: `crates/churn-core/src/sim.rs`

- [ ] **Step 1: Write the failing test**

Add these fields to the `Simulator` struct in `crates/churn-core/src/sim.rs` (place after `scenario: Scenario,`):

```rust
    // --- round state (Task 14) ---
    /// The outer-step round currently being computed.
    current_round: u64,
    /// Inner steps each worker has completed in `current_round`.
    inner_progress: BTreeMap<WorkerId, u32>,
    /// Workers that have reached the open barrier, in arrival order.
    arrived: Vec<WorkerId>,
    /// Time the current round's first inner step started (for stall accounting).
    round_started_at: Time,
    /// Time the barrier opened (first arrival), if it has.
    barrier_opened_at: Option<Time>,
```

Initialize them in `Simulator::new` (add to the struct literal before `sim.seed_workers();`):

```rust
            current_round: 0,
            inner_progress: BTreeMap::new(),
            arrived: Vec::new(),
            round_started_at: Time::ZERO,
            barrier_opened_at: None,
```

Now add the round logic and the public `run` method. Append these methods inside `impl Simulator` (before the closing `}` of the impl, after `schedule_injects`). The `policy` is passed into `run` so the engine and policy stay independently testable:

```rust
    /// Schedule the next inner step for a worker if it is participating and has
    /// inner steps left this round.
    fn schedule_inner_step(&mut self, id: WorkerId) {
        let Some(w) = self.workers.get(&id) else { return };
        if !w.is_participating() {
            return;
        }
        let done = *self.inner_progress.get(&id).unwrap_or(&0);
        if done >= self.scenario.inner_steps {
            return;
        }
        let mean = w.inner_step_mean;
        let jitter = w.inner_step_jitter;
        let dur = self.rng.duration(mean, jitter);
        self.metrics.compute_busy_time += dur;
        let at = self.clock.saturating_add(dur);
        self.queue
            .schedule(at, Op::InnerStepComplete { id, round: self.current_round });
    }

    /// Handle a finished state fetch: activate the worker, add to membership,
    /// and kick off its inner steps for the current round.
    fn on_join_fetch_complete(&mut self, id: WorkerId, policy: &mut dyn Policy) {
        let _ = policy; // baseline ignores joins; kept for symmetry with phase 2
        let Some(w) = self.workers.get_mut(&id) else { return };
        if !w.is_alive() {
            return;
        }
        w.activate();
        w.last_heartbeat = self.clock;
        self.membership.insert(id);
        self.emit(Event::WorkerJoined { at: self.clock, id });
        self.emit(Event::WorkerActivated { at: self.clock, id });
        self.inner_progress.entry(id).or_insert(0);
        if self.round_started_at == Time::ZERO {
            self.round_started_at = self.clock;
        }
        self.schedule_inner_step(id);
    }

    /// Handle a finished inner step: record progress; if this worker has finished
    /// all `H` inner steps it arrives at the barrier, else schedule the next step.
    fn on_inner_step_complete(&mut self, id: WorkerId, round: u64, policy: &mut dyn Policy) {
        if round != self.current_round {
            return; // stale event from a prior round
        }
        let Some(w) = self.workers.get(&id) else { return };
        if !w.is_participating() {
            return;
        }
        let step = {
            let p = self.inner_progress.entry(id).or_insert(0);
            *p += 1;
            *p
        };
        self.emit(Event::InnerStepDone { at: self.clock, id, round, step: step - 1 });
        if step < self.scenario.inner_steps {
            self.schedule_inner_step(id);
        } else {
            self.arrive_at_barrier(id, policy);
        }
    }

    /// Record a barrier arrival; open the barrier on first arrival; resolve once
    /// all current participants have arrived (baseline: full quorum).
    fn arrive_at_barrier(&mut self, id: WorkerId, policy: &mut dyn Policy) {
        if self.barrier_opened_at.is_none() {
            self.barrier_opened_at = Some(self.clock);
            let plan = policy.on_barrier_open(&self.membership, self.clock);
            let deadline = plan.deadline;
            self.emit(Event::BarrierOpened { at: self.clock, round: self.current_round, deadline });
            if let Some(d) = deadline {
                self.queue.schedule(d, Op::BarrierDeadline { round: self.current_round });
            }
        }
        self.arrived.push(id);
        self.emit(Event::MemberArrived { at: self.clock, id, round: self.current_round });
        let _ = policy.on_member_arrived(id, self.clock);
        // Baseline resolves when every current participant has arrived.
        let participants = self.membership.len();
        if self.arrived.len() >= participants && participants > 0 {
            self.resolve_round(policy);
        }
    }

    /// Resolve the outer step: attribute straggler stall, emit the resolution,
    /// and schedule the modeled collective.
    fn resolve_round(&mut self, policy: &mut dyn Policy) {
        let resolution =
            policy.on_deadline(&self.arrived.clone(), &self.membership);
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
        self.queue.schedule(at, Op::CollectiveComplete { round: self.current_round });
    }

    /// The collective finished: advance to the next round and restart inner steps.
    fn on_collective_complete(&mut self, round: u64) {
        if round != self.current_round {
            return;
        }
        self.metrics.outer_steps_completed += 1;
        self.metrics.wall_clock = self.clock;
        self.current_round += 1;
        self.arrived.clear();
        self.barrier_opened_at = None;
        self.round_started_at = self.clock;
        for id in &self.inner_progress.keys().copied().collect::<Vec<_>>() {
            self.inner_progress.insert(*id, 0);
        }
        let ids: Vec<WorkerId> = self.membership.ids().to_vec();
        for id in ids {
            self.schedule_inner_step(id);
        }
    }

    /// Run the simulation to the target outer step count or the horizon.
    pub fn run(&mut self, policy: &mut dyn Policy) {
        while let Some((time, op)) = self.queue.pop() {
            if time > self.scenario.horizon {
                self.clock = self.scenario.horizon;
                break;
            }
            self.clock = time;
            if self.metrics.outer_steps_completed >= self.scenario.target_outer_steps {
                break;
            }
            match op {
                Op::JoinFetchComplete { id } => self.on_join_fetch_complete(id, policy),
                Op::InnerStepComplete { id, round } => self.on_inner_step_complete(id, round, policy),
                Op::Inject { index } => self.apply_inject(index),
                Op::CollectiveComplete { round } => self.on_collective_complete(round),
                Op::BarrierDeadline { round } => self.on_barrier_deadline(round, policy),
                Op::HeartbeatTick { id } => self.on_heartbeat_tick(id, policy),
            }
        }
        self.metrics.wall_clock = self.clock;
    }

    /// Baseline has no soft deadline, so a deadline op should not normally fire;
    /// if a future policy schedules one, resolve with whoever has arrived.
    fn on_barrier_deadline(&mut self, round: u64, policy: &mut dyn Policy) {
        if round != self.current_round || self.barrier_opened_at.is_none() {
            return;
        }
        self.resolve_round(policy);
    }
```

Add temporary stubs so the match arms compile before Task 15 implements heartbeats. Append inside `impl Simulator`:

```rust
    /// Heartbeat handling is implemented in Task 15; stub keeps `run` total.
    fn on_heartbeat_tick(&mut self, _id: WorkerId, _policy: &mut dyn Policy) {}
```

Add this integration test to the `tests` module in `sim.rs`:

```rust
    fn two_worker_scenario() -> Scenario {
        Scenario {
            seed: 1,
            workers: vec![
                WorkerSpec { id: WorkerId(0), join_at: Time::ZERO, inner_step_mean: 1000, inner_step_jitter: 0 },
                WorkerSpec { id: WorkerId(1), join_at: Time::ZERO, inner_step_mean: 1000, inner_step_jitter: 0 },
            ],
            injects: vec![],
            inner_steps: 2,
            target_outer_steps: 1,
            horizon: Time(1_000_000),
            heartbeat_period: 100_000,
            heartbeat_miss_threshold: 3,
            base_latency: 100,
            bandwidth_bpus: 10,
            state_bytes: 100,
        }
    }

    #[test]
    fn two_workers_resolve_one_outer_step() {
        use crate::policy::BaselinePolicy;
        let mut sim = Simulator::new(two_worker_scenario());
        let mut policy = BaselinePolicy::new();
        sim.run(&mut policy);
        assert_eq!(sim.metrics().outer_steps_completed, 1);
        // The last event of round 0 must be its resolution with both members.
        let resolved = sim
            .trace()
            .events()
            .iter()
            .any(|e| matches!(e,
                Event::OuterStepResolved { round: 0, participants, .. }
                if participants.len() == 2));
        assert!(resolved, "expected round 0 to resolve with both workers");
    }
```

- [ ] **Step 2: Run the test to verify it fails first, then passes**

Run: `cd ~/churn && cargo test -p churn-core sim::tests::two_workers_resolve_one_outer_step -- --nocapture`
Expected: PASS after the code above is in place. If it fails to compile, the most likely cause is a missing struct field or a missing `use` — re-check Step 1.

- [ ] **Step 3: Run the whole crate to confirm nothing regressed**

Run: `cd ~/churn && cargo test -p churn-core`
Expected: all prior tests + the two `sim::` tests PASS.

- [ ] **Step 4: Commit**

```bash
cd ~/churn
git add crates/churn-core/src/sim.rs
git commit -m "feat(core): add DiLoCo round loop with baseline resolution"
```

---

### Task 15: Heartbeats + eviction

Replace the Task-14 heartbeat stub with real heartbeat scheduling and miss-based eviction. Alive workers tick every `heartbeat_period`; a worker whose last heartbeat is older than `period * miss_threshold` is reported to the policy, which (baseline) evicts it. Eviction unblocks a barrier that was waiting on the now-departed worker.

This task also corrects the `Crash` inject semantics from Task 13: a crash is a *silent* death — the worker keeps its membership slot until the heartbeat monitor detects the silence and evicts it (mirroring PRIME's dead-eviction). Only a graceful `Leave` removes a member immediately. Without this correction, a crashed worker would be removed before any heartbeat fired and could never be counted as an eviction.

**Files:**
- Modify: `crates/churn-core/src/sim.rs`

- [ ] **Step 0: Correct the `Crash` inject (committed in Task 13) to not remove membership**

In `apply_inject`, change the `Inject::Crash` arm so it no longer calls `self.membership.remove(id)` (leave `Inject::Leave` removing membership as-is):

```rust
            Inject::Crash { id, .. } => {
                // A crash is a *silent* death: the worker stops responding but stays
                // in membership until the heartbeat monitor detects the silence and
                // evicts it (mirrors PRIME). Graceful `Leave` is what removes a
                // member immediately.
                if let Some(w) = self.workers.get_mut(&id) {
                    w.crash();
                }
                self.emit(Event::WorkerCrashed { at: self.clock, id });
            }
```

Then update the Task-13 test that asserted membership removal. Replace it with:

```rust
    #[test]
    fn apply_inject_crash_marks_crashed_but_keeps_membership() {
        let mut sim = Simulator::new(one_worker_scenario());
        sim.membership.insert(WorkerId(0));
        sim.clock = Time(5000);
        sim.apply_inject(0);
        // A crash marks the worker dead but does NOT remove it from membership —
        // the heartbeat monitor evicts it later once the silence is detected.
        assert_eq!(sim.workers[&WorkerId(0)].state, WorkerState::Crashed);
        assert!(sim.membership.contains(WorkerId(0)));
        assert_eq!(
            sim.trace().events(),
            &[Event::WorkerCrashed { at: Time(5000), id: WorkerId(0) }]
        );
    }
```

- [ ] **Step 1: Write the failing test**

Replace the stub method

```rust
    /// Heartbeat handling is implemented in Task 15; stub keeps `run` total.
    fn on_heartbeat_tick(&mut self, _id: WorkerId, _policy: &mut dyn Policy) {}
```

with:

```rust
    /// Periodic heartbeat monitor tick for one worker. A living member refreshes
    /// its heartbeat and reschedules the next tick. A silent-but-still-present
    /// member is evicted once the silence crosses the miss window; until then the
    /// monitor keeps re-checking on each tick so detection is guaranteed. Workers
    /// no longer in membership (evicted or departed) stop being monitored.
    fn on_heartbeat_tick(&mut self, id: WorkerId, policy: &mut dyn Policy) {
        let period = self.scenario.heartbeat_period;
        let threshold = self.scenario.heartbeat_miss_threshold as u64;
        // Stop monitoring workers that have left membership (evicted or departed).
        if !self.membership.contains(id) {
            return;
        }
        let (alive, last_heartbeat) = match self.workers.get(&id) {
            Some(w) => (w.is_alive(), w.last_heartbeat),
            None => return,
        };
        if alive {
            if let Some(w) = self.workers.get_mut(&id) {
                w.last_heartbeat = self.clock;
            }
            self.queue
                .schedule(self.clock.saturating_add(period), Op::HeartbeatTick { id });
            return;
        }
        // Silent but still a member: evict once the silence crosses the miss
        // window, else keep checking on the next tick so detection is guaranteed.
        let silent_for = self.clock.0.saturating_sub(last_heartbeat.0);
        if silent_for >= period.saturating_mul(threshold) {
            self.emit(Event::HeartbeatMiss { at: self.clock, id });
            if let crate::policy::Action::Evict(victim) = policy.on_heartbeat_miss(id) {
                self.evict(victim, policy);
            }
        } else {
            self.queue
                .schedule(self.clock.saturating_add(period), Op::HeartbeatTick { id });
        }
    }

    /// Remove a worker from membership and record the eviction. If a barrier is
    /// open, removing a member may complete the quorum and resolve the round.
    fn evict(&mut self, id: WorkerId, policy: &mut dyn Policy) {
        if !self.membership.contains(id) {
            return;
        }
        self.membership.remove(id);
        self.metrics.evictions += 1;
        self.emit(Event::WorkerEvicted { at: self.clock, id });
        if self.barrier_opened_at.is_some() {
            let participants = self.membership.len();
            let arrived_live = self.arrived.iter().filter(|a| self.membership.contains(**a)).count();
            if arrived_live >= participants && participants > 0 {
                // Drop any arrivals that are no longer members, then resolve.
                self.arrived.retain(|a| self.membership.contains(*a));
                self.resolve_round(policy);
            }
        }
    }
```

Schedule the first heartbeat tick for each worker when it activates. In `on_join_fetch_complete`, after `w.last_heartbeat = self.clock;` add the tick scheduling — change the body so that after activation it schedules a heartbeat. Locate this block in `on_join_fetch_complete`:

```rust
        w.activate();
        w.last_heartbeat = self.clock;
        self.membership.insert(id);
```

and insert the heartbeat scheduling right after it:

```rust
        let hb_at = self.clock.saturating_add(self.scenario.heartbeat_period);
        self.queue.schedule(hb_at, Op::HeartbeatTick { id });
```

Add this test to the `tests` module in `sim.rs`:

```rust
    fn crash_scenario() -> Scenario {
        // Two workers; worker 1 crashes early. Heartbeat must evict it so the
        // round can resolve with the survivor.
        Scenario {
            seed: 1,
            workers: vec![
                WorkerSpec { id: WorkerId(0), join_at: Time::ZERO, inner_step_mean: 1000, inner_step_jitter: 0 },
                WorkerSpec { id: WorkerId(1), join_at: Time::ZERO, inner_step_mean: 1000, inner_step_jitter: 0 },
            ],
            injects: vec![Inject::Crash { id: WorkerId(1), at: Time(500) }],
            inner_steps: 2,
            target_outer_steps: 1,
            horizon: Time(1_000_000),
            heartbeat_period: 1000,
            heartbeat_miss_threshold: 2,
            base_latency: 100,
            bandwidth_bpus: 10,
            state_bytes: 100,
        }
    }

    #[test]
    fn crashed_worker_is_evicted_and_round_resolves() {
        use crate::policy::BaselinePolicy;
        let mut sim = Simulator::new(crash_scenario());
        let mut policy = BaselinePolicy::new();
        sim.run(&mut policy);
        assert_eq!(sim.metrics().evictions, 1);
        assert_eq!(sim.metrics().outer_steps_completed, 1);
        let evicted = sim
            .trace()
            .events()
            .iter()
            .any(|e| matches!(e, Event::WorkerEvicted { id, .. } if *id == WorkerId(1)));
        assert!(evicted, "worker 1 should have been evicted");
    }
```

- [ ] **Step 2: Run the new test**

Run: `cd ~/churn && cargo test -p churn-core sim::tests::crashed_worker_is_evicted_and_round_resolves`
Expected: PASS.

- [ ] **Step 3: Run the whole crate**

Run: `cd ~/churn && cargo test -p churn-core`
Expected: all tests PASS.

- [ ] **Step 4: Commit**

```bash
cd ~/churn
git add crates/churn-core/src/sim.rs
git commit -m "feat(core): add heartbeat ticks and eviction"
```

---

### Task 16: Determinism property test

The headline invariant: same seed + same scenario ⇒ identical trace. Proptest generates random-but-valid scenarios and asserts two independent runs produce byte-identical JSONL.

**Files:**
- Create: `crates/churn-core/tests/determinism.rs`

- [ ] **Step 1: Write the failing test**

Create `crates/churn-core/tests/determinism.rs`:

```rust
//! Determinism is an invariant, not a feature: two runs of the same seed +
//! scenario must produce byte-identical traces.

use churn_core::{BaselinePolicy, Scenario, Simulator};
use churn_core::scenario::{Inject, WorkerSpec};
use churn_core::ids::WorkerId;
use churn_core::time::Time;
use proptest::prelude::*;

fn run_to_jsonl(scenario: Scenario) -> String {
    let mut sim = Simulator::new(scenario);
    let mut policy = BaselinePolicy::new();
    sim.run(&mut policy);
    sim.trace().to_jsonl()
}

prop_compose! {
    fn arb_scenario()(
        seed in any::<u64>(),
        n in 1u32..6,
        mean in 500u64..3000,
        jitter in 0u64..500,
        inner_steps in 1u32..5,
        crash_at in prop::option::of(200u64..8000),
    ) -> Scenario {
        let workers = (0..n).map(|i| WorkerSpec {
            id: WorkerId(i),
            join_at: Time::ZERO,
            inner_step_mean: mean,
            inner_step_jitter: jitter,
        }).collect();
        let injects = match crash_at {
            Some(at) if n > 1 => vec![Inject::Crash { id: WorkerId(n - 1), at: Time(at) }],
            _ => vec![],
        };
        Scenario {
            seed,
            workers,
            injects,
            inner_steps,
            target_outer_steps: 3,
            horizon: Time(5_000_000),
            heartbeat_period: 1000,
            heartbeat_miss_threshold: 2,
            base_latency: 100,
            bandwidth_bpus: 10,
            state_bytes: 100,
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]
    #[test]
    fn same_seed_same_trace(scenario in arb_scenario()) {
        let a = run_to_jsonl(scenario.clone());
        let b = run_to_jsonl(scenario);
        prop_assert_eq!(a, b);
    }
}
```

This test references `churn_core::scenario`, `churn_core::ids`, and `churn_core::time` as public paths — they are already `pub mod` in `lib.rs`, so no library change is needed.

- [ ] **Step 2: Run the property test**

Run: `cd ~/churn && cargo test -p churn-core --test determinism`
Expected: PASS (200 generated cases, no shrink failures).

- [ ] **Step 3: Commit**

```bash
cd ~/churn
git add crates/churn-core/tests/determinism.rs
git commit -m "test(core): property-test the determinism invariant"
```

---

### Task 17: Golden traces — slow-node pathology + crash eviction

Two committed golden traces. The slow-node trace must show the baseline pathology: one slow worker drags the whole round (large straggler stall). The crash trace shows heartbeat eviction. These are the regression guardrail against nondeterminism and unintended drift.

**Files:**
- Create: `crates/churn-core/tests/golden.rs`
- Create: `crates/churn-core/tests/golden/slow_node.jsonl` (generated, then committed)
- Create: `crates/churn-core/tests/golden/crash_evict.jsonl` (generated, then committed)

- [ ] **Step 1: Write the golden-test harness (it will fail — files don't exist yet)**

Create `crates/churn-core/tests/golden.rs`:

```rust
//! Golden-trace assertions. Each scenario has a committed expected JSONL trace;
//! CI fails on any nondeterminism or unintended drift. To intentionally update a
//! golden after a reviewed behavior change, run with `UPDATE_GOLDEN=1`.

use churn_core::scenario::{Inject, WorkerSpec};
use churn_core::ids::WorkerId;
use churn_core::time::Time;
use churn_core::{BaselinePolicy, Scenario, Simulator};
use std::path::Path;

fn run_trace(scenario: Scenario) -> String {
    let mut sim = Simulator::new(scenario);
    let mut policy = BaselinePolicy::new();
    sim.run(&mut policy);
    sim.trace().to_jsonl()
}

fn assert_golden(name: &str, actual: String) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(name);
    if std::env::var("UPDATE_GOLDEN").is_ok() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, &actual).unwrap();
        return;
    }
    let expected = std::fs::read_to_string(&path)
        .unwrap_or_else(|_| panic!("missing golden {name}; regenerate with UPDATE_GOLDEN=1"));
    assert_eq!(actual, expected, "trace drift in {name}");
}

fn slow_node_scenario() -> Scenario {
    // Three workers; worker 2 is slowed 10x just before the first barrier, so the
    // baseline barrier waits on it: the "one slow node drags the round" pathology.
    Scenario {
        seed: 42,
        workers: vec![
            WorkerSpec { id: WorkerId(0), join_at: Time::ZERO, inner_step_mean: 1000, inner_step_jitter: 0 },
            WorkerSpec { id: WorkerId(1), join_at: Time::ZERO, inner_step_mean: 1000, inner_step_jitter: 0 },
            WorkerSpec { id: WorkerId(2), join_at: Time::ZERO, inner_step_mean: 1000, inner_step_jitter: 0 },
        ],
        injects: vec![Inject::Slow { id: WorkerId(2), at: Time(1), factor: 10 }],
        inner_steps: 2,
        target_outer_steps: 2,
        horizon: Time(5_000_000),
        heartbeat_period: 100_000,
        heartbeat_miss_threshold: 5,
        base_latency: 100,
        bandwidth_bpus: 10,
        state_bytes: 100,
    }
}

fn crash_evict_scenario() -> Scenario {
    Scenario {
        seed: 7,
        workers: vec![
            WorkerSpec { id: WorkerId(0), join_at: Time::ZERO, inner_step_mean: 1000, inner_step_jitter: 0 },
            WorkerSpec { id: WorkerId(1), join_at: Time::ZERO, inner_step_mean: 1000, inner_step_jitter: 0 },
        ],
        injects: vec![Inject::Crash { id: WorkerId(1), at: Time(500) }],
        inner_steps: 2,
        target_outer_steps: 1,
        horizon: Time(1_000_000),
        heartbeat_period: 1000,
        heartbeat_miss_threshold: 2,
        base_latency: 100,
        bandwidth_bpus: 10,
        state_bytes: 100,
    }
}

#[test]
fn golden_slow_node() {
    assert_golden("slow_node.jsonl", run_trace(slow_node_scenario()));
}

#[test]
fn golden_crash_evict() {
    assert_golden("crash_evict.jsonl", run_trace(crash_evict_scenario()));
}

#[test]
fn slow_node_pathology_shows_large_straggler_stall() {
    // Independent of the golden bytes: assert the baseline actually exhibits the
    // pathology, so a future refactor that "fixes" the golden can't hide it.
    let mut sim = Simulator::new(slow_node_scenario());
    let mut policy = BaselinePolicy::new();
    sim.run(&mut policy);
    // Slow worker takes ~10x; the barrier wait should dominate a non-slow round.
    assert!(
        sim.metrics().straggler_stall_time > 5_000,
        "expected large straggler stall, got {}",
        sim.metrics().straggler_stall_time
    );
}
```

- [ ] **Step 2: Confirm it fails (golden files absent)**

Run: `cd ~/churn && cargo test -p churn-core --test golden`
Expected: `golden_slow_node` and `golden_crash_evict` FAIL with "missing golden …"; `slow_node_pathology_shows_large_straggler_stall` PASSES.

- [ ] **Step 3: Generate the golden files, then inspect them before trusting them**

Run: `cd ~/churn && UPDATE_GOLDEN=1 cargo test -p churn-core --test golden`
Then read both files and sanity-check them against the spec's expected pathology:

Run: `cd ~/churn && wc -l crates/churn-core/tests/golden/slow_node.jsonl crates/churn-core/tests/golden/crash_evict.jsonl`
Expected: both files are non-empty. Open `slow_node.jsonl` and confirm: a `WorkerSlowed` event for `w2`, two `OuterStepResolved` events, and the gap between the first `MemberArrived` and the `OuterStepResolved` is large (the straggler wait). Open `crash_evict.jsonl` and confirm it contains a `WorkerCrashed` then a `WorkerEvicted` for `w1` and one `OuterStepResolved`.

- [ ] **Step 4: Re-run without the env var to confirm the goldens now match**

Run: `cd ~/churn && cargo test -p churn-core --test golden`
Expected: all 3 tests PASS.

- [ ] **Step 5: Commit the harness and the reviewed golden files**

```bash
cd ~/churn
git add crates/churn-core/tests/golden.rs crates/churn-core/tests/golden/slow_node.jsonl crates/churn-core/tests/golden/crash_evict.jsonl
git commit -m "test(core): add golden traces for slow-node pathology and crash eviction"
```

---

### Task 18: `run-scenario` CLI

Replace the placeholder bin with a real CLI: read a scenario JSON file from `argv[1]`, run it under `BaselinePolicy`, print the trace as JSONL to stdout and the metrics as JSON to stderr.

**Files:**
- Modify: `crates/churn-core/src/bin/run-scenario.rs`
- Create: `scenarios/slow_node.json`

- [ ] **Step 1: Write the CLI**

Replace the entire contents of `crates/churn-core/src/bin/run-scenario.rs`:

```rust
//! `run-scenario <scenario.json>` — run one scenario under the baseline policy,
//! print the event trace as JSONL on stdout and the metrics as JSON on stderr.

use churn_core::{BaselinePolicy, Scenario, Simulator};
use std::process::ExitCode;

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next() else {
        eprintln!("usage: run-scenario <scenario.json>");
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
    let mut sim = Simulator::new(scenario);
    let mut policy = BaselinePolicy::new();
    sim.run(&mut policy);
    print!("{}", sim.trace().to_jsonl());
    let metrics_json = serde_json::to_string_pretty(sim.metrics())
        .expect("metrics serialize");
    eprintln!("{metrics_json}");
    ExitCode::SUCCESS
}
```

- [ ] **Step 2: Create a sample scenario file**

Create `scenarios/slow_node.json`:

```json
{
  "seed": 42,
  "workers": [
    {"id": 0, "join_at": 0, "inner_step_mean": 1000, "inner_step_jitter": 0},
    {"id": 1, "join_at": 0, "inner_step_mean": 1000, "inner_step_jitter": 0},
    {"id": 2, "join_at": 0, "inner_step_mean": 1000, "inner_step_jitter": 0}
  ],
  "injects": [
    {"op": "Slow", "id": 2, "at": 1, "factor": 10}
  ],
  "inner_steps": 2,
  "target_outer_steps": 2,
  "horizon": 5000000,
  "heartbeat_period": 100000,
  "heartbeat_miss_threshold": 5,
  "base_latency": 100,
  "bandwidth_bpus": 10,
  "state_bytes": 100
}
```

- [ ] **Step 3: Run the CLI end-to-end**

Run: `cd ~/churn && cargo run -p churn-core --bin run-scenario -- scenarios/slow_node.json 1>/tmp/trace.jsonl`
Expected: exit 0; stderr prints a pretty metrics JSON with `"outer_steps_completed": 2` and a non-zero `"straggler_stall_time"`.

Run: `cd ~/churn && wc -l /tmp/trace.jsonl`
Expected: a non-empty trace (one JSON event per line).

- [ ] **Step 4: Verify determinism from the CLI (same input → identical stdout)**

Run: `cd ~/churn && cargo run -q -p churn-core --bin run-scenario -- scenarios/slow_node.json 2>/dev/null > /tmp/a.jsonl && cargo run -q -p churn-core --bin run-scenario -- scenarios/slow_node.json 2>/dev/null > /tmp/b.jsonl && diff /tmp/a.jsonl /tmp/b.jsonl && echo IDENTICAL`
Expected: prints `IDENTICAL` (no diff).

- [ ] **Step 5: Commit**

```bash
cd ~/churn
git add crates/churn-core/src/bin/run-scenario.rs scenarios/slow_node.json
git commit -m "feat(core): add run-scenario CLI and sample scenario"
```

---

### Task 19: Final verification + workspace lint

**Files:** none (verification only)

- [ ] **Step 1: Full test suite**

Run: `cd ~/churn && cargo test --workspace`
Expected: all unit tests, the determinism property test, and the golden tests PASS.

- [ ] **Step 2: Clippy clean**

Run: `cd ~/churn && cargo clippy --workspace --all-targets -- -D warnings`
Expected: no warnings. Fix any that appear (commonly: needless clones, `len() == 0` → `is_empty()`), re-run until clean.

- [ ] **Step 3: Format**

Run: `cd ~/churn && cargo fmt --all && git diff --stat`
Expected: formatting applied; review the diff is cosmetic only.

- [ ] **Step 4: Commit any lint/format fixes**

```bash
cd ~/churn
git add -A
git commit -m "chore(core): clippy + rustfmt pass"
```

---

## Self-Review

**Spec coverage check** (against `2026-06-04-churn-design.md`):

- Deterministic discrete-event sim, one clock, `(time, seq)` queue, `ChaCha8Rng` → Tasks 1, 2, 12, 13–15 ✓
- `Worker` lifecycle (Joining/Active/Slow/Crashed/Left) + heartbeat clock → Task 4, 15 ✓
- `Membership` + quorum → Task 5 ✓
- `Network` latency/bandwidth + partitions → Task 6 ✓
- `Round`: H inner steps → barrier → collective; joiner fetch then zero-pseudo-grad entry → Task 14 (joiner enters via `JoinFetchComplete`; zero-pseudo-gradient is a no-op in the tensor-free sim, per spec non-goal) ✓
- `Heartbeat` missed-threshold eviction mirroring PRIME → Task 15 ✓
- `Policy` trait (4 methods) + `BaselinePolicy` → Task 9 ✓
- Scenarios as data → Task 10 + Task 18 sample ✓
- `Metrics` (wall-clock, utilization, straggler vs joiner stall, evictions) → Task 11 ✓
- `Trace` typed events for golden + diffing → Tasks 7, 8 ✓
- Determinism property test → Task 16 ✓
- Golden traces incl. baseline slow-node pathology → Task 17 ✓
- CLI harness → Task 18 ✓

**Known partial-coverage notes (intentional, within this plan's scope):**
- `joiner_stall_time` metric field exists (Task 11) but is not yet populated by the engine — the Task 14 joiner path activates immediately on `JoinFetchComplete` without modeling mid-training fetch latency for late joiners. **Follow-up:** a small task to schedule `JoinFetchComplete` at `now + network.transfer_duration(state_bytes)` for `join_at > 0` workers and attribute the gap to `joiner_stall_time`. Left out here to keep the round loop reviewable; the field is wired so the follow-up is additive.
- Partitions (Task 6) are modeled and injectable but the baseline round loop does not yet special-case "a member is unreachable" beyond it failing to arrive → heartbeat eviction eventually resolves the round. This faithfully mirrors PRIME's dead-eviction behavior, which is the baseline's job.
- `WorkerState::Slow` vs `Active` is tracked but the engine treats both as participating with different `inner_step_mean`; that is the intended baseline behavior (no slow-node special handling — that's phase 2).

**Placeholder scan:** no `TODO`/`TBD`/"add error handling" steps; every code step shows complete code. The Task-14 heartbeat stub is explicitly a named temporary that Task 15 replaces, with both the stub and its replacement shown in full.

**Type consistency:** `Time`, `WorkerId`, `Event`, `Op`, `BarrierPlan`/`Action`/`RoundResolution`, `Scenario`/`WorkerSpec`/`Inject`, `Metrics`, `Trace` are defined once and referenced with identical signatures throughout. `Policy` is passed as `&mut dyn Policy` consistently into `run`, `on_*`, `resolve_round`, and `evict`.

---

## Deferred to follow-up plans (out of scope here)

1. **`churn-py` (PyO3 + maturin)** — expose `Simulator`, `Scenario`, policy registration, `run() -> (Metrics, Trace)`; `python/churn/` builders + plotting; maturin wheel smoke test.
2. **Phase 2 `StragglerPolicy`** — adaptive deadline (`median + k·MAD`), partial-participation quorum with sidelining, graduated slow-node eviction; A/B harness vs baseline on identical seeds. Note two engine seams left as documented no-ops in Phase 1, to be wired here: (a) the `Action` returned by `Policy::on_member_arrived` is currently dropped (`sim.rs`) — baseline returns `Action::None`; Phase 2 needs the engine to honor `Sideline`/`Evict` on arrival; (b) `BarrierPlan.quorum` is informational in Phase 1 — quorum is enforced by the policy in `on_deadline`; if Phase 2 wants instant-quorum early resolution (resolve as soon as `q` arrive, before the deadline) the engine's `arrive_at_barrier` must read `BarrierPlan.quorum` via `Membership::quorum_size`.
3. **Joiner-stall modeling + late-join state fetch latency** (the partial-coverage note above).
4. **Calibration constants** from small local PCCL runs (validation/fidelity strategy).
