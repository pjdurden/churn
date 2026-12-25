//! Golden-trace assertions. Each scenario has a committed expected JSONL trace;
//! CI fails on any nondeterminism or unintended drift. To intentionally update a
//! golden after a reviewed behavior change, run with `UPDATE_GOLDEN=1`.

use churn_core::ids::WorkerId;
use churn_core::scenario::{Inject, WorkerSpec};
use churn_core::time::Time;
use churn_core::{BaselinePolicy, Scenario, Simulator, StragglerConfig, StragglerPolicy};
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
            WorkerSpec {
                id: WorkerId(0),
                join_at: Time::ZERO,
                inner_step_mean: 1000,
                inner_step_jitter: 0,
            },
            WorkerSpec {
                id: WorkerId(1),
                join_at: Time::ZERO,
                inner_step_mean: 1000,
                inner_step_jitter: 0,
            },
            WorkerSpec {
                id: WorkerId(2),
                join_at: Time::ZERO,
                inner_step_mean: 1000,
                inner_step_jitter: 0,
            },
        ],
        injects: vec![Inject::Slow {
            id: WorkerId(2),
            at: Time(1),
            factor: 10,
        }],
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
            WorkerSpec {
                id: WorkerId(0),
                join_at: Time::ZERO,
                inner_step_mean: 1000,
                inner_step_jitter: 0,
            },
            WorkerSpec {
                id: WorkerId(1),
                join_at: Time::ZERO,
                inner_step_mean: 1000,
                inner_step_jitter: 0,
            },
        ],
        injects: vec![Inject::Crash {
            id: WorkerId(1),
            at: Time(500),
        }],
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

fn run_straggler_trace(scenario: Scenario) -> String {
    let mut sim = Simulator::new(scenario);
    let mut policy = StragglerPolicy::new(StragglerConfig::default());
    sim.run(&mut policy);
    sim.trace().to_jsonl()
}

fn persistent_straggler_scenario() -> Scenario {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scenarios/persistent_straggler.json");
    Scenario::from_json(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn golden_straggler_persistent() {
    assert_golden(
        "straggler_persistent.jsonl",
        run_straggler_trace(persistent_straggler_scenario()),
    );
}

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
    assert_eq!(
        sim.metrics().joiner_stall_time,
        110,
        "one late joiner fetch = 110us"
    );
    let has_started = sim
        .trace()
        .events()
        .iter()
        .any(|e| matches!(e, churn_core::event::Event::JoinFetchStarted { id, .. } if *id == churn_core::ids::WorkerId(3)));
    assert!(has_started, "expected a JoinFetchStarted for w3");
}

#[test]
fn straggler_sidelines_then_evicts_without_unbounded_wait() {
    // Behavior assertion independent of the exact golden bytes.
    let mut sim = Simulator::new(persistent_straggler_scenario());
    let mut policy = StragglerPolicy::new(StragglerConfig::default());
    sim.run(&mut policy);
    let m = sim.metrics();
    assert!(m.sidelines >= 1, "expected at least one sideline");
    assert_eq!(
        m.evictions, 1,
        "expected the persistent straggler evicted once"
    );
    // Bounded stall: round 0 is a cold start (no deadline history yet) so it waits
    // for the from-start straggler: three workers idle ≈9000µs each, ≈27000µs, to
    // seed the estimate; every round after pays only a ~1µs deadline stall per
    // worker. The baseline pays ≈54000µs of worker-time EVERY round. (If you make the straggler emerge
    // after round 0 instead, this drops to a few µs — but the scenario here has it
    // slow from t=0, so accept the one cold-start round.)
    assert!(
        m.straggler_stall_time < 30_000,
        "expected bounded straggler stall, got {}",
        m.straggler_stall_time
    );
}
