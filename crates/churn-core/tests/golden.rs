//! Golden-trace assertions. Each scenario has a committed expected JSONL trace;
//! CI fails on any nondeterminism or unintended drift. To intentionally update a
//! golden after a reviewed behavior change, run with `UPDATE_GOLDEN=1`.

use churn_core::ids::WorkerId;
use churn_core::scenario::{Inject, WorkerSpec};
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
