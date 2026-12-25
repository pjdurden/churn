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
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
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
    assert!(
        r.straggler.evictions >= 1,
        "expected the slow node to be evicted"
    );
    assert!(
        r.straggler.sidelines >= 1,
        "expected sidelines before eviction"
    );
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
    let rejoined_w3 = events.iter().any(|e| {
        matches!(e,
        Event::OuterStepResolved { participants, .. } if participants.contains(&WorkerId(3)))
    });

    assert!(
        sidelined_w3,
        "transient straggler should be sidelined at least once"
    );
    assert!(!evicted_w3, "transient straggler should NOT be evicted");
    assert!(
        rejoined_w3,
        "transient straggler should rejoin a later round"
    );
}

#[test]
fn headline_metrics_are_in_worker_time() {
    let r = ab_compare(
        &load("persistent_straggler.json"),
        StragglerConfig::default(),
    );
    assert_eq!(r.baseline.wall_clock.0, 92_050);
    assert_eq!(r.straggler.wall_clock.0, 20_053);

    // Baseline: 3 fast workers x 5 rounds x 2 steps x 1000, plus the slow worker's
    // 1000 (scheduled before the injection lands) + 9 x 10_000.
    assert_eq!(r.baseline.compute_busy_time, 30_000 + 91_000);
    // Three workers idle 9000 in round 0 and 18_000 in each of rounds 1 to 4.
    assert_eq!(r.baseline.straggler_stall_time, 3 * (9_000 + 4 * 18_000));

    // Straggler policy: the slow worker completes round 0 only.
    assert_eq!(r.straggler.compute_busy_time, 30_000 + 11_000);

    assert!((r.baseline.utilization() - 0.33).abs() < 0.005);
    assert!((r.straggler.utilization() - 0.60).abs() < 0.005);
}

/// Sizes the healthy cohort from the scenario so the tests below can vary it.
fn scenario(workers: u32, stragglers: u32, factor: u32, rounds: u64) -> Scenario {
    let mut v: serde_json::Value =
        serde_json::to_value(load("persistent_straggler.json")).expect("serializable");
    v["target_outer_steps"] = rounds.into();
    v["horizon"] = 1_000_000_000u64.into();
    v["workers"] = (0..workers)
        .map(|id| {
            serde_json::json!({"id": id, "join_at": 0, "inner_step_mean": 1000, "inner_step_jitter": 0})
        })
        .collect();
    v["injects"] = (workers - stragglers..workers)
        .map(|id| serde_json::json!({"op": "Slow", "id": id, "at": 0, "factor": factor}))
        .collect();
    Scenario::from_json(&v.to_string()).expect("valid scenario")
}

#[test]
fn speedup_depends_on_run_length_and_slow_factor() {
    let speedup = |s: Scenario| ab_compare(&s, StragglerConfig::default()).wall_clock_speedup();
    assert!((speedup(scenario(4, 1, 10, 5)) - 4.59).abs() < 0.01);
    assert!((speedup(scenario(4, 1, 10, 200)) - 8.94).abs() < 0.01);
    assert!((speedup(scenario(4, 1, 2, 5)) - 1.66).abs() < 0.01);
}

#[test]
fn no_gain_when_stragglers_exceed_the_quorum_slack() {
    // Default quorum 0.75: ceil(0.75 * n) must arrive, so more than a quarter of the
    // swarm being slow (or any straggler with n <= 3) leaves the policy waiting.
    for (n, k) in [(3, 1), (4, 2), (8, 3)] {
        let r = ab_compare(&scenario(n, k, 10, 20), StragglerConfig::default());
        assert_eq!(r.straggler.wall_clock, r.baseline.wall_clock, "{k} of {n}");
        assert_eq!(r.straggler.evictions, 0, "{k} of {n}");
    }
}
