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
