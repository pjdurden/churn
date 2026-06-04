//! Determinism is an invariant, not a feature: two runs of the same seed +
//! scenario must produce byte-identical traces.

use churn_core::ids::WorkerId;
use churn_core::scenario::{Inject, WorkerSpec};
use churn_core::time::Time;
use churn_core::{BaselinePolicy, Scenario, Simulator};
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
