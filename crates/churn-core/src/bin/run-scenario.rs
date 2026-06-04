//! `run-scenario [--compare] <scenario.json>`
//!
//! Default: run the scenario under `BaselinePolicy`, print the event trace as
//! JSONL on stdout and metrics JSON on stderr.
//!
//! `--compare`: run the scenario under BOTH `BaselinePolicy` and `StragglerPolicy`
//! and print a baseline-vs-straggler-vs-delta metrics summary on stderr (the
//! StragglerPolicy trace still goes to stdout).

use churn_core::{
    ab_compare, BaselinePolicy, Scenario, Simulator, StragglerConfig, StragglerPolicy,
};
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
