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
