//! Thin PyO3 bindings for `churn-core` — exposed as the `churn._native` module.
//! Everything crosses the boundary as JSON strings; no Python runs inside the
//! simulation loop, so the engine's determinism and speed are unchanged.

// PyO3 0.22's `#[pyfunction]` expansion trips clippy::useless_conversion on the
// `PyResult` return types (a known macro/clippy false positive); allow it here.
#![allow(clippy::useless_conversion)]

use churn_core::{
    ab_compare as core_ab_compare, BaselinePolicy, Scenario, Simulator, StragglerConfig,
    StragglerPolicy,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::Deserialize;

/// Which policy to run, deserialized from `policy_json`.
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum PolicySpec {
    Baseline,
    Straggler { config: StragglerConfig },
}

fn parse_scenario(s: &str) -> PyResult<Scenario> {
    Scenario::from_json(s).map_err(|e| PyValueError::new_err(format!("invalid scenario JSON: {e}")))
}

/// Run `scenario_json` under the policy described by `policy_json`.
/// Returns `(metrics_json, trace_jsonl)`.
#[pyfunction]
fn run(py: Python<'_>, scenario_json: &str, policy_json: &str) -> PyResult<(String, String)> {
    let scenario = parse_scenario(scenario_json)?;
    let spec: PolicySpec = serde_json::from_str(policy_json)
        .map_err(|e| PyValueError::new_err(format!("invalid policy JSON: {e}")))?;
    // The simulator is pure Rust and never calls back into Python, so release the
    // GIL for the duration of the run to avoid blocking other Python threads.
    let (metrics, trace) = py.allow_threads(move || {
        let mut sim = Simulator::new(scenario);
        match spec {
            PolicySpec::Baseline => {
                let mut p = BaselinePolicy::new();
                sim.run(&mut p);
            }
            PolicySpec::Straggler { config } => {
                let mut p = StragglerPolicy::new(config);
                sim.run(&mut p);
            }
        }
        (serde_json::to_string(sim.metrics()), sim.trace().to_jsonl())
    });
    let metrics =
        metrics.map_err(|e| PyValueError::new_err(format!("metrics serialize failed: {e}")))?;
    Ok((metrics, trace))
}

/// A/B the same scenario under baseline and straggler policies.
/// Returns a JSON object `{"baseline": <Metrics>, "straggler": <Metrics>}`.
#[pyfunction]
fn ab_compare(py: Python<'_>, scenario_json: &str, config_json: &str) -> PyResult<String> {
    let scenario = parse_scenario(scenario_json)?;
    let config: StragglerConfig = serde_json::from_str(config_json)
        .map_err(|e| PyValueError::new_err(format!("invalid config JSON: {e}")))?;
    // Pure-Rust A/B (two simulations) — release the GIL while it runs.
    Ok(py.allow_threads(move || {
        let r = core_ab_compare(&scenario, config);
        serde_json::json!({ "baseline": r.baseline, "straggler": r.straggler }).to_string()
    }))
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run, m)?)?;
    m.add_function(wrap_pyfunction!(ab_compare, m)?)?;
    Ok(())
}
