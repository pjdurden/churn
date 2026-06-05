from pathlib import Path

import churn

REPO = Path(__file__).resolve().parents[2]
SCENARIO = REPO / "scenarios" / "persistent_straggler.json"


def test_scenario_from_file_round_trips():
    sc = churn.Scenario.from_file(SCENARIO)
    assert churn.Scenario.from_json(sc.to_json()).to_dict() == sc.to_dict()


def test_baseline_run_completes_five_outer_steps():
    sc = churn.Scenario.from_file(SCENARIO)
    res = churn.run(sc, churn.Baseline())
    assert res.metrics.outer_steps_completed == 5
    assert len(res.trace) > 0


def test_compare_shows_straggler_win():
    sc = churn.Scenario.from_file(SCENARIO)
    ab = churn.compare(sc, churn.StragglerConfig())
    assert ab.wall_clock_speedup > 1.0
    assert ab.straggler.utilization() > ab.baseline.utilization()


def test_run_is_deterministic_across_the_boundary():
    sc = churn.Scenario.from_file(SCENARIO)
    a = churn.run(sc, churn.Straggler())
    b = churn.run(sc, churn.Straggler())
    assert [(e.kind, e.data) for e in a.trace] == [(e.kind, e.data) for e in b.trace]


def test_straggler_sidelines_then_evicts():
    sc = churn.Scenario.from_file(SCENARIO)
    res = churn.run(sc, churn.Straggler())
    sidelined = [e for e in res.trace if e.kind == "WorkerSidelined"]
    evicted = [e for e in res.trace if e.kind == "WorkerEvicted"]
    assert len(sidelined) >= 1
    assert len(evicted) == 1
    assert res.metrics.sidelines >= 1
