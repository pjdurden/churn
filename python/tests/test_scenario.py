import json
from pathlib import Path

from churn.scenario import Scenario, WorkerSpec, Slow, Crash

REPO = Path(__file__).resolve().parents[2]


def test_scenario_to_dict_matches_expected_shape():
    sc = Scenario(
        seed=42, inner_steps=2, target_outer_steps=5, horizon=5_000_000,
        heartbeat_period=1000, heartbeat_miss_threshold=5,
        base_latency=100, bandwidth_bpus=10, state_bytes=100,
        workers=[WorkerSpec(id=0, join_at=0, inner_step_mean=1000, inner_step_jitter=0)],
        injects=[Slow(id=3, at=0, factor=10)],
    )
    d = sc.to_dict()
    assert d["seed"] == 42
    assert d["workers"][0] == {"id": 0, "join_at": 0, "inner_step_mean": 1000, "inner_step_jitter": 0}
    assert d["injects"][0] == {"op": "Slow", "id": 3, "at": 0, "factor": 10}
    # round-trips through JSON text
    assert Scenario.from_json(sc.to_json()).to_dict() == d


def test_inject_builders_emit_tagged_ops():
    assert Crash(id=1, at=5).to_dict() == {"op": "Crash", "id": 1, "at": 5}


def test_from_file_loads_committed_scenario():
    sc = Scenario.from_file(REPO / "scenarios" / "persistent_straggler.json")
    assert sc.seed == 42
    assert len(sc.workers) == 4
    # the committed scenario slows worker 3 by 10x
    assert sc.injects[0].to_dict() == {"op": "Slow", "id": 3, "at": 0, "factor": 10}
