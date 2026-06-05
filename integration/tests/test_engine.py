from churn_bench.config import RunConfig, ModelConfig, BackendConfig
from churn_bench.backends.local_inproc import LocalInProc
from churn_bench.engine import make_entry

def _run(policy_name):
    cfg = RunConfig(world_size=3, outer_steps=4,
                    model=ModelConfig(kind="mlp"),
                    backend=BackendConfig(name="local_inproc"))
    return LocalInProc(world_size=cfg.world_size).launch(make_entry(cfg, policy_name), cfg)

def test_baseline_runs_and_records_curve():
    res = _run("baseline")
    assert res["policy"] == "baseline"
    assert len(res["curve"]) == 4              # one (wall, step, loss) per outer step
    assert res["curve"][0][1] == 0

def test_straggler_runs_and_records_curve():
    res = _run("straggler")
    assert res["policy"] == "straggler"
    assert len(res["curve"]) >= 1
