import json, pathlib
from churn_bench.config import RunConfig, ModelConfig, BackendConfig
from churn_bench.bench import run_ab
from churn_bench.report import write_report

def test_writes_headline_json_and_plots(tmp_path):
    cfg = RunConfig(world_size=3, outer_steps=4, model=ModelConfig(kind="mlp"),
                    backend=BackendConfig(name="local_inproc"))
    out = run_ab(cfg)
    write_report(out, tmp_path)
    hj = json.loads((tmp_path / "headline.json").read_text())
    assert "speedup" in hj and "baseline" in hj and "straggler" in hj
    assert (tmp_path / "loss_vs_walltime.png").exists()
    assert (tmp_path / "speedup_bar.png").exists()
    assert (tmp_path / "REPORT.md").exists()
