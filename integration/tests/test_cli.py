import os, subprocess, sys, pathlib

def test_smoke_scenario_runs(tmp_path):
    root = pathlib.Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": "."}
    out = subprocess.run([sys.executable, "-m", "churn_bench",
                          str(root / "scenarios" / "smoke.json"), "--out", str(tmp_path)],
                         cwd=root, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert (tmp_path / "headline.json").exists()
