import ast, pathlib
PKG = pathlib.Path(__file__).resolve().parents[1] / "churn_bench"

def _imports(path):
    tree = ast.parse(path.read_text())
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            out.add(n.module or "")
    return out

def test_policy_and_engine_are_backend_agnostic():
    for fname in ("policy.py", "engine.py"):
        imps = _imports(PKG / fname)
        assert not any("torch.distributed" in i for i in imps), f"{fname} imports torch.distributed"
        assert not any(i.startswith("churn_bench.backends") or i == "backends" or ".backends" in i for i in imps), \
            f"{fname} imports a concrete backend"
