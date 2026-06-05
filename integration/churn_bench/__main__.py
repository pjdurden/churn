import argparse, json, sys
from .config import RunConfig
from .bench import run_ab
from .report import write_report

def main(argv=None):
    ap = argparse.ArgumentParser(prog="churn_bench")
    ap.add_argument("scenario")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    with open(a.scenario) as f:
        cfg = RunConfig.from_dict(json.load(f))
    out = run_ab(cfg)
    hj = write_report(out, a.out)
    print(json.dumps({"speedup": hj["speedup"]}, indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())
