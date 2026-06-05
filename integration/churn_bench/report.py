from __future__ import annotations
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def _headline(out):
    return {
        "speedup": round(out["speedup"], 3),
        "baseline": {"wall_clock": out["baseline"].get("wall_to_target", out["baseline"]["wall_clock"]),
                     "total_wall_clock": out["baseline"]["wall_clock"],
                     "final_loss": out["baseline"]["curve"][-1][2] if out["baseline"]["curve"] else None,
                     "reached": out["baseline_reached"], "evictions": out["baseline"].get("evictions", 0)},
        "straggler": {"wall_clock": out["straggler"].get("wall_to_target", out["straggler"]["wall_clock"]),
                      "total_wall_clock": out["straggler"]["wall_clock"],
                      "final_loss": out["straggler"]["curve"][-1][2] if out["straggler"]["curve"] else None,
                      "reached": out["straggler_reached"], "evictions": out["straggler"].get("evictions", 0),
                      "sidelines": out["straggler"].get("sidelines", 0)},
        "config": out["config"],
    }

def write_report(out, outdir):
    outdir = pathlib.Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    hj = _headline(out)
    (outdir / "headline.json").write_text(json.dumps(hj, indent=2))

    plt.figure()
    for name in ("baseline", "straggler"):
        c = out[name]["curve"]
        if c:
            plt.plot([w for w, _, _ in c], [l for _, _, l in c], label=name, marker="o")
    plt.xlabel("wall-clock (s)"); plt.ylabel("val loss"); plt.legend()
    plt.title(f"DiLoCo under a straggler - {hj['speedup']}x faster to target")
    plt.savefig(outdir / "loss_vs_walltime.png", dpi=120); plt.close()

    plt.figure()
    plt.bar(["baseline", "straggler"],
            [hj["baseline"]["wall_clock"], hj["straggler"]["wall_clock"]])
    plt.ylabel("wall-clock to target (s)"); plt.title("Baseline vs StragglerPolicy")
    plt.savefig(outdir / "speedup_bar.png", dpi=120); plt.close()

    md = [f"# Benchmark result", "",
          f"**{hj['speedup']}x faster** to target val-loss under a straggler "
          f"(StragglerPolicy vs Baseline).", "",
          "| policy | wall-clock (s) | final val loss | reached target | sidelines | evictions |",
          "|---|---|---|---|---|---|",
          f"| baseline | {hj['baseline']['wall_clock']:.3f} | {hj['baseline']['final_loss']} | "
          f"{hj['baseline']['reached']} | - | {hj['baseline']['evictions']} |",
          f"| straggler | {hj['straggler']['wall_clock']:.3f} | {hj['straggler']['final_loss']} | "
          f"{hj['straggler']['reached']} | {hj['straggler']['sidelines']} | {hj['straggler']['evictions']} |",
          "", "![loss](loss_vs_walltime.png)", "", "![speedup](speedup_bar.png)"]
    (outdir / "REPORT.md").write_text("\n".join(md))
    return hj
