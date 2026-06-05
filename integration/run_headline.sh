#!/usr/bin/env bash
# Run the churn HEADLINE benchmark (nanoGPT DiLoCo, BaselinePolicy vs StragglerPolicy
# under an injected straggler) on this machine and write the investor artifacts to
# integration/results/headline/.
#
# Intended for a rented single-GPU node. The nanoGPT model uses CUDA automatically when
# available; it also runs on CPU (much slower). Run from anywhere:
#     bash integration/run_headline.sh
#
# Re-runnable. Tune scenarios/headline.json (target_loss / outer_steps / slow_factor) and
# re-run if the result is weak.
set -euo pipefail

cd "$(dirname "$0")"            # -> the integration/ directory
OUT="results/headline"
PY="${PYTHON:-python3}"
VENV=".venv"

echo ">> Python: $($PY --version 2>&1)"
if command -v nvidia-smi >/dev/null 2>&1; then
  echo ">> GPU detected:"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
else
  echo ">> WARNING: no nvidia-smi found — this will run on CPU (hours, not minutes)."
fi

# --- venv + dependencies ---------------------------------------------------
if [ ! -d "$VENV" ]; then
  echo ">> Creating venv at integration/$VENV"
  "$PY" -m venv "$VENV"
fi
# shellcheck disable=SC1091
. "$VENV/bin/activate"
pip install -q --upgrade pip
# On a Linux GPU box the default PyPI torch wheel is the CUDA build.
pip install -q torch
pip install -q -r requirements.txt

# --- run -------------------------------------------------------------------
echo ">> Running headline scenario (nanoGPT, baseline vs straggler) -> $OUT/"
PYTHONPATH=. python -m churn_bench scenarios/headline.json --out "$OUT"

# --- sanity check ----------------------------------------------------------
echo ">> Sanity-checking $OUT/headline.json ..."
PYTHONPATH=. python - "$OUT/headline.json" <<'PYEOF'
import json, sys
h = json.load(open(sys.argv[1]))
sp = h["speedup"]; b = h["baseline"]; s = h["straggler"]
print(f"   speedup={sp}  baseline_reached={b['reached']}  straggler_reached={s['reached']}"
      f"  evictions={s['evictions']}  sidelines={s.get('sidelines')}")
ok = (sp > 1.0) and b["reached"] and s["reached"] and s["evictions"] >= 1
if not ok:
    print("   !! WEAK/INCOMPLETE result. Tune scenarios/headline.json and re-run:")
    print("      - baseline didn't reach target  -> raise target_loss or outer_steps")
    print("      - speedup <= 1 / no eviction     -> raise slow_factor")
    sys.exit(2)
print("   OK: straggler faster, both converged, slow rank evicted.")
PYEOF

echo
echo ">> Done. Artifacts in integration/$OUT/ (headline.json, REPORT.md, *.png)."
echo ">> To publish the number, commit them:"
echo "     git add integration/$OUT"
echo "     git commit -m 'results(bench): headline nanoGPT DiLoCo A/B on real GPU'"
echo "   (then re-sign with your YubiKey and push)"
