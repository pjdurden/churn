# Headline Run — Runbook (rented GPU)

This is the turnkey procedure to produce churn's **headline number** — *"N× faster to a target
validation loss under a straggler, convergence preserved"* — by training a real nanoGPT with DiLoCo
under both policies. It runs on a rented single-GPU node (CUDA is used automatically) and writes the
investor artifacts to `integration/results/headline/`.

## TL;DR

```bash
# on the rented box, in the repo root:
bash integration/run_headline.sh
```

That creates the venv, installs deps, runs the A/B, sanity-checks the output, and tells you what to
commit. Everything below is the detail / manual fallback.

## 1. Provision

- A single modern GPU (any recent NVIDIA card with ≥8 GB is plenty for the default ~10M-param config),
  Ubuntu, recent NVIDIA driver, Python 3.10+.
- Confirm the GPU is visible: `nvidia-smi`.

## 2. Get the code

```bash
git clone https://github.com/pjdurden/churn.git
cd churn
```

## 3. Run

```bash
bash integration/run_headline.sh
```

What it does:
1. Creates `integration/.venv`, installs `torch` (CUDA wheel) + `requirements.txt`.
2. Runs `python -m churn_bench scenarios/headline.json --out results/headline/`.
3. Prints the speedup and checks the result is sound (see §5).

Manual equivalent:

```bash
cd integration
python3 -m venv .venv && . .venv/bin/activate
pip install torch -r requirements.txt
PYTHONPATH=. python -m churn_bench scenarios/headline.json --out results/headline/
```

## 4. What gets produced

In `integration/results/headline/`:
- `headline.json` — machine-readable: `speedup`, each policy's wall-clock-to-target, final loss,
  reached?, sidelines/evictions, and the full `config`.
- `REPORT.md` — the one-line claim + table + plots.
- `loss_vs_walltime.png`, `speedup_bar.png` — the investor visuals.

## 5. Sanity gate (the wrapper checks these automatically)

A sound headline result has:
- `speedup > 1` — straggler policy reaches the target val loss faster than baseline.
- `baseline.reached == true` **and** `straggler.reached == true` — both converged (the claim is
  "same quality, faster", not "faster by giving up").
- `straggler.evictions >= 1` — the slow rank was actually sidelined and evicted.

If the result is weak, tune **`scenarios/headline.json`** (config only, no code) and re-run:
- baseline never reaches the target → raise `target_loss` (easier) or `outer_steps` (more budget).
- speedup ≤ 1 or no eviction → raise `slow_factor` (make the straggler slower; it's a proportional
  `factor × compute` slowdown, so this is hardware-independent).
- run too slow/expensive → lower `outer_steps`, or shrink the model (`n_layer`/`n_embd`).

The default scenario: 4 ranks (one persistently slow), 6-layer nanoGPT, target val loss 1.8.

## 6. Publish the number

```bash
git add integration/results/headline
git commit -m "results(bench): headline nanoGPT DiLoCo A/B on real GPU"
# then re-sign with your YubiKey and push (see ~/sign-push-benchmark.sh pattern)
```

The `speedup` in `headline.json` is the input to the investor site (sub-project #2).

## Notes

- The model and training batches run on CUDA; the pseudo-gradients exchanged over the gloo collective
  stay on CPU (gloo is a CPU backend), so a single GPU shared by all ranks is fine.
- First run downloads TinyShakespeare (~1 MB, SHA-256 verified) to `integration/.data/`.
- The run is an A/B: it trains the model **twice** (once per policy) on identical seed/data/injection.
