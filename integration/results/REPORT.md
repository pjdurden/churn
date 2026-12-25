# Validation Report — real torch/gloo vs the churn simulator

## Real run (4 processes, gloo, one rank slowed +0.05s/inner-step)

| policy | wall-clock (s) | sidelines | evictions |
|--------|---------------:|----------:|----------:|
| baseline  | 3.66 | 0 | 0 |
| straggler | 2.78 | 4 | 1 |

Real direction: **straggler_faster** (speedup 1.32x).

## Calibrated simulator (constants fitted from the real run)

Constants: fast inner-step ≈ 4288 µs, slow factor ≈ 13x,
param bytes = 2704, gather ≈ 258409 µs.

| policy | sim wall-clock (µs) |
|--------|--------------------:|
| baseline  | 2201536 |
| straggler | 400579 |

Sim direction: **straggler_faster**.

## Verdict

Directions agree: **✅ YES** — the simulator's predicted straggler-policy
win reproduces on real `torch.distributed`/gloo code.

## Re-run and caveats (2026-12-25)

- The harness that produced this report was replaced later. It is still in history at `80c292f`.
  Re-run from there, eight A/B pairs on a heavily loaded 10-core Mac, straggler was faster in 7 of 8.
  Baseline first: 4.50x, 1.95x, 1.19x, 1.29x. Straggler first: 1.51x, 0.88x, 1.30x, 1.35x.
  Wall-clocks were 6 to 27 s against 3 to 4 s above, so these support the direction, not a magnitude.
  Three more pairs once the load had dropped, with wall-clocks of 7 to 10 s: 1.58x, 1.43x, 1.22x.
- The committed run starts the baseline first, so the baseline also pays the one-time torch start-up.
- The calibrated simulator predicts 5.5x where the real run gave 1.32x. The measured gather time
  (258409 µs) is not reproduced by the fit: `calibrate.py` rounds the implied bandwidth
  (2704 bytes / 258409 µs) and clamps it to 1 byte/µs, so the simulated collective takes about 3 ms.
  On the baseline run that gather time is mostly the wait for the slow rank, not transfer time.
