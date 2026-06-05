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
