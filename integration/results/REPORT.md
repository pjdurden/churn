# Validation Report — real torch/gloo vs the churn simulator

## Real run (4 processes, gloo, one rank slowed +0.05s/inner-step)

| policy | wall-clock (s) | sidelines | evictions |
|--------|---------------:|----------:|----------:|
| baseline  | 4.03 | 0 | 0 |
| straggler | 2.94 | 4 | 1 |

Real direction: **straggler_faster** (speedup 1.37x).

## Calibrated simulator (constants fitted from the real run)

Constants: fast inner-step ≈ 40418 µs, slow factor ≈ 2x,
param bytes = 2704, gather ≈ 267082 µs.

| policy | sim wall-clock (µs) |
|--------|--------------------:|
| baseline  | 3216254 |
| straggler | 1801627 |

Sim direction: **straggler_faster**.

## Verdict

Directions agree: **✅ YES** — the simulator's predicted straggler-policy
win reproduces on real `torch.distributed`/gloo code.
