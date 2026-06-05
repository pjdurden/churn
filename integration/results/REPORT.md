# Validation Report — real torch/gloo vs the churn simulator

## Real run (4 processes, gloo, one rank slowed +0.05s/inner-step)

| policy | wall-clock (s) | sidelines | evictions |
|--------|---------------:|----------:|----------:|
| baseline  | 3.99 | 0 | 0 |
| straggler | 2.66 | 5 | 1 |

Real direction: **straggler_faster** (speedup 1.50x).

## Calibrated simulator (constants fitted from the real run)

Constants: fast inner-step ≈ 19915 µs, slow factor ≈ 4x,
param bytes = 2704, gather ≈ 235621 µs.

| policy | sim wall-clock (µs) |
|--------|--------------------:|
| baseline  | 3149887 |
| straggler | 1058815 |

Sim direction: **straggler_faster**.

## Verdict

Directions agree: **✅ YES** — the simulator's predicted straggler-policy
win reproduces on real `torch.distributed`/gloo code.
