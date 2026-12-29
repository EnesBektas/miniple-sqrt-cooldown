# Evaluation analysis

Bootstrap: 10,000 resamples of the 128 validation sequences, percentile 95% intervals, RNG seed 20261215.

## 1. Correctness checks

| Run | Checkpoint SHA-256 | CE recomputed | CE reported (validation.json) | Difference | Mean of 128 sequences | Checks |
|---|---|---|---|---|---|---|
| `s1337-linear` | `753fffd687fc…` | 3.010069 | 3.010069 | +0.0e+00 | 3.010069 | ✓ |
| `s1337-1sqrt` | `e7fcad0ff991…` | 3.008589 | 3.008589 | +0.0e+00 | 3.008589 | ✓ |
| `s1338-linear` | `faf32b927d60…` | 3.006889 | 3.006889 | +0.0e+00 | 3.006889 | ✓ |
| `s1338-1sqrt` | `1b607aa699f6…` | 3.005424 | 3.005424 | +0.0e+00 | 3.005424 | ✓ |
| `sqrt-full` | `d32db529400c…` | 3.008515 | 3.008515 | +0.0e+00 | 3.008515 | ✓ |
| `s1337-square` | `733a5954141d…` | 3.013651 | 3.013651 | +0.0e+00 | 3.013651 | ✓ |
| `s1337-1square` | `e5dbc00fe99e…` | 3.016646 | 3.016646 | +0.0e+00 | 3.016646 | ✓ |
| `s1338-1square` | `641aadbb1395…` | 3.013466 | 3.013466 | +0.0e+00 | 3.013466 | ✓ |

## 2. Zero-shot benchmarks (full suites, no `--limit`)

Accuracy in %, ± one standard error as reported by the harness. Metrics as required by the protocol: HellaSwag acc_norm, PIQA acc, ARC-Easy acc, ARC-Challenge acc_norm.

| Model | HellaSwag (acc_norm) | PIQA (acc) | ARC-Easy (acc) | ARC-Challenge (acc_norm) | Mean of four |
|---|---|---|---|---|---|
| Instructors' baseline (3B) | 32.60 ± 0.47 | 64.85 ± 1.11 | 54.63 ± 1.02 | 26.37 ± 1.29 | 44.61 |
| `s1337-linear` | 32.92 ± 0.47 | 63.66 ± 1.12 | 53.28 ± 1.02 | 25.68 ± 1.28 | 43.89 |
| `s1337-1sqrt` | 32.84 ± 0.47 | 63.71 ± 1.12 | 53.79 ± 1.02 | 24.91 ± 1.26 | 43.81 |
| `s1338-linear` | 33.40 ± 0.47 | 64.42 ± 1.12 | 51.85 ± 1.03 | 24.83 ± 1.26 | 43.62 |
| `s1338-1sqrt` | 33.24 ± 0.47 | 64.47 ± 1.12 | 51.47 ± 1.03 | 25.00 ± 1.27 | 43.55 |
| `sqrt-full` | 32.82 ± 0.47 | 63.60 ± 1.12 | 53.96 ± 1.02 | 25.17 ± 1.27 | 43.89 |
| `s1337-square` | 32.77 ± 0.47 | 63.66 ± 1.12 | 53.41 ± 1.02 | 25.68 ± 1.28 | 43.88 |
| `s1337-1square` | 33.17 ± 0.47 | 62.95 ± 1.13 | 53.07 ± 1.02 | 26.45 ± 1.29 | 43.91 |
| `s1338-1square` | 33.21 ± 0.47 | 64.20 ± 1.12 | 51.85 ± 1.03 | 24.74 ± 1.26 | 43.50 |

Raw and normalized accuracy for every task:

| Model | HellaSwag acc / acc_norm | PIQA acc / acc_norm | ARC-Easy acc / acc_norm | ARC-Challenge acc / acc_norm |
|---|---|---|---|---|
| Instructors' baseline (3B) | 29.47 / 32.60 | 64.85 / 62.84 | 54.63 / 47.60 | 21.42 / 26.37 |
| `s1337-linear` | 29.39 / 32.92 | 63.66 / 63.44 | 53.28 / 46.76 | 22.87 / 25.68 |
| `s1337-1sqrt` | 29.39 / 32.84 | 63.71 / 63.49 | 53.79 / 46.80 | 22.70 / 24.91 |
| `s1338-linear` | 29.69 / 33.40 | 64.42 / 64.04 | 51.85 / 45.54 | 23.12 / 24.83 |
| `s1338-1sqrt` | 29.65 / 33.24 | 64.47 / 64.09 | 51.47 / 45.79 | 22.01 / 25.00 |
| `sqrt-full` | 29.34 / 32.82 | 63.60 / 63.33 | 53.96 / 46.68 | 22.35 / 25.17 |
| `s1337-square` | 29.23 / 32.77 | 63.66 / 63.55 | 53.41 / 46.89 | 22.27 / 25.68 |
| `s1337-1square` | 29.47 / 33.17 | 62.95 / 63.33 | 53.07 / 47.01 | 22.27 / 26.45 |
| `s1338-1square` | 29.74 / 33.21 | 64.20 / 64.36 | 51.85 / 45.45 | 22.87 / 24.74 |

Benchmark difference, 1-sqrt − linear, in percentage points. ± is the unpaired standard error, which is conservative because both models answer the same questions.

| Comparison | HellaSwag | PIQA | ARC-Easy | ARC-Challenge |
|---|---|---|---|---|
| seed 1337: 1-sqrt − linear (branches) | -0.08 ± 0.66 | +0.05 ± 1.59 | +0.51 ± 1.45 | -0.77 ± 1.80 |
| seed 1338: 1-sqrt − linear (branches) | -0.16 ± 0.67 | +0.05 ± 1.58 | -0.38 ± 1.45 | +0.17 ± 1.79 |
| seed 1337: sqrt-full − linear | -0.10 ± 0.66 | -0.05 ± 1.59 | +0.67 ± 1.45 | -0.51 ± 1.80 |
| seed 1337: square − linear (ablation) | -0.15 ± 0.66 | +0.00 ± 1.59 | +0.13 ± 1.45 | +0.00 ± 1.81 |
| seed 1337: 1-square − linear (ablation) | +0.25 ± 0.66 | -0.71 ± 1.59 | -0.21 ± 1.45 | +0.77 ± 1.81 |
| seed 1338: 1-square − linear (ablation) | -0.19 ± 0.67 | -0.22 ± 1.58 | +0.00 ± 1.45 | -0.09 ± 1.78 |

## 3. Validation CE: paired bootstrap over the 128 sequences

Every model is scored on the same 128 sequences, so the difference is computed per sequence and the sequences are resampled together (paired). The unpaired interval resamples each model independently and shows how much the difficulty of individual sequences would otherwise mask the effect.

| Model | Validation CE | 95% CI of the CE (sequence resampling) | SD across sequences |
|---|---|---|---|
| `s1337-linear` | 3.01007 | [2.94939, 3.07100] | 0.3536 |
| `s1337-1sqrt` | 3.00859 | [2.94778, 3.06946] | 0.3534 |
| `s1338-linear` | 3.00689 | [2.94606, 3.06781] | 0.3542 |
| `s1338-1sqrt` | 3.00542 | [2.94431, 3.06638] | 0.3542 |
| `sqrt-full` | 3.00852 | [2.94761, 3.06937] | 0.3535 |
| `s1337-square` | 3.01365 | [2.95262, 3.07445] | 0.3537 |
| `s1337-1square` | 3.01665 | [2.95587, 3.07757] | 0.3534 |
| `s1338-1square` | 3.01347 | [2.95260, 3.07416] | 0.3537 |

| Comparison | ΔCE | Paired 95% CI | Paired SE | Sequences improved | Unpaired 95% CI |
|---|---|---|---|---|---|
| seed 1337: 1-sqrt − linear (branches) | -0.00148 | [-0.00249, -0.00043] | 0.00052 | 83/128 | [-0.08821, +0.08372] |
| seed 1338: 1-sqrt − linear (branches) | -0.00146 | [-0.00240, -0.00053] | 0.00048 | 77/128 | [-0.08877, +0.08322] |
| seed 1337: sqrt-full − linear | -0.00155 | [-0.00255, -0.00053] | 0.00051 | 85/128 | [-0.08824, +0.08371] |
| seed 1337: square − linear (ablation) | +0.00358 | [+0.00217, +0.00494] | 0.00070 | 31/128 | [-0.08329, +0.08876] |
| seed 1337: 1-square − linear (ablation) | +0.00658 | [+0.00543, +0.00780] | 0.00060 | 7/128 | [-0.08028, +0.09173] |
| seed 1338: 1-square − linear (ablation) | +0.00658 | [+0.00554, +0.00765] | 0.00053 | 13/128 | [-0.08047, +0.09131] |
| mean over seeds: 1-sqrt − linear | -0.00147 | [-0.00231, -0.00064] | 0.00043 | 83/128 | — |
| mean over seeds: 1-square − linear | +0.00658 | [+0.00562, +0.00759] | 0.00050 | 6/128 | — |

These intervals describe uncertainty from the finite validation sample only. Uncertainty from training randomness is addressed by the two independent seeds.
