# MiniPLE Challenge — Run Ledger (Track A)

In this repository each run is in `runs/<Directory>/`; the *Local folder* paths below refer to our original local folder layout.

## Common setup

- **Code:** `spindro/miniple-challenge` at commit `99aa2da1d91f`, plus the patches listed per run. All new options default to the starter-code behaviour, so an unpatched run and a patched run with default options are the same model.
- **Budget (identical for every run):** 2,999,910,400 training tokens = 18,310 optimizer steps × 163,840 tokens/step. Stable phase ends at step 12,817; the cooldown takes the remaining 5,493 steps.
- **Metric:** full-vocabulary cross-entropy on the frozen `val_l2.bin` (128 × 2048 = 262,144 tokens), computed with `scripts/evaluate_loss.py` on the final checkpoint.
- **Validation set SHA-256:** `cd9b0e5cbf20e459…`; **tokenizer SHA-256:** `78025606dd6a505c…` (identical for all runs).
- **Instructors' reference CE:** 3.0082439556717873.
- **Peak GPU memory** (`torch.cuda.max_memory_allocated`, from `train.log`): 19.24–19.26 GiB of the 24 GiB on the RTX 3090, for every run.
- **Hardware:** RTX 3090 (300 W cap), RTX 3090 (350 W cap), rented on Vast.ai. Total training time in this ledger: 106.4 GPU-hours.
- **Unit tests:** 13 of 14 runs are covered by the unit tests of their patches; all tests passed. Branches did not re-run the tests: they use byte-identical patches to their source run, whose test logs are shown. The unpatched reference run has no tests to run.
- **Run IDs:** `sN-…` = seed N; branches continue from the stage-1 checkpoint (step 12,817) of the run named in *Start* and change only the cooldown. *Directory* is the original run directory name, which is also stored inside the checkpoint and logs.

## All runs

| ID | Directory | Experiment | Change vs default | Seed | Start | Val CE | Wall time | Throughput | GPU |
|---|---|---|---|---|---|---|---|---|---|
| `ref-repro` | `referans_tekrar` | Reference reproduction | none (default config) | 1337 | from scratch | 3.01133 | 12.57 h | 70.2k tok/s | RTX 3090 (300 W cap) |
| `sqrt-full` | `aday_sqrt` | Cooldown shape | cooldown 1-sqrt | 1337 | from scratch | 3.00852 | 10.54 h | 83.8k tok/s | RTX 3090 (350 W cap) |
| `s1337-linear` | `kontrol_linear` | Cooldown shape | none (default config) | 1337 | branch of `sqrt-full` @ step 12,817 | 3.01007 | 3.41 h (cooldown only) | 73.8k tok/s | RTX 3090 (350 W cap) |
| `s1337-1sqrt` | `aday_sqrt_dal` | Cooldown shape | cooldown 1-sqrt | 1337 | branch of `sqrt-full` @ step 12,817 | 3.00859 | 3.41 h (cooldown only) | 73.9k tok/s | RTX 3090 (350 W cap) |
| `s1337-square` | `ablation_square` | Cooldown shape | cooldown square | 1337 | branch of `sqrt-full` @ step 12,817 | 3.01365 | 3.41 h (cooldown only) | 73.9k tok/s | RTX 3090 (350 W cap) |
| `s1337-1square` | `ablation_1square` | Cooldown shape | cooldown 1-square | 1337 | branch of `sqrt-full` @ step 12,817 | 3.01665 | 3.41 h (cooldown only) | 73.9k tok/s | RTX 3090 (350 W cap) |
| `s1338-linear` | `tohum1338_256` | Cooldown shape / Local window | seed 1338 | 1338 | from scratch | 3.00689 | 10.43 h | 83.8k tok/s | RTX 3090 (350 W cap) |
| `s1338-1sqrt` | `tohum1338_sqrt_dal` | Cooldown shape | cooldown 1-sqrt, seed 1338 | 1338 | branch of `s1338-linear` @ step 12,817 | 3.00542 | 3.41 h (cooldown only) | 73.8k tok/s | RTX 3090 (350 W cap) |
| `s1338-1square` | `tohum1338_1square_dal` | Cooldown shape | cooldown 1-square, seed 1338 | 1338 | branch of `s1338-linear` @ step 12,817 | 3.01347 | 3.41 h (cooldown only) | 73.8k tok/s | RTX 3090 (350 W cap) |
| `ffn-swiglu` | `swiglu_aday` | FFN activation | FFN swiglu (d_ff 2048) | 1337 | from scratch | 3.01309 | 10.41 h | 84.6k tok/s | RTX 3090 (350 W cap) |
| `ffn-silu` | `silu_ablation` | FFN activation | FFN silu (d_ff 3072) | 1337 | from scratch | 3.02269 | 10.32 h | 85.5k tok/s | RTX 3090 (350 W cap) |
| `win128-s1337` | `pencere_128` | Local window | window 128 | 1337 | from scratch | 3.01024 | 10.33 h | 85.2k tok/s | RTX 3090 (350 W cap) |
| `win512-s1337` | `pencere_512` | Local window | window 512 | 1337 | from scratch | 3.00567 | 10.70 h | 81.8k tok/s | RTX 3090 (350 W cap) |
| `win512-s1338` | `tohum1338_512` | Local window | window 512, seed 1338 | 1338 | from scratch | 3.00794 | 10.67 h | 81.7k tok/s | RTX 3090 (350 W cap) |

Throughput is the median logged training throughput. For branches it covers only the cooldown, which uses the full softmax and is therefore slower than the stable phase (sampled softmax).

## Parameter inventory

Trainable parameters per run (from `train.log`): 146,496,016 — identical for every run, including SwiGLU (d_ff 2048) and SiLU.

## Results by experiment

ΔCE = CE − CE of the control in the same table. Negative is better.

### 1. Reference reproduction

| Run | Val CE | ΔCE vs instructors |
|---|---|---|
| Instructors' baseline | 3.00824 | — |
| `ref-repro` (unmodified starter code, our hardware) | 3.01133 | +0.00308 |

### 2. Cooldown shape (main hypothesis)

Paired design: within each seed, every branch resumes from the **same** stage-1 checkpoint (step 12,817) and only the LR multiplier during the cooldown changes (x = fraction of the cooldown elapsed). The stable phase does not depend on the cooldown shape.

| Shape | LR multiplier | Role | CE (seed 1337) | ΔCE (seed 1337) | CE (seed 1338) | ΔCE (seed 1338) | Mean ΔCE |
|---|---|---|---|---|---|---|---|
| linear | 1 − x | control | 3.01007 | 0 (control) | 3.00689 | 0 (control) | — |
| 1-sqrt | 1 − √x | proposed | 3.00859 | -0.00148 | 3.00542 | -0.00146 | -0.00147 |
| square | (1 − x)² | ablation | 3.01365 | +0.00358 | — | — | — |
| 1-square | 1 − x² | ablation | 3.01665 | +0.00658 | 3.01347 | +0.00658 | +0.00658 |

`sqrt-full` (1 − √x trained from scratch without branching, seed 1337): CE 3.00852, ΔCE vs seed-1337 linear -0.00155. It differs from the branch `s1337-1sqrt` by -0.00007 (resuming from a checkpoint versus running straight through).

Replication across seeds:

- Changing the seed from 1337 to 1338 moves the absolute CE of the linear control by -0.00318.
- 1-sqrt: ΔCE -0.00148 (seed 1337) and -0.00146 (seed 1338); the two seeds differ by 0.00001.
- 1-square: ΔCE +0.00658 (seed 1337) and +0.00658 (seed 1338); the two seeds differ by 0.00000.

### 3. FFN activation (seed 1337)

| FFN | Run | Val CE | ΔCE vs ReLU² |
|---|---|---|---|
| ReLU² (default, d_ff 3072) | `s1337-linear` | 3.01007 | 0 (control) |
| SwiGLU (d_ff 2048, parameter-matched) | `ffn-swiglu` | 3.01309 | +0.00302 |
| SiLU without gate (d_ff 3072, ablation) | `ffn-silu` | 3.02269 | +0.01262 |

The ReLU² control is `s1337-linear`: same seed, same budget and linear cooldown. All three FFNs have the same parameter count.

### 4. Local attention window

| Seed | Window | Run | Val CE | ΔCE vs window 256 |
|---|---|---|---|---|
| 1337 | 128 | `win128-s1337` | 3.01024 | +0.00017 |
| 1337 | 256 | `s1337-linear` | 3.01007 | 0 (control) |
| 1337 | 512 | `win512-s1337` | 3.00567 | -0.00439 |
| 1338 | 256 | `s1338-linear` | 3.00689 | 0 (control) |
| 1338 | 512 | `win512-s1338` | 3.00794 | +0.00105 |

Window 512 vs 256: -0.00439 (seed 1337) and +0.00105 (seed 1338): the sign flips between seeds, so the effect did not replicate.

### 5. Benchmarks and bootstrap (from `eval_results/ANALYSIS.md`)

| Model | HellaSwag acc_norm | PIQA acc | ARC-Easy acc | ARC-Challenge acc_norm |
|---|---|---|---|---|
| Instructors' baseline (3B) | 32.60 ± 0.47 | 64.85 ± 1.11 | 54.63 ± 1.02 | 26.37 ± 1.29 |
| `s1337-linear` | 32.92 ± 0.47 | 63.66 ± 1.12 | 53.28 ± 1.02 | 25.68 ± 1.28 |
| `s1337-1sqrt` | 32.84 ± 0.47 | 63.71 ± 1.12 | 53.79 ± 1.02 | 24.91 ± 1.26 |
| `s1338-linear` | 33.40 ± 0.47 | 64.42 ± 1.12 | 51.85 ± 1.03 | 24.83 ± 1.26 |
| `s1338-1sqrt` | 33.24 ± 0.47 | 64.47 ± 1.12 | 51.47 ± 1.03 | 25.00 ± 1.27 |
| `sqrt-full` | 32.82 ± 0.47 | 63.60 ± 1.12 | 53.96 ± 1.02 | 25.17 ± 1.27 |
| `s1337-square` | 32.77 ± 0.47 | 63.66 ± 1.12 | 53.41 ± 1.02 | 25.68 ± 1.28 |
| `s1337-1square` | 33.17 ± 0.47 | 62.95 ± 1.13 | 53.07 ± 1.02 | 26.45 ± 1.29 |
| `s1338-1square` | 33.21 ± 0.47 | 64.20 ± 1.12 | 51.85 ± 1.03 | 24.74 ± 1.26 |

| Paired comparison (128 validation sequences) | ΔCE | 95% CI | Sequences improved |
|---|---|---|---|
| seed 1337: 1-sqrt − linear (branches) | -0.00148 | [-0.00249, -0.00043] | 83/128 |
| seed 1338: 1-sqrt − linear (branches) | -0.00146 | [-0.00240, -0.00053] | 77/128 |
| seed 1337: sqrt-full − linear | -0.00155 | [-0.00255, -0.00053] | 85/128 |
| seed 1337: square − linear (ablation) | +0.00358 | [+0.00217, +0.00494] | 31/128 |
| seed 1337: 1-square − linear (ablation) | +0.00658 | [+0.00543, +0.00780] | 7/128 |
| seed 1338: 1-square − linear (ablation) | +0.00658 | [+0.00554, +0.00765] | 13/128 |
| mean over seeds: 1-sqrt − linear | -0.00147 | [-0.00231, -0.00064] | 83/128 |
| mean over seeds: 1-square − linear | +0.00658 | [+0.00562, +0.00759] | 6/128 |

## Compute cost (all attempts)

From the Vast.ai billing export (`Vast - Invoice #891677261115261216 (1).csv`). GPU hours are billed rental hours, including setup, downloads, idle time and evaluation, so they exceed the training time measured in the logs.

| Instance | Used for | GPU hours | GPU $/h | GPU $ | Storage $ | Bandwidth $ | Total $ |
|---|---|---:|---:|---:|---:|---:|---:|
| 63706321 | machine 1: setup only, slow download, destroyed before training | 0.96 | 0.1476 | 0.14 | 0.03 | 0.03 | 0.20 |
| 64632942 | RTX 3090 (300 W): `ref-repro` | 17.38 | 0.2000 | 3.48 | 0.45 | 0.04 | 3.96 |
| 64827174 | RTX 3090 (350 W): all other training runs and branches | 118.99 | 0.2027 | 24.11 | 1.32 | 0.14 | 25.57 |
| 66002008 | RTX 3090: evaluation (benchmarks + per-sequence CE) | 1.71 | 0.2027 | 0.35 | 0.01 | 0.04 | 0.40 |
| **Total** | | **139.04** | | **28.08** | **1.81** | **0.25** | **30.14** |

Training time in the run logs: 106.4 GPU-hours (77% of the billed GPU hours).

## Failed attempts and pilots

- **Vast.ai machine 1 (before any training):** very slow download speed during environment setup; destroyed before any training run. No GPU-hours of training lost.
- **Spain machine:** after `ref-repro` finished, the stopped instance stayed in "scheduling" and could not be restarted; it was destroyed and all later runs used a new RTX 3090 machine. No run was lost.

## Branch provenance

| Branch | Source checkpoint | Recorded source SHA-256 | Local file | Local SHA-256 | Match |
|---|---|---|---|---|---|
| `s1337-linear` | `runs/aday_sqrt/stage1_end.pt` | `6515348cf195…` | `cooldown-shape-sqrt/stage1_end.pt` | `6515348cf195…` | ✓ |
| `s1337-1sqrt` | `runs/aday_sqrt/stage1_end.pt` | `6515348cf195…` | `cooldown-shape-sqrt/stage1_end.pt` | `6515348cf195…` | ✓ |
| `s1337-square` | `runs/aday_sqrt/stage1_end.pt` | `6515348cf195…` | `cooldown-shape-sqrt/stage1_end.pt` | `6515348cf195…` | ✓ |
| `s1337-1square` | `runs/aday_sqrt/stage1_end.pt` | `6515348cf195…` | `cooldown-shape-sqrt/stage1_end.pt` | `6515348cf195…` | ✓ |
| `s1338-1sqrt` | `runs/tohum1338_256/stage1_end.pt` | `eee8b4f194a5…` | `control_seed_1338/stage1_end.pt` | `eee8b4f194a5…` | ✓ |
| `s1338-1square` | `runs/tohum1338_256/stage1_end.pt` | `eee8b4f194a5…` | `control_seed_1338/stage1_end.pt` | `eee8b4f194a5…` | ✓ |

## Checkpoints

**Track A submission checkpoint:** `cooldown-shape-sqrt/final_l3_mix.pt` (`sqrt-full`, exact budget, trained from scratch), SHA-256 `d32db529400cee138dc402f82e6b03252fd5e83c32574677ad3771ca9bc1af33`.

| Run | File | Local path | Size | SHA-256 |
|---|---|---|---|---|
| `ref-repro` | `final_l3_mix.pt` | `referans_tekrar/final_l3_mix.pt` | 1.41 GB | `39eaa3ad78106983719ff6f9c7054d1d8792109eca581903ec7be53d080cad05` |
| `ref-repro` | `stage1_end.pt` | `referans_tekrar/stage1_end.pt` | 1.41 GB | `9526449dbea61f7b78729bd77f538ce213da100e780be74d64187f2e8a85445c` |
| `sqrt-full` | `final_l3_mix.pt` | `cooldown-shape-sqrt/final_l3_mix.pt` | 1.41 GB | `d32db529400cee138dc402f82e6b03252fd5e83c32574677ad3771ca9bc1af33` |
| `sqrt-full` | `stage1_end.pt` | `cooldown-shape-sqrt/stage1_end.pt` | 1.41 GB | `6515348cf19547a3278c074a846764b6bec21d0015045da82e786fdcb3a796cf` |
| `s1337-linear` | `final_l3_mix.pt` | `cooldown_shape_control_linear/final_l3_mix.pt` | 1.41 GB | `753fffd687fc3efce0e9bee9febe0f0847e18faff97dc0c0660f8f9ab41da0b4` |
| `s1337-1sqrt` | `final_l3_mix.pt` | `cooldown_sahpe_sqrt_branch_run/final_l3_mix.pt` | 1.41 GB | `e7fcad0ff991b3b3a93a6393ad5586cd4f70ea83c7d9ff58bb2f784f33fd0220` |
| `s1337-square` | `final_l3_mix.pt` | `cooldown_shape_ablation_square/final_l3_mix.pt` | 1.41 GB | `733a5954141d6384940cc8ba4db6095535af78eaed11ab05d979ca3b16ed7dc7` |
| `s1337-1square` | `final_l3_mix.pt` | `cooldown_shapa_ablation_1square/final_l3_mix.pt` | 1.41 GB | `e5dbc00fe99e314de038153449a6595d4bb716ca440cb01bc9d311d9f004f7c0` |
| `s1338-linear` | `final_l3_mix.pt` | `control_seed_1338/final_l3_mix.pt` | 1.41 GB | `faf32b927d6056df2cd9d6703bc930417f48280df4f339aabdb714adee81a3e7` |
| `s1338-linear` | `stage1_end.pt` | `control_seed_1338/stage1_end.pt` | 1.41 GB | `eee8b4f194a5023b4b1ec7fd02aaae02a125990417f11132cace4257ce4e4968` |
| `s1338-1sqrt` | `final_l3_mix.pt` | `cooldown_shape_sqrt_seed_1338_branch_run/final_l3_mix.pt` | 1.41 GB | `1b607aa699f607a1493aad2c109566a1cf18a5718a3c5ac5288f4ec5d27bfb80` |
| `s1338-1square` | `final_l3_mix.pt` | `cooldown_shape_ablation_1square_tohum_1338_branch_run/final_l3_mix.pt` | 1.41 GB | `641aadbb13955f32f6bd55f574365e8bf0e151498b0cee469d659d4832b6f94d` |
| `ffn-swiglu` | `final_l3_mix.pt` | `ffn_swiglu/final_l3_mix.pt` | 1.41 GB | `59e7f90d9342745f7ff5717b1e7f09bae52196bf9fdbfd9e0bf5df947864b5fb` |
| `ffn-swiglu` | `stage1_end.pt` | `ffn_swiglu/stage1_end.pt` | 1.41 GB | `b36350fe0a678df6df20117e87259d53822377a4aca45ffdc2678b365cf94316` |
| `ffn-silu` | `final_l3_mix.pt` | `ffn_silu_ablation/final_l3_mix.pt` | 1.41 GB | `ccc39249db63faeec885b5fdaf0d9f88881bded8a767dd0871b45fd05af30c32` |
| `ffn-silu` | `stage1_end.pt` | `ffn_silu_ablation/stage1_end.pt` | 1.41 GB | `5b57445cd66ce3875b1bca1f156a1525f4ed2edec9cdf5d218c290114a1e5f21` |
| `win128-s1337` | `final_l3_mix.pt` | `window_size_128/final_l3_mix.pt` | 1.41 GB | `cc4fc93ca0321465a3130243841e738b754f184d39c954120e2e22a1c60f402c` |
| `win128-s1337` | `stage1_end.pt` | `window_size_128/stage1_end.pt` | 1.41 GB | `eb1961bcfc0019b5f9eac389652396f89871794b00ab38b92ee514e5b703a40e` |
| `win512-s1337` | `final_l3_mix.pt` | `window_size_512/final_l3_mix.pt` | 1.41 GB | `e9bc9d2cb9ea3a06e5d2ba6fbcd386a66beb7f977e175a54f56c519a3186ac1d` |
| `win512-s1337` | `stage1_end.pt` | `window_size_512/stage1_end.pt` | 1.41 GB | `c818a46ffdd2d10734ddba008f42673c11324da45472c617496605ecbf8fa6ef` |
| `win512-s1338` | `final_l3_mix.pt` | `window_size_512_seed_1338/final_l3_mix.pt` | 1.41 GB | `364089f1a90920d3a7907cdb85c252d5188bb8d32d912d8158b0e70adcdff41a` |
| `win512-s1338` | `stage1_end.pt` | `window_size_512_seed_1338/stage1_end.pt` | 1.41 GB | `0feb3b364886e9269a18d116667d45a56dfd12c3b471c767e6230990c6cab9ed` |

Branch runs have no `stage1_end.pt` of their own: they start from their source run's file (see *Branch provenance*).

## Run details

### `ref-repro` (directory `referans_tekrar`)

- **Local folder:** `referans_tekrar/referans_tekrar`
- **Status:** complete; finished at step 18,310 with 2,999,910,400 tokens
- **Config:** cooldown linear, FFN relu2 (d_ff 3072), window 256, seed 1337
- **Time:** 2026-12-07 19:47 UTC → 2026-12-08 08:21 UTC (12.57 h)
- **Hardware:** RTX 3090 (300 W cap); peak GPU memory 19.25 GiB; median throughput 70,202 tok/s
- **Code:** commit `99aa2da1d91f`; patches: none
- **Validation:** CE 3.011327 (perplexity 20.314), step 18,310, 2,999,910,400 tokens, cuda/torch.bfloat16, torch 2.8.0+cu128
- **Evaluated checkpoint SHA-256:** `39eaa3ad78106983719ff6f9c7054d1d8792109eca581903ec7be53d080cad05`

### `sqrt-full` (directory `aday_sqrt`)

- **Local folder:** `cooldown-shape-sqrt/aday_sqrt`
- **Status:** complete; finished at step 18,310 with 2,999,910,400 tokens
- **Config:** cooldown 1-sqrt, FFN relu2 (d_ff 3072), window 256, seed 1337
- **Time:** 2026-12-08 21:42 UTC → 2026-12-09 08:15 UTC (10.54 h)
- **Hardware:** RTX 3090 (350 W cap); peak GPU memory 19.25 GiB; median throughput 83,773 tok/s
- **Code:** commit `99aa2da1d91f`; patches: `change.patch`; tests: `test_cooldown_shape` 7/7 passed
- **Validation:** CE 3.008515 (perplexity 20.257), step 18,310, 2,999,910,400 tokens, cuda/torch.bfloat16, torch 2.8.0+cu128
- **Evaluated checkpoint SHA-256:** `d32db529400cee138dc402f82e6b03252fd5e83c32574677ad3771ca9bc1af33`

### `s1337-linear` (directory `kontrol_linear`)

- **Local folder:** `cooldown_shape_control_linear/kontrol_linear`
- **Status:** complete; finished at step 18,310 with 2,999,910,400 tokens
- **Config:** cooldown linear, FFN relu2 (d_ff 3072), window 256, seed 1337 (inherited from source)
- **Start:** resumed from `runs/aday_sqrt/stage1_end.pt` at step 12,817
- **Time:** 2026-12-09 12:44 UTC → 2026-12-09 16:09 UTC (3.41 h)
- **Hardware:** RTX 3090 (350 W cap) (same machine as the source run; not recorded in this directory); peak GPU memory 19.24 GiB; median throughput 73,849 tok/s
- **Code:** commit `99aa2da1d91f`; patches: `change.patch`; tests: `test_cooldown_shape` 7/7 passed (run in the source run's directory; identical patches)
- **Validation:** CE 3.010069 (perplexity 20.289), step 18,310, 2,999,910,400 tokens, cuda/torch.bfloat16, torch 2.8.0+cu128
- **Evaluated checkpoint SHA-256:** `753fffd687fc3efce0e9bee9febe0f0847e18faff97dc0c0660f8f9ab41da0b4`

### `s1337-1sqrt` (directory `aday_sqrt_dal`)

- **Local folder:** `cooldown_sahpe_sqrt_branch_run/aday_sqrt_dal`
- **Status:** complete; finished at step 18,310 with 2,999,910,400 tokens
- **Config:** cooldown 1-sqrt, FFN relu2 (d_ff 3072), window 256, seed 1337 (inherited from source)
- **Start:** resumed from `runs/aday_sqrt/stage1_end.pt` at step 12,817
- **Time:** 2026-12-09 20:39 UTC → 2026-12-10 00:04 UTC (3.41 h)
- **Hardware:** RTX 3090 (350 W cap) (same machine as the source run; not recorded in this directory); peak GPU memory 19.24 GiB; median throughput 73,886 tok/s
- **Code:** commit `99aa2da1d91f`; patches: `change.patch`; tests: `test_cooldown_shape` 7/7 passed (run in the source run's directory; identical patches)
- **Validation:** CE 3.008589 (perplexity 20.259), step 18,310, 2,999,910,400 tokens, cuda/torch.bfloat16, torch 2.8.0+cu128
- **Evaluated checkpoint SHA-256:** `e7fcad0ff991b3b3a93a6393ad5586cd4f70ea83c7d9ff58bb2f784f33fd0220`

### `s1337-square` (directory `ablation_square`)

- **Local folder:** `cooldown_shape_ablation_square/ablation_square`
- **Status:** complete; finished at step 18,310 with 2,999,910,400 tokens
- **Config:** cooldown square, FFN relu2 (d_ff 3072), window 256, seed 1337 (inherited from source)
- **Start:** resumed from `runs/aday_sqrt/stage1_end.pt` at step 12,817
- **Time:** 2026-12-10 00:04 UTC → 2026-12-10 03:28 UTC (3.41 h)
- **Hardware:** RTX 3090 (350 W cap) (same machine as the source run; not recorded in this directory); peak GPU memory 19.24 GiB; median throughput 73,853 tok/s
- **Code:** commit `99aa2da1d91f`; patches: `change.patch`; tests: `test_cooldown_shape` 7/7 passed (run in the source run's directory; identical patches)
- **Validation:** CE 3.013651 (perplexity 20.362), step 18,310, 2,999,910,400 tokens, cuda/torch.bfloat16, torch 2.8.0+cu128
- **Evaluated checkpoint SHA-256:** `733a5954141d6384940cc8ba4db6095535af78eaed11ab05d979ca3b16ed7dc7`

### `s1337-1square` (directory `ablation_1square`)

- **Local folder:** `cooldown_shapa_ablation_1square/ablation_1square`
- **Status:** complete; finished at step 18,310 with 2,999,910,400 tokens
- **Config:** cooldown 1-square, FFN relu2 (d_ff 3072), window 256, seed 1337 (inherited from source)
- **Start:** resumed from `runs/aday_sqrt/stage1_end.pt` at step 12,817
- **Time:** 2026-12-09 16:09 UTC → 2026-12-09 19:34 UTC (3.41 h)
- **Hardware:** RTX 3090 (350 W cap) (same machine as the source run; not recorded in this directory); peak GPU memory 19.24 GiB; median throughput 73,874 tok/s
- **Code:** commit `99aa2da1d91f`; patches: `change.patch`; tests: `test_cooldown_shape` 7/7 passed (run in the source run's directory; identical patches)
- **Validation:** CE 3.016646 (perplexity 20.423), step 18,310, 2,999,910,400 tokens, cuda/torch.bfloat16, torch 2.8.0+cu128
- **Evaluated checkpoint SHA-256:** `e5dbc00fe99e314de038153449a6595d4bb716ca440cb01bc9d311d9f004f7c0`

### `s1338-linear` (directory `tohum1338_256`)

- **Local folder:** `control_seed_1338/tohum1338_256`
- **Status:** complete; finished at step 18,310 with 2,999,910,400 tokens
- **Config:** cooldown linear, FFN relu2 (d_ff 3072), window 256, seed 1338
- **Time:** 2026-12-12 20:04 UTC → 2026-12-13 06:30 UTC (10.43 h)
- **Hardware:** RTX 3090 (350 W cap); peak GPU memory 19.25 GiB; median throughput 83,797 tok/s
- **Code:** commit `99aa2da1d91f`; patches: `1_cooldown_shape.patch`, `2_swiglu.patch`, `3_local_window.patch`, `4_seed.patch`; tests: `test_cooldown_shape` 7/7 passed, `test_local_window` 4/4 passed, `test_mlp_type` 8/8 passed
- **Validation:** CE 3.006889 (perplexity 20.224), step 18,310, 2,999,910,400 tokens, cuda/torch.bfloat16, torch 2.8.0+cu128
- **Evaluated checkpoint SHA-256:** `faf32b927d6056df2cd9d6703bc930417f48280df4f339aabdb714adee81a3e7`

### `s1338-1sqrt` (directory `tohum1338_sqrt_dal`)

- **Local folder:** `cooldown_shape_sqrt_seed_1338_branch_run/tohum1338_sqrt_dal`
- **Status:** complete; finished at step 18,310 with 2,999,910,400 tokens
- **Config:** cooldown 1-sqrt, FFN relu2 (d_ff 3072), window 256, seed 1338 (inherited from source)
- **Start:** resumed from `runs/tohum1338_256/stage1_end.pt` at step 12,817
- **Time:** 2026-12-13 11:53 UTC → 2026-12-13 15:17 UTC (3.41 h)
- **Hardware:** RTX 3090 (350 W cap) (same machine as the source run; not recorded in this directory); peak GPU memory 19.24 GiB; median throughput 73,838 tok/s
- **Code:** commit `99aa2da1d91f`; patches: `1_cooldown_shape.patch`, `2_swiglu.patch`, `3_local_window.patch`, `4_seed.patch`; tests: `test_cooldown_shape` 7/7 passed, `test_local_window` 4/4 passed, `test_mlp_type` 8/8 passed (run in the source run's directory; identical patches)
- **Validation:** CE 3.005424 (perplexity 20.195), step 18,310, 2,999,910,400 tokens, cuda/torch.bfloat16, torch 2.8.0+cu128
- **Evaluated checkpoint SHA-256:** `1b607aa699f607a1493aad2c109566a1cf18a5718a3c5ac5288f4ec5d27bfb80`

### `s1338-1square` (directory `tohum1338_1square_dal`)

- **Local folder:** `cooldown_shape_ablation_1square_tohum_1338_branch_run/tohum1338_1square_dal`
- **Status:** complete; finished at step 18,310 with 2,999,910,400 tokens
- **Config:** cooldown 1-square, FFN relu2 (d_ff 3072), window 256, seed 1338 (inherited from source)
- **Start:** resumed from `runs/tohum1338_256/stage1_end.pt` at step 12,817
- **Time:** 2026-12-13 15:18 UTC → 2026-12-13 18:42 UTC (3.41 h)
- **Hardware:** RTX 3090 (350 W cap) (same machine as the source run; not recorded in this directory); peak GPU memory 19.24 GiB; median throughput 73,788 tok/s
- **Code:** commit `99aa2da1d91f`; patches: `1_cooldown_shape.patch`, `2_swiglu.patch`, `3_local_window.patch`, `4_seed.patch`; tests: `test_cooldown_shape` 7/7 passed, `test_local_window` 4/4 passed, `test_mlp_type` 8/8 passed (run in the source run's directory; identical patches)
- **Validation:** CE 3.013466 (perplexity 20.358), step 18,310, 2,999,910,400 tokens, cuda/torch.bfloat16, torch 2.8.0+cu128
- **Evaluated checkpoint SHA-256:** `641aadbb13955f32f6bd55f574365e8bf0e151498b0cee469d659d4832b6f94d`

### `ffn-swiglu` (directory `swiglu_aday`)

- **Local folder:** `ffn_swiglu/swiglu_aday`
- **Status:** complete; finished at step 18,310 with 2,999,910,400 tokens
- **Config:** cooldown linear, FFN swiglu (d_ff 2048), window 256, seed 1337
- **Time:** 2026-12-10 08:29 UTC → 2026-12-10 18:53 UTC (10.41 h)
- **Hardware:** RTX 3090 (350 W cap); peak GPU memory 19.26 GiB; median throughput 84,589 tok/s
- **Code:** commit `99aa2da1d91f`; patches: `1_cooldown_shape.patch`, `2_swiglu.patch`; tests: `test_cooldown_shape` 7/7 passed, `test_mlp_type` 8/8 passed
- **Validation:** CE 3.013091 (perplexity 20.350), step 18,310, 2,999,910,400 tokens, cuda/torch.bfloat16, torch 2.8.0+cu128
- **Evaluated checkpoint SHA-256:** `59e7f90d9342745f7ff5717b1e7f09bae52196bf9fdbfd9e0bf5df947864b5fb`

### `ffn-silu` (directory `silu_ablation`)

- **Local folder:** `ffn_silu_ablation/silu_ablation`
- **Status:** complete; finished at step 18,310 with 2,999,910,400 tokens
- **Config:** cooldown linear, FFN silu (d_ff 3072), window 256, seed 1337
- **Time:** 2026-12-10 18:53 UTC → 2026-12-11 05:13 UTC (10.32 h)
- **Hardware:** RTX 3090 (350 W cap); peak GPU memory 19.25 GiB; median throughput 85,450 tok/s
- **Code:** commit `99aa2da1d91f`; patches: `1_cooldown_shape.patch`, `2_swiglu.patch`; tests: `test_cooldown_shape` 7/7 passed, `test_mlp_type` 8/8 passed
- **Validation:** CE 3.022690 (perplexity 20.546), step 18,310, 2,999,910,400 tokens, cuda/torch.bfloat16, torch 2.8.0+cu128
- **Evaluated checkpoint SHA-256:** `ccc39249db63faeec885b5fdaf0d9f88881bded8a767dd0871b45fd05af30c32`

### `win128-s1337` (directory `pencere_128`)

- **Local folder:** `window_size_128/pencere_128`
- **Status:** complete; finished at step 18,310 with 2,999,910,400 tokens
- **Config:** cooldown linear, FFN relu2 (d_ff 3072), window 128, seed 1337
- **Time:** 2026-12-11 20:12 UTC → 2026-12-12 06:32 UTC (10.33 h)
- **Hardware:** RTX 3090 (350 W cap); peak GPU memory 19.25 GiB; median throughput 85,219 tok/s
- **Code:** commit `99aa2da1d91f`; patches: `1_cooldown_shape.patch`, `2_swiglu.patch`, `3_local_window.patch`; tests: `test_cooldown_shape` 7/7 passed, `test_local_window` 4/4 passed, `test_mlp_type` 8/8 passed
- **Validation:** CE 3.010243 (perplexity 20.292), step 18,310, 2,999,910,400 tokens, cuda/torch.bfloat16, torch 2.8.0+cu128
- **Evaluated checkpoint SHA-256:** `cc4fc93ca0321465a3130243841e738b754f184d39c954120e2e22a1c60f402c`

### `win512-s1337` (directory `pencere_512`)

- **Local folder:** `window_size_512/pencere_512`
- **Status:** complete; finished at step 18,310 with 2,999,910,400 tokens
- **Config:** cooldown linear, FFN relu2 (d_ff 3072), window 512, seed 1337
- **Time:** 2026-12-11 09:03 UTC → 2026-12-11 19:45 UTC (10.70 h)
- **Hardware:** RTX 3090 (350 W cap); peak GPU memory 19.25 GiB; median throughput 81,790 tok/s
- **Code:** commit `99aa2da1d91f`; patches: `1_cooldown_shape.patch`, `2_swiglu.patch`, `3_local_window.patch`; tests: `test_cooldown_shape` 7/7 passed, `test_local_window` 4/4 passed, `test_mlp_type` 8/8 passed
- **Validation:** CE 3.005674 (perplexity 20.200), step 18,310, 2,999,910,400 tokens, cuda/torch.bfloat16, torch 2.8.0+cu128
- **Evaluated checkpoint SHA-256:** `e9bc9d2cb9ea3a06e5d2ba6fbcd386a66beb7f977e175a54f56c519a3186ac1d`

### `win512-s1338` (directory `tohum1338_512`)

- **Local folder:** `window_size_512_seed_1338/tohum1338_512`
- **Status:** complete; finished at step 18,310 with 2,999,910,400 tokens
- **Config:** cooldown linear, FFN relu2 (d_ff 3072), window 512, seed 1338
- **Time:** 2026-12-12 09:24 UTC → 2026-12-12 20:04 UTC (10.67 h)
- **Hardware:** RTX 3090 (350 W cap); peak GPU memory 19.25 GiB; median throughput 81,667 tok/s
- **Code:** commit `99aa2da1d91f`; patches: `1_cooldown_shape.patch`, `2_swiglu.patch`, `3_local_window.patch`, `4_seed.patch`; tests: `test_cooldown_shape` 7/7 passed, `test_local_window` 4/4 passed, `test_mlp_type` 8/8 passed
- **Validation:** CE 3.007941 (perplexity 20.246), step 18,310, 2,999,910,400 tokens, cuda/torch.bfloat16, torch 2.8.0+cu128
- **Evaluated checkpoint SHA-256:** `364089f1a90920d3a7907cdb85c252d5188bb8d32d912d8158b0e70adcdff41a`
