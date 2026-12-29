# Experiment proposal


- **Team / authors:** Enes Bektaş (2323749), Yaren Arslan (2324412), Pınar Erçin (2316171), Taner Yeşilay (2313804)
- **Primary track:** A — lower loss at the same token budget.
- **One-sentence research question:** At the identical 2,999,910,400-token budget, does a 1 − √x learning-rate cooldown reach a lower final full-vocabulary validation cross-entropy than the default linear cooldown?
- **Hypothesis and mechanism:** The starter recipe uses a warmup-stable-decay (WSD) schedule whose final 30% of steps decay the learning rate linearly to zero (LR multiplier 1 − x, x = fraction of the cooldown elapsed). 1 − √x lowers the learning rate much faster at the start of the cooldown and then decays slowly towards zero. We expect it to lower the final CE without any change to the model, data or optimizer. To test whether the benefit comes from the shape rather than from decaying faster or slower in general, the ablations change the shape in both directions: (1 − x)² (also decays fast early, but reaches near-zero LR long before the end) and 1 − x² (decays slowly early, fast late).
- **Primary metric and exact success criterion:** Final full-vocabulary validation CE from `scripts/evaluate_loss.py` (frozen `val_l2.bin`, 128 × 2048 tokens, batch size 20) on the exact-budget checkpoint. Planned criterion: CE below the supplied control, 3.0082439556717873.
- **Control and treatment:** Treatment: `--cooldown-shape 1-sqrt`. Control: linear cooldown (the starter default). Held fixed: architecture and parameter count, tokenizer, data files, source order and mixture, seed, token budget, warmup, peak learning rates, optimizer groups, sampled/full softmax schedule, evaluation. Control, treatment and ablations all resume from the same stage-1 checkpoint (step 12,817): the stable phase does not depend on the cooldown shape, so only the cooldown differs.
- **Parameters:** total / trainable / active 146,496,016; auxiliary 0 (the change adds no parameters). Peak VRAM: measured 19.24–19.26 GiB allocated on a 24 GiB RTX 3090.
- **Starting seed or checkpoint SHA256 and inherited training budget:** Random initialization, seed 1337; no inherited training tokens for `sqrt-full`. Branches inherit the first 2,099,937,280 tokens (the stable phase, within the same budget) from the stage-1 checkpoint of their source run (SHA-256 recorded in each `branch_source.txt`).
- **Data sources/revisions, tokenizer, splits, mixture, planned repeat exposure:** Unchanged starter corpus: `openbmb/Ultra-FineWeb` and `openbmb/Ultra-FineWeb-L3`. Mixture: 100% L2 up to 1.5B tokens, 75/12.5/12.5 (L2/QA/style) up to 2.1B tokens, 50/25/25 during the cooldown. Frozen tokenizer and validation set. No repeated exposure.
- **Training token budget, evaluation grid, learning-rate schedule:** 2,999,910,400 predicted tokens = 18,310 steps × 163,840 tokens. Validation every 250 steps (40,960,000 tokens). WSD: 62 warmup steps, constant LR to step 12,817, cooldown over 5,493 steps; Muon peak LR 8e-4, AdamW peak LR 6e-4.
- **GPU model/allocation, estimated per-run and total GPU-hours:** One rented RTX 3090 (Vast.ai). Estimated ≈ 10.5 h per full run and ≈ 3.4 h per cooldown branch. Actual: 106.4 h of training in the logs and 139.0 billed GPU-hours ($30.14) for all attempts, including setup, idle time and evaluation.
- **Pilot, correctness check, and ablation:** Pilot: an unchanged reproduction of the starter code (`ref-repro`) to measure how close our hardware gets to the supplied control. Correctness: unit tests with hand-computed LR multipliers for every shape and an unchanged default (`tests/test_cooldown_shape.py`, 7 tests); CUDA and data checks of the starter code. Ablation: (1 − x)²; 1 − x²; a 1 − √x branch to check that branching does not change the result.
- **Stopping conditions and target-checkpoint saving:** Fixed budget: every run trains for exactly 18,310 steps and is not stopped early on loss. A run is invalid if it does not reach status `complete`. Saved: `stage1_end.pt` at the branch point (step 12,817), `latest.pt` every 1,000 steps, and `final_l3_mix.pt` at the end, with its SHA-256.
- **Final evaluation / untouched test plan:** `evaluate_loss.py` on every final checkpoint. The four zero-shot benchmarks (`scripts/evaluate.py`, no `--limit`) and per-sequence CE for a paired bootstrap. No held-out test set has been released, so all results are development-set results on the public validation set.
- **Primary references and code revisions:** Hu et al. (2024), *MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies*, arXiv:2404.06395 (WSD schedule). Code: `spindro/miniple-challenge` at commit 99aa2da1d91f plus our cooldown-shape patch.
- **Known risks or uncertainties:** The expected effect is small compared with run-to-run variability. Our hardware and software may not reproduce the supplied control exactly. Resuming from a checkpoint could change results. Benchmarks may not resolve differences of this size.


## Plan changes and their reasons

1. **Matched control instead of the supplied number (9 Dec).** `ref-repro`, the unchanged starter code on our hardware, finished at CE 3.01133, +0.0031 from the supplied control. `sqrt-full` then finished at 3.00852, above the supplied control. Because the cross-machine offset was larger than the effect we were looking for, we added a linear control on the same machine, branched from `sqrt-full`'s stage-1 checkpoint. This decision was taken after seeing `sqrt-full`'s result; the offset that motivated it had been measured the day before.
2. **Second ablation (9 Dec).** (1 − x)² is not the opposite of 1 − √x: both decay fast early. To test the shape in both directions we added 1 − x², which decays slowly early.
3. **Branch check (9–10 Dec).** We re-ran 1 − √x as a branch (`s1337-1sqrt`) to confirm that branching from a checkpoint reproduces the continuous run (difference 0.00007).
4. **Secondary ideas (10–12 Dec).** With time left, we tested a SwiGLU FFN (with an ungated SiLU ablation) and a wider local attention window (512, with a 128 ablation). They are not part of the main claim.
5. **Seed replication (12–13 Dec).** The window-512 gain (−0.0044 in seed 1337) reversed in seed 1338 (+0.0011). Since one seed was evidently not enough, we replicated the cooldown comparison in seed 1338 (linear, 1 − √x and 1 − x²) and chose the cooldown shape as the main hypothesis.
6. **Benchmarks and bootstrap (15 Dec).** Re-reading the Track A requirements, we added the four zero-shot benchmarks for all eight cooldown checkpoints and a paired bootstrap over the 128 validation sequences.

## Experiment ledger

GPU-hours are training time from the logs; branches report only their cooldown. Dates are UTC.

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| control: `ref-repro` (7–8 Dec) | unchanged starter code (pilot) | 1337 | 2,999,910,400 | 12.57 | CE 3.01133 (+0.0031 vs supplied) | hardware offset exceeds the expected effect; train the candidate |
| candidate: `sqrt-full` (8–9 Dec) | 1 − √x cooldown, from scratch | 1337 | 2,999,910,400 | 10.54 | CE 3.00852, above the supplied control | add a matched control from its stage-1 checkpoint |
| control: `s1337-linear` (9 Dec) | linear, branch | 1337 | 2,999,910,400 | 3.41 | CE 3.01007; `sqrt-full` −0.00155 | run ablations |
| ablation: `s1337-1square` (9 Dec) | 1 − x², branch | 1337 | 2,999,910,400 | 3.41 | CE 3.01665 (+0.00658) | slow early decay hurts; supports the mechanism |
| check: `s1337-1sqrt` (9–10 Dec) | 1 − √x, branch | 1337 | 2,999,910,400 | 3.41 | CE 3.00859 (−0.00148); 0.00007 from `sqrt-full` | branching is valid |
| ablation: `s1337-square` (10 Dec) | (1 − x)², branch | 1337 | 2,999,910,400 | 3.41 | CE 3.01365 (+0.00358); ahead mid-cooldown, behind at the end | fast early decay alone is not enough |
| side: `ffn-swiglu` (10 Dec) | SwiGLU FFN, d_ff 2048 | 1337 | 2,999,910,400 | 10.41 | CE 3.01309 (+0.00302) | no gain; run the ungated ablation |
| side ablation: `ffn-silu` (10–11 Dec) | SiLU without gate | 1337 | 2,999,910,400 | 10.32 | CE 3.02269 (+0.01262) | stop the FFN idea |
| side: `win512-s1337` (11 Dec) | local window 512 | 1337 | 2,999,910,400 | 10.70 | CE 3.00567 (−0.00439) | run the ablation |
| side ablation: `win128-s1337` (11–12 Dec) | local window 128 | 1337 | 2,999,910,400 | 10.33 | CE 3.01024 (+0.00017) | replicate with a new seed |
| side: `win512-s1338` (12 Dec) | window 512, seed 1338 | 1338 | 2,999,910,400 | 10.67 | CE 3.00794 | compare with the seed-1338 control |
| control: `s1338-linear` (12–13 Dec) | default config, seed 1338 | 1338 | 2,999,910,400 | 10.43 | CE 3.00689; window 512 now +0.00105 | window gain not replicated; replicate the cooldown instead |
| candidate: `s1338-1sqrt` (13 Dec) | 1 − √x, branch | 1338 | 2,999,910,400 | 3.41 | CE 3.00542 (−0.00146) | effect replicated |
| ablation: `s1338-1square` (13 Dec) | 1 − x², branch | 1338 | 2,999,910,400 | 3.41 | CE 3.01347 (+0.00658) | ablation replicated |
| evaluation (15 Dec) | benchmarks + per-sequence CE, 8 checkpoints | — | — | 1.71 billed | CE reproduced exactly; paired 95% CI of 1 − √x − linear excludes 0 in both seeds; no benchmark difference resolvable | write up |
