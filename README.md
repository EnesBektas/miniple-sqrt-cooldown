# Square-root learning-rate cooldown for MiniPLE (Track A)

**Team:** Enes Bektaş (2323749), Yaren Arslan (2324412), Pınar Erçin (2316171), Taner Yeşilay (2313804)
**Course:** Fundamentals of Data Science, Sapienza University of Rome, December 2026
**Challenge:** MiniPLE Challenge, Track A (Quality): lower validation cross-entropy at a fixed budget of 2,999,910,400 training tokens.

- Experiment ledger (all runs, cost, failed attempts): [`RUNS.md`](RUNS.md)
- Proposal and plan changes: [`PROPOSAL.md`](PROPOSAL.md)
- Result metadata: [`result.json`](result.json)

## Summary

The baseline uses a warmup-stable-decay schedule whose learning rate decays linearly over the final 30% of training. We replace this linear cooldown with $1-\sqrt{x}$, where $x\in[0,1]$ is the fraction of the cooldown completed. The model, data, optimizer, peak learning rates and token budget are unchanged.

Within each seed, all cooldown shapes branch from the same checkpoint at step 12,817 (70% of training), so only the learning-rate multiplier differs during the last 5,493 steps.

| Cooldown | Seed 1337 CE | Seed 1338 CE | Mean ΔCE vs linear |
|---|---:|---:|---:|
| Linear (control) | 3.01007 | 3.00689 | 0 |
| **1 − √x (proposed)** | **3.00859** | **3.00542** | **−0.00147** |
| 1 − x² (ablation) | 3.01665 | 3.01347 | +0.00658 |
| (1 − x)² (ablation, seed 1337 only) | 3.01365 | – | +0.00358 |

- Paired bootstrap over the 128 validation sequences (10,000 resamples): 95% CI of the mean ΔCE is [−0.00231, −0.00064] (seed 1337: [−0.00249, −0.00043]; seed 1338: [−0.00240, −0.00053]).
- Submitted model (1 − √x, trained straight through, seed 1337): **CE 3.00852**, 0.00155 below the matched linear control but **0.00027 above the instructors' reference (3.00824)**. Our unchanged reproduction of the baseline reached 3.01133 on our hardware.
- Zero-shot benchmarks (HellaSwag, PIQA, ARC-Easy, ARC-Challenge, full sets): differences between 1 − √x and linear are within ±0.8 points, smaller than their standard errors.
- Secondary ideas (SwiGLU / ungated SiLU feed-forward, local attention window 128 / 512) gave no consistent improvement.
- Compute: 14 training runs, 106.4 training GPU-hours; 139.04 rented GPU-hours in total including setup and evaluation, **$30.14** (one RTX 3090 on Vast.ai).

## Submitted model

| | |
|---|---|
| Run | `runs/aday_sqrt` (run ID `sqrt-full`) |
| File | `final_l3_mix.pt` (1.41 GB) |
| SHA-256 | `d32db529400cee138dc402f82e6b03252fd5e83c32574677ad3771ca9bc1af33` |
| Download | GitHub Release `v1.0`: https://github.com/EnesBektas/miniple-sqrt-cooldown/releases/download/v1.0/final_l3_mix.pt |

Checkpoints are not stored in Git (see `.gitignore`).

```bash
# after the setup below
mkdir -p runs/aday_sqrt
wget -O runs/aday_sqrt/final_l3_mix.pt https://github.com/EnesBektas/miniple-sqrt-cooldown/releases/download/v1.0/final_l3_mix.pt
sha256sum runs/aday_sqrt/final_l3_mix.pt   # must print d32db529...af33

# validation CE (expected 3.008515425026417, see runs/aday_sqrt/validation.json)
python scripts/evaluate_loss.py --checkpoint runs/aday_sqrt/final_l3_mix.pt \
    --data-dir baselines/validation --batch-size 20 --out validation.json

# zero-shot benchmarks (see eval_results/aday_sqrt/evaluation.json)
python scripts/evaluate.py --checkpoint runs/aday_sqrt/final_l3_mix.pt \
    --data-dir baselines/validation --batch-size 8 --out evaluation.json

# greedy generation with a fixed prompt (see samples/generation_samples.txt)
python scripts/generate.py --checkpoint runs/aday_sqrt/final_l3_mix.pt \
    --data-dir data/ultrafineweb_3b --prompt "The capital of Italy is" \
    --max-new-tokens 64 --temperature 0 --no-compile --no-cuda-graph
```

## What we changed

This repository is the starter code at commit `99aa2da1d91f` plus one commit with our changes, identical to [`patches/final_stacked.patch`](patches/final_stacked.patch). The individual patches are in [`patches/`](patches/). Every new option defaults to the starter behaviour, so a run with default options is the unchanged baseline.

| Option (environment variable for `scripts/train.sh`) | Values | Files |
|---|---|---|
| `--cooldown-shape` (`COOLDOWN_SHAPE`) | `linear` (default), `1-sqrt`, `square` = (1 − x)², `1-square` = 1 − x² | `train.py` |
| `--mlp-type` (`MLP_TYPE`) | `relu2` (default, d_ff 3072), `swiglu` (d_ff 2048, same parameter count), `silu` (d_ff 3072) | `model.py`, `train.py` |
| `--local-window` (`LOCAL_WINDOW`) | 256 (default), e.g. 128 or 512 | `model.py`, `train.py` |
| `--seed` (`SEED`) | 1337 (default) | `scripts/train.sh` |

When resuming, `train.py` checks that the FFN type, window, optimizer settings and prepared data match the checkpoint, so our branches differ from their source run only in the cooldown shape.

Unit tests: `tests/test_cooldown_shape.py` (7 tests), `tests/test_mlp_type.py` (8), `tests/test_local_window.py` (4). The logs of each run are in its `runs/<run>/test_*.log`.

```bash
python -m unittest discover -s tests -p "test_cooldown_shape.py" -v
python -m unittest discover -s tests -p "test_mlp_type.py" -v
python -m unittest discover -s tests -p "test_local_window.py" -v
```

## Reproducing the runs

Setup and data preparation follow the starter instructions ([`README_STARTER.md`](README_STARTER.md), "First commands"):

```bash
bash scripts/install.sh
source .venv/bin/activate
python scripts/download_data.py
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
```

The exact commands we used (one RTX 3090, 24 GB):

```bash
# reference reproduction (unchanged baseline)
GPU_ID=0 OUT_DIR=runs/referans_tekrar bash scripts/train.sh

# seed 1337: full 1-sqrt run, then branches from its stage-1 checkpoint (step 12,817)
COOLDOWN_SHAPE=1-sqrt   GPU_ID=0 OUT_DIR=runs/aday_sqrt        bash scripts/train.sh
COOLDOWN_SHAPE=linear   GPU_ID=0 OUT_DIR=runs/kontrol_linear   bash scripts/train.sh --resume runs/aday_sqrt/stage1_end.pt
COOLDOWN_SHAPE=1-sqrt   GPU_ID=0 OUT_DIR=runs/aday_sqrt_dal    bash scripts/train.sh --resume runs/aday_sqrt/stage1_end.pt
COOLDOWN_SHAPE=square   GPU_ID=0 OUT_DIR=runs/ablation_square  bash scripts/train.sh --resume runs/aday_sqrt/stage1_end.pt
COOLDOWN_SHAPE=1-square GPU_ID=0 OUT_DIR=runs/ablation_1square bash scripts/train.sh --resume runs/aday_sqrt/stage1_end.pt

# seed 1338: full linear run, then branches from its stage-1 checkpoint
SEED=1338                         GPU_ID=0 OUT_DIR=runs/tohum1338_256         bash scripts/train.sh
SEED=1338 COOLDOWN_SHAPE=1-sqrt   GPU_ID=0 OUT_DIR=runs/tohum1338_sqrt_dal    bash scripts/train.sh --resume runs/tohum1338_256/stage1_end.pt
SEED=1338 COOLDOWN_SHAPE=1-square GPU_ID=0 OUT_DIR=runs/tohum1338_1square_dal bash scripts/train.sh --resume runs/tohum1338_256/stage1_end.pt

# secondary experiments (full runs from scratch)
MLP_TYPE=swiglu              GPU_ID=0 OUT_DIR=runs/swiglu_aday   bash scripts/train.sh
MLP_TYPE=silu                GPU_ID=0 OUT_DIR=runs/silu_ablation bash scripts/train.sh
LOCAL_WINDOW=128             GPU_ID=0 OUT_DIR=runs/pencere_128   bash scripts/train.sh
LOCAL_WINDOW=512             GPU_ID=0 OUT_DIR=runs/pencere_512   bash scripts/train.sh
SEED=1338 LOCAL_WINDOW=512   GPU_ID=0 OUT_DIR=runs/tohum1338_512 bash scripts/train.sh
```

After each run, the validation CE in `runs/<run>/validation.json` was computed with

```bash
python scripts/evaluate_loss.py --checkpoint runs/<run>/final_l3_mix.pt \
    --data-dir baselines/validation --batch-size 20 --out runs/<run>/validation.json
```

### Re-evaluation, benchmarks and bootstrap

All eight cooldown checkpoints were re-evaluated on a new machine; every validation CE matched the training-machine value exactly. The outputs are in [`eval_results/`](eval_results/) and the analysis in [`eval_results/ANALYSIS.md`](eval_results/ANALYSIS.md).


### Figures

[`figures/`](figures/) contains the complete validation CE curves versus consumed tokens (`fig1_complete_curve`), the cooldown phase for all shapes and both seeds (`fig2_cooldown_shapes`), ΔCE versus linear (`fig3`), the LR multipliers (`fig4`) and the secondary experiments (`fig5`), with the underlying data in `validation_curves.csv`. To regenerate them (requires matplotlib):

```bash
python3 figures/make_curves.py runs --out figures
```

## Repository layout

```
README.md, README_STARTER.md   this file; the original starter README
train.py, model.py, ...        starter code with our changes applied
tests/                         starter tests + test_cooldown_shape, test_mlp_type, test_local_window
patches/                       our changes as patches (1-4 and final_stacked)
scripts/                       starter scripts + our evaluation scripts
runs/<run>/                    raw evidence of each of the 14 runs (no checkpoints)
eval_results/                  re-evaluation outputs and bootstrap analysis
figures/                       plots and their data
environment/                   hardware, OS, GPU, data hashes, git state and shell history (command_history.txt) of the training machine
samples/                       generations with fixed prompts and greedy decoding
RUNS.md, PROPOSAL.md, result.json
```

Each `runs/<run>/` contains `metrics.jsonl` (all logged training and validation metrics), `train.log`, `validation.json`, `losses.png/svg`, the patches and test logs used for the run, `environment.txt` (`pip freeze`), `nvidia-smi.txt`, `git_commit.txt` and the checkpoint SHA-256. Branch runs also contain `branch_source.txt` with the SHA-256 of the stage-1 checkpoint they started from.

## Run index

The run directories keep their original (partly Turkish) names, which are also stored inside the checkpoints and logs: *aday* = candidate, *kontrol* = control, *dal* = branch, *tohum* = seed, *pencere* = window, *referans_tekrar* = reference repeat.

| ID | Directory | Change vs default | Seed | Start | Val CE |
|---|---|---|---|---|---:|
| `ref-repro` | `referans_tekrar` | none | 1337 | scratch | 3.01133 |
| `sqrt-full` | `aday_sqrt` | cooldown 1-sqrt (**submitted**) | 1337 | scratch | 3.00852 |
| `s1337-linear` | `kontrol_linear` | none | 1337 | branch of `aday_sqrt` | 3.01007 |
| `s1337-1sqrt` | `aday_sqrt_dal` | cooldown 1-sqrt | 1337 | branch of `aday_sqrt` | 3.00859 |
| `s1337-square` | `ablation_square` | cooldown (1 − x)² | 1337 | branch of `aday_sqrt` | 3.01365 |
| `s1337-1square` | `ablation_1square` | cooldown 1 − x² | 1337 | branch of `aday_sqrt` | 3.01665 |
| `s1338-linear` | `tohum1338_256` | seed 1338 | 1338 | scratch | 3.00689 |
| `s1338-1sqrt` | `tohum1338_sqrt_dal` | cooldown 1-sqrt | 1338 | branch of `tohum1338_256` | 3.00542 |
| `s1338-1square` | `tohum1338_1square_dal` | cooldown 1 − x² | 1338 | branch of `tohum1338_256` | 3.01347 |
| `ffn-swiglu` | `swiglu_aday` | FFN SwiGLU (d_ff 2048) | 1337 | scratch | 3.01309 |
| `ffn-silu` | `silu_ablation` | FFN SiLU (d_ff 3072) | 1337 | scratch | 3.02269 |
| `win128-s1337` | `pencere_128` | window 128 | 1337 | scratch | 3.01024 |
| `win512-s1337` | `pencere_512` | window 512 | 1337 | scratch | 3.00567 |
| `win512-s1338` | `tohum1338_512` | window 512 | 1338 | scratch | 3.00794 |

`RUNS.md` gives the full details of every run (time, hardware, throughput, code, tests, checkpoint hashes) and the compute cost. Its *Local folder* entries refer to our local folder layout; in this repository every run is in `runs/<Directory>/`.

## Use of AI

Claude Opus 5.5 (Anthropic) was used for writing the code patches and unit tests. The team chose the experiments, ran all training and evaluation, and checked the code and the results.

## Acknowledgements

The starter code, data preparation, frozen validation set and evaluation scripts are from the [MiniPLE Challenge](https://github.com/spindro/miniple-challenge) (see [`README_STARTER.md`](README_STARTER.md)).
