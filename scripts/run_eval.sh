#!/usr/bin/env bash
# Re-evaluation of the cooldown checkpoints on a fresh machine (15 Dec 2026).
# Expects the checkpoints at runs/<run>/final_l3_mix.pt (download them separately;
# they are not stored in Git). For each checkpoint it computes the per-sequence
# validation CE (128 values, with built-in checks against validation.json) and the
# four zero-shot benchmarks (scripts/evaluate.py, unchanged, no --limit).
# Everything is written to eval_results/ and packed into eval_results.tar.gz.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
RUNS="kontrol_linear aday_sqrt_dal tohum1338_256 tohum1338_sqrt_dal aday_sqrt ablation_square ablation_1square tohum1338_1square_dal"

mkdir -p eval_results
.venv/bin/pip freeze > eval_results/eval_pip_freeze.txt
nvidia-smi > eval_results/eval_nvidia-smi.txt
nvidia-smi -L > eval_results/eval_gpu.txt
git rev-parse HEAD > eval_results/eval_git_head.txt
git status --short > eval_results/eval_git_status.txt
cp scripts/per_sequence_loss.py eval_results/

for r in $RUNS; do
  echo "=== $r  start $(date -u +%H:%M:%S) UTC"
  mkdir -p "eval_results/$r"
  cp "runs/$r/checkpoint.sha256" "runs/$r/validation.json" "eval_results/$r/" 2>/dev/null

  CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/per_sequence_loss.py \
      --checkpoint "runs/$r/final_l3_mix.pt" --data-dir baselines/validation --batch-size 20 \
      --reference "runs/$r/validation.json" --out "eval_results/$r/per_sequence_loss.json" \
      > "eval_results/$r/per_sequence_loss.log" 2>&1
  echo "    per-sequence CE: exit code $? (0 = all checks passed)"

  CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/evaluate.py \
      --checkpoint "runs/$r/final_l3_mix.pt" --data-dir baselines/validation --batch-size 8 \
      --out "eval_results/$r/evaluation.json" > "eval_results/$r/benchmarks.log" 2>&1
  echo "    benchmarks:      exit code $? (0 = ok)"
  echo "=== $r  end   $(date -u +%H:%M:%S) UTC"
done

tar czf eval_results.tar.gz eval_results
ls -lh eval_results.tar.gz
echo "ALL DONE"
