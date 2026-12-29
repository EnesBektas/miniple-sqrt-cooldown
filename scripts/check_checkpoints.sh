#!/usr/bin/env bash
# Compares the SHA-256 of every checkpoint in runs/<run>/final_l3_mix.pt with the
# checkpoint_sha256 recorded in runs/<run>/validation.json when the checkpoint was
# first evaluated on the training machine. Writes runs/<run>/checkpoint.sha256.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
RUNS="kontrol_linear aday_sqrt_dal tohum1338_256 tohum1338_sqrt_dal aday_sqrt ablation_square ablation_1square tohum1338_1square_dal"
ok=1; n=0; good=0
for r in $RUNS; do
  n=$((n + 1))
  f="runs/$r/final_l3_mix.pt"
  if [ ! -f "$f" ] || [ ! -f "runs/$r/validation.json" ]; then
    echo "MISSING   $r"; ok=0; continue
  fi
  got=$(sha256sum "$f" | cut -d' ' -f1)
  want=$(python3 -c "import json; print(json.load(open('runs/$r/validation.json'))['checkpoint_sha256'])")
  echo "$got  $f" > "runs/$r/checkpoint.sha256"
  if [ "$got" = "$want" ]; then
    echo "OK        $r"; good=$((good + 1))
  else
    echo "MISMATCH  $r   -> download this checkpoint again"; ok=0
  fi
done
if [ $ok = 1 ]; then echo "All checkpoints match: $good/$n."; else echo "Problem found: $good/$n match, see above."; fi
