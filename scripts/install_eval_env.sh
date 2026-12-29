#!/usr/bin/env bash
# Installs the training environment (scripts/install.sh) and the pinned benchmark
# harness (requirements-eval.txt) on the evaluation machine. Stops at the first error.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
bash scripts/install.sh
.venv/bin/python -m pip install -r requirements-eval.txt
.venv/bin/python -c "import lm_eval, torch; print('lm_eval ok; torch', torch.__version__, torch.cuda.get_device_name(0))"
echo "INSTALLATION DONE"
