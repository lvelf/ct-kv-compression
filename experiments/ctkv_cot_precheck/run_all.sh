#!/bin/bash
# seed 0: both arms; seeds 1-2: S only (O does not depend on the demonstration seed)
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"
export HF_HUB_OFFLINE=1
PY=context-tuning/.venv/bin/python
RUN=experiments/ctkv_cot_precheck/precheck.py
$PY $RUN run --seed 0 --arms S O && $PY $RUN run --seed 1 --arms S && $PY $RUN run --seed 2 --arms S
echo "ALL DONE rc=$?"
