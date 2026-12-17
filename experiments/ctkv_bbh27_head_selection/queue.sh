#!/bin/bash
# Seed 0 of A/U/G/H on all tasks first (early overall number), then everything else; resumable. Run from anywhere.
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
LOG="$REPO/results/ctkv_bbh27_head_selection/logs/run.log"
PY="$REPO/context-tuning/.venv/bin/python"
export HF_HUB_OFFLINE=1
$PY -u "$REPO/experiments/ctkv_bbh27_head_selection/bbh27_run.py" run --seeds 0 --passes 1 >> "$LOG" 2>&1; echo "SEED0 PASS1 EXIT $?" >> "$LOG"
$PY -u "$REPO/experiments/ctkv_bbh27_head_selection/bbh27_run.py" run >> "$LOG" 2>&1; echo "FULL EXIT $?" >> "$LOG"
