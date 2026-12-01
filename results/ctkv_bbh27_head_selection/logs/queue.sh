#!/bin/bash
# seed 0 of A/U/G/H on all tasks first (early overall number), then everything else; resumable
cd /home/nuo/projects/ct-kv-compression/results/ctkv_bbh27_head_selection
export HF_HUB_OFFLINE=1
PY=../../context-tuning/.venv/bin/python
$PY -u bbh27_run.py run --seeds 0 --passes 1 >> logs/run.log 2>&1; echo "SEED0 PASS1 EXIT $?" >> logs/run.log
$PY -u bbh27_run.py run >> logs/run.log 2>&1; echo "FULL EXIT $?" >> logs/run.log
