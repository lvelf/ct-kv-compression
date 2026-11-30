#!/usr/bin/env bash
# Run from any directory with the Vast.ai Python environment already activated.
set -euo pipefail
if [[ $# -ne 3 ]]; then
  printf 'Usage: %s CALIBRATION_JSON FP32_POLICY_JSON OUTPUT_DIR\n' "$0" >&2
  exit 2
fi
calibration=$(realpath -e -- "$1")
policy=$(realpath -e -- "$2")
out=$(realpath -m -- "$3")
model_sha=13afe5124825b4f3751f836b40dafda64c1ed062
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p -- "$out"
exec 9>"$out/.reproduction.lock"
flock -n 9
gate="$out/fp32-correctness.json"
common=(--model-revision "$model_sha" --output-dir "$out" --fp32-batch-size 1
        --fp32-calibration-artifact "$calibration" --fp32-policy "$policy"
        --correctness-artifact "$gate")
if [[ ! -e "$gate" ]]; then
  python "$script_dir/run_mmlu.py" --all-tasks --all-seeds --validate-fp32 "${common[@]}"
fi
python "$script_dir/run_mmlu_reproduction.py" "${common[@]}"
python "$script_dir/aggregate_mmlu_reproduction.py" "$out"
