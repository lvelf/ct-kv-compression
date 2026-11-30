#!/usr/bin/env bash
# Run from any directory with the Vast.ai Python environment already activated.
set -euo pipefail

usage() {
  printf 'Usage: %s CALIBRATION_JSON FP32_POLICY_JSON OUTPUT_DIR\n' "$0" >&2
  printf '       %s --skip-fp32-validation OUTPUT_DIR\n' "$0" >&2
  exit 2
}

skip=false
if [[ "${1:-}" == --skip-fp32-validation ]]; then
  [[ $# -eq 2 ]] || usage
  skip=true
  out=$(realpath -m -- "$2")
else
  [[ $# -eq 3 ]] || usage
  calibration=$(realpath -e -- "$1")
  policy=$(realpath -e -- "$2")
  out=$(realpath -m -- "$3")
fi
model_sha=13afe5124825b4f3751f836b40dafda64c1ed062
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p -- "$out"
exec 9>"$out/.reproduction.lock"
flock -n 9
common=(--model-revision "$model_sha" --output-dir "$out")
if $skip; then
  common+=(--skip-fp32-validation)
else
  gate="$out/fp32-correctness.json"
  common+=(--fp32-batch-size 1 --fp32-calibration-artifact "$calibration"
           --fp32-policy "$policy" --correctness-artifact "$gate")
  if [[ ! -e "$gate" ]]; then
    python "$script_dir/run_mmlu.py" --all-tasks --all-seeds --validate-fp32 "${common[@]}"
  fi
fi
python "$script_dir/run_mmlu_reproduction.py" "${common[@]}"
python "$script_dir/aggregate_mmlu_reproduction.py" "$out"
