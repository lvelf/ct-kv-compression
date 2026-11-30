#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
kit="$PWD"
ref="$kit/base"
out="$kit/results"
runtime="$kit/runtime"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
unset PYTHONPATH
action="${1:-help}"
mkdir -p "$out"
die() { echo "$*" >&2; exit 1; }
system_py=$(command -v python3)
model_suffix="hub/models--meta-llama--Meta-Llama-3-8B-Instruct/snapshots/8afb486c1db24fe5011ec46dfbe5b5dccdb575c2"
if [[ -z "${BBH_SNAPSHOT:-}" ]]; then
  for cache in "${BBH_HF_CACHE:-${HF_HOME:-/workspace/bbh-model-cache}}" /workspace/.hf_home /workspace/bbh-model-cache "$HOME/.cache/huggingface"; do
    if [[ -s "$cache/$model_suffix/model.safetensors.index.json" ]]; then
      export BBH_SNAPSHOT="$cache/$model_suffix"
      break
    fi
  done
fi
export HF_HOME="${BBH_HF_CACHE:-${HF_HOME:-/workspace/bbh-model-cache}}"
py=""
if [[ -s "$runtime/.runtime-python" ]]; then read -r py < "$runtime/.runtime-python"; fi
need_setup() { [[ -x "$py" ]] || die 'Run bash repair.sh setup first.'; }
gpu_lock() {
    exec 9>"$out/.launcher.lock"
    flock -n 9 || die 'A repair process is already running. Use bash repair.sh status.'
}
audit() { "$system_py" "$kit/paired_audit.py" "$1" --source "$ref" --output "$out"; }
offline_snapshot() {
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    snapshot=$("$py" "$ref/environment.py" path)
}
runner() { "$py" -u "$kit/paired_run.py" --source "$ref" --output "$out" --model "$snapshot" "$@"; }
case "$action" in
  plan)
    sha256sum --quiet -c kit.sha256
    audit plan ;;
  setup)
    sha256sum --quiet -c kit.sha256
    gpu_lock
    mkdir -p "$runtime"
    cp "$ref"/*.py "$ref"/*.md "$ref"/*.sh "$ref/checksums.sha256" "$runtime/"
    cp -R "$ref/bbh_eval" "$ref/data" "$runtime/"
    if [[ ! -s "$runtime/.runtime-python" && -s /workspace/BBH_Follow-up_Experiment_1130/.runtime-python ]]; then
      cp /workspace/BBH_Follow-up_Experiment_1130/.runtime-python "$runtime/.runtime-python"
    fi
    bash "$runtime/study.sh" setup
    mkdir -p "$out/provenance"
    cp "$runtime/results/provenance/gpu.csv" "$runtime/results/provenance/packages.json" "$out/provenance/"
    bash "$runtime/study.sh" access ;;
  smoke)
    need_setup
    gpu_lock
    offline_snapshot
    rm -f -- "$out/STOP"
    runner --preflight
    runner --smoke ;;
  start)
    need_setup
    gpu_lock
    offline_snapshot
    rm -f -- "$out/STOP"
    mkdir -p "$out/logs"
    logfile=$(mktemp "$out/logs/repair-XXXXXXXX.log")
    printf '%s\n' "$logfile" > "$out/last-log"
    nohup "$py" -u "$kit/paired_run.py" --source "$ref" --output "$out" --model "$snapshot" > "$logfile" 2>&1 </dev/null &
    echo "Started repair PID $!. Log: $logfile" ;;
  status)
    if ! flock -n "$out/.launcher.lock" true; then echo 'Repair launcher active'; fi
    [[ ! -e "$out/STOP" ]] || echo 'Graceful stop requested'
    audit status ;;
  log)
    [[ -s "$out/last-log" ]] || die 'No formal run log yet.'
    tail -n 20 -f "$(cat "$out/last-log")" ;;
  stop)
    touch "$out/STOP"
    echo 'Stop requested after the current pair. Use status to check.' ;;
  verify)
    sha256sum --quiet -c kit.sha256
    audit verify ;;
  archive)
    gpu_lock
    sha256sum --quiet -c kit.sha256
    audit verify
    dest="${BBH_ARCHIVES:-$(dirname "$kit")}"
    mkdir -p "$dest"
    archive=$(mktemp "$dest/BBH_Follow-up_Experiment_1130_Paired_XXXXXXXX.tar.gz")
    trap 'rm -f -- "$archive" "$archive.sha256"' ERR
    tar --exclude='__pycache__' --exclude='*.pyc' --exclude='*.lock' --exclude='STOP' --exclude='*.tmp' --exclude='.partial-*' --exclude='last-log' -czf "$archive" \
        repair.sh paired_run.py paired_audit.py README.md kit.sha256 base results
    tar -tzf "$archive" >/dev/null
    (cd "$dest" && sha256sum "$(basename "$archive")") > "$archive.sha256"
    echo "Download both files:"
    echo "$archive"
    echo "$archive.sha256" ;;
  *) echo 'repair.sh plan | setup | smoke | start | status | log | stop | verify | archive';;
esac
