#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
kit="$PWD"
out="$kit/results"
export HF_HOME="${BBH_HF_CACHE:-${HF_HOME:-/workspace/bbh-model-cache}}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
unset PYTHONPATH
action="${1:-help}"; stage="${2:-all}"
die() { echo "$*" >&2; exit 1; }
case "$stage" in all|early|value|ttt) ;; *) die "Use all, early, value or ttt";; esac
mkdir -p "$out"
base=$(command -v python3)
state="$kit/.runtime-python"
venv="${BBH_ENV:-/workspace/bbh-feedback-env}"
if [[ -n "${BBH_PYTHON:-}" ]]; then py="$BBH_PYTHON"; elif [[ -s "$state" ]]; then read -r py < "$state"; else py="$venv/bin/python"; fi
modelpath() { "$py" environment.py path; }
check_offline() { export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; }
report() {
    if [[ -d "$kit/.plotlibs" ]]; then export PYTHONPATH="$kit/.plotlibs"; fi
    MPLBACKEND=Agg "$py" report.py --root "$out" --stage "$stage" "$@"
}
case "$action" in
 help) echo 'study.sh setup | access | plan | preflight | smoke | start [stage] | status [stage] | log | stop | report [stage] | verify [stage] | archive'; exit;;
 setup)
    sha256sum --quiet -c checksums.sha256
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    df -h "$kit"
    if [[ -n "${BBH_PYTHON:-}" ]]; then
        "$py" environment.py packages
    else
        found=''
        for item in "$py" /workspace/bbh-mechanisms-v1-env/bin/python /workspace/bbh-controlled-v2-env/bin/python /workspace/bbh-a100-env/bin/python /venv/main/bin/python; do
            if [[ -x "$item" ]] && "$item" environment.py packages >/dev/null 2>&1; then found="$item"; break; fi
        done
        if [[ -n "$found" ]]; then py="$found"; else
            if [[ ! -x "$venv/bin/python" ]]; then
                if command -v python3.10 >/dev/null && python3.10 -m venv "$venv"; then :
                elif command -v uv >/dev/null; then uv venv --python 3.10 --seed --allow-existing "$venv"
                else
                    "$base" -m pip install --target "$kit/.bootstrap" uv
                    "$kit/.bootstrap/bin/uv" venv --python 3.10 --seed --allow-existing "$venv"
                fi
            fi
            py="$venv/bin/python"
            "$py" -m pip install --index-url https://download.pytorch.org/whl/cu121 'torch==2.4.0+cu121'
            "$py" -m pip install 'transformers==4.47.1' 'accelerate==1.1.1' 'huggingface-hub==0.36.0' 'numpy==1.26.4' 'tokenizers==0.21.4' 'safetensors==0.8.0'
        fi
    fi
    "$py" environment.py packages
    "$py" environment.py gpu
    "$py" -m unittest -v bbh_eval.test_llama_cache
    if ! "$py" -c 'import matplotlib.pyplot' >/dev/null 2>&1 && ! PYTHONPATH="$kit/.plotlibs" "$py" -c 'import matplotlib.pyplot' >/dev/null 2>&1; then
        "$py" -m pip install --target "$kit/.plotlibs" 'numpy==1.26.4' 'matplotlib==3.9.4'
    fi
    printf '%s\n' "$py" > "$state"
    mkdir -p "$out/provenance"
    "$py" -m pip list --format=json > "$out/provenance/packages.json"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$out/provenance/gpu.csv"
    echo "Environment ready: $py";;
 access) [[ -x "$py" ]] || die 'Run setup first'; exec "$py" environment.py access;;
 plan) exec "$base" plan_cli.py "$stage";;
 status)
    if ! flock -n "$out/.gpu.lock" true; then echo 'GPU driver active'; fi
    if [[ -e "$out/STOP" ]]; then echo 'Graceful stop requested'; fi
    exec "$base" run.py --results "$out" --stage "$stage" --status;;
 log)
    [[ -s "$out/last-log" ]] || die 'No background log yet'
    tail -n 25 -f "$(cat "$out/last-log")";;
 stop)
    touch "$out/STOP"; echo 'Requested a stop between jobs. Check status and wait for the GPU driver lock to be released.';;
 preflight|smoke|start|run)
    [[ -x "$py" ]] || die 'Run setup first'
    check_offline
    snapshot=$(modelpath)
    if [[ "$action" == preflight ]]; then exec "$py" run.py --model "$snapshot" --results "$out" --stage "$stage" --preflight; fi
    exec 9>"$out/.gpu.lock"
    flock -n 9 || die 'A driver is already active; use status or log.'
    rm -f "$out/STOP"
    if [[ "$action" == smoke ]]; then exec "$py" -u run.py --stage "$stage" --model "$snapshot" --results "$out" --smoke; fi
    if [[ "$action" == run ]]; then exec "$py" -u run.py --stage "$stage" --model "$snapshot" --results "$out"; fi
    mkdir -p "$out/logs"
    logfile=$(mktemp "$out/logs/${stage}-XXXXXXXX.log")
    printf '%s\n' "$logfile" > "$out/last-log"
    nohup "$py" -u run.py --stage "$stage" --model "$snapshot" --results "$out" > "$logfile" 2>&1 </dev/null &
    echo "Started PID $!; log: $logfile";;
 report|verify)
    [[ -x "$py" ]] || die 'Run setup first'
    if [[ "$action" == verify ]]; then report --verify; else report; fi;;
 archive)
    exec 9>"$out/.gpu.lock"
    flock -n 9 || die 'Driver active. Wait or use study.sh stop, then check status.'
    dest="${BBH_ARCHIVES:-/workspace}"
    mkdir -p "$dest"
    archive=$(mktemp "$dest/BBH_Follow-up_Experiment_1130_XXXXXXXX.tar.gz")
    trap 'rm -f -- "$archive" "$archive.sha256"' ERR
    tar --exclude='__pycache__' --exclude='*.pyc' --exclude='.gpu.lock' --exclude='STOP' --exclude='*.tmp' -czf "$archive" *.py *.md *.sh checksums.sha256 bbh_eval data results
    tar -tzf "$archive" >/dev/null
    (cd "$dest" && sha256sum "$(basename -- "$archive")") > "$archive.sha256"
    echo "Download both files: $archive and $archive.sha256";;
 *) die "Unknown command: $action";;
esac
