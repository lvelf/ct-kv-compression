"""Stage 1 + 2 + 3 end-to-end evaluation on BBH (27 configurations) and NLP-LR (21 tasks).

Guideline: docs/experiment_guideline/CTKV_Stage123_End_to_End.md. Results: results/ctkv_stage123_local/.

  python context-tuning/scripts/stage123_local/run.py plan      # selections, expected counts, manifest (no GPU)
  python context-tuning/scripts/stage123_local/run.py smoke     # Boolean, Penguins, financial_phrasebank, ai2_arc at seed 1000 + checks
  python context-tuning/scripts/stage123_local/run.py all       # first seed of every task on both benchmarks, then the other seeds
  python context-tuning/scripts/stage123_local/run.py report

Use context-tuning/.venv/bin/python with HF_HUB_OFFLINE=1. Every trajectory is written atomically and skipped when its
file exists, so any phase can be re-run after an interruption. One model is loaded per worker process; the workers run
one after another so that every timing has the GPU to itself.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (ARMS, BBH_BOOLEAN_SEEDS, BBH_SEEDS, BUDGET, CONTRASTS, CT, EXPECTED, INPUT_COMMIT, NLPLR_SEEDS, OUT, REPO,  # noqa: E402
                    SMOKE, SMOKE_SEED, STEPS, TRAJECTORIES, git, raw_path, sha256_file, write_json)


def plan():
    import bbh
    import nlplr
    b = bbh.plan()
    n = nlplr.plan()
    for name, got in (("bbh", b), ("nlplr", n)):
        assert {k: got[k] for k in EXPECTED[name]} == EXPECTED[name], (name, {k: got[k] for k in EXPECTED[name]})
    write_json(OUT / "plan.json", dict(bbh=b, nlplr=n))
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    import torch
    import transformers
    kits = {k: REPO / "results" / k / "kit" for k in ("ctkv_bbh_k_only_half_delta_quick", "ctkv_p2d_pilot")}
    kit_files = ("bbh_eval/ctkv.py", "bbh_eval/run_llama_icl.py", "bbh_eval/prepare_benchmark_splits.py", "worker.py", "data/manifest.json")
    kit_sha = {k: {f: sha256_file(p / f) for f in kit_files} for k, p in kits.items()}
    assert kit_sha["ctkv_bbh_k_only_half_delta_quick"] == kit_sha["ctkv_p2d_pilot"], "the two kit copies differ"
    gpt2 = sorted((CT / ".cache/models--openai-community--gpt2-large/snapshots").iterdir())
    tests = {t: sha256_file(CT / "metaicl-data/data" / t / f"{t}_16_87_test.jsonl") for t in n["tasks"]}
    write_json(OUT / "manifest.json", dict(
        guideline="docs/experiment_guideline/CTKV_Stage123_End_to_End.md", created=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        input_commit=INPUT_COMMIT, code_commit_at_plan=git("rev-parse", "HEAD"), code_dir="context-tuning/scripts/stage123_local",
        arms={a: dict(trajectory=t, endpoint=e) for a, (t, e) in ARMS.items()}, trajectories=TRAJECTORIES, contrasts=CONTRASTS,
        kept_demo_kv_fraction=BUDGET, steps={k: dict(schedule=v[0], snapshot=v[1]) for k, v in STEPS.items()},
        seeds=dict(bbh=BBH_SEEDS, bbh_boolean=BBH_BOOLEAN_SEEDS, nlplr=NLPLR_SEEDS), expected=EXPECTED,
        models=dict(bbh=dict(id="meta-llama/Meta-Llama-3-8B-Instruct", revision="8afb486c1db24fe5011ec46dfbe5b5dccdb575c2",
                             dtype="bfloat16", attention="sdpa"),
                    nlplr=dict(id="openai-community/gpt2-large", snapshot=[p.name for p in gpt2], dtype="bfloat16", attention="sdpa")),
        data=dict(bbh_manifest_sha256=b["manifest_sha256"], bbh_task_files="results/ctkv_bbh27_head_selection/data/bbh (hashes in the kit manifest)",
                  bbh_kit=kit_sha["ctkv_bbh_k_only_half_delta_quick"], bbh_kit_copy_used="results/ctkv_p2d_pilot/kit (byte-identical)",
                  nlplr_jobs_sha256=sha256_file(nlplr.JOBS), nlplr_common_ids_sha256=sha256_file(nlplr.COMMON),
                  nlplr_pools_sha256=sha256_file(nlplr.POOLS), frozen_selection_sha256=sha256_file(REPO / "results/ctkv_refinement/selection.jsonl"),
                  nlplr_test_files_sha256=tests),
        hardware=dict(gpu=smi, cpu=platform.processor() or platform.machine(), host_os=platform.platform()),
        software=dict(python=sys.version.split()[0], torch=torch.__version__, transformers=transformers.__version__)))
    print(json.dumps(dict(bbh={k: b[k] for k in ("units", "trajectories", "endpoints", "predictions", "boolean_selections_equal_to_frozen")},
                          nlplr={k: n[k] for k in ("units", "trajectories", "endpoints", "predictions", "selections_equal_to_frozen")}), indent=1))


def worker(bench, wave, tasks):
    write_json(OUT / "logs" / f"worker_{bench}_{wave}_{int(time.time())}.json",
               dict(bench=bench, wave=wave, started=time.strftime("%Y-%m-%d %H:%M:%S %Z"), code_commit=git("rev-parse", "HEAD"),
                    dirty=git("status", "--short", "context-tuning/scripts/stage123_local")))
    if bench == "bbh":
        import bbh
        bbh.run(wave, tasks)
    else:
        import nlplr
        nlplr.run(wave, tasks)


def spawn(bench, wave, tries=3):
    """One worker process per benchmark and wave; a crashed worker is restarted (finished trajectories are skipped)."""
    log = OUT / "logs" / f"{bench}_{wave}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, tries + 1):
        with open(log, "a") as f:
            f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {bench} {wave} attempt {attempt}\n")
            f.flush()
            rc = subprocess.run([sys.executable, str(HERE / "run.py"), "worker", "--bench", bench, "--wave", wave],
                                stdout=f, stderr=subprocess.STDOUT, cwd=str(REPO), env=dict(os.environ, HF_HUB_OFFLINE="1")).returncode
        print(f"{time.strftime('%H:%M:%S')} {bench} {wave} attempt {attempt}: exit {rc}", flush=True)
        if rc == 0:
            return True
        time.sleep(30)
    return False


def smoke():
    assert (OUT / "plan.json").exists(), "run plan first"
    ok = spawn("bbh", "smoke") and spawn("nlplr", "smoke")
    import checks
    res = checks.smoke()
    write_json(OUT / "checks" / "smoke.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "units"}, indent=1))
    if not (ok and res["pass"]):
        sys.exit("smoke failed")


def everything():
    smoke_ok = (OUT / "checks" / "smoke.json").exists() and json.loads((OUT / "checks" / "smoke.json").read_text())["pass"]
    assert smoke_ok, "the smoke checks must pass first"
    for bench, wave in (("bbh", "first"), ("nlplr", "first"), ("bbh", "rest"), ("nlplr", "rest")):
        spawn(bench, wave)
    import report
    report.main()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["plan", "smoke", "all", "report", "worker"])
    ap.add_argument("--bench", choices=["bbh", "nlplr"])
    ap.add_argument("--wave", choices=["smoke", "first", "rest"])
    ap.add_argument("--tasks", nargs="+")
    a = ap.parse_args()
    if a.phase == "plan":
        plan()
    elif a.phase == "worker":
        worker(a.bench, a.wave, a.tasks)
    elif a.phase == "smoke":
        smoke()
    elif a.phase == "all":
        everything()
    else:
        import report
        report.main()
