"""Shared definitions for the Stage 1 + 2 + 3 end-to-end run (docs/experiment_guideline/CTKV_Stage123_End_to_End.md)."""
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CT = REPO / "context-tuning"
OUT = REPO / "results" / "ctkv_stage123_end_to_end"
INPUT_COMMIT = "e540d188b9fa2370bc9f695ecf6a049971acf357"

# arm -> (trajectory, endpoint)
ARMS = {"baseline": ("A_full", "end"), "s1": ("D_full", "end"), "s12": ("D_prune", "end"),
        "s13": ("D_full", "mid"), "s123": ("D_prune", "mid")}
TRAJECTORIES = ("A_full", "D_full", "D_prune")
BUDGET = 0.5                                        # demonstration KV positions kept by Stage 2
STEPS = {"bbh": (16, 8), "nlplr": (200, 50)}        # (schedule length, Stage 3 snapshot step)
SHOTS = {"bbh": 10, "nlplr": 16}
CONTRASTS = (("s123", "baseline"), ("s1", "baseline"), ("s12", "s1"), ("s13", "s1"), ("s123", "s12"), ("s123", "s13"))
SMOKE = {"bbh": ("boolean_expressions", "penguins_in_a_table"), "nlplr": ("financial_phrasebank", "ai2_arc")}
SMOKE_SEED = 1000
BBH_SEEDS = (1000, 1001, 1002)
BBH_BOOLEAN_SEEDS = tuple(range(1000, 1020))
NLPLR_SEEDS = tuple(range(1000, 1010))
EXPECTED = dict(bbh=dict(trajectories=294, endpoints=490, predictions=94355),
                nlplr=dict(trajectories=630, endpoints=1050, predictions=504800))
# BBH answer formats with a fixed global label set (Selector kind "classification"); option letters, integers and
# generated sequences are one "open" group.
FIXED_LABEL_FORMATS = ("Answer with only 'True' or 'False'.", "Answer with only 'Yes' or 'No'.",
                       "Answer with only 'yes' or 'no'.", "Answer with only 'valid' or 'invalid'.")


def traj_order(seed):
    """The three trajectories of one task x seed, rotated with the seed."""
    k = seed % 3
    return TRAJECTORIES[k:] + TRAJECTORIES[:k]


def raw_path(bench, task, seed, traj):
    return OUT / "raw" / bench / task / f"s{seed}" / f"{traj}.json"


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    os.replace(tmp, path)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True).stdout.strip()


def gpu_others():
    """Compute processes on the GPU other than this one (the run must have the GPU to itself)."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    rows = [tuple(int(x) for x in line.split(",")) for line in out.strip().splitlines() if line.strip()]
    return [r for r in rows if r[0] != os.getpid()]


def log_failure(bench, task, seed, traj, err):
    p = OUT / "failures.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), bench=bench, task=task, seed=seed,
                                trajectory=traj, error=err[-3000:])) + "\n")
