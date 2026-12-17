"""Shared paths and loaders of the BBH runners (Llama-3-8B-Instruct) for the Stage 1, 2 and 3 experiments.

This package was developed on the branch exp/ctkv-accuracy (last commit 9f71620), where it imported the kit of
2026-11-24. Here it imports experiments/bbh_kit, a later version of the same kit: the prompt encoding, scoring, manifest
and task files are byte-identical and bbh_eval/ctkv.py computes the same loss. The resolved paths are recorded in every
run. Run the modules from experiments/, for example `python -m ctkv_study.runner JOBS.jsonl`.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXPERIMENTS = REPO / "experiments"
KIT_SOURCE = EXPERIMENTS / "bbh_kit"
for _path in (KIT_SOURCE, EXPERIMENTS / "shared"):        # bbh_eval; ctkv_sparse and ctkv_perf
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
MANIFEST = KIT_SOURCE / "data" / "manifest.json"
SOURCE_DIR = REPO / "results" / "ctkv_bbh27_head_selection" / "data" / "bbh"   # the 27 pinned task files


def load_manifest():
    return json.loads(MANIFEST.read_text())


def load_rows(task):
    from bbh_eval.prepare_benchmark_splits import benchmark_rows
    return benchmark_rows(task, SOURCE_DIR)


def imported_paths():
    import bbh_eval
    import bbh_eval.ctkv
    return {"bbh_eval": str(Path(bbh_eval.__file__).resolve().parent), "ctkv": str(Path(bbh_eval.ctkv.__file__).resolve())}
