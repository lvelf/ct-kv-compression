"""Shared helpers for the P2D -> CT-KV pilot (protocol.md). Run with HF_HUB_OFFLINE=1."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from _paths import KIT, RESULTS, use  # noqa: E402

use("bbh_kit")

import hashlib
import json
import os
import random
import tempfile

ROOT = RESULTS / "ctkv_p2d_pilot"   # outputs of this experiment
import worker  # noqa: E402
from bbh_eval.prepare_benchmark_splits import benchmark_rows  # noqa: E402
from bbh_eval.run_llama_icl import MODEL, MODEL_REV, encode_example, encode_instruction, score  # noqa: E402,F401

TASKS = ("boolean_expressions", "date_understanding")
SEEDS = (0, 1, 2)
QUERY_SEED = 4705
N_LAYERS, N_Q_HEADS, N_KV_HEADS, HEAD_DIM = 32, 32, 8, 128
N_SELECT = 26                      # nearest integer to 10% of 256 native KV heads
MASK_SEEDS = (11, 23, 47)
STEPS = 16
CHECKPOINTS = (0, 4, 8, 16)


def sha(obj):
    data = obj if isinstance(obj, bytes) else json.dumps(obj, sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(obj, f, indent=1, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def task_data(task):
    """Rows, prompt spec, and the fixed 40-candidate / 10-query split of the 50-row support pool."""
    cfg = json.loads(worker.MANIFEST.read_text())["tasks"][task]
    rows = benchmark_rows(task, KIT / "data" / "bbh")
    spec = (cfg["task_prompt"], cfg["answer_format"], cfg["generation_length"])
    pool, test = cfg["support_pool_ids"], cfg["test_ids"]
    historical = {s: cfg["seeds"][str(s)]["demo_ids"][:10] for s in SEEDS}
    used = set().union(*map(set, historical.values()))
    remainder = sorted(set(pool) - used)
    queries = sorted(random.Random(QUERY_SEED).sample(remainder, 10))
    candidates = sorted(set(pool) - set(queries))
    assert len(candidates) == 40 and used <= set(candidates) and len(test) == 200
    texts = [{rows[i]["input"] for i in ids} for ids in (candidates, queries, test)]
    assert [len(t) for t in texts] == [40, 10, 200], "duplicate question text inside a partition"
    assert not (texts[0] & texts[1] or texts[0] & texts[2] or texts[1] & texts[2]), "text leakage"
    return dict(rows=rows, spec=spec, test=test, pool=pool, historical=historical,
                candidates=candidates, queries=queries)


def display_order(ids, seed):
    """Seeded prompt order shared by every non-historical prefix (same policy as refine.py)."""
    return sorted(ids, key=lambda i: hashlib.sha256(json.dumps([seed, "display", str(i)]).encode()).digest())


def load_model():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    snapshot = Path(os.getenv("BBH_SNAPSHOT") or snapshot_download(
        repo_id=MODEL, revision=MODEL_REV, local_files_only=True))
    assert snapshot.name == MODEL_REV
    tok = AutoTokenizer.from_pretrained(snapshot, use_fast=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True, low_cpu_mem_usage=True).to("cuda").eval()
    cfg = model.config
    assert (cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads) == (N_LAYERS, N_Q_HEADS, N_KV_HEADS)
    return tok, model


def model_fingerprint(model):
    """Cheap check that weights are the untouched base: hash of every q/k/v projection."""
    h = hashlib.sha256()
    for layer in model.model.layers:
        for name in ("q_proj", "k_proj", "v_proj"):
            w = getattr(layer.self_attn, name).weight
            h.update(w.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def env_meta(model):
    import torch
    import transformers
    return dict(model=MODEL, model_revision=MODEL_REV, torch=str(torch.__version__),
                transformers=transformers.__version__, gpu=torch.cuda.get_device_name(),
                dtype=str(next(model.parameters()).dtype), attention="sdpa (eager when attention maps are requested)")
