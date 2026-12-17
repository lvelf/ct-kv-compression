"""Validate-after-tuning demonstration selection: pilot.

For each task/seed, several candidate sets of ten demonstrations are each tuned with the reference dense CT-KV (16 steps).
Every tuned cache, and its own step-0 cache, is scored on the labelled candidates that are NOT in that set (30 items) and
on the fixed test questions. Selection rules are then evaluated offline: pick the set (and optionally the step) with the
best validation score, report its test accuracy. Labels used: the 40 candidates (10 demonstrations + 30 validation).

Candidate sets: A (historical), U, G, H (from results/ctkv_bbh27_head_selection) and two more quota-matched random sets.

  python experiments/ctkv_memorization_objective/val_run.py run [--seeds 0] [--tasks ...]
"""
import argparse
import json
import random

import torch

import mem_run as M  # noqa: E402  (sets up the import paths)
from mem_run import B, K, BBH27, HERE, clock  # noqa: E402
import drift_run as D  # noqa: E402
import p2d_run  # noqa: E402
from p2d_lib import STEPS, display_order, encode_example, encode_instruction, env_meta, load_model, model_fingerprint, worker, write_json  # noqa: E402

EXTRA = 2
p2d_run.CHECKPOINTS = (0, STEPS)


def candidate_sets(task, seed, data):
    sel = json.loads((BBH27 / "selections" / task / f"s{seed}.json").read_text())
    sets = {a: sel["arms"][a] for a in ("A", "U", "G", "H")}
    folds = D.folds_for(task, data)
    for k in range(EXTRA):
        ids = []
        for fold, group in enumerate(folds):
            ids += random.Random(f"val-random-demos/{task}/{fold}/{seed}/{k}").sample(group, D.PER_FOLD)
        sets[f"X{k}"] = display_order(ids, seed)
    return sets


def run_prompt(model, tok, task, seed, name, demo_ids, data):
    path = HERE / "runs_val" / task / f"s{seed}" / f"{name}.json"
    if path.exists():
        return
    ref0 = None                      # step 0 is deterministic: reuse the stored test answers of the same ordered prompt
    ref_path = BBH27 / "runs" / task / f"s{seed}" / f"{name}.json"
    if ref_path.exists():
        ref = json.loads(ref_path.read_text())
        if ref["demo_ids"] == demo_ids:
            ref0 = ref["checkpoints"]["0"]
    rows, spec = data["rows"], data["spec"]
    inst = encode_instruction(tok, task, spec)
    demos = [encode_example(tok, rows[i]["input"], rows[i]["target"]) for i in demo_ids]
    test, prefix_sha = p2d_run.test_questions(tok, data, inst, demos, demo_ids, model.config.max_position_embeddings)
    val_ids = [i for i in data["candidates"] if i not in set(demo_ids)]
    assert len(val_ids) == 30 and not set(val_ids) & set(data["test"])
    val = [(i, rows[i]["input"], encode_example(tok, rows[i]["input"])[0], rows[i]["target"]) for i in val_ids]
    eos, newline = p2d_run.stop_ids(model, tok)
    terminators = set(eos) | set(newline)
    val_parts = [K._targets(encode_example(tok, rows[i]["input"], rows[i]["target"]), terminators) for i in val_ids]
    out = {}

    def evaluate(step, cache):
        entry = {}
        for split, qs in (("val", val), ("test", test)):
            if split == "test" and step == 0 and ref0 is not None:
                entry[split] = dict(scores=ref0["scores"], rows=ref0["rows"], seconds=0.0, reused=True)
                continue
            t = clock()
            records = worker.evaluate(task, spec[1], qs, lambda ids: K.decode(model, tok, cache, ids, spec[2]))
            entry[split] = dict(scores=worker.scores(task, records), rows=records, seconds=clock() - t)
        nll = []
        length = cache.layers[0][0].shape[2]
        for part in val_parts:                                  # gold-answer NLL, full prefix visible
            visible = torch.ones((1, length), device=model.device, dtype=torch.bool)
            sums, counts = M.answer_nll(model, cache, [part], visible)
            nll.append(sums[0].item() / counts[0])
        entry["val_nll"] = nll
        out[str(step)] = entry

    _, meta = p2d_run.fit_masked(model, inst, demos, None, steps=STEPS, optimizer_seed=0, eos_ids=eos, newline_ids=newline,
                                 checkpoint_steps=(0, STEPS), on_checkpoint=evaluate)
    write_json(path, dict(task=task, seed=seed, name=name, demo_ids=demo_ids, val_ids=val_ids, prompt_prefix_sha256=prefix_sha,
                          labels=[rows[i]["target"] for i in demo_ids], fit=meta, checkpoints=out, env=env_meta(model)))
    f = lambda s, k: round(100 * out[s][k]["scores"]["accuracy"], 1)
    print(f"{task} s{seed} {name}: val {f('0', 'val')}->{f('16', 'val')}  test {f('0', 'test')}->{f('16', 'test')}  "
          f"val nll {sum(out['0']['val_nll']) / 30:.3f}->{sum(out['16']['val_nll']) / 30:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["run"])
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--all", action="store_true", help="all 27 configurations")
    args = ap.parse_args()
    panel = json.loads((HERE / "tasks.json").read_text())
    tasks = args.tasks or (list(B.TASKS) if args.all else [r["task"] for r in panel["hurt"] + panel["helped"]])
    man = B.manifest()
    tok, model = load_model()
    fingerprint = model_fingerprint(model)
    for seed in args.seeds:
        for task in tasks:
            data = B.task_data(task, man)
            done = {}
            for name, ids in candidate_sets(task, seed, data).items():
                try:
                    run_prompt(model, tok, task, seed, name, ids, data)
                except torch.cuda.OutOfMemoryError as e:
                    print(f"FAILED {task} s{seed} {name}: {repr(e)[:200]}", flush=True)
                    torch.cuda.empty_cache()
        print(f"SEED DONE {seed}", flush=True)
    assert model_fingerprint(model) == fingerprint
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
