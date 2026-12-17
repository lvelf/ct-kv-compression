"""Stage 2 (P2D demonstration probing) and Stage 3 (head-masked CT-KV) of the pilot.

  python experiments/ctkv_p2d_pilot/p2d_run.py equiv                                   # full-mask vs reference implementation
  python experiments/ctkv_p2d_pilot/p2d_run.py run --task T [--seeds 0 1 2] [--arms A B C D E F G] [--variant orig|stress]

Arms: A random/all heads, B selected/all, C random/H, D selected/H, E selected/random heads
(3 masks), F existing dataset-aware refinement/all, G accuracy-only ranking/all.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from _paths import use  # noqa: E402

use("bbh_kit", "ctkv_refinement")

import argparse
import hashlib
import json
import random
import time
from collections import Counter

import torch

from p2d_lib import (CHECKPOINTS, MASK_SEEDS, N_KV_HEADS, N_LAYERS, N_Q_HEADS, ROOT, SEEDS, STEPS,
                     display_order, encode_example, encode_instruction, env_meta, load_model,
                     model_fingerprint, score, sha, task_data, worker, write_json)
from bbh_eval import ctkv as K

REP = N_Q_HEADS // N_KV_HEADS
N_PERM, BLOCK, N_QUERY_PER_ROUND, SHOTS = 10, 5, 3, 10
STRESS_TRUE = 2


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def stop_ids(model, tok):
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else ([] if eos is None else [eos])
    newline = tok.encode("\n", add_special_tokens=False) + tok.encode("\n\n", add_special_tokens=False)
    return eos, newline


def load_heads(task):
    h = json.loads((ROOT / "proxy" / task / "heads.json").read_text())
    mask = torch.tensor(h["mask"], dtype=torch.bool)
    assert mask.shape == (N_LAYERS, N_KV_HEADS) and mask.sum().item() == 26
    return h, mask


def random_mask(mask, mask_seed, task):
    """Same number of heads in each layer as H; chance overlap allowed."""
    rng = random.Random(f"p2d-random-heads/{task}/{mask_seed}")
    out = torch.zeros_like(mask)
    for layer in range(N_LAYERS):
        for g in rng.sample(range(N_KV_HEADS), int(mask[layer].sum())):
            out[layer, g] = True
    return out


# ---------------------------------------------------------------------------------------------
# Stage 2: probing
# ---------------------------------------------------------------------------------------------
def prefill(model, ids):
    with torch.no_grad():
        out = model.model(input_ids=K._tensor(ids, model.device)[None, :], use_cache=True)
        return tuple((k.detach(), v.detach()) for k, v in out.past_key_values)


@torch.inference_mode()
def probe(model, tok, task, seed, data, mask):
    rows, spec, cands, queries = data["rows"], data["spec"], data["candidates"], data["queries"]
    inst = encode_instruction(tok, task, spec)
    enc = {i: encode_example(tok, rows[i]["input"], rows[i]["target"])[0] for i in cands}
    qenc = {i: encode_example(tok, rows[i]["input"])[0] for i in queries}
    rng = random.Random(f"p2d-probe/{task}/{seed}")
    perms = [rng.sample(cands, len(cands)) for _ in range(N_PERM)]
    qorder = rng.sample(queries, len(queries))
    qheads = [[REP * g + r for g in range(N_KV_HEADS) if mask[l, g] for r in range(REP)] for l in range(N_LAYERS)]
    rounds, start = [], clock()
    for p, perm in enumerate(perms):
        for b in range(0, len(perm), BLOCK):
            r = len(rounds)
            demo_ids = perm[b:b + BLOCK]
            q_ids = [qorder[(N_QUERY_PER_ROUND * r + j) % len(qorder)] for j in range(N_QUERY_PER_ROUND)]
            ids, spans = list(inst), []
            for i in demo_ids:
                spans.append((len(ids), len(ids) + len(enc[i])))
                ids.extend(enc[i])
            layers = prefill(model, ids)
            prefix = K.Prefix(layers, len(ids))
            weight = torch.zeros(len(demo_ids), dtype=torch.float64)
            correct = []
            for q in q_ids:
                text, _ = K.decode(model, tok, prefix, qenc[q], spec[2])
                correct.append(bool(score(task, rows[q]["input"], text, rows[q]["target"])[2]))
                x = K._tensor(qenc[q], model.device)[None, :]
                visible = torch.ones((1, len(ids) + x.shape[1]), dtype=torch.bool, device=model.device)
                out = K._forward(model, layers, len(ids), x, visible, attentions=True)
                assert out.attentions[0].shape[1:] == (N_Q_HEADS, x.shape[1], len(ids) + x.shape[1])
                mass = torch.zeros(len(ids), dtype=torch.float64, device=model.device)
                for l, heads in enumerate(qheads):
                    if heads:              # all query-token rows, selected heads, prefix columns
                        mass += out.attentions[l][0, heads, :, :len(ids)].double().sum(dim=(0, 1))
                for d, (s, e) in enumerate(spans):
                    weight[d] += mass[s:e].sum().item()
                del out
            weight /= len(q_ids)
            weight /= torch.tensor([e - s for s, e in spans], dtype=torch.float64)
            acc = sum(correct) / len(correct)
            rounds.append(dict(round=r, permutation=p, demo_ids=demo_ids, spans=spans, query_ids=q_ids,
                               query_correct=correct, accuracy=acc, weights=weight.tolist()))
    seconds = clock() - start
    products, accs, weights = ({i: [] for i in cands} for _ in range(3))
    for rd in rounds:
        for i, w in zip(rd["demo_ids"], rd["weights"]):
            products[i].append(rd["accuracy"] * w); accs[i].append(rd["accuracy"]); weights[i].append(w)
    assert all(len(v) == N_PERM for v in products.values())
    mean = lambda v: sum(v) / len(v)
    table = [dict(id=i, label=rows[i]["target"], p2d_score=mean(products[i]), accuracy_only=mean(accs[i]),
                  mean_weight=mean(weights[i]), appearances=len(products[i])) for i in cands]
    assert len({t["p2d_score"] for t in table}) > 1, "degenerate scores"
    usage = Counter(q for rd in rounds for q in rd["query_ids"])
    return dict(task=task, seed=seed, n_rounds=len(rounds), query_usage=dict(sorted(usage.items())),
                mean_round_accuracy=mean([rd["accuracy"] for rd in rounds]), seconds=seconds,
                candidates=table, rounds=rounds, mask_sha=sha(mask.int().tolist()),
                policy="10 seeded permutations x 8 blocks of 5; 3 rotating queries per round; "
                       "weight = sum over query-token rows, selected query heads and demo columns, "
                       "mean over queries, / demo token length; score = mean(round accuracy x weight)")


def top(table, key, k, rows=None, quota=None):
    ranked = sorted(table, key=lambda t: (-t[key], t["id"]))
    if quota is None:
        return [t["id"] for t in ranked[:k]]
    picked = []
    for label, n in quota.items():
        picked += [t["id"] for t in ranked if rows[t["id"]]["target"] == label][:n]
    assert len(picked) == k
    return picked


def prefixes(task, seed, variant, data, table):
    """Ordered demonstration IDs for every arm."""
    rows, cands = data["rows"], data["candidates"]
    if variant == "orig":
        a = list(data["historical"][seed])
        from refine import Selector
        kind = "classification" if task == "boolean_expressions" else "auto"
        sel = Selector([dict(id=str(i), input=rows[i]["input"], output=rows[i]["target"]) for i in cands], kind)
        f = [int(i) for i in sel.select(SHOTS, seed)["arms"]["D"]["ids"]]
        p2d = display_order(top(table, "p2d_score", SHOTS), seed)
        acc = display_order(top(table, "accuracy_only", SHOTS), seed)
        return dict(A=a, B=p2d, C=a, D=p2d, E=p2d, F=f, G=acc), dict(F_selector_kind=sel.kind)
    assert variant == "stress" and task == "boolean_expressions"
    quota = {"True": STRESS_TRUE, "False": SHOTS - STRESS_TRUE}
    draw = sorted(cands, key=lambda i: hashlib.sha256(json.dumps([seed, "stress-draw", str(i)]).encode()).digest())
    a = []
    for label, n in quota.items():
        a += [i for i in draw if rows[i]["target"] == label][:n]
    a = display_order(a, seed)
    p2d = display_order(top(table, "p2d_score", SHOTS, rows, quota), seed)
    acc = display_order(top(table, "accuracy_only", SHOTS, rows, quota), seed)
    return dict(A=a, B=p2d, C=a, D=p2d, E=p2d, G=acc), dict(quota=quota)


# ---------------------------------------------------------------------------------------------
# Stage 3: head-masked CT-KV (same operations and order as kit/bbh_eval/ctkv.py::fit, full cache)
# ---------------------------------------------------------------------------------------------
def fit_masked(model, inst, demos, mask, *, steps, optimizer_seed, eos_ids, newline_ids,
               checkpoint_steps=(), on_checkpoint=None):
    terminators = set(eos_ids) | set(newline_ids)
    parts = [K._targets(d, terminators) for d in demos]
    ids, owner = list(inst), [-1] * len(inst)
    for i, (tokens, _, _) in enumerate(parts):
        ids.extend(tokens)
        owner.extend([i] * len(tokens))
    assert len(ids) + max(e - 1 for _, _, e in parts) <= model.config.max_position_embeddings
    model.eval().requires_grad_(False)
    device = next(model.parameters()).device
    torch.cuda.reset_peak_memory_stats(device)
    eval_seconds = 0.0
    start = clock()
    owner = K._tensor(owner, device)
    layers = prefill(model, ids)
    prefill_seconds = clock() - start
    initial = [(k.clone(), v.clone()) for k, v in layers]
    prefix = K.Prefix(layers, len(ids))
    params = [x for layer in layers for x in layer]
    gates = None if mask is None else [mask[l].to(device=device, dtype=layers[l][0].dtype).view(1, -1, 1, 1)
                                       for l in range(len(layers))]

    def checkpoint(step):
        nonlocal eval_seconds
        if step in checkpoint_steps:
            t = clock()
            with torch.inference_mode():
                on_checkpoint(step, prefix)
            eval_seconds += clock() - t

    checkpoint(0)
    adapt_peak_before = torch.cuda.max_memory_allocated(device)
    for p in params:
        p.requires_grad_(True)
    optimizer = torch.optim.Adam(params, lr=0.001, foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    rng = torch.Generator().manual_seed(optimizer_seed)
    labels_per_step = sum(e - q for _, q, e in parts)
    losses, grad_norms = [], []
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        order = torch.randperm(len(demos), generator=rng).tolist()
        total = torch.zeros((), dtype=torch.float32, device=device)
        for begin in range(0, len(demos), 2):
            loss = K._loss(model, prefix, owner, order[begin:begin + 2], demos, terminators, rng)
            loss = loss / labels_per_step
            loss.backward()
            total += loss.detach()
            del loss
        if gates is not None:              # before clipping: frozen heads do not enter the norm
            for (k, v), gate in zip(layers, gates):
                k.grad.mul_(gate)
                v.grad.mul_(gate)
        grad_norms.append(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
        optimizer.step()
        scheduler.step()
        losses.append(total.item())
        checkpoint(step)
    optimizer.zero_grad(set_to_none=True)
    del optimizer, scheduler
    for p in params:
        p.requires_grad_(False)
    total_seconds = clock() - start
    with torch.inference_mode():
        frozen_ok, moved, k_sq, v_sq = True, 0, 0.0, 0.0
        for l, ((k0, v0), (k1, v1)) in enumerate(zip(initial, layers)):
            for g in range(k0.shape[1]):
                same = torch.equal(k0[:, g], k1[:, g]) and torch.equal(v0[:, g], v1[:, g])
                if mask is not None and not mask[l, g]:
                    frozen_ok &= same
                else:
                    moved += not same
            k_sq += (k1.float() - k0.float()).pow(2).sum().item()
            v_sq += (v1.float() - v0.float()).pow(2).sum().item()
    n_train = N_LAYERS * N_KV_HEADS if mask is None else int(mask.sum())
    per_head = layers[0][0][0, 0].numel() * 2
    meta = dict(steps=steps, optimizer_seed=optimizer_seed, loss_per_step=losses, grad_norm_per_step=grad_norms,
                n_prefix_tokens=len(ids), n_instruction_tokens=len(inst), trainable_kv_heads=n_train,
                trainable_numel=n_train * per_head, frozen_bitwise_equal=bool(frozen_ok),
                trainable_heads_changed=int(moved), update_l2=dict(key=k_sq ** .5, value=v_sq ** .5),
                seconds=dict(prefill=prefill_seconds, adaptation=total_seconds - eval_seconds,
                             checkpoint_evaluation=eval_seconds),
                peak_gpu_bytes=torch.cuda.max_memory_allocated(device), peak_gpu_bytes_after_step0_eval=adapt_peak_before,
                cache_bytes=sum(x.numel() * x.element_size() for x in params))
    assert frozen_ok, "a frozen head changed"
    assert moved == n_train, f"{n_train - moved} trainable heads did not move"
    return prefix, meta


def test_questions(tok, data, inst, demos, demo_ids, limit):
    rows, spec = data["rows"], data["spec"]
    prefix_ids = inst + [t for tokens, _, _ in demos for t in tokens]
    text = f"{spec[0]} {spec[1]}\n\n" + "".join(f"Q: {rows[i]['input']}\nA: {rows[i]['target']}\n\n" for i in demo_ids)
    out = []
    for i in data["test"]:
        q = rows[i]["input"]
        ids = encode_example(tok, q)[0]
        direct = [tok.bos_token_id] + tok.encode(text + f"Q: {q}\nA:", add_special_tokens=False)
        assert prefix_ids + ids == direct, f"tokenization changed across the prompt boundary for row {i}"
        assert len(direct) + spec[2] <= limit
        out.append((i, q, ids, rows[i]["target"]))
    return out, hashlib.sha256(text.encode()).hexdigest()


def run_fit(model, tok, task, data, demo_ids, mask, optimizer_seed=0):
    rows, spec = data["rows"], data["spec"]
    assert len(demo_ids) == SHOTS == len(set(demo_ids)) and set(demo_ids) <= set(data["candidates"])
    assert not set(demo_ids) & set(data["test"]) and not set(demo_ids) & set(data["queries"])
    inst = encode_instruction(tok, task, spec)
    demos = [encode_example(tok, rows[i]["input"], rows[i]["target"]) for i in demo_ids]
    test, prefix_sha = test_questions(tok, data, inst, demos, demo_ids, model.config.max_position_embeddings)
    eos, newline = stop_ids(model, tok)
    checkpoints = {}

    def evaluate(step, cache):
        t = clock()
        records = worker.evaluate(task, spec[1], test, lambda ids: K.decode(model, tok, cache, ids, spec[2]))
        entry = dict(scores=worker.scores(task, records), rows=records, seconds=clock() - t)
        if step == 0:                      # fingerprints for the shared-prefix step-zero check
            h = hashlib.sha256()
            for k, v in cache.layers:
                h.update(k.float().cpu().numpy().tobytes()); h.update(v.float().cpu().numpy().tobytes())
            x = K._tensor(test[0][2], model.device)[None, :]
            visible = torch.ones((1, cache.layers[0][0].shape[2] + x.shape[1]), dtype=torch.bool, device=model.device)
            hidden = K._forward(model, cache.layers, cache.original_length, x, visible).last_hidden_state
            logits = model.lm_head(hidden[:, -1]).float().cpu().numpy()
            entry.update(cache_sha256=h.hexdigest(), first_query_logits_sha256=hashlib.sha256(logits.tobytes()).hexdigest())
        checkpoints[str(step)] = entry

    prefix, meta = fit_masked(model, inst, demos, mask, steps=STEPS, optimizer_seed=optimizer_seed,
                              eos_ids=eos, newline_ids=newline, checkpoint_steps=CHECKPOINTS, on_checkpoint=evaluate)
    labels = Counter(rows[i]["target"] for i in demo_ids)
    return dict(task=task, demo_ids=list(demo_ids), demo_label_counts=dict(sorted(labels.items())),
                prompt_prefix_sha256=prefix_sha, mask=None if mask is None else mask.int().tolist(),
                test_ids=data["test"], fit=meta, checkpoints=checkpoints)


def equivalence(model, tok):
    """All-heads mask vs the reference fit, plus the reference's own run-to-run difference."""
    task, data = "boolean_expressions", task_data("boolean_expressions")
    rows, spec = data["rows"], data["spec"]
    ids = data["historical"][0]
    inst = encode_instruction(tok, task, spec)
    demos = [encode_example(tok, rows[i]["input"], rows[i]["target"]) for i in ids]
    eos, newline = stop_ids(model, tok)

    def reference():
        prefix, _ = K.fit(model, inst, demos, method="full", budget=1.0, steps=STEPS, microbatch=2,
                          optimizer_seed=0, selection_seed=0, eos_ids=eos, newline_ids=newline)
        return prefix

    def mine(mask):
        return fit_masked(model, inst, demos, mask, steps=STEPS, optimizer_seed=0, eos_ids=eos, newline_ids=newline)[0]

    def compare(a, b):
        diffs = [max((ka.float() - kb.float()).abs().max().item(), (va.float() - vb.float()).abs().max().item())
                 for (ka, va), (kb, vb) in zip(a.layers, b.layers)]
        equal = all(torch.equal(ka, kb) and torch.equal(va, vb) for (ka, va), (kb, vb) in zip(a.layers, b.layers))
        return dict(bitwise_equal=equal, max_abs_difference=max(diffs))

    ref1, ref2 = reference(), reference()
    ones = torch.ones(N_LAYERS, N_KV_HEADS, dtype=torch.bool)
    result = dict(reference_vs_reference=compare(ref1, ref2),
                  all_heads_mask_vs_reference=compare(mine(ones), ref1),
                  no_mask_vs_reference=compare(mine(None), ref1),
                  all_heads_mask_vs_all_heads_mask=compare(mine(ones), mine(ones)),
                  setting="boolean_expressions, historical seed 0 prefix, 16 steps, optimizer seed 0", env=env_meta(model))
    write_json(ROOT / "checks" / "full_mask_equivalence.json", result)
    print(json.dumps(result, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["equiv", "run"])
    ap.add_argument("--task")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--arms", nargs="+", default=list("ABCDEFG"))
    ap.add_argument("--variant", default="orig", choices=["orig", "stress"])
    args = ap.parse_args()
    tok, model = load_model()
    fingerprint = model_fingerprint(model)
    if args.phase == "equiv":
        return equivalence(model, tok)
    task, variant = args.task, args.variant
    data = task_data(task)
    heads, mask = load_heads(task)
    assert heads["base_qkv_fingerprint"] == fingerprint, "model is not the untouched base"
    assert heads["candidates"] == data["candidates"] and heads["queries"] == data["queries"]
    for seed in args.seeds:
        probe_path = ROOT / "probe" / task / f"s{seed}.json"
        if not probe_path.exists():
            result = probe(model, tok, task, seed, data, mask)
            write_json(probe_path, result)
            print(f"probe {task} s{seed}: {result['seconds']:.1f}s, mean round accuracy "
                  f"{result['mean_round_accuracy']:.3f}", flush=True)
        ranking = json.loads(probe_path.read_text())
        assert ranking["mask_sha"] == sha(mask.int().tolist())
        arms, note = prefixes(task, seed, variant, data, ranking["candidates"])
        out_dir = ROOT / "runs" / variant / task / f"s{seed}"
        write_json(out_dir / "prefixes.json", dict(task=task, seed=seed, variant=variant, arms=arms, note=note,
                   labels={a: [data["rows"][i]["target"] for i in ids] for a, ids in arms.items()}))
        for arm in args.arms:
            if arm not in arms:
                continue
            jobs = {"A": [("A", None)], "B": [("B", None)], "F": [("F", None)], "G": [("G", None)],
                    "C": [("C", mask)], "D": [("D", mask)],
                    "E": [(f"E_m{m}", random_mask(mask, m, task)) for m in MASK_SEEDS]}[arm]
            for name, m in jobs:
                path = out_dir / f"{name}.json"
                if path.exists():
                    continue
                result = run_fit(model, tok, task, data, arms[arm], m)
                result.update(arm=arm, name=name, seed=seed, variant=variant, env=env_meta(model),
                              base_qkv_fingerprint=fingerprint,
                              overlap_with_H=None if m is None else int((m & mask).sum()))
                write_json(path, result)
                acc = {s: round(100 * c["scores"]["accuracy"], 1) for s, c in result["checkpoints"].items()}
                print(f"{variant} {task} s{seed} {name}: acc by step {acc}  adapt "
                      f"{result['fit']['seconds']['adaptation']:.1f}s", flush=True)
    assert model_fingerprint(model) == fingerprint


if __name__ == "__main__":
    main()
