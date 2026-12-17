"""P2D -> CT-KV transfer to NLP-LR (GPT-2 Large), protocol.md step 3. Selector settings frozen from the BBH pilot.

Per task: proxy (20 full-batch AdamW steps on the candidates, all parameters, FP32) -> W1 head scores -> top 10%
of the 720 heads (each GPT-2 head owns its K/V). Per demo seed: probing (5 demos + 3 queries per round) ->
P2D ranking -> arms A-E and G with the production NLP-LR CT-KV update (stage3_nlplr.run_job: prefill,
leave-one-out + 5% token dropout, full-batch AdamW 1e-3, cosine over 200 steps, clip 1.0, option scoring).

Usage (from context-tuning/):
  .venv/bin/python ../experiments/ctkv_p2d_pilot/p2d_nlplr.py --tasks T [T ...] [--seeds 1000 1001 1002]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from _paths import RESULTS, use  # noqa: E402

use("ctkv_accuracy_study", "ctkv_stage3_round1")

import argparse
import functools
import hashlib
import json
import math
import os
import random
import tempfile
import time
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

import data_utils  # noqa: E402

_tokenize = data_utils.tokenize


@functools.lru_cache(maxsize=None)
def _cached(text, tokenizer):
    return _tokenize(text, tokenizer)


data_utils.tokenize = lambda text, tokenizer: _cached(text, tokenizer)   # same ids; tensors are never mutated

import study_nlplr_jobs as J  # noqa: E402
from data_utils import GSDataset, collate_fn_gs, parse_pairs  # noqa: E402
from stage3_nlplr import load_model, rng_state, set_rng_state  # noqa: E402
from study_nlplr import LR, TOKEN_DROPOUT, build_eval, evaluate, is_classification, load_tests, set_all_seeds  # noqa: E402
from transformers import GPT2LMHeadModel  # noqa: E402

OUT = RESULTS / "ctkv_p2d_pilot" / "transfer"
STAGE1_JOBS = OUT.parents[1] / "ctkv_refinement" / "nlplr_jobs.jsonl"
SEEDS = (1000, 1001, 1002)
QUERY_SEED = 4705
N_QUERIES = 10
SHOTS = 16
N_LAYERS, N_HEADS, HEAD_DIM, D_MODEL = 36, 20, 64, 1280
N_SELECT = 72                       # 10% of 720 heads
MASK_SEEDS = (11, 23)
T = 200
CHECKPOINTS = (0, 100, 200)
# Stage 1 (paper recipe, as in the BBH pilot)
PROXY_STEPS, PEAK_LR, WD, WARMUP, FLOOR, TAU, PROXY_SEED = 20, 2e-5, 0.1, 2, 0.1, 0.1, 4705
# Stage 2 (as in the BBH pilot)
BLOCK, N_PERM, N_QUERY_PER_ROUND = 5, 10, 3
MIN_TEST_COVERAGE = 0.9


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(obj, f, allow_nan=False)
    os.replace(f.name, path)


def strip(d):
    return {k: d[k] for k in ("input", "output", "options")}


def display_order(ids, seed):
    return sorted(ids, key=lambda i: hashlib.sha256(json.dumps([seed, "display", str(i)]).encode()).digest())


def task_data(task):
    pool = {d["pool_id"]: d for d in J.pool(task)}
    hist = {}
    for line in open(STAGE1_JOBS):
        j = json.loads(line)
        if j["task"] == task and j["meta"]["arm"] == "A" and j["meta"]["seed"] in SEEDS:
            ids = [d["pool_id"] for d in j["demos"]]
            assert len(ids) == SHOTS and all(strip(pool[i]) == strip(d) for i, d in zip(ids, j["demos"]))
            hist[j["meta"]["seed"]] = ids
    assert sorted(hist) == list(SEEDS)
    used = set().union(*map(set, hist.values()))
    remainder = sorted(set(pool) - used)
    queries = sorted(random.Random(QUERY_SEED).sample(remainder, N_QUERIES))
    candidates = sorted(set(pool) - set(queries))
    tests = load_tests(task)
    test_inputs = {t["input"] for _, t in tests}
    assert used <= set(candidates) and not {pool[i]["input"] for i in pool} & test_inputs
    assert len({pool[i]["input"] for i in pool}) == len(pool)
    return dict(pool=pool, historical=hist, queries=queries, candidates=candidates, tests=tests)


# ---------------------------------------------------------------------------------------------
# Stage 1: proxy and head scores
# ---------------------------------------------------------------------------------------------
def lr_at(step):
    if step <= WARMUP:
        return PEAK_LR * step / WARMUP
    progress = (step - WARMUP) / max(1, PROXY_STEPS - WARMUP)
    return PEAK_LR * (FLOOR + (1 - FLOOR) * 0.5 * (1 + math.cos(math.pi * progress)))


def signatures(model):
    """[layers, heads, D_MODEL * HEAD_DIM] float64: softmax(flatten(Wq (Wk^T Wv)) / TAU), GPT-2 Conv1D layout.

    c_attn.weight is [in, 3 * out] (y = x W + b): columns 0..1279 are Q, 1280..2559 K, 2560..3839 V; head h owns
    columns h*64..(h+1)*64 of each block, so a column block is already [model_dim, head_dim]."""
    out = []
    for block in model.transformer.h:
        w = block.attn.c_attn.weight.detach().double()
        assert w.shape == (D_MODEL, 3 * D_MODEL)
        q, k, v = (w[:, i * D_MODEL:(i + 1) * D_MODEL].reshape(D_MODEL, N_HEADS, HEAD_DIM).permute(1, 0, 2) for i in range(3))
        m = q @ (k.transpose(1, 2) @ v)                     # [heads, model_dim, head_dim]
        out.append(torch.softmax(m.flatten(1) / TAU, dim=1))
    return torch.stack(out)


def proxy_heads(task, data, proxy, base_state, base_sig, tokenizer):
    path = OUT / "proxy" / f"{task}.json"
    if path.exists():
        return json.loads(path.read_text())
    start = clock()
    proxy.load_state_dict(base_state)
    proxy.train()                                           # dropout probabilities are all zero in the config
    delim = data_utils.tokenize(" ", tokenizer)
    examples = []
    for i in data["candidates"]:
        ids, _, labels = parse_pairs(pairs=[strip(data["pool"][i])], tokenizer=tokenizer, delimiter_token_id=delim,
                                     is_train=True)[:3]
        examples.append((ids, labels))
    n_answer = sum(int((l != -100).sum()) for _, l in examples)
    decay = [p for p in proxy.parameters() if p.ndim >= 2]
    plain = [p for p in proxy.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=WD), dict(params=plain, weight_decay=0.0)],
                            lr=PEAK_LR, betas=(0.9, 0.999), eps=1e-8)
    torch.manual_seed(PROXY_SEED)

    def full_loss(backward):
        total = 0.0
        for b in range(0, len(examples), 8):
            chunk = examples[b:b + 8]
            ids = torch.nn.utils.rnn.pad_sequence([e[0] for e in chunk], batch_first=True, padding_value=tokenizer.pad_token_id).cuda()
            labels = torch.nn.utils.rnn.pad_sequence([e[1] for e in chunk], batch_first=True, padding_value=-100).cuda()
            mask = torch.nn.utils.rnn.pad_sequence([torch.ones_like(e[0]) for e in chunk], batch_first=True).cuda()
            logits = proxy(input_ids=ids, attention_mask=mask).logits
            loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                                                     labels[:, 1:].reshape(-1), ignore_index=-100, reduction="sum") / n_answer
            if backward:
                loss.backward()
            total += loss.item()
        return total

    losses = []
    for step in range(1, PROXY_STEPS + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        losses.append(full_loss(True))
        opt.step()
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        final = full_loss(False)
        train_s = clock() - start
        t = clock()
        sig = signatures(proxy)
        scores = (base_sig - sig).cumsum(-1)[..., :-1].abs().sum(-1)        # W1, unit-spaced flattened index
        score_s = clock() - t
    del opt
    flat = scores.flatten()
    chosen = torch.argsort(flat, descending=True, stable=True)[:N_SELECT]
    mask = torch.zeros(N_LAYERS * N_HEADS, dtype=torch.bool)
    mask[chosen.cpu()] = True
    mask = mask.view(N_LAYERS, N_HEADS)
    res = dict(task=task, n_candidates=len(examples), n_answer_tokens=n_answer, loss_per_step=losses, final_loss=final,
               config=dict(steps=PROXY_STEPS, peak_lr=PEAK_LR, weight_decay=WD, warmup_steps=WARMUP, floor=FLOOR,
                           betas=[0.9, 0.999], tau=TAU, seed=PROXY_SEED, precision="fp32", microbatch=8,
                           loss="sum of answer-token CE over all candidates / number of answer tokens (zero-shot format)"),
               head_scores=scores.cpu().tolist(), mask=mask.int().tolist(),
               selected_per_layer=mask.sum(1).tolist(), seconds=dict(proxy_training=train_s, head_scoring=score_s),
               peak_gpu_bytes=torch.cuda.max_memory_allocated())
    write_json(path, res)
    return res


def random_mask(mask, mask_seed, task):
    rng = random.Random(f"p2d-random-heads/{task}/{mask_seed}")
    out = torch.zeros_like(mask)
    for layer in range(N_LAYERS):
        for h in rng.sample(range(N_HEADS), int(mask[layer].sum())):
            out[layer, h] = True
    return out


# ---------------------------------------------------------------------------------------------
# Stage 2: probing
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def probe(model, tokenizer, task, seed, data, mask):
    path = OUT / "probe" / f"{task}_s{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    pool, cands, queries = data["pool"], data["candidates"], data["queries"]
    rng = random.Random(f"p2d-probe/{task}/{seed}")
    perms = [rng.sample(cands, len(cands)) for _ in range(N_PERM)]
    qorder = rng.sample(queries, len(queries))
    heads = [[h for h in range(N_HEADS) if mask[l, h]] for l in range(N_LAYERS)]
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id
    rounds, skipped, start = [], 0, clock()
    for p, perm in enumerate(perms):
        padded = perm + perm[:(-len(perm)) % BLOCK]          # wrap so every round has BLOCK demonstrations
        for b in range(0, len(padded), BLOCK):
            r = len(rounds)
            demo_ids = padded[b:b + BLOCK]
            demos = [strip(pool[i]) for i in demo_ids]
            q_ids = [qorder[(N_QUERY_PER_ROUND * r + j) % len(qorder)] for j in range(N_QUERY_PER_ROUND)]
            weight = torch.zeros(len(demo_ids), dtype=torch.float64)
            correct, kv, lengths = [], None, None
            for q in q_ids:
                prefix_ids, starts, items = build_eval(tokenizer, demos, [(q, pool[q])])
                if not items:                                 # prompt longer than the context window
                    skipped += 1
                    continue
                P = int(prefix_ids.shape[0])
                if kv is None:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        kv = model(input_ids=prefix_ids[None].to(device)).past_key_values
                    kv = tuple((k.to(torch.bfloat16), v.to(torch.bfloat16)) for k, v in kv)
                    bounds = list(starts) + [P]
                    lengths = [bounds[i + 1] - bounds[i] for i in range(len(demo_ids))]
                _, rows = evaluate(model, kv, P, items, pad_id, task)
                correct.append(rows[0][1] == rows[0][2])
                gold = next(x for x in items if x["option"] == pool[q]["output"])
                n_in = int((gold["gen_label_ids"] == -100).sum())
                ids = torch.cat([prefix_ids, gold["gen_input_ids"][:n_in]])[None].to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    att = model(input_ids=ids, output_attentions=True).attentions
                assert att[0].shape == (1, N_HEADS, P + n_in, P + n_in)
                mass = torch.zeros(P, dtype=torch.float64, device=device)
                for l, hs in enumerate(heads):
                    if hs:                                    # query-token rows, selected heads, prefix columns
                        mass += att[l][0, hs, P:, :P].double().sum(dim=(0, 1))
                for d in range(len(demo_ids)):
                    weight[d] += mass[bounds[d]:bounds[d + 1]].sum().item()
                del att
            if not correct:
                rounds.append(dict(round=r, permutation=p, demo_ids=demo_ids, query_ids=q_ids, usable=False))
                continue
            weight /= len(correct)
            weight /= torch.tensor(lengths, dtype=torch.float64)
            rounds.append(dict(round=r, permutation=p, demo_ids=demo_ids, query_ids=q_ids, usable=True,
                               query_correct=correct, accuracy=sum(correct) / len(correct), weights=weight.tolist()))
    seconds = clock() - start
    products, accs, weights = ({i: [] for i in cands} for _ in range(3))
    for rd in rounds:
        if rd["usable"]:
            for i, w in zip(rd["demo_ids"], rd["weights"]):
                products[i].append(rd["accuracy"] * w); accs[i].append(rd["accuracy"]); weights[i].append(w)
    mean = lambda v: sum(v) / len(v) if v else 0.0
    table = [dict(id=i, label=pool[i]["output"], p2d_score=mean(products[i]), accuracy_only=mean(accs[i]),
                  mean_weight=mean(weights[i]), appearances=len(products[i])) for i in cands]
    assert len({t["p2d_score"] for t in table}) > 1, "degenerate scores"
    usable = [rd for rd in rounds if rd["usable"]]
    res = dict(task=task, seed=seed, n_rounds=len(rounds), n_usable_rounds=len(usable), skipped_queries=skipped,
               mean_round_accuracy=mean([rd["accuracy"] for rd in usable]), seconds=seconds, candidates=table,
               rounds=rounds)
    write_json(path, res)
    return res


def top(table, key):
    return [t["id"] for t in sorted(table, key=lambda t: (-t[key], t["id"]))[:SHOTS]]


# ---------------------------------------------------------------------------------------------
# Stage 3: head-masked CT-KV (stage3_nlplr.run_job trajectory with a gradient gate before clipping)
# ---------------------------------------------------------------------------------------------
_eval_cache = {}


def fit_eval(tokenizer, data, ids):
    """Prefix/test items for a demo list; drop trailing demos until >= 90% of the tests fit in 1024 tokens."""
    ids = list(ids)
    while True:
        key = tuple(ids)
        if key not in _eval_cache:
            try:
                out = build_eval(tokenizer, [strip(data["pool"][i]) for i in ids], data["tests"])
            except ValueError:
                out = None
            _eval_cache[key] = out
        out = _eval_cache[key]
        if out is not None and len({x["test_id"] for x in out[2]}) >= MIN_TEST_COVERAGE * len(data["tests"]):
            return ids, out
        ids = ids[:-1]
        assert ids


def run_fit(model, tokenizer, task, data, demo_ids, mask, step0):
    set_all_seeds(0)
    demo_ids, (prefix_ids, starts, items) = fit_eval(tokenizer, data, demo_ids)
    demos = [strip(data["pool"][i]) for i in demo_ids]
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id
    P = int(prefix_ids.shape[0])
    torch.cuda.reset_peak_memory_stats()
    start = clock()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        kv = model(input_ids=prefix_ids.unsqueeze(0).to(device)).past_key_values
    kv = tuple((k.detach().to(torch.bfloat16).clone(), v.detach().to(torch.bfloat16).clone()) for k, v in kv)
    prefill_s = clock() - start
    c0 = tuple((k.clone(), v.clone()) for k, v in kv)
    eval_s, checkpoints = 0.0, {}

    def score(step):
        nonlocal eval_s
        t = clock()
        key = tuple(demo_ids)
        if step == 0 and key in step0:                        # same prefix, same deterministic forward
            checkpoints["0"] = step0[key]
            return
        sc, rows = evaluate(model, kv, P, items, pad_id, task)
        checkpoints[str(step)] = dict(score=sc, accuracy=float(np.mean([r[1] == r[2] for r in rows])), rows=rows,
                                      seconds=clock() - t)
        if step == 0:
            step0[key] = checkpoints["0"]
        eval_s += clock() - t

    score(0)
    params = [x for layer in kv for x in layer]
    for p in params:
        p.requires_grad_(True)
    gates = None if mask is None else [mask[l].to(device=device, dtype=kv[l][0].dtype).view(1, -1, 1, 1)
                                       for l in range(N_LAYERS)]
    gs = GSDataset(demonstration_pairs={i: p for i, p in enumerate(demos)}, tokenizer=tokenizer, pad_side="right",
                   past_kv_len=P)
    batch_size = len(gs)
    loader = DataLoader(gs, batch_size=batch_size, shuffle=True, collate_fn=partial(collate_fn_gs, dataset=gs),
                        drop_last=False, num_workers=0)
    optim = torch.optim.AdamW([{"params": params, "lr": LR}], weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(optim, num_warmup_steps=0, num_training_steps=T)
    model.train()
    kv_len = kv[0][0].shape[2]
    losses = []
    for step in range(1, T + 1):
        step_loss = 0.0
        for batch in loader:
            ids = batch["input_ids"].to(device)
            amask = batch["attention_mask"].to(device)
            labels = batch["label_ids"].to(device)
            bs = ids.shape[0]
            kv_mask = torch.ones((bs, kv_len), device=device, dtype=torch.int64)
            bkv = tuple((k.expand(bs, -1, -1, -1), v.expand(bs, -1, -1, -1)) for k, v in kv)
            for b, idx in enumerate(batch["example_idx"]):
                s = starts[idx]
                e = starts[idx + 1] if idx < len(starts) - 1 else kv_len
                kv_mask[b, s:e] = 0
            if TOKEN_DROPOUT:
                drop = (torch.rand_like(kv_mask, dtype=torch.float) > TOKEN_DROPOUT).float()
                kv_mask = (kv_mask * drop).long()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pos = torch.zeros((bs, ids.shape[1]), device=device, dtype=torch.int64)
                for row, n in zip(pos, amask.sum(1)):
                    row[:n] = torch.arange(P, P + n, device=device)
                embeds = model.transformer.wte(ids)
                full_mask = torch.cat([kv_mask, amask], dim=1)
                out = model(inputs_embeds=embeds, attention_mask=full_mask, labels=labels, use_cache=True,
                            past_key_values=bkv, position_ids=pos)
                loss = out.loss * bs / batch_size
            loss.backward()
            step_loss += loss.item()
            del out
        losses.append(step_loss)
        if gates is not None:                                 # before clipping: frozen heads do not enter the norm
            for (k, v), gate in zip(kv, gates):
                k.grad.mul_(gate)
                v.grad.mul_(gate)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optim.step()
        sched.step()
        optim.zero_grad()
        if step in CHECKPOINTS:
            st, was_training = rng_state(), model.training
            model.eval()
            for p in params:
                p.requires_grad_(False)
            score(step)
            for p in params:
                p.requires_grad_(True)
            model.train(was_training)
            set_rng_state(st)
    model.eval()
    for p in params:
        p.requires_grad_(False)
    total_s = clock() - start
    del optim, sched
    with torch.no_grad():
        frozen_ok, moved, k_sq, v_sq = True, 0, 0.0, 0.0
        for l, ((k0, v0), (k1, v1)) in enumerate(zip(c0, kv)):
            same = ((k0 == k1).flatten(2).all(-1) & (v0 == v1).flatten(2).all(-1))[0]      # per head
            if mask is not None:
                frozen_ok &= bool(same[~mask[l].to(device)].all())
                moved += int((~same[mask[l].to(device)]).sum())
            else:
                moved += int((~same).sum())
            k_sq += (k1.float() - k0.float()).pow(2).sum().item()
            v_sq += (v1.float() - v0.float()).pow(2).sum().item()
    n_train = N_LAYERS * N_HEADS if mask is None else int(mask.sum())
    assert frozen_ok, "a frozen head changed"
    assert moved == n_train, f"{n_train - moved} trainable heads did not move"
    return dict(task=task, demo_ids=demo_ids, n_shots=len(demo_ids), demo_labels=[d["output"] for d in demos],
                mask=None if mask is None else mask.int().tolist(), n_test=len({x["test_id"] for x in items}),
                prefix_len=P, checkpoints=checkpoints,
                fit=dict(steps=T, trainable_heads=n_train, frozen_bitwise_equal=True, trainable_heads_changed=moved,
                         update_l2=dict(key=k_sq ** .5, value=v_sq ** .5), loss_first=losses[0], loss_last=losses[-1],
                         seconds=dict(prefill=prefill_s, adaptation=total_s - eval_s, evaluation=eval_s),
                         peak_gpu_bytes=torch.cuda.max_memory_allocated()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    a = ap.parse_args()
    model, tokenizer = load_model()
    proxy = GPT2LMHeadModel.from_pretrained("openai-community/gpt2-large", config=model.config,
                                            torch_dtype=torch.float32, cache_dir="./.cache").cuda()
    base_state = {k: v.detach().cpu().clone() for k, v in proxy.state_dict().items()}
    with torch.no_grad():
        base_sig = signatures(proxy)
    for task in a.tasks:
        data = task_data(task)
        _eval_cache.clear()
        heads = proxy_heads(task, data, proxy, base_state, base_sig, tokenizer)
        mask = torch.tensor(heads["mask"], dtype=torch.bool)
        assert mask.shape == (N_LAYERS, N_HEADS) and int(mask.sum()) == N_SELECT
        print(f"{task}: pool {len(data['pool'])}, candidates {len(data['candidates'])}, tests {len(data['tests'])}; "
              f"proxy loss {heads['loss_per_step'][0]:.3f} -> {heads['final_loss']:.3f}; "
              f"per layer {heads['selected_per_layer']}", flush=True)
        for seed in a.seeds:
            pr = probe(model, tokenizer, task, seed, data, mask)
            hist = data["historical"][seed]
            p2d = display_order(top(pr["candidates"], "p2d_score"), seed)
            acc = display_order(top(pr["candidates"], "accuracy_only"), seed)
            plan = [("A", hist, None), ("B", p2d, None), ("C", hist, mask), ("D", p2d, mask)]
            plan += [(f"E_m{m}", p2d, random_mask(mask, m, task)) for m in MASK_SEEDS]
            plan += [("G", acc, None)]
            step0, line = {}, []
            for name, ids, m in plan:
                path = OUT / "runs" / task / f"s{seed}" / f"{name}.json"
                if path.exists():
                    continue
                res = run_fit(model, tokenizer, task, data, ids, m, step0)
                res.update(name=name, arm=name[0], seed=seed, queries=data["queries"],
                           overlap_with_H=None if m is None else int((m & mask).sum()))
                write_json(path, res)
                line.append(f"{name} {100 * res['checkpoints']['0']['accuracy']:.1f}->{100 * res['checkpoints'][str(T)]['accuracy']:.1f}")
            print(f"  s{seed} probe acc {pr['mean_round_accuracy']:.3f} ({pr['seconds']:.0f}s) | " + " | ".join(line), flush=True)


if __name__ == "__main__":
    main()
