"""Stage 2 r = 1 equivalence and mask checks for BBH (Llama 3 8B Instruct, GQA 32 query / 8 KV heads).

On the initial cache of one job: candidate logits and greedy predictions on all eval questions under prod (SDPA) vs
dense (diagnostic r = 1) vs topk r = 1; the KV gradient of one training microbatch (same leave-one-out + dropout
draw) under the three; then under topk / fixed / random at r = .75 and .5: zero probability on non-selected,
leave-one-out or dropped demo positions, the access ratio, instruction positions always kept, and causality.
Usage (from experiments/): python -m ctkv_study.stage2_check JOBS.jsonl JOB_ID --out OUT.json
"""
import argparse
import json


def main():
    import torch
    from bbh_eval import ctkv as K
    import ctkv_sparse as SP
    from ctkv_study.common import load_manifest
    from ctkv_study.stage2 import load_model, prepare, first_token
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("id")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    job = {j["id"]: j for j in map(json.loads, open(a.jobs))}[a.id]
    model, tok = load_model()
    x = prepare(job, model, tok, {"manifest": load_manifest()})
    dev = "cuda"
    owner = K._tensor(x["owner"], dev)
    with torch.no_grad():
        out = model.model(input_ids=K._tensor(x["ids"], dev)[None, :], use_cache=True)
        layers = tuple((k.detach(), v.detach()) for k, v in out.past_key_values)
    fixed = K._attention_scores(model, layers, owner, x["demos"], x["terminators"])
    P = len(x["ids"])
    SP.configure(P, owner >= 0, owner=owner, n_demos=len(x["demos"]), fixed_score=fixed, mask_seed=0)
    cand = [first_token(tok, c) for c in ("True", "False")]
    res = dict(id=a.id, P=P, n_instruction=len(x["inst"]))
    logits = {}
    for mode in ("prod", "dense", "topk"):
        rows = []
        with torch.inference_mode(), SP.sparse(mode, 1.0, check=True):
            SP.STATE.reset_stats()
            for _, _, qids, _ in x["questions"]:
                q = K._tensor(qids, dev)[None, :]
                o = model.model(input_ids=q, past_key_values=K._cache(layers, 1), use_cache=True,
                                position_ids=K._positions(1, q.shape[1], P, dev))
                lg = model.lm_head(o.last_hidden_state[:, -1, :])[0].float()
                rows.append(torch.stack([lg[cand[0]], lg[cand[1]], lg.max(), lg.argmax().float()]))
            if mode != "prod":
                res[f"violations_{mode}"] = SP.STATE.stats()["violations"]
        logits[mode] = torch.stack(rows)
    for m in ("dense", "topk"):
        d = (logits[m][:, :2] - logits["prod"][:, :2]).abs()
        res[f"cand_logit_maxabs_{m}_vs_prod"] = float(d.max())
        res[f"cand_logit_meanabs_{m}_vs_prod"] = float(d.mean())
        res[f"argmax_flips_{m}_vs_prod"] = int((logits[m][:, 3] != logits["prod"][:, 3]).sum())
        res[f"TF_flips_{m}_vs_prod"] = int(((logits[m][:, 0] > logits[m][:, 1]) !=
                                            (logits["prod"][:, 0] > logits["prod"][:, 1])).sum())
    res["topk1_vs_dense_maxabs"] = float((logits["topk"] - logits["dense"]).abs().max())
    prefix = K.Prefix(layers, P)
    grads = {}
    for mode in ("prod", "dense", "topk"):
        params = [p.detach().clone().requires_grad_(True) for l in layers for p in l]
        pre = K.Prefix(tuple((params[2 * i], params[2 * i + 1]) for i in range(len(layers))), P)
        rng = torch.Generator().manual_seed(0)
        with SP.sparse(mode, 1.0):
            loss = K._loss(model, pre, owner, [0, 1], x["demos"], x["terminators"], rng)
        loss.backward()
        grads[mode] = torch.cat([p.grad.float().flatten() for p in params])
        del params, pre
    for m in ("dense", "topk"):
        g, g0 = grads[m], grads["prod"]
        res[f"grad_cos_{m}_vs_prod"] = float(torch.nn.functional.cosine_similarity(g, g0, dim=0))
        res[f"grad_relerr_{m}_vs_prod"] = float((g - g0).norm() / g0.norm())
    res["grad_topk1_vs_dense_maxabs"] = float((grads["topk"] - grads["dense"]).abs().max())
    del grads
    # training-mask checks: demos 0 and 1 held out, 10% dropout -> legal positions differ per row
    for mode in ("topk", "fixed", "random"):
        for r in (0.75, 0.5):
            rng = torch.Generator().manual_seed(0)
            with torch.no_grad(), SP.sparse(mode, r, check=True, track=True):
                SP.STATE.reset_stats()
                K._loss(model, prefix, owner, [0, 1], x["demos"], x["terminators"], rng)
                st = SP.STATE.stats()
                kept_held = SP.STATE.kept_by_demo[[0, 1]].sum().item()
            res[f"train_{mode}_{r}"] = dict(violations=st["violations"], access_ratio=st["access_ratio"],
                                            mean_legal=st["mean_legal"], kept_by_demo_summed_over_rows=kept_held)
    # instruction positions keep their attention: they are never in the selectable set
    res["instruction_positions_selectable"] = int((SP.STATE.demo_cols[:len(x["inst"])]).sum())
    # causality: changing the last query token must not change earlier positions' hidden states
    with torch.inference_mode(), SP.sparse("topk", 0.75):
        qids = x["questions"][0][2]
        q = K._tensor(qids, dev)[None, :]
        q2 = q.clone()
        q2[0, -1] = (q2[0, -1] + 1) % 128000
        h1 = model.model(input_ids=q, past_key_values=K._cache(layers, 1), use_cache=True,
                         position_ids=K._positions(1, q.shape[1], P, dev)).last_hidden_state[0, :-1].float()
        h2 = model.model(input_ids=q2, past_key_values=K._cache(layers, 1), use_cache=True,
                         position_ids=K._positions(1, q.shape[1], P, dev)).last_hidden_state[0, :-1].float()
        res["causal_maxabs_change_earlier"] = float((h1 - h2).abs().max())
    print(json.dumps(res, indent=1))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
