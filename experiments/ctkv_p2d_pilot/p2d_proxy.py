"""Stage 1: P2D proxy (20 full-batch AdamW steps on the 40 candidates) and head scoring.

Usage: python experiments/ctkv_p2d_pilot/p2d_proxy.py <task> [--steps 20] [--selftest]

Precision: forward/backward run in BF16 on the GPU (model = bf16(base + delta)); gradients are
accumulated in FP32; the weight update `delta` and both Adam moments are FP32 for every model
parameter (memory-mapped on disk, 3 x 32 GB). Backward is sharded over parameter groups because
FP32 gradients of all 8.0 B parameters do not fit on a 32 GB card.
"""
import argparse
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from p2d_lib import (HEAD_DIM, N_KV_HEADS, N_LAYERS, N_Q_HEADS, N_SELECT, ROOT, encode_example,
                     encode_instruction, env_meta, load_model, model_fingerprint, sha, task_data, write_json)

PEAK_LR, BETAS, EPS, WD, WARMUP, FLOOR = 2e-5, (0.9, 0.999), 1e-8, 0.1, 2, 0.1
PROXY_SEED = 4705
MICROBATCH = 8
SHARD_PARAMS = 900_000_000
TAU = 0.1
CHUNK = 1 << 26


def lr_at(step, steps):
    """1-indexed: linear warm-up over WARMUP steps, then cosine decay to FLOOR x peak at the last step."""
    if step <= WARMUP:
        return PEAK_LR * step / WARMUP
    progress = (step - WARMUP) / max(1, steps - WARMUP)
    return PEAK_LR * (FLOOR + (1 - FLOOR) * 0.5 * (1 + math.cos(math.pi * progress)))


def adamw_update(d, m, v, g, b, step, lr, decay):
    """In-place AdamW on the FP32 update d (weights = b + d). Matches torch.optim.AdamW."""
    m.mul_(BETAS[0]).add_(g, alpha=1 - BETAS[0])
    v.mul_(BETAS[1]).addcmul_(g, g, value=1 - BETAS[1])
    if decay:                              # decoupled weight decay on matrices; norm gains are exempt
        d.sub_(b + d, alpha=lr * WD)
    denom = (v / (1 - BETAS[1] ** step)).sqrt_().add_(EPS)
    d.addcdiv_(m / (1 - BETAS[0] ** step), denom, value=-lr)


def w1(p_base, p_proxy):
    """W1 on unit-spaced flattened coordinates: sum |CDF difference| (float64)."""
    return (p_base.double() - p_proxy.double()).cumsum(0)[:-1].abs().sum()


def signature(wq, wk, wv):
    """wq, wk, wv: [model_dim, head_dim] float64. Row-major flatten, one softmax at TAU."""
    m = wq @ (wk.T @ wv)
    return torch.softmax(m.flatten() / TAU, dim=0)


def selftest():
    a = torch.tensor([1., 0, 0]); b = torch.tensor([0., 1, 0]); c = torch.tensor([0., 0, 1])
    assert w1(a, a).item() == 0 and w1(a, b).item() == 1 and w1(a, c).item() == 2
    assert abs(w1(torch.tensor([.5, .5, 0]), torch.tensor([.5, 0, .5])).item() - .5) < 1e-12
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(64, 8, generator=g, dtype=torch.float64) for _ in range(3))
    assert torch.allclose(q @ (k.T @ v), (q @ k.T) @ v)
    assert w1(signature(q, k, v), signature(q.clone(), k.clone(), v.clone())).item() == 0
    w = torch.randn(50, 7, generator=g, dtype=torch.float64); ref = torch.nn.Parameter(w.clone())
    opt = torch.optim.AdamW([ref], lr=1., betas=BETAS, eps=EPS, weight_decay=WD)
    d, m, v = torch.zeros_like(w), torch.zeros_like(w), torch.zeros_like(w)
    for step in range(1, 6):
        grad = torch.randn(50, 7, generator=g, dtype=torch.float64) * 1e-3
        for group in opt.param_groups:
            group["lr"] = lr_at(step, 20)
        ref.grad = grad.clone(); opt.step()
        adamw_update(d, m, v, grad, w, step, lr_at(step, 20), True)
    assert torch.allclose(w + d, ref.detach(), rtol=0, atol=1e-12), (w + d - ref.detach()).abs().max()
    print("selftest ok: AdamW update matches torch.optim.AdamW;: one-bin displacement = 1, two-bin = 2, identical copy = 0, reassociation matches")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--peak-lr", type=float, help="diagnostic only; the protocol value is 2e-5")
    args = ap.parse_args()
    selftest()
    if args.selftest:
        return
    if args.peak_lr:
        global PEAK_LR
        PEAK_LR = args.peak_lr
    task, steps = args.task, args.steps
    out = ROOT / "proxy" / (task + args.tag)
    work = Path(os.environ["P2D_WORK"]) / (task + args.tag)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    torch.manual_seed(PROXY_SEED)
    data = task_data(task)
    tok, model = load_model()
    dev = torch.device("cuda")
    base_fp = model_fingerprint(model)

    inst = encode_instruction(tok, task, data["spec"])
    examples = []
    for i in data["candidates"]:
        ids, q, e = encode_example(tok, data["rows"][i]["input"], data["rows"][i]["target"])
        examples.append((inst + ids[:e - 1], len(inst) + q - 1, ids[q:e]))   # inputs, first label position, targets
    n_targets = sum(len(t) for _, _, t in examples)
    batches = [examples[b:b + MICROBATCH] for b in range(0, len(examples), MICROBATCH)]

    def loss_sum(batch):
        longest = max(len(x) for x, _, _ in batch)
        ids = torch.zeros(len(batch), longest, dtype=torch.long, device=dev)
        mask = torch.zeros_like(ids)
        select = torch.zeros_like(ids, dtype=torch.bool)
        targets = []
        for b, (x, start, t) in enumerate(batch):
            ids[b, :len(x)] = torch.tensor(x, device=dev)
            mask[b, :len(x)] = 1
            select[b, start:start + len(t)] = True
            targets.extend(t)
        hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        logits = model.lm_head(hidden[select])
        return F.cross_entropy(logits.float(), torch.tensor(targets, device=dev), reduction="sum")

    named = list(model.named_parameters())
    total = sum(p.numel() for _, p in named)
    offsets, shards, cur, cur_n, off = {}, [], [], 0, 0
    for name, p in named:
        offsets[name] = off
        off += p.numel()
        if cur and cur_n + p.numel() > SHARD_PARAMS:
            shards.append(cur); cur, cur_n = [], 0
        cur.append((name, p)); cur_n += p.numel()
    shards.append(cur)
    print(f"{task}: {len(named)} tensors, {total:,} trainable parameters, {len(shards)} backward shards, "
          f"{len(examples)} examples, {n_targets} answer tokens, dtype {named[0][1].dtype}", flush=True)

    base = {name: p.detach().cpu().clone() for name, p in named}          # exact BF16 checkpoint
    state = {k: np.lib.format.open_memmap(work / f"{k}.npy", mode="w+", dtype=np.float32, shape=(total,))
             for k in ("delta", "m", "v")}

    def view(kind, name, p):
        return state[kind][offsets[name]:offsets[name] + p.numel()]

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    losses, lrs = [], []
    with torch.no_grad():
        model.eval()                       # no dropout in this architecture; eval == train forward
        for step in range(1, steps + 1):
            lr = lr_at(step, steps)
            pending, step_loss = {}, 0.0
            for si, shard in enumerate(shards):
                model.requires_grad_(False)
                params = [p for _, p in shard]
                for p in params:
                    p.requires_grad_(True)
                acc = [torch.zeros(p.shape, dtype=torch.float32, device=dev) for p in params]
                for batch in batches:
                    with torch.enable_grad():
                        loss = loss_sum(batch) / n_targets
                        grads = torch.autograd.grad(loss, params)
                    for a, g in zip(acc, grads):
                        a.add_(g.float())
                    if si == 0:
                        step_loss += loss.item()
                    del loss, grads
                for j, (name, p) in enumerate(shard):
                    g_all, acc[j] = acc[j].flatten(), None
                    b_all = base[name].flatten()
                    new_w = torch.empty(p.numel(), dtype=p.dtype)
                    lo0 = offsets[name]
                    for lo in range(0, p.numel(), CHUNK):
                        hi = min(lo + CHUNK, p.numel())
                        d, m, v = (torch.from_numpy(np.ascontiguousarray(state[k][lo0 + lo:lo0 + hi])).to(dev)
                                   for k in ("delta", "m", "v"))
                        g = g_all[lo:hi]
                        b = b_all[lo:hi].to(dev).float()
                        adamw_update(d, m, v, g, b, step, lr, p.ndim >= 2)
                        for k, t in (("delta", d), ("m", m), ("v", v)):
                            state[k][lo0 + lo:lo0 + hi] = t.cpu().numpy()
                        new_w[lo:hi] = b.add_(d).to(p.dtype).cpu()
                        del d, m, v, b, g
                    pending[name] = new_w.view(p.shape)
                    del g_all
                del acc
            model.requires_grad_(False)
            for name, p in named:          # every shard saw the same weights within this step
                p.copy_(pending[name])
            del pending
            losses.append(step_loss); lrs.append(lr)
            print(f"step {step:2d} lr {lr:.3e} loss(before update) {step_loss:.5f} "
                  f"elapsed {time.perf_counter() - t0:.0f}s", flush=True)
        final_loss = sum((loss_sum(b) / n_targets).item() for b in batches)
    torch.cuda.synchronize(); train_s = time.perf_counter() - t0
    train_peak = torch.cuda.max_memory_allocated()
    for k in ("delta", "m", "v"):
        state[k].flush()
    print(f"final loss {final_loss:.5f}; proxy training {train_s:.0f}s", flush=True)

    # ---- head scoring -------------------------------------------------------------------------
    torch.cuda.synchronize(); t1 = time.perf_counter()
    scores = np.zeros((N_LAYERS, N_Q_HEADS))
    import hashlib
    fp = hashlib.sha256()
    delta_norm = {}
    zero_check = None
    for layer in range(N_LAYERS):
        w = {}
        for kind in "qkv":
            name = f"model.layers.{layer}.self_attn.{kind}_proj.weight"
            p = dict(named)[name] if layer == 0 and kind == "q" and False else model.get_parameter(name)
            dl = np.ascontiguousarray(view("delta", name, p))
            fp.update(dl.tobytes())
            b = base[name].to(dev).double()
            d = torch.from_numpy(dl).to(dev).view(p.shape).double()
            delta_norm[f"{layer}.{kind}"] = [d.norm().item(), b.norm().item()]
            w[kind] = (b, b + d)           # [out = heads*head_dim, model_dim]
        for h in range(N_Q_HEADS):
            g = h // (N_Q_HEADS // N_KV_HEADS)       # repeat_interleave mapping of GQA
            sig = []
            for which in (0, 1):
                wq = w["q"][which][h * HEAD_DIM:(h + 1) * HEAD_DIM].T
                wk = w["k"][which][g * HEAD_DIM:(g + 1) * HEAD_DIM].T
                wv = w["v"][which][g * HEAD_DIM:(g + 1) * HEAD_DIM].T
                sig.append(signature(wq, wk, wv))
            scores[layer, h] = w1(sig[0], sig[1]).item()
            if layer == 0 and h == 0:
                zero_check = w1(sig[0], sig[0].clone()).item()
        del w
    assert zero_check == 0.0
    torch.cuda.synchronize(); score_s = time.perf_counter() - t1
    kv = scores.reshape(N_LAYERS, N_KV_HEADS, -1).mean(-1)
    order = sorted(((-kv[l, g], l, g) for l in range(N_LAYERS) for g in range(N_KV_HEADS)))
    selected = sorted((l, g) for _, l, g in order[:N_SELECT])
    mask = np.zeros((N_LAYERS, N_KV_HEADS), dtype=int)
    for l, g in selected:
        mask[l, g] = 1
    write_json(out / "heads.json", dict(
        task=task, candidates=data["candidates"], queries=data["queries"],
        config=dict(steps=steps, peak_lr=PEAK_LR, betas=BETAS, eps=EPS, weight_decay=WD,
                    weight_decay_scope="tensors with ndim >= 2", warmup_steps=WARMUP,
                    schedule="lr_s = peak*s/2 for s<=2, then cosine to 0.1*peak at the last step",
                    lr_per_step=lrs, seed=PROXY_SEED, microbatch=MICROBATCH, full_batch=len(examples),
                    grad_clip=None, loss="answer-token CE, zero-shot instruction + Q/A prompt, mean over tokens",
                    forward_dtype=str(named[0][1].dtype), grad_accum_dtype="float32",
                    update_and_adam_state_dtype="float32", trainable_parameters=total,
                    trainable_tensors=len(named), backward_shards=len(shards), temperature=TAU,
                    signature="softmax(flatten_rowmajor(Wq @ (Wk.T @ Wv)) / 0.1), float64, slices [model_dim, head_dim]",
                    distance="W1 with unit-spaced flattened index as ground coordinate: sum|cumsum(p_base-p_proxy)[:-1]|, float64",
                    gqa="query head h pairs with KV head h // 4; KV-group score = mean of its 4 query heads",
                    n_select=N_SELECT, ranking="global over 256 (layer, kv_head); ties by layer then head"),
        loss_per_step=losses, final_loss=final_loss,
        base_qkv_fingerprint=base_fp, proxy_qkv_delta_fingerprint=fp.hexdigest(),
        qkv_delta_and_base_norms=delta_norm, zero_delta_check=zero_check,
        query_head_scores=scores.tolist(), kv_head_scores=kv.tolist(), mask=mask.tolist(),
        selected=selected, selected_per_layer=mask.sum(1).tolist(),
        seconds=dict(proxy_training=train_s, head_scoring=score_s),
        peak_gpu_bytes=dict(proxy_training=train_peak), env=env_meta(model)))
    print(f"head scoring {score_s:.1f}s; selected per layer {mask.sum(1).tolist()}", flush=True)
    for k in ("m", "v"):
        del state[k]
        (work / f"{k}.npy").unlink()
    print("mask sha", sha(mask.tolist()))


if __name__ == "__main__":
    main()
