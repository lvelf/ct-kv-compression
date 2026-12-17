"""Optimizer pilot: does replacing Adam change where CT-KV helps and hurts?

Hypothesis: Adam normalises every coordinate, so the cache moves by about the same amount whether or not the task has
anything to learn; noisy gradients become a fixed-size step. Plain SGD moves each coordinate in proportion to its
gradient. Prompts: the refined demonstrations (arm H of results/ctkv_bbh27_head_selection), full dense K+V CT-KV, 16
steps, same loss, leave-one-out masking, token dropout, cosine schedule and clip 1.0 as the reference.

Variants (one trajectory each):
  adam_bf16     the reference: Adam 1e-3 on the BF16 cache. Test at steps 0 and 16.
  adam_fp32     Adam 1e-3 on an FP32 master copy of the cache (cast to BF16 for every forward): precision control.
  sgd_LR        plain SGD on the FP32 master copy, lr in {0.1, 0.3, 1.0, 3.0} (BF16 would round small SGD steps away).

  python experiments/ctkv_memorization_objective/opt_run.py run [--seeds 0] [--tasks ...] [--arm H]

Run from the repository root with HF_HUB_OFFLINE=1.
"""
import argparse
import json

import torch

import mem_run as M  # noqa: E402  (sets up the import paths)
from mem_run import B, K, BBH27, HERE, clock  # noqa: E402
import p2d_run  # noqa: E402
from p2d_lib import STEPS, encode_example, encode_instruction, env_meta, load_model, model_fingerprint, worker, write_json  # noqa: E402

SGD_LRS = (0.1, 0.3, 1.0, 3.0)
VARIANTS = ["adam_bf16", "adam_fp32"] + [f"sgd_{lr}" for lr in SGD_LRS]


def fit(model, inst, demos, variant, *, eos_ids, newline_ids, on_step, steps=STEPS, optimizer_seed=0):
    terminators = set(eos_ids) | set(newline_ids)
    parts = [K._targets(d, terminators) for d in demos]
    ids, owner = list(inst), [-1] * len(inst)
    for i, (tokens, _, _) in enumerate(parts):
        ids.extend(tokens)
        owner.extend([i] * len(tokens))
    model.eval().requires_grad_(False)
    device = next(model.parameters()).device
    torch.cuda.reset_peak_memory_stats(device)
    start = clock()
    owner = K._tensor(owner, device)
    layers = p2d_run.prefill(model, ids)
    dtype = layers[0][0].dtype
    initial = [(k.float().clone(), v.float().clone()) for k, v in layers]
    fp32 = variant != "adam_bf16"
    params = [x.float().clone() if fp32 else x for layer in layers for x in layer]

    def prefix():                                    # FP32 master copy is cast for every forward
        return K.Prefix(tuple((params[2 * l].to(dtype), params[2 * l + 1].to(dtype)) for l in range(len(layers))), len(ids))

    extra = 0.0

    def hook(step):
        nonlocal extra
        t = clock()
        with torch.inference_mode():
            on_step(step, prefix(), owner)
        extra += clock() - t

    hook(0)
    for p in params:
        p.requires_grad_(True)
    if variant.startswith("sgd_"):
        optimizer = torch.optim.SGD(params, lr=float(variant.split("_")[1]), momentum=0.0)
    else:
        optimizer = torch.optim.Adam(params, lr=0.001, foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    rng = torch.Generator().manual_seed(optimizer_seed)
    labels_per_step = sum(e - q for _, q, e in parts)
    log = dict(loss=[], grad_norm=[])
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        order = torch.randperm(len(demos), generator=rng).tolist()
        total = 0.0
        for begin in range(0, len(demos), 2):
            loss = K._loss(model, prefix(), owner, order[begin:begin + 2], demos, terminators, rng) / labels_per_step
            grads = torch.autograd.grad(loss, params)
            for p, g in zip(params, grads):
                p.grad = g if p.grad is None else p.grad.add_(g)
            total += loss.item()
            del loss, grads
        log["grad_norm"].append(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
        optimizer.step()
        scheduler.step()
        log["loss"].append(total)
        hook(step)
    optimizer.zero_grad(set_to_none=True)
    del optimizer, scheduler
    for p in params:
        p.requires_grad_(False)
    with torch.no_grad():                            # size and concentration of the update, as seen by the model (BF16)
        final = prefix().layers
        sq = {"key": 0.0, "value": 0.0}
        l1 = l2 = n = moved = 0.0
        for (k0, v0), (k1, v1) in zip(initial, final):
            for name, a, b in (("key", k0, k1), ("value", v0, v1)):
                d = b.float() - a
                sq[name] += d.pow(2).sum().item()
                l1 += d.abs().sum().item(); l2 += d.pow(2).sum().item(); n += d.numel(); moved += (d != 0).sum().item()
    log.update(seconds=clock() - start - extra, peak_gpu_bytes=torch.cuda.max_memory_allocated(device), n_prefix_tokens=len(ids),
               update_l2=dict(key=sq["key"] ** .5, value=sq["value"] ** .5), entries_changed_fraction=moved / n,
               participation_ratio=(l1 ** 2 / (n * l2)) if l2 else None)
    return log


def run_prompt(model, tok, task, seed, arm, variants, man):
    data = B.task_data(task, man)
    rows, spec = data["rows"], data["spec"]
    ref = json.loads((BBH27 / "runs" / task / f"s{seed}" / f"{arm}.json").read_text())
    demo_ids = json.loads((BBH27 / "selections" / task / f"s{seed}.json").read_text())["arms"][arm]
    assert ref["demo_ids"] == demo_ids
    inst = encode_instruction(tok, task, spec)
    demos = [encode_example(tok, rows[i]["input"], rows[i]["target"]) for i in demo_ids]
    test, prefix_sha = p2d_run.test_questions(tok, data, inst, demos, demo_ids, model.config.max_position_embeddings)
    assert ref["prompt_prefix_sha256"] == prefix_sha
    eos, newline = p2d_run.stop_ids(model, tok)
    terminators = set(eos) | set(newline)
    for variant in variants:
        path = HERE / "runs_opt" / arm / task / f"s{seed}" / f"{variant}.json"
        if path.exists():
            continue
        test_steps = (0, STEPS) if variant == "adam_bf16" else (STEPS,)
        curves, checkpoints = {}, {}

        def on_step(step, prefix, owner):
            if step in M.CURVE_STEPS:
                curves[str(step)] = M.loo_curve(model, prefix, owner, demos, terminators)
            if step in test_steps:
                t = clock()
                records = worker.evaluate(task, spec[1], test, lambda ids: K.decode(model, tok, prefix, ids, spec[2]))
                checkpoints[str(step)] = dict(scores=worker.scores(task, records), rows=records, seconds=clock() - t)

        log = fit(model, inst, demos, variant, eos_ids=eos, newline_ids=newline, on_step=on_step)
        result = dict(task=task, seed=seed, arm=arm, variant=variant, demo_ids=demo_ids, prompt_prefix_sha256=prefix_sha,
                      fit=log, loo_nll=curves, checkpoints=checkpoints, env=env_meta(model))
        if variant == "adam_bf16":
            same = {s: sum(x["raw_generated_text"] != y["raw_generated_text"] for x, y in
                           zip(checkpoints[s]["rows"], ref["checkpoints"][s]["rows"])) for s in ("0", "16")}
            result["reference_check"] = dict(predictions_differing=same, reference_accuracy={s: ref["checkpoints"][s]["scores"]["accuracy"] for s in ("0", "16")})
            assert same["0"] == 0, "step-0 predictions differ from the reference prompt"
        write_json(path, result)
        acc = {s: round(100 * c["scores"]["accuracy"], 1) for s, c in checkpoints.items()}
        mean = lambda v: sum(v) / len(v)
        print(f"{task} s{seed} {arm} {variant}: acc {acc}  train loss {log['loss'][0]:.3f}->{log['loss'][-1]:.3f}  LOO {mean(curves['0']):.3f}->{mean(curves['16']):.3f}  "
              f"update K {log['update_l2']['key']:.2f} V {log['update_l2']['value']:.2f} changed {log['entries_changed_fraction']:.2f} PR {log['participation_ratio']:.3f}  "
              f"grad {log['grad_norm'][0]:.2f}->{log['grad_norm'][-1]:.2f}"
              + (f"  vs reference {result['reference_check']['predictions_differing']}" if variant == "adam_bf16" else "")
              + f"  {log['seconds']:.1f}s {log['peak_gpu_bytes'] / 2 ** 30:.1f}GiB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["run"])
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--arm", default="H")
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    args = ap.parse_args()
    panel = json.loads((HERE / "tasks.json").read_text())
    tasks = args.tasks or [r["task"] for r in panel["hurt"] + panel["helped"]]
    man = B.manifest()
    tok, model = load_model()
    fingerprint = model_fingerprint(model)
    for seed in args.seeds:
        for task in tasks:
            try:
                run_prompt(model, tok, task, seed, args.arm, args.variants, man)
            except torch.cuda.OutOfMemoryError as e:
                print(f"FAILED {task} s{seed}: {repr(e)[:200]}", flush=True)
                torch.cuda.empty_cache()
        print(f"SEED DONE {seed}", flush=True)
    assert model_fingerprint(model) == fingerprint
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
