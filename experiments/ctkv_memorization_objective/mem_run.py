"""Does CT-KV memorise demonstrations through other positions, and do two objective changes help?

Hypothesis note: results/ctkv_memorization_objective/HYPOTHESIS.md. Pilot on a few BBH configurations, historical
prompts (arm A of results/ctkv_bbh27_head_selection), Llama-3-8B-Instruct, 16 steps. Everything except the listed change
is the reference dense fit (p2d_run.fit_masked with mask=None): same prefix, leave-one-out masking, 10% token dropout,
Adam 1e-3, cosine schedule, clip 1.0, microbatches of 2, optimizer seed 0.

Variants (one trajectory each, per prompt):
  base         reference training. Test at steps 0, 4, 8, 16. Also logs gradient agreement between the 5 microbatches.
  cap_T        idea 2: a demonstration whose mean answer-token NLL is below -ln(T) in the current forward contributes
               no gradient (T = 0.5, 0.7, 0.9: confidence at which the update stops).
  agree_all    idea 1: update only coordinates where all microbatch gradients have the same sign.
  agree_4of5   idea 1, looser: at most one microbatch disagrees.
  rand_all     control for agree_all: the same number of coordinates per tensor, chosen at random each step.
  randlabel    diagnostic: the loss targets are random labels (prefix unchanged). No test scoring.
  heldout_k    diagnostic: the two demonstrations of fold k are left out of the loss (still in the prefix). No test scoring.
Every variant records the leave-one-out NLL of each demonstration (no dropout) at steps 0, 1, 2, 4, 8, 16.

  python experiments/ctkv_memorization_objective/mem_run.py select                       # choose configurations from the completed arm-A runs
  python experiments/ctkv_memorization_objective/mem_run.py run [--seeds 0] [--tasks ...] [--variants ...]

Run from the repository root with HF_HUB_OFFLINE=1.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.append(str(Path(__file__).resolve().parents[1]))
from _paths import RESULTS, use  # noqa: E402

use("ctkv_bbh27_head_selection", "ctkv_head_drift_demo_refinement", "ctkv_p2d_pilot", "bbh_kit")

HERE = RESULTS / "ctkv_memorization_objective"   # outputs of this experiment
BBH27 = RESULTS / "ctkv_bbh27_head_selection"
import bbh27_run as B  # noqa: E402  (verifies config, manifest and model pins on import)
import p2d_run  # noqa: E402
from p2d_lib import STEPS, encode_example, encode_instruction, env_meta, load_model, model_fingerprint, worker, write_json  # noqa: E402
from bbh_eval import ctkv as K  # noqa: E402

CAPS = (0.5, 0.7, 0.9)
CURVE_STEPS = (0, 1, 2, 4, 8, 16)
TEST_STEPS = {"base": (0, 4, 8, 16)}
VARIANTS = ["base"] + [f"cap_{c}" for c in CAPS] + ["agree_all", "agree_4of5", "rand_all", "randlabel"] + [f"heldout_{k}" for k in range(5)]
N_HURT = N_HELP = 5
EXCLUDE = {"word_sorting": "50-token generations make every test pass several times slower than the other tasks"}


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def select(seeds=(0,)):
    """Configurations with the largest loss and gain from reference tuning (arm A, test accuracy, the given seeds).
    This uses test scores to choose WHERE to look; it is a diagnostic panel, not a held-out evaluation."""
    rows = []
    for t in B.TASKS:
        d = []
        for s in seeds:
            p = BBH27 / "runs" / t / f"s{s}" / "A.json"
            if p.exists():
                c = json.loads(p.read_text())["checkpoints"]
                d.append((100 * c["0"]["scores"]["accuracy"], 100 * c["16"]["scores"]["accuracy"]))
        if len(d) == len(seeds):
            rows.append(dict(task=t, icl=sum(x[0] for x in d) / len(d), ctkv=sum(x[1] for x in d) / len(d), per_seed=d))
    for r in rows:
        r["change"] = r["ctkv"] - r["icl"]
    ok = sorted((r for r in rows if r["task"] not in EXCLUDE), key=lambda r: r["change"])
    out = dict(rule=f"arm A, seeds {list(seeds)}: {N_HURT} largest losses and {N_HELP} largest gains from tuning", excluded=EXCLUDE,
               n_tasks_available=len(rows), hurt=ok[:N_HURT], helped=ok[-N_HELP:][::-1], all=sorted(rows, key=lambda r: r["change"]))
    write_json(HERE / "tasks.json", out)
    for k in ("hurt", "helped"):
        print(k, [(r["task"], round(r["icl"], 1), round(r["ctkv"], 1)) for r in out[k]])
    return out


def per_example_loss(model, prefix, owner, group, demos, terminators, rng):
    """K._loss with the same RNG use, returning each demonstration's summed answer-token NLL and its token count."""
    device = owner.device
    parts = [K._targets(demos[i], terminators) for i in group]
    visible = owner.unsqueeze(0) != K._tensor(group, device).unsqueeze(1)
    visible &= torch.rand(visible.shape, generator=rng).to(device) >= 0.10
    return answer_nll(model, prefix, parts, visible)


def answer_nll(model, prefix, parts, visible):
    device = visible.device
    longest = max(e - 1 for _, _, e in parts)
    inputs = torch.zeros(len(parts), longest, dtype=torch.long, device=device)
    query_mask = torch.zeros_like(inputs, dtype=torch.bool)
    select_ = torch.zeros_like(query_mask)
    target, counts = [], []
    for b, (tokens, q, e) in enumerate(parts):
        inputs[b, :e - 1] = K._tensor(tokens[:e - 1], device)
        query_mask[b, :e - 1] = True
        select_[b, q - 1:e - 1] = True
        target.extend(tokens[q:e])
        counts.append(e - q)
    mask = torch.cat([visible, query_mask], dim=1)
    hidden = K._forward(model, prefix.layers, prefix.original_length, inputs, mask).last_hidden_state
    logits = model.lm_head(hidden[select_])                       # rows are in batch order, then position order
    tok = F.cross_entropy(logits.float(), K._tensor(target, device), reduction="none")
    sums = [x.sum() for x in tok.split(counts)]
    return sums, counts


@torch.no_grad()
def loo_curve(model, prefix, owner, demos, terminators):
    """Leave-one-out mean answer-token NLL of every demonstration, no dropout, true targets."""
    out = []
    for begin in range(0, len(demos), 2):
        group = list(range(begin, min(begin + 2, len(demos))))
        parts = [K._targets(demos[i], terminators) for i in group]
        visible = owner.unsqueeze(0) != K._tensor(group, owner.device).unsqueeze(1)
        sums, counts = answer_nll(model, prefix, parts, visible)
        out += [s.item() / c for s, c in zip(sums, counts)]
    return out


def fit(model, inst, demos, variant, *, eos_ids, newline_ids, train_demos=None, train_ids=None, on_step=None, steps=STEPS,
        optimizer_seed=0):
    """Reference dense fit (same operations and order as p2d_run.fit_masked, mask=None) with one optional change."""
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
    prefix = K.Prefix(layers, len(ids))
    params = [x for layer in layers for x in layer]
    train_demos = demos if train_demos is None else train_demos       # targets used by the loss
    train_ids = list(range(len(demos))) if train_ids is None else list(train_ids)
    labels_per_step = sum(e - q for i in train_ids for _, q, e in [K._targets(train_demos[i], terminators)])
    cap = -math.log(float(variant.split("_")[1])) if variant.startswith("cap_") else None
    diag = variant in ("base", "agree_all", "agree_4of5", "rand_all")
    mask_rng = torch.Generator(device=device).manual_seed(4705)
    extra = 0.0

    def hook(step):
        nonlocal extra
        if on_step is not None:
            t = clock()
            with torch.inference_mode():
                on_step(step, prefix, owner)
            extra += clock() - t

    hook(0)
    for p in params:
        p.requires_grad_(True)
    optimizer = torch.optim.Adam(params, lr=0.001, foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    rng = torch.Generator().manual_seed(optimizer_seed)
    log = dict(loss=[], grad_norm=[], active_examples=[], agreement=[])
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        order = [train_ids[k] for k in torch.randperm(len(train_ids), generator=rng).tolist()]
        total, active, sq = 0.0, 0, []
        pos = [torch.zeros_like(p, dtype=torch.int8) for p in params] if diag else None
        neg = [torch.zeros_like(p, dtype=torch.int8) for p in params] if diag else None
        for begin in range(0, len(order), 2):
            group = order[begin:begin + 2]
            if cap is None:
                loss = K._loss(model, prefix, owner, group, train_demos, terminators, rng) / labels_per_step
                active += len(group)
            else:
                sums, counts = per_example_loss(model, prefix, owner, group, train_demos, terminators, rng)
                keep = [s for s, c in zip(sums, counts) if s.item() / c > cap]      # confident examples give no gradient
                active += len(keep)
                total += sum(s.item() for s in sums) / labels_per_step
                if not keep:
                    continue
                loss = torch.stack(keep).sum() / labels_per_step
            grads = torch.autograd.grad(loss, params)
            if cap is None:
                total += loss.item()
            norm = 0.0
            for i, (p, g) in enumerate(zip(params, grads)):
                p.grad = g if p.grad is None else p.grad.add_(g)
                if diag:
                    pos[i] += (g > 0)
                    neg[i] += (g < 0)
                    norm += g.float().pow(2).sum().item()
            sq.append(norm)
            del loss, grads
        if any(p.grad is None for p in params):                         # every example was capped in this step
            for p in params:
                p.grad = torch.zeros_like(p)
        if diag:
            n_all = sum(float(p.grad.float().pow(2).sum()) for p in params)
            touched = sum(int(((a + b) > 0).sum()) for a, b in zip(pos, neg))
            strict = [((a == 0) | (b == 0)) & ((a + b) > 0) for a, b in zip(pos, neg)]
            loose = [(torch.minimum(a, b) <= 1) & ((a + b) > 0) for a, b in zip(pos, neg)]
            cross = sum(math.sqrt(x * y) for i, x in enumerate(sq) for y in sq[i + 1:])
            entry = dict(mean_pairwise_cosine=(n_all - sum(sq)) / 2 / cross if cross else None,
                         all_agree_fraction=sum(int(m.sum()) for m in strict) / max(touched, 1),
                         at_most_one_dissent_fraction=sum(int(m.sum()) for m in loose) / max(touched, 1),
                         all_agree_norm_share=sum(float((p.grad.float() * m).pow(2).sum()) for p, m in zip(params, strict)) / max(n_all, 1e-30))
            if variant in ("agree_all", "agree_4of5", "rand_all"):
                keep = strict if variant != "agree_4of5" else loose
                if variant == "rand_all":                               # same count per tensor, random coordinates
                    keep = [torch.rand(m.shape, device=device, generator=mask_rng) < m.float().mean() for m in strict]
                for p, m in zip(params, keep):
                    p.grad.mul_(m)
                entry["kept_fraction"] = sum(int(m.sum()) for m in keep) / sum(m.numel() for m in keep)
            log["agreement"].append(entry)
            del pos, neg, strict, loose
        log["grad_norm"].append(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
        optimizer.step()
        scheduler.step()
        log["loss"].append(total)
        log["active_examples"].append(active)
        hook(step)
    optimizer.zero_grad(set_to_none=True)
    del optimizer, scheduler
    for p in params:
        p.requires_grad_(False)
    log.update(seconds=clock() - start - extra, peak_gpu_bytes=torch.cuda.max_memory_allocated(device),
               n_prefix_tokens=len(ids), labels_per_step=labels_per_step)
    return prefix, log


def run_prompt(model, tok, task, seed, variants, man):
    data = B.task_data(task, man)
    rows, spec = data["rows"], data["spec"]
    demo_ids = list(data["historical"][seed])
    inst = encode_instruction(tok, task, spec)
    demos = [encode_example(tok, rows[i]["input"], rows[i]["target"]) for i in demo_ids]
    test, prefix_sha = p2d_run.test_questions(tok, data, inst, demos, demo_ids, model.config.max_position_embeddings)
    eos, newline = p2d_run.stop_ids(model, tok)
    terminators = set(eos) | set(newline)
    out_dir = HERE / "runs" / task / f"s{seed}"
    ref = json.loads((BBH27 / "runs" / task / f"s{seed}" / "A.json").read_text())
    assert ref["demo_ids"] == demo_ids and ref["prompt_prefix_sha256"] == prefix_sha
    for variant in variants:
        path = out_dir / f"{variant}.json"
        if path.exists():
            continue
        kw, note = {}, {}
        if variant == "randlabel":
            rng = random.Random(f"mem-randlabel/{task}/{seed}")
            labels = [rows[rng.choice(data["candidates"])]["target"] for _ in demo_ids]     # empirical label distribution
            kw["train_demos"] = [encode_example(tok, rows[i]["input"], y) for i, y in zip(demo_ids, labels)]
            note = dict(random_labels=labels, true_labels=[rows[i]["target"] for i in demo_ids],
                        n_changed=sum(y != rows[i]["target"] for i, y in zip(demo_ids, labels)))
        if variant.startswith("heldout_"):
            k = int(variant.split("_")[1])
            held = [2 * k, 2 * k + 1]
            kw["train_ids"] = [i for i in range(len(demos)) if i not in held]
            note = dict(heldout_positions=held)
        test_steps = TEST_STEPS.get(variant, () if variant.startswith(("randlabel", "heldout")) else (STEPS,))
        curves, checkpoints = {}, {}

        def on_step(step, prefix, owner):
            if step in CURVE_STEPS:
                curves[str(step)] = loo_curve(model, prefix, owner, demos, terminators)
            if step in test_steps:
                t = clock()
                records = worker.evaluate(task, spec[1], test, lambda ids: K.decode(model, tok, prefix, ids, spec[2]))
                checkpoints[str(step)] = dict(scores=worker.scores(task, records), rows=records, seconds=clock() - t)

        _, log = fit(model, inst, demos, variant, eos_ids=eos, newline_ids=newline, on_step=on_step, **kw)
        result = dict(task=task, seed=seed, variant=variant, demo_ids=demo_ids, prompt_prefix_sha256=prefix_sha, fit=log,
                      loo_nll=curves, checkpoints=checkpoints, env=env_meta(model), **note)
        if variant == "base":                                          # the reference run this prompt came from
            same = {s: sum(x["raw_generated_text"] != y["raw_generated_text"] for x, y in
                           zip(checkpoints[s]["rows"], ref["checkpoints"][s]["rows"])) for s in ("0", "16")}
            result["reference_check"] = dict(predictions_differing=same, reference_accuracy={s: ref["checkpoints"][s]["scores"]["accuracy"] for s in ("0", "16")})
            assert same["0"] == 0, "step-0 predictions differ from the reference prompt"
        write_json(path, result)
        acc = {s: round(100 * c["scores"]["accuracy"], 1) for s, c in checkpoints.items()}
        mean = lambda v: sum(v) / len(v)
        msg = f"{task} s{seed} {variant}: acc {acc}  train loss {log['loss'][0]:.3f}->{log['loss'][-1]:.3f}  LOO nll {mean(curves['0']):.3f}->{mean(curves['16']):.3f}"
        if variant.startswith("heldout"):
            h = note["heldout_positions"]
            msg += f"  heldout {mean([curves['0'][i] for i in h]):.3f}->{mean([curves['16'][i] for i in h]):.3f}"
        if variant.startswith("cap"):
            msg += f"  active {log['active_examples']}"
        if log["agreement"]:
            a = log["agreement"]
            msg += f"  cos {a[0]['mean_pairwise_cosine']:.3f}->{a[-1]['mean_pairwise_cosine']:.3f}  all-agree {a[0]['all_agree_fraction']:.3f}"
        if variant == "base":
            msg += f"  vs reference {result['reference_check']['predictions_differing']}"
        print(msg + f"  {log['seconds']:.1f}s {log['peak_gpu_bytes'] / 2 ** 30:.1f}GiB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["select", "run"])
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    args = ap.parse_args()
    if args.phase == "select":
        return select(tuple(args.seeds))
    panel = json.loads((HERE / "tasks.json").read_text())
    tasks = args.tasks or [r["task"] for r in panel["hurt"] + panel["helped"]]
    man = B.manifest()
    tok, model = load_model()
    fingerprint = model_fingerprint(model)
    for seed in args.seeds:
        for task in tasks:
            try:
                run_prompt(model, tok, task, seed, args.variants, man)
            except torch.cuda.OutOfMemoryError as e:
                print(f"FAILED {task} s{seed}: {repr(e)[:200]}", flush=True)
                torch.cuda.empty_cache()
        print(f"SEED DONE {seed}", flush=True)
    assert model_fingerprint(model) == fingerprint
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
