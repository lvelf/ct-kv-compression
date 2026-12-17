"""Per-head calibration of a learned CT-KV update (docs/experiment_guideline/ctkv_per_head_kv_delta_calibration.md).

One dense joint K+V fit per prompt (p2d_run.fit_masked, mask=None, 16 steps, optimizer seed 0) gives two endpoints,
K0/V0 and K16/V16. Every arm answers with

    K[h] = K0[h] + alpha[h] * (K16[h] - K0[h]),   V[h] = V0[h] + beta[h] * (V16[h] - V0[h])

for each layer and native KV head h (float32 interpolation, cast to the model dtype). Coefficients are fitted on the ten
labelled calibration questions (data["queries"]) by mean gold-answer NLL, and frozen before any test answer is scored.

  python experiments/ctkv_per_head_kv_delta_calibration/kvcal_run.py smoke
  python experiments/ctkv_per_head_kv_delta_calibration/kvcal_run.py run [--variant orig|stress] [--tasks ...] [--seeds 0 1 2]

Run from the repo root with HF_HUB_OFFLINE=1.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from _paths import RESULTS, use  # noqa: E402

use("bbh_kit", "ctkv_p2d_pilot")

import argparse
import hashlib
import json
import random
import time

import torch

HERE = RESULTS / "ctkv_per_head_kv_delta_calibration"   # outputs of this experiment
P2D = RESULTS / "ctkv_p2d_pilot"
from p2d_lib import (N_KV_HEADS, N_LAYERS, STEPS, encode_example, encode_instruction, env_meta, load_model,  # noqa: E402
                     model_fingerprint, sha, task_data, worker, write_json)
from p2d_run import fit_masked, stop_ids, test_questions  # noqa: E402
from bbh_eval import ctkv as K  # noqa: E402

GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
TIE = 1e-6
PH_STEPS, PH_LR, PH_BOX, PH_PENALTY = 20, 0.05, 0.25, 1.0
SHUFFLE_SEEDS = (11, 23, 47)
TASKS = ("boolean_expressions", "date_understanding")


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def norm_text(s):
    return " ".join(s.lower().split())


def tensors_sha(layers):
    h = hashlib.sha256()
    for k, v in layers:
        h.update(k.float().cpu().numpy().tobytes())
        h.update(v.float().cpu().numpy().tobytes())
    return h.hexdigest()


class Trajectory:
    """Frozen endpoints of one dense fit and the gated cache built from them."""

    def __init__(self, start, end, length):
        self.dtype = start[0][0].dtype
        self.start = [(k.float(), v.float()) for k, v in start]
        self.end = [(k.float(), v.float()) for k, v in end]
        self.native = (tuple(start), tuple(end))
        self.length = length
        # squared update norm of every head, for the effective-norm log
        self.k_sq = torch.stack([(k1 - k0).pow(2).sum(dim=(0, 2, 3)) for (k0, _), (k1, _) in zip(self.start, self.end)])
        self.v_sq = torch.stack([(v1 - v0).pow(2).sum(dim=(0, 2, 3)) for (_, v0), (_, v1) in zip(self.start, self.end)])

    def rounding(self):
        """How the update compares with the BF16 spacing of the entries it moves."""
        out = {}
        for name, idx in (("key", 0), ("value", 1)):
            n = changed = one = 0
            for a, b in zip(self.start, self.end):
                x0, x1 = a[idx], b[idx]
                ulp = torch.exp2(torch.floor(torch.log2(x0.abs().clamp_min(1e-30))) - 7)
                steps = (x1 - x0).abs() / ulp
                n += x0.numel()
                changed += int((steps > 0).sum())
                one += int(((steps > 0) & (steps <= 1.0)).sum())
            out[name] = dict(entries=n, changed_fraction=changed / n, changed_by_at_most_one_unit_fraction=one / max(changed, 1))
        return out

    def prefix(self, alpha, beta):
        """alpha, beta: [layers, heads] float32. torch.lerp is exact at 0 and 1."""
        layers = []
        for l, ((k0, v0), (k1, v1)) in enumerate(zip(self.start, self.end)):
            k = torch.lerp(k0, k1, alpha[l].view(1, -1, 1, 1)).to(self.dtype)
            v = torch.lerp(v0, v1, beta[l].view(1, -1, 1, 1)).to(self.dtype)
            layers.append((k, v))
        return K.Prefix(tuple(layers), self.length)

    def norms(self, alpha, beta):
        return dict(key=float((alpha.float().pow(2) * self.k_sq).sum().sqrt()),
                    value=float((beta.float().pow(2) * self.v_sq).sum().sqrt()))


def const(a, b, device):
    return (torch.full((N_LAYERS, N_KV_HEADS), float(a), device=device),
            torch.full((N_LAYERS, N_KV_HEADS), float(b), device=device))


def nll(model, traj, alpha, beta, parts, grad=False):
    """Mean over questions of the mean gold-answer-token NLL. With grad=True, backpropagates into alpha and beta
    question by question (fresh prefix for every forward) and returns the detached value."""
    device = alpha.device
    length = traj.start[0][0].shape[2]
    total = 0.0
    per_question = []
    for part in parts:
        with torch.set_grad_enabled(grad):
            prefix = traj.prefix(alpha, beta)
            visible = torch.ones((1, length), device=device, dtype=torch.bool)
            loss = K._answer_loss_sum(model, prefix, [part], visible) / (part[2] - part[1])
            if grad:
                (loss / len(parts)).backward()
        per_question.append(loss.item())
        total += loss.item() / len(parts)
        del prefix, loss
    return total, per_question


def pick(table):
    """Lowest loss; ties within TIE go to the pair closest to ICL (0, 0), then ascending key, value."""
    best = min(v for v in table.values())
    tied = [p for p, v in table.items() if v <= best + TIE]
    return min(tied, key=lambda p: (p[0] ** 2 + p[1] ** 2, p[0], p[1]))


def fit_per_head(model, traj, parts, a, b, device):
    alpha, beta = const(a, b, device)
    alpha.requires_grad_(True)
    beta.requires_grad_(True)
    lo = (max(0.0, a - PH_BOX), max(0.0, b - PH_BOX))
    hi = (min(1.0, a + PH_BOX), min(1.0, b + PH_BOX))
    opt = torch.optim.Adam([alpha, beta], lr=PH_LR, weight_decay=0.0)
    history, best = [], None

    def objective(grad):
        if grad:
            opt.zero_grad(set_to_none=True)
        cal, _ = nll(model, traj, alpha, beta, parts, grad=grad)
        with torch.set_grad_enabled(grad):
            pen = PH_PENALTY * torch.cat([(alpha - a).pow(2).flatten(), (beta - b).pow(2).flatten()]).mean()
            if grad:
                pen.backward()
        return cal, pen.item()

    for step in range(PH_STEPS + 1):
        last = step == PH_STEPS
        cal, pen = objective(grad=not last)
        history.append(dict(step=step, calibration_nll=cal, penalty=pen, objective=cal + pen))
        if best is None or cal + pen < best[0]:
            best = (cal + pen, step, alpha.detach().clone(), beta.detach().clone())
        if last:
            break
        opt.step()
        with torch.no_grad():
            alpha.clamp_(lo[0], hi[0])
            beta.clamp_(lo[1], hi[1])
    return best[2], best[3], dict(history=history, kept_step=best[1], box=dict(key=[lo[0], hi[0]], value=[lo[1], hi[1]]))


def shuffled(alpha, beta, seed, tag):
    """Independent permutation per layer; the (alpha, beta) pair of a head moves together."""
    rng = random.Random(f"kvcal-shuffle/{tag}/{seed}")
    a, b, perms = alpha.clone(), beta.clone(), []
    for l in range(N_LAYERS):
        perm = list(range(N_KV_HEADS))
        rng.shuffle(perm)
        idx = torch.tensor(perm, device=alpha.device)
        a[l], b[l] = alpha[l, idx], beta[l, idx]
        perms.append(perm)
        assert sorted(zip(a[l].tolist(), b[l].tolist())) == sorted(zip(alpha[l].tolist(), beta[l].tolist()))
    return a, b, perms


def gradient_check(model, traj, parts, device):
    """Directional finite difference along the normalised gradient. The cache is rounded to BF16 after interpolation,
    so the loss is a step function of the coefficients and the gradient is a straight-through estimate; most cache
    entries move by one BF16 unit over the fit, and a coefficient of exactly 0.5 lands on a rounding tie. The check
    therefore uses the non-dyadic point 0.37 and steps large enough to cross many rounding boundaries."""
    alpha, beta = const(0.37, 0.37, device)
    alpha.requires_grad_(True)
    beta.requires_grad_(True)
    nll(model, traj, alpha, beta, parts, grad=True)
    g = torch.cat([alpha.grad.flatten(), beta.grad.flatten()])
    d = g / g.abs().max()
    da, db = d[:alpha.numel()].view_as(alpha), d[alpha.numel():].view_as(beta)
    an, steps = float((g * d).sum()), []
    with torch.no_grad():
        for eps in (0.3, 0.2, 0.1, 0.05):
            up, _ = nll(model, traj, alpha + eps * da, beta + eps * db, parts)
            down, _ = nll(model, traj, alpha - eps * da, beta - eps * db, parts)
            fd = (up - down) / (2 * eps)
            steps.append(dict(epsilon=eps, up=up, down=down, finite_difference=fd, ratio=fd / an))
    return dict(point=[0.37, 0.37], analytic=an, steps=steps, gradient_l2=float(g.norm()),
                gradient_abs_max=float(g.abs().max()))


def demo_ids_for(task, seed, variant, data):
    if variant == "orig":
        return list(data["historical"][seed])
    assert task == "boolean_expressions"
    p = json.loads((P2D / "runs" / "stress" / task / f"s{seed}" / "prefixes.json").read_text())
    return list(p["arms"]["A"])


def run_prompt(model, tok, task, seed, variant, out, smoke=False):
    data = task_data(task)
    rows, spec = data["rows"], data["spec"]
    device = model.device
    demo_ids, cal_ids, test_ids = demo_ids_for(task, seed, variant, data), list(data["queries"]), list(data["test"])
    sets = dict(demo=demo_ids, calibration=cal_ids, test=test_ids)
    for x in sets:
        for y in sets:
            if x < y:
                assert not set(sets[x]) & set(sets[y]), (x, y)
                assert not {norm_text(rows[i]["input"]) for i in sets[x]} & {norm_text(rows[i]["input"]) for i in sets[y]}, (x, y)
    inst = encode_instruction(tok, task, spec)
    demos = [encode_example(tok, rows[i]["input"], rows[i]["target"]) for i in demo_ids]
    test, prefix_sha = test_questions(tok, data, inst, demos, demo_ids, model.config.max_position_embeddings)
    eos, newline = stop_ids(model, tok)
    terminators = set(eos) | set(newline)

    def parts_for(ids):
        ps = [K._targets(encode_example(tok, rows[i]["input"], rows[i]["target"]), terminators) for i in ids]
        n_prefix = len(inst) + sum(len(d[0]) for d in demos)
        assert all(n_prefix + e - 1 <= model.config.max_position_embeddings for _, _, e in ps)
        return ps

    cal_parts, test_parts = parts_for(cal_ids), parts_for(test_ids)

    def decode_all(prefix):
        t = clock()
        records = worker.evaluate(task, spec[1], test, lambda ids: K.decode(model, tok, prefix, ids, spec[2]))
        return dict(scores=worker.scores(task, records), rows=records, seconds=clock() - t)

    # ---- one dense trajectory; snapshots at steps 0 and 16, endpoint answers decoded on the live cache
    snaps, live = {}, {}

    def snapshot(step, cache):
        snaps[step] = [(k.detach().clone(), v.detach().clone()) for k, v in cache.layers]
        live[step] = decode_all(cache)

    torch.cuda.reset_peak_memory_stats()
    final, fit_meta = fit_masked(model, inst, demos, None, steps=STEPS, optimizer_seed=0, eos_ids=eos,
                                 newline_ids=newline, checkpoint_steps=(0, STEPS), on_checkpoint=snapshot)
    start = [(k.clone(), v.clone()) for k, v in snaps[0]]          # ordinary (non-inference) tensors
    end = [(k.clone(), v.clone()) for k, v in snaps[STEPS]]
    assert all(torch.equal(a, b) and torch.equal(c, d) for (a, c), (b, d) in zip(end, final.layers))
    traj = Trajectory(start, end, final.original_length)
    hashes = dict(step0=tensors_sha(start), step16=tensors_sha(end))
    del final, snaps

    checks = {}
    zero, one = const(0, 0, device), const(1, 1, device)
    with torch.no_grad():
        p0, p1 = traj.prefix(*zero), traj.prefix(*one)
        checks["all_zero_bitwise_equals_step0"] = all(torch.equal(a, b) and torch.equal(c, d)
                                                      for (a, c), (b, d) in zip(p0.layers, start))
        checks["all_one_bitwise_equals_step16"] = all(torch.equal(a, b) and torch.equal(c, d)
                                                      for (a, c), (b, d) in zip(p1.layers, end))
        del p0, p1
    assert checks["all_zero_bitwise_equals_step0"] and checks["all_one_bitwise_equals_step16"], checks

    # ---- calibration (no test question is read below until coefficients are written)
    torch.cuda.reset_peak_memory_stats()
    t_cal = clock()
    table = {}
    with torch.no_grad():
        for a in GRID:
            for b in GRID:
                table[(a, b)] = nll(model, traj, *const(a, b, device), cal_parts)[0]
    t_grid = clock() - t_cal
    g = pick({(a, a): table[(a, a)] for a in GRID})
    s = pick(table)
    checks["shared_not_worse_than_global"] = table[s] <= table[g] + TIE
    assert checks["shared_not_worse_than_global"]
    t = clock()
    ph_a, ph_b, ph_log = fit_per_head(model, traj, cal_parts, s[0], s[1], device)
    t_ph = clock() - t
    if smoke:
        checks["gradient"] = gradient_check(model, traj, cal_parts, device)
    cal_peak = torch.cuda.max_memory_allocated()

    tag = f"{variant}/{task}/{seed}"
    arms = {"icl": zero, "full": one, "global": const(g[0], g[0], device), "shared": const(s[0], s[1], device),
            "per_head": (ph_a, ph_b),
            "layer_mean": (ph_a.mean(1, keepdim=True).expand_as(ph_a).clone(), ph_b.mean(1, keepdim=True).expand_as(ph_b).clone())}
    perms = {}
    for m in SHUFFLE_SEEDS:
        a, b, perms[str(m)] = shuffled(ph_a, ph_b, m, tag)
        arms[f"shuffle_{m}"] = (a, b)
    assert tensors_sha(traj.native[0]) == hashes["step0"] and tensors_sha(traj.native[1]) == hashes["step16"]
    checks["snapshots_unchanged_after_calibration"] = True

    coeff = dict(task=task, seed=seed, variant=variant, demo_ids=demo_ids, calibration_ids=cal_ids,
                 demo_labels=[rows[i]["target"] for i in demo_ids], calibration_labels=[rows[i]["target"] for i in cal_ids],
                 snapshot_sha256=hashes, grid=[dict(key=a, value=b, calibration_nll=v) for (a, b), v in table.items()],
                 selected=dict(global_=g[0], shared=dict(key=s[0], value=s[1])), per_head=ph_log,
                 shuffle_permutations=perms,
                 coefficients={n: dict(alpha=a.tolist(), beta=b.tolist()) for n, (a, b) in arms.items()})
    coeff["coefficients_sha256"] = sha(coeff["coefficients"])
    write_json(out / "coefficients.json", coeff)                     # frozen before any test answer is scored

    # ---- test scoring
    torch.cuda.reset_peak_memory_stats()
    t_score = clock()
    results, cache = {}, {}
    for name, (a, b) in arms.items():
        key = sha([a.tolist(), b.tolist()])
        if key not in cache:
            with torch.no_grad():
                prefix = traj.prefix(a, b)
                entry = decode_all(prefix)
                entry["calibration_nll"], entry["calibration_nll_per_question"] = nll(model, traj, a, b, cal_parts)
                entry["test_nll"] = nll(model, traj, a, b, test_parts)[0]
                del prefix
            cache[key] = entry
        results[name] = dict(cache[key], update_l2=traj.norms(a, b), same_cache_as=[n for n in results if results[n].get("_key") == key],
                             _key=key, alpha_mean=float(a.mean()), beta_mean=float(b.mean()),
                             alpha_range=[float(a.min()), float(a.max())], beta_range=[float(b.min()), float(b.max())],
                             alpha_within_layer_sd=float(a.std(dim=1).mean()), beta_within_layer_sd=float(b.std(dim=1).mean()))
    t_score = clock() - t_score
    for name, step in (("icl", 0), ("full", STEPS)):
        same = [r["raw_generated_text"] for r in results[name]["rows"]] == [r["raw_generated_text"] for r in live[step]["rows"]]
        checks[f"{name}_decoded_answers_equal_live_step{step}"] = same
        assert same, name
    assert tensors_sha(traj.native[0]) == hashes["step0"] and tensors_sha(traj.native[1]) == hashes["step16"]
    checks["snapshots_unchanged_after_scoring"] = True
    for r in results.values():
        r.pop("_key")
    fit_meta["full_update_l2_float32"] = traj.norms(*one)
    fit_meta["bf16_rounding"] = traj.rounding()
    result = dict(task=task, seed=seed, variant=variant, demo_ids=demo_ids, calibration_ids=cal_ids, test_ids=test_ids,
                  prompt_prefix_sha256=prefix_sha, labels_used=dict(demonstrations=10, calibration=10),
                  snapshot_sha256=hashes, coefficients_sha256=coeff["coefficients_sha256"], checks=checks,
                  selected=coeff["selected"], per_head_kept_step=ph_log["kept_step"], fit=fit_meta, arms=results,
                  seconds=dict(dense_fit=fit_meta["seconds"]["prefill"] + fit_meta["seconds"]["adaptation"],
                               calibration_grid=t_grid, calibration_per_head=t_ph, calibration_total=t_grid + t_ph,
                               test_scoring_all_arms=t_score),
                  peak_gpu_bytes=dict(dense_fit=fit_meta["peak_gpu_bytes"], calibration=cal_peak,
                                      scoring=torch.cuda.max_memory_allocated()),
                  env=env_meta(model))
    write_json(out / "result.json", result)
    acc = {n: round(100 * r["scores"]["accuracy"], 1) for n, r in results.items()}
    print(f"{variant} {task} s{seed}: global {g[0]} shared K={s[0]} V={s[1]} kept step {ph_log['kept_step']}  acc {acc}  "
          f"cal nll icl {results['icl']['calibration_nll']:.3f} full {results['full']['calibration_nll']:.3f} "
          f"shared {results['shared']['calibration_nll']:.3f} per_head {results['per_head']['calibration_nll']:.3f}  "
          f"fit {result['seconds']['dense_fit']:.1f}s cal {t_grid + t_ph:.1f}s score {t_score:.1f}s", flush=True)
    if smoke:
        print(json.dumps(checks, indent=1), flush=True)
        print(json.dumps(fit_meta["bf16_rounding"]), flush=True)
    del traj
    torch.cuda.empty_cache()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["smoke", "run"])
    ap.add_argument("--variant", default="orig", choices=["orig", "stress"])
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    tok, model = load_model()
    fingerprint = model_fingerprint(model)
    if args.phase == "smoke":
        out = HERE / "checks" / "smoke_boolean_s0"
        out.mkdir(parents=True, exist_ok=True)
        r = run_prompt(model, tok, "boolean_expressions", 0, "orig", out, smoke=True)
        g = r["checks"]["gradient"]
        print(json.dumps(g, indent=1), flush=True)
        assert any(0.6 < x["ratio"] < 1.6 for x in g["steps"]), g
        print("SMOKE PASSED", flush=True)
        return
    tasks = args.tasks or (list(TASKS) if args.variant == "orig" else ["boolean_expressions"])
    for task in tasks:
        for seed in args.seeds:
            out = HERE / "runs" / args.variant / task / f"s{seed}"
            if (out / "result.json").exists():
                continue
            out.mkdir(parents=True, exist_ok=True)
            run_prompt(model, tok, task, seed, args.variant, out)
    assert model_fingerprint(model) == fingerprint
    print(f"DONE {args.variant}", flush=True)


if __name__ == "__main__":
    main()
