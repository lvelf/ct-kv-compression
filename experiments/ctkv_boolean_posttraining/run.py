"""Post-training a CT-KV cache from verified Boolean corrections (docs/experiment_guideline/ctkv_boolean_posttraining.md).

  python experiments/ctkv_boolean_posttraining/run.py plan
  python experiments/ctkv_boolean_posttraining/run.py smoke --seed 0
  python experiments/ctkv_boolean_posttraining/run.py train --seeds 0 1 2
  python experiments/ctkv_boolean_posttraining/run.py evaluate --seeds 0 1 2
  python experiments/ctkv_boolean_posttraining/run.py report

Arms: ICL (step 0), CTKV (reference 16-step leave-one-out fit), A (random synthetic exercises, final literal only),
B (A's exercises, verified reduction trace), C (exercises targeting the diagnosed error family, verified trace).
Four rounds x (4 diagnostics, 8 practice items, 4 optimizer steps) = 16 updates per arm and seed.
Run with HF_HUB_OFFLINE=1 and the context-tuning venv.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from _paths import KIT, REPO, RESULTS, use  # noqa: E402

use("bbh_kit", "ctkv_bbh27_head_selection", "ctkv_p2d_pilot")

import argparse
import csv
import gzip
import hashlib
import json
import os
import time

CODE = Path(__file__).resolve().parent
HERE = RESULTS / "ctkv_boolean_posttraining"   # outputs of this experiment
BBH27 = RESULTS / "ctkv_bbh27_head_selection"
import boolgen as G  # noqa: E402

TASK = "boolean_expressions"
SEEDS = (0, 1, 2)
ARMS = ("ICL", "CTKV", "A", "B", "C")
SFT_ARMS = ("A", "B", "C")
ROUNDS, STEPS_PER_ROUND, ATTEMPTS = 4, 4, 4
TOTAL_STEPS = ROUNDS * STEPS_PER_ROUND
TEMPERATURE, TOP_P, CAP = 0.7, 0.95, 256
DROPOUT, LR, CLIP, MICROBATCH = 0.10, 1e-3, 1.0, 2
TRAIN_SUFFIX = "Give the result. You may show single reductions separated by =>."
TRACE_SUFFIX = ("Show the work on one line: reduce exactly one operation at a time and write the whole remaining expression "
                "after each reduction, separated by =>, ending with True or False. For example, not ( False and True ) is: not False => True")
MANIFEST_BLOB = "4affbaea60351fcc6851d4648789c76f088a06f1"
CONTRASTS = (("C", "B", "error-targeted practice (primary)"), ("B", "A", "process targets at matched practice inputs"),
             ("C", "CTKV", "practical, different supervision budgets"), ("C", "ICL", "practical, different supervision budgets"),
             ("B", "CTKV", "descriptive"), ("A", "CTKV", "descriptive"), ("CTKV", "ICL", "reference CT-KV gain"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, allow_nan=False) + "\n")
    os.replace(tmp, path)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bbh_questions():
    rows = json.loads((BBH27 / "data" / "bbh" / f"{TASK}.json").read_text())["examples"]
    return [r["input"] for r in rows]


def pools(seed):
    return json.loads((HERE / "pools" / f"s{seed}.json").read_text())


# ---------------------------------------------------------------- plan

def plan():
    questions = bbh_questions()
    by_seed = {s: G.build_pools(s, questions) for s in SEEDS}
    again = {s: G.build_pools(s, questions) for s in SEEDS}
    checks = G.self_test(by_seed)
    checks["pools_deterministic"] = by_seed == again
    man = json.loads((KIT / "data" / "manifest.json").read_bytes())
    raw = (KIT / "data" / "manifest.json").read_bytes()
    blob = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
    checks["manifest_blob"] = blob == MANIFEST_BLOB
    cfg = man["tasks"][TASK]
    demo_ids = {str(s): cfg["seeds"][str(s)]["demo_ids"][:10] for s in SEEDS}
    for s, rounds in by_seed.items():
        write_json(HERE / "pools" / f"s{s}.json", rounds)
    assert all(checks.values()), {k: v for k, v in checks.items() if not v}
    out = dict(
        task=TASK, seeds=list(SEEDS), arms=list(ARMS), rounds=ROUNDS, steps_per_round=STEPS_PER_ROUND, attempts=ATTEMPTS,
        diagnostics_per_round=4, practice_per_round=8, sampling=dict(temperature=TEMPERATURE, top_p=TOP_P, cap=CAP),
        optimizer=dict(name="Adam", lr=LR, foreach=False, schedule=f"cosine over {TOTAL_STEPS} steps", clip=CLIP,
                       microbatch=MICROBATCH, prefix_token_dropout=DROPOUT, seed=0),
        train_suffix=TRAIN_SUFFIX, trace_suffix=TRACE_SUFFIX, families=list(G.FAMILIES), base_seed=G.BASE_SEED,
        manifest_git_blob=blob, demo_ids=demo_ids, test_ids_sha256=hashlib.sha256(json.dumps(cfg["test_ids"]).encode()).hexdigest(),
        n_test=len(cfg["test_ids"]), generator_verifier_sha256=file_sha(CODE / "boolgen.py"),
        pool_sha256={str(s): file_sha(HERE / "pools" / f"s{s}.json") for s in SEEDS},
        pool_sizes=dict(diagnostic_per_seed=ROUNDS * 4, practice_candidates_per_seed=ROUNDS * 4 * 2 * G.PER_LABEL),
        cpu_checks=checks,
        rng="every sampling stream is a stable hash of (4705, demo_seed, round, question_id, attempt); dropout and microbatch "
            "order are a stable hash of (4705, 'optimizer', 0, global_step); no RNG state needs checkpointing")
    write_json(HERE / "plan.json", out)
    print(f"plan: {len(checks)} CPU checks pass; pools written for seeds {list(SEEDS)}")


# ---------------------------------------------------------------- GPU side

def gpu_imports():
    global torch, F, B, K, p2d_run, worker, encode_example, encode_instruction, env_meta, load_model, model_fingerprint
    import torch
    from torch.nn import functional as F
    import bbh27_run as B
    import p2d_run
    from p2d_lib import encode_example, encode_instruction, env_meta, load_model, model_fingerprint, worker
    from bbh_eval import ctkv as K


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def prefix_sha(layers):
    h = hashlib.sha256()
    for k, v in layers:
        h.update(k.detach().float().cpu().numpy().tobytes())
        h.update(v.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def seed_int(*parts):
    return int(hashlib.sha256(json.dumps([G.BASE_SEED, *parts]).encode()).hexdigest()[:15], 16)


class Context:
    def __init__(self, model, tok, seed):
        self.model, self.tok, self.seed = model, tok, seed
        self.data = B.task_data(TASK)
        self.spec = self.data["spec"]
        self.demo_ids = self.data["historical"][seed]
        rows = self.data["rows"]
        self.inst = encode_instruction(tok, TASK, self.spec)
        self.demos = [encode_example(tok, rows[i]["input"], rows[i]["target"]) for i in self.demo_ids]
        self.eos, self.newline = p2d_run.stop_ids(model, tok)
        self.pools = pools(seed)

    def fit(self, steps):
        return K.fit(self.model, self.inst, self.demos, "full", 1.0, steps=steps, eos_ids=self.eos, newline_ids=self.newline)

    def query(self, item, suffix):
        return encode_example(self.tok, f"{item['question']}\n{suffix}")[0]

    def target(self, item, answer):
        return encode_example(self.tok, f"{item['question']}\n{TRAIN_SUFFIX}", answer)

    def direct(self, item):
        return encode_example(self.tok, item["question"])[0]


def sample(model, tok, prefix, query_ids, seeds):
    with torch.inference_mode():
        return _sample(model, tok, prefix, query_ids, seeds)


def _sample(model, tok, prefix, query_ids, seeds):
    """len(seeds) independent rollouts of one query from the same prefix. Query KV is discarded afterwards."""
    n = len(seeds)
    device = next(model.parameters()).device
    rngs = [torch.Generator().manual_seed(s) for s in seeds]
    cache = K._cache(prefix.layers, n)
    ids = K._tensor(query_ids, device)[None, :].expand(n, -1)
    absolute = prefix.original_length
    stop = model.generation_config.eos_token_id
    eos = set(stop if isinstance(stop, (tuple, list)) else [stop]) | {tok.eos_token_id}
    tokens, texts, done = [[] for _ in range(n)], [""] * n, [False] * n
    for _ in range(CAP):
        out = model.model(input_ids=ids, past_key_values=cache, use_cache=True,
                          position_ids=K._positions(n, ids.shape[1], absolute, device))
        cache = out.past_key_values
        logits = model.lm_head(out.last_hidden_state[:, -1, :]).float().cpu()
        nxt = []
        for b in range(n):
            if done[b]:
                nxt.append(tokens[b][-1])
                continue
            p = torch.softmax(logits[b] / TEMPERATURE, -1)
            sp, si = torch.sort(p, descending=True)
            keep = (torch.cumsum(sp, 0) - sp) < TOP_P
            sp = sp * keep
            token = si[torch.multinomial(sp / sp.sum(), 1, generator=rngs[b])].item()
            tokens[b].append(token)
            texts[b] = tok.decode(tokens[b], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            done[b] = token in eos or "\n" in texts[b]
            nxt.append(token)
        if all(done):
            break
        absolute += ids.shape[1]
        ids = K._tensor(nxt, device)[:, None]
    del cache
    return [dict(text=texts[b].partition("\n")[0].strip(), n_tokens=len(tokens[b]), hit_cap=not done[b]) for b in range(n)]


def example_losses(model, prefix, parts, visible):
    """Mean target-token cross-entropy per example (first target predicted by the last prompt position)."""
    device = visible.device
    longest = max(e - 1 for _, _, e in parts)
    inputs = torch.zeros(len(parts), longest, dtype=torch.long, device=device)
    query_mask = torch.zeros_like(inputs, dtype=torch.bool)
    select = torch.zeros_like(query_mask)
    target = []
    for b, (tokens, q, e) in enumerate(parts):
        inputs[b, :e - 1] = K._tensor(tokens[:e - 1], device)
        query_mask[b, :e - 1] = True
        select[b, q - 1:e - 1] = True
        target.extend(tokens[q:e])
    mask = torch.cat([visible, query_mask], dim=1)
    hidden = K._forward(model, prefix.layers, prefix.original_length, inputs, mask).last_hidden_state
    ce = F.cross_entropy(model.lm_head(hidden[select]).float(), K._tensor(target, device), reduction="none")
    return torch.stack([c.mean() for c in ce.split([e - q for _, q, e in parts])])


class ArmState:
    """Trainable prefix + optimizer for one SFT arm, checkpointed after every round."""

    def __init__(self, layers, original_length, path):
        self.path = Path(path)
        self.original_length = original_length
        self.round_done, self.records = 0, []
        saved = torch.load(self.path, map_location="cuda") if self.path.exists() else None
        src = saved["layers"] if saved else layers
        self.params = [x.detach().clone().requires_grad_(True) for layer in src for x in layer]
        self.optimizer = torch.optim.Adam(self.params, lr=LR, foreach=False)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=TOTAL_STEPS)
        if saved:
            self.optimizer.load_state_dict(saved["optimizer"])
            self.scheduler.load_state_dict(saved["scheduler"])
            self.round_done, self.records = saved["round_done"], saved["records"]
            assert saved["original_length"] == original_length

    @property
    def layers(self):
        return tuple((self.params[2 * i], self.params[2 * i + 1]) for i in range(len(self.params) // 2))

    @property
    def prefix(self):
        return K.Prefix(self.layers, self.original_length)

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        layers = [(k.detach(), v.detach()) for k, v in self.layers]
        torch.save(layers, self.path.with_name(f"{self.path.stem}_round{self.round_done}.pt"))
        tmp = self.path.with_suffix(".tmp")
        torch.save(dict(layers=layers, optimizer=self.optimizer.state_dict(), scheduler=self.scheduler.state_dict(),
                        round_done=self.round_done, records=self.records, original_length=self.original_length), tmp)
        os.replace(tmp, self.path)


def rollouts(ctx, prefix, items, kind, r):
    model, tok = ctx.model, ctx.tok
    out = []
    for it in items:
        seeds = [seed_int(ctx.seed, r, it["id"], a) for a in range(ATTEMPTS)]
        tree = G.parse(it["expression"])
        for a, s in enumerate(sample(model, tok, prefix, ctx.query(it, TRACE_SUFFIX), seeds)):
            v = G.verify(tree, s["text"], it["family"])
            out.append(dict(kind=kind, round=r, question_id=it["id"], family=it["family"], attempt=a, **s, verify=v))
    return out


def train_round(ctx, state, arm, r, probe=None):
    model = ctx.model
    pool = ctx.pools[r]
    t0 = clock()
    torch.cuda.reset_peak_memory_stats()
    prefix = state.prefix
    # 1. diagnose
    diag = rollouts(ctx, prefix, pool["diagnostic"], "diagnostic", r)
    counts = {f: sum(x["verify"]["attributed"] for x in diag if x["family"] == f) for f in G.FAMILIES}
    # 2. select
    items, info = G.select_practice(pool, counts, adaptive=(arm == "C"))
    # 3. targets from the pre-update cache
    prac = rollouts(ctx, prefix, items, "practice", r)
    targets, fallbacks = [], 0
    for it in items:
        mine = [x for x in prac if x["question_id"] == it["id"]]
        first = next((x["verify"]["steps"] for x in mine if x["verify"]["status"] == "valid"), None)
        fallbacks += first is None
        trace = first or it["canonical"]
        answer = it["gold"] if arm == "A" else trace
        targets.append(dict(id=it["id"], family=it["family"], gold=it["gold"], answer=answer, source="literal" if arm == "A" else
                            ("sampled" if first else "canonical"), n_valid=sum(x["verify"]["status"] == "valid" for x in mine)))
    parts = [K._targets(ctx.target(it, t["answer"]), ()) for it, t in zip(items, targets)]
    t_roll = clock()
    # 4. four optimizer steps over the eight fixed targets
    device = state.params[0].device
    length = state.params[0].shape[2]
    losses, grad_norms, example_curve = [], [], []
    for step in range(STEPS_PER_ROUND):
        gstep = r * STEPS_PER_ROUND + step
        rng = torch.Generator().manual_seed(seed_int("optimizer", 0, gstep))
        state.optimizer.zero_grad(set_to_none=True)
        order = torch.randperm(len(parts), generator=rng).tolist()
        per_example = [None] * len(parts)
        for begin in range(0, len(parts), MICROBATCH):
            group = order[begin:begin + MICROBATCH]
            visible = (torch.rand((len(group), length), generator=rng) >= DROPOUT).to(device)
            each = example_losses(model, state.prefix, [parts[i] for i in group], visible)
            (each.sum() / len(parts)).backward()
            for i, v in zip(group, each.detach().tolist()):
                per_example[i] = v
            if probe is not None and gstep == 0 and begin == 0:
                probe["finite_loss"] = bool(torch.isfinite(each).all())
                probe["nonzero_cache_gradient"] = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in state.params)
                probe["no_base_model_gradient"] = all(p.grad is None for p in model.parameters())
                probe["before"] = [p.detach().clone() for p in state.params]
        grad_norms.append(torch.nn.utils.clip_grad_norm_(state.params, CLIP).item())
        state.optimizer.step()
        state.scheduler.step()
        losses.append(sum(per_example) / len(per_example))
        example_curve.append(per_example)
        if probe is not None and gstep == 0:
            before = probe.pop("before")
            ch = [(a != b.detach()).float().mean().item() for a, b in zip(before, state.params)]
            probe["bf16_changed_fraction"] = dict(key=sum(ch[0::2]) / len(ch[0::2]), value=sum(ch[1::2]) / len(ch[1::2]))
            probe["entries_changed"] = max(ch) > 0
            probe["prefix_length_constant"] = all(p.shape[2] == length for p in state.params)
    state.optimizer.zero_grad(set_to_none=True)
    t1 = clock()
    record = dict(
        seed=ctx.seed, arm=arm, round=r, diagnostic_counts=counts,
        diagnostic_status={s: sum(x["verify"]["status"] == s for x in diag) for s in ("valid", "illegal", "truncated", "format")},
        diagnostic_illegal_unclassified=sum(x["verify"]["status"] == "illegal" and not x["verify"]["attributed"] for x in diag),
        curriculum=info, practice_ids=[it["id"] for it in items], practice_families=[it["family"] for it in items],
        practice_status={s: sum(x["verify"]["status"] == s for x in prac) for s in ("valid", "illegal", "truncated", "format")},
        targets=targets, canonical_fallbacks=fallbacks,
        sampled_tokens=sum(x["n_tokens"] for x in diag + prac), rollouts=len(diag) + len(prac),
        hit_cap=sum(x["hit_cap"] for x in diag + prac),
        supervised_tokens_per_step=sum(e - q for _, q, e in parts), loss_per_step=losses, grad_norm_per_step=grad_norms,
        example_loss_per_step=example_curve, lr_after=state.scheduler.get_last_lr()[0],
        rollout_seconds=t_roll - t0, train_seconds=t1 - t_roll, peak_gpu_bytes=torch.cuda.max_memory_allocated())
    return record, diag + prac


def run_arm(ctx, arm, initial, root, rounds=ROUNDS, probe=None):
    state = ArmState(initial.layers, initial.original_length, root / "ckpt" / f"s{ctx.seed}" / f"{arm}.pt")
    for r in range(state.round_done, rounds):
        record, rolls = train_round(ctx, state, arm, r, probe)
        state.round_done = r + 1
        state.records.append(dict(record=record, rollouts=rolls))
        state.save()
        c = record["curriculum"]
        print(f"s{ctx.seed} {arm} round {r}: diag errors {record['diagnostic_counts']} status {record['diagnostic_status']} | "
              f"{c['rule']}{'/' + c['family'] if c.get('family') else ''} | practice {record['practice_status']} fallback {record['canonical_fallbacks']}/8 | "
              f"loss {record['loss_per_step'][0]:.3f}->{record['loss_per_step'][-1]:.3f} | tokens sampled {record['sampled_tokens']} "
              f"supervised {record['supervised_tokens_per_step']} | {record['rollout_seconds']:.0f}s+{record['train_seconds']:.0f}s", flush=True)
    return state


def save_layers(path, prefix):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save([(k.detach(), v.detach()) for k, v in prefix.layers], path)


def train(seeds):
    gpu_imports()
    tok, model = load_model()
    fingerprint = model_fingerprint(model)
    for seed in seeds:
        ctx = Context(model, tok, seed)
        d = HERE / "ckpt" / f"s{seed}"
        initial, meta0 = ctx.fit(0)
        sha0 = prefix_sha(initial.layers)
        if not (d / "ICL.pt").exists():
            save_layers(d / "ICL.pt", initial)
        if not (d / "CTKV.pt").exists():
            t = clock()
            tuned, meta = ctx.fit(TOTAL_STEPS)
            save_layers(d / "CTKV.pt", tuned)
            write_json(d / "CTKV_fit.json", dict(seed=seed, loss_per_step=meta["loss_per_step"], seconds=clock() - t,
                                                 peak_gpu_bytes=meta["adaptation_peak_allocated_bytes"]))
            print(f"s{seed} CTKV: loss {meta['loss_per_step'][0]:.3f}->{meta['loss_per_step'][-1]:.3f}", flush=True)
            del tuned
        write_json(d / "meta.json", dict(seed=seed, demo_ids=ctx.demo_ids, initial_prefix_sha256=sha0,
                                         n_prefix_tokens=initial.original_length, env=env_meta(model)))
        for arm in SFT_ARMS:
            run_arm(ctx, arm, initial, HERE)
            torch.cuda.empty_cache()
        assert prefix_sha(initial.layers) == sha0, "the shared initial cache was modified"
        print(f"SEED DONE {seed}", flush=True)
    assert model_fingerprint(model) == fingerprint
    print("TRAIN DONE", flush=True)


def load_prefix(root, seed, name, original_length):
    return K.Prefix(tuple(tuple(x) for x in torch.load(root / "ckpt" / f"s{seed}" / f"{name}.pt", map_location="cuda")), original_length)


def evaluate(seeds):
    gpu_imports()
    tok, model = load_model()
    fingerprint = model_fingerprint(model)
    for seed in seeds:
        ctx = Context(model, tok, seed)
        test, sha = p2d_run.test_questions(tok, ctx.data, ctx.inst, ctx.demos, ctx.demo_ids, model.config.max_position_embeddings)
        length = len(ctx.inst) + sum(len(d[0]) for d in ctx.demos)
        names = list(ARMS) + [f"{a}_round{r}" for a in SFT_ARMS for r in range(1, ROUNDS)]
        for name in names:
            path = HERE / "eval" / f"s{seed}" / f"{name}.json"
            if path.exists():
                continue
            arm, _, rnd = name.partition("_round")
            if arm in SFT_ARMS:
                state = torch.load(HERE / "ckpt" / f"s{seed}" / f"{arm}.pt", map_location="cpu")
                assert state["round_done"] == ROUNDS, f"{arm} s{seed} has not finished training"
                del state
                prefix = load_prefix(HERE, seed, f"{arm}_round{rnd or ROUNDS}", length)
            else:
                prefix = load_prefix(HERE, seed, arm, length)
            t = clock()
            records = worker.evaluate(TASK, ctx.spec[1], test, lambda ids: K.decode(model, tok, prefix, ids, ctx.spec[2]))
            result = dict(seed=seed, arm=arm, checkpoint=name, endpoint=not rnd, demo_ids=ctx.demo_ids, prompt_prefix_sha256=sha,
                          prefix_sha256=prefix_sha(prefix.layers), scores=worker.scores(TASK, records), rows=records,
                          seconds=clock() - t, env=env_meta(model))
            if name in ("ICL", "CTKV"):
                ref = json.loads((BBH27 / "runs" / TASK / f"s{seed}" / "A.json").read_text())
                step = "0" if name == "ICL" else "16"
                assert ref["demo_ids"] == ctx.demo_ids
                result["bbh27_reference"] = dict(
                    accuracy=ref["checkpoints"][step]["scores"]["accuracy"],
                    predictions_differing=sum(x["prediction"] != y["prediction"] for x, y in zip(records, ref["checkpoints"][step]["rows"])))
            write_json(path, result)
            s = result["scores"]
            print(f"s{seed} {name}: {100 * s['accuracy']:.1f}  invalid {s['n_invalid']}  pred True {s['n_pred_true']}"
                  + (f"  vs BBH-27 {result['bbh27_reference']}" if "bbh27_reference" in result else ""), flush=True)
            del prefix
    assert model_fingerprint(model) == fingerprint
    print("EVALUATE DONE", flush=True)


# ---------------------------------------------------------------- smoke

def smoke(seed):
    gpu_imports()
    root = HERE / "smoke"
    checks = dict(G.self_test({seed: pools(seed)}))
    tok, model = load_model()
    fingerprint = model_fingerprint(model)
    ctx = Context(model, tok, seed)
    initial, _ = ctx.fit(0)
    sha0 = prefix_sha(initial.layers)
    rng = G.stable_rng(seed, "smoke_fixture")
    seen = {it["ast_sha"] for r in ctx.pools for it in r["diagnostic"]} | {
        it["ast_sha"] for r in ctx.pools for f in G.FAMILIES for label in ("True", "False") for it in r["practice"][f][label]}
    ex_text, ex_tree = G.benchmark_exclusions(bbh_questions())
    fixture = []
    while len(fixture) < 24:
        d = G.draw(G.FAMILIES[len(fixture) % 4], rng)
        if d and G.key(d[0]) not in seen and d[0] not in ex_tree:
            seen.add(G.key(d[0]))
            fixture.append(dict(question=G.render(d[0], rng) + " is", gold=str(G.evaluate(d[0]))))

    def direct(prefix):
        return [K.decode(model, tok, prefix, ctx.direct(it), ctx.spec[2])[0].strip() for it in fixture]

    states = {arm: ArmState(initial.layers, initial.original_length, root / "ckpt" / f"s{seed}" / f"{arm}.pt") for arm in SFT_ARMS}
    assert all(s.round_done == 0 for s in states.values()), "delete smoke/ before rerunning the smoke test"
    checks["identical_prefix_hash_across_arms"] = all(prefix_sha(s.layers) == sha0 for s in states.values())
    step0 = direct(initial)
    checks["identical_step0_direct_predictions"] = all(direct(s.prefix) == step0 for s in states.values())
    it = ctx.pools[0]["diagnostic"][0]
    one = sample(model, tok, initial, ctx.query(it, TRACE_SUFFIX), [seed_int(seed, 0, it["id"], a) for a in range(ATTEMPTS)])
    two = sample(model, tok, initial, ctx.query(it, TRACE_SUFFIX), [seed_int(seed, 0, it["id"], a) for a in range(ATTEMPTS)])
    checks["sampling_leaves_prefix_untouched"] = prefix_sha(initial.layers) == sha0
    checks["sampling_reproducible"] = [x["text"] for x in one] == [x["text"] for x in two]
    del states
    result = dict(seed=seed, sample_rollouts=one, arms={})
    probe = {}
    for arm in SFT_ARMS:
        p = {} if arm == "B" else None
        state = run_arm(ctx, arm, initial, root, rounds=1, probe=p)
        if p is not None:
            probe = p
        rec = state.records[0]["record"]
        after = direct(state.prefix)
        result["arms"][arm] = dict(record=rec, fixture_accuracy=sum(a == f["gold"] for a, f in zip(after, fixture)) / len(fixture),
                                   fixture_valid=sum(a in ("True", "False") for a in after), prefix_sha256=prefix_sha(state.layers),
                                   example_rollouts=[x for x in state.records[0]["rollouts"]][:6])
        del state
        torch.cuda.empty_cache()
    for k in ("finite_loss", "nonzero_cache_gradient", "no_base_model_gradient", "entries_changed", "prefix_length_constant"):
        checks[k] = probe[k]
    a, b, c = (result["arms"][x]["record"] for x in SFT_ARMS)
    checks["A_B_exercise_identity"] = a["practice_ids"] == b["practice_ids"]
    checks["initial_cache_unchanged_after_training"] = prefix_sha(initial.layers) == sha0
    checks["frozen_weight_fingerprint_unchanged"] = model_fingerprint(model) == fingerprint
    checks["arms_diverged"] = len({result["arms"][x]["prefix_sha256"] for x in SFT_ARMS}) == 3
    result.update(checks=checks, bf16_changed_fraction=probe["bf16_changed_fraction"], initial_prefix_sha256=sha0,
                  fixture_step0_accuracy=sum(a == f["gold"] for a, f in zip(step0, fixture)) / len(fixture),
                  n_fixture=len(fixture), env=env_meta(model))
    write_json(root / "smoke.json", result)
    for x in one:
        print("  sample:", repr(x["text"][:160]))
    print("fixture accuracy step 0:", result["fixture_step0_accuracy"], {k: v["fixture_accuracy"] for k, v in result["arms"].items()})
    print("changed fraction after one step:", probe["bf16_changed_fraction"])
    failed = {k: v for k, v in checks.items() if not v}
    print(f"smoke: {len(checks) - len(failed)}/{len(checks)} checks pass", failed or "")
    assert not failed


# ---------------------------------------------------------------- report

def report():
    import numpy as np
    plan_ = json.loads((HERE / "plan.json").read_text())
    acc, rows_out, per_seed, curves = {}, [], [], {}
    for seed in SEEDS:
        for f in sorted((HERE / "eval" / f"s{seed}").glob("*.json")):
            r = json.loads(f.read_text())
            if r["endpoint"]:
                acc[(r["arm"], seed)] = np.array([x["exact_match"] for x in r["rows"]], float)
                ids = [x["row_id"] for x in r["rows"]]
                s = r["scores"]
                per_seed.append(dict(seed=seed, arm=r["arm"], accuracy=100 * s["accuracy"], n_correct=s["n_correct"], n=s["n_scored"],
                                     n_invalid=s["n_invalid"], n_pred_true=s["n_pred_true"], n_gold_true=s["n_gold_true"]))
                rows_out += [dict(seed=seed, arm=r["arm"], **{k: x[k] for k in ("row_id", "gold", "prediction", "raw_generated_text", "exact_match", "valid_format")})
                             for x in r["rows"]]
            else:
                curves[(r["arm"], int(r["checkpoint"].rsplit("round", 1)[1]), seed)] = 100 * r["scores"]["accuracy"]
    assert len(rows_out) == len(ARMS) * len(SEEDS) * plan_["n_test"], len(rows_out)
    M = {arm: np.stack([acc[(arm, s)] for s in SEEDS]) for arm in ARMS}
    n_q = M["ICL"].shape[1]
    rng = np.random.default_rng(G.BASE_SEED)
    si = rng.integers(0, len(SEEDS), (10000, len(SEEDS)))
    qi = rng.integers(0, n_q, (10000, n_q))
    contrasts = []
    for x, y, what in CONTRASTS:
        d = M[x] - M[y]
        boot = np.array([d[s][:, q].mean() for s, q in zip(si, qi)]) * 100
        contrasts.append(dict(contrast=f"{x}-{y}", meaning=what, diff=100 * d.mean(), lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5),
                              per_seed=[100 * d[i].mean() for i in range(len(SEEDS))],
                              wrong_to_correct=int((d > 0).sum()), correct_to_wrong=int((d < 0).sum())))
    rounds, rolls = [], []
    for seed in SEEDS:
        for arm in SFT_ARMS:
            st = __import__("torch").load(HERE / "ckpt" / f"s{seed}" / f"{arm}.pt", map_location="cpu")
            for rec in st["records"]:
                rounds.append(rec["record"])
                rolls += [dict(seed=seed, arm=arm, **x) for x in rec["rollouts"]]
    with open(HERE / "rounds.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rounds)
    for name, data in (("rollouts.jsonl.gz", rolls), ("predictions.jsonl.gz", rows_out)):
        with gzip.open(HERE / name, "wt") as f:
            f.writelines(json.dumps(r) + "\n" for r in data)
    for name, data in (("per_seed.csv", per_seed), ("contrasts.csv", [{**c, "per_seed": " / ".join(f"{v:+.1f}" for v in c["per_seed"])} for c in contrasts])):
        with open(HERE / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    L = ["# Boolean correction SFT: generated results", "",
         f"Generated by `run.py report`. Strict exact match on the {n_q} fixed test questions, %, direct answer (greedy, 1 token). "
         "Intervals: 10,000 paired draws resampling the three prompt seeds and the common question IDs (seed 4705); descriptive.", "",
         "## Endpoint accuracy", "", "| arm | " + " | ".join(f"seed {s}" for s in SEEDS) + " | mean | invalid outputs | predicted True (gold True) |", "|---|" + "---|" * (len(SEEDS) + 3)]
    for arm in ARMS:
        ps = [p for p in per_seed if p["arm"] == arm]
        L.append(f"| {arm} | " + " | ".join(f"{p['accuracy']:.1f}" for p in ps) + f" | **{np.mean([p['accuracy'] for p in ps]):.2f}** | "
                 + " / ".join(str(p["n_invalid"]) for p in ps) + " | " + " / ".join(f"{p['n_pred_true']} ({p['n_gold_true']})" for p in ps) + " |")
    L += ["", "## Paired contrasts", "", "| contrast | meaning | difference [95% CI] | per seed | wrong→correct | correct→wrong |", "|---|---|---|---|---|---|"]
    for c in contrasts:
        L.append(f"| {c['contrast'].replace('-', ' − ')} | {c['meaning']} | **{c['diff']:+.2f}** [{c['lo']:+.2f}, {c['hi']:+.2f}] | "
                 + " / ".join(f"{v:+.1f}" for v in c["per_seed"]) + f" | {c['wrong_to_correct']} | {c['correct_to_wrong']} |")
    L += ["", "## Accuracy after each round (descriptive; the endpoint is round 4)", "", "| arm | " + " | ".join(f"round {r}" for r in range(1, ROUNDS + 1)) + " |", "|---|" + "---|" * ROUNDS]
    for arm in SFT_ARMS:
        cells = []
        for r in range(1, ROUNDS + 1):
            v = [curves.get((arm, r, s)) if r < ROUNDS else 100 * M[arm][i].mean() for i, s in enumerate(SEEDS)]
            cells.append(f"{np.mean(v):.1f} (" + " / ".join(f"{x:.1f}" for x in v) + ")")
        L.append(f"| {arm} | " + " | ".join(cells) + " |")
    L += ["", "## Curriculum and rollouts", "", "| seed | arm | round | attributable diagnostic errors (neg / prec / rep / group) | diagnostic valid / illegal / truncated / format | curriculum | practice traces valid (of 32) | canonical fallbacks (of 8) | sampled tokens | supervised tokens | loss first → last step |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rounds:
        c, d, p = r["curriculum"], r["diagnostic_status"], r["practice_status"]
        L.append(f"| {r['seed']} | {r['arm']} | {r['round']} | " + " / ".join(str(r["diagnostic_counts"][f]) for f in G.FAMILIES)
                 + f" | {d['valid']} / {d['illegal']} / {d['truncated']} / {d['format']} | {c['rule']}{' → ' + c['family'] if c.get('family') else ''} | "
                 f"{p['valid']} | {r['canonical_fallbacks']} | {r['sampled_tokens']} | {r['supervised_tokens_per_step']} | {r['loss_per_step'][0]:.3f} → {r['loss_per_step'][-1]:.3f} |")
    crounds = [r for r in rounds if r["arm"] == "C"]
    targeted = sum(r["curriculum"]["rule"] == "targeted" for r in crounds)
    diff = sum(r["practice_ids"] != b["practice_ids"] for r in crounds for b in rounds
               if b["arm"] == "B" and (b["seed"], b["round"]) == (r["seed"], r["round"]))
    L += ["", f"C intervention rate: targeted curriculum in **{targeted} of {len(crounds)}** rounds; practice set differs from B's in {diff} of {len(crounds)} rounds.", "",
          "## Cost", "", "| arm | rollouts | sampled tokens | supervised tokens (sum over 16 steps) | rollout seconds | training seconds | peak GPU GiB |", "|---|---|---|---|---|---|---|"]
    for arm in SFT_ARMS:
        rs = [r for r in rounds if r["arm"] == arm]
        L.append(f"| {arm} | {sum(r['rollouts'] for r in rs)} | {sum(r['sampled_tokens'] for r in rs)} | {sum(r['supervised_tokens_per_step'] * STEPS_PER_ROUND for r in rs)} | "
                 f"{sum(r['rollout_seconds'] for r in rs):.0f} | {sum(r['train_seconds'] for r in rs):.0f} | {max(r['peak_gpu_bytes'] for r in rs) / 2 ** 30:.1f} |")
    refs = []
    for seed in SEEDS:
        for name in ("ICL", "CTKV"):
            r = json.loads((HERE / "eval" / f"s{seed}" / f"{name}.json").read_text())
            refs.append(f"{name} s{seed}: {r['bbh27_reference']['predictions_differing']} of {n_q} predictions differ (BBH-27 {100 * r['bbh27_reference']['accuracy']:.1f})")
    L += ["", "## Reference check against BBH-27 arm A (same demonstrations)", "", "; ".join(refs) + ". ICL is deterministic; a 16-step BF16 fit is not bit-reproducible.", "",
          f"Generator/verifier sha256 `{plan_['generator_verifier_sha256']}`; manifest blob `{plan_['manifest_git_blob']}`; prediction rows {len(rows_out)}.", ""]
    (HERE / "REPORT_results.md").write_text("\n".join(L))
    print("\n".join(L[:30]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["plan", "smoke", "train", "evaluate", "report"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = ap.parse_args()
    if args.phase == "plan":
        plan()
    elif args.phase == "smoke":
        smoke(args.seed)
    elif args.phase == "train":
        train(args.seeds)
    elif args.phase == "evaluate":
        evaluate(args.seeds)
    else:
        report()


if __name__ == "__main__":
    main()
