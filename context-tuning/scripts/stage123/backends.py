"""Paired training runs. The two checkpoints share one optimizer and schedule."""
import os
from pathlib import Path
from functools import partial
from time import perf_counter

from panel import CT, MODEL_REV, MODELS, READS, STEPS, require, select


def clock():
    import torch
    torch.cuda.synchronize()
    return perf_counter()


def load(suite):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel
    from huggingface_hub import snapshot_download
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Need a BF16 CUDA device")
    require(transformers.__version__ == "4.47.1", "Use the original transformers==4.47.1 environment")
    bbh = suite == "bbh"
    torch.backends.cuda.matmul.allow_tf32 = not bbh
    env_name = "BBH_SNAPSHOT" if bbh else "GPT2_SNAPSHOT"
    src = os.getenv(env_name)
    if not src:
        for cache in ([None] if bbh else [str(CT / ".cache"), None]):
            try:
                src = snapshot_download(MODELS[suite], revision=MODEL_REV if bbh else "main",
                                        cache_dir=cache, local_files_only=True)
                break
            except (FileNotFoundError, ValueError, OSError):
                continue
    require(src and Path(src).is_dir(), f"Set {env_name} to a local snapshot for {MODELS[suite]}")
    if bbh:
        require(Path(src).name == MODEL_REV, "Unexpected BBH model revision")
    tok = AutoTokenizer.from_pretrained(src, use_fast=True, local_files_only=True)
    opts = dict(torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
    if bbh:
        model = AutoModelForCausalLM.from_pretrained(src, low_cpu_mem_usage=True, **opts)
    else:
        tok.pad_token = tok.eos_token
        cfg = GPT2Config.from_pretrained(src, local_files_only=True, attn_pdrop=0.0,
                 embd_pdrop=0.0, resid_pdrop=0.0, summary_first_dropout=0.0)
        model = GPT2LMHeadModel.from_pretrained(src, config=cfg, **opts)
    env = dict(model=MODELS[suite], revision=Path(src).name, gpu=torch.cuda.get_device_name(),
               torch=str(torch.__version__), transformers=transformers.__version__, cuda=torch.version.cuda,
               attention="sdpa", dtype="bfloat16")
    print(env, flush=True)
    return model.cuda().eval().requires_grad_(False), tok, env


def snapshot(kv):
    return tuple(tuple(x.detach().cpu() for x in layer) for layer in kv)


def restore(kv):
    return tuple(tuple(x.cuda() for x in layer) for layer in kv)


def cache_bytes(kv):
    return sum(x.numel() * x.element_size() for layer in kv for x in layer)


def endpoint(rows, kv, step, select_s, encode_s, adapt_s, eval_s):
    return dict(step=step, rows=rows, cache_mib=cache_bytes(kv)/2**20, select_s=select_s,
                encode_s=encode_s, adapt_s=adapt_s, ready_s=select_s+encode_s+adapt_s, eval_s=eval_s)


def bbh(job, data, model, tok, warmup=False):
    import worker
    from bbh_eval.ctkv import Prefix, decode, fit
    task, spec, rows = job["task"], data["spec"], data["rows"]
    cap = spec[2]
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else ([] if eos is None else [eos])
    nl = tok.encode("\n", add_special_tokens=False) + tok.encode("\n\n", add_special_tokens=False)
    test = [(i, rows[i]["input"], worker.encode_example(tok, rows[i]["input"])[0], rows[i]["target"])
            for i in data["test"]]
    t0 = clock()
    ids = select(data, job["arm"], job["seed"])
    t1 = perf_counter()
    inst = worker.encode_instruction(tok, task, spec)
    pairs = [worker.encode_example(tok, rows[i]["input"], rows[i]["target"]) for i in ids]
    t2 = perf_counter()
    require(ids == job["ids"], "Selection drift")
    n = sum(len(x[0]) for x in pairs)
    require(len(inst)+n+max(len(x[2]) for x in test)+cap <= model.config.max_position_embeddings,
            "Prefix + query + answer exceeds context")
    saved = {}

    def capture(step, cache):
        elapsed = clock() - start
        saved[step] = (snapshot(cache.layers), elapsed)

    start = clock()
    end, profile = fit(model, inst, pairs, method="full" if job["budget"] == 1 else "answer_attention",
                       budget=job["budget"], optimizer_seed=0, selection_seed=job["seed"], steps=16,
                       microbatch=2, eos_ids=eos, newline_ids=nl, train_scope="kv",
                       checkpoint_steps=(8,) if job["tag"] != "AF" else (), on_checkpoint=capture)
    elapsed16 = clock() - start - profile["validation_seconds"]
    keep = max(1, int(n * job["budget"]))
    require(profile["n_retained_demo_tokens"] == keep and end.original_length == len(inst)+n,
            "Wrong budget or RoPE offset")
    require(all(k.shape[2] == v.shape[2] == len(inst)+keep for k,v in end.layers), "Expected physical pruning")
    require(len(profile["loss_per_step"]) == 16 and profile["train_scope"] == "kv", "Wrong optimizer")
    cells = {}
    for name in reversed(READS[job["tag"]]):
        if name in ("s13", "s123"):
            layers, elapsed = saved[8]
            cache, step = Prefix(restore(layers), end.original_length), 8
        else:
            cache, step, elapsed = end, 16, elapsed16
        require(cache_bytes(cache.layers) == profile["retained_cache_bytes"], "Cache byte mismatch")
        before = clock()
        pred = worker.evaluate(task, spec[1], test[:2] if warmup else test,
                               lambda q: decode(model, tok, cache, q, cap))
        cells[name] = endpoint(pred, cache.layers, step, t1-t0, t2-t1, elapsed, clock()-before)
    return dict(cells=cells, fit=profile)


def remap(starts, keep):
    """Empty spans are allowed. A dropped span contributes no held-out positions."""
    from bisect import bisect_left
    return [bisect_left(keep, s) for s in starts]


def nlplr(job, data, model, tok, warmup=False):
    import torch
    import study_nlplr as study
    from data_utils import GSDataset, collate_fn_gs
    from transformers import get_cosine_schedule_with_warmup
    from stage2_nlplr import answer_attention, train_batch_tensors, forward_from_cache
    from torch.utils.data import DataLoader
    task = job["task"]
    model.eval()
    study.set_all_seeds(0)
    # The common set was frozen using the original prefix lengths, before pruning.
    tests = study.load_tests(task)
    require(len(tests) == data["test_count"], "Test file drift")
    wanted = set(data["test"])
    tests = [(i,x) for i,x in tests if i in wanted]
    t0 = clock()
    ids = select(data, job["arm"], job["seed"])
    t1 = perf_counter()
    demos = [data["rows"][i] for i in ids]
    prefix, starts, _ = study.build_eval(tok, demos, [])
    t2 = perf_counter()
    require(ids == job["ids"], "NLP-LR demo mismatch")
    ref, ref_starts, items = study.build_eval(tok, demos, tests[:2] if warmup else tests)
    require(items and torch.equal(prefix, ref) and starts == ref_starts, "No queries or prefix mismatch")
    if not warmup:
        require({x["test_id"] for x in items} == wanted, "Missing common questions")
    P, device = len(prefix), next(model.parameters()).device
    early, total = STEPS["nlplr"]
    torch.cuda.reset_peak_memory_stats()
    start = clock()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        kv = model(input_ids=prefix[None, :].to(device), use_cache=True).past_key_values
    kv = tuple(tuple(x.detach().to(torch.bfloat16).clone() for x in layer) for layer in kv)
    prefilled = clock()
    ds = GSDataset(dict(enumerate(demos)), tok, pad_side="right", past_kv_len=P)
    require(len(ds) > 0 and len(starts) == len(demos), "No usable demonstrations")
    keep = list(range(P))
    if job["budget"] < 1:
        # Keep the same subsequent order and dropout RNG stream as a dense fit.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            scores = answer_attention(model, kv, P, ds, starts, device)
        require(bool(torch.isfinite(scores).all()), "Non-finite attention scores")
        idx = torch.argsort(scores, descending=True, stable=True)[:max(1, int(P*job["budget"]))].sort().values
        keep = idx.tolist()
        kv = tuple(tuple(x.index_select(2, idx) for x in layer) for layer in kv)
        starts = remap(starts, keep)
        del scores, idx
    selected = clock()
    L = len(keep)
    require(all(k.shape[2] == v.shape[2] == L for k,v in kv), "Wrong cache length")
    loader = DataLoader(ds, batch_size=len(ds), shuffle=True, num_workers=0,
                        collate_fn=partial(collate_fn_gs, dataset=ds))
    params = [x.requires_grad_(True) for pair in kv for x in pair]
    optim = torch.optim.AdamW(params, lr=study.LR, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(optim, num_warmup_steps=0, num_training_steps=total)
    model.train()
    excluded, losses = 0., []
    for step in range(1, total+1):
        (batch,) = loader
        x, mask, labels, km = train_batch_tensors(batch, starts, L, device, study.TOKEN_DROPOUT)
        # L indexes the compact cache, P is the original absolute offset.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = forward_from_cache(model, kv, P, x, mask, km, labels=labels).loss
        loss.backward()
        losses.append(loss.item())
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optim.step()
        sched.step()
        optim.zero_grad(set_to_none=True)
        if step == early and job["tag"] != "AF":
            before = clock()
            early_s = before - start
            saved = snapshot(kv)
            excluded = clock() - before
    full_s = clock()-start-excluded
    peak = torch.cuda.max_memory_allocated()
    require(len(losses) == total == sched.last_epoch, "Wrong schedule")
    model.eval()
    for x in params:
        x.requires_grad_(False)
    del optim, sched
    cells = {}
    for name in reversed(READS[job["tag"]]):
        if name in ("s13","s123"):
            cache, step, elapsed = restore(saved), early, early_s
        else:
            cache, step, elapsed = kv, total, full_s
        t = clock()
        _, raw = study.evaluate(model, cache, P, items, tok.pad_token_id, task)
        seconds = clock()-t
        pred = [dict(row_id=i, prediction=y, gold=g, exact_match=y==g, valid_format=True,
                     option_losses=losses_row) for i,y,g,losses_row in sorted(raw, key=lambda r:r[0])]
        cells[name] = endpoint(pred, cache, step, t1-t0, t2-t1, elapsed, seconds)
    return dict(cells=cells, fit=dict(n_demo_tokens=P, n_instruction_tokens=0, effective_shots=len(ds),
        retained_demo_indices=keep, loss_per_step=losses, prefix_init_seconds=prefilled-start,
        selection_seconds=selected-prefilled, adaptation_peak_allocated_bytes=peak,
        retained_cache_bytes=cache_bytes(kv)))
