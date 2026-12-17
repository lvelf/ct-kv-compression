"""Does writing out the reasoning beat answering directly? Inference-only pre-check on the 27 BBH configurations.

No cache is trained. Two chain-of-thought prompts are compared with the existing direct-answer results of BBH-27 arm A
(results/ctkv_bbh27_head_selection: step 0 = ten-shot ICL, step 16 = CT-KV), on the same seed and the same test IDs.

  S  the same ten demonstrations, each with a rationale the model wrote itself and that ends in the gold label
     (zero-shot attempts first, then attempts prompted with the already verified demonstrations); demonstrations
     without a verified rationale are left out of the prompt
  O  the official BBH three-shot chain-of-thought prompt (hand-written rationales), as a reference

  python experiments/ctkv_cot_precheck/precheck.py plan                              # prompt lengths of the official prompts, no GPU
  python experiments/ctkv_cot_precheck/precheck.py run [--seed 0] [--tasks ...] [--arms S O] [--limit N]     # resumable
  python experiments/ctkv_cot_precheck/precheck.py report [--seed 0]

Run from the repository root with HF_HUB_OFFLINE=1.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from _paths import RESULTS, use  # noqa: E402

use("ctkv_bbh27_head_selection", "ctkv_head_drift_demo_refinement", "ctkv_p2d_pilot", "bbh_kit")

HERE = RESULTS / "ctkv_cot_precheck"   # outputs of this experiment

ATTEMPTS = 8                      # per demonstration and stage; attempt 0 is greedy
TEMPERATURE, TOP_P = 0.7, 0.95
CAP_RATIONALE, CAP_TEST = 512, 768
CONTEXT = 8192
TOKEN_BUDGET, MAX_BATCH = 56000, 48
LEAD = "Let's think step by step.\n"
BASE_SEED = 4705


def gpu_imports():
    global torch, B, load_model, model_fingerprint, env_meta
    import torch
    import bbh27_run as B
    from p2d_lib import env_meta, load_model, model_fingerprint


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    tmp.replace(path)


def seed_int(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps([BASE_SEED, *parts]).encode()).digest()[:8], "big") % (2 ** 63)


# ---------------------------------------------------------------- prompts and scoring

def header(spec):
    description, fmt, _ = spec
    assert fmt.startswith("Answer with only ")
    return (f"{description} Think step by step, then finish with \"So the answer is X.\", where X is only "
            f"{fmt[len('Answer with only '):]}\n\n")


def query_text(question, lead=LEAD):
    return f"Q: {question}\nA: {lead}"


def official_lead(task):
    """The official sports prompt continues on the same line; every other task starts the rationale on a new line."""
    return LEAD if "\nA: " + LEAD in official_prefix(task) else LEAD.rstrip("\n")


def demo_text(question, body, gold):
    return f"Q: {question}\nA: {LEAD}{body}{' ' if body else ''}So the answer is {gold}.\n\n"


def official_prefix(task):
    text = (HERE / "official_cot" / f"{task}.txt").read_text()
    assert text.startswith("BENCHMARK DATA SHOULD NEVER APPEAR")
    return text.split("-----\n", 1)[1].rstrip("\n") + "\n\n"


ANSWER = re.compile(r"answer is", re.IGNORECASE)


def finished(text, fewshot):
    """Stop after the sentence that states the answer; in few-shot format also at the blank line between examples."""
    if "\nQ:" in text or (fewshot and "\n\n" in text):
        return True
    hits = list(ANSWER.finditer(text))
    return bool(hits) and bool(re.search(r"[\n]|\.\s*$", text[hits[-1].end():]))


CLAUSE = re.compile(r"(?:\b(?:so|therefore|thus|hence|and)\b,?\s*)?(?:\bthe\s+)?(?:(?:final|correct|right)\s+)?answer is", re.IGNORECASE)


def extract(text):
    """(answer string or None, rationale body before the clause that states the answer)."""
    text = re.split(r"\nQ:", text)[0]
    hits = list(CLAUSE.finditer(text))
    if not hits:
        return None, text.strip()
    m = hits[-1]
    tail = text[m.end():].split("\n")[0].strip().lstrip(":").strip()
    tail = tail.strip("*\"'` ").rstrip(".").strip("*\"'` ")
    body = text[:m.start()].rstrip(" \t,;:")
    cut = max(body.rfind("\n"), body.rfind(". "), body.rfind(".\n")) + 1
    fragment = body[cut:].strip()
    if fragment and fragment[-1] not in ".!?":
        # the answer clause closed a sentence: keep a real last step ("37 - -26 = 63"), drop a bare connective ("This means")
        body = body + "." if len(fragment.split()) >= 4 or re.search(r"\d", fragment) else body[:cut]
    body = re.sub(r"[ \t]+\n", "\n", re.sub(r"\n\s*\n+", "\n", body)).strip()
    return tail, body


def normalise(answer, fmt):
    a = answer.strip()
    if "letter" in fmt:
        m = re.match(r"\(?([A-Za-z])\)?(?![A-Za-z])", a)
        return f"({m.group(1).upper()})" if m else a
    if "integer" in fmt:
        m = re.search(r"-?\d+", a.replace(",", "").replace("−", "-"))
        return m.group(0) if m else a
    if "sequence" in fmt:
        return " ".join(a.lower().split())
    m = re.match(r"[A-Za-z]+", a)
    return m.group(0).lower() if m else a.lower()


def match(answer, gold, fmt):
    return answer is not None and normalise(answer, fmt) == normalise(gold, fmt)


# ---------------------------------------------------------------- batched generation from a shared prefix

def prefill(model, ids):
    """KV of the shared prefix: [1, heads, len(ids), dim] per layer."""
    with torch.inference_mode():
        out = model.model(input_ids=torch.tensor([ids], device=model.device), use_cache=True)
    past = out.past_key_values
    return tuple((k.clone(), v.clone()) for k, v in (past.to_legacy_cache() if hasattr(past, "to_legacy_cache") else past))


def generate(model, tok, layers, queries, cap, fewshot, seeds=None, eos=()):
    """Continue every query after the shared prefix. Queries are left-padded; padding is masked and positions are
    counted per row, so each row sees exactly prefix + its own query. seeds[b] None = greedy, otherwise a sampling
    seed (temperature/top-p). Rows that are done are dropped from the batch once half of it is idle."""
    from transformers.cache_utils import DynamicCache
    n, device = len(queries), model.device
    P = layers[0][0].shape[2]
    L = max(map(len, queries))
    ids = torch.full((n, L), tok.eos_token_id, dtype=torch.long, device=device)
    mask = torch.ones((n, P + L), dtype=torch.bool, device=device)
    pos = torch.zeros((n, L), dtype=torch.long, device=device)
    for b, q in enumerate(queries):
        ids[b, L - len(q):] = torch.tensor(q, device=device)
        mask[b, P:P + L - len(q)] = False
        pos[b, L - len(q):] = torch.arange(P, P + len(q), device=device)
    nxt_pos = torch.tensor([P + len(q) for q in queries], device=device)
    cache = DynamicCache.from_legacy_cache(tuple((k.expand(n, -1, -1, -1), v.expand(n, -1, -1, -1)) for k, v in layers))
    gens = [None if seeds is None or seeds[b] is None else torch.Generator().manual_seed(seeds[b]) for b in range(n)]
    tokens, texts, done = [[] for _ in range(n)], [""] * n, [False] * n
    alive = list(range(n))                       # row of the current batch -> original index
    with torch.inference_mode():
        for _ in range(cap):
            out = model.model(input_ids=ids, attention_mask=mask, past_key_values=cache, position_ids=pos, use_cache=True)
            cache = out.past_key_values
            logits = model.lm_head(out.last_hidden_state[:, -1, :]).float()
            choice = logits.argmax(-1)
            rows = [r for r, b in enumerate(alive) if gens[b] is not None]
            if rows:
                probs = torch.softmax(logits[rows] / TEMPERATURE, -1)
                sp, si = probs.sort(-1, descending=True)
                cum = sp.cumsum(-1)
                sp = sp.masked_fill(cum - sp > TOP_P, 0.0)
                cdf = (sp / sp.sum(-1, keepdim=True)).cumsum(-1)
                u = torch.tensor([torch.rand(1, generator=gens[alive[r]]).item() for r in rows], device=device)
                k = torch.searchsorted(cdf, u[:, None].clamp(max=0.999999)).clamp(max=cdf.shape[1] - 1)
                choice[rows] = si.gather(1, k)[:, 0]
            picked = choice.tolist()
            for r, b in enumerate(alive):
                if done[b]:
                    continue
                if picked[r] in eos:
                    done[b] = True
                    continue
                tokens[b].append(picked[r])
                texts[b] = tok.decode(tokens[b], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                done[b] = finished(texts[b], fewshot)
            if all(done[b] for b in alive):
                break
            ids, pos = choice[:, None], nxt_pos[:, None]
            nxt_pos = nxt_pos + 1
            mask = torch.cat([mask, torch.ones((len(alive), 1), dtype=torch.bool, device=device)], 1)
            keep = [r for r, b in enumerate(alive) if not done[b]]
            if len(keep) <= len(alive) // 2:
                sel = torch.tensor(keep, device=device)
                cache.batch_select_indices(sel)
                ids, pos, nxt_pos, mask = ids[sel], pos[sel], nxt_pos[sel], mask[sel]
                alive = [alive[r] for r in keep]
    del cache
    return [dict(text=texts[b], n_tokens=len(tokens[b]), hit_cap=not done[b]) for b in range(n)]


def generate_all(model, tok, layers, queries, cap, fewshot, seeds=None, eos=()):
    """Length-sorted batches sized to a token budget; results in input order."""
    P = layers[0][0].shape[2]
    order = sorted(range(len(queries)), key=lambda i: -len(queries[i]))
    out, i = [None] * len(queries), 0
    while i < len(order):
        size = max(1, min(MAX_BATCH, TOKEN_BUDGET // (P + len(queries[order[i]]) + cap // 2)))
        chunk = order[i:i + size]
        res = generate(model, tok, layers, [queries[j] for j in chunk], cap, fewshot,
                       None if seeds is None else [seeds[j] for j in chunk], eos)
        for j, r in zip(chunk, res):
            out[j] = r
        i += size
        torch.cuda.empty_cache()
    return out


def encode(tok, text, bos=False):
    return ([tok.bos_token_id] if bos else []) + tok.encode(text, add_special_tokens=False)


# ---------------------------------------------------------------- phases

def rationales(model, tok, task, seed, data, eos):
    """Label-verified self-written rationales for the ten historical demonstrations."""
    path = HERE / "rationales" / f"s{seed}" / f"{task}.json"
    if path.exists():
        return json.loads(path.read_text())
    t0 = time.perf_counter()
    rows, spec = data["rows"], data["spec"]
    fmt, demos, head = spec[1], list(data["historical"][seed]), header(spec)
    found, attempts = {}, []

    def stage(name, prefix_text, ids, fewshot):
        layers = prefill(model, encode(tok, prefix_text, bos=True))
        jobs = [(i, a) for i in ids for a in range(ATTEMPTS)]
        res = generate_all(model, tok, layers, [encode(tok, query_text(rows[i]["input"])) for i, _ in jobs], CAP_RATIONALE,
                           fewshot, [None if a == 0 else seed_int("rationale", task, seed, name, i, a) for i, a in jobs], eos)
        del layers
        for (i, a), r in zip(jobs, res):
            ans, body = extract(r["text"])
            ok = match(ans, rows[i]["target"], fmt)
            attempts.append(dict(id=i, stage=name, attempt=a, answer=ans, verified=ok, body_chars=len(body), **r))
            if ok and len(body) >= 20 and i not in found:
                found[i] = dict(stage=name, attempt=a, body=body)

    stage("zero_shot", head, demos, False)
    first = len(found)
    missing = [i for i in demos if i not in found]
    if missing and found:
        stage("bootstrap", head + "".join(demo_text(rows[i]["input"], found[i]["body"], rows[i]["target"]) for i in demos if i in found),
              missing, True)
    kept = [i for i in demos if i in found]
    n_zero = [x for x in attempts if x["stage"] == "zero_shot"]
    result = dict(task=task, seed=seed, demo_ids=demos, kept=kept, dropped=[i for i in demos if i not in found],
                  verified_after_zero_shot=first, verified=len(kept),
                  zero_shot_attempt_accuracy=sum(x["verified"] for x in n_zero) / len(n_zero),
                  zero_shot_greedy_accuracy=sum(x["verified"] for x in n_zero if x["attempt"] == 0) / len(demos),
                  rationale=found and {str(i): found[i] for i in kept}, labels={str(i): rows[i]["target"] for i in demos},
                  attempts=attempts, seconds=time.perf_counter() - t0)
    write_json(path, result)
    return result


def prefix_text(task, arm, data, rat):
    rows = data["rows"]
    if arm == "O":
        return official_prefix(task)
    return header(data["spec"]) + "".join(demo_text(rows[i]["input"], rat["rationale"][str(i)]["body"], rows[i]["target"]) for i in rat["kept"])


def evaluate(model, tok, task, seed, arm, data, rat, eos, limit=None):
    path = HERE / "eval" / f"s{seed}" / arm / f"{task}.json"
    if path.exists() and limit is None:
        return json.loads(path.read_text())
    t0 = time.perf_counter()
    rows, fmt = data["rows"], data["spec"][1]
    text = prefix_text(task, arm, data, rat)
    pre = encode(tok, text, bos=True)
    test = data["test"][:limit]
    lead = official_lead(task) if arm == "O" else LEAD
    queries = [encode(tok, query_text(rows[i]["input"], lead)) for i in test]
    joint = sum(encode(tok, text + query_text(rows[i]["input"], lead), bos=True) != pre + q for i, q in zip(test[:20], queries))
    longest = len(pre) + max(map(len, queries)) + CAP_TEST
    assert longest <= CONTEXT, (task, arm, longest)
    layers = prefill(model, pre)
    res = generate_all(model, tok, layers, queries, CAP_TEST, True, None, eos)
    del layers
    out = []
    for i, r in zip(test, res):
        ans, _ = extract(r["text"])
        out.append(dict(question=i, gold=rows[i]["target"], answer=ans, correct=match(ans, rows[i]["target"], fmt), **r))
    n = len(out)
    result = dict(task=task, seed=seed, arm=arm, n=n, accuracy=sum(r["correct"] for r in out) / n,
                  no_answer=sum(r["answer"] is None for r in out) / n, hit_cap=sum(r["hit_cap"] for r in out),
                  mean_tokens=sum(r["n_tokens"] for r in out) / n, prefix_tokens=len(pre), n_demos=len(rat["kept"]) if arm == "S" else 3,
                  segmentation_mismatches_in_first_20=joint, prefix_sha256=hashlib.sha256(text.encode()).hexdigest(),
                  seconds=time.perf_counter() - t0, rows=out)
    if limit is None:
        write_json(path, result)
    return result


def run(a):
    gpu_imports()
    tok, model = load_model()
    fingerprint = model_fingerprint(model)
    stop = model.generation_config.eos_token_id
    eos = set(stop if isinstance(stop, (list, tuple)) else [stop]) | {tok.eos_token_id}
    man = B.manifest()
    write_json(HERE / "env.json", dict(env=env_meta(model), fingerprint=fingerprint, attempts=ATTEMPTS, temperature=TEMPERATURE,
                                       top_p=TOP_P, cap_rationale=CAP_RATIONALE, cap_test=CAP_TEST, seed=a.seed))
    for task in a.tasks or B.TASKS:
        data = B.task_data(task, man)
        rat = None
        if "S" in a.arms:
            rat = rationales(model, tok, task, a.seed, data, eos)
            print(f"{task}: rationales {rat['verified']}/10 (zero-shot {rat['verified_after_zero_shot']}; attempt accuracy "
                  f"{100 * rat['zero_shot_attempt_accuracy']:.0f}%)  {rat['seconds']:.0f}s", flush=True)
        for arm in a.arms:
            r = evaluate(model, tok, task, a.seed, arm, data, rat, eos, a.limit)
            print(f"{task} {arm}: {100 * r['accuracy']:.1f}  n={r['n']} demos={r['n_demos']} prefix={r['prefix_tokens']} "
                  f"tokens={r['mean_tokens']:.0f} no answer {100 * r['no_answer']:.1f}% cap {r['hit_cap']}  {r['seconds']:.0f}s", flush=True)
        torch.cuda.empty_cache()
    assert model_fingerprint(model) == fingerprint
    print("PRECHECK DONE", flush=True)


def plan():
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download
    tok = AutoTokenizer.from_pretrained(snapshot_download("meta-llama/Meta-Llama-3-8B-Instruct",
                                                          revision="8afb486c1db24fe5011ec46dfbe5b5dccdb575c2", local_files_only=True))
    for f in sorted((HERE / "official_cot").glob("*.txt")):
        text = official_prefix(f.stem)
        answers = [len(tok.encode(x.split("\n\nQ:")[0])) for x in text.split("\nA: " + official_lead(f.stem))[1:]]
        print(f"{f.stem:42s} prefix {len(tok.encode(text)):5d} tokens; exemplars {len(answers)}; rationale tokens {answers}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["plan", "run", "report"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks", nargs="+")
    ap.add_argument("--arms", nargs="+", default=["S", "O"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.phase == "plan":
        plan()
    elif a.phase == "run":
        run(a)
    else:
        import report
        report.main(a.seed)
