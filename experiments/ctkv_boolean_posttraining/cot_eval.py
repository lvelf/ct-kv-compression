"""CoT-style evaluation of the frozen endpoint caches (added after the guideline run; not part of its primary endpoint).

Same five caches per seed and the same 200 test questions, but the test query asks for the reduction chain and the
answer is read from the end of the generated line. Greedy, at most 256 new tokens, stop at newline.

  python experiments/ctkv_boolean_posttraining/cot_eval.py run [--seeds 0 1 2]
  python experiments/ctkv_boolean_posttraining/cot_eval.py report

Query suffixes:  trace = the rollout request used during training rounds (contains one worked example)
                 train = the neutral suffix the SFT targets were trained under
Scores:          answer  = the last field of the line is exactly True/False and equals gold (primary)
                 lenient = the last True/False word anywhere in the line equals gold
                 valid   = the whole line is a legal reduction chain (then the answer is necessarily right)
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / "results" / "ctkv_boolean_posttraining"   # outputs of this experiment
import boolgen as G  # noqa: E402
import run as R  # noqa: E402

SUFFIX = dict(trace=R.TRACE_SUFFIX, train=R.TRAIN_SUFFIX)
BATCH = 16


def greedy_batch(model, tok, prefix, queries):
    """Greedy continuation of equal-length queries from one shared prefix."""
    torch, K = R.torch, R.K
    n = len(queries)
    device = next(model.parameters()).device
    cache = K._cache(prefix.layers, n)
    ids = K._tensor(queries, device)
    absolute = prefix.original_length
    stop = model.generation_config.eos_token_id
    eos = set(stop if isinstance(stop, (tuple, list)) else [stop]) | {tok.eos_token_id}
    tokens, texts, done = [[] for _ in range(n)], [""] * n, [False] * n
    with torch.inference_mode():
        for _ in range(R.CAP):
            out = model.model(input_ids=ids, past_key_values=cache, use_cache=True,
                              position_ids=K._positions(n, ids.shape[1], absolute, device))
            cache = out.past_key_values
            nxt = model.lm_head(out.last_hidden_state[:, -1, :]).argmax(-1).tolist()
            for b in range(n):
                if done[b]:
                    continue
                tokens[b].append(nxt[b])
                texts[b] = tok.decode(tokens[b], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                done[b] = nxt[b] in eos or "\n" in texts[b]
            if all(done):
                break
            absolute += ids.shape[1]
            ids = K._tensor(nxt, device)[:, None]
    del cache
    return [dict(text=texts[b].partition("\n")[0].strip(), n_tokens=len(tokens[b]), hit_cap=not done[b]) for b in range(n)]


def score(question, gold, text):
    last = text.split("=>")[-1].strip()
    words = re.findall(r"True|False", text)
    v = G.verify(G.question_tree(question), text)
    return dict(answer=last if last in ("True", "False") else None, exact_match=last == gold,
                lenient_match=bool(words) and words[-1] == gold, status=v["status"], n_fields=len(text.split("=>")),
                bare_literal=text in ("True", "False"))


def run(seeds):
    R.gpu_imports()
    torch = R.torch
    tok, model = R.load_model()
    fingerprint = R.model_fingerprint(model)
    for seed in seeds:
        ctx = R.Context(model, tok, seed)
        rows = ctx.data["rows"]
        length = len(ctx.inst) + sum(len(d[0]) for d in ctx.demos)
        for arm in R.ARMS:
            name = f"{arm}_round{R.ROUNDS}" if arm in R.SFT_ARMS else arm
            prefix = None
            for sname, suffix in SUFFIX.items():
                path = HERE / "eval_cot" / f"s{seed}" / f"{arm}_{sname}.json"
                if path.exists():
                    continue
                prefix = prefix or R.load_prefix(HERE, seed, name, length)
                t = R.clock()
                groups = defaultdict(list)
                for i in ctx.data["test"]:
                    q = R.encode_example(tok, f"{rows[i]['input']}\n{suffix}")[0]
                    groups[len(q)].append((i, q))
                records = {}
                for same in groups.values():
                    for b in range(0, len(same), BATCH):
                        chunk = same[b:b + BATCH]
                        for (i, _), g in zip(chunk, greedy_batch(model, tok, prefix, [q for _, q in chunk])):
                            records[i] = dict(row_id=i, gold=rows[i]["target"], **g, **score(rows[i]["input"], rows[i]["target"], g["text"]))
                recs = [records[i] for i in ctx.data["test"]]
                n = len(recs)
                summary = dict(accuracy=sum(r["exact_match"] for r in recs) / n, lenient=sum(r["lenient_match"] for r in recs) / n,
                               valid_chain=sum(r["status"] == "valid" for r in recs) / n, bare_literal=sum(r["bare_literal"] for r in recs) / n,
                               no_answer=sum(r["answer"] is None for r in recs) / n, mean_tokens=sum(r["n_tokens"] for r in recs) / n,
                               hit_cap=sum(r["hit_cap"] for r in recs))
                R.write_json(path, dict(seed=seed, arm=arm, suffix=sname, scores=summary, rows=recs, seconds=R.clock() - t))
                print(f"s{seed} {arm} {sname}: answer {100 * summary['accuracy']:.1f} lenient {100 * summary['lenient']:.1f} valid chain "
                      f"{100 * summary['valid_chain']:.1f} bare {100 * summary['bare_literal']:.1f} no answer {100 * summary['no_answer']:.1f} "
                      f"tokens {summary['mean_tokens']:.0f} cap {summary['hit_cap']}  {R.clock() - t:.0f}s", flush=True)
            del prefix
            torch.cuda.empty_cache()
    assert R.model_fingerprint(model) == fingerprint
    print("COT DONE", flush=True)


def report():
    import numpy as np
    L = ["## CoT-style evaluation (added after the guideline run)", "",
         "Same frozen caches and the same 200 questions; the query asks for the reduction chain and the answer is the last field "
         "of the generated line (greedy, ≤256 tokens). `direct` repeats the one-token endpoint above. Mean of three seeds, per seed in brackets.", ""]
    direct = {(a, s): json.loads((HERE / "eval" / f"s{s}" / f"{a}.json").read_text()) for a in R.ARMS for s in R.SEEDS}
    D = {a: np.stack([[x["exact_match"] for x in direct[(a, s)]["rows"]] for s in R.SEEDS]).astype(float) for a in R.ARMS}
    M = {}
    for sname in SUFFIX:
        res = {(a, s): json.loads((HERE / "eval_cot" / f"s{s}" / f"{a}_{sname}.json").read_text()) for a in R.ARMS for s in R.SEEDS}
        M[sname] = {a: np.stack([[x["exact_match"] for x in res[(a, s)]["rows"]] for s in R.SEEDS]).astype(float) for a in R.ARMS}
        L += [f"### Query suffix: {sname}", "", f"> {SUFFIX[sname]}", "",
              "| arm | direct | CoT answer | lenient (last literal anywhere) | fully legal chain | bare literal only | no answer | mean tokens |", "|---|---|---|---|---|---|---|---|"]
        for a in R.ARMS:
            sc = [res[(a, s)]["scores"] for s in R.SEEDS]
            f = lambda k: f"{100 * np.mean([x[k] for x in sc]):.1f}"
            L.append(f"| {a} | {100 * D[a].mean():.2f} | **{100 * np.mean([x['accuracy'] for x in sc]):.2f}** (" + " / ".join(f"{100 * x['accuracy']:.1f}" for x in sc)
                     + f") | {f('lenient')} | {f('valid_chain')} | {f('bare_literal')} | {f('no_answer')} | {np.mean([x['mean_tokens'] for x in sc]):.0f} |")
        L.append("")
    rng = np.random.default_rng(G.BASE_SEED)
    si = rng.integers(0, 3, (10000, 3))
    qi = rng.integers(0, 200, (10000, 200))

    def ci(d):
        boot = np.array([d[s][:, q].mean() for s, q in zip(si, qi)]) * 100
        return f"**{100 * d.mean():+.2f}** [{np.percentile(boot, 2.5):+.2f}, {np.percentile(boot, 97.5):+.2f}] (" + " / ".join(f"{100 * d[i].mean():+.1f}" for i in range(3)) + ")"

    L += ["### Paired contrasts (CoT answer; 95% paired bootstrap over seeds and question IDs; per seed in brackets)", "",
          "| contrast | trace suffix | train suffix |", "|---|---|---|"]
    for x, y in (("C", "B"), ("B", "A"), ("B", "ICL"), ("C", "ICL"), ("A", "ICL"), ("CTKV", "ICL")):
        L.append(f"| {x} − {y}, both CoT | " + " | ".join(ci(M[s][x] - M[s][y]) for s in SUFFIX) + " |")
    for a in R.ARMS:
        L.append(f"| {a}: CoT − direct | " + " | ".join(ci(M[s][a] - D[a]) for s in SUFFIX) + " |")
    L.append(f"| best SFT CoT (B) − ICL direct | " + " | ".join(ci(M[s]["B"] - D["ICL"]) for s in SUFFIX) + " |")
    L.append("")
    (HERE / "REPORT_cot.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["run", "report"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(R.SEEDS))
    a = ap.parse_args()
    run(a.seeds) if a.phase == "run" else report()
