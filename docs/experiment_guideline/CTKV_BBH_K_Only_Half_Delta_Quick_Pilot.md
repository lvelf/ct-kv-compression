<!-- Learned-at timestamp: 2026-11-28 16:54:44 EST (pre-stamp sha256 6727a9a87c2507e705de30576c937736b2e29e8d5828e4be132231d9741c3d26) -->
# BBH Boolean quick validation: fix V, update only K, then apply half-delta

**Local AI execution order**: Run `plan → first` first. As soon as the first trajectory finishes, report the result for Ryan seed 0; after all three finish, give the paired differences. Then automatically run `cross → controls` and compare random demonstrations against refined demonstrations on the same random seeds. Leave `all20` for the expanded validation. Write outputs to the local results directory. The primary metric for this round is accuracy, and differences are measured in percentage points (pp).

## Hypothesis to test

Ryan's approach of fixing V and updating K may already preserve the prediction quality of ICL. Our BBH Stage 3 strategy is to halve the magnitude of the cache update after step 16 finishes. Previously this strategy was applied to trajectories that **update both K and V**. The question now is whether, on trajectories that update only K, shrinking the K displacement still has an independent benefit, and whether Stage 1 demonstration selection can raise accuracy further.

Each K-only trajectory starts from the same initial cache, keeps the model weights and V fixed, and trains only K. Use three states from the same training run to make greedy predictions on the same 200 questions:

| Output | Cache used for prediction | Question answered |
|---|---|---|
| `zero` | Initial K₀, V₀ | What is the cached ICL baseline for this set of demonstrations? |
| `full` | K₁₆ at step 16, V₀ | What does Ryan's original strategy achieve? |
| `half` | K₀ + 0.5 × (K₁₆ − K₀), V₀ | Which predictions change when our update-magnitude control is added on top of Ryan's strategy? |

The coefficient 0.5 and the 16 steps are fixed in advance. half and full share one training pass; half needs one additional evaluation. The interpolation is computed in FP32 and then cast back to the cache dtype, and V is checked layer by layer to be exactly identical to its initialization value. The control group trains K/V jointly as in the original CT-KV and applies half-delta to both tensors together. Stage 2 uniformly uses dense and keeps 100% of the cache.

## Queue

| Command | New training trajectories | Demonstrations as follows | What can be reported |
|---|---:|---|---|
| `first` | 3 | Ryan's original 10-shot, seeds 0, 1, 2, keeping the original order | **Directly answers whether the combination has a benefit**: same-seed K-only half minus K-only full, and additionally report the difference relative to zero. The historical full is 87%, 86%, 85%, with a mean of 86%. |
| `cross` | 6 | Our seeds 1000, 1001, 1002; each seed runs both A (random) and D (refined), K-only | Compare half and full separately for A and for D. Compare D with A under the same readout strategy to isolate the effect of demonstration selection. |
| `controls` | 6 | The same A and D demonstrations, same order and test questions, changed to joint K/V training | D + K-only half versus D + KV half isolates the effect of freezing V; versus A + KV full, it gives the net gain relative to the original CT-KV. |
| `all20` | 68 more after the first three batches finish | The fixed A and D, seeds 1000–1019 × two training scopes | On the full panel, report same-question, same-seed paired differences and intervals. Report Ryan's 0–2 separately. |

D directly reuses the Stage 1 results in the repository's `selection.jsonl`. In this panel each D group is 6 True / 4 False, which comes from the support-pool distribution and feature matching. A also reads the same list, keeping the already frozen sampling and order. Ryan's seeds use his original demonstrations and order; **86% is specific to Ryan's original three demonstration groups**. Do not subtract it directly from D's accuracy.

## Run locally

Run from inside the repository, using a Python/CUDA environment that can run the original BBH. The model is `meta-llama/Meta-Llama-3-8B-Instruct`, revision `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2`. If the cache is not at the standard path, point `BBH_SNAPSHOT` at the local snapshot directory for this revision. The commands below extract the pinned revisions from Git objects and do not require switching the working branch.

```bash
set -euo pipefail
repo="$(git rev-parse --show-toplevel)"
cd "$repo"
git fetch origin refs/heads/main:refs/remotes/origin/main refs/heads/eval/bbh:refs/remotes/origin/eval/bbh
main_ref=3c62c860e7dc5f1507f5b00e3abb1554d77c4e9d
bbh_ref=6c630fe56763f7ba449ab3300878a6ee1b616e88
kit_path=results/bbh_llama3_8b/tuning_mechanisms_2026-11-28/source
run_dir="$repo/results/ctkv_bbh_k_only_half_delta_quick"
mkdir -p "$run_dir/kit"
git archive --format=tar "$bbh_ref:$kit_path" | tar -xf - -C "$run_dir/kit"
git show "$main_ref:results/ctkv_refinement/selection.jsonl" > "$run_dir/selection.jsonl"
git show origin/main:docs/experiment_guideline/CTKV_BBH_K_Only_Half_Delta_Quick_Pilot.md > "$run_dir/protocol.md"
awk '/^```python$/{body=1;next} body && /^```$/{exit} body{print}' "$run_dir/protocol.md" > "$run_dir/run_pilot.py"
export HF_HUB_OFFLINE=1
python -u "$run_dir/run_pilot.py" plan
for phase in first cross controls; do
    python -u "$run_dir/run_pilot.py" "$phase" | tee "$run_dir/$phase.log"
done
```

In the first round, every trajectory prints the three accuracies zero/full/half and saves its result atomically; rerunning skips trajectories that are already complete. `python "$run_dir/run_pilot.py" report` can be run at any time. To extend, run `python -u "$run_dir/run_pilot.py" all20`.

## Reading the results

1. **Look at Ryan's original demonstrations first.** For each seed, report zero, full, half, half − full, and the number of questions changed to correct / changed to incorrect. Check the reproduced full against the three historical numbers 87/86/85. If the deviation is noticeable, first verify the model revision, prompt, dtype, demo order and scoring, and only then interpret the difference. On a single seed, 0.5 pp corresponds to just one question.
2. **Then look at where the gain comes from.** D-K-half minus D-K-full is the contribution of half-delta; D-K-half minus A-K-half is the contribution of demonstration selection; D-K-half minus D-KV-half is the contribution of freezing V. D-K-half minus A-K-full gives the improvement over Ryan's strategy on our panel, and D-K-half minus A-KV-full gives the improvement over the original CT-KV. Additionally report D-K-half minus D-zero, to check whether gradient updates can exceed the ICL of the same set of demonstrations itself.
3. **Distinguish accuracy from prediction bias.** For each state, the per-question predictions, gold, number of True predictions, True/False recall and invalid count are all in `runs/*.json`. List these metrics alongside the reported accuracy. If half is closer to zero and its predictions are almost identical to those of full, state the actual number of questions that changed. You may check whether a very small K update or BF16 rounding leaves the decisions unchanged; accuracy alone cannot prove the mechanism.
4. **Keep pilot results separate from the formal comparison.** With three seeds, report only observed values. Once all 20 seeds are complete, the script runs 5,000 paired resamples over the two dimensions of seed and shared questions. Use D-K-half minus A-K-full as the primary comparison of the combination against Ryan, and fully disclose the other control comparisons; do not select the best seed, interpolation coefficient or state based on the test questions. This test panel has already been used for multiple rounds; even if the interval is above zero, generalizing to new tasks still requires an independent panel.
5. In this round, "our update strategy" is the **Stage 3 half-delta** already run on BBH. It changes the update magnitude that is finally used; training still follows Ryan's leave-one-out demonstrations, answer-token loss, 10% dropout, Adam, cosine learning rate and 16 steps. The 50-step candidate-ranking loss for NLP-LR belongs to a separate experiment; the first round keeps the loss unchanged so that the differences can be interpreted.

Sources: [Ryan's mechanism experiments and scorer](https://github.com/lvelf/ct-kv-compression/tree/6c630fe56763f7ba449ab3300878a6ee1b616e88/results/bbh_llama3_8b/tuning_mechanisms_2026-11-28) · [Frozen Stage 1 demonstrations](https://github.com/lvelf/ct-kv-compression/blob/3c62c860e7dc5f1507f5b00e3abb1554d77c4e9d/results/ctkv_refinement/selection.jsonl) · [Stage 3 BBH baseline and interpolation definition](https://github.com/lvelf/ct-kv-compression/blob/3c62c860e7dc5f1507f5b00e3abb1554d77c4e9d/results/ctkv_stage3_round1/REPORT.md)

## Executable runner

```python
import argparse
import fcntl
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "kit"))
import worker
from bbh_eval.run_llama_icl import MODEL, MODEL_REV
from design import validation_ids

TASK = "boolean_expressions"
cfg = json.loads(worker.MANIFEST.read_text())["tasks"][TASK]
examples = json.loads((ROOT / "kit/data/bbh/boolean_expressions.json").read_text())["examples"]
groups = {(r["seed"], r["arm"]): r["ids"] for line in (ROOT / "selection.jsonl").read_text().splitlines()
          if (r := json.loads(line))["family"] == "bbh" and r["task"] == TASK and r["arm"] in ("A", "D")}
HIST = {0: 87.0, 1: 86.0, 2: 85.0}
PANEL = list(range(1000, 1020))
OUT = ROOT / "runs"
OUT.mkdir(exist_ok=True)
PROTOCOL = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

def make_job(group, seed, scope):
    pool = set(cfg["support_pool_ids"])
    if group == "R":
        original = cfg["seeds"][str(seed)]["demo_ids"][:20]
        ids = original[:10]
        val = validation_ids(TASK, examples, pool - set(original), seed, "historical")
        ratio = None
    else:
        ids = groups[seed, group]
        ratio = sum(examples[i]["target"] == "True" for i in ids) / 10
        if group == "D" and ratio != 0.6:
            raise ValueError("Unexpected Stage 1 label quota")
        available = pool - set(groups[seed, "A"]) - set(groups[seed, "D"])
        val = sorted(available, key=lambda i: hashlib.sha256(f"v1/{seed}/{i}".encode()).digest())[:10]
    job = dict(id=f"{group}_{scope}_{seed}", task=TASK, shots=10, demo_seed=seed, demo_ids=ids,
               val_ids=val, test_ids=cfg["test_ids"], ratio=ratio, method="full", budget=1.0,
               updates=16, optimizer_seed=0, selection_seed=seed, param_mode={"k":"key", "kv":"both"}[scope])
    worker.load_inputs(job)
    return job

def trajectories(phase):
    if phase == "first":
        return [("R", s, "k") for s in HIST]
    seeds = PANEL if phase == "all20" else PANEL[:3]
    scopes = {"cross": ("k",), "controls": ("kv",), "all20": ("k", "kv")}[phase]
    return [(g,s,k) for s in seeds for k in scopes for g in ("A","D")]

def run(model, tok, job, scope):
    import torch
    from bbh_eval.ctkv import Prefix, decode, fit
    spec, inst, demos, _, test, _, _, meta = worker.prepare(job, tok, model.config.max_position_embeddings)
    start = []
    def capture(step, cache):
        assert step == 0
        start.extend((k.detach().clone(),v.detach().clone()) for k,v in cache.layers)
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else ([] if eos is None else [eos])
    newline = tok.encode("\n", add_special_tokens=False) + tok.encode("\n\n", add_special_tokens=False)
    end, profile = fit(model, inst, demos, method="full", budget=1.0, steps=16, microbatch=2,
                       optimizer_seed=0, selection_seed=job["selection_seed"], eos_ids=eos, newline_ids=newline,
                       train_scope=scope, checkpoint_steps=(0,), on_checkpoint=capture)
    assert len(start) == len(end.layers) == model.config.num_hidden_layers
    expected = sum(k.numel() + (v.numel() if scope == "kv" else 0) for k,v in start)
    assert profile["train_scope"] == scope and profile["trainable_numel"] == expected
    with torch.inference_mode():
        if scope == "k":
            assert all(torch.equal(v0, vt) for (_,v0),(_,vt) in zip(start, end.layers)), "V changed"
        assert any(not torch.equal(k0, kt) for (k0,_),(kt,_) in zip(start, end.layers)), "K unchanged"
        def mid(x, y):
            return torch.lerp(x.float(), y.float(), 0.5).to(x.dtype)
        middle = tuple((mid(k0,kt), v0 if scope == "k" else mid(v0,vt))
                       for (k0,v0),(kt,vt) in zip(start,end.layers))
        caches = {"zero": Prefix(tuple(start),end.original_length), "full": end,
                  "half": Prefix(middle,end.original_length)}
        outputs = {}
        for name, cache in caches.items():
            rows = worker.evaluate(TASK, spec[1], test, lambda ids: decode(model, tok, cache, ids, spec[2]))
            outputs[name] = dict(scores=worker.scores(TASK,rows), rows=rows)
    import transformers
    meta.update(model_revision=MODEL_REV, torch=str(torch.__version__), transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(), dtype=str(next(model.parameters()).dtype))
    return dict(protocol=PROTOCOL, job=job, meta=meta, fit=profile, outputs=outputs)

def check(path, job):
    r = json.loads(path.read_text())
    if r["protocol"] != PROTOCOL or r["job"] != job or set(r["outputs"]) != {"zero","full","half"}:
        raise ValueError(f"Incompatible output {path}")
    for obj in r["outputs"].values():
        rows = obj["rows"]
        if [x["row_id"] for x in rows] != job["test_ids"] or obj["scores"] != worker.scores(TASK, rows):
            raise ValueError(f"Incomplete or inconsistent output {path}")
    return r

def report():
    import numpy as np
    records = {}
    for group,seed,scope in trajectories("first") + trajectories("all20"):
        path = OUT / f"{group}_{scope}_{seed}.json"
        if not path.is_file():
            continue
        r = check(path, make_job(group,seed,scope))
        for name, obj in r["outputs"].items():
            records[group,scope,name,seed] = np.array([int(x["exact_match"]) for x in obj["rows"]])
        print(group, seed, scope, "zero/full/half:", " / ".join(
            f"{100*r['outputs'][n]['scores']['accuracy']:.2f}%" for n in ("zero","full","half")),
            "historical K-only full="+str(HIST[seed])+"%" if group=="R" else "")
    contrasts = [(("R","k","half"),("R","k","full")), (("R","k","half"),("R","k","zero")),
                 (("A","k","half"),("A","k","full")), (("D","k","half"),("D","k","full")), (("D","k","full"),("A","k","full")),
                 (("D","k","half"),("A","k","half")), (("D","k","half"),("D","kv","half")),
                 (("D","k","half"),("A","k","full")), (("D","k","half"),("A","kv","full")),
                 (("D","k","half"),("D","k","zero"))]
    for left,right in contrasts:
        seeds = [s for s in (*HIST,*PANEL) if (*left,s) in records and (*right,s) in records]
        if not seeds:
            continue
        d = np.stack([records[left + (s,)] - records[right + (s,)] for s in seeds])
        ci = ""
        if len(seeds)==20:
            rng = np.random.default_rng(4705)
            ns,nq = d.shape
            ws = rng.multinomial(ns,np.ones(ns)/ns,size=5000)
            wq = rng.multinomial(nq,np.ones(nq)/nq,size=5000)
            draws = np.einsum("bi,ij,bj->b",ws,d,wq,optimize=True)*100/(ns*nq)
            low,high = np.quantile(draws,[.025,.975])
            ci = f" paired 95% CI [{low:+.2f}, {high:+.2f}]"
        print(left,"minus",right,f"{100*d.mean():+.2f} pp{ci};",
              f"fixed/broken={int((d>0).sum())}/{int((d<0).sum())};",
              f"seed deltas={dict(zip(seeds,(100*d.mean(axis=1)).round(2).tolist()))}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["plan","first","cross","controls","all20","report"])
    phase = parser.parse_args().phase
    if phase == "report":
        return report()
    if phase == "plan":
        jobs = [make_job(*p) for p in trajectories("first") + trajectories("all20")]
        assert len({j["id"] for j in jobs}) == len(jobs) == 83
        (ROOT / "jobs.jsonl").write_text("".join(json.dumps(j)+"\n" for j in jobs))
        print("Verified 3 Ryan trajectories and 80 panel trajectories, 10 shots and 200 questions each.")
        return
    with (OUT / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        model = None
        for group,seed,scope in trajectories(phase):
            job = make_job(group,seed,scope)
            path = OUT / (job["id"]+".json")
            if path.exists():
                check(path,job)
                continue
            if model is None:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
                from huggingface_hub import snapshot_download
                assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
                snapshot = Path(os.getenv("BBH_SNAPSHOT") or snapshot_download(
                    repo_id=MODEL,revision=MODEL_REV,local_files_only=True))
                if snapshot.name != MODEL_REV:
                    raise ValueError("Expected pinned model snapshot: "+MODEL_REV)
                tok = AutoTokenizer.from_pretrained(snapshot,use_fast=True,local_files_only=True)
                model = AutoModelForCausalLM.from_pretrained(snapshot,torch_dtype=torch.bfloat16,
                    attn_implementation="sdpa",local_files_only=True,low_cpu_mem_usage=True).to("cuda").eval()
            data = run(model,tok,job,scope)
            with tempfile.TemporaryDirectory(dir=OUT) as tmp:
                pending = Path(tmp) / "result.json"
                pending.write_text(json.dumps(data,allow_nan=False)+"\n")
                check(pending,job)
                pending.replace(path)
            print(job["id"], {n: v["scores"]["accuracy"] for n,v in data["outputs"].items()},flush=True)
        report()

if __name__ == "__main__":
    main()
```
