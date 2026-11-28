# BBH Boolean 快速验证：固定 V、只更新 K，再应用 half-delta

**本地 AI 执行顺序**：先跑 `plan → first`。第一条轨迹结束就汇报 Ryan seed 0 的结果，三条结束后给出配对差值。接着自动跑 `cross → controls`，比较相同随机种子上的随机示例与 refined 示例。把 `all20` 留给扩大验证。输出写入本地 results 目录。本轮主指标是准确率，差值以百分点（pp）计。

## 要检验的假设

Ryan 固定 V、更新 K，可能已经保留了 ICL 的预测质量。我们的 BBH Stage 3 策略是在第 16 步结束后把 cache 的更新幅度缩小一半。之前这项策略作用于**同时更新 K 和 V** 的轨迹。现在要问，在只更新 K 的轨迹上，缩小 K 的位移是否还有独立收益，以及 Stage 1 的示例选择能否进一步提高准确率。

每条 K-only 轨迹从同一份初始 cache 开始，把模型权重和 V 固定，只训练 K。用同一次训练的三个状态在相同的 200 道题上做 greedy 预测：

| 输出 | 用于预测的 cache | 回答的问题 |
|---|---|---|
| `zero` | 初始 K₀、V₀ | 这组示例的 cached ICL 基线是多少？ |
| `full` | 第 16 步的 K₁₆、V₀ | Ryan 的原策略得到多少？ |
| `half` | K₀ + 0.5 × (K₁₆ − K₀)、V₀ | 在 Ryan 的策略上加我们的更新幅度控制，改变了哪些预测？ |

系数 0.5 和 16 步预先固定。half 与 full 共享一遍训练；half 需要额外做一次评测。插值在 FP32 计算后转回 cache dtype，逐层检查 V 与初始化值完全一致。对照组按原始 CT-KV 同时训练 K/V，并对两个张量一起做 half-delta。Stage 2 统一使用 dense、保留 100% cache。

## 队列

| 指令 | 新增训练轨迹 | 示例如下 | 可以报告什么 |
|---|---:|---|---|
| `first` | 3 | Ryan 原始 10-shot，seeds 0、1、2，保持原顺序 | **直接回答组合有没有收益**：同 seed 的 K-only half 减 K-only full，另报相对 zero 的差值。历史 full 是 87%、86%、85%，均值 86%。 |
| `cross` | 6 | 我们的 seeds 1000、1001、1002，每个 seed 都跑 A（随机）和 D（refined），K-only | A、D 分别比较 half 和 full。在相同读出策略下比较 D 与 A，隔离示例选择的作用。 |
| `controls` | 6 | 同样的 A、D 示例、相同顺序与测试题，改为联合训练 K/V | D + K-only half 对比 D + KV half，隔离冻结 V 的作用；对比 A + KV full，得到相对原始 CT-KV 的净收益。 |
| `all20` | 前三批跑完后再加 68 | 固定的 A、D，seeds 1000–1019 × 两种训练范围 | 在完整面板上报告同题、同 seed 配对的差值及区间。Ryan 的 0–2 单独报告。 |

D 直接复用仓库 `selection.jsonl` 的 Stage 1 结果。该面板的 D 每组是 6 True / 4 False，来自支持池分布与特征匹配。A 也读取同一清单，保持已冻结的抽样与顺序。Ryan 的种子使用他原先的示例与顺序；**86% 专属于 Ryan 原来的三组示例**。不要把它直接从 D 的准确率中相减。

## 在本地执行

从仓库内运行，使用能跑原 BBH 的 Python/CUDA 环境。模型是 `meta-llama/Meta-Llama-3-8B-Instruct`，版本 `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2`。若缓存不在标准路径，把 `BBH_SNAPSHOT` 指向这个版本的本地 snapshot 目录。以下命令从 Git 对象取出固定版本，不需要切换工作分支。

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

首轮每条轨迹都会打印 zero/full/half 三个准确率并原子保存结果，重新运行会跳过已完成轨迹。可随时执行 `python "$run_dir/run_pilot.py" report`。扩展时执行 `python -u "$run_dir/run_pilot.py" all20`。

## 读结果

1. **先看 Ryan 的原示例。** 每个 seed 报告 zero、full、half、half − full，以及改对/改错的题数。检查复现的 full 与历史 87/86/85 三个数。若偏差明显，先核查模型 revision、prompt、dtype、demo 顺序和计分，再解释差异。0.5 pp 在一个 seed 上只对应一道题。
2. **再看收益来自哪里。** D-K-half 减 D-K-full 是 half-delta 的贡献；D-K-half 减 A-K-half 是选例的贡献；D-K-half 减 D-KV-half 是冻结 V 的贡献。D-K-half 减 A-K-full 给出相对 Ryan 策略在我们面板上的提升，D-K-half 减 A-KV-full 给出相对原始 CT-KV 的提升。另报 D-K-half 减 D-zero，检查梯度更新能否超过同一组示例自身的 ICL。
3. **区分准确率和预测偏置。** 各状态的逐题预测、gold、True 预测数、True/False recall、invalid 数都在 `runs/*.json`。报告准确率的同时列出这些指标。如果 half 更接近 zero 且与 full 的预测几乎相同，写明实际变化题数。可以检查 K 更新很小或 BF16 舍入是否使决策不变，单看准确率不能证明机制。
4. **先导结果和正式比较分开。** 三个 seed 只报告观察值。20 个 seed 齐全后，脚本对 seed 与共用题目两个维度配对重采样 5,000 次。以 D-K-half 减 A-K-full 为组合相对 Ryan 的主比较，完整披露其他对照；不要按测试题选择最佳 seed、插值系数或状态。该测试面板已使用多轮，即使区间高于零，推广到新任务仍需独立面板。
5. 本轮“我们的更新策略”采用已经在 BBH 做过的 **Stage 3 half-delta**。它改变最终使用的更新幅度，训练时仍沿用 Ryan 的留一示例、答案 token 损失、10% dropout、Adam、余弦学习率和 16 步。NLP-LR 的 50 步候选排序损失属于另一项实验，首轮维持损失不变，以便解释差值。

来源：[Ryan 的机制实验与 scorer](https://github.com/lvelf/ct-kv-compression/tree/6c630fe56763f7ba449ab3300878a6ee1b616e88/results/bbh_llama3_8b/tuning_mechanisms_2026-11-28) · [冻结的 Stage 1 示例](https://github.com/lvelf/ct-kv-compression/blob/3c62c860e7dc5f1507f5b00e3abb1554d77c4e9d/results/ctkv_refinement/selection.jsonl) · [Stage 3 的 BBH 基线与插值定义](https://github.com/lvelf/ct-kv-compression/blob/3c62c860e7dc5f1507f5b00e3abb1554d77c4e9d/results/ctkv_stage3_round1/REPORT.md)

## 可执行 runner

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
