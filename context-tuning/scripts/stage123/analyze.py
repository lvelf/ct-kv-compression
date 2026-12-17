"""Only aggregate fully paired task/seed blocks. Keep benchmarks separate."""
import csv
import io
import json
from collections import defaultdict
import numpy as np
from sklearn.metrics import f1_score
from panel import CELLS, READS, require, sha
from bbh_eval.prepare_splits import write_atomically

PAIRS = [("s123","baseline"), ("s1","baseline"), ("s12","s1"),
         ("s13","s1"), ("s123","s12"), ("s123","s13")]
VALUES = ("cache_mib", "select_s", "encode_s", "adapt_s", "ready_s", "eval_s", "total_s")
B = 5000


def csv_file(path, rows):
    buf = io.StringIO()
    if rows:
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_atomically(path, buf.getvalue().encode())


def collect(folder, bundle, validate):
    tasks, jobs, key = bundle
    env = folder / "environment.json"
    env = sha(env) if env.exists() else None
    blocks, done, failures = defaultdict(dict), set(), []
    setup = folder / "setup_error.txt"
    if setup.exists():
        failures.append(dict(id="setup", reason=setup.read_text()))
    for j in jobs:
        path = folder / "raw" / (j["id"] + ".json")
        err = folder / "errors" / (j["id"] + ".txt")
        if not path.exists():
            if err.exists():
                failures.append(dict(id=j["id"], reason=err.read_text()))
            continue
        try:
            rec = json.loads(path.read_bytes())
            task, seed = j["task"], j["seed"]
            require(env is not None, "No environment file")
            validate(rec, j, key, env, tasks[task])
            block = blocks[task,seed]
            records = {}
            for name, c in rec["cells"].items():
                rows = c["rows"]
                gold = [r["gold"] for r in rows]
                require(all(other["gold"] == gold for other in (*block.values(), *records.values())),
                        "Different gold labels across conditions")
                hits = np.array([int(r["exact_match"]) for r in rows], dtype=np.int8)
                f1 = None
                if tasks[task]["family"] == "clf":
                    f1 = 100*f1_score(gold, [r["prediction"] for r in rows], average="macro", zero_division=0)
                fit = rec["fit"]
                metrics = dict(task=task, seed=seed, cell=name, step=c["step"], questions=len(rows),
                               acc_pct=100*hits.mean(), macro_f1_pct=f1,
                               invalid=sum(r["valid_format"] is False for r in rows),
                               fit_peak_mib=fit["adaptation_peak_allocated_bytes"]/2**20,
                               demo_tokens=fit["n_demo_tokens"], kept_tokens=len(fit["retained_demo_indices"]),
                               **{k:c[k] for k in VALUES[:-1]}, total_s=c["ready_s"]+c["eval_s"])
                records[name] = dict(gold=gold, hits=hits, metrics=metrics)
            block.update(records)
            done.add(j["id"])
        except Exception as e:
            failures.append(dict(id=j["id"], reason=str(e)))
    paired = defaultdict(list)
    for (task, seed), block in sorted(blocks.items()):
        if set(block) == set(CELLS):
            paired[task].append(block)
    missing = [j["id"] for j in jobs if j["id"] not in done]
    coverage = dict(complete=not missing and not failures, valid_fits=len(done), expected_fits=len(jobs),
                    endpoints=sum(len(READS[j["tag"]]) for j in jobs if j["id"] in done),
                    predictions=sum(len(READS[j["tag"]])*len(tasks[j["task"]]["test"])
                                    for j in jobs if j["id"] in done),
                    paired_seeds={t:len(paired.get(t, [])) for t in tasks}, missing=missing)
    write_atomically(folder / "coverage.json", (json.dumps(coverage, indent=2)+"\n").encode())
    write_atomically(folder / "failures.json", (json.dumps(failures, indent=2)+"\n").encode())
    return paired, done, coverage


def estimates(blocks):
    return {c:{k:np.array([b[c]["metrics"][k] for b in blocks])
               for k in ("acc_pct","macro_f1_pct", *VALUES)} for c in CELLS}


def summarize(task, blocks, data):
    for c, d in data.items():
        f1 = d["macro_f1_pct"]
        yield dict(task=task, cell=c, n_seeds=len(blocks), n_questions=len(blocks[0][c]["hits"]),
                   acc_pct=d["acc_pct"].mean(), macro_f1_pct=None if f1[0] is None else f1.mean(),
                   **{k:np.median(d[k]) for k in VALUES})


def pair_stats(task, blocks, data, rng, full):
    hits = {c:np.stack([b[c]["hits"] for b in blocks]) for c in CELLS}
    n,q = hits["baseline"].shape
    if full:
        # Same seed and question resamples for all contrasts within this task.
        seed_ids = rng.integers(n, size=(B,n))
        ws = np.eye(n)[seed_ids].sum(axis=1)/n
        wq = rng.multinomial(q, np.full(q,1/q), size=B).astype(float)/q
    for a,b in PAIRS:
        diff = hits[a]-hits[b]
        point = dict(task=task, left=a, right=b, fixed=int((diff>0).sum()), broken=int((diff<0).sum()),
                     gain_pp=100*diff.mean())
        draws = {}
        if full:
            draws["gain_pp"] = 100*np.einsum("bi,ij,bj->b", ws, diff, wq, optimize=True)
        for key in ("cache_mib", "adapt_s", "ready_s", "eval_s", "total_s"):
            label = "cache_saved_pct" if key=="cache_mib" else key[:-2]+"_speedup"
            x,y = data[a][key], data[b][key]
            ratio = 100*(1-x/y) if key=="cache_mib" else y/x
            point[label] = np.median(ratio)
            if full:
                draws[label] = np.median(ratio[seed_ids],axis=1)
        yield point, draws


def with_ci(point, draws):
    row = point.copy()
    for key in ("gain_pp","cache_saved_pct","adapt_speedup","ready_speedup","eval_speedup","total_speedup"):
        row[key+"_lo"], row[key+"_hi"] = np.quantile(draws[key], [.025,.975]) if draws else (None,None)
    return row


def pooled(results):
    rows = [r for r,_ in results]
    point = dict(task="ALL", left=rows[0]["left"], right=rows[0]["right"],
                 **{k:sum(r[k] for r in rows) for k in ("fixed","broken")})
    draws = {}
    for k in ("gain_pp","cache_saved_pct","adapt_speedup","ready_speedup","eval_speedup","total_speedup"):
        point[k] = np.mean([r[k] for r in rows])
        if results[0][1]:
            draws[k] = np.mean([d[k] for _,d in results],axis=0)
    return with_ci(point, draws)


def delta(row):
    s = f"{row['gain_pp']:+.2f}"
    if row["gain_pp_lo"] is not None:
        s += f" [{row['gain_pp_lo']:+.2f}, {row['gain_pp_hi']:+.2f}]"
    return s


def report(folder, suite, bundle, validate):
    paired, done, cov = collect(folder, bundle, validate)
    full = cov["complete"]
    task_rows, raw, contrasts, groups = [], [], [], defaultdict(list)
    rng = np.random.default_rng(4705)
    for task, blocks in paired.items():
        data = estimates(blocks)
        raw.extend(b[c]["metrics"] for b in blocks for c in CELLS)
        task_rows.extend(summarize(task, blocks, data))
        for point, draws in pair_stats(task, blocks, data, rng, full):
            contrasts.append(with_ci(point, draws))
            groups[point["left"],point["right"]].append((point, draws))
    contrasts.extend(pooled(res) for res in groups.values())
    summary = []
    if paired:
        for c in CELLS:
            rows = [r for r in task_rows if r["cell"]==c]
            f1 = [r["macro_f1_pct"] for r in rows if r["macro_f1_pct"] is not None]
            summary.append(dict(cell=c, complete=full, tasks=len(rows), classifier_tasks=len(f1),
                                macro_f1_pct=np.mean(f1) if f1 else None,
                                **{k:np.mean([r[k] for r in rows]) for k in ("acc_pct", *VALUES)}))
    for name, rows in (("per_seed",raw), ("per_task",task_rows), ("summary",summary), ("paired",contrasts)):
        csv_file(folder / (name+".csv"), rows)
    title = "BBH" if suite=="bbh" else "NLP-LR"
    state = "Complete" if full else "INCOMPLETE — provisional only"
    status = (f"{title} | {state} | {len(done)}/{cov['expected_fits']} fits, "
              f"{len(paired)}/{len(bundle[0])} tasks with at least one paired seed")
    print(status, flush=True)
    head = [f"## {status}", ""]
    detail = [f"## {title} by task", ""]
    if not paired:
        head.append("No complete five-condition block. See coverage.json and failures.json.")
        return "\n".join(head), "", done
    head.extend(["|Method|Acc %|KV MiB|Adapt s|Ready s|Eval s|Ready + eval s|", "|---|---:|---:|---:|---:|---:|---:|"])
    for r in summary:
        head.append(f"|{r['cell']}|{r['acc_pct']:.2f}|{r['cache_mib']:.3f}|{r['adapt_s']:.3f}|"
                    f"{r['ready_s']:.3f}|{r['eval_s']:.3f}|{r['total_s']:.3f}|")
    main = {r["task"]:r for r in contrasts if (r["left"],r["right"])==PAIRS[0]}
    m = main["ALL"]
    head.extend(["", f"s123 − baseline: {delta(m)} pp. KV saved {m['cache_saved_pct']:.1f}%. "
                 f"Paired speedups: adaptation {m['adapt_speedup']:.2f}×, "
                 f"ready {m['ready_speedup']:.2f}×, ready + eval {m['total_speedup']:.2f}×."])
    if full:
        for label, key, threshold in (("Accuracy","gain_pp",0), ("Cache savings","cache_saved_pct",0),
                                      ("Ready speedup","ready_speedup",1), ("Total speedup","total_speedup",1)):
            lo,hi = m[key+"_lo"], m[key+"_hi"]
            verdict = "improved" if lo>threshold else "worse" if hi<threshold else "inconclusive"
            head.extend(["",f"{label} {verdict} (95% paired interval {lo:.3f} to {hi:.3f})."])
    detail.extend(["|Task|Seeds|Base %|s123 %|Δ pp [95% CI]|Fixed / broken|KV saved %|Adapt ×|Ready ×|Total ×|",
                   "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    acc = {(r["task"],r["cell"]):r["acc_pct"] for r in task_rows}
    for t,blocks in paired.items():
        r = main[t]
        detail.append(f"|{t}|{len(blocks)}|{acc[t,'baseline']:.2f}|{acc[t,'s123']:.2f}|{delta(r)}|"
                      f"{r['fixed']} / {r['broken']}|{r['cache_saved_pct']:.1f}|{r['adapt_speedup']:.2f}|"
                      f"{r['ready_speedup']:.2f}|{r['total_speedup']:.2f}|")
    detail.extend(["", "Each task has equal weight. Accuracy averages across seeds. Times and sizes use "
                   "within-task medians. Ratios pair seeds before aggregation. Counts cover seed–question pairs. "
                   "Ready includes selection, encoding, prefill, pruning and updates. Eval uses encoded queries. "
                   "Peak memory refers to the full fit. Only complete suites receive intervals."])
    return "\n".join(head), "\n".join(detail), done
