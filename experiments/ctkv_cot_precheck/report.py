"""Tables for the chain-of-thought pre-check. Direct-answer comparators are BBH-27 arm A (step 0 = ICL, step 16 = CT-KV)."""
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[2] / "results"
HERE = RESULTS / "ctkv_cot_precheck"   # outputs of this experiment
BBH27 = RESULTS / "ctkv_bbh27_head_selection"
DRAWS = 10000


def load(seeds):
    direct = defaultdict(dict)                      # (task, seed, step) -> {question: (exact, lenient)}
    with gzip.open(BBH27 / "predictions.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            if r["arm"] == "A" and r["step"] in (0, 16):
                direct[(r["task"], r["seed"], r["step"])][r["question"]] = (r["correct"], r["antecedent"])
    tasks = sorted({k[0] for k in direct})
    cot = {}
    for arm, ss in (("S", seeds), ("O", [0])):
        for s in ss:
            for t in tasks:
                p = HERE / "eval" / f"s{s}" / arm / f"{t}.json"
                if p.exists():
                    cot[(arm, t, s)] = json.loads(p.read_text())
    return tasks, direct, cot


def main(seed=0):
    seeds = [s for s in (0, 1, 2) if (HERE / "eval" / f"s{s}" / "S").exists()]
    tasks, direct, cot = load(seeds)
    seeds = [s for s in seeds if all(("S", t, s) in cot for t in tasks)]
    assert seeds and all(("O", t, 0) in cot for t in tasks), "run is incomplete"
    V = {}                                          # arm -> task -> [seed, question] 0/1
    ids = {}
    for t in tasks:
        q = [r["question"] for r in cot[("O", t, 0)]["rows"]]
        ids[t] = q
        for s in seeds:
            assert [r["question"] for r in cot[("S", t, s)]["rows"]] == q and set(direct[(t, s, 0)]) == set(q), t
    for name, step, col in (("ICL", 0, 1), ("CTKV", 16, 1), ("ICL_exact", 0, 0), ("CTKV_exact", 16, 0)):
        V[name] = {t: np.array([[direct[(t, s, step)][i][col] for i in ids[t]] for s in seeds], float) for t in tasks}
    V["S"] = {t: np.array([[r["correct"] for r in cot[("S", t, s)]["rows"]] for s in seeds], float) for t in tasks}
    V["O"] = {t: np.repeat(np.array([[r["correct"] for r in cot[("O", t, 0)]["rows"]]], float), len(seeds), 0) for t in tasks}
    V["best_direct"] = {t: V["CTKV"][t] if V["CTKV"][t].mean() >= V["ICL"][t].mean() else V["ICL"][t] for t in tasks}
    acc = lambda a, t: 100 * V[a][t].mean()
    macro = lambda a, ts: float(np.mean([acc(a, t) for t in ts]))
    hard = [t for t in tasks if acc("CTKV_exact", t) < 60]
    easy = [t for t in tasks if t not in hard]

    rng = np.random.default_rng(4705)

    def ci(x, y, ts):
        """Paired bootstrap of the macro mean difference: resample seeds, and question IDs within each task."""
        point = macro(x, ts) - macro(y, ts)
        si = rng.integers(0, len(seeds), (DRAWS, len(seeds)))
        boot = np.zeros(DRAWS)
        for t in ts:
            d = V[x][t] - V[y][t]
            qi = rng.integers(0, d.shape[1], (DRAWS, d.shape[1]))
            per_seed = np.stack([d[s][qi].mean(1) for s in range(len(seeds))], 1)        # [draw, seed]
            boot += np.take_along_axis(per_seed, si, 1).mean(1)
        boot = 100 * boot / len(ts)
        wins = sum(acc(x, t) > acc(y, t) for t in ts), sum(acc(x, t) < acc(y, t) for t in ts)
        return f"**{point:+.2f}** [{np.percentile(boot, 2.5):+.2f}, {np.percentile(boot, 97.5):+.2f}] ({wins[0]} up / {wins[1]} down)"

    S = lambda t, k: np.mean([cot[("S", t, s)][k] for s in seeds])
    L = [f"## Results (demonstration seeds {seeds}; O is one run, it does not depend on the demonstration seed)", "",
         "Accuracy in percent on the fixed test IDs. Direct columns are BBH-27 arm A under the lenient parser "
         "(`antecedent`); the strict exact-match numbers used in earlier reports are in brackets.", "",
         "| group | tasks | ICL direct | CT-KV direct | S: self-written CoT, same demos | O: official 3-shot CoT |", "|---|---|---|---|---|---|"]
    for name, ts in (("all", tasks), ("CT-KV below 60", hard), ("CT-KV 60 or above", easy)):
        L.append(f"| {name} | {len(ts)} | {macro('ICL', ts):.2f} ({macro('ICL_exact', ts):.2f}) | {macro('CTKV', ts):.2f} ({macro('CTKV_exact', ts):.2f}) "
                 f"| **{macro('S', ts):.2f}** | **{macro('O', ts):.2f}** |")
    L += ["", "### Paired contrasts (macro mean over tasks; 95% bootstrap over seeds and question IDs; tasks up / down)", "",
          "| contrast | all 27 | CT-KV below 60 | CT-KV 60 or above |", "|---|---|---|---|"]
    for x, y in (("S", "ICL"), ("S", "CTKV"), ("S", "best_direct"), ("O", "ICL"), ("O", "CTKV"), ("O", "best_direct"), ("S", "O"), ("CTKV", "ICL")):
        L.append(f"| {x} − {y} | " + " | ".join(ci(x, y, ts) for ts in (tasks, hard, easy)) + " |")
    L += ["", "`best_direct` is the better of ICL and CT-KV per task, chosen on the test set (an upper bound on a per-task switch).", "",
          "### Per task", "",
          "| task | ICL | CT-KV | S | O | S − best direct | O − best direct | S demos with a verified rationale | S / O generated tokens | S / O no answer % |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for t in sorted(tasks, key=lambda t: acc("CTKV_exact", t)):
        best = max(acc("ICL", t), acc("CTKV", t))
        kept = [cot[("S", t, s)]["n_demos"] for s in seeds]
        L.append(f"| {t}{' *' if t in hard else ''} | {acc('ICL', t):.1f} | {acc('CTKV', t):.1f} | {acc('S', t):.1f} | {acc('O', t):.1f} | {acc('S', t) - best:+.1f} "
                 f"| {acc('O', t) - best:+.1f} | {' / '.join(map(str, kept))} | {S(t, 'mean_tokens'):.0f} / {cot[('O', t, 0)]['mean_tokens']:.0f} "
                 f"| {100 * S(t, 'no_answer'):.1f} / {100 * cot[('O', t, 0)]['no_answer']:.1f} |")
    L += ["", "\\* CT-KV direct below 60 (strict exact match, mean of the seeds shown).", ""]

    R = {(t, s): json.loads((HERE / "rationales" / f"s{s}" / f"{t}.json").read_text()) for t in tasks for s in seeds}
    L += ["### Rationale generation for the ten demonstrations", "",
          f"- Demonstrations with a label-verified rationale: {np.mean([R[k]['verified'] for k in R]):.2f} of 10 on average "
          f"({np.mean([R[k]['verified_after_zero_shot'] for k in R]):.2f} after the zero-shot stage); "
          f"{sum(R[k]['verified'] == 10 for k in R)} of {len(R)} task-seeds have all ten, {sum(R[k]['verified'] < 5 for k in R)} have fewer than five.",
          f"- Zero-shot chain-of-thought accuracy on the demonstrations, greedy attempt: {100 * np.mean([R[k]['zero_shot_greedy_accuracy'] for k in R]):.1f}% "
          f"(all eight attempts: {100 * np.mean([R[k]['zero_shot_attempt_accuracy'] for k in R]):.1f}%).",
          f"- Cap hits at test time (768 new tokens): S {sum(cot[('S', t, s)]['hit_cap'] for t in tasks for s in seeds)} of "
          f"{sum(cot[('S', t, s)]['n'] for t in tasks for s in seeds)}, O {sum(cot[('O', t, 0)]['hit_cap'] for t in tasks)} of {sum(cot[('O', t, 0)]['n'] for t in tasks)}.",
          f"- Wall time: S {sum(cot[('S', t, s)]['seconds'] + R[(t, s)]['seconds'] for t in tasks for s in seeds) / 60:.0f} min "
          f"for {len(seeds)} seeds, O {sum(cot[('O', t, 0)]['seconds'] for t in tasks) / 60:.0f} min.", ""]
    (HERE / "REPORT_results.md").write_text("\n".join(L))
    print("\n".join(L))
    rows = [dict(task=t, hard=t in hard, **{a: acc(a, t) for a in ("ICL", "CTKV", "ICL_exact", "CTKV_exact", "S", "O")}) for t in tasks]
    (HERE / "per_task.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
