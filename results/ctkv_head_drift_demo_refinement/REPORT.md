# Selecting demonstrations with the KV heads that move most during CT-KV: pilot report

Guideline: `docs/experiment_guideline/ctkv_head_drift_demo_refinement.md`. Run 2026-11-30, Llama-3-8B-Instruct (revision in each run's `env`), one RTX 5090. Code at repository commit 1a6acfe plus `drift_run.py` and `drift_analyze.py`, now in `experiments/ctkv_head_drift_demo_refinement/`. Full tables: `REPORT_results.md`.

Commands (from the repository root, `HF_HUB_OFFLINE=1`, scripts in `experiments/ctkv_head_drift_demo_refinement/`): `python -u drift_run.py smoke` (Boolean seed 0, outputs reused), `python -u drift_run.py run`, `python drift_analyze.py`.

## Result

**Do not advance.** The high-change heads do not select better demonstrations than random scoring heads, and on Date they select worse demonstrations than probe accuracy alone.

| step 16 accuracy (3 seeds, 200 test questions) | Boolean | Date | two-task mean |
|---|---|---|---|
| H · high-change heads | 81.33 | 55.17 | 68.25 |
| R · random scoring heads (mean of 3 masks) | 80.94 | 55.56 | 68.25 |
| G · probe accuracy only | 79.17 | 59.50 | 69.33 |
| U · random demonstrations | 78.33 | 53.00 | 65.67 |
| A · historical prompt | 71.67 | 56.33 | 64.00 |

| contrast at step 16 (points [95% CI, descriptive]) | Boolean | Date | two-task mean | rule |
|---|---|---|---|---|
| H − R (head identity) | +0.39 [−2.33, +3.28] | −0.39 [−1.61, +0.61] | +0.00 [−1.47, +1.50] | needs ≥ +1.0: fails |
| H − G (attention weighting) | +2.17 [−3.50, +7.83] | −4.33 [−9.50, +0.83] | −1.08 [−4.92, +2.67] | needs ≥ +1.0 and no task below −1.0: fails |
| H − U | +3.00 [−5.50, +12.50] | +2.17 [−6.00, +10.67] | +2.58 [−3.25, +9.00] | needs > 0: passes |
| H − A (practical) | +9.67 [−2.67, +19.50] | −1.17 [−11.67, +9.00] | +4.25 [−3.67, +11.58] | reported separately |
| G − U | +0.83 [−6.33, +9.67] | +6.50 [+0.17, +12.67] | +3.67 [−1.00, +9.00] | |

At step 0 every contrast between H, R, G and U is within ±1.2 points, so none of the selectors gives an ICL gain; the differences above emerge during tuning.

## Why head identity does not matter here

- **The high-change heads are the bottom layers.** All 8 native heads of layer 0, 4–5 of layer 1, and 2–3 each of layers 2–4 are selected in every mask. The ranking is very stable (25/26 between folds, 23–25/26 between repeats) and largely task-independent (Boolean and Date masks share 19 of 26 heads for every fold pair).
- **It reflects small starting values more than a task signal.** Selected heads have a lower starting RMS than average (values 0.11 vs 0.26, keys 1.83 vs 2.14), and the ranking is driven by the value change (relative change 0.05–0.06 vs 0.02 for all heads; keys 0.0008 vs 0.0006). No head had zero change and there were no ties.
- **The random control has little room to differ.** It keeps the per-layer counts, so layer 0 is identical by construction; only 9–11 layers can vary, and random masks share 12–17 of 26 heads with H.
- **Different heads pick the same demonstrations.** H and R share 8–10 of 10 demonstrations in every seed; 9 of the 18 random-mask prompts are identical to H (7 of 9 on Date).
- H and G share only 3–7 of 10, so attention weighting does change the selection relative to accuracy alone; it just does not help (Date −4.33, no seed positive).

## Other observations

- **Any of these selections beats the historical Boolean prompts after tuning** (H, R, G, U at 78–81 vs 71.67), because the historical prompts lose 13.5 points during tuning and the new ones lose 0–3.5. Random demonstrations under the same fold quota (U) already recover most of that, with high seed variance (82.5, 84.0, 68.5).
- **G is the best arm on Date** (59.50, +11.0 during tuning; G − U +6.50 [+0.17, +12.67]) and gains nothing over U on Boolean. Over the two tasks G − U is +3.67 [−1.00, +9.00]: suggestive, not established.
- **Boolean prediction bias.** Tuning moves every arm toward False. G moves furthest (predicted True 0.63 → 0.49, accuracy on gold True 93 → 76); H and R end at 0.57 (True 86, False 76); U barely moves (0.62 → 0.60). Selected label counts were not constrained (H 4–6 True; G 2–4 True; U 3–8 True).
- By the guideline's reading rule: H and G both beat U on the two-task mean while H tracks R, so any gain is credited to demonstration selection and the high-change-head hypothesis is unconfirmed.

## Checks

- Candidate / probe / test sets are disjoint by ID and normalised text; historical prompts are inside the candidate pool. Folds, discovery prefixes, probe schedules, masks and selections are saved (`manifest/`, `discovery/`, `probe/`, `selections/`); selections were written before any test question was read.
- Two copies of the initial cache give exactly zero change.
- Cached per-head attention, aggregated for a fixed mask, matches the reference probe calculation (relative gap ≤ 3.8e-16).
- Every candidate appears 10 times and every probe question 12 times per fold; H, R and G are scored from the same forwards.
- Arm A reproduces the archived run exactly at step 0 on both tasks and at step 16 on Boolean. On Date, step 16 differs on 6, 2 and 7 of 200 predictions (58.0 / 57.0 / 54.0 vs archived 57.5 / 56.0 / 53.0): the known run-to-run nondeterminism of the BF16 dense fit. Differences of about one point on Date are within this noise.
- Identical ordered prompts reuse one fit (30 distinct fits for 42 arm slots).

## Cost

| | Boolean | Date |
|---|---|---|
| discovery, 8 dense fits per task | 20.8 s, 15.5 GiB | 43.2 s, 18.2 GiB |
| probing, 80 rounds per seed | 8.5 s, 15.0 GiB | 20.1 s, 15.3 GiB |
| final dense fit, per prompt | 2.6 s, 15.5 GiB | 5.5 s, 18.0 GiB |

Labels: the selectors use 50 labelled support items (40 candidates + 10 probe questions); the historical arm uses 10.

## Caveats

Three seeds, one fixed support split per task, test questions inspected in earlier rounds: a pilot. Intervals are descriptive. The 2 True / 8 False stress condition and the NLP-LR transfer were reserved for a promising pilot and were not run.
