# Stage 1 conditional swaps: replacing one demonstration by model feedback — report

Guideline: `docs/experiment_guideline/CTKV_Stage1_Conditional_Demonstration_Refinement.md`. Plan, fixed before any pilot score: `PLAN.md`. Run 2026-11-28, one RTX 5090, GPT-2 Large (NLP-LR) and Llama-3-8B-Instruct (BBH Boolean). Only Stage 1 changed: dense attention, the original CT-KV loss, optimizer, schedule and evaluator are unchanged.

## Answers to the three questions

**1. How much did accuracy on unseen questions improve?** Not measurably. On the 21 NLP-LR tasks (equal weight, 10 seeds, 10,116 test questions), the feedback-guided arm G scores 55.40 at step 50.

| comparison | difference (points) | 95% CI |
|---|---|---|
| G − D50 (the group it started from) | +0.24 | [−0.11, +0.58] |
| G − A200 (random demonstrations, 200 steps; target +7) | +0.65 | [−0.33, +1.65] |

The +7 target is missed at the point estimate and at the upper bound.

**2. Does it beat random search at the same budget?** No. G − R is +0.22 [−0.13, +0.57], with the same number of candidates and endpoint evaluations. G − M is −0.00 [−0.25, +0.27], so the complementary rule adds nothing over the plain mean. R − D50 is +0.02 [−0.28, +0.32]: trying 4 random swaps and picking on 12 validation questions does not help either.

**3. What does it cost offline?** Per task × seed (median GPU seconds): the deployed cache costs 2.13 s (prefill + 50 steps). G's selection adds 11.94 s (0.93 s screening + 11.08 s for 4 plans and D to step 50), about 5.6 times the cache itself. R adds 11.22 s. G and M also need 24 extra labels (12 Q + 12 V); R needs 12 (V).

**Conclusion.** Single swaps chosen by development-question feedback do not improve CT-KV on this panel. The development data already showed why (below): the Q ranking does not predict which plan helps on V.

## Units

| | expected | completed | failed | fallback |
|---|---|---|---|---|
| NLP-LR screening trajectories (Q/V, steps 0/10/50) | 3,546 | 3,546 | 0 | 0 |
| NLP-LR task × seed units locked, per arm (A, D, R, M, G) | 210 | 210 | 0 | — |
| NLP-LR test trajectories (identical groups shared) | 599 | 599 | 0 | 0 |
| Test questions evaluated | 10,116 | 10,116 | 0 dropped | — |

- No job failed, retried or ran out of memory.
- No task fell back to another candidate rule. 335 of 3,336 plans used a neighbouring length bucket.
- The final pick is the original D group in 60.5% (R), 58.6% (M) and 61.9% (G) of units. G and M lock the same group in 78% of units.

## Accuracy on the test panel (points; 95% paired bootstrap, 5,000 draws)

| condition | all 21 | classification (12) | multiple choice (9) | without the 4 pilot tasks |
|---|---|---|---|---|
| A0 | 49.96 [48.47, 51.44] | 56.94 | 40.66 | 55.29 |
| A50 | 55.01 [53.76, 56.26] | 61.94 | 45.78 | 56.77 |
| A200 | 54.75 [53.54, 56.01] | 62.06 | 44.99 | 56.25 |
| D0 | 50.30 [48.78, 51.76] | 57.62 | 40.54 | 56.00 |
| D50 | 55.16 [53.87, 56.46] | 62.39 | 45.52 | 56.95 |
| R50 | 55.18 [53.87, 56.49] | 62.45 | 45.48 | 56.87 |
| M50 | 55.40 [54.12, 56.71] | 62.75 | 45.60 | 57.14 |
| G50 | 55.40 [54.11, 56.70] | 62.75 | 45.59 | 57.13 |

| contrast | all 21 | classification | multiple choice | without pilot tasks | leave-one-task-out |
|---|---|---|---|---|---|
| G − R | +0.22 [−0.13, +0.57] | +0.30 [−0.26, +0.87] | +0.11 [−0.23, +0.45] | +0.26 [−0.16, +0.68] | +0.13 to +0.24 |
| G − D50 | +0.24 [−0.11, +0.58] | +0.36 [−0.21, +0.92] | +0.07 [−0.20, +0.36] | +0.17 [−0.22, +0.59] | +0.14 to +0.28 |
| G − A200 | +0.65 [−0.33, +1.65] | +0.69 [−0.81, +2.29] | +0.60 [−0.42, +1.61] | +0.88 [−0.27, +2.06] | +0.34 to +1.07 |
| M − R | +0.22 [−0.10, +0.54] | +0.29 [−0.23, +0.83] | +0.12 [−0.18, +0.44] | +0.27 [−0.10, +0.67] | +0.13 to +0.25 |
| G − M | −0.00 [−0.25, +0.27] | +0.01 [−0.41, +0.44] | −0.01 [−0.24, +0.21] | −0.01 [−0.31, +0.31] | −0.05 to +0.03 |
| R − D50 | +0.02 [−0.28, +0.32] | +0.06 [−0.40, +0.52] | −0.04 [−0.36, +0.28] | −0.08 [−0.42, +0.25] | −0.05 to +0.07 |
| D50 − A200 | +0.41 [−0.55, +1.42] | +0.33 [−1.19, +1.88] | +0.53 [−0.47, +1.55] | +0.70 [−0.45, +1.86] | +0.11 to +0.93 |
| ICL start: G0 − D0 | −0.02 [−0.18, +0.14] | | | | |
| (G50 − D50) − (G0 − D0) | +0.26 [−0.11, +0.65] | | | | |

- Fixed / broken question × seed pairs for G − R: 1,048 / 956; for G − D50: 1,104 / 865.
- G − R is positive in 11 tasks, negative in 5, zero in 5; in 6 of 10 seeds.
- The largest single-task movement is `tweet_eval-stance_feminist` (G − D50 +2.09 [−0.15, +5.52], 67 questions). No task's G − D50 interval excludes 0.
- The swap changes neither the ICL starting point (G0 − D0 = −0.02) nor, measurably, the update gain.
- All 24 contrasts, per-task values and seed-level counts are in `REPORT_results.md`, `contrasts.csv` and `per_task.csv`.

## Stability across seeds

| condition | SD over seeds of the 21-task mean | mean within-task seed SD | worst quarter of seeds (3 of 10) | mean within-task worst quarter |
|---|---|---|---|---|
| A200 | 0.85 | 2.92 | 53.85 | 51.42 |
| D50 | 0.76 | 2.33 | 54.41 | 52.61 |
| R50 | 0.91 | 2.40 | 54.21 | 52.48 |
| M50 | 0.76 | 2.36 | 54.61 | 52.88 |
| G50 | 0.84 | 2.42 | 54.54 | 52.76 |

G does not improve the low seeds over D50 (worst quarter +0.13 on the panel mean, +0.15 within task), so there is no stability claim. The stability gain of D over A (within-task SD 2.33 vs 2.92) was already present before this experiment.

## Why it did not work (development data only; `PANEL_dev_results.md`)

Every legal plan of all 210 units was adapted to step 50 and scored on V, so the ranking can be checked on the whole panel.

| quantity | value [95% CI over seeds] |
|---|---|
| Mean V accuracy of all plans − D | −0.03 [−0.59, +0.51] |
| Plans with V accuracy above D / below D | 18.8% / 17.7% |
| V accuracy of G's 4 shortlisted plans − all plans, screening at step 0 | −0.13 [−0.42, +0.17] |
| Same, screening at step 10 | +0.01 [−0.29, +0.33] |
| Same, random 4 (R) | −0.02 [−0.32, +0.28] |
| Spearman, Q ranking at step 0 vs V change at step 50 | −0.003 [−0.043, +0.037] |
| Spearman, Q ranking at step 10 vs V change at step 50 | +0.049 [+0.010, +0.084] |
| Spearman, Q ranking at step 0 vs Q ranking at step 50 | +0.295 [+0.256, +0.335] |
| V accuracy of the final pick − D (R / M / G) | +4.29 / +4.21 / +4.13 |

- **The Q ranking carries no information about V.** The pilot gate value of +0.35 (12 units, interval covering 0) did not hold on 210 units. Screening at step 10 would not have changed this.
- **A single swap rarely matters.** About as many plans raise V accuracy as lower it, and the mean change is 0.
- **Picking on 12 validation questions is mostly noise.** The picked group is +4.1 to +4.3 points above D on V, but on the test panel the units that swapped gain +0.13 (R), +0.50 (M) and +0.58 (G) over D50. A repeated adaptation of the same group already moves V accuracy with an SD of 2.9 points (pilot).
- **The effect of an example depends on the group.** In the pilot's cross-background check (96 pairs), the sign of the net fixes of the same incoming example in two D groups agreed in 34% of pairs, against 33% with permuted identities.

## Reading by the pre-registered rules

- G beats neither D nor R, so there is no gain to credit to feedback or to search.
- The worst seeds do not improve, so there is no stability claim.
- G − M is 0, so the complementary rule is not kept.

## Cost per task × seed (medians, GPU seconds; `timing.csv`)

| arm | labels: demonstrations + Q + V | screening | endpoint (shortlist + D to step 50, V scored) | selection total | deployed cache (prefill + 50 steps) |
|---|---|---|---|---|---|
| A | 16 + 0 + 0 | 0 | 0 | 0 | 2.12 (to 200 steps: 8.23) |
| D | 16 + 0 + 0 | 0 | 0 | 0 | 2.14 |
| R | 16 + 0 + 12 | 0 | 11.22 | 11.22 | 2.15 |
| M | 16 + 12 + 12 | 0.93 | 11.13 | 12.00 | 2.13 |
| G | 16 + 12 + 12 | 0.93 | 11.08 | 11.94 | 2.13 |

- Peak memory is about 7.5 GiB in every arm. Inference cost is unchanged: one group of 16, one cache.
- Screening at step 0 costs 0.52 of one endpoint plan, which floors to 0 extra random plans, so the equal-GPU-time R is R itself.
- Wall time of the whole run: screening matrix 161 min (the full matrix at 0/10/50 is a diagnostic, larger than any arm needs), test 107 min.

## Caveats

- **Historical panel.** The MetaICL test files have been evaluated many times. These are new comparisons on that panel; nothing here is confirmed on new tasks.
- **Labels.** R, M and G use 12–24 labels beyond the 16 demonstrations. A and D do not. The comparison with A200 is therefore not label-matched; it favours the swap arms and they still do not win.
- **Pool.** A and D were regenerated from P (the pool minus Q and V), so their values differ slightly from round 2 (A200 54.52, D50 55.78 there; 54.75 and 55.16 here). D50 − A200 is +0.41 [−0.55, +1.42] on this smaller pool.
- **qasc development questions** score 9% on V at step 50, below the 8-option chance level, while its test accuracy is about 31%. Selection on V is uninformative for this task. The cause was not investigated. Dropping any single task, qasc included, leaves G − D50 between +0.14 and +0.28.
- **Scope.** Only single swaps from D, 4 positions × 4 candidates, were tested. Multi-swap search, larger Q/V and other scores were not.
- **Metric.** Accuracy for every task, as in the earlier rounds of this study (the original repository reports macro-F1 for classification).

## BBH Boolean (Llama-3-8B-Instruct, 10-shot, 16 steps; separate check)

20 seeds, support pool of 50 split into P = 30, Q = 10, V = 10; 320 single-swap plans; 340 screening and 65 test trajectories, none failed. Test = the manifest's 200 rows. Screening at step 0 (pilot gate +2.92 on 3 seeds). The pick is D in 45% (R), 40% (M) and 35% (G) of seeds.

| condition | accuracy [95% CI] | seed SD | worst quarter of seeds |
|---|---|---|---|
| A0 | 80.75 [76.03, 85.33] | 2.71 | 77.40 |
| A16 | 76.85 [72.35, 81.18] | 3.89 | 71.80 |
| D0 | 81.10 [76.30, 85.65] | 2.82 | 77.80 |
| D16 | 79.45 [74.83, 83.80] | 3.10 | 75.20 |
| R16 | 79.62 [74.85, 84.00] | 3.54 | 75.00 |
| M16 | 79.70 [75.20, 83.98] | 2.89 | 76.20 |
| G16 | 79.75 [75.17, 84.08] | 3.14 | 75.80 |

| contrast | difference [95% CI] | fixed / broken |
|---|---|---|
| G16 − R16 | +0.12 [−1.30, +1.65] | 117 / 112 |
| G16 − D16 | +0.30 [−1.02, +1.67] | 105 / 93 |
| G16 − A16 | +2.90 [−0.45, +5.97] | 454 / 338 |
| G16 − M16 | +0.05 [−0.92, +0.92] | 38 / 36 |
| D16 − A16 | +2.60 [−0.60, +5.78] | 439 / 335 |
| D16 − D0 | −1.65 [−4.08, +0.72] | 194 / 260 |
| A16 − A0 | −3.90 [−7.10, −0.80] | 252 / 408 |

- The same picture as NLP-LR: G equals R, M and D. The +2.90 over A16 is the D-over-A difference (+2.60), not the swap.
- On this task CT-KV itself lowers accuracy from the ICL starting point for every group (A −3.90, D −1.65, G −1.08), so no Stage 1 arm beats plain ICL with D (81.10).
- One task, one model, 200 test rows: exploratory. Full tables: `bbh/REPORT_results.md`, `bbh/conditions.csv`, `bbh/contrasts.csv`.

## Files

- `PLAN.md`, `splits.json`, `groups.jsonl`, `candidates.jsonl`, `plan_checks.json`, `checks/smoke_check.json`
- `PILOT_results.md`, `pilot.json`, `pilot_decision.json`, `PANEL_dev_results.md`, `panel_dev.json`
- `scores_dev.jsonl`, `locked_selections.jsonl`, `test_ids.json`, `jobs_test.jsonl`
- `predictions_test.jsonl.gz`, `conditions.csv`, `contrasts.csv`, `per_task.csv`, `stability.csv`, `selection_summary.csv`, `timing.csv`, `coverage.csv`, `REPORT_results.md`
- `bbh/` (splits, groups, candidates, pilot, locked selections, results)
- Code: `experiments/ctkv_stage1_conditional_swaps/swap_plan.py`, `swap_nlplr.py`, `swap_check.py`, `swap_select.py`, `swap_panel.py`, `swap_analyze.py`, `swap_bbh.py`
