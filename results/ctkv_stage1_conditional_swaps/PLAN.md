# Stage 1 conditional swaps: replacing one demonstration by model feedback — plan

Guideline: `docs/experiment_guideline/CTKV_Stage1_Conditional_Demonstration_Refinement.md` (learned at 2026-11-28 09:20:23 EST, pre-stamp sha256 `da6be11b…3136b0`). Reference snapshot of code and results: `93dfb912`. Implementation commit: recorded in the first commit that contains this file.

Written 2026-11-28, after the smoke gate and while the first pilot jobs were running. **No pilot score had been read when the rules below were fixed.** Only Stage 1 changes: dense attention, the original CT-KV loss, optimizer, schedule and evaluator are unchanged.

## Goal and comparisons

- Target: NLP-LR, 21 tasks equal weight, +7 accuracy points over A200 (random demonstrations, 200 steps of original CT-KV), with one fixed, ordered group of 16 demonstrations and one cache per task × seed.
- Main comparisons, all at the same number of candidates and endpoint evaluations: **G − R**, **G − D50**, **G − A200**. M − R and G − M locate the source of any gain.
- Also `(G50 − D50) − (G0 − D0)` on the selected group, to separate a better ICL starting point from a larger update gain.

## Frozen data (`splits.json`, `groups.jsonl`, `candidates.jsonl`; built by `experiments/ctkv_stage1_conditional_swaps/swap_plan.py`)

- **Pool:** the Stage 1 support pool of each task (union of the five MetaICL 16-shot train files minus test overlaps), de-duplicated again by normalised input and against the normalised test inputs. 69–80 examples per task.
- **Split (seed 20261128, shared by all demonstration seeds):** Q and V get `min(12, floor(0.20 × N))` = 12 examples each; P is the rest (45–56). Fixed-label tasks are stratified by pool class shares, with every class kept in P. Multiple choice is split by question.
- **Roles:** P supplies demonstrations and the selector's feature statistics. Q gives per-question feedback. V picks the final group. T (the MetaICL test file) is used only after every arm's group is locked.
- **A and D are regenerated from P** with the existing generic selector (`experiments/ctkv_refinement/refine.py`, 32 candidates), seeds 1000–1009, 16 shots.
- **Labels used:** every arm deploys 16 labelled demonstrations. A and D use P only. R, M and G also use the 12 Q and 12 V labels. This is the "choose k from a labelled pool plus labelled development questions" setting. The strict "only k labels in total" setting has no development questions; for it, only the historical A/D results apply (A200 54.52, D50 55.78 in round 2).
- **Source grouping:** MetaICL has no source IDs, so same-source rewrites can only be detected by the normalised-input hash.
- **T is the historical test panel**, which has been evaluated many times. Results are a new comparison on that panel; generalisation to new tasks is not confirmed here.

## Single swaps

- From D of each task × seed: 4 positions (stable hash), up to 4 candidates per position, so at most 16 plans plus "keep D". Fixed before any model score.
- A candidate must be in P, not in D, and have the same label (fixed-label tasks) or the same number of options (multiple choice). Same input-token-length quartile bucket first, then nearest buckets (335 of 3,336 plans are relaxed; recorded per plan).
- Legality: the incoming example is not truncated by the 256-token pair rule, and the swapped prefix is at most max(prefix of D, 766) tokens. This guarantees that every question that fits behind D also fits behind the swapped group.
- Result: 3,336 plans over 210 units; 201 units have 16, the rest 10–15. No fallback task.

## Scores and rules

- Scores come from the original evaluator: s = −(mean answer-token loss of the option), fp16 logits. Correctness is the evaluator's argmin.
- Margin `m_t(S, j) = s(gold) − max over other options`; `v_t(c, j) = m_t(S_c, j) − m_t(D, j)` on Q; clipped to [−1, 1].
- **R:** the first 4 plans in the order sha256("R/task/seed/plan").
- **M:** the 4 plans with the highest mean clipped v on Q.
- **G:** first the plan with the highest mean clipped v; then greedily the plan with the highest mean over Q of `max(0, v − b_j) + min(0, v)`, where `b_j` is the best positive clipped v among plans already chosen. 4 plans.
- Ties in M and G: sha256("tie/task/seed/plan"), lowest first.
- **Final group for R, M, G:** the shortlist and D are each adapted to step 50 and scored on V; highest V accuracy wins; ties go to D, then to the same hash.
- Units with at most 4 legal plans: all three arms shortlist the same full set.

## Pilot (decides the screening step; never touches T)

- NLP-LR: `financial_phrasebank`, `sick`, `qasc`, `openbookqa`, seeds 1000–1002. All legal plans and D, one trajectory each with Q and V scored at steps 0, 10 and 50 (`jobs_pilot.jsonl`, 204 trajectories).
- Extra (`jobs_pilot_extra.jsonl`): two repeats of every D (endpoint noise), and a cross-background diagnostic: the same incoming example inserted into the D groups of two seeds (pairs 1000/1001, 1001/1002, 1000/1002; up to 8 examples per pair; same position where both have a matching label, otherwise the nearest matching position).
- **Gate.** For t in {0, 10}: on V at step 50, the mean accuracy of G's 4 shortlisted plans (chosen from Q at step t) minus the mean over all legal plans of the unit. Average seeds, then tasks. If the step-0 value is above 0, screen at step 0. Otherwise, if the step-10 value is above 0, screen at step 10. If neither is above 0, stop after the pilot and report D, equal-budget random search and noise.
- Also reported per unit: Spearman correlation between the Q ranking at step t and the V accuracy change at step 50 (average ranks; constant columns counted as undefined), the same correlation within Q across steps, and how often the final pick is D.
- **BBH Boolean** (Llama-3-8B-Instruct, 10-shot, 16 steps, early checkpoint 4, seeds 1000–1002) is a separate cross-model check with its own decision. Its 50-example support pool is split with the same rule (Q = V = 10, P = 30). Candidate ranking uses the True/False first-token logit margin; accuracy uses the original decoded answer.

## Formal queue (only if the gate passes)

1. Lock: screening step, candidate budget (4), tie-breaks, T question list, time budget, model version.
2. Screening on Q/V for all 210 units. For the diagnostics the full matrix (every legal plan at steps 0, 10, 50) is computed on the whole panel; each arm's cost is counted as what that arm alone needs (below).
3. Lock every arm's final group in `locked_selections.jsonl`. Then, and only then, run T: per task × seed × arm one group, at step 0 and step 50 (A also at 200). Identical ordered groups share one trajectory.
4. **Equal-GPU-time R.** One global number of extra random plans, from pilot medians: `floor((G seconds − R seconds) / seconds per plan)`, capped by the unit's legal plans. G seconds = every legal plan and D to the screening step with Q scored, plus 4 plans and D to step 50 with V scored. R seconds = 4 plans and D to step 50 with V scored. Seconds per plan = prefill + adaptation to 50 + V scoring. The extra plans continue the R hash order.
5. **T question set:** per task, the questions that fit behind every locked group of every arm and seed (computed from token lengths, before any T score).

## Statistics

- Seed mean per task, tasks equal weight; all 21, 12 classification, 9 multiple choice, and each task. 5,000 paired bootstrap draws, seeds and question IDs resampled within task, the same question draw for every seed and arm, RNG seed 0. Intervals are for this fixed panel.
- Also: seed SD, mean of the worst ceil(n/4) seeds, leave-one-task-out, fixed / broken counts, coverage, how often the pick is D, time and labels per arm, the result without the four pilot tasks, and the +7 target (point estimate and lower bound).
- Reading rules: if G beats D but equals R, the gain is credited to search. If only the worst seeds improve, the claim is stability. If G − M is near 0, keep M.

## Smoke gate (passed 09:26 EST; `checks/smoke_check.json`)

- A group and its repeat have identical step-0 scores; at step 50 the repeat differs by at most 0.12 in loss with no prediction flip on the 24 development questions.
- Every swap job differs from D in exactly one position.
- Development outputs contain only Q and V records.
- The historical D groups reproduce round 2 on the test file: step 0 identical; step 50 differs on 32/970 and 0/500 questions (the known BF16 nondeterminism).

## Queue

`results/ctkv_stage1_conditional_swaps/queue/plan.txt`, run by `experiments/shared/study_queue.py` (serial, GPU alone, retries, restart skips finished jobs). Runner: `swap_nlplr.py`. Selection and gate: `swap_select.py`. Analysis: `swap_analyze.py`.

## Pilot decision (2026-11-28 09:44 EST; `PILOT_results.md`, `pilot.json`, `pilot_decision.json`)

- Gate values (V accuracy at step 50, G's 4 shortlisted plans minus all legal plans, 12 units): screening at step 0 **+0.35** points (seed bootstrap [−0.69, +1.30]); at step 10 +1.04 [+0.22, +1.91].
- By the pre-registered rule the step-0 value is above 0, so **the formal queue screens at step 0**. The signal is weak: the interval covers 0 and the mean Spearman correlation between the Q ranking and the V endpoint change is −0.01 (step 0) and +0.00 (step 10).
- Equal-GPU-time R: at step 0 the screening costs 0.52 of one plan (median), which floors to **0 extra random plans**. The equal-time R is therefore R itself, and no separate arm is run.
- Locked for the formal queue: screening step 0; 4 shortlisted plans; tie-breaks as above; T = the MetaICL test file restricted to the questions that fit behind every locked group; model `openai-community/gpt2-large`, endpoint step 50 of the 200-step schedule.
- Observed on development data: qasc scores 4–6% on Q and V at step 50 (15% and 8% at step 0), below its 8-option chance level and far below its historical test accuracy (about 29%). The same code gives ordinary values on the other three pilot tasks. Pool questions of qasc may not behave like its test questions; V-based selection on qasc is near the floor.
- Queue: `sw_bbh_pilot`, `sw_screen` (3,546 development trajectories), `sw_lock` (`swap_select.py --lock`), `sw_test` (`swap_nlplr.py jobs_test.jsonl`).

## BBH pilot decision (2026-11-28 09:48 EST; `bbh/PILOT_results.md`)

- Gate (3 seeds, V = 10 rows, accuracy at step 16): screening at step 0 **+2.92** points, at step 4 +0.42. By the same rule BBH screens at step 0 and is extended to its 20 seeds (1000–1019), reported separately.
- Endpoint noise: a repeated adaptation of D flips 0–1 of 20 development answers. The first-token True/False argmax equals the decoded answer on 100% of scored rows.
- Formal BBH: the same rules as NLP-LR (4 positions × 4 same-label plans from P; R / M / G shortlists of 4; final pick on V at step 16; ties to D). The equal-time R is not added (screening at step 0). T = the manifest's 200 test rows, scored only for locked groups (`bbh/locked_selections.jsonl`). Queue: `sw_bbh_screen`, `sw_bbh_lock`, `sw_bbh_test`, after the NLP-LR test step.
