# Stage 1 + 2 + 3 end to end: five arms on BBH (27) and NLP-LR (21)

Guideline: `docs/experiment_guideline/CTKV_Stage123_End_to_End.md` as of `7a243e6`. Code: `context-tuning/scripts/stage123_local/`. Run on 2026-12-16, one RTX 5090, inputs pinned at `e540d18`, runner at `e85d105`. Everything below comes from this run; no number is taken from an earlier stage.

**Which implementation this is.** The guideline at `7a243e6` said to implement the matrix with the existing kit and NLP-LR functions if `context-tuning/scripts/stage123/run.py` was not yet in the repository, and this run did that. The official runner arrived afterwards in `0079098` at `context-tuning/scripts/stage123/` with `results/ctkv_stage123/` as its output directory, so this implementation and its results were moved to the `_local` paths (they ran as `scripts/stage123/` and `results/ctkv_stage123/`; `manifest.json` and the logs record those original paths). The official runner was never run and the two were not compared; it was removed from the repository on 2026-12-17 (it remains in history at `0079098`), so these are the only Stage 1 + 2 + 3 end-to-end results.

Coverage is complete: 924 / 924 trajectories, 1,540 / 1,540 endpoints, 599,155 / 599,155 predictions, 0 failed or retried trajectories, and every task × seed unit passes the alignment checks (same question IDs and gold in all five arms, same D demonstration order with and without pruning, correct non-empty pruned length, finite losses, GPU not shared).

## Main tables

**BBH** — Llama-3-8B-Instruct, 27 configurations × seeds 1000–1002, 10 demonstrations, 5,157 questions per seed.

| arm | demonstrations | demo KV kept | steps | accuracy | − baseline [95% CI] | cache MiB | ready s | eval s | ready + eval s |
|---|---|---|---|---|---|---|---|---|---|
| baseline | A random | 100% | 16 | 55.65 | — | 126.5 | 5.50 | 8.31 | 14.72 |
| s1 | D | 100% | 16 | 55.69 | +0.04 [−1.48, +1.51] | 126.5 | 5.51 | 8.31 | 14.73 |
| s12 | D | 50% | 16 | 56.87 | +1.22 [−0.30, +2.72] | 64.6 | 5.24 | 8.02 | 14.02 |
| s13 | D | 100% | 8 | 55.25 | −0.39 [−1.94, +1.10] | 126.5 | 2.86 | 8.31 | 11.01 |
| **s123** | D | 50% | 8 | **56.35** | **+0.71 [−0.82, +2.18]** | 64.6 | 2.82 | 8.02 | 10.63 |

**NLP-LR** — GPT-2 Large, 12 classification + 9 multiple-choice tasks × seeds 1000–1009, 16 demonstrations, 10,096 questions per seed. "MetaICL score" is the metric of the original CT-KV paper: macro-F1 for classification tasks, accuracy for multiple choice.

| arm | demonstrations | demo KV kept | steps | accuracy | − baseline [95% CI] | MetaICL score | − baseline [95% CI] | cache MiB | ready s | eval s | ready + eval s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | A random | 100% | 200 | 54.50 | — | 43.44 | — | 75.5 | 8.00 | 1.22 | 9.84 |
| s1 | D | 100% | 200 | 55.47 | +0.97 [−0.02, +1.94] | 44.74 | +1.30 [+0.22, +2.39] | 76.8 | 8.08 | 1.23 | 10.50 |
| s12 | D | 50% | 200 | 55.11 | +0.61 [−0.44, +1.67] | 43.68 | +0.24 [−0.86, +1.36] | 38.3 | 7.13 | 1.09 | 9.36 |
| s13 | D | 100% | 50 | 55.76 | +1.26 [+0.18, +2.34] | 43.70 | +0.26 [−0.83, +1.39] | 76.8 | 2.10 | 1.23 | 3.99 |
| **s123** | D | 50% | 50 | **55.01** | **+0.51 [−0.59, +1.60]** | **42.18** | **−1.26 [−2.35, −0.13]** | 38.3 | 1.92 | 1.09 | 3.63 |

Accuracy is the mean over seeds, then over tasks with equal weight. Time and size are medians over tasks of the per-task median. Intervals are 5,000 bootstrap draws that resample seeds and common question IDs inside each task with the same indices for every arm.

## The three questions

**1. Did accuracy improve? No — the full pipeline keeps accuracy, it does not raise it, and on NLP-LR it lowers the paper's metric.**

- BBH: s123 − baseline is +0.71 [−0.82, +2.18]; 14 tasks up, 12 down, 1 equal; 1,860 questions fixed and 1,755 broken over 3 seeds.
- NLP-LR accuracy: +0.51 [−0.59, +1.60]; 12 tasks up, 9 down. Counted per question rather than per task the sign flips (9,476 fixed, 10,047 broken), because the losses sit in the larger tasks.
- NLP-LR MetaICL score: −1.26 [−2.35, −0.13], 6 tasks up and 15 down. Macro-F1 on the 12 classification tasks is −1.74 [−3.49, +0.07]. This is the only main contrast whose interval excludes zero, and it is negative.
- Boolean with 20 seeds: +2.60 [−0.63, +5.92].

Where the change comes from:

| step | BBH accuracy | NLP-LR accuracy | NLP-LR MetaICL score |
|---|---|---|---|
| Stage 1 alone (s1 − baseline) | +0.04 [−1.48, +1.51] | +0.97 [−0.02, +1.94] | **+1.30 [+0.22, +2.39]** |
| add Stage 2 at full steps (s12 − s1) | **+1.18 [+0.13, +2.25]** | −0.36 [−1.14, +0.42] | **−1.06 [−1.96, −0.17]** |
| add Stage 3 without pruning (s13 − s1) | −0.43 [−0.91, +0.04] | +0.29 [−0.43, +1.01] | **−1.04 [−1.81, −0.26]** |
| add Stage 3 after pruning (s123 − s12) | **−0.52 [−1.00, −0.04]** | −0.10 [−0.77, +0.56] | **−1.50 [−2.25, −0.70]** |
| add Stage 2 after early stop (s123 − s13) | **+1.10 [+0.06, +2.10]** | −0.75 [−1.48, +0.03] | **−1.52 [−2.30, −0.75]** |

- Stage 1 helps NLP-LR in the paper's metric and does nothing on BBH on average (large per-task swings in both directions: Object Counting +7.5, Snarks +7.8, Salient Translation +6.5, Navigate −8.0, Temporal −6.8, Disambiguation +7.2).
- Stage 2 (keep 50% of the demonstration positions) helps on BBH (+1.2 at 16 steps, +1.1 at 8 steps) and costs about one point of MetaICL score on NLP-LR; its NLP-LR accuracy change is within noise.
- Stage 3 (stop at half / a quarter of the schedule) costs about half a point on BBH and about one MetaICL point on NLP-LR. Its accuracy on NLP-LR is flat, so the loss is in the minority classes: on tweet_eval-hate, poem_sentiment and financial_phrasebank the 50-step caches put about 10 points more of their predictions on the majority label than the 200-step caches (82% vs 70%, 92% vs 82%, 79% vs 68%). financial_phrasebank loses 10.2 F1 points [−18.6, −1.4] from baseline to s123.
- On BBH the step-8 and step-16 caches differ in a median 16% of their entries (11–19% over 196 trajectories) and give nearly the same answers (s13 vs s1: 219 fixed, 294 broken out of 15,471).

**2. Did the cache really shrink? Yes, by half, measured on the stored tensors.**

- BBH: 126.5 → 64.6 MiB, paired saving 48.1% [47.6, 48.7]. It is below 50% because the instruction positions are all kept and the D demonstrations are not the same length as the random ones.
- NLP-LR: 75.5 → 38.3 MiB, paired saving 49.3% [48.9, 50.2].
- The pruned K and V are physically compacted (same indices in every layer), not masked. Peak training memory falls less: 18,260 → 17,458 MiB on BBH (4%) and 6,028 → 5,348 MiB on NLP-LR (11%).
- Evaluation is 1.05× (BBH) and 1.09× (NLP-LR) faster with the pruned cache.

**3. Is it still faster once selection and pruning are counted? Yes.**

| s123 vs baseline | BBH | NLP-LR |
|---|---|---|
| adaptation speed-up | 1.95× [1.91, 1.96] | 4.26× [4.21, 4.39] |
| ready speed-up (selection + encoding + prefill + pruning + update) | 1.94× [1.90, 1.95] | 4.21× [4.15, 4.34] |
| ready + eval speed-up | 1.30× [1.29, 1.33] | 3.27× [3.03, 3.42] |

- Selection costs 0.014 s (BBH) and 0.019 s (NLP-LR) per task; pruning (scoring pass + moving the tensors) costs 0.23 s and 0.03 s. Both are far below what the shorter schedule saves (2.6 s and 6.0 s).
- Nearly all of the speed-up is Stage 3. Pruning alone gives 1.04× (BBH) and 1.14× (NLP-LR) on ready time.
- On BBH the end-to-end gain is only 1.30× because evaluation (8.3 s, greedy decoding of the test questions) is longer than adaptation and barely changes.

## What this supports for the paper

- Supported: half the cache and 1.9× (BBH) / 4.2× (NLP-LR) faster to a ready cache, with accuracy statistically unchanged on both benchmarks.
- Not supported: an accuracy improvement from the full pipeline. No s123 − baseline interval is above zero.
- A caveat that has to be stated: on NLP-LR in the original paper's metric, s123 is 1.26 points below the baseline, and the loss comes from Stage 2 and Stage 3, not from Stage 1.
- The best accuracy arm differs by benchmark: s12 on BBH (56.87), s13 on NLP-LR accuracy (55.76), s1 on NLP-LR MetaICL score (44.74).

## Notes on the run

- Stage 3 here is the guideline's definition: a snapshot after optimizer step 8 / 50 of a cosine schedule that spans 16 / 200 steps. It is not half-delta and not a shortened schedule.
- In 1 of 98 BBH units and 4 of 210 NLP-LR units arm D is the random draw itself (the random draw is the first of D's 32 candidates and was the closest to the pool).
- Dyck Languages is the largest BBH loss (49.8 → 42.8, [−21.2, +6.2]). Its saving against the baseline is only 34% because the D demonstrations are longer than the random ones (62.0 vs 49.2 MiB before pruning); pruning itself still halves the D cache (62.0 → 32.2 MiB). The same effect is why the BBH saving against the baseline is 48.1% while s12 vs s1 is 48.6%.
- Boolean was checked against the archived Stage 1 run at seed 1000 as a debugging aid only: same demonstrations, 0–1 of 200 predictions differ.
- Raw per-trajectory files (predictions, timings, retained positions, loss curves) are in `raw_archive.tar.xz`.

---

# Full tables

## Coverage

| benchmark | task x seed units | trajectories | endpoints | predictions | expected predictions |
|---|---|---|---|---|---|
| bbh | 98 / 98 | 294 / 294 | 490 / 490 | 94,355 | 94,355 |
| nlplr | 210 / 210 | 630 / 630 | 1050 / 1050 | 504,800 | 504,800 |

- Units missing a trajectory: 0. Units failing an alignment or cache check: 0.
- Units where arm D is identical to the random draw A (A is the first of D's 32 candidates): bbh 1 of 98, nlplr 4 of 210.

## BBH (27 configurations, seeds 1000-1002)

| arm | demonstrations | demo KV kept | update steps | accuracy | − baseline [95% CI] | cache MiB | ready s | adapt s | eval s | ready + eval s | peak train MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **baseline** | A random | 100% | 16 | 55.65 | — | 126.5 | 5.50 | 5.50 | 8.31 | 14.72 | 18260 |
| **s1** | D | 100% | 16 | 55.69 | +0.04 [-1.48, +1.51] | 126.5 | 5.51 | 5.49 | 8.31 | 14.73 | 18407 |
| **s12** | D | 50% | 16 | 56.87 | +1.22 [-0.30, +2.72] | 64.6 | 5.24 | 5.23 | 8.02 | 14.02 | 17458 |
| **s13** | D | 100% | 8 | 55.25 | -0.39 [-1.94, +1.10] | 126.5 | 2.86 | 2.84 | 8.31 | 11.01 | 18407 |
| **s123** | D | 50% | 8 | 56.35 | +0.71 [-0.82, +2.18] | 64.6 | 2.82 | 2.80 | 8.02 | 10.63 | 17458 |

| contrast | accuracy difference [95% CI] | tasks up / down / equal | fixed / broken (seed x question) |
|---|---|---|---|
| **s123 − baseline** | +0.71 [-0.82, +2.18] | 14 / 12 / 1 | 1,860 / 1,755 |
| s1 − baseline | +0.04 [-1.48, +1.51] | 9 / 18 / 0 | 1,837 / 1,840 |
| s12 − s1 | +1.18 [+0.13, +2.25] | 17 / 9 / 1 | 1,025 / 835 |
| s13 − s1 | -0.43 [-0.91, +0.04] | 10 / 16 / 1 | 219 / 294 |
| s123 − s12 | -0.52 [-1.00, -0.04] | 5 / 18 / 4 | 248 / 330 |
| s123 − s13 | +1.10 [+0.06, +2.10] | 18 / 8 / 1 | 1,046 / 863 |

| paired system contrast (median over tasks) [95% CI over seeds] | cache saving | adaptation speed-up | ready speed-up | eval speed-up | ready + eval speed-up |
|---|---|---|---|---|---|
| s123 vs baseline | 48.1% [47.6, 48.7] | 1.95× [1.91, 1.96] | 1.94× [1.90, 1.95] | 1.05× [1.04, 1.05] | 1.30× [1.29, 1.33] |
| s12 vs s1 | 48.6% [48.6, 48.6] | 1.04× [1.04, 1.06] | 1.04× [1.04, 1.06] | 1.05× [1.05, 1.05] | 1.05× [1.04, 1.05] |
| s13 vs s1 | 0.0% [0.0, 0.0] | 1.94× [1.94, 1.94] | 1.93× [1.93, 1.93] | 1.00× [1.00, 1.00] | 1.27× [1.27, 1.27] |
| s123 vs s12 | 0.0% [0.0, 0.0] | 1.86× [1.86, 1.87] | 1.86× [1.86, 1.87] | 1.00× [1.00, 1.00] | 1.25× [1.25, 1.26] |
| s123 vs s13 | 48.6% [48.6, 48.6] | 1.01× [1.00, 1.02] | 1.01× [1.00, 1.02] | 1.05× [1.05, 1.05] | 1.04× [1.03, 1.04] |
| s1 vs baseline | -0.3% [-1.4, 0.5] | 1.00× [0.99, 1.00] | 0.99× [0.99, 1.00] | 1.00× [1.00, 1.00] | 1.00× [0.99, 1.00] |

## BBH Boolean only (20 seeds)

| arm | demonstrations | demo KV kept | update steps | accuracy | − baseline [95% CI] | cache MiB | ready s | adapt s | eval s | ready + eval s | peak train MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **baseline** | A random | 100% | 16 | 78.15 | — | 22.5 | 2.71 | 2.71 | 2.92 | 5.63 | 15815 |
| **s1** | D | 100% | 16 | 79.80 | +1.65 [-1.60, +5.10] | 22.5 | 2.72 | 2.71 | 2.90 | 5.62 | 15837 |
| **s12** | D | 50% | 16 | 80.55 | +2.40 [-0.67, +5.68] | 12.5 | 2.74 | 2.73 | 2.83 | 5.57 | 15669 |
| **s13** | D | 100% | 8 | 80.10 | +1.95 [-1.25, +5.38] | 22.5 | 1.38 | 1.37 | 2.92 | 4.30 | 15837 |
| **s123** | D | 50% | 8 | 80.75 | +2.60 [-0.63, +5.92] | 12.5 | 1.46 | 1.45 | 2.86 | 4.32 | 15669 |

| contrast | accuracy difference [95% CI] | tasks up / down / equal | fixed / broken (seed x question) |
|---|---|---|---|
| **s123 − baseline** | +2.60 [-0.63, +5.92] | 1 / 0 / 0 | 460 / 356 |
| s1 − baseline | +1.65 [-1.60, +5.10] | 1 / 0 / 0 | 429 / 363 |
| s12 − s1 | +0.75 [-1.38, +2.98] | 1 / 0 / 0 | 223 / 193 |
| s13 − s1 | +0.30 [-0.12, +0.78] | 1 / 0 / 0 | 22 / 10 |
| s123 − s12 | +0.20 [-0.40, +0.80] | 1 / 0 / 0 | 33 / 25 |
| s123 − s13 | +0.65 [-1.48, +2.85] | 1 / 0 / 0 | 221 / 195 |

| paired system contrast (median over tasks) [95% CI over seeds] | cache saving | adaptation speed-up | ready speed-up | eval speed-up | ready + eval speed-up |
|---|---|---|---|---|---|
| s123 vs baseline | 44.4% [44.4, 44.4] | 1.86× [1.86, 1.87] | 1.85× [1.85, 1.86] | 1.02× [1.02, 1.02] | 1.30× [1.30, 1.30] |
| s12 vs s1 | 44.4% [44.4, 44.4] | 0.99× [0.99, 0.99] | 0.99× [0.99, 0.99] | 1.02× [1.02, 1.02] | 1.01× [1.01, 1.01] |
| s13 vs s1 | 0.0% [0.0, 0.0] | 1.98× [1.97, 1.98] | 1.97× [1.97, 1.97] | 0.99× [0.99, 0.99] | 1.31× [1.30, 1.31] |
| s123 vs s12 | 0.0% [0.0, 0.0] | 1.88× [1.88, 1.88] | 1.88× [1.87, 1.88] | 0.99× [0.99, 0.99] | 1.29× [1.29, 1.29] |
| s123 vs s13 | 44.4% [44.4, 44.4] | 0.95× [0.94, 0.95] | 0.95× [0.94, 0.95] | 1.02× [1.02, 1.02] | 1.00× [1.00, 1.00] |
| s1 vs baseline | 0.0% [0.0, 0.0] | 1.00× [1.00, 1.00] | 0.99× [0.99, 1.00] | 1.01× [1.01, 1.01] | 1.00× [1.00, 1.00] |

## NLP-LR (21 tasks, seeds 1000-1009)

| arm | demonstrations | demo KV kept | update steps | accuracy | − baseline [95% CI] | macro-F1 (classification) | cache MiB | ready s | adapt s | eval s | ready + eval s | peak train MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **baseline** | A random | 100% | 200 | 54.50 | — | 42.45 | 75.5 | 8.00 | 7.99 | 1.22 | 9.84 | 6028 |
| **s1** | D | 100% | 200 | 55.47 | +0.97 [-0.02, +1.94] | 44.52 | 76.8 | 8.08 | 8.06 | 1.23 | 10.50 | 6083 |
| **s12** | D | 50% | 200 | 55.11 | +0.61 [-0.44, +1.67] | 43.17 | 38.3 | 7.13 | 7.11 | 1.09 | 9.36 | 5348 |
| **s13** | D | 100% | 50 | 55.76 | +1.26 [+0.18, +2.34] | 42.45 | 76.8 | 2.10 | 2.08 | 1.23 | 3.99 | 6083 |
| **s123** | D | 50% | 50 | 55.01 | +0.51 [-0.59, +1.60] | 40.71 | 38.3 | 1.92 | 1.90 | 1.09 | 3.63 | 5348 |

| contrast | accuracy difference [95% CI] | tasks up / down / equal | fixed / broken (seed x question) |
|---|---|---|---|
| **s123 − baseline** | +0.51 [-0.59, +1.60] | 12 / 9 / 0 | 9,476 / 10,047 |
| s1 − baseline | +0.97 [-0.02, +1.94] | 14 / 7 / 0 | 9,762 / 9,417 |
| s12 − s1 | -0.36 [-1.14, +0.42] | 6 / 15 / 0 | 4,949 / 5,558 |
| s13 − s1 | +0.29 [-0.43, +1.01] | 11 / 9 / 1 | 5,051 / 4,481 |
| s123 − s12 | -0.10 [-0.77, +0.56] | 12 / 9 / 0 | 5,007 / 5,314 |
| s123 − s13 | -0.75 [-1.48, +0.03] | 7 / 14 / 0 | 3,215 / 4,701 |

| paired system contrast (median over tasks) [95% CI over seeds] | cache saving | adaptation speed-up | ready speed-up | eval speed-up | ready + eval speed-up |
|---|---|---|---|---|---|
| s123 vs baseline | 49.3% [48.9, 50.2] | 4.26× [4.21, 4.39] | 4.21× [4.15, 4.34] | 1.09× [1.09, 1.10] | 3.27× [3.03, 3.42] |
| s12 vs s1 | 50.1% [50.0, 50.1] | 1.14× [1.13, 1.15] | 1.14× [1.13, 1.15] | 1.08× [1.08, 1.09] | 1.12× [1.12, 1.14] |
| s13 vs s1 | 0.0% [0.0, 0.0] | 3.89× [3.87, 3.91] | 3.86× [3.84, 3.88] | 1.01× [1.00, 1.01] | 3.03× [3.00, 3.09] |
| s123 vs s12 | 0.0% [0.0, 0.0] | 3.81× [3.79, 3.87] | 3.78× [3.75, 3.84] | 1.01× [1.01, 1.01] | 2.95× [2.93, 3.03] |
| s123 vs s13 | 50.1% [50.0, 50.1] | 1.12× [1.12, 1.13] | 1.12× [1.11, 1.13] | 1.10× [1.09, 1.10] | 1.11× [1.10, 1.12] |
| s1 vs baseline | -1.6% [-2.3, 0.2] | 0.99× [0.97, 1.00] | 0.99× [0.97, 1.00] | 0.99× [0.98, 0.99] | 0.99× [0.97, 1.00] |

## NLP-LR classification (12 tasks)

| arm | demonstrations | demo KV kept | update steps | accuracy | − baseline [95% CI] | macro-F1 (classification) | cache MiB | ready s | adapt s | eval s | ready + eval s | peak train MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **baseline** | A random | 100% | 200 | 61.79 | — | 42.45 | 81.7 | 8.03 | 8.03 | 0.37 | 9.48 | 6050 |
| **s1** | D | 100% | 200 | 63.30 | +1.50 [-0.10, +3.12] | 44.52 | 80.9 | 8.33 | 8.30 | 0.37 | 10.61 | 6279 |
| **s12** | D | 50% | 200 | 63.16 | +1.37 [-0.32, +3.10] | 43.17 | 40.4 | 7.25 | 7.23 | 0.35 | 9.02 | 5457 |
| **s13** | D | 100% | 50 | 63.54 | +1.75 [+0.01, +3.47] | 42.45 | 80.9 | 2.16 | 2.14 | 0.37 | 3.46 | 6279 |
| **s123** | D | 50% | 50 | 63.16 | +1.37 [-0.41, +3.17] | 40.71 | 40.4 | 1.94 | 1.92 | 0.35 | 3.13 | 5457 |

| contrast | accuracy difference [95% CI] | tasks up / down / equal | fixed / broken (seed x question) |
|---|---|---|---|
| **s123 − baseline** | +1.37 [-0.41, +3.17] | 9 / 3 / 0 | 4,495 / 4,533 |
| s1 − baseline | +1.50 [-0.10, +3.12] | 8 / 4 / 0 | 4,656 / 4,316 |
| s12 − s1 | -0.13 [-1.40, +1.15] | 4 / 8 / 0 | 2,480 / 2,706 |
| s13 − s1 | +0.25 [-0.84, +1.32] | 6 / 5 / 1 | 2,217 / 1,939 |
| s123 − s12 | -0.00 [-1.03, +0.98] | 8 / 4 / 0 | 2,099 / 2,251 |
| s123 − s13 | -0.38 [-1.59, +0.89] | 6 / 6 / 0 | 1,587 / 2,243 |

| paired system contrast (median over tasks) [95% CI over seeds] | cache saving | adaptation speed-up | ready speed-up | eval speed-up | ready + eval speed-up |
|---|---|---|---|---|---|
| s123 vs baseline | 49.5% [48.9, 50.5] | 4.26× [4.19, 4.47] | 4.21× [4.13, 4.41] | 1.09× [1.08, 1.09] | 3.32× [2.99, 3.58] |
| s12 vs s1 | 50.1% [50.0, 50.1] | 1.15× [1.14, 1.16] | 1.15× [1.14, 1.16] | 1.08× [1.07, 1.08] | 1.14× [1.13, 1.14] |
| s13 vs s1 | 0.0% [0.0, 0.0] | 3.89× [3.87, 3.91] | 3.86× [3.84, 3.88] | 1.00× [1.00, 1.00] | 3.41× [3.40, 3.47] |
| s123 vs s12 | 0.0% [0.0, 0.0] | 3.79× [3.77, 3.84] | 3.75× [3.74, 3.81] | 1.01× [1.01, 1.01] | 3.31× [3.30, 3.40] |
| s123 vs s13 | 50.1% [50.0, 50.1] | 1.12× [1.12, 1.13] | 1.12× [1.12, 1.13] | 1.09× [1.08, 1.09] | 1.11× [1.10, 1.12] |
| s1 vs baseline | -1.1% [-2.4, 1.0] | 0.98× [0.96, 1.00] | 0.98× [0.95, 1.00] | 0.99× [0.98, 1.00] | 0.97× [0.95, 1.00] |

## NLP-LR multiple choice (9 tasks)

| arm | demonstrations | demo KV kept | update steps | accuracy | − baseline [95% CI] | cache MiB | ready s | adapt s | eval s | ready + eval s | peak train MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **baseline** | A random | 100% | 200 | 44.77 | — | 58.1 | 7.61 | 7.61 | 1.55 | 9.84 | 5313 |
| **s1** | D | 100% | 200 | 45.03 | +0.26 [-0.63, +1.18] | 59.5 | 8.08 | 8.06 | 1.58 | 10.50 | 6022 |
| **s12** | D | 50% | 200 | 44.36 | -0.40 [-1.39, +0.59] | 29.7 | 7.06 | 7.04 | 1.48 | 9.63 | 5214 |
| **s13** | D | 100% | 50 | 45.38 | +0.61 [-0.42, +1.63] | 59.5 | 2.10 | 2.08 | 1.56 | 4.33 | 6022 |
| **s123** | D | 50% | 50 | 44.15 | -0.62 [-1.70, +0.47] | 29.7 | 1.88 | 1.87 | 1.42 | 3.71 | 5214 |

| contrast | accuracy difference [95% CI] | tasks up / down / equal | fixed / broken (seed x question) |
|---|---|---|---|
| **s123 − baseline** | -0.62 [-1.70, +0.47] | 3 / 6 / 0 | 4,981 / 5,514 |
| s1 − baseline | +0.26 [-0.63, +1.18] | 6 / 3 / 0 | 5,106 / 5,101 |
| s12 − s1 | -0.66 [-1.44, +0.13] | 2 / 7 / 0 | 2,469 / 2,852 |
| s13 − s1 | +0.35 [-0.50, +1.20] | 5 / 4 / 0 | 2,834 / 2,542 |
| s123 − s12 | -0.22 [-1.01, +0.60] | 4 / 5 / 0 | 2,908 / 3,063 |
| s123 − s13 | -1.23 [-1.86, -0.60] | 1 / 8 / 0 | 1,628 / 2,458 |

| paired system contrast (median over tasks) [95% CI over seeds] | cache saving | adaptation speed-up | ready speed-up | eval speed-up | ready + eval speed-up |
|---|---|---|---|---|---|
| s123 vs baseline | 49.2% [48.2, 50.2] | 4.30× [4.15, 4.40] | 4.27× [4.09, 4.35] | 1.09× [1.09, 1.10] | 3.27× [2.97, 3.38] |
| s12 vs s1 | 50.0% [50.0, 50.1] | 1.11× [1.10, 1.12] | 1.11× [1.10, 1.12] | 1.10× [1.10, 1.10] | 1.11× [1.10, 1.12] |
| s13 vs s1 | 0.0% [0.0, 0.0] | 3.89× [3.86, 3.90] | 3.87× [3.84, 3.88] | 1.02× [1.01, 1.02] | 3.00× [2.92, 3.04] |
| s123 vs s12 | 0.0% [0.0, 0.0] | 3.87× [3.86, 3.88] | 3.85× [3.83, 3.85] | 1.01× [1.00, 1.01] | 2.95× [2.85, 2.97] |
| s123 vs s13 | 50.0% [50.0, 50.1] | 1.12× [1.11, 1.13] | 1.12× [1.11, 1.13] | 1.10× [1.09, 1.10] | 1.11× [1.10, 1.12] |
| s1 vs baseline | -1.7% [-3.7, 0.3] | 1.00× [0.97, 1.01] | 1.00× [0.96, 1.00] | 0.98× [0.98, 0.99] | 0.99× [0.97, 1.00] |

## NLP-LR in the MetaICL metric (macro-F1 for classification, accuracy for multiple choice)

| arm | macro-F1, 12 classification tasks | − baseline [95% CI] | MetaICL score, 21 tasks (macro-F1 for classification, accuracy for multiple choice) | − baseline [95% CI] |
|---|---|---|---|---|
| **baseline** | 42.45 | — | 43.44 | — |
| **s1** | 44.52 | +2.08 [+0.35, +3.84] | 44.74 | +1.30 [+0.22, +2.39] |
| **s12** | 43.17 | +0.72 [-0.98, +2.52] | 43.68 | +0.24 [-0.86, +1.36] |
| **s13** | 42.45 | +0.00 [-1.73, +1.79] | 43.70 | +0.26 [-0.83, +1.39] |
| **s123** | 40.71 | -1.74 [-3.49, +0.07] | 42.18 | -1.26 [-2.35, -0.13] |

| contrast | macro-F1, 12 classification tasks [95% CI] | tasks up / down | MetaICL score, 21 tasks (macro-F1 for classification, accuracy for multiple choice) [95% CI] | tasks up / down |
|---|---|---|---|---|
| s123 − baseline | -1.74 [-3.49, +0.07] | 3 / 9 | -1.26 [-2.35, -0.13] | 6 / 15 |
| s1 − baseline | +2.08 [+0.35, +3.84] | 9 / 3 | +1.30 [+0.22, +2.39] | 15 / 6 |
| s12 − s1 | -1.35 [-2.84, +0.07] | 2 / 10 | -1.06 [-1.96, -0.17] | 4 / 17 |
| s13 − s1 | -2.08 [-3.29, -0.89] | 2 / 9 | -1.04 [-1.81, -0.26] | 7 / 13 |
| s123 − s12 | -2.46 [-3.67, -1.24] | 2 / 10 | -1.50 [-2.25, -0.70] | 6 / 15 |
| s123 − s13 | -1.74 [-3.00, -0.46] | 2 / 10 | -1.52 [-2.30, -0.75] | 3 / 18 |

| classification task | baseline F1 | s1 F1 | s12 F1 | s13 F1 | s123 F1 | s123 − baseline F1 [95% CI] |
|---|---|---|---|---|---|---|
| climate_fever | 21.9 | 26.7 | 25.2 | 26.3 | 23.0 | +1.1 [-1.8, +4.2] |
| ethos-national_origin | 50.0 | 49.5 | 48.8 | 48.8 | 47.7 | -2.3 [-8.4, +3.4] |
| ethos-race | 48.1 | 44.9 | 45.4 | 44.9 | 44.9 | -3.2 [-9.1, +0.6] |
| ethos-religion | 44.7 | 45.5 | 46.5 | 45.5 | 43.5 | -1.2 [-5.4, +1.8] |
| financial_phrasebank | 56.9 | 62.3 | 58.8 | 55.1 | 46.7 | -10.2 [-18.6, -1.4] |
| glue-wnli | 40.8 | 50.1 | 45.2 | 50.7 | 48.1 | +7.3 [-2.4, +16.4] |
| hate_speech18 | 47.4 | 47.5 | 47.3 | 47.1 | 47.0 | -0.4 [-1.0, +0.0] |
| poem_sentiment | 33.6 | 34.0 | 32.2 | 29.0 | 28.8 | -4.8 [-10.0, -0.0] |
| sick | 45.8 | 48.7 | 48.7 | 46.0 | 42.0 | -3.8 [-7.8, +0.1] |
| tweet_eval-hate | 54.0 | 54.0 | 52.9 | 50.4 | 49.9 | -4.1 [-8.9, +0.6] |
| tweet_eval-stance_atheism | 32.6 | 37.4 | 35.5 | 37.0 | 37.6 | +5.0 [-6.3, +15.5] |
| tweet_eval-stance_feminist | 33.8 | 33.5 | 31.5 | 28.6 | 29.3 | -4.4 [-11.5, +2.5] |

## Per task, baseline vs s123 — BBH (27 configurations, seeds 1000-1002)

| task | baseline | s1 | s12 | s13 | s123 | s123 − baseline [95% CI] | fixed / broken | cache MiB baseline → s123 (saving) | adaptation speed-up | ready speed-up |
|---|---|---|---|---|---|---|---|---|---|---|
| boolean_expressions | 77.0 | 73.5 | 77.7 | 74.3 | 77.7 | +0.7 [-6.0, +7.8] | 52 / 48 | 22.5 → 12.5 (44%) | 1.86× | 1.85× |
| causal_judgement | 58.0 | 56.8 | 57.5 | 58.3 | 57.3 | -0.7 [-6.9, +6.2] | 44 / 47 | 337.9 → 177.0 (46%) | 1.98× | 1.97× |
| date_understanding | 54.2 | 53.3 | 55.7 | 53.3 | 54.8 | +0.7 [-5.5, +6.5] | 85 / 81 | 126.5 → 64.6 (48%) | 1.95× | 1.94× |
| disambiguation_qa | 65.5 | 72.7 | 72.7 | 71.0 | 72.3 | +6.8 [-2.3, +17.7] | 110 / 69 | 99.2 → 51.1 (48%) | 1.95× | 1.93× |
| dyck_languages | 49.8 | 48.3 | 43.7 | 44.5 | 42.8 | -7.0 [-21.2, +6.2] | 76 / 118 | 49.2 → 32.2 (34%) | 1.71× | 1.70× |
| formal_fallacies | 55.2 | 54.3 | 52.7 | 54.7 | 55.7 | +0.5 [-5.3, +6.3] | 93 / 90 | 165.0 → 80.8 (50%) | 2.03× | 2.01× |
| geometric_shapes | 55.0 | 54.2 | 58.0 | 53.0 | 53.0 | -2.0 [-11.0, +6.8] | 105 / 117 | 161.1 → 81.4 (48%) | 1.85× | 1.85× |
| hyperbaton | 75.8 | 74.7 | 82.3 | 72.7 | 80.3 | +4.5 [-2.0, +11.7] | 83 / 56 | 46.1 → 24.9 (47%) | 1.82× | 1.81× |
| logical_deduction_five_objects | 43.5 | 43.2 | 43.3 | 43.3 | 43.7 | +0.2 [-6.5, +6.8] | 73 / 72 | 183.5 → 94.9 (48%) | 2.14× | 2.13× |
| logical_deduction_seven_objects | 46.2 | 44.2 | 46.7 | 43.7 | 46.3 | +0.2 [-3.5, +4.0] | 41 / 40 | 235.9 → 115.6 (51%) | 2.20× | 2.19× |
| logical_deduction_three_objects | 64.5 | 62.5 | 65.0 | 62.0 | 63.2 | -1.3 [-10.3, +8.0] | 61 / 69 | 131.8 → 68.8 (49%) | 1.96× | 1.95× |
| movie_recommendation | 89.8 | 89.3 | 85.8 | 88.7 | 85.0 | -4.8 [-9.5, -0.7] | 18 / 47 | 76.8 → 40.5 (47%) | 1.87× | 1.86× |
| multistep_arithmetic_two | 1.8 | 1.0 | 1.8 | 1.2 | 0.7 | -1.2 [-3.3, +0.8] | 4 / 11 | 43.8 → 22.8 (48%) | 1.80× | 1.79× |
| navigate | 64.5 | 56.5 | 62.0 | 57.7 | 63.7 | -0.8 [-7.2, +4.2] | 62 / 67 | 68.5 → 39.1 (42%) | 1.72× | 1.71× |
| object_counting | 50.8 | 58.3 | 62.0 | 57.0 | 59.3 | +8.5 [-3.5, +19.8] | 128 / 77 | 54.0 → 28.0 (49%) | 1.75× | 1.74× |
| penguins_in_a_table | 47.9 | 46.2 | 47.2 | 47.6 | 47.2 | -0.7 [-9.4, +8.0] | 45 / 47 | 221.0 → 115.9 (48%) | 2.02× | 2.01× |
| reasoning_about_colored_objects | 57.7 | 54.2 | 54.3 | 54.5 | 54.8 | -2.8 [-10.2, +4.0] | 62 / 79 | 157.2 → 78.5 (50%) | 2.10× | 2.09× |
| ruin_names | 81.0 | 81.3 | 84.0 | 81.2 | 83.8 | +2.8 [-9.0, +12.7] | 49 / 32 | 74.9 → 41.6 (46%) | 1.86× | 1.85× |
| salient_translation_error_detection | 46.3 | 52.8 | 55.0 | 52.7 | 53.3 | +7.0 [-2.5, +16.5] | 115 / 73 | 310.5 → 161.2 (48%) | 2.13× | 2.12× |
| snarks | 61.7 | 69.5 | 68.2 | 68.5 | 67.7 | +6.0 [-2.3, +14.8] | 67 / 44 | 70.2 → 34.5 (51%) | 1.95× | 1.94× |
| sports_understanding | 80.8 | 85.4 | 81.1 | 83.8 | 81.1 | +0.3 [-5.6, +5.9] | 54 / 52 | 31.2 → 17.5 (44%) | 1.82× | 1.80× |
| temporal_sequences | 99.7 | 92.8 | 97.5 | 91.0 | 97.0 | -2.7 [-8.5, +1.0] | 2 / 18 | 224.8 → 112.2 (50%) | 2.11× | 2.10× |
| tracking_shuffled_objects_five_objects | 20.8 | 23.0 | 21.7 | 22.7 | 20.8 | +0.0 [-5.8, +5.7] | 88 / 88 | 207.0 → 107.4 (48%) | 1.99× | 1.98× |
| tracking_shuffled_objects_seven_objects | 16.2 | 14.8 | 19.8 | 16.0 | 18.7 | +2.5 [-2.5, +7.3] | 79 / 64 | 269.1 → 136.9 (49%) | 2.18× | 2.17× |
| tracking_shuffled_objects_three_objects | 33.2 | 33.5 | 33.0 | 32.2 | 32.8 | -0.3 [-6.3, +5.2] | 95 / 97 | 155.1 → 79.6 (49%) | 1.99× | 1.97× |
| web_of_lies | 52.3 | 50.3 | 50.2 | 49.0 | 50.2 | -2.2 [-9.0, +5.2] | 115 / 128 | 67.2 → 35.2 (48%) | 1.85× | 1.83× |
| word_sorting | 53.2 | 56.8 | 56.5 | 57.5 | 58.2 | +5.0 [+0.0, +10.0] | 54 / 24 | 62.6 → 35.5 (43%) | 1.81× | 1.80× |

## Per task, baseline vs s123 — NLP-LR (21 tasks, seeds 1000-1009)

| task | baseline | s1 | s12 | s13 | s123 | s123 − baseline [95% CI] | fixed / broken | cache MiB baseline → s123 (saving) | adaptation speed-up | ready speed-up |
|---|---|---|---|---|---|---|---|---|---|---|
| ai2_arc | 27.8 | 27.9 | 25.6 | 26.3 | 25.7 | -2.1 [-5.1, +1.0] | 235 / 299 | 96.0 → 48.7 (48%) | 4.30× | 4.27× |
| climate_fever | 31.4 | 39.9 | 39.2 | 41.7 | 38.2 | +6.8 [+2.2, +11.4] | 585 / 377 | 85.7 → 41.7 (53%) | 4.76× | 4.69× |
| codah | 45.7 | 45.3 | 46.9 | 46.6 | 46.4 | +0.7 [-2.1, +3.7] | 603 / 562 | 55.2 → 28.2 (49%) | 3.91× | 3.86× |
| commonsense_qa | 43.9 | 44.5 | 43.0 | 46.0 | 43.8 | -0.2 [-2.0, +1.7] | 1342 / 1364 | 58.1 → 29.7 (50%) | 4.04× | 3.99× |
| ethos-national_origin | 76.7 | 77.6 | 77.2 | 77.2 | 78.4 | +1.7 [-2.6, +7.5] | 47 / 32 | 62.5 → 33.2 (49%) | 3.79× | 3.76× |
| ethos-race | 79.0 | 81.6 | 81.4 | 81.6 | 81.5 | +2.5 [-0.2, +7.1] | 34 / 12 | 62.5 → 35.9 (43%) | 2.99× | 2.97× |
| ethos-religion | 73.7 | 76.6 | 76.4 | 76.8 | 77.1 | +3.4 [-0.5, +8.5] | 44 / 14 | 62.5 → 32.4 (49%) | 3.69× | 3.65× |
| financial_phrasebank | 68.0 | 68.4 | 65.8 | 68.2 | 64.6 | -3.4 [-8.5, +2.0] | 996 / 1326 | 77.7 → 39.2 (51%) | 4.26× | 4.21× |
| glue-wnli | 48.8 | 52.9 | 50.4 | 52.4 | 51.4 | +2.5 [-6.9, +10.4] | 95 / 82 | 144.7 → 71.7 (50%) | 4.83× | 4.79× |
| hate_speech18 | 88.5 | 88.5 | 88.7 | 88.7 | 88.7 | +0.2 [+0.0, +0.4] | 53 / 11 | 58.4 → 30.7 (49%) | 4.11× | 4.06× |
| openbookqa | 30.8 | 31.1 | 30.9 | 30.4 | 29.4 | -1.3 [-3.8, +1.1] | 401 / 467 | 57.7 → 28.1 (50%) | 4.24× | 4.19× |
| poem_sentiment | 61.6 | 59.8 | 61.9 | 62.3 | 63.9 | +2.3 [-3.4, +8.3] | 85 / 61 | 39.6 → 19.8 (49%) | 4.22× | 4.15× |
| qasc | 29.4 | 28.0 | 26.9 | 29.6 | 25.4 | -4.0 [-7.2, -0.9] | 812 / 1186 | 39.5 → 20.1 (49%) | 4.25× | 4.18× |
| quarel | 54.4 | 55.1 | 54.1 | 55.5 | 55.5 | +1.1 [-2.3, +4.5] | 379 / 349 | 105.4 → 52.9 (49%) | 4.62× | 4.59× |
| quartz-no_knowledge | 55.2 | 54.6 | 54.6 | 54.6 | 53.5 | -1.7 [-4.9, +1.5] | 561 / 626 | 75.5 → 38.3 (48%) | 4.33× | 4.28× |
| quartz-with_knowledge | 52.1 | 53.4 | 51.5 | 52.2 | 50.9 | -1.1 [-4.1, +1.8] | 530 / 574 | 123.4 → 64.3 (47%) | 4.95× | 4.91× |
| sick | 62.5 | 62.5 | 63.4 | 64.6 | 60.3 | -2.2 [-6.8, +2.3] | 711 / 820 | 96.5 → 49.3 (49%) | 4.48× | 4.43× |
| superglue-copa | 63.6 | 65.3 | 65.9 | 67.4 | 66.7 | +3.1 [-2.4, +8.5] | 118 / 87 | 56.3 → 28.0 (50%) | 4.34× | 4.28× |
| tweet_eval-hate | 57.8 | 57.6 | 57.2 | 58.6 | 58.2 | +0.4 [-2.8, +3.6] | 1622 / 1582 | 101.3 → 50.5 (50%) | 4.58× | 4.55× |
| tweet_eval-stance_atheism | 50.0 | 51.5 | 54.0 | 51.0 | 54.6 | +4.6 [-6.9, +17.1] | 114 / 90 | 86.7 → 43.1 (50%) | 4.47× | 4.41× |
| tweet_eval-stance_feminist | 43.6 | 42.5 | 42.4 | 39.6 | 41.0 | -2.5 [-11.6, +6.4] | 109 / 126 | 86.5 → 43.4 (50%) | 4.26× | 4.20× |

## Where the preparation time goes (median over tasks of the per-task median, seconds)

| benchmark | arm | select | encode | prefill | prune (score + move) | update | adapt | ready |
|---|---|---|---|---|---|---|---|---|
| BBH | baseline | 0.0002 | 0.0010 | 0.096 | 0.000 | 5.40 | 5.50 | 5.50 |
| BBH | s1 | 0.0139 | 0.0011 | 0.093 | 0.000 | 5.39 | 5.49 | 5.51 |
| BBH | s12 | 0.0139 | 0.0011 | 0.095 | 0.228 | 4.90 | 5.23 | 5.24 |
| BBH | s13 | 0.0139 | 0.0011 | 0.093 | 0.000 | 2.75 | 2.84 | 2.86 |
| BBH | s123 | 0.0139 | 0.0011 | 0.095 | 0.228 | 2.48 | 2.80 | 2.82 |
| NLP-LR | baseline | 0.0002 | 0.0023 | 0.010 | 0.000 | 7.98 | 7.99 | 8.00 |
| NLP-LR | s1 | 0.0186 | 0.0023 | 0.010 | 0.000 | 8.05 | 8.06 | 8.08 |
| NLP-LR | s12 | 0.0186 | 0.0024 | 0.010 | 0.031 | 7.07 | 7.11 | 7.13 |
| NLP-LR | s13 | 0.0186 | 0.0023 | 0.010 | 0.000 | 2.07 | 2.08 | 2.10 |
| NLP-LR | s123 | 0.0186 | 0.0024 | 0.010 | 0.031 | 1.86 | 1.90 | 1.92 |

## Failures

- Logged trajectory failures (including ones that succeeded on retry): 0.
- Units still incomplete: 0.
