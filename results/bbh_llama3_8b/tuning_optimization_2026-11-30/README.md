# BBH Follow-up Experiment (11/30)

**After test-time training, how much accuracy does CT-KV add, and how much adaptation time does it cost? Can early stopping or updating only the values preserve accuracy?**

**November 30, 2026 · 5 BBH tasks · 234 original configurations · 36 TTT pairs rerun with a shared adapter**

We evaluated Llama 3 8B Instruct on one A100-SXM4-80GB. Each task used a full demonstration cache, three demonstration seeds and the same 200 held-out questions. Test-time training (TTT) updates a LoRA adapter. CT-KV updates the keys and values in the demonstration cache while the model and adapter stay frozen. Adaptation time includes cache preparation and updates. Test decoding was timed separately.

## Main insights

1. **Date Understanding gained from adding CT-KV in all nine settings.** With 20 demonstrations, eight extra CT-KV updates added **13.50, 8.17 and 0.50 percentage points** after 4, 8 and 16 TTT steps, respectively. The extra updates cost about **11 seconds** at each budget.
2. **On Boolean Expressions, standard in-context learning (ICL) outscored every TTT + CT-KV setting at the same shot count.** Adding CT-KV improved five of nine TTT results. The largest gain came at 20 shots and eight TTT steps, where accuracy rose from **71.00% to 79.67%**. ICL scored **82.33%** on the same prompts.
3. **Early stopping saved time on both tasks, with different accuracy outcomes.** Compared with 16 fixed CT-KV updates, Boolean gained **6.50 points** and saved **1.79 seconds** on average. Most of the gain came from one seed that selected the untuned cache. Date saved **1.74 seconds** and lost **1.17 points**, exceeding the one-point tolerance set before the experiment.
4. **Updating only V lowered held-out answer loss on all three comparison tasks, with mixed effects on test accuracy.** Compared with updating both K and V, V-only scored **2.83 points lower** on Hyperbaton, **0.83 points higher** on Navigate and **the same 48.17%** on Object Counting.

## What do eight CT-KV updates add after TTT?

Each cell is the change in test accuracy, in percentage points, from adding eight CT-KV updates at the specified TTT budget. Each row’s time range covers the three TTT budgets.

| Task | Shots | After 4 TTT steps | After 8 | After 16 | Extra time |
|---|---:|---:|---:|---:|---:|
| Boolean Expressions | 5 | −3.33 | −0.67 | −0.17 | 2.63–3.06 s |
| Boolean Expressions | 10 | +5.17 | +2.67 | −0.50 | 4.86–4.99 s |
| Boolean Expressions | 20 | +2.67 | +8.67 | +1.67 | 9.86–9.98 s |
| Date Understanding | 5 | +1.50 | +2.00 | +0.33 | 2.91–3.00 s |
| Date Understanding | 10 | +3.67 | +1.33 | +3.00 | 4.68–4.97 s |
| Date Understanding | 20 | +13.50 | +8.17 | +0.50 | 11.08–11.12 s |

![Paired change in accuracy after eight CT-KV updates, by task, shot count and TTT budget](figures/ttt_stacked_gain.png)

**Date, 20-shot.** Eight TTT steps plus eight CT-KV updates reached **65.00% in 32.68 s**. Sixteen TTT steps plus the same eight updates also reached **65.00%**, in **54.04 s**. The largest mean gain (+13.50 points after four TTT steps) came from seed-level changes of +7.5, +32.0 and +1.0 points.

**Boolean, 20-shot.** Adding eight CT-KV updates to eight TTT steps raised accuracy from 71.00% to 79.67%. ICL alone reached **82.33%**, and four CT-KV updates alone reached **83.33% in 3.09 s**. The choice of baseline changes the practical conclusion.

![Test accuracy against measured adaptation time for the compared methods](figures/accuracy_vs_time.png)

[Method accuracies and times](tables/method_costs.csv) · [Three-seed means](tables/ttt_stacked_gain.csv) · [Per-seed gains, answer changes and timings](tables/ttt_paired_by_seed.csv)

## Does early stopping save time?

The online rule checked one additional labeled demonstration at steps 0, 2, 4, 8 and 16. At the first check without an improvement in answer loss, it returned the best previous checkpoint. The online times include these checks.

| 10-shot task | ICL accuracy | Fixed 16 updates | Online stopping | Time saved |
|---|---:|---:|---:|---:|
| Boolean Expressions | 85.67% | 71.17% · 6.53 s | 77.67% · 4.74 s | 1.79 s |
| Date Understanding | 48.83% | 55.67% · 7.51 s | 54.50% · 5.77 s | 1.74 s |

Boolean met the prespecified criterion of a positive time saving and at most one percentage point lower mean accuracy. One seed contributed most of the recovery when it returned to step zero. Date missed the criterion with a 1.17-point accuracy drop.

## Does updating only V generalize better?

| 10-shot task | ICL | K only | V only | K and V |
|---|---:|---:|---:|---:|
| Hyperbaton | 62.17% | 61.17% | 61.17% | 64.00% |
| Navigate | 62.33% | 62.33% | 63.83% | 63.00% |
| Object Counting | 45.83% | 49.17% | 48.17% | 48.17% |

Updating only V gave slightly lower held-out answer loss than updating both K and V on all three tasks. Its test accuracy fell by 2.83 points on Hyperbaton, rose by 0.83 on Navigate, and matched the mean on Object Counting. These tasks were held out when developing the update strategy and had appeared in the earlier benchmark-wide evaluation. [Original condition means, training loss and diagnostic loss](tables/conditions.csv)

## Coverage and interpretation

The original run completed 234 configurations across early stopping (18), K/V updates (36) and TTT comparisons (180). Of 54 TTT comparisons at a fixed positive budget, 18 original pairs had matching sampled adapter fingerprints. We repeated the other 36 pairs, fitting TTT once per pair and checking a hash of every LoRA parameter before and after scoring both arms. The 72 repaired endpoints replace the corresponding original endpoints in the paired analysis. Each comparison uses the same ordered questions and demonstrations in both arms.

Three seeds capture limited variation in demonstration choice. Equal observed means do not establish statistical equivalence. The stacked comparison tests a single eight-update CT-KV budget, and timing reflects this implementation and GPU. [Reproduction instructions and source](reproduction/README.md)
