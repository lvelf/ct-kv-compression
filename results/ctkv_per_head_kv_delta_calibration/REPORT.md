# Per-head K/V update calibration: pilot report

Guideline: `docs/experiment_guideline/ctkv_per_head_kv_delta_calibration.md`. Run 2026-11-30, Llama-3-8B-Instruct, one RTX 5090. Code: `kvcal_run.py`, `kvcal_analyze.py` in `experiments/ctkv_per_head_kv_delta_calibration/`. Full tables: `REPORT_results.md`.

## Result

**Per-head coefficients do not beat two shared coefficients, and the head assignment does not matter.** The pilot criterion (better than both shared K/V and the shuffle, Date within 1 point of full CT-KV) is not met.

| condition (3 seeds, 200 test questions) | ICL | full CT-KV | global | shared K/V | per-head | layer means | shuffled |
|---|---|---|---|---|---|---|---|
| Boolean, original prompts | 85.17 | 71.50 | 82.50 | 82.50 | 82.33 | 82.67 | 82.28 |
| Date, original prompts | 48.33 | 56.67 | 56.67 | 56.50 | 55.33 | 55.67 | 55.72 |
| Boolean, 2 True / 8 False (stress) | 81.67 | 77.67 | 81.50 | 81.33 | 81.33 | 81.00 | 81.39 |

| contrast (points [95% CI, descriptive]) | Boolean original | Date original | Boolean stress |
|---|---|---|---|
| per-head − shared K/V | −0.17 [−2.50, +1.50] | −1.17 [−2.50, +0.00] | +0.00 [−0.67, +0.67] |
| per-head − shuffled | +0.06 [−0.83, +0.94] | −0.39 [−1.67, +0.83] | −0.06 [−0.33, +0.00] |
| per-head − layer means | −0.33 [−1.33, +0.50] | −0.33 [−2.00, +1.33] | +0.33 [+0.00, +1.17] |
| shared K/V − global | +0.00 | −0.17 [−1.00, +0.67] | −0.17 [−1.33, +0.50] |
| per-head − full CT-KV | +10.83 [+3.83, +18.84] | −1.33 [−3.00, +0.00] | +3.67 [−0.17, +8.50] |
| per-head − ICL | −2.83 [−10.50, +1.50] | +7.00 [+1.67, +12.67] | −0.33 [−3.00, +1.67] |

## What the calibration actually does

- **It works as a switch between ICL and full CT-KV, and one global coefficient is enough for that.** On Date all three seeds select 1.0 (keep the update); on Boolean most seeds select 0 or 0.25 (drop it). Global already recovers +11.00 over full CT-KV on Boolean and keeps 100% of the Date gain. This costs 10 extra labels.
- **Separate K and V strengths add nothing.** Shared K/V equals global within one question in every condition, although the selected pairs differ (for example Date seed 2 selects K = 0, V = 1 with the same accuracy as K = V = 1).
- **Per-head fitting lowers calibration loss but not test loss or accuracy.** Boolean original: calibration NLL 0.373 → 0.252, test NLL 0.581 → 0.608. Date: 0.422 → 0.396 on calibration, 0.469 → 0.467 on test, accuracy −1.17. This is fitting ten questions.
- **The fitted gates barely distinguish heads.** Within-layer SD of the coefficients is 0.02–0.11 (box ±0.25). Shuffling them within a layer and replacing them with layer means give the same accuracy.
- **The switch fails on one prompt.** Boolean original seed 2 selects 0.5 on calibration and scores 76.0, against 84.0 for ICL and 64.0 for full. That one seed is the whole −2.67 gap between the calibrated arms and ICL on Boolean. Ten calibration questions do not reliably identify the endpoint.
- **Boolean prediction bias.** Original prompts: full CT-KV loses accuracy on both labels (True 87.7 → 72.6, False 82.3 → 70.2); calibrated arms predict True more often than ICL (0.62 vs 0.55) and lose on False (72). Stress prompts: full CT-KV shifts toward False (predicted True 0.62 → 0.49); every calibrated arm returns to the ICL rate (0.60) and ICL accuracy.

## Checks and caveats

- Smoke (Boolean seed 0) passed: all-zero and all-one coefficients reproduce the saved endpoints bitwise and give identical decoded answers; snapshots unchanged; shuffles preserve each layer's pairs; best shared pair is never worse than best global. 9 of 9 prompts completed, no check failed.
- **BF16 rounding.** The cache is stored in BF16. The 16-step fit changes 12–20% of key entries and 72–83% of value entries, and 15–42% of those move by a single BF16 unit. After interpolation and rounding the loss is a step function of the coefficients, so a coefficient of exactly 0.5 sits on a rounding tie for those entries, and the coefficient gradient is a straight-through estimate. The finite-difference check fails at 0.5 for this reason and passes at 0.37 (ratio 0.86–0.98 for steps of 0.1–0.3). Fine-grained per-head coefficients are therefore partly below the resolution of the cache.
- The dense fit is not bit-reproducible run to run (smoke selected K = 0 and K = 0.25 on two runs of the same prompt), as in earlier BBH runs.
- Three historical seeds and previously inspected test questions: a pilot. Calibrated arms use 20 labels; ICL and full CT-KV use 10.
- Stress prompts are the archived arm A prefixes of `results/ctkv_p2d_pilot/runs/stress`.

## Cost per prompt

| | Boolean (180 prefix tokens) | Date (1,014 prefix tokens) |
|---|---|---|
| dense fit | 2.7 s | 5.5 s |
| calibration: grid of 25 pairs | 3.9 s | 5.9 s |
| calibration: per-head, 20 steps | 6.5 s | 10.0 s |
| peak GPU memory | 15.5 GiB | 18.1 GiB |

A global grid of 5 values costs about one fifth of the 25-pair grid.

## Decision

Not promising for confirmation as specified. If anything is carried forward it is the cheapest arm: one global coefficient chosen on calibration questions, which is early stopping between two endpoints. No transfer to NLP-LR was run.
