# P2D applied to CT-KV: BBH pilot (Llama-3-8B-Instruct) and NLP-LR transfer (GPT-2 Large)

Run 2026-11-30 on one RTX 5090. Protocol: `protocol.md` (guideline at upstream a92623b). All tables: `REPORT_results.md`. Step 16 is the endpoint; accuracy is on the fixed 200 test questions per task; three demo seeds.

## Answer

**The P2D head set does not matter for CT-KV, and the combined method is not a reliable improvement.**

| step-16 accuracy, mean of 3 seeds | Boolean | Date | Boolean 2T/8F stress |
|---|---|---|---|
| A: standard CT-KV (random demos, all heads) | 71.67 | 55.50 | 77.33 |
| B: P2D demos, all heads | 78.67 | 58.67 | 72.67 |
| C: random demos, P2D heads | 85.00 | 49.50 | 82.33 |
| D: P2D demos, P2D heads | 82.33 | 51.00 | 82.00 |
| E: P2D demos, random 26 heads (3 masks) | 82.11 | 51.22 | 82.72 |
| F: dataset-aware refinement demos, all heads | 82.00 | 57.00 | n/a |
| G: accuracy-only demos, all heads | 80.00 | 60.67 | 82.33 |

1. **Head identity (D − E): +0.22, −0.22, −0.72 pp.** Updating the 26 P2D heads is indistinguishable from updating 26 random heads with the same per-layer counts. D and E disagree on at most 32 of 600 answers per setting.
2. **Selective updating (C − A, D − B) acts as a brake on tuning, in both directions.** Restricting updates to 10% of the heads shrinks the cache update to about 40% of its full-update norm and leaves training loss well above the full-update value (Boolean 0.63 vs 0.36 for the P2D prefix; Date 0.48 vs 0.14). On Boolean, where full CT-KV *lowers* accuracy from its own ICL (A: 85.2 → 71.7), the brake helps: C − A = +13.3 pp [+5.5, +20.8]. On Date, where full CT-KV helps (A: 48.3 → 55.5), the brake removes the gain: C − A = −6.0 [−12.0, −0.5], D − B = −7.7 [−12.5, −2.8]. D keeps none of the Date gain over ICL (−0.17 pp vs +7.17 for A).
3. **Demonstration selection (B − A): +7.0 pp Boolean [−7.0, +19.3], +3.2 pp Date [−2.2, +8.7].** Positive in 5 of 6 task-seeds but not separable from zero with three seeds, and not better than its controls: accuracy-only ranking G beats B on both tasks (B − G = −1.3, −2.0), and the existing dataset-aware refinement F beats B on Boolean (B − F = −3.3) and trails it on Date (+1.7). The head-weighting in the P2D score adds nothing measurable over round accuracy.
4. **Combined method (D − A): +10.7 pp Boolean [−1.5, +22.0], −4.5 pp Date [−10.5, +0.8].** The Boolean gain comes from freezing most of the cache, which C achieves without demonstration selection (C beats D, 85.0 vs 82.3). No positive interaction: (D − B) − (C − A) = −9.7 Boolean, −1.7 Date.
5. **Stress test (2 True / 8 False).** P2D-selected demos with full updates are the worst arm (B 72.67; one seed falls 85.0 → 61.0 as the True-prediction rate collapses). Restricted updates stay near ICL (C, D, E all ≈ 82), again regardless of which heads.

Boolean direction of the effect: full CT-KV on the original prompts loses accuracy on both gold-True (−15.1 pp) and gold-False (−11.7 pp) questions; restricted updates leave both within 1 pp of ICL (arm C). P2D-selected prefixes start more True-biased than random ones (True-prediction rate 65.8% vs 54.8% at step 0, test set is 53% True), which is why B and D start 5 pp lower at ICL (80.2 vs 85.2).

## What this means for the next step

The useful signal here is not P2D. It is that a 10%-of-heads update is a cheap regulariser whose value depends on whether CT-KV helps or hurts the task, and any 10% works. If the goal is to protect Boolean-type tasks, a smaller learning rate, fewer steps, or a random head mask should be compared directly; none of them needs the 37–40 minute proxy.

## Cost

| | Boolean | Date |
|---|---|---|
| Proxy training (20 full-batch steps, 8.03 B parameters), once per task | 2222 s | 2368 s |
| Head scoring, once per task | 15 s | 16 s |
| Demonstration probing (80 rounds), once per seed | 8.5 s | 20 s |
| CT-KV adaptation, 16 steps (A / D) | 2.6 / 2.6 s | 5.5 / 5.5 s |
| Evaluation of 200 questions | 2.9 s | 9.2 s |
| End-to-end one-off: A / D | 2.6 / 2248 s | 5.5 / 2410 s |
| Amortised per query at 200 prefix reuses: A / D | 0.03 / 11.3 s | 0.07 / 12.1 s |
| Peak GPU memory: proxy / CT-KV fit and evaluation | 21.9 / 15.5 GiB | 25.4 / 18.0 GiB |

The proxy also needs about 96 GB of scratch disk (FP32 delta and two Adam moments for every parameter). Masked adaptation is no faster than full adaptation: gradients for all heads are computed and then gated.

## Labels consumed

Standard CT-KV (A) uses 10 labels. P2D (B, D, E) uses 50: 40 candidates for proxy training and ranking, plus 10 probing queries. C uses 40 for the proxy and adapts on 10 of them. F uses 40. G uses 50. So A is compared against methods with 4–5× its label budget; F and G are the same-pool controls. IDs are in `data_manifest.json`.

## Design choices made for the pilot

Fixed before any test answer was seen.

- **Split of the 50-example support pool.** 10 probing queries drawn with seed 4705 from pool examples that are in no historical ten-shot prefix; the other 40 are candidates. Arm A uses the archived demo IDs and order.
- **Proxy.** Paper recipe on the 40 candidates: all 8.03 B parameters, 20 full-batch AdamW steps, peak LR 2e-5, weight decay 0.1 on matrices, 10% warm-up, cosine to 10%. Forward and backward in BF16; gradients, deltas and Adam moments kept in FP32 on disk.
- **Head score.** Signature `softmax(flatten(Wq · (Wkᵀ Wv)) / 0.1)` per query head, 1-D Wasserstein distance between base and proxy on the unit-spaced flattened index in float64. A native KV head's score is the sum over its four query heads; top 26 of 256 globally.
- **Demonstration score.** 80 rounds per seed (10 permutations × 8 blocks of 5 candidates, 3 rotating queries); score = mean of round accuracy × attention from query tokens to the demonstration over the selected query heads ÷ demonstration length. Each candidate appears 10 times, each query 24 times.
- **Random-head control.** Three masks (seeds 11, 23, 47) with the same per-layer counts as H; they overlap H in 11–16 of 26 heads because H is concentrated in layers 0–1, which have only 8 heads each. This overlap weakens the D − E contrast somewhat, but half of each random mask is still different.
- **G** (accuracy-only ranking, all heads) and the three-mask E are additions to the protocol's arms.
- **F** is the project's `refine.Selector` demonstration policy on the same 40 candidates followed by the same 16-step fit, not the 50-step ranking-loss refinement.

## Caveats

- **The proxy is a poor model, as the paper's recipe makes it.** At the paper's learning rate the loss overshoots (Boolean 0.70 → 2.93 → 4.95 within six steps) and the Boolean proxy ends at 0.689, which is chance for a binary answer. Date ends at 0.396 from 1.629. A three-step diagnostic at one tenth of the learning rate decreases monotonically (0.700 → 0.537 → 0.309), so the instability is the recipe, not the implementation (`proxy/diagnostics/`). The head ranking is therefore a ranking of where a large noisy update landed: 11–12 of 26 selected heads are in layers 0–1, and the two tasks share 12 of 26 heads.
- **Three seeds.** Intervals are a paired bootstrap over seeds × questions and are descriptive. Boolean full-update results vary by 19 pp across seeds.
- **Run-to-run noise.** BF16 fits are not bitwise reproducible: two runs of the reference fit differ by up to 0.0078 in cache values, the same as reference vs all-heads mask (`checks/full_mask_equivalence.json`). Arm A reproduces the archived full CT-KV counts to within 3 questions (Boolean 166/136/128 vs 163/136/128; Date 115/112/106 vs 116/113/106). Step-0 counts differ from the archived ICL rows by up to 3 questions because the archive scored ICL with one uncached forward pass and this pilot decodes from the prefilled cache.
- **Selective updating was not retuned.** Same learning rate and 16 steps as full updates, as the protocol requires; a restricted update with more steps might recover Date gains.
- **Checks that passed.** Text-level separation of candidates, queries and test; frozen heads bitwise unchanged in every masked fit; arms sharing a prefix have identical step-0 cache and predictions; base weights fingerprint unchanged after all runs.

## Transfer to NLP-LR (GPT-2 Large), protocol step 3

Selector settings frozen from the BBH pilot (10% of heads, same proxy recipe, signature, W1 metric, probing rule). 21 tasks (12 classification, 9 multiple choice), demo seeds 1000–1002, 16 shots, production CT-KV update (200 full-batch AdamW steps, 5% token dropout), 10,096 common test questions. Full tables: `transfer/REPORT_results.md`.

| step-200 accuracy, tasks equal weight | classification | multiple choice | all 21 |
|---|---|---|---|
| A: standard CT-KV | 62.90 | 45.05 | 55.25 |
| B: P2D demos, all heads | 62.57 | 44.99 | 55.04 |
| C: random demos, P2D heads | 61.33 | 42.89 | 53.42 |
| D: P2D demos, P2D heads | 61.78 | 42.74 | 53.62 |
| E: P2D demos, random heads (2 masks) | 61.52 | 42.56 | 53.40 |
| G: accuracy-only demos, all heads | 64.13 | 44.66 | 55.79 |
| R: archived refined demos + 50-step ranking loss, calibrated (round 2) | 61.58 | 45.20 | 54.56 |

The BBH conclusions carry over.

- **Combined method (D − A): −1.63 pp [−3.58, +0.53] overall; −2.32 [−3.79, −0.83] on multiple choice.** D beats A on 9 of 21 tasks.
- **Head identity (D − E): +0.22 pp [+0.01, +0.51].** Consistent in sign but a fifth of a point, against a −1.4 to −1.8 pp cost of restricting updates at all (D − B −1.42 [−2.35, −0.41]; C − A −1.83 [−3.17, −0.41]). CT-KV helps on NLP-LR, so the brake costs accuracy, as on Date.
- **Demonstration selection (B − A): −0.22 pp [−2.27, +1.89].** No gain. Accuracy-only ranking G is at least as good (B − G −0.75; on classification −1.56 [−3.48, −0.08]). Per-task effects are large in both directions (climate_fever +10.5, ethos-national_origin −8.0, financial_phrasebank −7.0).
- **Against the existing refined method R:** D − R = −0.94 pp [−2.82, +1.07] overall and −2.46 [−3.78, −1.22] on multiple choice. R is taken from the round-2 archive on the same seeds and questions; its demonstrations were chosen from the whole pool, so it is a practical comparator, not a matched arm.
- **The head ranking is nearly task-independent.** Two tasks' masks share 54 of 72 heads on average (chance 7); 54% of selected heads are in layers 0–2. Here the proxies train well (median loss 10.35 → 0.02, no overshoot), so this is not an artefact of a broken proxy: the weight-shift score mainly marks early-layer heads, whatever the task.
- **Cost on GPT-2 Large is small:** proxy 6.7 s per task, probing 7.4 s per seed, adaptation 5–8 s. Cost is not the objection here; the lack of benefit is.

Transfer design notes: 10 probing queries per task drawn (seed 4705) from pool examples outside the archived arm-A prefixes of the three seeds; 59–70 candidates remain; about 136 probing rounds per seed. Arm A reuses the archived Stage-1 arm-A demonstrations and reproduces the archived round-2 standard run to −0.07 pp on average. E uses two random masks, which overlap H in 30 of 72 heads on average because H fills most of layers 0–1. No stress test or arm F on NLP-LR. P2D selection applies no label quota, as in the paper; on some classification tasks it picks fewer classes than a random draw (financial_phrasebank 2 of 3).

## Overall

On two models and 23 tasks, P2D's head set never separates from random heads by more than a few tenths of a point, P2D's demonstration ranking never beats ranking by probe accuracy alone, and the combined method is below standard CT-KV wherever CT-KV already helps. The one large gain (Boolean) is reproduced by freezing a random 90% of heads.

## Files

`p2d_proxy.py` (stage 1), `p2d_run.py` (stages 2–3), `p2d_analyze.py`, `p2d_lib.py`; `proxy/<task>/heads.json` (config, loss curve, fingerprints, all head scores, mask); `probe/<task>/s<seed>.json` (rounds and rankings); `runs/<variant>/<task>/s<seed>/` (per-arm fits with answers at steps 0/4/8/16, masks, prefixes); `predictions.jsonl.gz`, `per_seed.csv`, `contrasts.csv`; `data_manifest.json`; `kit/` (pinned evaluation code and data from 6c630fe); `logs/`; `transfer/` (NLP-LR runner `p2d_nlplr.py`, analysis, per-task proxies, probes, runs, predictions).
