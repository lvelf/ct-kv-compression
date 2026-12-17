<!-- Learned-at timestamp: 2026-11-30 10:04:31 EST (pre-stamp sha256 8c5781a7f288c944a03d7dcc914361c2aac2b9b92fb410f7e1b04c4f52125bba) -->
# Calibrating CT-KV updates separately for each head's keys and values

**Question.** After CT-KV learns a prefix from ten demonstrations, can we improve held-out accuracy by retaining different fractions of the key and value updates for each head? The primary comparison is against learning just two fractions, one for all keys and one for all values.

**Motivation.** On the same random Boolean prompts, ICL scored 85.17%, full CT-KV scored 71.67%, and updating 10% of heads scored 85.00%. On Date, the corresponding scores were 48.33%, 55.50% and 49.50%. We want to preserve the useful Date update while reducing harmful Boolean updates. The completed P2D run supplies the data splits and dense training code. This experiment uses a fixed prefix and learns update strengths directly from calibration questions. [Matched results](../../results/ctkv_p2d_pilot/REPORT_results.md)

## 1. Generate one trajectory per prompt

- Start with BBH Boolean Expressions and Date Understanding, Llama 3 8B Instruct, seeds 0, 1 and 2. Use `historical_demo_ids` in their stored order, the ten disjoint `queries` as labeled calibration examples, and the 200 `test_ids` for evaluation. Check IDs and normalized question texts for overlap. Use the same calibration IDs for all arms of a task. This is a 10-demo **plus 10-calibration-label** method. Plain ICL and plain CT-KV use only the ten demo labels. [Manifest](../../results/ctkv_p2d_pilot/data_manifest.json)
- Reuse arm A's joint K+V fit, optimizer seed 0, frozen model, dense prefix and 16-step schedule. Save detached copies of the native prefix tensors at steps 0 and 16. Cache fingerprints and prediction logs identify a run but cannot reconstruct the tensors. Reuse verified tensor snapshots if available; otherwise rerun the dense fit once per prompt. All arms below share these endpoints. Each original task needs three fits.
- In the existing runner, `fit_masked(..., mask=None)` implements the dense trajectory. Use a snapshot callback and keep evaluation separate from fitting. Preserve the prefix's original RoPE length, the decoding settings and the answer parser. [Reference runner pinned to the completed experiment](https://github.com/lvelf/ct-kv-compression/blob/854e47d02e7adc22532cd1d658923e927f93cbd8/experiments/ctkv_p2d_pilot/p2d_run.py)

## 2. Define the cache that will answer a new question

For every layer and **native KV head** h, form the differences between the two saved endpoints. Each coefficient is shared over all prefix positions and head dimensions. Different test questions use the same calibrated cache for that prompt.

```text
K[h] = K0[h] + alpha[h] * (K16[h] - K0[h])
V[h] = V0[h] + beta[h]  * (V16[h] - V0[h])
```

Keep coefficients between 0 and 1. Zero restores the original entry and one accepts its full update. Compute differences and interpolation in float32, then cast for the model forward. Keep model weights and both snapshots frozen. This evaluates how much of an already learned joint update to retain. Setting all value coefficients to zero here is a different trajectory from training K-only for 16 steps.

## 3. Fit and compare the coefficients

Fit **separately for each task and demo seed**. Use mean gold-answer negative log-likelihood, first averaged over the answer tokens of each calibration question and then over its ten questions. The calibration questions never enter the demonstration prefix. Use the same loss, examples, and scoring precision across calibrated arms. The numerical choices below are fixed pilot defaults.

| Arm | Coefficients | What it tests |
|---|---|---|
| ICL / full CT-KV | All 0 / all 1 | Both endpoints of the shared trajectory |
| Global | One shared value from {0, 0.25, 0.5, 0.75, 1} | Whether shrinking the whole update suffices |
| Shared K/V | One key value and one value-cache value from the same grid, 25 pairs | Whether keys and values need different strengths |
| Per-head K/V | Start each head at the shared K/V optimum, then fit separate key and value coefficients with shrinkage | Whether individual heads add predictive value |
| Layer means | Replace fitted coefficients with their within-layer means, separately for K and V | Whether layer-level allocation explains the result |
| Shuffled within layer | Randomly reassign the fitted (alpha, beta) pairs to heads within each layer | Whether assigning the right strength to the right head matters |

**Shared arms.** Select the lowest calibration loss. Break numerical ties within 1e-6 by the smallest squared distance to the original ICL coefficients, then by ascending key and value coefficient. Include the diagonal grid points in the two-coefficient arm. Cache repeated grid evaluations.

**Per-head arm.** Let `a,b` be the selected shared pair. Minimize the calibration loss plus `mean((alpha-a)^2, (beta-b)^2)`, with the mean taken over all head/type entries and penalty weight 1. Use float32 coefficients, 20 projected Adam steps, learning rate 0.05 and zero weight decay. After each step, project each coefficient to the intersection of [0,1] and the interval within 0.25 of its shared starting value. Keep the iterate with the lowest penalized calibration objective, including initialization. Use deterministic full-batch gradients, with microbatch accumulation if needed. Build a fresh differentiable prefix for each forward and backpropagate only into the coefficients. Use the differentiable answer-loss path outside the runner's inference-mode evaluation callback.

**Controls.** Compute the layer-mean and shuffled controls from the final fitted gates without refitting. For shuffling, keep K and V paired, draw an independent permutation per layer, and use fixed mask seeds 11, 23 and 47. Report the mean accuracy of the three permutations, plus each permutation's result. Keep predictions separate. Log the effective K and V update norms for every arm, since a permutation can change them.

## 4. Queue, checks and decision

1. **Smoke test.** Run original Boolean, seed 0. Check that all-zero and all-one interpolations reproduce the saved endpoints and decoded answers with the same backend. Check a gate gradient against a directional finite difference with a perturbation large enough to exceed forward-dtype rounding. Confirm snapshot immutability, and that a within-layer shuffle preserves each layer's multiset of coefficient pairs. Check that the best shared-pair calibration loss is at least as good as the best global grid value, up to numerical tolerance.
2. **Paired pilot.** Run both original tasks and all three seeds, six dense trajectories in total. Freeze coefficients and permutations before scoring test answers. Then repeat the fixed procedure on the archived Boolean 2-True/8-False prompts as a secondary stress test, checking calibration disjointness for these prefixes too. Keep original and stress results separate.
3. **Read out the mechanism.** Report accuracy, change from each prompt's ICL and full CT-KV, and per-head minus shared K/V, layer means and shuffled controls in percentage points. Show each seed. For descriptive 95% intervals resample demo seeds and question IDs in pairs across arms, reusing the question draws across seeds of the same task. On Boolean report True-prediction rate and accuracy for each gold label. On Date report how much of the full CT-KV gain survives. Report calibration and test NLL separately.
4. **Decide what merits confirmation.** A promising pilot improves on both shared K/V and the shuffle, while keeping Date within 1 point of full CT-KV on average. Report each task's contrasts even if they disagree. If layer means match per-head results, layer-level scaling may suffice. If the optimized and shuffled gates are virtually constant, record that the estimator did not distinguish heads. Treat a lower calibration loss alone as insufficient. The three historical seeds and previously inspected test questions make this a pilot.
5. **Transfer if warranted.** Lock the rule before evaluating additional prompts and NLP-LR classification and multiple-choice tasks. Use the native shots, dense trajectory length and held-out scorer for each benchmark, with separate calibration questions. Report results against both the two-coefficient control and the project's established policy. A new demonstration seed tests prompt robustness; a fresh task or reserved question split provides stronger confirmation.

Write the manifest, model/code revisions, snapshot hashes, fitted coefficients, objective histories, shuffle seeds, per-question predictions and paired tables under `results/ctkv_per_head_kv_delta_calibration/`. Report dense-fit time, calibration time, scoring time and peak device memory separately. One shared dense fit makes the comparisons inexpensive to repeat; it still counts toward deployment cost.
