<!-- Learned-at timestamp: 2026-11-30 03:38:05 EST (pre-stamp sha256 28e62b424f21d7163d2a2fd567cd3959c166dcfa4426c6b2990a865a8b377e6f; the P2D version at origin/main a92623b, replacing the older version 3c636991… learned at 03:15:25) -->
# Applying P2D to CT-KV

**Research question.** Can the same task-sensitive attention heads identify useful demonstrations and identify which parts of their prefix cache to update? The primary outcome is held-out accuracy against ordinary CT-KV. Boolean Expressions tests whether this reduces label bias. Date Understanding tests whether selective updates preserve useful learning.

**Method.** Use P2D's proxy-weight changes to locate heads. Use attention from those heads and support-query accuracy to rank demonstrations. Start CT-KV from the original model, build a prefix from the selected demonstrations, and update only the selected native KV heads. Every head remains visible in attention. The proxy is used only to choose heads. This is an adaptation of P2D to cache tuning. The original paper updates model projection weights. [P2D §3.2, Appendix A.2 and Algorithm 1](https://arxiv.org/html/2605.21558v1)

## BBH pilot setup

- Use Llama 3 8B Instruct, ten demonstrations, the existing answer parser, and the same 200 evaluation IDs per task. Start with Boolean Expressions and Date Understanding, demonstration seeds 0, 1 and 2, and a common optimizer seed. Pin model, code and split revisions. [BBH run and historical references](https://github.com/lvelf/ct-kv-compression/blob/6c630fe56763f7ba449ab3300878a6ee1b616e88/results/bbh_llama3_8b/tuning_mechanisms_2026-11-28/README.md)
- For a 50-example labeled support pool, reserve ten IDs as fixed scoring queries and use the other 40 as both proxy-training examples and demonstration candidates. Keep all historical ten-shot demonstration IDs for the three seeds on the candidate side if feasible. Choose the ten query IDs from the remainder with seed 4705. If archived IDs prevent that split, sample the control demonstrations anew from the common candidates and mark the historical comparison separately. Ensure the test IDs and duplicate question texts occur in neither partition.
- All methods have access to the same support pool. Record unique labels actually consumed by each method. Full P2D uses up to 50 labeled examples to construct a ten-shot prefix. Standard CT-KV on ten random demonstrations uses ten labels for adaptation. Report both budgets and use the same-pool refinement control below. The paper's proxy uses 100 examples. The 40-example proxy, ten-shot output, GQA aggregation and probing schedule below are pilot choices.

## 1. Locate heads with the P2D proxy

1. For each task, start a disposable copy of the base model. Train it with supervised answer-token cross-entropy on the 40 candidates for 20 full-batch AdamW updates, accumulating microbatches as needed. Use peak LR `2e-5`, betas `(0.9, 0.999)`, weight decay `0.1`, two warm-up steps and cosine decay to 10% of peak. Pin the seed, log dtype and trainable parameter count, and preserve sufficient weight precision to resolve small updates. Use sharding or CPU optimizer offload if needed. An adapter-only proxy changes the selector and would be a separate experiment. Reuse a proxy across seeds only when its inputs and configuration are identical.
2. For each layer and query head, extract the base and proxy projection slices in `[model_dim, head_dim]` orientation. With GQA, pair each Q slice with its actual shared K and V slices. In each model compute `M = Wq @ (Wk.T @ Wv)`, flatten in the same row-major order, then apply a single softmax at temperature 0.1. Reassociate the product as shown to avoid constructing a model-dimension-square matrix. Compute the signature in at least float32.
3. Score each query head by the Wasserstein-1 distance between the two signatures. For a reproducible discretization of Eq. 6, use fixed unit-spaced flattened coordinates as the support and softmax entries as the masses. Compute `sum(abs(cumsum(p_base - p_proxy)[:-1]))` in float64. Record this ground-distance convention. An untouched model copy must score zero. Verify a one-bin mass displacement on a tiny example.
4. Average query-head scores within each native KV group. Rank the resulting `(layer, kv_head)` entries globally, with ties broken by layer and head index. Select the nearest integer to 10% of all entries (26 of 256 on this Llama configuration). Save the scores and mask **H**. Use all query heads belonging to H for example scoring, and those same native KV groups for adaptation. This map stays fixed throughout the task.

## 2. Select demonstrations with those heads

Use the original model in evaluation mode. In each probing round, draw five candidates as demonstrations and three distinct questions from the reserved scoring set. Run each query independently against the same five-example prefix. The query input ends before the answer. Score its prediction with the existing parser. Gold query answers are used only to check correctness.

For each round, compute the fraction of its three queries answered correctly. For each of its five demonstrations, sum attention from query input tokens to that demonstration's prefix tokens across the query heads mapped to H, average over queries, and divide by the demonstration's token length. Exclude instruction, template separators outside the demonstration span, and padding from its span. Multiply this attention weight by the round accuracy. A candidate's final score is the mean product across rounds where it appears. This follows P2D Eqs. 8–10. [Demonstration scoring equations](https://arxiv.org/html/2605.21558v1#S3.SS2.SSS2)

Use ten seeded permutations of the 40 candidates. Group each permutation into blocks of five, giving 80 rounds and ten appearances per candidate. Rotate query IDs and prompt positions reproducibly. Select the ten highest-scoring candidates, breaking ties by stable ID. Save per-round IDs, spans, accuracy, weights and candidate scores. Use the same predefined ordering policy for random and selected prefixes so a change of order cannot explain the comparison. Record selected label counts. On the secondary Boolean 2-True/8-False stress test, enforce that quota in both selection arms and rank candidates within label.

## 3. Update the selected demonstration cache

Reload or reuse a verified untouched base model, freeze all model weights, and prefill each ordered prefix once. Use the existing 16-step full-cache BBH CT-KV path, joint K+V answer loss, leave-one-demonstration-out masking, dropout, learning rate and cosine schedule. Apply H along the native head axis of both K and V before gradient clipping. Frozen entries retain their initial values. Reset cache, optimizer, scheduler and RNG between arms. Validate bitwise equality on frozen entries, identical step-zero logits for arms sharing a prefix, and agreement with the existing implementation when the update mask covers all heads. The archived `answer_attention` selector averages heads and chooses token positions. Implement the P2D scores at head and demonstration granularity. [Reference CT-KV implementation](https://github.com/lvelf/ct-kv-compression/blob/6c630fe56763f7ba449ab3300878a6ee1b616e88/results/bbh_llama3_8b/tuning_mechanisms_2026-11-28/source/bbh_eval/ctkv.py)

## 4. Queue and comparisons

| Arm | Ten demonstrations | KV heads updated | Comparison |
|---|---|---|---|
| A | Random | All | Standard CT-KV |
| B | P2D-selected using H | All | B − A measures demonstration selection |
| C | Same random prefix as A | H | C − A measures selective updating on original demos |
| D | Same selected prefix as B | H | D − A measures the combined method |
| E | Same selected prefix as B | Random heads | D − E tests the identity of the update heads at equal capacity |
| F | Existing dataset-aware refinement | All | B − F compares two refinements on the same support pool and training objective |

For E, draw random masks with the same number of heads **in each layer** as H, using seeds 11, 23 and 47. Allow chance overlap and record it. Average masks within each demonstration seed. Record zero-step ICL for every distinct prefix. A secondary cheap control reuses the exact same probing rounds and ranks demos by mean round accuracy alone (attention weight set to one). Fit its top ten with full CT-KV to isolate what the head-weighted scoring adds.

1. **Smoke test.** Run Boolean seed 0 through proxy, ranking, A and D. Check support/test separation, group mapping, nondegenerate scores, candidate exposures, masks, and full-mask equivalence before submitting the remaining fits.
2. **Paired pilot.** Complete both tasks and three seeds, then the Boolean fixed-label-ratio comparison. Keep step 16 as the primary endpoint. Record answers at steps 0, 4, 8 and 16 for diagnostics. Choose no configuration using test answers. Compare against the project's established refined CT-KV policy separately if its objective or schedule differs.
3. **Transfer.** Freeze the selector settings before confirmation. Apply them to reserved NLP-LR classification and multiple-choice tasks with their native train/support budgets, base model, prompt format and scorer. For GPT-2's fused QKV projection, split Q/K/V and account for its storage orientation. Each attention head owns its K/V. Run A–E with a common downstream update rule; also report the existing refined 50-step ranking-loss method as a practical comparator. With a smaller pool, reserve disjoint candidate and scoring sets and report their sizes. If too few candidates remain to choose among ten, use the task's native shot count and state whether a meaningful selection comparison is possible. [NLP-LR reference experiments](https://github.com/lvelf/ct-kv-compression/tree/main/results/ctkv_stage3_round1)

## 5. What to report

Publish per-question predictions and per-seed accuracy for each arm. Show D − A, B − A, C − A, D − E, and the interaction `(D − B) − (C − A)` in percentage points. Show each arm's change from its own ICL. Use paired bootstrap resampling of shared question IDs and demo seeds, and show individual seeds given the small pilot. On Boolean also report True prediction rate, accuracy by true label, and the shifts from each prefix's ICL. On Date report whether D retains the full-update gain over ICL. Keep these two tasks visible separately.

Time proxy training, head scoring, demonstration probing, CT-KV adaptation and evaluation separately. Report peak GPU memory, one-off end-to-end adaptation cost, and amortized cost at the actual number of prefix reuses. Save the data manifest, configurations, proxy fingerprint, masks, rankings and paired results. Report new runs under `results/ctkv_p2d_pilot/`.

Treat the mechanism as supported only insofar as the paired contrasts support it. B improving without D beating B points to demonstration selection. D beating E supports the identity of the heads. A positive interaction suggests that choosing examples and updates together adds value. Confirm any apparent gain on fresh seeds or tasks before making a generalization claim.
