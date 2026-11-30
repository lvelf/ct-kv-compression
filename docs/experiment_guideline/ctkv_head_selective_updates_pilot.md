# Stage 3 pilot: Which KV heads should CT-KV update?

**Hypothesis.** A demonstration can push the cache toward a label that happens to be common in the prompt. Updating only the KV heads whose proposed changes also lower loss on separate examples may reduce that bias and preserve the benefit of adaptation on tasks that need it.

**Primary test.** At the same step count and the same number of trainable heads, does selecting heads by estimated calibration-loss improvement beat selecting them at random? The practical comparison is full CT-KV with early stopping. Keep every head and token visible during training and prediction. Freeze model weights throughout.

## 1. Reuse the BBH experiment

Use the Llama 3 8B Instruct model, tokenizer, answer parser, ordered demonstrations and held-out question IDs from the [November 28 BBH report](https://github.com/lvelf/ct-kv-compression/blob/6c630fe56763f7ba449ab3300878a6ee1b616e88/results/bbh_llama3_8b/tuning_mechanisms_2026-11-28/README.md). Start from its [training implementation](https://github.com/lvelf/ct-kv-compression/blob/6c630fe56763f7ba449ab3300878a6ee1b616e88/results/bbh_llama3_8b/tuning_mechanisms_2026-11-28/source/bbh_eval/ctkv.py). Fix Stage 1 within each comparison and use dense attention with the full prefix. Use the original joint K+V answer-token training loss, token dropout, clipping, learning rate and 16-step cosine schedule.

| Pilot condition | Historical reference | What it tests |
|---|---|---|
| Boolean Expressions, original 10-shot prompts | ICL 85.83%, joint CT-KV 71.00%, K-only 86.00% | Can the method avoid damaging a strong starting prompt? |
| Boolean Expressions, 2 True and 8 False | Joint CT-KV lost 6.42 points versus ICL, averaged over the published seeds | Does it reduce drift toward False while recovering accuracy on True questions? |
| Date Understanding, original 10-shot prompts | ICL 48.50%, joint CT-KV 55.50%, V-only 55.50% | Does it preserve useful adaptation? |

Use demonstration seeds 0, 1 and 2 and one matched optimizer seed per condition. Use the same 200 test questions per task across arms. These BBH questions have appeared in prior reports, so treat this as a pilot. Use the logged historical values as references and compute every new difference from matched runs.

## 2. Score heads before fitting the cache

1. Reserve the ten non-test validation questions from the original run. With a fixed seed of 4705, shuffle their stable IDs and assign five to head selection and five to early stopping. Keep the split fixed across arms and save the IDs and label counts. Check that neither set appears in the ten prefix demonstrations, the adaptation loss or the test set. If the original validation IDs are unavailable, reserve ten disjoint support examples and record the substitution. Every arm gets the same labeled-data budget.
2. Build the original cache `C0` once. On a disposable copy, compute the **actual first Adam update** on all ten demonstrations using the reference training path, including clipping. For each layer and native KV head, record the proposed change in its key and value tensors. Call these changes `delta_K[h]` and `delta_V[h]`. Measure the change after applying the update in the training dtype.
3. At the same initial cache, backpropagate mean answer-token NLL on the five selection questions with the full prefix visible. Accumulate gradients over all answer tokens. Reuse the differentiable answer-loss helper. The archived `validation_nll` is inference-only. Compute the following score in float32 for every native KV head, summing over prefix positions and head dimensions.

   ```text
   score[h] = -sum(grad_cal_K[h] * delta_K[h]) - sum(grad_cal_V[h] * delta_V[h])
   ```

   A positive score predicts that the proposed change will lower calibration loss to first order. One calibration gradient calculation scores all heads. This predicts the effect of the first step. Whether it helps after 16 steps is the experimental question.
4. In each layer, take the top 25% by score (two of eight native KV heads for Llama 3 8B). Break ties by head index. Keep the budget fixed even if some scores are negative, and log their count. Keep this mask fixed for the run. Reset the cache, optimizer, scheduler and RNG to the common starting state. During adaptation, mask the gradients of frozen heads **before** clipping. Verify their KV tensors remain bitwise equal to initialization. All heads participate in every forward pass.

## 3. Run these comparisons

| Arm | Update rule | Endpoint |
|---|---|---|
| ICL | No cache update | Step 0 of the same prefix |
| Full CT-KV | Update K and V in every head | Step 16 |
| Random heads | Update K and V in 25% of heads in each layer. Use mask seeds 11, 23 and 47 | Step 16, average masks within each demo seed |
| Selected heads | Update K and V in the 25% selected above | Step 16 |
| Full CT-KV with early stopping | Check the separate stopping-set NLL at steps 0, 2, 4, 8 and 16 on the same schedule. Stop at the first check with no improvement and restore the best checkpoint, including step 0 | Checkpoint chosen without test labels |

**Queue order.** Smoke-test original Boolean, seed 0, with the full, selected and one random arm. Check identical zero-step logits, a 100%-head mask matching the original full update within model precision, frozen-head invariance, and split disjointness. Then complete all three conditions and seeds. The fixed-step design needs 45 fits including three random masks. ICL comes from step 0. Early stopping can reuse full-run checkpoints for accuracy. Measure real early exits separately if reporting time savings.

## 4. Read the results

- Report per-task accuracy and paired percentage-point differences for selected minus random, selected minus full, and selected minus early-stopped full. Show every demo seed. Average the three random masks before comparing methods. For intervals, resample demo seeds and shared question IDs in pairs across arms. With three demo seeds, treat intervals as descriptive.
- At steps 0, 2, 4, 8 and 16, record training NLL and stopping-set NLL. On Boolean, report the change from ICL in the fraction predicted True, accuracy by gold label, and overall accuracy. On Date, report gain over matched ICL. These checks distinguish reduced label bias from simply suppressing all adaptation.
- Save split IDs, scores, masks, checkpoint choice and per-question predictions. Time head selection, fitting and early-stop checks separately. Count selection in end-to-end adaptation time and record peak allocated GPU memory. A dense masked implementation can still allocate full gradients.
- **Decision.** Advance if selection beats random on the Boolean stress condition, reduces the shift toward False while recovering accuracy, and keeps Date within 1 percentage point of full CT-KV on average. The 1-point margin is a pilot decision threshold. If random matches selected, the evidence supports restricting update capacity at most. If early-stopped full matches selected at lower cost, prefer early stopping for deployment. If results warrant confirmation, lock the scoring rule and the 25% budget, then test on fresh seeds and NLP-LR tasks reserved in advance, including both classification and multiple choice. Keep the Stage 1 refinement and Stage 3 objective identical across arms within each task.

**Related work.** DiffKV observes per-head differences in token importance during inference. P2D uses task-sensitive heads for data selection and model-weight fine-tuning. This pilot tests selection for updates to cached demonstration keys and values. [DiffKV](https://ipads.sjtu.edu.cn/zh/publications/sosp25-zhang.pdf) · [P2D, ICML 2026](https://proceedings.mlr.press/v306/chen26gi.html)
