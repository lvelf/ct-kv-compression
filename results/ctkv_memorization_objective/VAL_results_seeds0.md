# Validate-after-tuning selection: generated results (seeds [0])

Configurations complete for these seeds: 27 / 27. Test accuracy in %, differences in points; seeds averaged within task, tasks weighted equally; intervals from 10,000 paired bootstrap draws over seeds and question IDs within task (with one seed, over question IDs only).

## all 27 (27 of 27 configurations)

| policy | test accuracy |
|---|---|
| ICL (A, step 0) | 49.35 |
| original CT-KV (A, step 16) | 55.09 |
| head-selected prompt (H, step 16) | 56.95 |
| random set (mean of 6, step 16) | 55.91 |
| VALIDATE: best of 6 sets x {0,16} by validation accuracy (primary) | 57.61 |
| secondary: lowest validation NLL | 57.93 |
| secondary: best set at step 16 only | 57.66 |
| secondary: A with train-or-not switch | 55.89 |
| secondary: H with train-or-not switch | 56.99 |
| secondary: best of A, U, G, H x {0,16} | 57.29 |
| test oracle (upper bound) | 61.24 |

| contrast | difference [95% CI] | tasks won / tied / lost |
|---|---|---|
| VALIDATE − original CT-KV | +2.52 [+1.22, +3.84] | 14 / 4 / 9 |
| VALIDATE − head-selected prompt | +0.65 [-0.61, +1.90] | 9 / 5 / 13 |
| VALIDATE − random set | +1.70 [+0.78, +2.64] | 15 / 0 / 12 |
| VALIDATE − ICL | +8.26 [+7.02, +9.49] | 18 / 3 / 6 |
| head-selected prompt (H, step 16) − original CT-KV | +1.86 [+0.51, +3.18] | 18 / 2 / 7 |
| secondary − original CT-KV | +2.84 [+1.51, +4.16] | 16 / 4 / 7 |
| secondary − head-selected prompt | +0.98 [-0.05, +2.01] | 9 / 10 / 8 |
| secondary − original CT-KV | +2.57 [+1.29, +3.85] | 14 / 6 / 7 |
| secondary − head-selected prompt | +0.71 [-0.46, +1.88] | 10 / 5 / 12 |
| secondary − original CT-KV | +0.80 [-0.11, +1.75] | 9 / 15 / 3 |

## 17 not in the pilot panel (17 of 17 configurations)

| policy | test accuracy |
|---|---|
| ICL (A, step 0) | 46.31 |
| original CT-KV (A, step 16) | 47.51 |
| head-selected prompt (H, step 16) | 47.80 |
| random set (mean of 6, step 16) | 47.43 |
| VALIDATE: best of 6 sets x {0,16} by validation accuracy (primary) | 48.36 |
| secondary: lowest validation NLL | 48.74 |
| secondary: best set at step 16 only | 48.59 |
| secondary: A with train-or-not switch | 47.31 |
| secondary: H with train-or-not switch | 48.15 |
| secondary: best of A, U, G, H x {0,16} | 48.07 |
| test oracle (upper bound) | 51.99 |

| contrast | difference [95% CI] | tasks won / tied / lost |
|---|---|---|
| VALIDATE − original CT-KV | +0.85 [-0.87, +2.56] | 8 / 2 / 7 |
| VALIDATE − head-selected prompt | +0.56 [-1.04, +2.17] | 4 / 3 / 10 |
| VALIDATE − random set | +0.93 [-0.25, +2.14] | 8 / 0 / 9 |
| VALIDATE − ICL | +2.05 [+0.57, +3.53] | 11 / 2 / 4 |
| head-selected prompt (H, step 16) − original CT-KV | +0.29 [-1.40, +2.03] | 11 / 2 / 4 |
| secondary − original CT-KV | +1.23 [-0.45, +2.92] | 9 / 3 / 5 |
| secondary − head-selected prompt | +0.94 [-0.22, +2.11] | 4 / 8 / 5 |
| secondary − original CT-KV | +1.08 [-0.58, +2.76] | 8 / 4 / 5 |
| secondary − head-selected prompt | +0.79 [-0.65, +2.21] | 5 / 3 / 9 |
| secondary − original CT-KV | -0.20 [-1.35, +0.97] | 5 / 9 / 3 |

## 25 excluding Boolean and Date (25 of 25 configurations)

| policy | test accuracy |
|---|---|
| ICL (A, step 0) | 47.92 |
| original CT-KV (A, step 16) | 53.88 |
| head-selected prompt (H, step 16) | 56.37 |
| random set (mean of 6, step 16) | 55.10 |
| VALIDATE: best of 6 sets x {0,16} by validation accuracy (primary) | 56.94 |
| secondary: lowest validation NLL | 57.03 |
| secondary: best set at step 16 only | 56.75 |
| secondary: A with train-or-not switch | 54.98 |
| secondary: H with train-or-not switch | 56.31 |
| secondary: best of A, U, G, H x {0,16} | 56.57 |
| test oracle (upper bound) | 60.36 |

| contrast | difference [95% CI] | tasks won / tied / lost |
|---|---|---|
| VALIDATE − original CT-KV | +3.06 [+1.72, +4.43] | 13 / 4 / 8 |
| VALIDATE − head-selected prompt | +0.56 [-0.75, +1.87] | 8 / 5 / 12 |
| VALIDATE − random set | +1.83 [+0.88, +2.82] | 14 / 0 / 11 |
| VALIDATE − ICL | +9.02 [+7.70, +10.34] | 18 / 2 / 5 |
| head-selected prompt (H, step 16) − original CT-KV | +2.49 [+1.14, +3.86] | 18 / 2 / 5 |
| secondary − original CT-KV | +3.15 [+1.80, +4.50] | 15 / 4 / 6 |
| secondary − head-selected prompt | +0.66 [-0.41, +1.75] | 7 / 10 / 8 |
| secondary − original CT-KV | +2.88 [+1.55, +4.20] | 13 / 6 / 6 |
| secondary − head-selected prompt | +0.38 [-0.84, +1.61] | 8 / 5 / 12 |
| secondary − original CT-KV | +1.10 [+0.18, +2.07] | 8 / 15 / 2 |

## Selection behaviour

Picks over 27 task/seed units: U at step 16 5, X1 at step 0 4, X1 at step 16 4, A at step 16 3, X0 at step 0 2, A at step 0 2, H at step 16 2, X0 at step 16 2, G at step 16 2, H at step 0 1. Untuned cache chosen in 9 units (33%).
Validation and test agree on the direction of the tuning effect in 59% of 155 prompts. Rank correlation between validation and test accuracy across the 6 tuned sets of a unit: mean 0.23.

## Per configuration (seed mean, test accuracy)

| configuration | ICL | original CT-KV | H | random set | VALIDATE | oracle | VALIDATE − original |
|---|---|---|---|---|---|---|---|
| boolean_expressions † | 86.5 | 82.5 | 80.0 | 80.0 | 84.0 | 86.5 | +1.5 |
| causal_judgement | 57.0 | 60.0 | 60.7 | 58.1 | 57.8 | 64.4 | -2.2 |
| date_understanding | 48.0 | 58.0 | 48.5 | 51.9 | 48.0 | 58.0 | -10.0 |
| disambiguation_qa | 66.5 | 76.5 | 78.5 | 70.5 | 78.5 | 78.5 | +2.0 |
| dyck_languages † | 26.0 | 63.5 | 61.5 | 54.4 | 61.5 | 63.5 | -2.0 |
| formal_fallacies † | 58.0 | 54.0 | 57.5 | 55.6 | 54.0 | 61.5 | +0.0 |
| geometric_shapes | 42.5 | 45.0 | 52.0 | 48.3 | 50.0 | 52.0 | +5.0 |
| hyperbaton † | 64.0 | 61.0 | 77.0 | 75.0 | 78.0 | 86.0 | +17.0 |
| logical_deduction_five_objects | 40.0 | 38.5 | 33.5 | 41.4 | 37.5 | 45.0 | -1.0 |
| logical_deduction_seven_objects | 44.5 | 42.5 | 48.5 | 46.7 | 48.5 | 49.0 | +6.0 |
| logical_deduction_three_objects | 64.5 | 63.5 | 61.0 | 63.4 | 69.5 | 69.5 | +6.0 |
| movie_recommendation † | 59.5 | 85.0 | 94.0 | 89.4 | 95.0 | 95.5 | +10.0 |
| multistep_arithmetic_two | 0.5 | 1.5 | 2.0 | 2.1 | 1.5 | 2.5 | +0.0 |
| navigate | 61.0 | 61.0 | 48.5 | 55.3 | 64.5 | 64.5 | +3.5 |
| object_counting † | 48.0 | 43.5 | 51.0 | 54.6 | 62.5 | 62.5 | +19.0 |
| penguins_in_a_table | 50.0 | 47.9 | 51.0 | 48.4 | 51.0 | 52.1 | +3.1 |
| reasoning_about_colored_objects | 56.0 | 59.0 | 59.5 | 57.8 | 55.5 | 63.0 | -3.5 |
| ruin_names † | 60.5 | 85.5 | 83.0 | 81.3 | 75.0 | 87.0 | -10.5 |
| salient_translation_error_detection † | 54.5 | 41.0 | 48.5 | 46.4 | 54.5 | 54.5 | +13.5 |
| snarks † | 58.6 | 68.8 | 72.7 | 69.0 | 68.8 | 72.7 | +0.0 |
| sports_understanding | 75.8 | 76.8 | 83.3 | 79.0 | 82.3 | 83.3 | +5.6 |
| temporal_sequences † | 29.5 | 95.0 | 100.0 | 97.4 | 100.0 | 100.0 | +5.0 |
| tracking_shuffled_objects_five_objects | 22.5 | 19.5 | 22.0 | 22.1 | 25.5 | 25.5 | +6.0 |
| tracking_shuffled_objects_seven_objects | 14.0 | 15.0 | 15.0 | 14.5 | 12.5 | 19.0 | -2.5 |
| tracking_shuffled_objects_three_objects | 34.0 | 34.0 | 36.0 | 36.7 | 34.0 | 41.5 | +0.0 |
| web_of_lies | 50.5 | 54.0 | 54.0 | 52.6 | 51.0 | 54.5 | -3.0 |
| word_sorting | 60.0 | 55.0 | 58.5 | 57.4 | 54.5 | 61.5 | -0.5 |

† in the 10-configuration pilot panel.
