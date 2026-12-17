## Results (demonstration seeds [0, 1]; O is one run, it does not depend on the demonstration seed)

Accuracy in percent on the fixed test IDs. Direct columns are BBH-27 arm A under the lenient parser (`antecedent`); the strict exact-match numbers used in earlier reports are in brackets.

| group | tasks | ICL direct | CT-KV direct | S: self-written CoT, same demos | O: official 3-shot CoT |
|---|---|---|---|---|---|
| all | 27 | 49.13 (49.13) | 55.80 (55.80) | **56.51** | **69.09** |
| CT-KV below 60 | 15 | 39.16 (39.16) | 41.71 (41.71) | **48.84** | **62.38** |
| CT-KV 60 or above | 12 | 61.59 (61.59) | 73.41 (73.41) | **66.09** | **77.49** |

### Paired contrasts (macro mean over tasks; 95% bootstrap over seeds and question IDs; tasks up / down)

| contrast | all 27 | CT-KV below 60 | CT-KV 60 or above |
|---|---|---|---|
| S − ICL | **+7.38** [+4.86, +9.86] (19 up / 8 down) | **+9.68** [+6.71, +12.61] (12 up / 3 down) | **+4.50** [+1.76, +7.24] (7 up / 5 down) |
| S − CTKV | **+0.71** [-0.80, +2.21] (16 up / 11 down) | **+7.14** [+5.11, +9.16] (12 up / 3 down) | **-7.32** [-9.47, -5.29] (4 up / 8 down) |
| S − best_direct | **-0.47** [-2.37, +1.32] (16 up / 11 down) | **+5.82** [+2.99, +8.57] (12 up / 3 down) | **-8.32** [-10.26, -6.45] (4 up / 8 down) |
| O − ICL | **+19.96** [+18.51, +21.45] (23 up / 4 down) | **+23.22** [+21.27, +25.15] (12 up / 3 down) | **+15.89** [+13.74, +18.03] (11 up / 1 down) |
| O − CTKV | **+13.29** [+11.46, +15.22] (18 up / 8 down) | **+20.67** [+18.33, +22.97] (11 up / 4 down) | **+4.07** [+1.59, +6.58] (7 up / 4 down) |
| O − best_direct | **+12.12** [+10.57, +13.65] (18 up / 8 down) | **+19.35** [+17.47, +21.30] (11 up / 4 down) | **+3.07** [+0.42, +5.69] (7 up / 4 down) |
| S − O | **-12.58** [-14.83, -10.34] (4 up / 23 down) | **-13.53** [-16.16, -10.97] (3 up / 12 down) | **-11.40** [-14.12, -8.60] (1 up / 11 down) |
| CTKV − ICL | **+6.67** [+4.78, +8.49] (14 up / 12 down) | **+2.55** [+0.26, +4.74] (4 up / 10 down) | **+11.82** [+9.67, +13.98] (10 up / 2 down) |

`best_direct` is the better of ICL and CT-KV per task, chosen on the test set (an upper bound on a per-task switch).

### Per task

| task | ICL | CT-KV | S | O | S − best direct | O − best direct | S demos with a verified rationale | S / O generated tokens | S / O no answer % |
|---|---|---|---|---|---|---|---|---|---|
| multistep_arithmetic_two * | 1.5 | 1.2 | 50.2 | 47.0 | +48.7 | +45.5 | 9 / 10 | 93 / 241 | 0.0 / 0.0 |
| tracking_shuffled_objects_seven_objects * | 14.8 | 14.2 | 15.8 | 56.0 | +1.0 | +41.3 | 7 / 4 | 207 / 377 | 0.0 / 0.0 |
| tracking_shuffled_objects_five_objects * | 20.5 | 19.2 | 21.0 | 68.5 | +0.5 | +48.0 | 9 / 9 | 155 / 213 | 0.0 / 0.0 |
| tracking_shuffled_objects_three_objects * | 34.0 | 33.2 | 41.0 | 81.5 | +7.0 | +47.5 | 9 / 10 | 100 / 111 | 0.0 / 0.0 |
| logical_deduction_seven_objects * | 44.8 | 44.0 | 45.8 | 46.0 | +1.0 | +1.2 | 9 / 8 | 168 / 253 | 0.5 / 3.5 |
| logical_deduction_five_objects * | 40.5 | 44.5 | 46.0 | 62.5 | +1.5 | +18.0 | 10 / 9 | 80 / 184 | 0.0 / 2.0 |
| object_counting * | 46.8 | 45.2 | 70.2 | 90.5 | +23.5 | +43.8 | 10 / 10 | 51 / 84 | 0.0 / 0.0 |
| salient_translation_error_detection * | 53.0 | 45.5 | 58.2 | 54.0 | +5.2 | +1.0 | 9 / 9 | 91 / 155 | 0.0 / 0.0 |
| penguins_in_a_table * | 46.9 | 45.8 | 65.6 | 78.1 | +18.8 | +31.2 | 10 / 10 | 62 / 91 | 0.0 / 1.0 |
| web_of_lies * | 51.7 | 51.7 | 73.5 | 100.0 | +21.8 | +48.3 | 10 / 10 | 105 / 203 | 0.0 / 0.0 |
| geometric_shapes * | 44.5 | 53.2 | 60.5 | 50.5 | +7.2 | -2.8 | 8 / 9 | 118 / 378 | 0.2 / 2.0 |
| formal_fallacies * | 59.0 | 56.0 | 54.0 | 54.5 | -5.0 | -4.5 | 10 / 8 | 230 / 327 | 3.2 / 1.5 |
| word_sorting * | 59.5 | 56.2 | 49.5 | 54.5 | -10.0 | -5.0 | 7 / 10 | 283 / 484 | 0.0 / 18.5 |
| date_understanding * | 48.2 | 57.5 | 78.2 | 83.0 | +20.8 | +25.5 | 8 / 9 | 49 / 53 | 0.0 / 0.0 |
| dyck_languages * | 21.8 | 57.8 | 3.0 | 9.0 | -54.8 | -48.8 | 3 / 0 | 402 / 328 | 35.0 / 25.0 |
| reasoning_about_colored_objects | 54.2 | 60.2 | 71.8 | 77.0 | +11.5 | +16.8 | 10 / 9 | 71 / 82 | 0.0 / 0.0 |
| hyperbaton | 62.3 | 60.5 | 58.5 | 77.5 | -3.8 | +15.2 | 7 / 10 | 90 / 298 | 0.0 / 0.0 |
| causal_judgement | 58.5 | 61.1 | 57.8 | 53.3 | -3.3 | -7.8 | 10 / 10 | 53 / 96 | 0.0 / 0.0 |
| navigate | 62.0 | 64.5 | 72.5 | 85.5 | +8.0 | +21.0 | 10 / 10 | 101 / 156 | 0.0 / 0.0 |
| logical_deduction_three_objects | 63.0 | 67.2 | 61.3 | 92.0 | -6.0 | +24.8 | 10 / 10 | 44 / 115 | 0.0 / 1.0 |
| snarks | 61.3 | 69.5 | 68.4 | 69.5 | -1.2 | +0.0 | 10 / 10 | 103 / 147 | 0.0 / 0.8 |
| disambiguation_qa | 67.8 | 73.8 | 64.5 | 76.0 | -9.2 | +2.2 | 10 / 9 | 77 / 200 | 0.0 / 0.5 |
| boolean_expressions | 85.8 | 75.5 | 86.0 | 89.5 | +0.2 | +3.8 | 10 / 10 | 57 / 134 | 0.0 / 0.0 |
| sports_understanding | 76.5 | 81.8 | 92.4 | 98.0 | +10.6 | +16.2 | 10 / 10 | 64 / 25 | 0.0 / 0.0 |
| movie_recommendation | 59.0 | 83.8 | 55.2 | 60.5 | -28.5 | -23.2 | 8 / 10 | 125 / 124 | 0.0 / 0.0 |
| ruin_names | 58.5 | 85.5 | 63.2 | 74.5 | -22.3 | -11.0 | 9 / 9 | 72 / 199 | 0.5 / 4.0 |
| temporal_sequences | 30.2 | 97.5 | 41.5 | 76.5 | -56.0 | -21.0 | 10 / 9 | 145 / 103 | 0.0 / 0.0 |

\* CT-KV direct below 60 (strict exact match, mean of the seeds shown).

### Rationale generation for the ten demonstrations

- Demonstrations with a label-verified rationale: 8.94 of 10 on average (7.72 after the zero-shot stage); 28 of 54 task-seeds have all ten, 3 have fewer than five.
- Zero-shot chain-of-thought accuracy on the demonstrations, greedy attempt: 49.6% (all eight attempts: 47.4%).
- Cap hits at test time (768 new tokens): S 157 of 10314, O 101 of 5157.
- Wall time: S 102 min for 2 seeds, O 39 min.
