# Whole-panel development diagnostics (Q and V only; no test data)

210 units, every legal plan adapted to step 50. V has 12 questions (one question = 8.3 points). Intervals: 5,000 bootstrap draws over seeds within task.

## all 21

| quantity (points unless noted) | value [95% CI] |
|---|---|
| V accuracy of D at step 50 | +55.71 [+54.64, +56.83] |
| mean V accuracy of all legal plans − D | -0.03 [-0.59, +0.51] |
| share of plans with V accuracy above D (%) | +18.79 [+16.18, +21.44] |
| share of plans with V accuracy below D (%) | +17.70 [+14.82, +20.70] |
| shortlist of R − all plans (V, step 50) | -0.02 [-0.32, +0.28] |
| shortlist of M0 − all plans (V, step 50) | -0.03 [-0.37, +0.30] |
| shortlist of G0 − all plans (V, step 50) | -0.13 [-0.42, +0.17] |
| shortlist of M10 − all plans (V, step 50) | +0.13 [-0.20, +0.44] |
| shortlist of G10 − all plans (V, step 50) | +0.01 [-0.29, +0.33] |
| final pick of R − D (V, optimistic: V chose it) | +4.29 [+3.57, +5.04] |
| final pick of M0 − D (V, optimistic: V chose it) | +4.21 [+3.53, +4.92] |
| final pick of G0 − D (V, optimistic: V chose it) | +4.13 [+3.41, +4.84] |
| final pick of M10 − D (V, optimistic: V chose it) | +4.48 [+3.77, +5.24] |
| final pick of G10 − D (V, optimistic: V chose it) | +4.29 [+3.57, +5.00] |
| Spearman, Q ranking at step 0 vs V change at 50 | -0.003 [-0.043, +0.037] |
| Spearman, Q ranking at step 10 vs V change at 50 | +0.049 [+0.010, +0.084] |
| Spearman, Q ranking at step 0 vs Q ranking at 50 | +0.295 [+0.256, +0.335] |
| Spearman, Q ranking at step 10 vs Q ranking at 50 | +0.416 [+0.379, +0.453] |

## without the 4 pilot tasks

| quantity (points unless noted) | value [95% CI] |
|---|---|
| V accuracy of D at step 50 | +57.84 [+56.57, +59.07] |
| mean V accuracy of all legal plans − D | -0.15 [-0.81, +0.48] |
| share of plans with V accuracy above D (%) | +18.95 [+16.04, +21.89] |
| share of plans with V accuracy below D (%) | +18.71 [+15.46, +22.25] |
| shortlist of R − all plans (V, step 50) | -0.05 [-0.38, +0.26] |
| shortlist of M0 − all plans (V, step 50) | -0.20 [-0.59, +0.18] |
| shortlist of G0 − all plans (V, step 50) | -0.25 [-0.58, +0.09] |
| shortlist of M10 − all plans (V, step 50) | +0.03 [-0.32, +0.40] |
| shortlist of G10 − all plans (V, step 50) | -0.14 [-0.49, +0.20] |
| final pick of R − D (V, optimistic: V chose it) | +4.17 [+3.38, +5.00] |
| final pick of M0 − D (V, optimistic: V chose it) | +3.82 [+3.09, +4.56] |
| final pick of G0 − D (V, optimistic: V chose it) | +3.77 [+2.99, +4.61] |
| final pick of M10 − D (V, optimistic: V chose it) | +4.26 [+3.48, +5.05] |
| final pick of G10 − D (V, optimistic: V chose it) | +3.97 [+3.19, +4.80] |
| Spearman, Q ranking at step 0 vs V change at 50 | -0.028 [-0.075, +0.017] |
| Spearman, Q ranking at step 10 vs V change at 50 | +0.027 [-0.015, +0.069] |
| Spearman, Q ranking at step 0 vs Q ranking at 50 | +0.301 [+0.258, +0.342] |
| Spearman, Q ranking at step 10 vs Q ranking at 50 | +0.416 [+0.375, +0.456] |

## Per task (seed mean)

| task | D V acc | all plans − D | R top-4 − all | G0 top-4 − all | G10 top-4 − all | ρ(Q0, V50) | ρ(Q10, V50) |
|---|---|---|---|---|---|---|---|
| ai2_arc | 25.8 | +1.25 | +1.04 | -1.25 | -0.83 | -0.10 | -0.06 |
| climate_fever | 45.8 | +0.63 | +0.20 | +0.62 | +0.41 | -0.03 | +0.02 |
| codah | 48.3 | -1.15 | +0.52 | -1.35 | +0.10 | -0.19 | -0.08 |
| commonsense_qa | 34.2 | -0.31 | +0.31 | -0.73 | +0.10 | -0.07 | +0.16 |
| ethos-national_origin | 79.2 | -0.21 | -0.21 | +0.42 | +1.25 | +0.08 | +0.14 |
| ethos-race | 90.8 | -0.31 | -0.52 | -0.10 | -0.10 | +0.01 | +0.28 |
| ethos-religion | 85.0 | -0.83 | +0.00 | -0.00 | -0.42 | -0.05 | -0.04 |
| financial_phrasebank | 65.0 | +1.56 | +0.73 | +2.19 | +1.56 | +0.38 | +0.40 |
| glue-wnli | 50.0 | +0.78 | -1.40 | +0.26 | -1.19 | -0.06 | +0.05 |
| hate_speech18 | 91.7 | +0.00 | +0.00 | +0.00 | +0.00 | +nan | +nan |
| openbookqa | 48.3 | +0.21 | -0.62 | +0.42 | +0.42 | +0.04 | +0.11 |
| poem_sentiment | 71.7 | +0.89 | -0.26 | -0.26 | +0.57 | +0.23 | +0.16 |
| qasc | 9.2 | +0.63 | +0.42 | -0.63 | +0.21 | -0.05 | +0.00 |
| quarel | 50.0 | +0.36 | +0.89 | +0.26 | +0.05 | +0.06 | +0.07 |
| quartz-no_knowledge | 57.5 | +1.04 | +1.67 | -1.67 | -2.08 | -0.19 | -0.33 |
| quartz-with_knowledge | 43.3 | -1.91 | +0.66 | -0.18 | +0.03 | +0.06 | +0.16 |
| sick | 64.2 | -0.42 | -0.00 | -0.42 | +0.42 | +0.03 | +0.03 |
| superglue-copa | 42.5 | -0.21 | -0.21 | +0.00 | +0.00 | -0.03 | -0.00 |
| tweet_eval-hate | 66.7 | -1.56 | -1.15 | +0.52 | -1.15 | -0.07 | -0.01 |
| tweet_eval-stance_atheism | 47.5 | -2.03 | -2.14 | -0.26 | +0.78 | -0.11 | -0.06 |
| tweet_eval-stance_feminist | 53.3 | +0.94 | -0.31 | -0.52 | +0.10 | -0.02 | -0.01 |
