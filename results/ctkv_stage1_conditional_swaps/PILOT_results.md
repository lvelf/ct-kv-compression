# Pilot — generated tables (development questions only; no test data)

Units: 12 (tasks financial_phrasebank, sick, qasc, openbookqa; seeds [1000, 1001, 1002]). V has 12 questions, so one question is 8.3 points.

## Gate: mean V accuracy at step 50 of the 4 shortlisted plans minus the mean over all legal plans (points)

| rule | screening step 0 | screening step 10 |
|---|---|---|
| G (gate) | +0.35 [-0.69, +1.30] | +1.04 [+0.22, +1.91] |
| M | +0.52 | -0.17 |

Decision: screening step = 0; proceed = True.

## Final pick on V (selected group minus D, V accuracy at step 50; optimistic, because V chose it)

| R | M0 | G0 | M10 | G10 |
|---|---|---|---|---|
| +5.56 | +6.25 | +5.56 | +4.17 | +5.56 |

## Per task (seed mean, points)

| task | D V acc | all plans mean | best plan | G0 top-4 − all | G10 top-4 − all | ρ(Q0, V50) | ρ(Q10, V50) | ρ(Q0, Q50) | ρ(Q10, Q50) |
|---|---|---|---|---|---|---|---|---|---|
| financial_phrasebank | 63.9 | 66.0 | 75.0 | +3.47 | +1.39 | +0.49 | +0.32 | +0.20 | +0.41 |
| sick | 66.7 | 66.1 | 72.2 | -1.56 | +0.52 | -0.26 | -0.25 | +0.13 | -0.03 |
| qasc | 2.8 | 4.5 | 8.3 | -1.04 | +0.35 | -0.05 | +0.13 | +0.43 | +0.52 |
| openbookqa | 47.2 | 46.7 | 52.8 | +0.52 | +1.91 | -0.06 | -0.04 | +0.39 | +0.35 |

Mean Spearman over units: Q0 vs V50 -0.008, Q10 vs V50 +0.002; undefined (constant column) in 2 and 2 of 12 units.
Share of units where the final pick is D: R 58%, M0 50%, G0 58%, M10 67%, G10 58%.

## Endpoint noise (same group adapted again; 24 development questions)

24 repeats: prediction flips mean 0.17 of 24 (max 1); mean |margin difference| 0.026; V accuracy difference SD 2.93 points.

## Cross-background (same incoming example in the D groups of two seeds; step 50, Q ∪ V)

96 pairs (85 at the same position). Net fixes: same sign 0.34375, permuted identity 0.33422916666666663, Spearman 0.03909980221476597; both zero in 18 pairs. Mean clipped margin change: same sign 0.5208333333333334, permuted 0.5035104166666666, Spearman 0.2765056972327727.

## Time (seconds per unit, medians)

R (4 plans + D to step 50, V scored): 11.0; G screening at step 0: 12.2; at step 10: 20.0; per plan: 2.18. Extra random plans at equal time: step 0 0.52, step 10 4.04 (floored).
