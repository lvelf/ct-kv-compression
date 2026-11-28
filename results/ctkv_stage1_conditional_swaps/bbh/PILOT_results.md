# BBH Boolean pilot — generated (development rows only)

Units: 3 seeds. V has 10 rows, so one row is 10 points. Labels P {'False': 13, 'True': 17}, Q {'False': 4, 'True': 6}, V {'False': 4, 'True': 6}.

| rule | screening step 0 | screening step 4 |
|---|---|---|
| G top-4 − all plans (gate), V accuracy at step 16 | +2.92 | +0.42 |
| M top-4 − all plans | +2.08 | +1.25 |
| final pick − D on V (optimistic) | G +16.67, M +16.67 | G +13.33, M +13.33 |

R final pick − D on V: +10.00. Decision: screening step = 0; proceed = True.

| seed | plans | D V acc | all plans | best plan | ρ(Q0, V16) | ρ(Q4, V16) |
|---|---|---|---|---|---|---|
| 1000 | 16 | 80 | 87.5 | 100 | -0.01 | +0.11 |
| 1001 | 16 | 60 | 73.1 | 90 | +0.13 | +0.03 |
| 1002 | 16 | 100 | 88.1 | 100 | +0.08 | +0.16 |

Endpoint noise: repeated adaptation of D flips [0, 0, 1, 1, 0, 0] of 20 development answers (one entry per repeat).
Proxy agreement: the first-token True/False argmax equals the decoded answer on 100.0% of scored rows.

| seed | group | step | predicted True | gold True | True recall | False recall |
|---|---|---|---|---|---|---|
| 1000 | D | 0 | 0.50 | 0.60 | 0.75 | 0.88 |
| 1000 | D | 16 | 0.55 | 0.60 | 0.75 | 0.75 |
| 1000 | p9_n132 | 0 | 0.60 | 0.60 | 0.92 | 0.88 |
| 1000 | p9_n132 | 16 | 0.50 | 0.60 | 0.83 | 1.00 |
| 1000 | p9_n132 | 0 | 0.60 | 0.60 | 0.92 | 0.88 |
| 1000 | p9_n132 | 16 | 0.50 | 0.60 | 0.83 | 1.00 |
| 1000 | p4_n145 | 0 | 0.55 | 0.60 | 0.83 | 0.88 |
| 1000 | p4_n145 | 16 | 0.45 | 0.60 | 0.67 | 0.88 |
| 1001 | D | 0 | 0.65 | 0.60 | 0.83 | 0.62 |
| 1001 | D | 16 | 0.60 | 0.60 | 0.75 | 0.62 |
| 1001 | p5_n114 | 0 | 0.60 | 0.60 | 0.83 | 0.75 |
| 1001 | p5_n114 | 16 | 0.60 | 0.60 | 0.83 | 0.75 |
| 1001 | p7_n34 | 0 | 0.60 | 0.60 | 0.83 | 0.75 |
| 1001 | p7_n34 | 16 | 0.70 | 0.60 | 1.00 | 0.75 |
| 1001 | p5_n114 | 0 | 0.60 | 0.60 | 0.83 | 0.75 |
| 1001 | p5_n114 | 16 | 0.60 | 0.60 | 0.83 | 0.75 |
| 1002 | D | 0 | 0.65 | 0.60 | 0.83 | 0.62 |
| 1002 | D | 16 | 0.65 | 0.60 | 1.00 | 0.88 |
| 1002 | D | 0 | 0.65 | 0.60 | 0.83 | 0.62 |
| 1002 | D | 16 | 0.65 | 0.60 | 1.00 | 0.88 |
| 1002 | D | 0 | 0.65 | 0.60 | 0.83 | 0.62 |
| 1002 | D | 16 | 0.65 | 0.60 | 1.00 | 0.88 |
| 1002 | D | 0 | 0.65 | 0.60 | 0.83 | 0.62 |
| 1002 | D | 16 | 0.65 | 0.60 | 1.00 | 0.88 |
