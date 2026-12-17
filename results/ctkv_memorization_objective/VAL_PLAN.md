# Validate-after-tuning demonstration selection: plan for the 27-configuration run

Written 2026-11-30 19:50 EST, after the 10-task seed-0 pilot and before any result of the other 17 configurations or of seeds 1–2 was seen.

- **Candidate sets per task/seed (6):** A (historical), U, G, H (from `results/ctkv_bbh27_head_selection/selections`), and two more quota-matched random sets X0, X1 (`val-random-demos/{task}/{fold}/{seed}/{k}`, five per fold, pilot display order).
- **Per set:** one reference dense CT-KV fit (16 steps, optimizer seed 0). At steps 0 and 16, score (a) the 30 labelled candidates not in the set (validation) and (b) the fixed test questions. Validation and test come from the same fit. Step-0 test answers of A/U/G/H are reused from the completed queue (deterministic, same ordered prompt).
- **Primary rule (fixed):** among the 6 sets × {step 0, step 16}, take the highest validation accuracy; ties go to the lower mean validation NLL. Report its test accuracy.
- **Comparisons:** original CT-KV (A, step 16), the head-selected prompt (H, step 16), a random set (mean of the 6 at step 16), ICL (A, step 0), and the test-oracle upper bound.
- **Secondary rules (reported, not chosen among):** lowest validation NLL; best set at step 16 only; train-or-not switch for a single set.
- **Statistics:** seeds averaged within task, tasks weighted equally; all 27, the 17 not in the pilot panel, and the 25 excluding Boolean and Date; 10,000 paired bootstrap draws over seeds and question IDs within task.
- **Labels:** 40 per task (10 demonstrations + 30 validation). A alone uses 10.
- **Order:** seed 0 on all tasks first, then seeds 1 and 2.
