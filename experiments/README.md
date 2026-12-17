# Experiments

One folder per experiment. Outputs are in `results/<same name>/`; start with the `REPORT.md` there. Guidelines are in
`docs/experiment_guideline/` unless marked "not in the repository" (those were local working documents).

## Main line

| folder | what it tests | benchmark | guideline |
|---|---|---|---|
| `ctkv_refinement` | Stage 1: generic demonstration selection (random, class-equal, pool-ratio quota, refinement over 32 candidates). `refine.py` holds the `Selector` used by later experiments | NLP-LR 21 tasks, BBH Boolean | not in the repository |
| `ctkv_stage1_conditional_swaps` | Stage 1: replacing one demonstration at a time using model feedback on development questions | NLP-LR, BBH Boolean | `CTKV_Stage1_Conditional_Demonstration_Refinement.md` |
| `ctkv_stage2` | Stage 2: per-query sparse reading of the demonstration KV; `stage2_nlplr.py` holds `answer_attention` | NLP-LR, BBH Boolean | not in the repository |
| `ctkv_stage3_round1` | Stage 3: half-delta KV update and same-trajectory early stopping; `stage3_nlplr.py` holds the NLP-LR training loop | NLP-LR, BBH Boolean | not in the repository |
| `ctkv_stage123_end_to_end` | Stages 1 + 2 + 3 together: five arms (baseline, s1, s12, s13, s123) | BBH 27 configurations, NLP-LR 21 tasks | `CTKV_Stage123_End_to_End.md` |

## Baselines and diagnostics

| folder | what it tests | benchmark | guideline |
|---|---|---|---|
| `stress` | stress tests of `train.py`: update steps, run-to-run noise, tuning only K or only V, compressing the initial cache. The analysis also reads the reproduction of the paper's NLP-LR numbers in `results/nlp_lr_repro` (plain `train.py` runs) | NLP-LR | — |
| `ctkv_accuracy_study` | accuracy study of CT-KV; `study_nlplr.py` is the NLP-LR job runner and evaluator that the later NLP-LR experiments import | NLP-LR | not in the repository |
| `ctkv_accuracy_round2` | answer-shift calibration and a candidate ranking loss | NLP-LR | not in the repository |

## Pilots on attention heads and other objectives

| folder | what it tests | benchmark | guideline |
|---|---|---|---|
| `ctkv_p2d_pilot` | P2D-style head selection applied to the CT-KV update, and its transfer to NLP-LR (`p2d_nlplr.py`) | BBH (2 tasks), NLP-LR | `ctkv_head_selective_updates_pilot.md` |
| `ctkv_per_head_kv_delta_calibration` | calibrating the K/V update per head | BBH (2 tasks) | `ctkv_per_head_kv_delta_calibration.md` |
| `ctkv_head_drift_demo_refinement` | selecting demonstrations with the KV heads that move most during CT-KV | BBH (2 tasks) | `ctkv_head_drift_demo_refinement.md` |
| `ctkv_bbh27_head_selection` | head-guided demonstration selection on all 27 BBH configurations; `bbh27_run.py` holds the 27-task data loader | BBH 27 | `ctkv_bbh27_head_selection.md` (+ `.json` config) |
| `ctkv_bbh_k_only_half_delta_quick` | quick pilot: update only K, read out half of the update | BBH Boolean | `CTKV_BBH_K_Only_Half_Delta_Quick_Pilot.md` |
| `ctkv_boolean_posttraining` | post-training a CT-KV cache from verified Boolean corrections, with a chain-of-thought style evaluation | BBH Boolean | `ctkv_boolean_posttraining.md` |

## Pilots that were stopped early

These three were exploratory and were not carried further. Their code and outputs are kept as they were when stopped.

| folder | what it tests | benchmark | status |
|---|---|---|---|
| `ctkv_memorization_objective` | does CT-KV memorise demonstrations through other positions (`mem_run.py`: random labels, held-out demonstrations, gradient agreement, two objective changes); does the optimiser matter (`opt_run.py`); choosing the demonstration set and step with 30 extra labelled questions (`val_run.py`, `val_analyze.py`) | BBH (10 tasks; validation on 27) | seed 0 complete; the validation run was stopped during seeds 1–2. Notes: `HYPOTHESIS.md`, `VAL_PLAN.md`, `VAL_results_seeds0.md` |
| `ctkv_posttune_head_selection` | demonstration selection with the most-changed heads scored on the tuned cache, plus a train-or-not switch | BBH (10 tasks) | seed 0 only, no report; the raw probe outputs (57 MB) are not tracked |
| `ctkv_cot_precheck` | inference-only check: do chain-of-thought prompts beat the direct answers of ICL and CT-KV | BBH 27 | seeds 0 and 1 complete, stopped during seed 2; `REPORT_results.md` covers the complete seeds |

## Shared code

| folder | contents |
|---|---|
| `_paths.py` | `REPO`, `CT`, `RESULTS`, `KIT` and `use(...)`, which makes `context-tuning/` and other experiment folders importable |
| `shared/` | `ctkv_perf.py` (phase timing, tensor sizes), `ctkv_sparse.py` (sparse attention over the KV prefix), `gpu_queue.py`, `study_queue.py`, `supervise_queue.sh` (serial GPU job queue with restarts) |
| `bbh_kit/` | frozen BBH evaluation kit: `bbh_eval/ctkv.py` (CT-KV `fit` and `decode` for Llama-3-8B-Instruct), prompt encoding, data splits and the test-ID manifest. Its files are covered by `checksums.sha256`; do not edit them |

## The BBH runner of the Stage 1, 2 and 3 experiments

`ctkv_study/` is the BBH (Llama-3-8B-Instruct) runner used by the Boolean Expressions runs of `ctkv_refinement`,
`ctkv_stage1_conditional_swaps`, `ctkv_stage2` and `ctkv_stage3_round1`: `runner.py` (one CT-KV trajectory per job),
`refine_jobs.py` (job builder for Stage 1), `stage2.py` and `stage2_check.py` (sparse reading of the demonstration KV),
`stage3.py` (half-delta and early stopping). Run the modules from `experiments/`, for example
`../context-tuning/.venv/bin/python -m ctkv_study.runner JOBS.jsonl`.

The package was developed on the branch `exp/ctkv-accuracy` (last commit `9f71620`, named in the reports) and was copied
here on 2026-12-17. There it imported the BBH kit of 2026-11-24 and its own copies of the sparse-attention and profiling
helpers; here it imports `bbh_kit/` and `shared/`. The prompt encoding, scoring, manifest and task files are byte-identical
between the two kits, and the two helper files are byte-identical to `shared/ctkv_sparse.py` and `shared/ctkv_perf.py`.
Checked after the copy: `refine_jobs.py` rebuilds the 81 tracked Stage 1 jobs exactly, and five archived jobs were run
again on the GPU (two of Stage 1, two of Stage 2, one of Stage 3). Step 0 and both Stage 2 jobs reproduce the archived
predictions exactly; at step 16 two of the three other trajectories differ from the archive by 2–3 questions of 200, the
run-to-run variation that `results/ctkv_refinement/REPORT.md` measured for identical inputs.

## Conventions

- Scripts that read MetaICL data (`study_nlplr*`, `round2_*`, `swap_*`, `stage2_*`, `stage3_*`, `ctkv_refinement/*`,
  `p2d_nlplr.py`) run from `context-tuning/`. All others run from the repository root.
- Code imported across folders is declared at the top of each script with `use("<folder>", ...)`.
- Dependencies between experiments: the NLP-LR runners build on `ctkv_accuracy_study`; the BBH runners build on
  `bbh_kit` and `ctkv_p2d_pilot` (`p2d_lib.py`, `p2d_run.py`); `ctkv_bbh27_head_selection` reuses
  `ctkv_head_drift_demo_refinement`; `ctkv_stage123_end_to_end` uses the Stage 1 `Selector`, the Stage 2 pruning score,
  the Stage 3 training loop, the kit and the 27-task loader.
