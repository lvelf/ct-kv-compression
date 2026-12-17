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

## Shared code

| folder | contents |
|---|---|
| `_paths.py` | `REPO`, `CT`, `RESULTS`, `KIT` and `use(...)`, which makes `context-tuning/` and other experiment folders importable |
| `shared/` | `ctkv_perf.py` (phase timing, tensor sizes), `ctkv_sparse.py` (sparse attention over the KV prefix), `gpu_queue.py`, `study_queue.py`, `supervise_queue.sh` (serial GPU job queue with restarts) |
| `bbh_kit/` | frozen BBH evaluation kit: `bbh_eval/ctkv.py` (CT-KV `fit` and `decode` for Llama-3-8B-Instruct), prompt encoding, data splits and the test-ID manifest. Its files are covered by `checksums.sha256`; do not edit them |

## Code that is not in this repository

The BBH Boolean runs of `ctkv_refinement`, `ctkv_stage1_conditional_swaps`, `ctkv_stage2` and `ctkv_stage3_round1` were
executed with a runner from a separate worktree (`ctkv-accuracy`, package `ctkv_study`: `runner.py`, `refine_jobs.py`,
`stage2.py`, `stage3.py`, `sparse.py`). Their job lists, per-run outputs and predictions are in `results/`, and the
reports name the commit used. From `ctkv_p2d_pilot` on, all BBH code is here (`bbh_kit/` and the experiment folders).

## Conventions

- Scripts that read MetaICL data (`study_nlplr*`, `round2_*`, `swap_*`, `stage2_*`, `stage3_*`, `ctkv_refinement/*`,
  `p2d_nlplr.py`) run from `context-tuning/`. All others run from the repository root.
- Code imported across folders is declared at the top of each script with `use("<folder>", ...)`.
- Dependencies between experiments: the NLP-LR runners build on `ctkv_accuracy_study`; the BBH runners build on
  `bbh_kit` and `ctkv_p2d_pilot` (`p2d_lib.py`, `p2d_run.py`); `ctkv_bbh27_head_selection` reuses
  `ctkv_head_drift_demo_refinement`; `ctkv_stage123_end_to_end` uses the Stage 1 `Selector`, the Stage 2 pruning score,
  the Stage 3 training loop, the kit and the 27-task loader.
