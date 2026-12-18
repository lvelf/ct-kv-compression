# ct-kv-compression

Experiments on making [Context Tuning (CT-KV)](https://arxiv.org/abs/2507.04221) cheaper to store and faster to prepare.
CT-KV keeps the language model frozen and optimises a per-task key/value prefix cache that is initialised from the
in-context demonstrations. This repository studies three changes to that pipeline and their combination:

| stage | change | question |
|---|---|---|
| Stage 1 | choose which demonstrations go into the cache | does a better demonstration set raise accuracy? |
| Stage 2 | keep only part of the demonstration positions of the cache | how much of the cache can be dropped? |
| Stage 3 | stop the cache update early | how many update steps are needed? |

The end-to-end run of all three on BBH (Llama-3-8B-Instruct, 27 task configurations) and NLP-LR (GPT-2 Large, 21 tasks)
is in [`results/ctkv_stage123_end_to_end/REPORT.md`](results/ctkv_stage123_end_to_end/REPORT.md). In short: the full
pipeline halves the cache and reaches a ready cache 1.9× (BBH) and 4.2× (NLP-LR) faster, with accuracy statistically
unchanged on both benchmarks; on NLP-LR in the original paper's metric (macro-F1 for classification tasks) it is 1.26
points below the baseline.

> **This is the code-only branch.** It holds everything on `main` except the `results/` folder (reports, tables,
> predictions and raw runs, about 600 MB), so that the source archive stays below 1 MB. Links into `results/` in this
> README and in `experiments/README.md` point to files on
> [`main`](https://github.com/lvelf/ct-kv-compression/tree/main/results). Scripts write their outputs to
> `results/<experiment>/`. Analysis scripts read the outputs of earlier runs from there, and the BBH runner
> (`experiments/ctkv_study/`) reads its 27 pinned task files from `results/ctkv_bbh27_head_selection/data/bbh`;
> take these from `main` to rerun them.

## Layout

```
context-tuning/           upstream CT-KV code (train.py, data_utils.py, task configs), with added flags in train.py
experiments/              one folder of code per experiment; see experiments/README.md for the index
  _paths.py               repository paths and import setup shared by the scripts
  shared/                 profiling and sparse-attention helpers, GPU job queue
  bbh_kit/                frozen BBH evaluation kit (Llama-3-8B-Instruct): data splits, CT-KV fit and decode
  ctkv_study/             BBH runner of the Stage 1, 2 and 3 experiments (built on bbh_kit)
  <experiment>/           runners, job builders and analysis scripts
results/<experiment>/     outputs of the experiment of the same name: reports, tables, predictions, raw runs, logs
docs/experiment_guideline/  the specification each experiment was run against
```

`experiments/<name>/` and `results/<name>/` always share a name. Most results folders have a `REPORT.md` (read this
first), the generated tables (`REPORT_results.md`, CSV files), per-question predictions and an archive of the raw
per-run outputs.

## Setup

```bash
cd context-tuning
uv venv --python 3.10
uv pip install --torch-backend cu121 -r requirements.txt   # torch 2.4.0, accelerate 1.1.1, transformers 4.47.1
uv run hf download allenai/metaicl-data --repo-type dataset --local-dir metaicl-data
```

The reported runs used one RTX 5090 with `torch==2.7.1` (`--torch-backend cu128`); transformers and accelerate stay at
the pinned versions. The BBH experiments read Llama-3-8B-Instruct from the local Hugging Face cache
(`HF_HUB_OFFLINE=1`).

## Running

- **Upstream CT-KV** (`train.py`): see [`context-tuning/README.md`](context-tuning/README.md).
- **NLP-LR experiments** read `./metaicl-data`, `./config` and `./.cache`, so run them from `context-tuning/`:
  `.venv/bin/python ../experiments/ctkv_stage3_round1/stage3_nlplr.py JOBS.jsonl`.
- **BBH experiments** use absolute paths and run from the repository root:
  `context-tuning/.venv/bin/python experiments/ctkv_bbh27_head_selection/bbh27_run.py plan`.
- **End-to-end run**: `python experiments/ctkv_stage123_end_to_end/run.py plan | smoke | all | report`.

Every script's docstring gives its command line. Analysis scripts (`*_analyze.py`, `report`) need no GPU and rebuild
the tables in `results/` from the raw outputs.

## Reproducibility notes

- The code was moved into `experiments/` on 2026-12-17, after all results were produced. Manifests, plans and logs
  inside `results/` record the paths and file hashes of the layout at run time (last commit of that layout:
  `f66f578`).
- After the move, all 22 CPU-only analysis and job-building scripts were run again. They reproduced the tracked tables,
  job lists and predictions byte for byte, except two generated reports whose text names code paths. The plans of the
  end-to-end run (demonstration selections for all 308 task × seed units), the BBH-27 run and the Boolean run were
  rebuilt identically. The only GPU runs repeated were five archived BBH jobs, to check the copied `ctkv_study`
  runner (see `experiments/README.md`).
- Pinned inputs were not edited, so the hashes recorded in the results still verify: `experiments/bbh_kit/` (its
  `checksums.sha256` passes), `docs/experiment_guideline/ctkv_bbh27_head_selection.json` and
  `experiments/ctkv_boolean_posttraining/boolgen.py`. Paths written inside them refer to the layout at run time.
- `results/` keeps run logs and job-queue outputs as they were written.
