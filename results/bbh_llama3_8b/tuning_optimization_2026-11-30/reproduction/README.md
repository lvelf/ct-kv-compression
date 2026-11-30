# Reproduce the November 30 BBH results

[Formal predictions and measurements](../evidence/formal_results.tar.gz) · [Archive checksum](../evidence/formal_results.tar.gz.sha256) · [Paired comparison provenance](../tables/provenance.json)

The evidence archive includes metrics and raw answers from all 234 original endpoints, both branches and the adapter checks for all 36 repairs, and the GPU and package inventories. Original K/V scope runs also include their diagnostic predictions. The 72 repaired endpoints score the same registered questions as their original counterparts. The final comparisons use one observation per seed per condition. Hardware for both runs was a single NVIDIA A100-SXM4-80GB. Prediction time, model download and model loading are excluded from adaptation time.

## Verify the result files on a CPU

Start inside this `reproduction/` directory with Python 3.10 or newer. Verification uses the original strict answer scorer and writes the new summary into a temporary directory.

```bash
audit_dir=$(mktemp -d) &&
(cd ../evidence && shasum -a 256 -c formal_results.tar.gz.sha256) &&
tar -xzf ../evidence/formal_results.tar.gz -C "$audit_dir" &&
python3 paired_audit.py verify --source "$PWD/base" \
    --original-results "$audit_dir/base/results" --output "$audit_dir/results" &&
cmp "$audit_dir/results/analysis/ttt_paired_by_seed.csv" ../tables/ttt_paired_by_seed.csv &&
cmp "$audit_dir/results/analysis/ttt_stacked_gain.csv" ../tables/ttt_stacked_gain.csv
```

Expected result: 54 verified pairs and 18 three-seed comparisons. The original 18 pairs passed a sampled check. The 36 new pairs share a single frozen LoRA adapter and passed full-parameter checks before CT0, after CT0 and after CT8. The archived source and prediction digests are preserved.

The remaining two study sections can be verified independently:

```bash
python3 base/report.py --root "$audit_dir/base/results" --stage early --verify --no-plots &&
python3 base/report.py --root "$audit_dir/base/results" --stage value --verify --no-plots
```

## Rebuild the figures

`plot_results.py` reads the original condition table and the verified paired aggregates. It composes the final 60-row method-cost table, using the paired CT0 and CT8 arm measurements at every positive TTT budget. With Matplotlib installed, run:

```bash
python3 plot_results.py
```

[Absolute accuracies and costs](../tables/method_costs.csv) · [Original early and K/V comparison summaries](../tables/early_value_paired_summary.csv) · [Checkpoints](../tables/checkpoints.csv)

## Repeat the 36 paired fits on a GPU

Use a fresh copy of this directory in a writable workspace on a single A100-SXM4-80GB. From the published `reproduction/` directory, initialize the runtime with the original reference endpoints only:

```bash
new_run=$(mktemp -d /workspace/bbh-paired-1130-XXXXXXXX) &&
cp -R base paired_run.py paired_audit.py repair.sh README.md kit.sha256 "$new_run/" &&
tar -xzf ../evidence/formal_results.tar.gz -C "$new_run" --wildcards 'base/results/*' &&
cd "$new_run" &&
bash repair.sh plan && bash repair.sh setup && bash repair.sh smoke && bash repair.sh start
```

Use `bash repair.sh status` for progress, then `bash repair.sh verify` after 36/36 pairs complete. For the earlier, independently trained endpoints, see [the original runner](base/README.md). GPU reruns may vary numerically across machines. Comparing CT0 and CT8 within a shared fit controls the starting adapter for each new pair.
