#!/bin/bash
# Run every analysis from the archived logs; outputs go to outputs/<script>.txt (and the CSV files written by the scripts).
set -e
cd "$(dirname "$0")/.."
mkdir -p outputs
run() { name=$1; shift; echo "== $name"; python3 "$@" > "outputs/$name.txt" 2>&1; }
for f in model_sizes h1_oracle_headroom h3_shortest_output early_abort edit_coverage by_file_size quantization_control; do run short_$f analysis/short/$f.py; done
for f in split power block_autopsy failure_taxonomy failure_crosstab graft_test static_signals cost_floor by_style; do run offline_$f analysis/offline/$f.py; done
for f in exploration_14b integrity_classes_14b short_vs_long_14b length_levels_14b confirmation_14b planner_confirmation_14b holm_pooled_14b extended_confirmation_14b pooled_7b_14b criteria_by_length padding_audit rule_variants_14b generation_times calibration_procedure cost_model_threshold learned_router integrity_guard tolerant_sensitivity clustered_tests level500_14b guard_new_models rating_sheet sensitivity_runs; do run long_$f analysis/long/$f.py; done
for m in Granite-8B Seed-Coder-8B Mellum2-12B; do run long_threshold_$m analysis/long/freeze_threshold.py $m; done
for m in Granite-8B Seed-Coder-8B Mellum2-12B; do run long_confirmation_$m analysis/long/confirmation_new_model.py $m; done
# needs outputs/tolerant_sensitivity.csv and outputs/confirmation_<model>.csv, written above
run long_review_sensitivity analysis/long/review_sensitivity.py
run long_length_levels_14b_confirmation analysis/long/length_levels_14b.py confirmation
for d in results/long/*/; do
  name=$(basename "$d")
  run "long_report_$name" analysis/long/model_report.py "$d"
done
run real_files analysis/real/real_files.py
echo "outputs written to outputs/"
