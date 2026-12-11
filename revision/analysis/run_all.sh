#!/usr/bin/env bash
# Recompute every value the revision added, from the per-query results in ../results and
# the repository's data/ folder. Outputs go to out/ (and stdout, kept in out/*.log).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out
for s in 01_main_analyses.py 02_overlap_groups.py 03_no_neighbour_subset.py 04_donor_agreement.py \
         05_token_window_native.py 06_token_window_arm4.py 07_arms.py 08_arms_tables.py \
         11_scores_table.py 12_matched_references.py 13_its1.py 14_unseen_families_and_draws.py \
         15_text_checks.py 16_figure2.py 17_calibration.py; do
  echo "[$(date +%H:%M:%S)] $s"
  python3 "$s" > "out/${s%.py}.log" 2>&1 || { echo "  failed: see out/${s%.py}.log"; exit 1; }
done
echo "all done: out/"
