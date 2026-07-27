#!/bin/bash
# Reference-depth sensitivity. Rebuilds the alignment reference at each
# per-genus cap given as an argument, re-searches, re-scores.
# Classifier columns should be identical at every depth.
set -u
CLS=~/unite2024/unite2024ITS.classification
FA=~/unite2024/unite2024ITS.fasta
for N in "$@"; do
  echo "=================== max-per-genus = $N ==================="
  python build_align_reference.py \
    --classification "$CLS" --fasta "$FA" \
    --genus-file ~/mycoai_taxa/genus.txt \
    --exclude-ids fullits_truth.tsv \
    --max-per-genus "$N" \
    --out-fasta "align_ref${N}.fasta" --out-map "align_ref${N}_map.tsv" || continue
  vsearch --usearch_global fullits_queries.fasta --db "align_ref${N}.fasta" \
    --id 0.5 --maxaccepts 1 --top_hits_only --strand both --threads 4 \
    --userfields query+target+id --userout "fullits_align${N}.hits" || continue
  python score_matched.py --hits "fullits_align${N}.hits" \
    --ref-map "align_ref${N}_map.tsv" --truth fullits_truth.tsv \
    --classified fullits_classified.csv --alpha 0.05 \
    --out-prefix "depth${N}" | tee "depth${N}_summary.txt"
done
