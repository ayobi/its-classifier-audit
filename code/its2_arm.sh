#!/bin/bash
# ITS2 arm: alignment + SINTAX on the same ITS2 queries already classified by
# both neural models. Reference built by the same rule as the full-ITS arm.
set -u
CLS=~/unite2024/unite2024ITS2.classification
FA=~/unite2024/unite2024ITS2.fasta

echo "########## 1. ITS2 alignment reference (20/genus) ##########"
python build_align_reference.py \
  --classification "$CLS" --fasta "$FA" \
  --genus-file ~/mycoai_taxa/genus.txt \
  --exclude-ids pilot_truth.tsv --max-per-genus 20 \
  --out-fasta align_ref_its2.fasta --out-map align_ref_its2_map.tsv || exit 1

echo "########## 2. best-hit alignment on ITS2 ##########"
vsearch --usearch_global pilot_queries.fasta --db align_ref_its2.fasta \
  --id 0.5 --maxaccepts 1 --top_hits_only --strand both --threads 8 \
  --userfields query+target+id --userout its2_align.hits || exit 1

echo "########## 3. alignment vs CNN on ITS2 ##########"
python score_matched.py --hits its2_align.hits --ref-map align_ref_its2_map.tsv \
  --truth pilot_truth.tsv --classified pilot_classified.csv \
  --alpha 0.05 --out-prefix its2_cnn | tee its2_cnn_summary.txt

echo "########## 4. alignment vs BERT on ITS2 ##########"
python score_matched.py --hits its2_align.hits --ref-map align_ref_its2_map.tsv \
  --truth pilot_truth.tsv --classified its2_bert_classified.csv \
  --alpha 0.05 --out-prefix its2_bert | tee its2_bert_summary.txt

echo "########## 5. ITS2 SINTAX reference ##########"
python build_sintax_reference.py --classification "$CLS" \
  --fasta align_ref_its2.fasta --out align_ref_its2_sintax.fasta || exit 1

echo "########## 6. SINTAX on ITS2 ##########"
vsearch --sintax pilot_queries.fasta --db align_ref_its2_sintax.fasta \
  --tabbedout sintax_its2.tsv --sintax_cutoff 0.8 --strand both --threads 8 || exit 1

echo "########## 7. SINTAX ITS2 scored ##########"
python score_sintax.py --sintax sintax_its2.tsv --truth pilot_truth.tsv \
  --alpha 0.05 --cutoff 0.8 --out-prefix sintax_its2 | tee sintax_its2_summary.txt
