#!/bin/bash
# run_part3.sh -- kit part 3, after parts 1 and 2 (run_all.sh runs all three in order):
#   matched references: the paper's full-ITS reference with each record's own ITS2, so both
#     loci hold the same ~55,000 records and every genus is kept (R1.3, R3.3-4, R4.1)
#   the label MycoAI's training data gives each query's nearest sequence (R1.2, R2.1, R4.3-4)
#   the released models on MycoAI's own test sets, against the published results (R4 minor 8)
#   unseen families and five repeated one-per-genus draws (R4.4, R4.14)
#   MycoAI-CNN and MycoAI-BERT retrained on the matched references (the long GPU step)
#   BERT's token window checked on the redesigned arms (R4.8)
#   BERT's training time on the CPU alone, projected from two short epochs (R4 minor 7)
#   nohup bash ~/revision_kit/run_part3.sh > ~/revision_work/part3.out 2>&1 &
# Steps finished earlier are skipped. With a GPU about 3-4 hours, most of it BERT training.
set -u
source "$(dirname "$0")/kit.conf"
cd "$WORKDIR" || exit 1
M="$OUT/matched"; X="$OUT/extra"
mkdir -p "$M"/{hitac,models,preds} "$X" "$OUT/logs" "$OUT/testsets"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/logs/run_part3.log"; }
skip() { log "    $1: done earlier, skipped"; }
for f in "$FA_FULL" "$FA_ITS2" "$CLS_ITS2"; do
  [ -s "$f" ] || { log "missing $f: run 00_setup.sh"; exit 1; }
done

log "1/10 matched references: same records at both loci, every genus kept"
if [ -s "$M/matched_its2_sintax.fasta" ]; then skip "matched references"; else
  "$PY" "$KIT_DIR/12_matched_refs.py" --full-sintax "$REF_FULL_SINTAX" --its2-fasta "$FA_ITS2" \
    --classification "$CLS_FULL" --outdir "$M" 2>&1 | tee "$OUT/logs/12_matched_refs.log"
fi

log "2/10 alignment and SINTAX on the matched references, both query sets"
for RL in fullits its2; do
  REF="$M/matched_${RL}_sintax.fasta"
  for QL in full its2; do
    Q="$Q_FULL"; [ "$QL" = its2 ] && Q="$Q_ITS2"
    [ -s "$M/aln_${QL}q__${RL}ref.hits" ] || vsearch --usearch_global "$Q" --db "$REF" --id 0.5 \
      --maxaccepts 1 --top_hits_only --strand both --threads "$THREADS" --userfields query+target+id \
      --userout "$M/aln_${QL}q__${RL}ref.hits" 2>> "$OUT/logs/part3_vsearch.log"
    [ -s "$M/sintax_${QL}q__${RL}ref.tsv" ] || vsearch --sintax "$Q" --db "$REF" \
      --tabbedout "$M/sintax_${QL}q__${RL}ref.tsv" --sintax_cutoff 0.8 --strand both \
      --threads "$THREADS" 2>> "$OUT/logs/part3_vsearch.log"
  done
done

log "3/10 HiTaC fitted to each matched reference"
(
  cd "$M/hitac" || exit 1
  for RL in fullits its2; do
    B="matched_${RL}_sintax"
    if [ -s "${B}_hitac.pkl" ] && [ -s "${B}__fullits_queries.tsv" ] && [ -s "${B}__pilot_queries.tsv" ]; then
      echo "    HiTaC on $B: done earlier, skipped"; continue
    fi
    THREADS="$THREADS" bash "$KIT_DIR/hitac_refit.sh" "$M/${B}.fasta" "$WORKDIR/$Q_FULL" "$WORKDIR/$Q_ITS2"
  done
) 2>&1 | tee "$OUT/logs/part3_hitac.log"

log "4/10 the labels on each query's nearest training sequences"
if [ -s "$OUT/overlap/overlap_labels_full.tsv" ]; then skip "overlap labels"; else
  "$PY" "$KIT_DIR/13_overlap_labels.py" --overlap-dir "$OUT/overlap" 2>&1 | tee "$OUT/logs/13_overlap_labels.log"
fi

log "5/10 the released models on MycoAI's own test sets"
if [ -s "$OUT/testsets/metrics.tsv" ]; then skip "MycoAI test sets"; else
  "$PY" "$KIT_DIR/14_mycoai_testsets.py" --data-dir "$OUT/overlap/mycoai_data/data" \
    --cnn "$MYCOAI_CNN" --bert "$MYCOAI_BERT" --outdir "$OUT/testsets" 2>&1 \
    | grep -v "it/s\]" | tee "$OUT/logs/14_testsets.log"
fi

log "6/10 unseen families and repeated draws: queries and references"
if [ -s "$X/ref_lineage.tsv.gz" ]; then skip "extra query sets"; else
  "$PY" "$KIT_DIR/15_extra_queries.py" --classification "$CLS_FULL" --classification-its2 "$CLS_ITS2" \
    --its-fasta "$FA_FULL" --its2-fasta "$FA_ITS2" --genus-file "$KIT_DIR/ref_data/genus.txt" \
    --family-file "$KIT_DIR/ref_data/family.txt" --harness "$KIT_DIR/harness" \
    --paper-refs "$REF_FULL_ALIGN" "$REF_ITS2_ALIGN" --outdir "$X" 2>&1 \
    | grep -E "^\[(extra|out)\]" | tee "$OUT/logs/15_extra.log"
fi

log "7/10 alignment, SINTAX and the released models on the extra sets (HiTaC too on unseen families)"
for D in "$X"/unseenfam "$X"/draw*; do
  [ -d "$D" ] || continue
  N="$(basename "$D")"
  for L in full its2; do
    Q="$D/queries_${L}.fasta"
    if [ "$N" = unseenfam ]; then
      RA="$WORKDIR/$REF_FULL_ALIGN"; RS="$WORKDIR/$REF_FULL_SINTAX"; MP="$WORKDIR/$MAP_FULL"
      [ "$L" = its2 ] && { RA="$WORKDIR/$REF_ITS2_ALIGN"; RS="$WORKDIR/$REF_ITS2_SINTAX"; MP="$WORKDIR/$MAP_ITS2"; }
      cp "$MP" "$D/ref_${L}_map.tsv"
    else
      RA="$D/ref_${L}.fasta"; RS="$D/ref_${L}_sintax.fasta"
    fi
    [ -s "$D/aln_${L}.hits" ] || vsearch --usearch_global "$Q" --db "$RA" --id 0.5 --maxaccepts 1 \
      --top_hits_only --strand both --threads "$THREADS" --userfields query+target+id \
      --userout "$D/aln_${L}.hits" 2>> "$OUT/logs/part3_vsearch.log"
    [ -s "$D/sintax_${L}.tsv" ] || vsearch --sintax "$Q" --db "$RS" --tabbedout "$D/sintax_${L}.tsv" \
      --sintax_cutoff 0.8 --strand both --threads "$THREADS" 2>> "$OUT/logs/part3_vsearch.log"
    for MOD in cnn bert; do
      MP="$MYCOAI_CNN"; [ "$MOD" = bert ] && MP="$MYCOAI_BERT"
      [ -s "$D/${MOD}_${L}.csv" ] || "$PY" "$KIT_DIR/04_classify.py" --model "$MP" --threads "$THREADS" \
        --out "$D/${MOD}_${L}.csv" "$Q" 2>&1 | tail -1
    done
    if [ "$N" = unseenfam ]; then
      CLF="$OUT/hitac/align_ref_sintax_hitac.pkl"; [ "$L" = its2 ] && CLF="$OUT/hitac/align_ref_its2_sintax_hitac.pkl"
      if [ ! -s "$D/hitac_${L}.tsv" ] && [ -s "$CLF" ]; then
        hitac-classify --classifier "$CLF" --reads "$Q" --classification "$D/hitac_${L}.tsv" \
          > "$OUT/logs/part3_hitac_unseenfam_${L}.log" 2>&1
      fi
    fi
  done
  log "    $N done"
done

log "8/10 MycoAI-CNN and MycoAI-BERT retrained on the matched references (BERT is the long one)"
for ARCH in CNN BERT; do
  [ "$ARCH" = BERT ] && [ "${SKIP_BERT:-0}" = 1 ] && { log "    BERT skipped (SKIP_BERT=1)"; continue; }
  a="$(echo "$ARCH" | tr 'A-Z' 'a-z')"
  for L in fullits its2; do
    if [ -s "$M/models/${a}_${L}.pt" ]; then skip "$ARCH training at $L"; else
      log "    training $ARCH at $L"
      EXTRA=(); [ "$ARCH" = BERT ] && EXTRA=(--epochs "${EPOCHS:-50}" --batch-size "${BATCH:-64}")
      "$PY" "$KIT_DIR/03_train_mycoai.py" --arch "$ARCH" "${EXTRA[@]}" --threads "$THREADS" \
        --fasta "$M/matched_${L}_mycoai.fasta" --split "$M/matched_split.tsv" \
        --out "$M/models/${a}_${L}.pt" 2>&1 | tee "$OUT/logs/part3_${a}_${L}.log" | grep -E "^\["
    fi
    for Q in "$Q_FULL" "$Q_ITS2"; do
      P="$M/preds/${a}_${L}__$(basename "$Q" .fasta).csv"
      [ -s "$P" ] || "$PY" "$KIT_DIR/04_classify.py" --model "$M/models/${a}_${L}.pt" --threads "$THREADS" \
        --out "$P" "$Q" 2>&1 | tail -1
    done
  done
done

log "9/10 BERT's token window on the redesigned arms (Reviewer 4, point 8)"
if [ -s "$OUT/token/token_window_arms_summary.tsv" ]; then skip "token window on the arms"
elif [ -s "$OUT/arms/arms_all.fasta" ]; then
  mkdir -p "$OUT/token"
  "$PY" "$KIT_DIR/01_token_window.py" --model "$MYCOAI_BERT" --its2 "$ARM_ITS2" \
    --out "$OUT/token/token_window_arms" "$OUT/arms/arms_all.fasta" 2>&1 \
    | grep "^\[" | tee "$OUT/logs/01_token_window_arms.log"
else
  log "    no arms_all.fasta yet (part 2 makes it); skipped"
fi

log "10/10 MycoAI-BERT training time on the CPU alone, projected from two short epochs"
if [ -s "$M/models/bert_fullits_cpu_benchmark.json" ]; then skip "CPU benchmark"
elif [ -s "$M/matched_fullits_mycoai.fasta" ]; then
  "$PY" "$KIT_DIR/03_train_mycoai.py" --arch BERT --benchmark --device cpu --threads "$THREADS" \
    --fasta "$M/matched_fullits_mycoai.fasta" --split "$M/matched_split.tsv" \
    --out "$M/models/bert_fullits_cpu.pt" 2>&1 | tee "$OUT/logs/part3_bert_cpu_benchmark.log" \
    | grep -E "^\["
fi
log "part 3 done"
