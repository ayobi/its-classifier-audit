#!/bin/bash
# run_bert.sh -- MycoAI-BERT trained on the identical records at each locus, then used to
# classify both query sets. This is the long one. Run after run_part1.sh:
#   nohup bash ~/revision_kit/run_bert.sh > bert.out 2>&1 &
# Fewer epochs (same for both loci):   EPOCHS=10 nohup bash ... &
# One locus at a time:                 LOCI=its2 nohup bash ... &
# If memory runs out at batch 64:       BATCH=32 nohup bash ... &
set -u
source "$(dirname "$0")/kit.conf"
cd "$WORKDIR" || exit 1
EPOCHS="${EPOCHS:-50}"
BATCH="${BATCH:-64}"
LOCI="${LOCI:-fullits its2}"
mkdir -p "$OUT"/{logs,models,preds}
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/logs/run_bert.log"; }

for L in $LOCI; do
  if [ -s "$OUT/models/bert_${L}.pt" ]; then
    log "MycoAI-BERT on $L: trained earlier, skipped (delete models/bert_${L}.pt to redo)"
  else
  log "training MycoAI-BERT on $L, $EPOCHS epochs, batch $BATCH"
  "$PY" "$KIT_DIR/03_train_mycoai.py" --arch BERT --epochs "$EPOCHS" --batch-size "$BATCH" --threads "$THREADS" \
    --fasta "$OUT/shared/shared_${L}_mycoai.fasta" --split "$OUT/shared/shared_split.tsv" \
    --out "$OUT/models/bert_${L}.pt" 2>&1 | tee "$OUT/logs/03_bert_${L}.log"
  fi
  for Q in "$Q_FULL" "$Q_ITS2"; do
    [ -s "$OUT/preds/bert_${L}__$(basename "$Q" .fasta).csv" ] && continue
    "$PY" "$KIT_DIR/04_classify.py" --model "$OUT/models/bert_${L}.pt" --threads "$THREADS" \
      --out "$OUT/preds/bert_${L}__$(basename "$Q" .fasta).csv" "$Q" \
      2>&1 | tail -2 | tee -a "$OUT/logs/04_classify.log"
  done
done
log "BERT done. Run collect_results.sh and send the zip."
