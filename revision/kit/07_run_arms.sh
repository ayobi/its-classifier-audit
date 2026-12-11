#!/bin/bash
# 07_run_arms.sh -- every method on every redesigned arm (Reviewer 4 point 6 asks for the
# classical methods on the same perturbations). About 2 hours, mostly MycoAI-BERT.
set -u
source "$(dirname "$0")/kit.conf"
cd "$WORKDIR" || exit 1
A="$OUT/arms"; FA="$A/arms_all.fasta"
mkdir -p "$OUT/logs"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/logs/07_run_arms.log"; }
[ -s "$FA" ] || { log "no $FA; run 06_build_arms.py first"; exit 1; }
log "$(grep -c '^>' "$FA") arm sequences"

log "released MycoAI-CNN"
[ -s "$A/arms_cnn.csv" ] || "$PY" "$KIT_DIR/04_classify.py" --model "$MYCOAI_CNN" --threads "$THREADS" --out "$A/arms_cnn.csv" "$FA" 2>&1 | tail -1
log "best-hit alignment, full-ITS reference"
[ -s "$A/arms_align.hits" ] || vsearch --usearch_global "$FA" --db "$REF_FULL_ALIGN" --id 0.5 --maxaccepts 1 --top_hits_only \
  --strand both --threads "$THREADS" --userfields query+target+id --userout "$A/arms_align.hits" \
  2>> "$OUT/logs/07_vsearch.log"
cp "$MAP_FULL" "$A/map_fullref.tsv"
log "SINTAX, full-ITS reference"
[ -s "$A/arms_sintax.tsv" ] || vsearch --sintax "$FA" --db "$REF_FULL_SINTAX" --tabbedout "$A/arms_sintax.tsv" --sintax_cutoff 0.8 \
  --strand both --threads "$THREADS" 2>> "$OUT/logs/07_vsearch.log"

CLF="$(ls "$OUT/hitac/align_ref_sintax_hitac.pkl" "$OUT/hitac/shared_fullits_sintax_hitac.pkl" 2>/dev/null | head -1)"
if [ -s "$A/arms_hitac.tsv" ]; then
  log "HiTaC on the arms: done earlier, skipped"
elif [ -n "$CLF" ] && command -v hitac-classify >/dev/null 2>&1; then
  log "HiTaC, full-ITS fit ($CLF)"
  hitac-classify --classifier "$CLF" --reads "$FA" --classification "$A/arms_hitac.tsv" \
    > "$OUT/logs/07_hitac.log" 2>&1
  echo "$CLF" > "$A/arms_hitac_classifier.txt"
else
  log "no full-ITS HiTaC classifier found; skipping HiTaC on the arms"
fi

log "released MycoAI-BERT (the slow one)"
[ -s "$A/arms_bert.csv" ] || "$PY" "$KIT_DIR/04_classify.py" --model "$MYCOAI_BERT" --threads "$THREADS" --out "$A/arms_bert.csv" "$FA" 2>&1 | tail -1
log "arms done"
