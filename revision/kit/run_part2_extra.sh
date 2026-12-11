#!/bin/bash
# run_part2_extra.sh -- steps 5 and 6 of kit part 2 only: HiTaC's confidence filter and the
# extra MycoAI scores. For a part 2 run started before these steps existed.
#   nohup bash ~/revision_kit/run_part2_extra.sh > part2_extra.out 2>&1 &
set -u
source "$(dirname "$0")/kit.conf"
cd "$WORKDIR" || exit 1
mkdir -p "$OUT/arms" "$OUT/its1" "$OUT/logs"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/logs/run_part2.log"; }
ITSX="${ITSX:-ITSx}"

log "5/6 HiTaC's confidence filter at both loci (Reviewer 3, Reviewer 4 point 11, Reviewer 1 point 6)"
if command -v hitac-fit-filter >/dev/null 2>&1; then
  D="$OUT/hitac_filter"; mkdir -p "$D"
  for L in fullits its2; do
    Q="$Q_FULL"; [ "$L" = its2 ] && Q="$Q_ITS2"
    QB="$(basename "$Q" .fasta)"
    REFH="$OUT/hitac/shared_${L}_sintax_hitac.fasta"
    CTSV="$OUT/hitac/shared_${L}_sintax__${QB}.tsv"
    if [ ! -s "$REFH" ] || [ ! -s "$CTSV" ]; then log "  missing $REFH or $CTSV (run part 1 first)"; continue; fi
    [ -s "$D/filter_${L}.pkl" ] || hitac-fit-filter --reference "$REFH" --filter "$D/filter_${L}.pkl" \
      --threads "$THREADS" > "$OUT/logs/09_fit_filter_${L}.log" 2>&1
    "$HITAC_PY" "$KIT_DIR/09_hitac_filter_scores.py" --filter "$D/filter_${L}.pkl" --reads "$Q" \
      --classification "$CTSV" --out "$D/hitac_conf_${L}.tsv" --threads "$THREADS" 2>&1 | tail -1
  done
else
  log "  hitac-fit-filter not found; skipping"
fi

log "6/6 other uncertainty scores for the released MycoAI models (Reviewer 4 points 11-12)"
mkdir -p "$OUT/scores"
"$PY" "$KIT_DIR/10_mycoai_scores.py" --model "$MYCOAI_CNN" --ref "$REF_FULL_ALIGN" \
  --threads "$THREADS" --out "$OUT/scores/cnn" "$Q_FULL" "$Q_ITS2" 2>&1 | grep "\[" 
"$PY" "$KIT_DIR/10_mycoai_scores.py" --model "$MYCOAI_BERT" --ref "$REF_FULL_ALIGN" \
  --threads "$THREADS" --out "$OUT/scores/bert" "$Q_FULL" "$Q_ITS2" 2>&1 | grep "\["

log "extra steps done. Run collect_results.sh and send the zip."
