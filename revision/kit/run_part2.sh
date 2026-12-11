#!/bin/bash
# run_part2.sh -- kit part 2: redesigned perturbation arms and the ITS1 run.
#   nohup bash ~/revision_kit/run_part2.sh > ~/revision_work/part2.out 2>&1 &
# Needs part 1's outputs (run_all.sh runs both in order). About 1 to 2 hours with a GPU,
# 4 to 6 on CPU threads alone, most of it MycoAI-BERT inference.
set -u
source "$(dirname "$0")/kit.conf"
cd "$WORKDIR" || exit 1
mkdir -p "$OUT/arms" "$OUT/its1" "$OUT/logs"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/logs/run_part2.log"; }
ITSX="${ITSX:-ITSx}"

log "1/6 ITSx boundaries for the queries (labels the masking windows ITS1 / 5.8S / ITS2)"
if command -v "$ITSX" >/dev/null 2>&1 && [ ! -s "$OUT/its1/q.positions.txt" ]; then
  "$ITSX" -i "$Q_FULL" -o "$OUT/its1/q" -t F --cpu "$THREADS" --save_regions ITS1,5.8S,ITS2 \
    --preserve T --graphical F > "$OUT/logs/08_itsx_queries.log" 2>&1
fi

log "2/6 building the arms"
[ -s "$OUT/arms/arms_all.fasta" ] && [ -s "$OUT/arms/lineage.tsv" ] || \
"$PY" "$KIT_DIR/06_build_arms.py" --full "$Q_FULL" --its2 "$ARM_ITS2" --truth "$T_FULL" \
  --classification "$CLS_FULL" --positions "$OUT/its1/q.positions.txt" --outdir "$OUT/arms" \
  2>&1 | tee "$OUT/logs/06_build_arms.log"

log "3/6 every method on every arm"
bash "$KIT_DIR/07_run_arms.sh"

log "4/6 the ITS1 protocol"
bash "$KIT_DIR/08_its1_protocol.sh"

log "5/6 HiTaC's confidence filter at both loci (Reviewer 3, Reviewer 4 point 11, Reviewer 1 point 6)"
if command -v hitac-fit-filter >/dev/null 2>&1; then
  D="$OUT/hitac_filter"; mkdir -p "$D"
  for L in fullits its2; do
    Q="$Q_FULL"; [ "$L" = its2 ] && Q="$Q_ITS2"
    QB="$(basename "$Q" .fasta)"
    REFH="$OUT/hitac/shared_${L}_sintax_hitac.fasta"
    CTSV="$OUT/hitac/shared_${L}_sintax__${QB}.tsv"
    if [ ! -s "$REFH" ] || [ ! -s "$CTSV" ]; then log "  missing $REFH or $CTSV (run part 1 first)"; continue; fi
    [ -s "$D/hitac_conf_${L}.tsv" ] && continue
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
[ -s "$OUT/scores/cnn__pilot_queries.tsv" ] || \
"$PY" "$KIT_DIR/10_mycoai_scores.py" --model "$MYCOAI_CNN" --ref "$REF_FULL_ALIGN" \
  --threads "$THREADS" --out "$OUT/scores/cnn" "$Q_FULL" "$Q_ITS2" 2>&1 | grep "\[" 
[ -s "$OUT/scores/bert__pilot_queries.tsv" ] || \
"$PY" "$KIT_DIR/10_mycoai_scores.py" --model "$MYCOAI_BERT" --ref "$REF_FULL_ALIGN" \
  --threads "$THREADS" --out "$OUT/scores/bert" "$Q_FULL" "$Q_ITS2" 2>&1 | grep "\["

log "part 2 done. Run collect_results.sh and send the zip."
