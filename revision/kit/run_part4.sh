#!/usr/bin/env bash
# run_part4.sh -- HiTaC's confidence filter fitted to the paper's own references
# (Table 1 setting: the twenty-per-genus full-ITS and ITS2 references), so HiTaC gets a
# novelty AUROC, a risk-coverage curve and conformal counts alongside the other methods.
# Part 2 fitted the filter to the smaller identical-record references, which lack 613
# genera; this repeats it where Table 1's HiTaC was fitted. About 3-4 hours on CPU.
#   nohup bash ~/revision_kit/run_part4.sh > ~/revision_work/part4.out 2>&1 &
set -u
source "$(dirname "$0")/kit.conf"
cd "$WORKDIR" || exit 1
mkdir -p "$OUT/logs"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/logs/run_part4.log"; }

log "1/1 HiTaC's confidence filter on the paper's references, both loci"
if ! command -v hitac-fit-filter >/dev/null 2>&1; then
  log "  hitac-fit-filter not found (run 00_setup.sh); nothing done"; exit 1
fi
D="$OUT/hitac_filter_paper"; mkdir -p "$D"
for L in fullits its2; do
  if [ "$L" = fullits ]; then BASE="${REF_FULL_SINTAX%.fasta}"; Q="$Q_FULL"
  else BASE="${REF_ITS2_SINTAX%.fasta}"; Q="$Q_ITS2"; fi
  QB="$(basename "$Q" .fasta)"
  REFH="$OUT/hitac/${BASE}_hitac.fasta"
  CTSV="$OUT/hitac/${BASE}__${QB}.tsv"
  if [ ! -s "$REFH" ] || [ ! -s "$CTSV" ]; then log "  missing $REFH or $CTSV (run part 1 first)"; continue; fi
  if [ -s "$D/hitac_conf_${L}.tsv" ]; then log "  $L: done earlier, skipped"; continue; fi
  log "  $L: fitting the filter to $(basename "$REFH")"
  [ -s "$D/filter_${L}.pkl" ] || hitac-fit-filter --reference "$REFH" --filter "$D/filter_${L}.pkl" \
    --threads "$THREADS" > "$OUT/logs/16_fit_filter_paper_${L}.log" 2>&1
  "$HITAC_PY" "$KIT_DIR/09_hitac_filter_scores.py" --filter "$D/filter_${L}.pkl" --reads "$Q" \
    --classification "$CTSV" --out "$D/hitac_conf_${L}.tsv" --threads "$THREADS" 2>&1 | tail -1
done
log "part 4 done"
bash "$KIT_DIR/collect_results.sh" > /dev/null 2>&1 && log "all done: send $WORKDIR/revision_results.zip"
