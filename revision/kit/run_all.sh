#!/bin/bash
# run_all.sh -- the whole kit in one go, after 00_setup.sh:
#   cd ~/revision_work && nohup bash ~/revision_kit/run_all.sh > run_all.out 2>&1 &
#
#   overlap audit ............ in the background from the start (overlap.out)
#   part 1 ................... part1.out; a first revision_results.zip when it ends
#   BERT retraining .......... bert.out, if the benchmark projects <= BERT_MAX_HOURS
#                              (default 24) per model; otherwise skipped, see README
#   part 2 ................... part2.out
#   part 3 ................... part3.out (matched references, labels, test sets, extra sets)
#   revision_results.zip ..... refreshed after parts 1, 2 and 3
# Progress at a glance:  tail ~/revision_work/run_all.out
set -u
source "$(dirname "$0")/kit.conf"
cd "$WORKDIR" || exit 1
mkdir -p "$OUT/logs"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/logs/run_all.log"; }

if [ -s "$OUT/overlap/overlap_full.tsv" ] && [ -s "$OUT/overlap/overlap_its2.tsv" ]; then
  log "overlap audit: done earlier, skipped"
  OVR_PID=""
else
  log "overlap audit started in the background (overlap.out)"
  bash "$KIT_DIR/05_overlap_audit.sh" > "$WORKDIR/overlap.out" 2>&1 &
  OVR_PID=$!
fi

log "part 1 started (part1.out; steps finished earlier are skipped)"
bash "$KIT_DIR/run_part1.sh" >> "$WORKDIR/part1.out" 2>&1
log "part 1 finished; $(grep -c '' "$OUT/logs/run_part1.log") log lines. Reproduction check:"
[ -s "$OUT/repro_check.txt" ] && sed 's/^/    /' "$OUT/repro_check.txt" | tee -a "$OUT/logs/run_all.log"
bash "$KIT_DIR/collect_results.sh" > /dev/null 2>&1 && log "a first revision_results.zip is ready (part 1)"

BJ="$OUT/models/bert_fullits_benchmark.json"
if [ ! -s "$BJ" ] && [ -s "$OUT/shared/shared_fullits_mycoai.fasta" ]; then
  log "the BERT benchmark gave no result at batch ${BATCH:-64} (usually out of memory); retrying at batch 32"
  "$PY" "$KIT_DIR/03_train_mycoai.py" --arch BERT --benchmark --batch-size 32 --threads "$THREADS" \
    --fasta "$OUT/shared/shared_fullits_mycoai.fasta" --split "$OUT/shared/shared_split.tsv" \
    --out "$OUT/models/bert_fullits.pt" >> "$WORKDIR/part1.out" 2>&1 && export BATCH=32
fi
H="$("$PY" -c "import json,sys; print(round(json.load(open(sys.argv[1]))['projected_hours_total'], 1))" "$BJ" 2>/dev/null || true)"
if [ -n "$H" ] && "$PY" -c "import sys; sys.exit(0 if float(sys.argv[1]) <= float(sys.argv[2]) else 1)" \
     "$H" "${BERT_MAX_HOURS:-24}"; then
  log "BERT retraining started, projected about $H h per model (bert.out)"
  bash "$KIT_DIR/run_bert.sh" >> "$WORKDIR/bert.out" 2>&1
  log "BERT retraining finished"
else
  log "BERT retraining not started: projected ${H:-unknown} h per model (see README)"
fi

log "part 2 started (part2.out)"
bash "$KIT_DIR/run_part2.sh" >> "$WORKDIR/part2.out" 2>&1
log "part 2 finished"
bash "$KIT_DIR/collect_results.sh" > /dev/null 2>&1 && log "revision_results.zip refreshed (parts 1-2)"

log "part 3 started (part3.out)"
bash "$KIT_DIR/run_part3.sh" >> "$WORKDIR/part3.out" 2>&1
log "part 3 finished"

if [ -n "$OVR_PID" ]; then
  kill -0 "$OVR_PID" 2>/dev/null && log "waiting for the overlap audit"
  wait "$OVR_PID"
fi
bash "$KIT_DIR/collect_results.sh" 2>&1 | tail -1 | tee -a "$OUT/logs/run_all.log"
log "all done: send $WORKDIR/revision_results.zip"
