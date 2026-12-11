#!/bin/bash
# run_part1.sh -- kit part 1, everything except the long BERT training, in order.
# Run after 00_setup.sh (run_all.sh calls it for you):
#   nohup bash ~/revision_kit/run_part1.sh > ~/revision_work/part1.out 2>&1 &
set -u
source "$(dirname "$0")/kit.conf"
cd "$WORKDIR" || exit 1
mkdir -p "$OUT"/{logs,token,hits,sintax,hitac,shared,models,preds}
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/logs/run_part1.log"; }

# ---- preflight: stop now rather than write half-empty outputs
MISS=()
for f in "$CLS_FULL" "$MYCOAI_CNN" "$MYCOAI_BERT" "$Q_FULL" "$Q_ITS2" "$T_FULL" "$T_ITS2" \
         "$REF_FULL_ALIGN" "$MAP_FULL" "$REF_ITS2_ALIGN" "$MAP_ITS2" "$REF_FULL_SINTAX" \
         "$REF_ITS2_SINTAX" "$ARM_ITS2"; do
  [ -s "$f" ] || MISS+=("$f")
done
for t in vsearch hitac-fit hitac-classify; do command -v "$t" >/dev/null 2>&1 || MISS+=("tool $t"); done
if [ "${#MISS[@]}" -gt 0 ]; then
  log "missing: ${MISS[*]}"; log "run 00_setup.sh first"; exit 1
fi

HITAC_SH="$KIT_DIR/hitac_refit.sh"

log "0/7 versions and hardware -> logs/versions.txt"
{
  echo "date: $(date '+%F %T')  host: $(hostname)  cpu threads: $(nproc)  kit threads: $THREADS"
  free -g | sed -n 2p | awk '{print "RAM GB: " $2}'
  echo "vsearch: $(vsearch --version 2>&1 | head -1)"
  echo "ITSx: $(ITSx --help 2>&1 | grep -i -m1 version || echo 'not found')"
  "$HITAC_PY" -c "import importlib.metadata as m; print('hitac', m.version('hitac'), '| hiclass', m.version('hiclass'), '| scikit-learn', m.version('scikit-learn'))" 2>&1 | tail -1
  "$PY" -c "
import importlib.metadata as m, torch, platform
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'
print('python', platform.python_version(), '| mycoai-its', m.version('mycoai-its'), '| torch', torch.__version__, '| cuda', torch.version.cuda, '| gpu', gpu)
" 2>&1 | tail -1
} > "$OUT/logs/versions.txt"
cat "$OUT/logs/versions.txt"

done_already() { log "    $1: done earlier, skipped (delete its output to redo it)"; }

log "1/7 token-window check on the released BERT (Reviewer 4, point 8)"
if [ -s "$OUT/token/token_window_summary.tsv" ]; then done_already "token check"; else
"$PY" "$KIT_DIR/01_token_window.py" --model "$MYCOAI_BERT" --its2 "$ARM_ITS2" \
  --out "$OUT/token/token_window" arm*.fasta "$Q_FULL" "$Q_ITS2" \
  2>&1 | tee "$OUT/logs/01_token_window.log"
fi

log "2/7 alignment and SINTAX: same locus (reproduction check) and across loci (Reviewer 3, points 3-4)"
aln() {  # aln QUERIES REFERENCE OUT
  [ -s "$3" ] && return 0
  vsearch --usearch_global "$1" --db "$2" --id 0.5 --maxaccepts 1 --top_hits_only --strand both \
    --threads "$THREADS" --userfields query+target+id --userout "$3" 2>> "$OUT/logs/02_vsearch.log"
}
stx() {  # stx QUERIES REFERENCE OUT
  [ -s "$3" ] && return 0
  vsearch --sintax "$1" --db "$2" --tabbedout "$3" --sintax_cutoff 0.8 --strand both \
    --threads "$THREADS" 2>> "$OUT/logs/02_vsearch.log"
}
aln "$Q_FULL" "$REF_FULL_ALIGN" "$OUT/hits/fullq__fullref.hits"
aln "$Q_ITS2" "$REF_ITS2_ALIGN" "$OUT/hits/its2q__its2ref.hits"
aln "$Q_ITS2" "$REF_FULL_ALIGN" "$OUT/hits/its2q__fullref.hits"
aln "$Q_FULL" "$REF_ITS2_ALIGN" "$OUT/hits/fullq__its2ref.hits"
stx "$Q_FULL" "$REF_FULL_SINTAX" "$OUT/sintax/fullq__fullref.tsv"
stx "$Q_ITS2" "$REF_ITS2_SINTAX" "$OUT/sintax/its2q__its2ref.tsv"
stx "$Q_ITS2" "$REF_FULL_SINTAX" "$OUT/sintax/its2q__fullref.tsv"
stx "$Q_FULL" "$REF_ITS2_SINTAX" "$OUT/sintax/fullq__its2ref.tsv"
cp "$MAP_FULL" "$OUT/hits/map_fullref.tsv"
cp "$MAP_ITS2" "$OUT/hits/map_its2ref.tsv"
log "    hits: $(wc -l < "$OUT/hits/its2q__fullref.hits") ITS2 queries on the full-ITS reference, $(wc -l < "$OUT/hits/fullq__its2ref.hits") full-ITS queries on the ITS2 reference"

log "3/7 references with identical records at both loci (Reviewer 1, point 3)"
if [ -s "$OUT/shared/shared_its2_mycoai.fasta" ] && [ -s "$OUT/shared/shared_split.tsv" ]; then
  done_already "identical-record references"; else
"$PY" "$KIT_DIR/02_shared_refs.py" --full-sintax "$REF_FULL_SINTAX" \
  --its2-sintax "$REF_ITS2_SINTAX" --classification "$CLS_FULL" --outdir "$OUT/shared" \
  2>&1 | tee "$OUT/logs/02_shared_refs.log"
fi

log "4/7 HiTaC: refits on the paper's two references (reproduction check), then on the identical records"
(
  cd "$OUT/hitac" || exit 1
  for REF in "$WORKDIR/$REF_FULL_SINTAX" "$WORKDIR/$REF_ITS2_SINTAX" \
             "$OUT/shared/shared_fullits_sintax.fasta" "$OUT/shared/shared_its2_sintax.fasta"; do
    B="$(basename "$REF" .fasta)"
    if [ -s "${B}_hitac.pkl" ] && [ -s "${B}__fullits_queries.tsv" ] && [ -s "${B}__pilot_queries.tsv" ]; then
      echo "    HiTaC on $B: done earlier, skipped"; continue
    fi
    THREADS="$THREADS" bash "$HITAC_SH" "$REF" "$WORKDIR/$Q_FULL" "$WORKDIR/$Q_ITS2"
  done
) 2>&1 | tee "$OUT/logs/04_hitac.log"

log "5/7 reproduction check against the published per-query results"
"$PY" "$KIT_DIR/11_repro_check.py" --out-dir "$OUT" --ref-data "$KIT_DIR/ref_data" \
  2>&1 | tee "$OUT/logs/11_repro_check.log"

log "6/7 MycoAI-CNN retrained on the identical records at each locus"
for L in fullits its2; do
  if [ -s "$OUT/models/cnn_${L}.pt" ]; then done_already "CNN training at $L"; else
  "$PY" "$KIT_DIR/03_train_mycoai.py" --arch CNN --threads "$THREADS" \
    --fasta "$OUT/shared/shared_${L}_mycoai.fasta" --split "$OUT/shared/shared_split.tsv" \
    --out "$OUT/models/cnn_${L}.pt" 2>&1 | tee "$OUT/logs/03_cnn_${L}.log"
  fi
  for Q in "$Q_FULL" "$Q_ITS2"; do
    [ -s "$OUT/preds/cnn_${L}__$(basename "$Q" .fasta).csv" ] && continue
    "$PY" "$KIT_DIR/04_classify.py" --model "$OUT/models/cnn_${L}.pt" --threads "$THREADS" \
      --out "$OUT/preds/cnn_${L}__$(basename "$Q" .fasta).csv" "$Q" \
      2>&1 | tail -2 | tee -a "$OUT/logs/04_classify.log"
  done
done

log "7/7 MycoAI-BERT benchmark: projected training time on this machine"
[ -s "$OUT/models/bert_fullits_benchmark.json" ] || \
"$PY" "$KIT_DIR/03_train_mycoai.py" --arch BERT --benchmark --batch-size "${BATCH:-64}" --threads "$THREADS" \
  --fasta "$OUT/shared/shared_fullits_mycoai.fasta" --split "$OUT/shared/shared_split.tsv" \
  --out "$OUT/models/bert_fullits.pt" 2>&1 | tee "$OUT/logs/03_bert_benchmark.log"

log "part 1 done"
