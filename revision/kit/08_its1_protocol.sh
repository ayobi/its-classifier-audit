#!/bin/bash
# 08_its1_protocol.sh -- the same audit at a second locus, ITS1 (Reviewer 4 point 15).
# ITSx extracts ITS1 from the full-ITS queries and from the 20-per-genus reference; then
# alignment, SINTAX and HiTaC are run with an ITS1 reference, and the released MycoAI
# models on the ITS1 queries. ITSx on the reference takes the longest (roughly 30-60 min).
set -u
source "$(dirname "$0")/kit.conf"
cd "$WORKDIR" || exit 1
D="$OUT/its1"; mkdir -p "$D" "$OUT/logs"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/logs/08_its1.log"; }
ITSX="${ITSX:-ITSx}"
command -v "$ITSX" >/dev/null 2>&1 || { log "ITSx not found (set ITSX=/path/to/ITSx); skipping"; exit 0; }

if [ ! -s "$D/q.ITS1.fasta" ]; then
  log "ITSx on the full-ITS queries"
  "$ITSX" -i "$Q_FULL" -o "$D/q" -t F --cpu "$THREADS" --save_regions ITS1,5.8S,ITS2 \
    --preserve T --graphical F > "$OUT/logs/08_itsx_queries.log" 2>&1
fi
if [ ! -s "$D/ref.ITS1.fasta" ]; then
  log "ITSx on the full-ITS reference"
  "$ITSX" -i "$REF_FULL_ALIGN" -o "$D/ref" -t F --cpu "$THREADS" --save_regions ITS1 \
    --preserve T --graphical F > "$OUT/logs/08_itsx_ref.log" 2>&1
fi
log "ITS1 extracted for $(grep -c '^>' "$D/q.ITS1.fasta") queries and $(grep -c '^>' "$D/ref.ITS1.fasta") reference records"

# SINTAX/HiTaC headers for the ITS1 reference, taken from the full-ITS SINTAX reference
"$PY" - "$REF_FULL_SINTAX" "$D/ref.ITS1.fasta" "$D/its1_ref_sintax.fasta" <<'EOF'
import sys
hdr = {}
for line in open(sys.argv[1]):
    if line.startswith(">"):
        h = line[1:].strip()
        hdr[h.split(";")[0].split()[0]] = h
out, n, cur = open(sys.argv[3], "w"), 0, None
for line in open(sys.argv[2]):
    if line.startswith(">"):
        rid = line[1:].strip().split()[0].split("|")[0].split(";")[0]
        cur = hdr.get(rid)
        if cur:
            out.write(f">{cur}\n"); n += 1
    elif cur:
        out.write(line)
print(f"[its1] {n} reference records with SINTAX headers")
EOF

log "alignment and SINTAX at ITS1"
[ -s "$D/its1_align.hits" ] || vsearch --usearch_global "$D/q.ITS1.fasta" --db "$D/ref.ITS1.fasta" --id 0.5 --maxaccepts 1 \
  --top_hits_only --strand both --threads "$THREADS" --userfields query+target+id \
  --userout "$D/its1_align.hits" 2>> "$OUT/logs/08_vsearch.log"
cp "$MAP_FULL" "$D/map_fullref.tsv"
[ -s "$D/its1_sintax.tsv" ] || vsearch --sintax "$D/q.ITS1.fasta" --db "$D/its1_ref_sintax.fasta" --tabbedout "$D/its1_sintax.tsv" \
  --sintax_cutoff 0.8 --strand both --threads "$THREADS" 2>> "$OUT/logs/08_vsearch.log"

HITAC_SH="$(ls hitac_refit.sh code/hitac_refit.sh 2>/dev/null | head -1)"
[ -z "$HITAC_SH" ] && HITAC_SH="$KIT_DIR/hitac_refit.sh"
HITAC_SH="$(cd "$(dirname "$HITAC_SH")" && pwd)/$(basename "$HITAC_SH")"
log "HiTaC fitted at ITS1 (about 10 min)"
[ -s "$D/its1_ref_sintax__q.ITS1.tsv" ] || \
( cd "$D" && THREADS="$THREADS" bash "$HITAC_SH" its1_ref_sintax.fasta q.ITS1.fasta ) \
  > "$OUT/logs/08_hitac.log" 2>&1

log "released MycoAI models on ITS1"
[ -s "$D/its1_cnn.csv" ] || "$PY" "$KIT_DIR/04_classify.py" --model "$MYCOAI_CNN" --threads "$THREADS" --out "$D/its1_cnn.csv" "$D/q.ITS1.fasta" 2>&1 | tail -1
[ -s "$D/its1_bert.csv" ] || "$PY" "$KIT_DIR/04_classify.py" --model "$MYCOAI_BERT" --threads "$THREADS" --out "$D/its1_bert.csv" "$D/q.ITS1.fasta" 2>&1 | tail -1
log "ITS1 protocol done"
