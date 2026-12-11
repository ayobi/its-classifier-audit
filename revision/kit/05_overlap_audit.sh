#!/bin/bash
# 05_overlap_audit.sh -- how close is each query to MycoAI's own training data?
# (Reviewer 1, point 2; Reviewer 4, points 3-4). run_all.sh starts it for you.
#
# Downloads the MycoAI data record (Zenodo 10946477, data.zip, about 918 MB; resumes an
# interrupted download), finds the training FASTA(s) inside, removes exact duplicates,
# and searches every query (full ITS and ITS2) against them in chunks, keeping each
# query's best hit and that hit's label.
#   nohup bash ~/revision_kit/05_overlap_audit.sh > ~/revision_work/overlap.out 2>&1 &
set -u
source "$(dirname "$0")/kit.conf"
cd "$WORKDIR" || exit 1
Q_FULL_ABS="$WORKDIR/$Q_FULL"; Q_ITS2_ABS="$WORKDIR/$Q_ITS2"
D="$OUT/overlap"; mkdir -p "$D" "$OUT/logs"; cd "$D" || exit 1
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/logs/05_overlap.log"; }
URL="https://zenodo.org/records/10946477/files/data.zip?download=1"

if [ ! -s data.zip ]; then
  [ -s data.zip.part ] && log "resuming the MycoAI data download ($(du -h data.zip.part | cut -f1) so far)" \
                       || log "downloading MycoAI data (Zenodo 10946477, about 918 MB)"
  for try in 1 2 3 4 5; do
    wget -c -q --tries=3 --timeout=60 -O data.zip.part "$URL"
    if unzip -tq data.zip.part >/dev/null 2>&1; then mv data.zip.part data.zip; break; fi
    log "  download attempt $try incomplete; retrying"; sleep 20
  done
  [ -s data.zip ] || { log "download failed; rerun this script to resume"; exit 1; }
fi
if [ ! -f mycoai_data/.unzipped ]; then
  rm -rf mycoai_data && unzip -q -o data.zip -d mycoai_data && touch mycoai_data/.unzipped
fi
find mycoai_data -type f ! -name .unzipped -printf "%s\t%p\n" | sort -k2 > mycoai_data_files.tsv
log "files in data.zip:"; tee -a "$OUT/logs/05_overlap.log" < mycoai_data_files.tsv

command -v vsearch >/dev/null 2>&1 || { log "vsearch not found: run 00_setup.sh, then rerun this"; exit 1; }
for f in "$Q_FULL_ABS" "$Q_ITS2_ABS"; do
  [ -s "$f" ] || { log "missing $f: run 00_setup.sh, then rerun this"; exit 1; }
done

mapfile -t TRAIN < <(find mycoai_data -type f \( -iname "*train*.fa*" \) | sort)
if [ "${#TRAIN[@]}" -eq 0 ]; then
  log "no file with 'train' in its name; edit TRAIN in this script using the list above"; exit 1
fi
log "training files used: ${TRAIN[*]}"
cat "${TRAIN[@]}" > train_all.fasta
log "training records: $(grep -c '^>' train_all.fasta)"

vsearch --fastx_uniques train_all.fasta --fastaout train_uniques.fasta --minuniquesize 1 \
  --threads "$THREADS" 2>> "$OUT/logs/05_overlap.log"
log "unique training sequences: $(grep -c '^>' train_uniques.fasta)"

# split into chunks of 750,000 sequences so the search fits in memory
rm -f chunk_*.fasta
awk -v n=750000 '/^>/{ if (c % n == 0) { f++; out = sprintf("chunk_%02d.fasta", f) } c++ } { print > out }' \
  train_uniques.fasta
for Q in full its2; do
  QF="$Q_FULL_ABS"; [ "$Q" = its2 ] && QF="$Q_ITS2_ABS"
  : > "hits_${Q}_all.tsv"
  for C in chunk_*.fasta; do
    log "searching $Q queries against $C"
    vsearch --usearch_global "$QF" --db "$C" --id 0.75 --maxaccepts 8 --maxrejects 64 \
      --strand both --threads "$THREADS" --userfields query+target+id+ql+tl \
      --userout "hits_${Q}_tmp.tsv" 2>> "$OUT/logs/05_overlap.log"
    cat "hits_${Q}_tmp.tsv" >> "hits_${Q}_all.tsv"
  done
  # best hit per query (highest identity)
  sort -t $'\t' -k1,1 -k3,3gr "hits_${Q}_all.tsv" | awk -F'\t' '!seen[$1]++' > "overlap_${Q}.tsv"
  log "$Q: $(wc -l < "overlap_${Q}.tsv") queries with a hit at >= 75% identity"
done
rm -f chunk_*.fasta hits_*_tmp.tsv
log "overlap audit done: overlap_full.tsv and overlap_its2.tsv (query, target header, identity, lengths)"
