#!/bin/bash
# hitac_refit.sh  --  usage:  bash hitac_refit.sh <reference.fasta> <queries.fasta> [more_queries.fasta ...]
#
# Does one full refit end to end:
#   1. adds the terminal semicolon to the reference headers if missing (idempotent)
#   2. clears any stale HiClass temp cache, which is what crashed the earlier run
#   3. fits, with a log
#   4. classifies each query file given, with a log
#
# Outputs are named <reference>__<queries>.tsv so nothing overwrites the old runs.
# Threads default to 4; override with  THREADS=8 bash hitac_refit.sh ...
# Run one of these at a time, not several at once.

set -u
set -o pipefail   # so a crash inside hitac-fit is not masked by tee
THREADS="${THREADS:-4}"

REF="$1"; shift
if [ ! -f "$REF" ]; then echo "no such reference: $REF"; exit 1; fi
if [ "$#" -lt 1 ]; then echo "give at least one query fasta"; exit 1; fi

BASE=$(basename "$REF" .fasta)
HREF="${BASE}_hitac.fasta"
CLF="${BASE}_hitac.pkl"

# ---- 1. headers
awk '/^>/ && !/;$/ { $0 = $0 ";" } 1' "$REF" > "$HREF"
BAD=$(grep '^>' "$HREF" | grep -c -v ';$')
DUP=$(grep -c ';;' "$HREF")
if [ "$BAD" != "0" ] || [ "$DUP" != "0" ]; then
  echo "STOP: header rewrite looks wrong ($BAD without a semicolon, $DUP doubled)"
  exit 1
fi
echo "reference: $HREF  ($(grep -c '^>' "$HREF") records)"

# ---- 2. stale cache
rm -rf hitac_tmp*

# ---- 3. fit
echo "fitting with $THREADS threads, log in ${BASE}_fit.log"
if ! hitac-fit --reference "$HREF" --classifier "$CLF" --threads "$THREADS" \
     2>&1 | tee "${BASE}_fit.log"; then
  echo "STOP: fit failed, see ${BASE}_fit.log"
  exit 1
fi
if [ ! -f "$CLF" ]; then echo "STOP: no classifier written"; exit 1; fi

# ---- 4. classify each query set
for Q in "$@"; do
  if [ ! -f "$Q" ]; then echo "skipping missing query file: $Q"; continue; fi
  QB=$(basename "$Q" .fasta)
  OUT="${BASE}__${QB}.tsv"
  echo "classifying $Q -> $OUT"
  hitac-classify --classifier "$CLF" --reads "$Q" --classification "$OUT" \
    2>&1 | tee "${BASE}__${QB}_classify.log"
  echo "  $(wc -l < "$OUT" | tr -d ' ') predictions"
  head -2 "$OUT" | sed 's/^/  /'
done

echo
echo "done. score these with score_matched.py as usual:"
for Q in "$@"; do
  QB=$(basename "$Q" .fasta)
  echo "  ${BASE}__${QB}.tsv"
done
