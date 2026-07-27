#!/bin/bash
# hitac_semicolon_check.sh  --  usage:  bash hitac_semicolon_check.sh <reference.fasta>
#
# 1. writes <reference>_hitac.fasta with a terminal semicolon on every header
# 2. verifies the rewrite did not change the record count or double the semicolon
# 3. fits HiTaC on a small taxonomically spread subsample and checks whether the
#    predicted genus strings are all present in the reference genus vocabulary
#
# The subsample fit takes a minute or two. It is a string-integrity test only:
# the queries are the training records, so accuracy is meaningless here.

REF="$1"
if [ -z "$REF" ] || [ ! -f "$REF" ]; then
  echo "usage: bash hitac_semicolon_check.sh <reference.fasta>"
  exit 1
fi

BASE=$(basename "$REF" .fasta)
OUT="${BASE}_hitac.fasta"
WORK="smoke_${BASE}"

# ---- 1. rewrite headers, idempotently (awk, because BSD sed dislikes nested addresses)
awk '/^>/ && !/;$/ { $0 = $0 ";" } 1' "$REF" > "$OUT"

# ---- 2. verify
IN_N=$(grep -c '^>' "$REF")
OUT_N=$(grep -c '^>' "$OUT")
DOUBLE=$(grep -c ';;' "$OUT")
NOSEMI=$(grep '^>' "$OUT" | grep -c -v ';$')
echo "records in:  $IN_N"
echo "records out: $OUT_N"
echo "headers still missing a terminal semicolon: $NOSEMI   (want 0)"
echo "lines with a doubled semicolon:             $DOUBLE   (want 0)"
echo "first two headers:"
grep -m2 '^>' "$OUT" | sed 's/^/  /'
if [ "$IN_N" != "$OUT_N" ] || [ "$NOSEMI" != "0" ] || [ "$DOUBLE" != "0" ]; then
  echo "STOP: rewrite looks wrong, not proceeding to the fit"
  exit 1
fi

# ---- 3. smoke test on a subsample spread across the whole file
if ! command -v hitac-fit > /dev/null 2>&1; then
  echo "hitac-fit not on PATH, skipping the fit"
  exit 0
fi

rm -rf "$WORK"; mkdir -p "$WORK"          # own directory so no tmp cache can collide
STEP=$(( IN_N / 200 )); [ "$STEP" -lt 1 ] && STEP=1
awk -v s="$STEP" '/^>/ { i++ } i % s == 1' "$OUT" > "$WORK/mini_ref.fasta"
echo "subsample: $(grep -c '^>' "$WORK/mini_ref.fasta") records, every ${STEP}th"

cd "$WORK" || exit 1
hitac-fit --reference mini_ref.fasta --classifier mini.pkl --threads 1 || exit 1
hitac-classify --classifier mini.pkl --reads mini_ref.fasta \
  --classification mini_pred.tsv || exit 1

# genus vocabulary of the reference vs of the predictions
grep '^>' ../"$OUT"      | sed 's/.*,g://; s/;$//' | sort -u > ref_genera.txt
cut -f2 mini_pred.tsv    | sed 's/.*,g://; s/;$//' | sort -u > pred_genera.txt
MISSING=$(comm -23 pred_genera.txt ref_genera.txt | wc -l | tr -d ' ')

echo
echo "first three predictions:"
head -3 mini_pred.tsv | sed 's/^/  /'
echo
echo "predicted genera absent from the reference vocabulary: $MISSING   (want 0)"
if [ "$MISSING" = "0" ]; then
  echo "PASS: genus labels survive the fit, go ahead and refit for real"
else
  echo "FAIL: still mangled, examples below"
  comm -23 pred_genera.txt ref_genera.txt | head -5 | sed 's/^/  /'
fi
