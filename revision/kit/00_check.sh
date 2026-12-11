#!/bin/bash
# 00_check.sh -- a quick look at what the kit will use (00_setup.sh does the real work).
source "$(dirname "$0")/kit.conf"
cd "$WORKDIR" || { echo "no working folder $WORKDIR: run 00_setup.sh first"; exit 1; }

echo "== machine: $(nproc) CPU threads, kit uses $THREADS"
free -g 2>/dev/null | sed -n 2p | awk '{print "  RAM (GB): total " $2 ", available " $7}'
df -h . | tail -1 | awk '{print "  disk free in the working folder: " $4}'
echo "  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset}"

echo "== tools"
for t in vsearch hitac-fit hitac-classify hitac-fit-filter ITSx; do
  printf "  %-16s %s\n" "$t" "$(command -v "$t" || echo MISSING)"
done
printf "  %-16s %s\n" "python (mycoai)" "$PY" "python (hitac)" "$HITAC_PY"

echo "== files in $WORKDIR"
for f in "$CLS_FULL" "$CLS_ITS2" "$MYCOAI_CNN" "$MYCOAI_BERT" "$Q_FULL" "$Q_ITS2" \
         "$T_FULL" "$T_ITS2" "$REF_FULL_ALIGN" "$MAP_FULL" "$REF_ITS2_ALIGN" "$MAP_ITS2" \
         "$REF_FULL_SINTAX" "$REF_ITS2_SINTAX" "$ARM_ITS2"; do
  if [ -s "$f" ]; then printf "  ok       %s\n" "$f"; else printf "  MISSING  %s\n" "$f"; fi
done
echo "  arms: $(ls arm*.fasta 2>/dev/null | tr '\n' ' ')"
