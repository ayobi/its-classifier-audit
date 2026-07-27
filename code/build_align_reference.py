#!/usr/bin/env python3
"""
build_align_reference.py -- build an alignment reference that mirrors the
classifier's training label space, so alignment and the classifier can be
compared on identical queries with identical taxonomic knowledge available.

  python build_align_reference.py \
      --classification ~/unite2024/unite2024ITS.classification \
      --fasta ~/unite2024/unite2024ITS.fasta \
      --genus-file ~/mycoai_taxa/genus.txt \
      --exclude-ids fullits_truth.tsv \
      --max-per-genus 20

Reference membership rule: a record is included iff its genus lies in the
classifier's genus label space AND it is not one of the query records. This makes
leakage control automatic and symmetric --
  * seen-genus queries have same-genus references available, mirroring the
    classifier having been trained on that genus;
  * novel-genus queries have none, because a genus outside the label space is by
    construction outside the reference.
Capping at N per genus keeps every genus represented while bounding size and
memory; family-level placement depends on having same-family relatives, not on
strain-level depth, so a modest cap costs little for the family comparison.
Raise --max-per-genus (0 = unlimited) as a sensitivity check if RAM allows.

Writes align_ref.fasta and align_ref_map.tsv (target id -> genus, family).
stdlib only.
"""
import argparse, csv, sys
from collections import Counter

RANKS = ["phylum", "class", "order", "family", "genus"]


def clean(x):
    x = (x or "").strip()
    if len(x) > 3 and x[1:3] == "__":
        x = x[3:]
    return x


_BAD = ("unidentified", "incertae", "metagenome", "environmental", "uncultured",
        "unclassified", "unknown", "_sp", "sp.", "group", "clade", "lineage")


def is_real(x):
    if not x:
        return False
    xl = x.lower()
    return (not any(b in xl for b in _BAD)) and x[0].isalpha() and x[0].isupper()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classification", required=True)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--genus-file", required=True)
    ap.add_argument("--exclude-ids", required=True,
                    help="TSV with orig_id column (the query truth table)")
    ap.add_argument("--max-per-genus", type=int, default=20,
                    help="0 = unlimited")
    ap.add_argument("--out-fasta", default="align_ref.fasta")
    ap.add_argument("--out-map", default="align_ref_map.tsv")
    args = ap.parse_args()

    genus_set = set()
    with open(args.genus_file) as f:
        for line in f:
            v = clean(line)
            if v:
                genus_set.add(v.lower())

    excl = set()
    with open(args.exclude_ids) as f:
        rd = csv.DictReader(f, delimiter="\t")
        if "orig_id" not in (rd.fieldnames or []):
            sys.exit("[error] --exclude-ids file has no orig_id column")
        for r in rd:
            v = (r["orig_id"] or "").strip()
            if v:
                excl.add(v)
    sys.stderr.write(f"[load] {len(genus_set)} label-space genera | "
                     f"excluding {len(excl)} query records\n")

    keep = {}
    per_genus = Counter()
    with open(args.classification) as f:
        rd = csv.reader(f, delimiter="\t")
        hdr = [h.strip().lower() for h in next(rd)]
        try:
            gc, fc = hdr.index("genus"), hdr.index("family")
        except ValueError:
            sys.exit(f"[error] header lacks genus/family: {hdr}")
        for row in rd:
            if len(row) <= max(gc, fc):
                continue
            sid = row[0].strip().split("|")[0]
            if sid in excl:
                continue
            g, fam = clean(row[gc]), clean(row[fc])
            if not is_real(g) or not is_real(fam):
                continue
            if g.lower() not in genus_set:
                continue
            if args.max_per_genus and per_genus[g] >= args.max_per_genus:
                continue
            per_genus[g] += 1
            keep[sid] = (g, fam)
    sys.stderr.write(f"[select] {len(keep)} reference records across "
                     f"{len(per_genus)} genera "
                     f"(cap {args.max_per_genus or 'none'}/genus)\n")

    written = 0
    with open(args.fasta) as fin, open(args.out_fasta, "w") as fout:
        cur, keepit, buf = None, False, []
        def flush():
            nonlocal written
            if keepit and cur and buf:
                fout.write(f">{cur}\n{''.join(buf)}\n")
                written += 1
        for line in fin:
            if line.startswith(">"):
                flush()
                cur = line[1:].strip().split()[0].split("|")[0]
                keepit = cur in keep
                buf = []
            elif keepit:
                buf.append(line.strip())
        flush()

    with open(args.out_map, "w") as m:
        m.write("target\tgenus\tfamily\n")
        for sid, (g, fam) in keep.items():
            m.write(f"{sid}\t{g}\t{fam}\n")

    print(f"[out] {written} sequences -> {args.out_fasta}")
    print(f"[out] target->taxon map   -> {args.out_map}")
    miss = len(keep) - written
    if miss:
        sys.stderr.write(f"[warn] {miss} selected records had no FASTA entry\n")
    print("\nnext:\n"
          f"  vsearch --usearch_global <queries.fasta> --db {args.out_fasta} \\\n"
          "    --id 0.5 --maxaccepts 1 --top_hits_only --strand both --threads 4 \\\n"
          "    --userfields query+target+id --userout fullits_align.hits")


if __name__ == "__main__":
    main()
