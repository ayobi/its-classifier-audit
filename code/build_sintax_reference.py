#!/usr/bin/env python3
"""
build_sintax_reference.py -- rewrite an existing reference FASTA with SINTAX-style
taxonomy headers, so SINTAX can be run on exactly the same reference used for the
best-hit alignment arm.

  python build_sintax_reference.py \
      --classification ~/unite2024/unite2024ITS.classification \
      --fasta align_ref.fasta \
      --out align_ref_sintax.fasta

Input FASTA headers are bare record ids (as written by build_align_reference.py).
Output headers take the form

  >UDB0562144;tax=d:Fungi,p:Basidiomycota,c:Agaricomycetes,o:Agaricales,f:Inocybaceae,g:Inocybe

Records whose lineage cannot be completed to genus are dropped and counted, since
SINTAX bootstraps over the ranks present in the reference.

stdlib only.
"""
import argparse, csv, sys

RANKS = [("d", "kingdom"), ("p", "phylum"), ("c", "class"),
         ("o", "order"), ("f", "family"), ("g", "genus")]

_BAD = ("unidentified", "incertae", "metagenome", "environmental", "uncultured",
        "unclassified", "unknown", "sp.", "group", "clade", "lineage")


def clean(x):
    x = (x or "").strip()
    if len(x) > 3 and x[1:3] == "__":
        x = x[3:]
    return x.replace(",", "_").replace(";", "_").replace(" ", "_")


def usable(x):
    if not x:
        return False
    xl = x.lower()
    return (not any(b in xl for b in _BAD)) and x[0].isalpha()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classification", required=True)
    ap.add_argument("--fasta", required=True,
                    help="reference FASTA with bare-id headers")
    ap.add_argument("--out", default="align_ref_sintax.fasta")
    args = ap.parse_args()

    wanted = set()
    with open(args.fasta) as f:
        for line in f:
            if line.startswith(">"):
                wanted.add(line[1:].strip().split()[0].split(";")[0])
    sys.stderr.write(f"[load] {len(wanted)} reference ids\n")

    lineage = {}
    with open(args.classification) as f:
        rd = csv.reader(f, delimiter="\t")
        hdr = [h.strip().lower() for h in next(rd)]
        try:
            cols = {r: hdr.index(r) for _, r in RANKS}
        except ValueError as exc:
            sys.exit(f"[error] classification header lacks a rank: {exc}; got {hdr}")
        for row in rd:
            if len(row) <= max(cols.values()):
                continue
            sid = row[0].strip().split("|")[0]
            if sid not in wanted:
                continue
            vals = {r: clean(row[cols[r]]) for _, r in RANKS}
            if all(usable(vals[r]) for _, r in RANKS):
                lineage[sid] = vals
    sys.stderr.write(f"[load] complete lineages for {len(lineage)} ids\n")

    written = dropped = 0
    with open(args.fasta) as fin, open(args.out, "w") as fout:
        cur, keep, buf = None, False, []

        def flush():
            nonlocal written
            if keep and cur and buf:
                tax = ",".join(f"{pre}:{lineage[cur][r]}" for pre, r in RANKS)
                fout.write(f">{cur};tax={tax}\n{''.join(buf)}\n")
                written += 1

        for line in fin:
            if line.startswith(">"):
                flush()
                cur = line[1:].strip().split()[0].split(";")[0]
                keep = cur in lineage
                if not keep:
                    dropped += 1
                buf = []
            elif keep:
                buf.append(line.strip())
        flush()

    print(f"[out] {written} sequences -> {args.out}")
    if dropped:
        print(f"[out] {dropped} dropped for incomplete lineage "
              f"({100*dropped/(written+dropped):.1f}% of the reference)")
    print("\nnext:\n"
          f"  vsearch --sintax <queries.fasta> --db {args.out} \\\n"
          "    --tabbedout sintax.tsv --sintax_cutoff 0.8 --strand both --threads 4")


if __name__ == "__main__":
    main()
