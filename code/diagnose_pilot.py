#!/usr/bin/env python3
"""
diagnose_pilot.py -- why did the positive control (stratum A) fail?

Stratum A sequences have their genus inside the model's training label space and
come from the database the model was trained on, so family recovery should be
high. When it is not, the classifier run cannot measure generalization and the
cause has to be identified before any number is reported.

  python diagnose_pilot.py \
      --classification ~/unite2024/unite2024ITS2.classification \
      --truth pilot_truth.tsv \
      --classified pilot_classified.csv \
      --fasta pilot_queries.fasta

Reports, for each stratum:
  1. accuracy at EVERY rank (phylum -> genus). Uniformly poor accuracy implies
     the input is outside the model's training domain; accurate high ranks with
     a collapse at family/genus implies a hierarchy or label-space problem.
  2. lineage coherence of the predictions themselves -- whether the predicted
     family actually sits in the predicted order, per UNITE's own taxonomy.
     Incoherent output is a signature of out-of-distribution input.
  3. query length distribution, and accuracy by length quartile.

stdlib + numpy.
"""
import argparse, csv, sys
from collections import Counter, defaultdict
import numpy as np

RANKS = ["phylum", "class", "order", "family", "genus"]


def clean(x):
    x = (x or "").strip()
    if len(x) > 3 and x[1:3] == "__":
        x = x[3:]
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classification", required=True)
    ap.add_argument("--truth", default="pilot_truth.tsv")
    ap.add_argument("--classified", default="pilot_classified.csv")
    ap.add_argument("--fasta", default="pilot_queries.fasta")
    args = ap.parse_args()

    # qid -> (orig_id, stratum)
    truth = {}
    with open(args.truth) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            truth[r["qid"]] = (r["orig_id"], r["stratum"])
    want = {oid for oid, _ in truth.values()}
    sys.stderr.write(f"[load] {len(truth)} queries\n")

    # full truth lineage for those ids, + UNITE family->order map for coherence
    lineage = {}
    fam2ord = defaultdict(Counter)
    with open(args.classification) as f:
        rdr = csv.reader(f, delimiter="\t")
        hdr = [h.strip().lower() for h in next(rdr)]
        try:
            cols = {r: hdr.index(r) for r in RANKS}
        except ValueError:
            sys.exit(f"[error] classification header lacks expected rank names: {hdr}")
        for row in rdr:
            if len(row) <= max(cols.values()):
                continue
            fam, orr = clean(row[cols["family"]]), clean(row[cols["order"]])
            if fam and orr:
                fam2ord[fam][orr] += 1
            sid = row[0].strip().split("|")[0]
            if sid in want:
                lineage[sid] = {r: clean(row[cols[r]]) for r in RANKS}
    fam2ord = {f: c.most_common(1)[0][0] for f, c in fam2ord.items()}
    sys.stderr.write(f"[load] lineages for {len(lineage)} ids; "
                     f"family->order map for {len(fam2ord)} families\n")

    # predictions
    pred = {}
    with open(args.classified) as f:
        rdr = csv.DictReader(f)
        fields = {k.strip(): k for k in (rdr.fieldnames or []) if k}
        missing = [r for r in RANKS if r not in fields]
        if "id" not in fields or missing:
            sys.exit(f"[error] classified CSV missing columns: {missing or 'id'}")
        for row in rdr:
            qid = (row.get(fields["id"]) or "").strip()
            if qid:
                pred[qid] = {r: clean(row.get(fields[r])) for r in RANKS}

    # lengths
    lens = {}
    if args.fasta:
        try:
            cur, n = None, 0
            for line in open(args.fasta):
                if line.startswith(">"):
                    if cur:
                        lens[cur] = n
                    cur, n = line[1:].strip().split()[0], 0
                else:
                    n += len(line.strip())
            if cur:
                lens[cur] = n
        except OSError:
            sys.stderr.write("[warn] could not read fasta; skipping length stats\n")

    for st in ("A", "B"):
        qs = [q for q, (oid, s) in truth.items()
              if s == st and q in pred and truth[q][0] in lineage]
        if not qs:
            print(f"\n=== stratum {st}: no scorable queries ===")
            continue
        print(f"\n=== stratum {st}  (n={len(qs)}) ===")
        print("  rank-wise accuracy:")
        for r in RANKS:
            acc = np.mean([pred[q][r] == lineage[truth[q][0]][r] for q in qs])
            print(f"    {r:8s} {acc*100:5.1f}%")

        checkable = [q for q in qs if pred[q]["family"] in fam2ord]
        if checkable:
            coh = np.mean([fam2ord[pred[q]["family"]] == pred[q]["order"]
                           for q in checkable])
            print(f"  lineage coherence of PREDICTIONS "
                  f"(predicted family sits in predicted order): {coh*100:.1f}% "
                  f"of {len(checkable)}")

        if lens:
            L = np.array([lens.get(q, 0) for q in qs], float)
            ok = np.array([pred[q]["family"] == lineage[truth[q][0]]["family"] for q in qs])
            print(f"  query length: median {np.median(L):.0f} bp  "
                  f"IQR {np.percentile(L,25):.0f}-{np.percentile(L,75):.0f}  "
                  f"range {L.min():.0f}-{L.max():.0f}")
            qt = np.percentile(L, [25, 50, 75])
            bins = np.digitize(L, qt)
            print("  family accuracy by length quartile:")
            for b in range(4):
                m = bins == b
                if m.sum():
                    print(f"    Q{b+1} ({L[m].min():.0f}-{L[m].max():.0f} bp, n={m.sum():4d}): "
                          f"{ok[m].mean()*100:5.1f}%")

    print("\n--- how to read this ---")
    print("  every rank poor (incl. phylum)      -> input is out of the model's")
    print("                                        training domain (e.g. ITS2-only")
    print("                                        fragments vs full-length ITS)")
    print("  phylum/class fine, family collapses -> hierarchy/label-space problem;")
    print("                                        suspect the model variant")
    print("  low prediction coherence            -> corroborates out-of-distribution input")
    print("  strong length gradient              -> corroborates a length/window mismatch")


if __name__ == "__main__":
    main()
