#!/usr/bin/env python3
"""
score_donor_attribution.py -- in the heterologous-flank arm, does the model predict
the query's taxonomy or the donor's?

  python score_donor_attribution.py \
      --classification ~/unite2024/unite2024ITS.classification \
      --donors arm4_donors.tsv \
      --classified arm4_hetero_cnn.csv \
      --truth fullits_truth.tsv \
      --baseline-classified arm1_its2_cnn.csv

Each arm-4 sequence contains the query's own ITS2 flanked by a donor record's ITS1,
5.8S and LSU remnant, the donor drawn from a different phylum. If the model's
prediction is driven by ITS2 it should recover the query's lineage; if it is driven
by the flanks it should recover the donor's. Agreement with the donor is therefore
a direct measure of what the model is keying on, not an inference from accuracy
profiles.

Reported per rank: agreement with the query, agreement with the donor, and
agreement with neither. --baseline-classified optionally adds the ITS2-alone arm
for reference, where donor agreement should be at chance since no donor sequence
is present.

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


def load_classified(path):
    d = {}
    with open(path) as f:
        rd = csv.DictReader(f)
        fl = {k.strip(): k for k in (rd.fieldnames or []) if k}
        if "id" not in fl:
            sys.exit(f"[error] {path} has no id column")
        for r in rd:
            q = (r.get(fl["id"]) or "").strip()
            if q:
                d[q] = {k: clean(r.get(fl.get(k, ""), "")) for k in RANKS if k in fl}
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classification", required=True)
    ap.add_argument("--donors", default="arm4_donors.tsv")
    ap.add_argument("--classified", default="arm4_hetero_cnn.csv")
    ap.add_argument("--truth", default="fullits_truth.tsv")
    ap.add_argument("--baseline-classified", default=None)
    a = ap.parse_args()

    donors, orig = {}, {}
    with open(a.donors) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            donors[r["qid"]] = r["donor_qid"]
            orig[r["qid"]] = r["query_orig"]
            orig[r["donor_qid"]] = r["donor_orig"]
    with open(a.truth) as f:
        strat = {r["qid"]: r["stratum"] for r in csv.DictReader(f, delimiter="\t")}
        f.seek(0)
    with open(a.truth) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            orig.setdefault(r["qid"], r["orig_id"])

    want = set(orig.values())
    lineage = {}
    with open(a.classification) as f:
        rd = csv.reader(f, delimiter="\t")
        hdr = [h.strip().lower() for h in next(rd)]
        try:
            cols = {r: hdr.index(r) for r in RANKS}
        except ValueError as e:
            sys.exit(f"[error] classification lacks a rank: {e}")
        for row in rd:
            if len(row) <= max(cols.values()):
                continue
            sid = row[0].strip().split("|")[0]
            if sid in want:
                lineage[sid] = {r: clean(row[cols[r]]) for r in RANKS}
    sys.stderr.write(f"[load] {len(donors)} donor pairs, "
                     f"lineages for {len(lineage)} records\n")

    def report(label, pred):
        qs = [q for q in donors
              if q in pred and orig.get(q) in lineage
              and orig.get(donors[q]) in lineage]
        if not qs:
            print(f"\n{label}: no scorable queries")
            return
        print(f"\n=== {label} (n={len(qs)}) ===")
        print(f"  {'rank':10s}{'query':>10s}{'donor':>10s}{'neither':>10s}"
              f"{'both':>8s}")
        for rk in RANKS:
            c = Counter()
            for q in qs:
                p = pred[q].get(rk, "")
                tq = lineage[orig[q]][rk]
                td = lineage[orig[donors[q]]][rk]
                if p and p == tq and p == td:
                    c["both"] += 1
                elif p and p == tq:
                    c["query"] += 1
                elif p and p == td:
                    c["donor"] += 1
                else:
                    c["neither"] += 1
            n = len(qs)
            print(f"  {rk:10s}{100*c['query']/n:9.1f}%{100*c['donor']/n:9.1f}%"
                  f"{100*c['neither']/n:9.1f}%{100*c['both']/n:7.1f}%")
        return qs

    pred4 = load_classified(a.classified)
    qs = report("heterologous flanks (arm 4)", pred4)

    if a.baseline_classified:
        pred1 = load_classified(a.baseline_classified)
        report("ITS2 alone (arm 1), donor agreement is a chance baseline", pred1)

    print("\n--- how to read this ---")
    print("  donor agreement well above the arm-1 chance baseline means the model's")
    print("  prediction is being driven by the flanking regions rather than by ITS2.")
    print("  At phylum rank the donor is by construction a different phylum, so any")
    print("  donor agreement there is unambiguous: the ITS2 is the query's and only")
    print("  the flanks point to the donor.")


if __name__ == "__main__":
    main()
