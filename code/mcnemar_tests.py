#!/usr/bin/env python3
"""
mcnemar_tests.py -- pairwise McNemar tests between the four methods, per stratum
and per locus, on the identical queries.

  python mcnemar_tests.py \
      --fullits-cnn matched_matched.tsv --fullits-bert bert_matched.tsv \
      --fullits-sintax sintax_perquery.tsv \
      --its2-cnn its2_cnn_matched.tsv --its2-bert its2_bert_matched.tsv \
      --its2-sintax sintax_its2_perquery.tsv

Because every method was scored on the same queries, the appropriate test is
McNemar's on the discordant pairs. Small differences between the two k-mer methods
should not be interpreted without it: a 0.3-point gap on 3,330 queries is ten
sequences.

Uses the exact binomial form (two-sided, p=0.5 on the discordant pairs), which is
correct for small discordant counts where the chi-square approximation is not.
Holm-adjusted p-values are reported alongside raw ones, since 24 tests are run.

Alignment correctness is read from the *-cnn tables and cross-checked against the
*-bert tables; a mismatch means the two were scored against different hits files.

numpy + scipy + stdlib.
"""
import argparse, csv, sys
from itertools import combinations
import numpy as np
from scipy.stats import binomtest

METHODS = ["SINTAX", "alignment", "HiTaC", "MycoAI-BERT", "MycoAI-CNN"]


def read_matched(path):
    """-> {qid: (stratum, align_ok, clf_ok)}"""
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[r["qid"]] = (r["stratum"], r["align_fam_ok"] == "1",
                             r["clf_fam_ok"] == "1")
    return out


def read_flat(path, ok_col):
    """-> {qid: (stratum, fam_ok)} for any table with a stratum and a 0/1 column"""
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[r["qid"]] = (r["stratum"], r[ok_col] == "1")
    return out


def holm(pvals):
    order = np.argsort(pvals)
    n = len(pvals)
    adj = np.empty(n)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (n - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def main():
    ap = argparse.ArgumentParser()
    for locus in ("fullits", "its2"):
        for m in ("cnn", "bert", "sintax"):
            ap.add_argument(f"--{locus}-{m}", required=True)
        ap.add_argument(f"--{locus}-hitac", default=None,
                        help="optional per-query table from score_hitac.py")
    ap.add_argument("--out", default="mcnemar_results.tsv")
    args = vars(ap.parse_args())

    rows = []
    for locus, label in (("fullits", "full ITS"), ("its2", "ITS2")):
        cnn = read_matched(args[f"{locus}_cnn"])
        bert = read_matched(args[f"{locus}_bert"])
        sx = read_flat(args[f"{locus}_sintax"], "fam_ok")
        ht = (read_flat(args[f"{locus}_hitac"], "fam_ok")
              if args.get(f"{locus}_hitac") else None)

        sets = [set(cnn), set(bert), set(sx)] + ([set(ht)] if ht else [])
        qids = sorted(set.intersection(*sets))
        if not qids:
            sys.exit(f"[error] no shared queries for {label}")
        mism = sum(1 for q in qids if cnn[q][1] != bert[q][1])
        if mism:
            print(f"[warn] {label}: alignment correctness disagrees on {mism} queries "
                  f"between the CNN and BERT tables. Same hits file for both?")
        else:
            print(f"[check] {label}: alignment identical across tables "
                  f"({len(qids)} shared queries)")

        correct = {}
        for q in qids:
            d = {"alignment": cnn[q][1], "MycoAI-CNN": cnn[q][2],
                 "MycoAI-BERT": bert[q][2], "SINTAX": sx[q][1]}
            if ht:
                d["HiTaC"] = ht[q][1]
            correct[q] = d
        methods = [m for m in METHODS if m in correct[qids[0]]]
        stratum = {q: cnn[q][0] for q in qids}

        for st, stlab in (("A", "seen genus"), ("B", "novel genus")):
            sub = [q for q in qids if stratum[q] == st]
            if not sub:
                continue
            print(f"\n=== {label}, {stlab} (n={len(sub)}) ===")
            print(f"  {'comparison':32s}{'acc A':>8s}{'acc B':>8s}"
                  f"{'b':>6s}{'c':>6s}{'p':>10s}")
            for m1, m2 in combinations(methods, 2):
                a1 = np.mean([correct[q][m1] for q in sub]) * 100
                a2 = np.mean([correct[q][m2] for q in sub]) * 100
                b = sum(1 for q in sub if correct[q][m1] and not correct[q][m2])
                c = sum(1 for q in sub if correct[q][m2] and not correct[q][m1])
                if b + c == 0:
                    p = 1.0
                else:
                    p = binomtest(b, b + c, 0.5, alternative="two-sided").pvalue
                rows.append(dict(locus=label, stratum=stlab, m1=m1, m2=m2,
                                 acc1=a1, acc2=a2, b=b, c=c, p=p, n=len(sub)))
                print(f"  {m1 + ' vs ' + m2:32s}{a1:7.1f}%{a2:7.1f}%"
                      f"{b:6d}{c:6d}{p:10.2e}")

    praw = np.array([r["p"] for r in rows])
    padj = holm(praw)
    for r, pa in zip(rows, padj):
        r["p_holm"] = pa

    print(f"\n=== Holm-adjusted across all {len(rows)} tests "
          f"(significant at 0.05) ===")
    any_sig = False
    for r in rows:
        if r["p_holm"] < 0.05:
            any_sig = True
            better = r["m1"] if r["acc1"] > r["acc2"] else r["m2"]
            print(f"  {r['locus']:9s} {r['stratum']:12s} "
                  f"{r['m1']} vs {r['m2']}: {better} better, "
                  f"p_holm={r['p_holm']:.2e}")
    if not any_sig:
        print("  none")

    print(f"\n=== not distinguishable after adjustment ===")
    for r in rows:
        if r["p_holm"] >= 0.05:
            print(f"  {r['locus']:9s} {r['stratum']:12s} "
                  f"{r['m1']} vs {r['m2']}: {r['acc1']:.1f}% vs {r['acc2']:.1f}%, "
                  f"p_holm={r['p_holm']:.3f}")

    with open(args["out"], "w") as f:
        f.write("locus\tstratum\tmethod1\tmethod2\tn\tacc1\tacc2\tb\tc\tp_raw\tp_holm\n")
        for r in rows:
            f.write(f"{r['locus']}\t{r['stratum']}\t{r['m1']}\t{r['m2']}\t{r['n']}\t"
                    f"{r['acc1']:.2f}\t{r['acc2']:.2f}\t{r['b']}\t{r['c']}\t"
                    f"{r['p']:.6g}\t{r['p_holm']:.6g}\n")
    print(f"\n[out] {args['out']}")
    print("\nb = first method correct where second wrong; c = the reverse.")


if __name__ == "__main__":
    main()
