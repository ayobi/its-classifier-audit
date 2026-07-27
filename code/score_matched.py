#!/usr/bin/env python3
"""
score_matched.py -- matched comparison of alignment and a classifier on the SAME
queries: family recovery, genus recovery, novelty separability, and a conformal
flag built on each method's own score.

  python score_matched.py \
      --hits fullits_align.hits \
      --ref-map align_ref_map.tsv \
      --truth fullits_truth.tsv \
      --classified fullits_classified.csv \
      --alpha 0.05

Scores, per stratum (A = genus in the classifier's label space / in the alignment
reference; B = genus absent from both):
  * family recovery, alignment vs classifier
  * genus recovery, alignment vs classifier
  * novelty separability (AUROC) of each method's score, on identical queries
  * inductive conformal flag on each score: empirical false-flag rate on held-out
    A, and the fraction of each method's WRONG vs RIGHT novel-genus family calls
    that it flags

Queries with no alignment hit above the identity floor are treated as
family-incorrect and maximally novel (identity 0), which is the honest handling:
no reference match means no placement.

Writes <out-prefix>_matched.tsv with per-query rows for both methods.
numpy + scikit-learn + stdlib.
"""
import argparse, csv, sys
import numpy as np


def load_truth(path):
    d = {}
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            d[r["qid"]] = (r["genus"], r["family"], r["stratum"])
    return d


def load_refmap(path):
    d = {}
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            d[r["target"]] = (r["genus"], r["family"])
    return d


def load_hits(path):
    """vsearch --userfields query+target+id --userout"""
    best = {}
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3:
                continue
            q, t = p[0].strip(), p[1].strip()
            if t == "*":
                continue
            try:
                ident = float(p[2])
            except ValueError:
                continue
            if q not in best or ident > best[q][1]:
                best[q] = (t, ident)
    return best


def load_classified(path):
    d = {}
    with open(path) as f:
        rd = csv.DictReader(f)
        fl = {k.strip(): k for k in (rd.fieldnames or []) if k}
        need = ["id", "family", "genus", "P(family)"]
        if any(n not in fl for n in need):
            sys.exit(f"[error] classified CSV needs {need}; got {rd.fieldnames}")
        for r in rd:
            q = (r.get(fl["id"]) or "").strip()
            if not q:
                continue
            try:
                pf = float(r[fl["P(family)"]])
            except (TypeError, ValueError):
                pf = np.nan
            d[q] = ((r.get(fl["family"]) or "").strip(),
                    (r.get(fl["genus"]) or "").strip(), pf)
    return d


def conformal(scoreA, scored_B, alpha, seed=42):
    """scoreA: novelty scores for stratum A. scored_B: (score, correct) for B."""
    rng = np.random.RandomState(seed)
    s = np.asarray(scoreA, float)
    s = s[~np.isnan(s)]
    idx = rng.permutation(len(s))
    half = len(idx) // 2
    cal, test = s[idx[:half]], s[idx[half:]]
    n = len(cal)
    if n + 1 < 1 / alpha:
        return None
    flag = lambda x: (1 + np.sum(cal >= x)) / (n + 1) <= alpha
    ff = float(np.mean([flag(x) for x in test]))
    wrong = [x for x, c in scored_B if not c and not np.isnan(x)]
    right = [x for x, c in scored_B if c and not np.isnan(x)]
    return dict(n_cal=n, ff=ff,
                det_w=float(np.mean([flag(x) for x in wrong])) if wrong else np.nan,
                det_r=float(np.mean([flag(x) for x in right])) if right else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hits", required=True)
    ap.add_argument("--ref-map", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--classified", required=True)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-prefix", default="matched")
    args = ap.parse_args()

    truth = load_truth(args.truth)
    refmap = load_refmap(args.ref_map)
    hits = load_hits(args.hits)
    clf = load_classified(args.classified)

    nohit = sum(1 for q in truth if q not in hits)
    print(f"[load] {len(truth)} queries | {len(hits)} with an alignment hit "
          f"({nohit} without) | {len(refmap)} reference records")

    rec = []
    for q, (tg, tf, st) in truth.items():
        if q not in clf:
            continue
        t, ident = hits.get(q, (None, 0.0))
        a_gen, a_fam = refmap.get(t, ("", "")) if t in refmap else ("", "")
        c_fam, c_gen, pf = clf[q]
        rec.append(dict(qid=q, st=st, true_g=tg, true_f=tf,
                        a_fam=a_fam, a_gen=a_gen, ident=ident,
                        c_fam=c_fam, c_gen=c_gen, pf=pf))

    A = [r for r in rec if r["st"] == "A"]
    B = [r for r in rec if r["st"] == "B"]
    if not A or not B:
        sys.exit("[error] need both strata")

    print(f"\n=== family recovery (identical queries) ===")
    print(f"{'':22s}{'alignment':>12s}{'classifier':>12s}")
    for name, S in (("A seen genus", A), ("B novel genus", B)):
        af = np.mean([r["a_fam"] == r["true_f"] for r in S]) * 100
        cf = np.mean([r["c_fam"] == r["true_f"] for r in S]) * 100
        print(f"  {name:20s}{af:11.1f}%{cf:11.1f}%   (n={len(S)})")
    aA = np.mean([r["a_fam"] == r["true_f"] for r in A]) * 100
    aB = np.mean([r["a_fam"] == r["true_f"] for r in B]) * 100
    cA = np.mean([r["c_fam"] == r["true_f"] for r in A]) * 100
    cB = np.mean([r["c_fam"] == r["true_f"] for r in B]) * 100
    print(f"  {'drop A->B':20s}{aA-aB:11.1f} {cA-cB:11.1f}  percentage points")

    print(f"\n=== genus recovery ===")
    print(f"{'':22s}{'alignment':>12s}{'classifier':>12s}")
    for name, S in (("A seen genus", A), ("B novel genus", B)):
        ag = np.mean([r["a_gen"] == r["true_g"] for r in S]) * 100
        cg = np.mean([r["c_gen"] == r["true_g"] for r in S]) * 100
        print(f"  {name:20s}{ag:11.1f}%{cg:11.1f}%")
    print("  (both are 0% on B by construction: the correct genus is absent from")
    print("   the reference and from the label space alike)")

    from sklearn.metrics import roc_auc_score
    y = np.array([0] * len(A) + [1] * len(B))
    print(f"\n=== novelty separability on identical queries (AUROC) ===")
    s_al = np.array([-r["ident"] for r in A] + [-r["ident"] for r in B])
    ok = ~np.isnan(s_al)
    auc_al = roc_auc_score(y[ok], s_al[ok])
    s_cl = np.array([-r["pf"] for r in A] + [-r["pf"] for r in B])
    ok2 = ~np.isnan(s_cl)
    auc_cl = roc_auc_score(y[ok2], s_cl[ok2])
    print(f"  alignment identity     {auc_al:.3f}")
    print(f"  classifier P(family)   {auc_cl:.3f}")

    print(f"\n=== conformal flag on each score (alpha={args.alpha}) ===")
    for label, keyA, keyB in (("alignment identity", "ident", "a_fam"),
                              ("classifier P(family)", "pf", "c_fam")):
        sA = [-r[keyA] for r in A]
        sB = [(-r[keyA], r[keyB] == r["true_f"]) for r in B]
        res = conformal(sA, sB, args.alpha, args.seed)
        if res is None:
            print(f"  {label}: calibration set too small for alpha={args.alpha}")
            continue
        enr = res["det_w"] / res["det_r"] if res["det_r"] else float("nan")
        print(f"  {label}")
        print(f"    false-flag on held-out A : {res['ff']*100:5.1f}%  "
              f"(nominal {args.alpha*100:.0f}%, n_cal={res['n_cal']})")
        print(f"    WRONG novel calls flagged: {res['det_w']*100:5.1f}%")
        print(f"    RIGHT novel calls flagged: {res['det_r']*100:5.1f}%  "
              f"(enrichment {enr:.1f}x)")

    out = args.out_prefix + "_matched.tsv"
    with open(out, "w") as o:
        o.write("qid\tstratum\ttrue_genus\ttrue_family\talign_family\talign_genus\t"
                "identity\tclf_family\tclf_genus\tP_family\talign_fam_ok\tclf_fam_ok\n")
        for r in rec:
            o.write(f"{r['qid']}\t{r['st']}\t{r['true_g']}\t{r['true_f']}\t"
                    f"{r['a_fam']}\t{r['a_gen']}\t{r['ident']}\t{r['c_fam']}\t"
                    f"{r['c_gen']}\t{r['pf']}\t{int(r['a_fam']==r['true_f'])}\t"
                    f"{int(r['c_fam']==r['true_f'])}\n")
    print(f"\n[out] per-query matched table -> {out}")


if __name__ == "__main__":
    main()
