#!/usr/bin/env python3
"""
score_sintax.py -- score a SINTAX run on the matched queries, and contrast the
conventional bootstrap cutoff with a conformal flag built on the same score.

  python score_sintax.py --sintax sintax.tsv --truth fullits_truth.tsv \
      --alpha 0.05 --cutoff 0.8

Reports:
  * family recovery per stratum (a third baseline alongside alignment and the
    classifiers)
  * what the CONVENTIONAL cutoff actually does: the fraction of seen-genus queries
    whose family call is withheld at that cutoff. This is the field's de facto
    abstention rate. It is whatever the data makes it, not a rate anyone selected,
    and it moves with the cutoff.
  * what a conformal flag on the SAME bootstrap score does: the empirical
    false-flag rate against the nominal alpha the user chose.

The contrast is the point: both mechanisms abstain, only one lets you state an
error rate in advance.

vsearch --sintax --tabbedout gives 4 columns:
  query, prediction with per-rank bootstraps, strand, prediction filtered at cutoff
e.g.  d:Fungi(1.00),p:Basidiomycota(0.99),...,f:Inocybaceae(0.85),g:Inocybe(0.62)

numpy + scikit-learn + stdlib.
"""
import argparse, csv, re, sys
import numpy as np

RANK_RE = re.compile(r"([dpcofg]):([^(,]+)\(([0-9.]+)\)")


def parse_prediction(field):
    """-> {rank_letter: (name, bootstrap)}"""
    out = {}
    for pre, name, boot in RANK_RE.findall(field or ""):
        try:
            out[pre] = (name.strip(), float(boot))
        except ValueError:
            continue
    return out


def load_sintax(path):
    d = {}
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if not p or not p[0].strip():
                continue
            q = p[0].strip().split(";")[0]
            full = p[1] if len(p) > 1 else ""
            filt = p[3] if len(p) > 3 else ""
            d[q] = (parse_prediction(full), filt)
    return d


def load_truth(path):
    d = {}
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            d[r["qid"]] = (r["genus"], r["family"], r["stratum"])
    return d


def conformal(sA, sB_scored, alpha, seed=42):
    rng = np.random.RandomState(seed)
    s = np.asarray(sA, float); s = s[~np.isnan(s)]
    idx = rng.permutation(len(s)); half = len(idx) // 2
    cal, test = s[idx[:half]], s[idx[half:]]
    n = len(cal)
    if n + 1 < 1 / alpha:
        return None
    flag = lambda x: (1 + np.sum(cal >= x)) / (n + 1) <= alpha
    wrong = [x for x, c in sB_scored if not c and not np.isnan(x)]
    right = [x for x, c in sB_scored if c and not np.isnan(x)]
    return dict(n_cal=n,
                ff=float(np.mean([flag(x) for x in test])),
                det_w=float(np.mean([flag(x) for x in wrong])) if wrong else np.nan,
                det_r=float(np.mean([flag(x) for x in right])) if right else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sintax", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--cutoff", type=float, default=0.8,
                    help="conventional bootstrap cutoff to characterize")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-prefix", default="sintax")
    args = ap.parse_args()

    truth = load_truth(args.truth)
    sx = load_sintax(args.sintax)
    print(f"[load] {len(truth)} queries | {len(sx)} with SINTAX output")

    rec = []
    for q, (tg, tf, st) in truth.items():
        pred, _ = sx.get(q, ({}, ""))
        fam, boot = pred.get("f", ("", np.nan))
        gen, gboot = pred.get("g", ("", np.nan))
        rec.append(dict(qid=q, st=st, true_f=tf, true_g=tg,
                        fam=fam, boot=boot, gen=gen, gboot=gboot))
    A = [r for r in rec if r["st"] == "A"]
    B = [r for r in rec if r["st"] == "B"]
    if not A or not B:
        sys.exit("[error] need both strata")

    print("\n=== SINTAX family recovery (unfiltered best prediction) ===")
    for nm, S in (("A seen genus", A), ("B novel genus", B)):
        acc = np.mean([r["fam"] == r["true_f"] for r in S]) * 100
        bt = np.array([r["boot"] for r in S], float)
        print(f"  {nm:16s} {acc:5.1f}%   family bootstrap: "
              f"mean {np.nanmean(bt):.3f} median {np.nanmedian(bt):.3f}   (n={len(S)})")
    gA = np.mean([r["gen"] == r["true_g"] for r in A]) * 100
    gB = np.mean([r["gen"] == r["true_g"] for r in B]) * 100
    print(f"  genus recovery: A {gA:.1f}%   B {gB:.1f}%")

    print(f"\n=== what the CONVENTIONAL cutoff does (bootstrap >= {args.cutoff}) ===")
    for nm, S in (("A seen genus", A), ("B novel genus", B)):
        bt = np.array([r["boot"] for r in S], float)
        withheld = np.mean(np.nan_to_num(bt, nan=0.0) < args.cutoff) * 100
        kept = [r for r in S if not np.isnan(r["boot"]) and r["boot"] >= args.cutoff]
        acc_kept = (np.mean([r["fam"] == r["true_f"] for r in kept]) * 100
                    if kept else float("nan"))
        print(f"  {nm:16s} withheld {withheld:5.1f}%   "
              f"accuracy among retained {acc_kept:5.1f}%")
    btA = np.array([r["boot"] for r in A], float)
    fa = np.mean(np.nan_to_num(btA, nan=0.0) < args.cutoff) * 100
    print(f"\n  The seen-genus withholding rate of {fa:.1f}% is the field's de facto")
    print(f"  false-abstention rate at this cutoff. It is a consequence of the data,")
    print(f"  not a rate that was chosen, and it moves with the cutoff:")
    for c in (0.5, 0.7, 0.8, 0.9, 0.95):
        r_ = np.mean(np.nan_to_num(btA, nan=0.0) < c) * 100
        print(f"    cutoff {c:.2f} -> {r_:5.1f}% of seen-genus families withheld")

    print(f"\n=== conformal flag on the SAME bootstrap score (alpha={args.alpha}) ===")
    res = conformal([-r["boot"] for r in A],
                    [(-r["boot"], r["fam"] == r["true_f"]) for r in B],
                    args.alpha, args.seed)
    if res is None:
        print(f"  calibration set too small for alpha={args.alpha}")
    else:
        enr = res["det_w"] / res["det_r"] if res["det_r"] else float("nan")
        print(f"  false-flag on held-out A : {res['ff']*100:5.1f}%  "
              f"(nominal {args.alpha*100:.0f}%, n_cal={res['n_cal']})")
        print(f"  WRONG novel calls flagged: {res['det_w']*100:5.1f}%")
        print(f"  RIGHT novel calls flagged: {res['det_r']*100:5.1f}%  "
              f"(enrichment {enr:.1f}x)")

    from sklearn.metrics import roc_auc_score
    y = np.array([0] * len(A) + [1] * len(B))
    s = np.array([-r["boot"] for r in A + B], float)
    ok = ~np.isnan(s)
    if len(set(y[ok].tolist())) == 2:
        print(f"\n=== SINTAX bootstrap as a novelty score ===")
        print(f"  AUROC: {roc_auc_score(y[ok], s[ok]):.3f}")

    out = args.out_prefix + "_perquery.tsv"
    with open(out, "w") as o:
        o.write("qid\tstratum\ttrue_family\tsintax_family\tfamily_bootstrap\t"
                "true_genus\tsintax_genus\tfam_ok\n")
        for r in rec:
            o.write(f"{r['qid']}\t{r['st']}\t{r['true_f']}\t{r['fam']}\t{r['boot']}\t"
                    f"{r['true_g']}\t{r['gen']}\t{int(r['fam']==r['true_f'])}\n")
    print(f"\n[out] per-query table -> {out}")


if __name__ == "__main__":
    main()
