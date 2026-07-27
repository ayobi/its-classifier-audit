#!/usr/bin/env python3
"""
score_pilot.py
Score a MycoAI classify run for the leakage-audit pilot.

Inputs:
  --classified  MycoAI --out CSV (columns include: id, family, P(family), ...)
  --truth       pilot_truth.tsv from build_pilot_queries.py
                (qid, orig_id, genus, family, stratum)

Prints:
  - family recovery per stratum  (A seen vs B novel = the smoking gun)
  - P(family) AUROC separating A (known) from B (novel)  [analogue of the ~0.745 alignment number]
  - inductive conformal flag on -P(family): coverage check on A, detection on B, and
    whether the flag catches the WRONG B calls ("does the flag rescue it")
Writes: <out-prefix>_perquery.tsv

numpy + scikit-learn + stdlib.
"""
import argparse, csv, sys
import numpy as np


def load_truth(path):
    d = {}
    with open(path) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            d[row["qid"]] = (row["genus"], row["family"], row["stratum"])
    return d


def load_classified(path):
    d = {}
    with open(path) as f:
        r = csv.DictReader(f)
        raw = r.fieldnames or []
        fields = {k.strip(): k for k in raw if k is not None}
        id_k, fam_k, pf_k = fields.get("id"), fields.get("family"), fields.get("P(family)")
        if not (id_k and fam_k and pf_k):
            sys.exit(f"[error] expected columns id, family, P(family); got {raw}")
        for row in r:
            qid = (row.get(id_k) or "").strip()
            if not qid:
                continue
            try:
                pf = float(row[pf_k])
            except (TypeError, ValueError):
                pf = float("nan")
            d[qid] = ((row.get(fam_k) or "").strip(), pf)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classified", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-prefix", default="pilot_results")
    args = ap.parse_args()

    truth = load_truth(args.truth)
    pred = load_classified(args.classified)
    ids = [q for q in truth if q in pred]
    miss = len(truth) - len(ids)
    if miss:
        sys.stderr.write(f"[warn] {miss}/{len(truth)} truth IDs missing from classified output\n")

    rec = []  # (qid, stratum, correct, P(family))
    for q in ids:
        tg, tf, st = truth[q]
        pf_fam, pf = pred[q]
        rec.append((q, st, pf_fam == tf, pf))

    sub = lambda st: [x for x in rec if x[1] == st]

    print("=== family recovery per stratum ===")
    for st, desc in [("A", "seen genus (best case)"),
                     ("B", "NOVEL genus, known family"),
                     ("C", "novel genus + family")]:
        s = sub(st)
        if not s:
            print(f"  {st}: n=0")
            continue
        acc = np.mean([x[2] for x in s])
        pfv = [x[3] for x in s]
        print(f"  {st}: n={len(s):>6d}  family_recovery={acc*100:5.1f}%   "
              f"P(family) mean={np.nanmean(pfv):.3f} median={np.nanmedian(pfv):.3f}   {desc}")

    A, B = sub("A"), sub("B")
    if A and B:
        dA, dB = np.mean([x[2] for x in A]), np.mean([x[2] for x in B])
        print(f"\n  >>> smoking gun: family recovery {dA*100:.1f}% (seen) -> "
              f"{dB*100:.1f}% (novel), drop {(dA - dB) * 100:.1f} pts")

    # --- P(family) AUROC: does low confidence predict novelty? ---
    if A and B:
        from sklearn.metrics import roc_auc_score
        y = np.array([0] * len(A) + [1] * len(B))               # 1 = novel
        score = np.array([-x[3] for x in A] + [-x[3] for x in B])  # higher = more novel
        ok = ~np.isnan(score)
        if len(set(y[ok].tolist())) == 2:
            auc = roc_auc_score(y[ok], score[ok])
            print("\n=== P(family) as a novelty signal ===")
            print(f"  AUROC (low P(family) => novel genus): {auc:.3f}   "
                  f"(alignment identity was ~0.745; compare)")

    # --- inductive conformal flag on s = -P(family) ---
    if A and B:
        rng = np.random.RandomState(args.seed)
        Apf = np.array([x[3] for x in A], float)
        Apf = Apf[~np.isnan(Apf)]
        idx = rng.permutation(len(Apf))
        half = len(idx) // 2
        cal = -Apf[idx[:half]]
        a_test = -Apf[idx[half:]]
        n_cal = len(cal)
        pval = lambda s: (1 + np.sum(cal >= s)) / (n_cal + 1)

        ff = np.mean([pval(s) <= args.alpha for s in a_test])
        Bs = [(-x[3], x[2]) for x in B if not np.isnan(x[3])]
        det = np.mean([pval(s) <= args.alpha for s, _ in Bs]) if Bs else float("nan")
        b_wrong = [s for s, c in Bs if not c]
        b_right = [s for s, c in Bs if c]
        det_wrong = np.mean([pval(s) <= args.alpha for s in b_wrong]) if b_wrong else float("nan")
        det_right = np.mean([pval(s) <= args.alpha for s in b_right]) if b_right else float("nan")
        amed = np.nanmedian([x[3] for x in A])
        cw = [x for x in B if (not x[2]) and (not np.isnan(x[3])) and x[3] > amed]

        print(f"\n=== conformal flag on -P(family)  (alpha={args.alpha}) ===")
        print(f"  false-flag rate on held-out A (should ~= alpha): {ff:.3f}")
        print(f"  novel flagged in B (overall):                    {det:.3f}")
        print(f"  of WRONG B calls, fraction flagged:              {det_wrong:.3f}   <-- 'does the flag rescue it'")
        print(f"  of RIGHT B calls, fraction flagged:              {det_right:.3f}")
        print(f"  confidently-wrong B (wrong family, P>A-median {amed:.3f}): "
              f"{len(cw)}/{len(B)} ({100 * len(cw) / len(B):.1f}%)")
        if not np.isnan(det_wrong):
            print("  read: " + ("flag MISSES most wrong calls -> confidence does NOT rescue the "
                                 "classifier (supports your thesis)." if det_wrong < 0.5 else
                                 "flag catches most wrong calls -> a calibrated abstention could rescue it."))

    outp = args.out_prefix + "_perquery.tsv"
    with open(outp, "w") as o:
        o.write("qid\tstratum\ttrue_family\tpred_family\tcorrect\tP_family\n")
        for q in ids:
            tg, tf, st = truth[q]
            pf_fam, pf = pred[q]
            o.write(f"{q}\t{st}\t{tf}\t{pf_fam}\t{int(pf_fam == tf)}\t{pf}\n")
    print(f"\n[out] per-query table -> {outp}")


if __name__ == "__main__":
    main()
