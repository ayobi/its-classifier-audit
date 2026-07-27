#!/usr/bin/env python3
"""
detection_table.py -- add the detection column to the cross-score calibration table.

  python detection_table.py --alpha 0.05

Reads the per-query tables already produced by score_matched.py and
score_sintax.py, and for each (score, setting) computes both the empirical
false-flag rate on held-out seen-genus queries and the detection rate on
novel-genus queries, at the same nominal alpha.

The detection column is the point of the exercise. Eleven rows of false-flag
values near alpha demonstrate only that the theorem holds; paired with detection
they demonstrate that coverage and power are independent, which is the claim being
made. The convolutional model on ITS2 should show near-nominal coverage and
detection barely above it, since its score is at chance.

The leave-one-genus-out benchmark row is not computed here: it derives from the
alignment benchmark rather than from these tables.

Emits LaTeX table rows ready to paste.

numpy + scikit-learn + stdlib.
"""
import argparse, csv, os, sys
import numpy as np


def load(path, score_col, ok_col, negate=True):
    """-> (scoresA, scoresB, okB) with higher score meaning more novel"""
    A, B, okB = [], [], []
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                v = float(r[score_col])
            except (TypeError, ValueError, KeyError):
                v = np.nan
            s = -v if negate else v
            if r["stratum"] == "A":
                A.append(s)
            elif r["stratum"] == "B":
                B.append(s)
                okB.append(r[ok_col] == "1")
    return np.array(A, float), np.array(B, float), np.array(okB, bool)


def calibrate(A, B, alpha, seed=42):
    rng = np.random.RandomState(seed)
    a = A[~np.isnan(A)]
    idx = rng.permutation(len(a))
    half = len(idx) // 2
    cal, test = a[idx[:half]], a[idx[half:]]
    n = len(cal)
    if n + 1 < 1 / alpha:
        return None
    flag = lambda x: (1 + np.sum(cal >= x)) / (n + 1) <= alpha
    ff = float(np.mean([flag(x) for x in test]))
    b = B[~np.isnan(B)]
    det = float(np.mean([flag(x) for x in b])) if len(b) else float("nan")
    return ff, det, n, len(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--depth5", default="depth5_matched.tsv")
    ap.add_argument("--depth20", default="matched_matched.tsv")
    ap.add_argument("--depth50", default="depth50_matched.tsv")
    ap.add_argument("--its2-align", default="its2_cnn_matched.tsv")
    ap.add_argument("--bert-fullits", default="bert_matched.tsv")
    ap.add_argument("--bert-its2", default="its2_bert_matched.tsv")
    ap.add_argument("--sintax-fullits", default="sintax_perquery.tsv")
    ap.add_argument("--sintax-its2", default="sintax_its2_perquery.tsv")
    a = ap.parse_args()

    # (label, setting, path, score column, correctness column)
    spec = [
        ("alignment identity", "full ITS, reference $16{,}352$", a.depth5, "identity", "align_fam_ok"),
        ("alignment identity", "full ITS, reference $56{,}327$", a.depth20, "identity", "align_fam_ok"),
        ("alignment identity", "full ITS, reference $113{,}455$", a.depth50, "identity", "align_fam_ok"),
        ("alignment identity", "ITS2, reference $54{,}108$", a.its2_align, "identity", "align_fam_ok"),
        ("SINTAX bootstrap", "full ITS", a.sintax_fullits, "family_bootstrap", "fam_ok"),
        ("SINTAX bootstrap", "ITS2", a.sintax_its2, "family_bootstrap", "fam_ok"),
        ("classifier $P$(family), CNN", "full ITS", a.depth20, "P_family", "clf_fam_ok"),
        ("classifier $P$(family), CNN", "ITS2", a.its2_align, "P_family", "clf_fam_ok"),
        ("classifier $P$(family), BERT", "full ITS", a.bert_fullits, "P_family", "clf_fam_ok"),
        ("classifier $P$(family), BERT", "ITS2", a.bert_its2, "P_family", "clf_fam_ok"),
    ]

    print(f"alpha = {a.alpha}\n")
    print(f"{'score':30s}{'setting':34s}{'false-flag':>11s}{'detection':>11s}"
          f"{'n_cal':>8s}{'n_novel':>9s}")
    out = []
    for label, setting, path, sc, okc in spec:
        if not os.path.exists(path):
            print(f"{label:30s}{setting:34s}   MISSING FILE: {path}")
            continue
        A, B, okB = load(path, sc, okc)
        res = calibrate(A, B, a.alpha, a.seed)
        if res is None:
            print(f"{label:30s}{setting:34s}   calibration set too small")
            continue
        ff, det, ncal, nnov = res
        plain = setting.replace("$", "").replace("{,}", ",")
        print(f"{label:30s}{plain:34s}{ff:11.3f}{det:11.3f}{ncal:8d}{nnov:9d}")
        out.append((label, setting, ff, det))

    print("\n=== LaTeX rows ===")
    prev = None
    for label, setting, ff, det in out:
        shown = label if label != prev else ""
        prev = label
        print(f"{shown:30s} & {setting:32s} & {ff:.3f} & {det:.3f} \\\\")

    if out:
        ffs = np.array([o[2] for o in out])
        print(f"\nfalse-flag range: {ffs.min():.3f} to {ffs.max():.3f}  "
              f"(max deviation from nominal: "
              f"{100*np.max(np.abs(ffs - a.alpha)):.1f} percentage points)")
        dets = np.array([o[3] for o in out])
        print(f"detection range:  {dets.min():.3f} to {dets.max():.3f}")
        near = [o for o in out if o[3] < a.alpha * 1.5]
        if near:
            print("\nrows where detection is near the false-flag rate, i.e. the flag is "
                  "calibrated but uninformative:")
            for label, setting, ff, det in near:
                print(f"  {label} / {setting.replace('$','').replace('{,}',',')}: "
                      f"coverage {ff:.3f}, detection {det:.3f}")


if __name__ == "__main__":
    main()
