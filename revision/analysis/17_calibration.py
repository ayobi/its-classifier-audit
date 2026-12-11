"""Appendix G, Table 12: calibration of each score as the probability that the family
call is right (fifteen equal-width bins: ECE, MCE, Brier), including HiTaC's filter, and
the share and accuracy of HiTaC's high-confidence calls quoted in the text."""
import csv
import sys

import numpy as np

# ---- repository paths (revision/analysis/ is two levels below the repository root)
from pathlib import Path as _Path
HERE = _Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = str(REPO / "data") + "/"
RES = str(_Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "revision" / "results") + "/"
S = DATA + "scored/"


def tsv(p):
    with open(p) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def calib(score, ok, nb=15):
    s = np.asarray(score, float); y = np.asarray(ok, float)
    keep = ~np.isnan(s); s, y = s[keep], y[keep]
    b = np.minimum((s * nb).astype(int), nb - 1)
    gaps, w = [], []
    for k in range(nb):
        m = b == k
        if m.any():
            gaps.append(abs(s[m].mean() - y[m].mean())); w.append(m.sum())
    gaps, w = np.array(gaps), np.array(w)
    return dict(n=len(s), mean=s.mean(), acc=y.mean(), diff=s.mean() - y.mean(),
                ece=float((gaps * w).sum() / w.sum()), mce=float(gaps.max()), brier=float(np.mean((s - y) ** 2)))


rows = {"full": {"SINTAX": ("sintax_perquery.tsv", "family_bootstrap", "fam_ok"),
                 "MycoAI-BERT": ("bert_matched.tsv", "P_family", "clf_fam_ok"),
                 "MycoAI-CNN": ("matched_matched.tsv", "P_family", "clf_fam_ok")},
        "its2": {"SINTAX": ("sintax_its2_perquery.tsv", "family_bootstrap", "fam_ok"),
                 "MycoAI-BERT": ("its2_bert_matched.tsv", "P_family", "clf_fam_ok"),
                 "MycoAI-CNN": ("its2_cnn_matched.tsv", "P_family", "clf_fam_ok")}}
truth = {"full": {r["qid"]: r for r in tsv(DATA + "truth/fullits_truth.tsv")},
         "its2": {r["qid"]: r for r in tsv(DATA + "truth/pilot_truth.tsv")}}
hit = {"full": ("refit_full_fullits_perquery.tsv", "hitac_filter_paper/hitac_conf_fullits.tsv"),
       "its2": ("refit_its2_its2_perquery.tsv", "hitac_filter_paper/hitac_conf_its2.tsv")}
for loc in ("full", "its2"):
    T = truth[loc]
    for m, (fn, sc, okc) in rows[loc].items():
        d = {r["qid"]: r for r in tsv(S + fn)}
        qs = list(T)
        c = calib([float(d[q][sc]) if q in d and d[q][sc] not in ("", "NA", "nan") else np.nan for q in qs],
                  [int(d[q][okc]) if q in d else 0 for q in qs])
        print(f"{loc:4s} {m:12s} n={c['n']} mean {c['mean']:.3f} acc {c['acc']:.3f} diff {c['diff']:+.3f} "
              f"ECE {c['ece']:.3f} MCE {c['mce']:.3f} Brier {c['brier']:.3f}")
    ok = {r["qid"]: int(r["fam_ok"]) for r in tsv(S + hit[loc][0])}
    conf = {r["id"]: float(r["conf_rank4"]) for r in tsv(RES + hit[loc][1])}
    qs = list(T)
    c = calib([conf.get(q, np.nan) for q in qs], [ok.get(q, 0) for q in qs])
    print(f"{loc:4s} {'HiTaC':12s} n={c['n']} mean {c['mean']:.3f} acc {c['acc']:.3f} diff {c['diff']:+.3f} "
          f"ECE {c['ece']:.3f} MCE {c['mce']:.3f} Brier {c['brier']:.3f}")
    # share of calls at the top and accuracy above thresholds, for the text
    s = np.array([conf[q] for q in qs]); y = np.array([ok[q] for q in qs])
    for t in (0.9, 0.99):
        m = s >= t
        print(f"      HiTaC score >= {t}: {m.mean() * 100:.1f}% of queries, accuracy {y[m].mean() * 100:.1f}%")
