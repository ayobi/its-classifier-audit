#!/usr/bin/env python3
"""
auroc_ci.py -- bootstrap confidence intervals for the novelty AUROC column of Table 1.

usage:
  python auroc_ci.py --table matched_matched.tsv --score identity   --label alignment_fullITS
  python auroc_ci.py --table matched_matched.tsv --score P_family   --label CNN_fullITS
  python auroc_ci.py --table bert_matched.tsv    --score P_family   --label BERT_fullITS
  python auroc_ci.py --table its2_cnn_matched.tsv --score identity  --label alignment_ITS2
  python auroc_ci.py --table its2_cnn_matched.tsv --score P_family  --label CNN_ITS2
  python auroc_ci.py --table its2_bert_matched.tsv --score P_family --label BERT_ITS2

SINTAX lives in sintax_perquery.tsv / sintax_its2_perquery.tsv; pass whatever its
bootstrap-confidence column is called with --score, and --stratum-col if it differs.

The score is negated internally: for identity, P(family) and a bootstrap consensus
alike, a HIGHER value means LESS novel. Stratum A is the seen-genus (known) class and
B the novel-genus class, following score_matched.py.

Check the point estimate against Table 1 before trusting the interval. If it does not
match, the column or the stratum coding is wrong, not the interval.
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--table", required=True)
ap.add_argument("--score", required=True, help="column holding the score")
ap.add_argument("--label", default="", help="name for the printed line")
ap.add_argument("--stratum-col", default="stratum")
ap.add_argument("--novel-value", default="B")
ap.add_argument("--resamples", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

d = pd.read_csv(a.table, sep="\t")
for col in (a.score, a.stratum_col):
    if col not in d.columns:
        raise SystemExit(f"no column {col!r} in {a.table}; have {list(d.columns)}")

d = d[[a.score, a.stratum_col]].dropna()
y = (d[a.stratum_col].astype(str).str.strip() == a.novel_value).to_numpy().astype(int)
s = -d[a.score].to_numpy(dtype=float)          # higher score = less novel
pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
if pos.size == 0 or neg.size == 0:
    raise SystemExit(f"one class is empty: {pos.size} novel, {neg.size} known")

point = roc_auc_score(y, s)
rng = np.random.default_rng(a.seed)
boot = np.empty(a.resamples)
for k in range(a.resamples):
    i = np.concatenate([rng.choice(pos, pos.size, True), rng.choice(neg, neg.size, True)])
    boot[k] = roc_auc_score(y[i], s[i])
lo, hi = np.percentile(boot, [2.5, 97.5])

name = a.label or f"{a.table}:{a.score}"
print(f"{name:22s} AUROC {point:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  "
      f"n_novel {pos.size}  n_known {neg.size}")
if lo <= 0.5 <= hi:
    print("  interval spans 0.5: not distinguishable from chance")
