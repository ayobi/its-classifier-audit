"""Risk-coverage for each MycoAI uncertainty score: AURC and accuracy of the top quarter (pooled),
averaged over orderings of tied scores."""
import csv, sys
import numpy as np

# ---- repository paths (revision/analysis/ is two levels below the repository root)
from pathlib import Path as _Path
HERE = _Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "data"                      # the repository's data/ (truth, predictions, scored)
RES = _Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "revision" / "results"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
R = str(RES / "scores") + "/"
S = str(DATA / "scored") + "/"
def tsv(fn): return list(csv.DictReader(open(fn), delimiter="\t"))
ok = {"full": {"bert": {r["qid"]: int(r["clf_fam_ok"]) for r in tsv(S + "bert_matched.tsv")},
               "cnn": {r["qid"]: int(r["clf_fam_ok"]) for r in tsv(S + "matched_matched.tsv")}},
      "ITS2": {"bert": {r["qid"]: int(r["clf_fam_ok"]) for r in tsv(S + "its2_bert_matched.tsv")},
               "cnn": {r["qid"]: int(r["clf_fam_ok"]) for r in tsv(S + "its2_cnn_matched.tsv")}}}
def curve(s, y):
    """AURC and top-quarter accuracy, averaged exactly over orderings of tied scores."""
    s = np.asarray(s, float); y = np.asarray(y, float)
    o = np.argsort(-s, kind="mergesort"); so, yo = s[o], y[o]; n = len(yo)
    new = np.ones(n, bool); new[1:] = so[1:] != so[:-1]
    st = np.flatnonzero(new); en = np.append(st[1:], n); gid = np.cumsum(new) - 1
    cs = np.concatenate([[0.0], np.cumsum(yo)])
    c = cs[st][gid] + (np.arange(1, n + 1) - st[gid]) * ((cs[en] - cs[st]) / (en - st))[gid]
    k = max(1, int(round(0.25 * n)))
    return float(np.mean(1 - c / np.arange(1, n + 1))), c[k - 1] / k
cols = [("p_family", 1), ("p_genus", 1), ("entropy_family", -1), ("entropy_genus", -1),
        ("energy_family", -1), ("energy_genus", -1), ("nn_cosine_distance", -1)]
for model in ("bert", "cnn"):
    for locus, fn in (("full", "fullits_queries"), ("ITS2", "pilot_queries")):
        rows = {r["id"]: r for r in tsv(R + f"{model}__{fn}.tsv")}
        qs = [q for q in ok[locus][model] if q in rows]
        y = [ok[locus][model][q] for q in qs]
        out = []
        for c, sgn in cols:
            aurc, top = curve([sgn * float(rows[q][c]) for q in qs], y)
            out.append(f"{c}: {aurc:.3f}/{100*top:.1f}")
        print(f"{model} {locus} n={len(qs)} acc={100*np.mean(y):.1f} | " + "  ".join(out))
