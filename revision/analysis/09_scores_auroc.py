"""Novelty AUROC (seen vs novel genus) for each MycoAI uncertainty score (kit part 2, step 6)."""
import csv, sys, bisect

# ---- repository paths (revision/analysis/ is two levels below the repository root)
from pathlib import Path as _Path
HERE = _Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "data"                      # the repository's data/ (truth, predictions, scored)
RES = _Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "revision" / "results"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
R = str(RES / "scores") + "/"
K = str(DATA / "truth") + "/"
TF = {r["qid"]: r for r in csv.DictReader(open(K + "fullits_truth.tsv"), delimiter="\t")}
T2 = {r["qid"]: r for r in csv.DictReader(open(K + "pilot_truth.tsv"), delimiter="\t")}
def auroc(pos, neg):
    neg = sorted(neg); s = 0.0
    for x in pos:
        lo = bisect.bisect_left(neg, x); hi = bisect.bisect_right(neg, x); s += lo + 0.5 * (hi - lo)
    return s / (len(pos) * len(neg))
cols = [("p_family", 1), ("p_genus", 1), ("entropy_family", -1), ("entropy_genus", -1),
        ("energy_family", -1), ("energy_genus", -1), ("nn_cosine_distance", -1)]
print(f"{'model':5s} {'locus':5s} " + " ".join(f"{c:>18s}" for c, _ in cols))
for model in ("bert", "cnn"):
    for locus, fn, T in (("full", "fullits_queries", TF), ("ITS2", "pilot_queries", T2)):
        rows = {r["id"]: r for r in csv.DictReader(open(R + f"{model}__{fn}.tsv"), delimiter="\t")}
        vals = []
        for c, sgn in cols:
            pos = [sgn * float(rows[q][c]) for q in T if T[q]["stratum"] == "A" and q in rows]
            neg = [sgn * float(rows[q][c]) for q in T if T[q]["stratum"] == "B" and q in rows]
            vals.append(auroc(pos, neg))
        print(f"{model:5s} {locus:5s} " + " ".join(f"{v:18.3f}" for v in vals))
