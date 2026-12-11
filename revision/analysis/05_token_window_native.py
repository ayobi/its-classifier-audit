"""R4.8 on native full-length queries: released BERT family recovery by whether ITS2 fits in the window."""
import csv, sys

# ---- repository paths (revision/analysis/ is two levels below the repository root)
from pathlib import Path as _Path
HERE = _Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "data"                      # the repository's data/ (truth, predictions, scored)
RES = _Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "revision" / "results"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
R2 = str(RES)
P = str(DATA / "predictions") + "/"
K = str(DATA / "truth") + "/"
TF = {r["qid"]: r for r in csv.DictReader(open(K + "fullits_truth.tsv"), delimiter="\t")}
d = {r["qid"]: r for r in csv.DictReader(open(R2 + "/token/token_window_perquery.tsv"), delimiter="\t")
     if r["file"] == "fullits_queries.fasta"}
pr = {r["id"]: r for r in csv.DictReader(open(P + "fullits_bert_classified.csv"))}
def num(x):
    try:
        v = float(x); return None if v != v else v
    except (TypeError, ValueError):
        return None
def grp(q):
    r = d[q]; b, k = num(r["its2_bp"]), num(r["its2_kept_bp"])
    if not b or k is None: return "ITS2 not located"
    if k == b: return "ITS2 whole in window"
    return "ITS2 fully cut" if k == 0 else "ITS2 partly cut"
for st in ("A", "B"):
    for g in ("all", "ITS2 whole in window", "ITS2 partly cut", "ITS2 fully cut", "ITS2 not located"):
        qs = [q for q in TF if TF[q]["stratum"] == st and q in pr and (g == "all" or grp(q) == g)]
        if not qs: continue
        ok = sum(pr[q]["family"] == TF[q]["family"] for q in qs)
        print(f"{'seen' if st=='A' else 'novel':5s} {g:22s} n={len(qs):5d} BERT family {100*ok/len(qs):5.1f}")
