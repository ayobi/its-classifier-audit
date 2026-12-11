"""R4.8: does BERT's 254-token window cut ITS2 out of the inputs, and does it matter for arm (iv)?"""
import csv, sys
from collections import defaultdict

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
don = {r["qid"]: r for r in csv.DictReader(open(K + "arm4_donors.tsv"), delimiter="\t")}
tok = defaultdict(dict)
for r in csv.DictReader(open(R2 + "/token/token_window_perquery.tsv"), delimiter="\t"):
    tok[r["file"]][r["qid"]] = r
def num(x):
    try:
        v = float(x)
        return None if v != v else v
    except (TypeError, ValueError):
        return None
def has_its2(r): return (num(r["its2_bp"]) or 0) > 0 and num(r["its2_kept_bp"]) is not None
def preds(fn):
    return {r["id"]: r for r in csv.DictReader(open(P + fn))}
# per-file summary, split by stratum
for f, d in tok.items():
    for st in ("A", "B", "all"):
        qs = [q for q in d if st == "all" or TF.get(q, {}).get("stratum") == st]
        over = sum(1 for q in qs if int(float(d[q]["tokens"])) > 254)
        cut = [q for q in qs if has_its2(d[q]) and num(d[q]["its2_kept_bp"]) < num(d[q]["its2_bp"])]
        full = [q for q in cut if num(d[q]["its2_kept_bp"]) == 0]
        noits2 = sum(1 for q in qs if not has_its2(d[q]))
        print(f"{f:24s} {st:3s} n={len(qs):5d} over={over:4d} ({100*over/max(1,len(qs)):.1f}%) its2 cut={len(cut):4d} fully={len(full):4d} no-ITS2-located={noits2}")
print()
# arm (iv): agreement with query vs donor, all inputs vs inputs whose ITS2 is fully inside the window
for model, fn in (("BERT", "arm4_hetero_bert.csv"), ("CNN", "arm4_hetero_cnn.csv")):
    pr = preds(fn)
    d4 = tok["arm4_hetero.fasta"]
    for label, keep in (("all", lambda q: True),
                        ("ITS2 whole in window", lambda q: has_its2(d4[q]) and num(d4[q]["its2_kept_bp"]) == num(d4[q]["its2_bp"])),
                        ("ITS2 fully cut", lambda q: has_its2(d4[q]) and num(d4[q]["its2_kept_bp"]) == 0)):
        for st in ("A", "all"):
            qs = [q for q in don if q in pr and q in d4 and keep(q) and (st == "all" or TF[q]["stratum"] == st)]
            n = len(qs)
            def rate(rank, who):
                ok = 0
                for q in qs:
                    tgt = TF[q] if who == "query" else TF[don[q]["donor_qid"]]
                    if rank == "phylum":
                        t = don[q]["query_phylum"] if who == "query" else don[q]["donor_phylum"]
                    else:
                        t = tgt[rank]
                    ok += pr[q][rank] == t
                return 100 * ok / max(1, n)
            print(f"{model:4s} {label:22s} {st:3s} n={n:5d}  family: query {rate('family','query'):5.1f} donor {rate('family','donor'):5.1f}"
                  f" | phylum: query {rate('phylum','query'):5.1f} donor {rate('phylum','donor'):5.1f}")
