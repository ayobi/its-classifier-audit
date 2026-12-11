"""Table 4: arm (i) and (iv) agreement with query and donor lineage, all ranks, both models."""
import csv, sys

# ---- repository paths (revision/analysis/ is two levels below the repository root)
from pathlib import Path as _Path
HERE = _Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "data"                      # the repository's data/ (truth, predictions, scored)
RES = _Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "revision" / "results"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
R = str(RES) + "/"
P = str(DATA / "predictions") + "/"
K = str(DATA / "truth") + "/"
lin = {r["qid"]: r for r in csv.DictReader(open(R + "arms/lineage.tsv"), delimiter="\t")}
don = {r["qid"]: r for r in csv.DictReader(open(K + "arm4_donors.tsv"), delimiter="\t")}
ranks = ["phylum", "class", "order", "family", "genus"]
def pred(fn): return {r["id"]: r for r in csv.DictReader(open(P + fn))}
qs = [q for q in don if q in lin and don[q]["donor_qid"] in lin]
print("records with query and donor lineage:", len(qs), "of", len(don))
for model, f1, f4 in (("CNN", "arm1_its2_cnn.csv", "arm4_hetero_cnn.csv"), ("BERT", "its2_bert_classified.csv", "arm4_hetero_bert.csv")):
    for arm, fn in (("(i)", f1), ("(iv)", f4)):
        p = pred(fn)
        for who in ("query", "donor"):
            vals = []
            for rk in ranks:
                ok = n = 0
                for q in qs:
                    if q not in p: continue
                    tgt = lin[q] if who == "query" else lin[don[q]["donor_qid"]]
                    n += 1; ok += p[q][rk] == tgt[rk]
                vals.append(100 * ok / n)
            print(f"{model:4s} {arm:4s} {who:5s} n={n} " + " ".join(f"{v:5.1f}" for v in vals))
