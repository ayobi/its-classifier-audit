"""ITS1 protocol (kit part 2): family and genus recovery by stratum for all five methods."""
import csv, re, sys

# ---- repository paths (revision/analysis/ is two levels below the repository root)
from pathlib import Path as _Path
HERE = _Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "data"                      # the repository's data/ (truth, predictions, scored)
RES = _Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "revision" / "results"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
R = str(RES / "its1") + "/"
K = str(DATA / "truth") + "/"
TF = {r["qid"]: r for r in csv.DictReader(open(K + "fullits_truth.tsv"), delimiter="\t")}
mp = {r["target"]: r for r in csv.DictReader(open(R + "map_fullref.tsv"), delimiter="\t")}
def taxfile(fn):
    out = {}
    for line in open(fn):
        p = line.rstrip("\n").split("\t")
        if len(p) > 1 and p[0] not in out:
            f = re.search(r"f:([^,(\t]+)", p[1]); g = re.search(r"g:([^,(\t]+)", p[1])
            out[p[0].split("|")[0]] = (f.group(1) if f else "", g.group(1) if g else "")
    return out
def hits(fn):
    out = {}
    for line in open(fn):
        p = line.rstrip("\n").split("\t")
        if len(p) > 1 and p[0] not in out:
            m = mp.get(p[1].split(";")[0], {})
            out[p[0].split("|")[0]] = (m.get("family", ""), m.get("genus", ""))
    return out
def myco(fn):
    return {r["id"].split("|")[0]: (r["family"], r["genus"]) for r in csv.DictReader(open(R + fn))}
qids = set(myco("its1_cnn.csv"))
calls = {"alignment": hits(R + "its1_align.hits"), "SINTAX": taxfile(R + "its1_sintax.tsv"),
         "HiTaC": taxfile(R + "its1_ref_sintax__q.ITS1.tsv"), "MycoAI-BERT": myco("its1_bert.csv"),
         "MycoAI-CNN": myco("its1_cnn.csv")}
for m, c in calls.items():
    out = []
    for st in ("A", "B"):
        qs = [q for q in qids if TF[q]["stratum"] == st]
        f = 100 * sum(c.get(q, ("", ""))[0] == TF[q]["family"] for q in qs) / len(qs)
        g = 100 * sum(c.get(q, ("", ""))[1] == TF[q]["genus"] for q in qs) / len(qs)
        out.append((f, g, len(qs)))
    print(f"{m:12s} seen fam {out[0][0]:5.1f} (n={out[0][2]}) genus {out[0][1]:5.1f} | novel fam {out[1][0]:5.1f} (n={out[1][2]})")
