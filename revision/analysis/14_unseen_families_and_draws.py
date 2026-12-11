"""Unseen families (order and class recovery) and five repeated draws (family recovery),
kit part 3 step 6-7. Alignment ranks come from ref_lineage.tsv.gz (paper references) or
the per-draw maps."""
import csv, gzip, re, sys
import numpy as np

# ---- repository paths (revision/analysis/ is two levels below the repository root)
from pathlib import Path as _Path
HERE = _Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "data"                      # the repository's data/ (truth, predictions, scored)
RES = _Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "revision" / "results"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

R = str(RES / "extra") + "/"
S = str(DATA / "scored") + "/"
K = str(DATA / "truth") + "/"
RANKS = ("phylum", "class", "order", "family", "genus")
lin = {r["target"]: r for r in csv.DictReader(gzip.open(R + "ref_lineage.tsv.gz", "rt"), delimiter="\t")}


def hits(fn, mp):
    out = {}
    for line in open(fn):
        p = line.rstrip("\n").split("\t")
        if len(p) > 1 and p[0] not in out:
            out[p[0]] = mp.get(p[1].split(";")[0], {})
    return out


def taxf(fn):
    out = {}
    for line in open(fn):
        p = line.rstrip("\n").split("\t")
        if len(p) > 1 and p[0] not in out:
            d = {}
            for k, rk in zip("pcofg", RANKS):
                m = re.search(rf"{k}:([^,(\t]+)", p[1])
                d[rk] = m.group(1) if m else ""
            out[p[0]] = d
    return out


def myco(fn):
    return {r["id"]: r for r in csv.DictReader(open(fn))}


# ---- unseen families
U = R + "unseenfam/"
T = {r["qid"]: r for r in csv.DictReader(open(U + "truth.tsv"), delimiter="\t")}
print(f"unseen families: {len(T)} genera, {len({t['family'] for t in T.values()})} families, "
      f"{len({t['order'] for t in T.values()})} orders")
ref_orders = {r["order"] for r in lin.values()}
ref_classes = {r["class"] for r in lin.values()}
print(f"  order present in the paper's references for {sum(t['order'] in ref_orders for t in T.values())}, "
      f"class for {sum(t['class'] in ref_classes for t in T.values())}")
for loc in ("full", "its2"):
    calls = {"alignment": hits(U + f"aln_{loc}.hits", lin), "SINTAX": taxf(U + f"sintax_{loc}.tsv"),
             "HiTaC": taxf(U + f"hitac_{loc}.tsv"), "MycoAI-BERT": myco(U + f"bert_{loc}.csv"),
             "MycoAI-CNN": myco(U + f"cnn_{loc}.csv")}
    for m, c in calls.items():
        v = [100 * sum(c.get(q, {}).get(rk, "") == T[q][rk] for q in T) / len(T) for rk in ("class", "order")]
        print(f"  {loc:4s} {m:12s} class {v[0]:5.1f} order {v[1]:5.1f}")

# ---- repeated draws, plus the paper's own draw (draw 42) from the published per-query tables
def per(fn, col):
    return {r["qid"]: r[col] in ("1", "True") for r in csv.DictReader(open(S + fn), delimiter="\t")}


TF = {r["qid"]: r for r in csv.DictReader(open(K + "fullits_truth.tsv"), delimiter="\t")}
T2 = {r["qid"]: r for r in csv.DictReader(open(K + "pilot_truth.tsv"), delimiter="\t")}
paper = {"full": {"alignment": per("matched_matched.tsv", "align_fam_ok"), "SINTAX": per("sintax_perquery.tsv", "fam_ok"),
                  "MycoAI-BERT": per("bert_matched.tsv", "clf_fam_ok"), "MycoAI-CNN": per("matched_matched.tsv", "clf_fam_ok")},
         "its2": {"alignment": per("its2_cnn_matched.tsv", "align_fam_ok"), "SINTAX": per("sintax_its2_perquery.tsv", "fam_ok"),
                  "MycoAI-BERT": per("its2_bert_matched.tsv", "clf_fam_ok"), "MycoAI-CNN": per("its2_cnn_matched.tsv", "clf_fam_ok")}}
res = {}
for loc, TT in (("full", TF), ("its2", T2)):
    for st in ("A", "B"):
        for m in paper[loc]:
            qs = [q for q in TT if TT[q]["stratum"] == st]
            res[("42", loc, st, m)] = 100 * sum(paper[loc][m].get(q, False) for q in qs) / len(qs)
for d in range(101, 106):
    D = R + f"draw{d}/"
    T = {r["qid"]: r for r in csv.DictReader(open(D + "truth.tsv"), delimiter="\t")}
    for loc in ("full", "its2"):
        mp = {r["target"]: r for r in csv.DictReader(open(D + f"ref_{loc}_map.tsv"), delimiter="\t")}
        calls = {"alignment": hits(D + f"aln_{loc}.hits", mp), "SINTAX": taxf(D + f"sintax_{loc}.tsv"),
                 "MycoAI-BERT": myco(D + f"bert_{loc}.csv"), "MycoAI-CNN": myco(D + f"cnn_{loc}.csv")}
        for st in ("A", "B"):
            qs = [q for q in T if T[q]["stratum"] == st]
            for m, c in calls.items():
                res[(str(d), loc, st, m)] = 100 * sum(c.get(q, {}).get("family", "") == T[q]["family"] for q in qs) / len(qs)
    if d == 101:
        print(f"\ndraw sizes: seen {sum(t['stratum'] == 'A' for t in T.values())}, novel {sum(t['stratum'] == 'B' for t in T.values())}")
draws = ["42"] + [str(d) for d in range(101, 106)]
print("\nfamily recovery across the six draws (paper's draw first):")
for loc in ("full", "its2"):
    for st in ("A", "B"):
        for m in ("alignment", "SINTAX", "MycoAI-BERT", "MycoAI-CNN"):
            v = [res[(d, loc, st, m)] for d in draws]
            print(f"  {loc:4s} {'seen' if st == 'A' else 'novel':5s} {m:12s} " + " ".join(f"{x:5.1f}" for x in v) +
                  f"   range {min(v):.1f}-{max(v):.1f}")
        for m in ("MycoAI-BERT", "MycoAI-CNN"):
            g = [res[(d, loc, st, "alignment")] - res[(d, loc, st, m)] for d in draws]
            print(f"  {loc:4s} {'seen' if st == 'A' else 'novel':5s} gap alignment - {m:11s} " +
                  " ".join(f"{x:5.1f}" for x in g) + f"   range {min(g):.1f}-{max(g):.1f}")
