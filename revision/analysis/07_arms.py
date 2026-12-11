"""Score the redesigned perturbation arms (kit part 2) for all five methods.

Per arm and method: family recovery (query's family) by stratum, and for donor arms the
share of predictions naming the donor's family (pooled), with the range over the three
donor draws. Truncation by variant, masking by the region the window covers, both
against the same queries' native result. Writes arms_summary.tsv and prints a digest."""
import csv, re, sys
from collections import defaultdict

# ---- repository paths (revision/analysis/ is two levels below the repository root)
from pathlib import Path as _Path
HERE = _Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "data"                      # the repository's data/ (truth, predictions, scored)
RES = _Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "revision" / "results"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

R = str(RES) + "/"
K = str(DATA / "truth") + "/"
P = str(DATA / "predictions") + "/"
TF = {r["qid"]: r for r in csv.DictReader(open(K + "fullits_truth.tsv"), delimiter="\t")}
lin = {r["qid"]: r for r in csv.DictReader(open(R + "arms/lineage.tsv"), delimiter="\t")}
man = {r["variant"]: r for r in csv.DictReader(open(R + "arms/arms_manifest.tsv"), delimiter="\t")}
amap = {r["target"]: r for r in csv.DictReader(open(R + "arms/map_fullref.tsv"), delimiter="\t")}
hmap = {r["target"]: r for r in csv.DictReader(open(R + "hits/map_fullref.tsv"), delimiter="\t")}


def fam_of_tax(s):
    m = re.search(r"f:([^,(\t]+)", s or "")
    return m.group(1) if m else ""


def hits(fn, mp):
    out = {}
    for line in open(fn):
        p = line.rstrip("\n").split("\t")
        if len(p) < 2 or p[0] in out:
            continue
        out[p[0]] = mp.get(p[1].split(";")[0], {}).get("family", "")
    return out


def taxfile(fn):
    out = {}
    for line in open(fn):
        p = line.rstrip("\n").split("\t")
        if len(p) > 1 and p[0] not in out:
            out[p[0]] = fam_of_tax(p[1])
    return out


def mycoai(fn):
    return {r["id"]: r["family"] for r in csv.DictReader(open(fn))}


methods = ["alignment", "SINTAX", "HiTaC", "MycoAI-CNN", "MycoAI-BERT"]
arms = {
    "alignment": hits(R + "arms/arms_align.hits", amap),
    "SINTAX": taxfile(R + "arms/arms_sintax.tsv"),
    "HiTaC": taxfile(R + "arms/arms_hitac.tsv"),
    "MycoAI-CNN": mycoai(R + "arms/arms_cnn.csv"),
    "MycoAI-BERT": mycoai(R + "arms/arms_bert.csv"),
}
native = {
    "alignment": hits(R + "hits/fullq__fullref.hits", hmap),
    "SINTAX": taxfile(R + "sintax/fullq__fullref.tsv"),
    "HiTaC": taxfile(R + "hitac/align_ref_sintax__fullits_queries.tsv"),
    "MycoAI-CNN": mycoai(P + "fullits_classified.csv"),
    "MycoAI-BERT": mycoai(P + "fullits_bert_classified.csv"),
}


def fam(q):
    return TF[q]["family"]


def armkey(v):
    a = man[v]["arm"]
    if a in ("trunc",):
        return v.split("__")[1]          # t5_25 ... t3_100
    return a


groups = defaultdict(list)
for v, r in man.items():
    groups[armkey(v)].append(v)

rows = []
print(f"{'arm':10s} {'method':12s} {'n':>6s} {'seen':>6s} {'novel':>6s} {'native seen':>11s} | donor fam (pooled) [draw range] | query fam pooled")
order = ["far", "near", "dishuf", "k4shuf", "gcpad", "amp", "t5_25", "t5_50", "t5_75", "t5_100",
         "t3_25", "t3_50", "t3_75", "t3_100"]
for a in order:
    vs = groups.get(a, [])
    if not vs:
        continue
    for m in methods:
        pred = arms[m]
        res = {}
        for st in ("A", "B"):
            sel = [v for v in vs if TF[man[v]["qid"]]["stratum"] == st]
            ok = sum(pred.get(v) == fam(man[v]["qid"]) for v in sel)
            qs = sorted({man[v]["qid"] for v in sel})
            nat = sum(native[m].get(q) == fam(q) for q in qs)
            res[st] = (100 * ok / max(1, len(sel)), len(sel), 100 * nat / max(1, len(qs)))
        don = ""
        if a in ("far", "near"):
            by = defaultdict(lambda: [0, 0])
            tot = [0, 0]
            qtot = [0, 0]
            for v in vs:
                d = man[v]["donor_qid"]
                k = v.split("__")[-1]
                hit = pred.get(v) == TF[d]["family"]
                by[k][0] += hit; by[k][1] += 1
                tot[0] += hit; tot[1] += 1
                qtot[0] += pred.get(v) == fam(man[v]["qid"]); qtot[1] += 1
            rates = [100 * x / y for x, y in by.values()]
            don = f"{100 * tot[0] / tot[1]:5.1f} [{min(rates):.1f}-{max(rates):.1f}] | {100 * qtot[0] / qtot[1]:5.1f}"
        print(f"{a:10s} {m:12s} {res['A'][1] + res['B'][1]:6d} {res['A'][0]:6.1f} {res['B'][0]:6.1f} {res['A'][2]:11.1f} | {don}")
        rows.append((a, m, res['A'][1], res['A'][0], res['B'][1], res['B'][0], res['A'][2], res['B'][2], don))

with open(str(OUT / "arms_summary.tsv"), "w") as f:
    f.write("arm\tmethod\tn_seen\tseen\tn_novel\tnovel\tnative_seen_same_q\tnative_novel_same_q\tdonor\n")
    for r in rows:
        f.write("\t".join(str(x) if not isinstance(x, float) else f"{x:.6f}" for x in r) + "\n")

# masking: per method and region, share of windows that turn a correct native call wrong
print("\nmasking (500 queries): windows by region; % of windows whose family call is wrong where native was right")
mv = groups.get("mask", [])
for m in methods:
    pred = arms[m]
    agg = defaultdict(lambda: [0, 0])
    for v in mv:
        q = man[v]["qid"]
        if native[m].get(q) != fam(q):
            continue
        region = man[v]["detail"].split("|")[1]
        agg[region][1] += 1
        agg[region][0] += pred.get(v) != fam(q)
    print(f"  {m:12s} " + "  ".join(f"{k}: {100 * a / b:5.1f} (n={b})" for k, (a, b) in sorted(agg.items())))
