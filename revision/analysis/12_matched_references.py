"""Table 8: all five methods on the matched references (kit part 3), family recovery by
reference/training locus x query locus x stratum. Also genus recovery on seen genera and
a family-resampled 95% interval for each MycoAI-vs-alignment gap. Writes table8_rows.tex."""
import csv, re, sys
import numpy as np

# ---- repository paths (revision/analysis/ is two levels below the repository root)
from pathlib import Path as _Path
HERE = _Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "data"                      # the repository's data/ (truth, predictions, scored)
RES = _Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "revision" / "results"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

R = str(RES / "matched") + "/"
K = str(DATA / "truth") + "/"
TF = {r["qid"]: r for r in csv.DictReader(open(K + "fullits_truth.tsv"), delimiter="\t")}
T2 = {r["qid"]: r for r in csv.DictReader(open(K + "pilot_truth.tsv"), delimiter="\t")}
mp = {r["target"]: r for r in csv.DictReader(open(R + "matched_map.tsv"), delimiter="\t")}
mgen = {r["genus"] for r in mp.values()}


def hits(fn):
    out = {}
    for line in open(fn):
        p = line.rstrip("\n").split("\t")
        if len(p) > 1 and p[0] not in out:
            m = mp.get(p[1].split(";")[0], {})
            out[p[0]] = (m.get("family", ""), m.get("genus", ""))
    return out


def taxf(fn):
    out = {}
    for line in open(fn):
        p = line.rstrip("\n").split("\t")
        if len(p) > 1 and p[0] not in out:
            f = re.search(r"f:([^,(\t]+)", p[1]); g = re.search(r"g:([^,(\t]+)", p[1])
            out[p[0]] = (f.group(1) if f else "", g.group(1) if g else "")
    return out


def myco(fn):
    return {r["id"]: (r["family"], r["genus"]) for r in csv.DictReader(open(fn))}


Q = {"full": ("fullq", "fullits_queries", TF), "its2": ("its2q", "pilot_queries", T2)}
F = {"full": ("fullitsref", "fullits"), "its2": ("its2ref", "its2")}
calls = {}
for fit in ("full", "its2"):
    for ql in ("full", "its2"):
        qa, qb, _ = Q[ql]
        calls[("alignment", fit, ql)] = hits(R + f"aln_{qa}__{F[fit][0]}.hits")
        calls[("SINTAX", fit, ql)] = taxf(R + f"sintax_{qa}__{F[fit][0]}.tsv")
        calls[("HiTaC", fit, ql)] = taxf(R + f"hitac/matched_{F[fit][1]}_sintax__{qb}.tsv")
        calls[("MycoAI-BERT", fit, ql)] = myco(R + f"preds/bert_{F[fit][1]}__{qb}.csv")
        calls[("MycoAI-CNN", fit, ql)] = myco(R + f"preds/cnn_{F[fit][1]}__{qb}.csv")


def rate(c, T, st, rank=0):
    qs = [q for q in T if T[q]["stratum"] == st]
    key = "family" if rank == 0 else "genus"
    return 100 * sum(c.get(q, ("", ""))[rank] == T[q][key] for q in qs) / len(qs)


def boot_gap(c1, c2, T, st, B=2000, seed=7):
    qs = [q for q in T if T[q]["stratum"] == st]
    fams = sorted({T[q]["family"] for q in qs})
    idx = {f: [i for i, q in enumerate(qs) if T[q]["family"] == f] for f in fams}
    d = np.array([(c1.get(q, ("",))[0] == T[q]["family"]) - (c2.get(q, ("",))[0] == T[q]["family"])
                  for q in qs], float)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        pick = rng.integers(0, len(fams), len(fams))
        ii = np.concatenate([idx[fams[j]] for j in pick])
        out.append(100 * d[ii].mean())
    return np.percentile(out, [2.5, 97.5])


meths = ["alignment", "SINTAX", "HiTaC", "MycoAI-BERT", "MycoAI-CNN"]
print(f"matched reference genera {len(mgen)}; seen queries whose genus it holds: "
      f"{sum(1 for t in TF.values() if t['stratum'] == 'A' and t['genus'] in mgen)} of 3330")
lines = []
for m in meths:
    for fit in ("full", "its2"):
        v = []
        for ql in ("full", "its2"):
            T = Q[ql][2]
            v += [rate(calls[(m, fit, ql)], T, "A"), rate(calls[(m, fit, ql)], T, "B")]
        g = [rate(calls[(m, fit, ql)], Q[ql][2], "A", 1) for ql in ("full", "its2")]
        print(f"{m:12s} fit {fit:4s} | full q: {v[0]:5.1f} {v[1]:5.1f} | ITS2 q: {v[2]:5.1f} {v[3]:5.1f} | genus seen {g[0]:5.1f} {g[1]:5.1f}")
        lines.append((m, fit, v))
print("\ngaps, alignment minus model, same fit and query locus (family-resampled 95% CI):")
for m in ("MycoAI-BERT", "MycoAI-CNN", "HiTaC", "SINTAX"):
    for fit, ql in (("full", "full"), ("its2", "its2"), ("full", "its2")):
        T = Q[ql][2]
        for st in ("A", "B"):
            a = rate(calls[("alignment", fit, ql)], T, st); b = rate(calls[(m, fit, ql)], T, st)
            lo, hi = boot_gap(calls[("alignment", fit, ql)], calls[(m, fit, ql)], T, st)
            print(f"  {m:12s} fit {fit:4s} q {ql:4s} {'seen' if st == 'A' else 'novel':5s}: {a - b:5.1f} [{lo:.1f}, {hi:.1f}]")
with open(str(OUT / "table8_rows.tex"), "w") as o:
    names = {"alignment": "alignment", "SINTAX": "SINTAX", "HiTaC": "HiTaC",
             "MycoAI-BERT": "MycoAI-BERT, retrained", "MycoAI-CNN": "MycoAI-CNN, retrained"}
    for m, fit, v in lines:
        lab = names[m] if fit == "full" else ""
        o.write(f"{lab:24s} & {'full ITS' if fit == 'full' else 'ITS2    '} & " +
                " & ".join(f"{x:.1f}" for x in v) + " \\\\\n")
