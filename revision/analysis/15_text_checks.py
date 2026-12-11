#!/usr/bin/env python3
"""Values quoted in the text that no table holds: exact (unrounded) differences behind the
Section 3.2 and 3.7 figures, the overlap counts, gaps on the groups of Section 3.1, donor
length matching and donor draws on the redesigned arms, and a few further checks
(donor share of arm (iv) inputs, token-window cuts on masked inputs, SINTAX run-to-run
agreement, HiTaC genus recovery, MycoAI-CNN on the 4-mer shuffle)."""
import csv
import re
import statistics
import sys
from collections import defaultdict

# ---- repository paths (revision/analysis/ is two levels below the repository root)
from pathlib import Path as _Path
HERE = _Path(__file__).resolve().parent
REPO = HERE.parents[1]
_RES = _Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "revision" / "results"
R = str(_RES) + "/"
DATA = str(REPO / "data") + "/"
KIT = DATA + "truth/"
S = DATA + "scored/"


def tsv(p):
    with open(p) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def ok(v):
    return v in ("1", "True")


TF = {r["qid"]: r for r in tsv(KIT + "fullits_truth.tsv")}
T2 = {r["qid"]: r for r in tsv(KIT + "pilot_truth.tsv")}
TRUTH = {"full": TF, "its2": T2}

# ------------------------------------------------ Table 1 per-query correctness (published run)
def table1():
    fam, gen = defaultdict(dict), defaultdict(dict)
    spec = {"full": {"alignment": ("matched_matched.tsv", "align_family", "align_genus"),
                     "SINTAX": ("sintax_perquery.tsv", "sintax_family", "sintax_genus"),
                     "MycoAI-BERT": ("bert_matched.tsv", "clf_family", "clf_genus"),
                     "MycoAI-CNN": ("matched_matched.tsv", "clf_family", "clf_genus")},
            "its2": {"alignment": ("its2_cnn_matched.tsv", "align_family", "align_genus"),
                     "SINTAX": ("sintax_its2_perquery.tsv", "sintax_family", "sintax_genus"),
                     "MycoAI-BERT": ("its2_bert_matched.tsv", "clf_family", "clf_genus"),
                     "MycoAI-CNN": ("its2_cnn_matched.tsv", "clf_family", "clf_genus")}}
    for loc, d in spec.items():
        T = TRUTH[loc]
        for m, (fn, fc, gc) in d.items():
            rows = {r["qid"]: r for r in tsv(S + fn)}
            fam[(loc, m)] = {q: rows[q][fc] == T[q]["family"] if q in rows else False for q in T}
            gen[(loc, m)] = {q: rows[q][gc] == T[q]["genus"] if q in rows else False for q in T}
    for loc, fn in (("full", "refit_full_fullits_perquery.tsv"), ("its2", "refit_its2_its2_perquery.tsv")):
        rows = {r["qid"]: r for r in tsv(S + fn)}
        fam[(loc, "HiTaC")] = {q: ok(rows[q]["fam_ok"]) if q in rows else False for q in TRUTH[loc]}
    return fam, gen


def pct(d, T, st):
    qs = [q for q in T if T[q]["stratum"] == st]
    return 100 * sum(d[q] for q in qs) / len(qs), sum(d[q] for q in qs), len(qs)


fam, gen = table1()
M5 = ["alignment", "SINTAX", "HiTaC", "MycoAI-BERT", "MycoAI-CNN"]
print("== Table 1 family recovery (exact) and full -> ITS2 drops")
for st in ("A", "B"):
    for m in M5:
        f, nf, n = pct(fam[("full", m)], TF, st)
        i, ni, _ = pct(fam[("its2", m)], T2, st)
        print(f"  {st} {m:12s} full {f:7.3f} ({nf}/{n})  its2 {i:7.3f} ({ni})  drop {f - i:7.3f}"
              f"  retention {100 * ni / nf:7.3f}")
print("== genus, seen")
for m in ["alignment", "SINTAX", "MycoAI-BERT", "MycoAI-CNN"]:
    f, nf, n = pct(gen[("full", m)], TF, "A")
    i, ni, _ = pct(gen[("its2", m)], T2, "A")
    print(f"  {m:12s} full {f:7.3f}  its2 {i:7.3f}  drop {f - i:7.3f}")

print("== BERT pooled native family recovery (full)")
qs = list(TF)
print(f"  {100 * sum(fam[('full', 'MycoAI-BERT')][q] for q in qs) / len(qs):.3f} over {len(qs)}")

print("== ITS2 gaps classical - MycoAI (exact)")
for st in ("A", "B"):
    g = []
    for c in ["alignment", "SINTAX", "HiTaC"]:
        for mm in ["MycoAI-BERT", "MycoAI-CNN"]:
            g.append((pct(fam[("its2", c)], T2, st)[0] - pct(fam[("its2", mm)], T2, st)[0], c, mm))
    g.sort()
    print(f"  {st}: min {g[0][0]:.3f} {g[0][1:]}  max {g[-1][0]:.3f} {g[-1][1:]}")

# ------------------------------------------------ HiTaC locus grid (published files)
print("== HiTaC locus grid, seen (exact)")
grid = {}
for fit in ("full", "its2"):
    for ql, T in (("fullits", TF), ("its2", T2)):
        rows = {r["qid"]: r for r in tsv(S + f"refit_{fit}_{ql}_perquery.tsv")}
        for st in ("A", "B"):
            qs = [q for q in T if T[q]["stratum"] == st]
            grid[(fit, ql, st)] = 100 * sum(ok(rows[q]["fam_ok"]) for q in qs if q in rows) / len(qs)
for k, v in sorted(grid.items()):
    print(f"  fit {k[0]:4s} queries {k[1]:7s} {k[2]} {v:7.3f}")
print(f"  lost by full fit on ITS2 queries (seen): {grid[('full', 'fullits', 'A')] - grid[('full', 'its2', 'A')]:.3f}")
print(f"  returned by ITS2 fit (seen): {grid[('its2', 'its2', 'A')] - grid[('full', 'its2', 'A')]:.3f}")
print(f"  ITS2 fit on full queries cost (seen): {grid[('its2', 'its2', 'A')] - grid[('its2', 'fullits', 'A')]:.3f}")

# ------------------------------------------------ overlap groups
ov = {r["qid"]: r for r in tsv(R + "overlap/overlap_labels_full.tsv")}
for st in ("A", "B"):
    qs = [q for q in TF if TF[q]["stratum"] == st]
    ident = sum(1 for q in qs if q in ov and ov[q]["best_id"] not in ("", "NA") and float(ov[q]["best_id"]) >= 100.0)
    ge99 = sum(1 for q in qs if q in ov and ov[q]["best_id"] not in ("", "NA") and float(ov[q]["best_id"]) >= 99.0)
    print(f"== overlap {st}: identical {ident} ({100 * ident / len(qs):.2f}%), >=99% {ge99} ({100 * ge99 / len(qs):.2f}%)")


def grp(q):
    r = ov.get(q)
    if not r or r["best_id"] in ("", "NA") or float(r["best_id"]) < 99.0:
        return "none"
    f = r["family"]
    if f in ("", "?"):
        return "nolabel"
    return "same" if f == TF[q]["family"] else "other"


print("== gaps on seen 'none' group (no >=99% training sequence), Table 1 run")
qs = [q for q in TF if TF[q]["stratum"] == "A" and grp(q) == "none"]
acc = {m: 100 * sum(fam[("full", m)][q] for q in qs) / len(qs) for m in M5}
print(f"  n={len(qs)} " + " ".join(f"{m} {v:.2f}" for m, v in acc.items()))
gaps = sorted((acc[c] - acc[mm], c, mm) for c in ["alignment", "SINTAX", "HiTaC"] for mm in ["MycoAI-BERT", "MycoAI-CNN"])
print(f"  gaps min {gaps[0]}  max {gaps[-1]}")
qs = [q for q in TF if TF[q]["stratum"] == "B" and grp(q) != "none"]
print(f"== novel with >=99% (n={len(qs)}): " + " ".join(
    f"{m} {sum(fam[('full', m)][q] for q in qs)}" for m in M5))

# ------------------------------------------------ redesigned arms: length matching
man = tsv(R + "arms/arms_manifest.tsv")
lin = {r["qid"]: r for r in tsv(R + "arms/lineage.tsv")}
for arm in ("far", "near"):
    rows = [r for r in man if r["arm"] == arm]
    off = [r for r in rows if abs(int(r["q_up_len"]) - int(r["d_up_len"])) > 10]
    print(f"== {arm}: {len(off)} of {len(rows)} inputs ({100 * len(off) / len(rows):.2f}%) outside 10 bp, "
          f"{len(set(r['qid'] for r in off))} queries, max {max(abs(int(r['q_up_len']) - int(r['d_up_len'])) for r in off)} bp")


def first_hits(p, mp):
    out = {}
    with open(p) as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if c[0] in out:
                continue
            t = mp.get(c[1].split(";")[0])
            out[c[0]] = t["family"] if t else ""
    return out


def taxf(p):
    out = {}
    with open(p) as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if c[0] in out:
                continue
            m = re.search(r"f:([^,(\t]+)", c[1] if len(c) > 1 else "")
            out[c[0]] = m.group(1) if m else ""
    return out


def myco(p):
    with open(p) as f:
        return {r["id"]: r["family"] for r in csv.DictReader(f)}


mp = {r["target"]: r for r in tsv(R + "arms/map_fullref.tsv")}
calls = {"alignment": first_hits(R + "arms/arms_align.hits", mp), "SINTAX": taxf(R + "arms/arms_sintax.tsv"),
         "HiTaC": taxf(R + "arms/arms_hitac.tsv"), "MycoAI-BERT": myco(R + "arms/arms_bert.csv"),
         "MycoAI-CNN": myco(R + "arms/arms_cnn.csv")}
for arm in ("far", "near"):
    rows = [r for r in man if r["arm"] == arm]
    for m, c in calls.items():
        def share(rs):
            return 100 * sum(c.get(r["variant"], "") == lin[r["donor_qid"]]["family"] for r in rs) / len(rs)
        allv = share(rows)
        matched = share([r for r in rows if abs(int(r["q_up_len"]) - int(r["d_up_len"])) <= 10])
        draws = [share([r for r in rows if r["variant"].endswith(f"__{k}")]) for k in (1, 2, 3)]
        print(f"  {arm} {m:12s} all {allv:6.2f}  matched-only {matched:6.2f}  diff {matched - allv:+.2f}  "
              f"draws {min(draws):.2f}-{max(draws):.2f} (spread {max(draws) - min(draws):.2f})")

# ------------------------------------------------ arm (iv): share of each input the donor supplies
tok = tsv(R + "token/token_window_perquery.tsv")
up, non_its2 = [], []
for r in tok:
    if r["file"] != "arm4_hetero.fasta" or r["its2_start"] in ("", "NA") or r["its2_bp"] in ("", "NA"):
        continue
    bp, st, ln = int(r["bp"]), int(r["its2_start"]), int(r["its2_bp"])
    up.append(st / bp)
    non_its2.append((bp - ln) / bp)
print(f"== arm (iv), {len(up)} inputs: median upstream share {statistics.median(up):.3f}, "
      f"median share outside ITS2 (upstream + LSU remnant) {statistics.median(non_its2):.3f}")

# ------------------------------------------------ token window on masked inputs: which records lose ITS2
cut, native_cut, native_len = defaultdict(set), set(), {}
for r in tsv(R + "token/token_window_arms_perquery.tsv"):
    p = r["qid"].split("__")
    if len(p) < 2 or not (p[1].startswith("m") and p[1][1:].isdigit()):
        continue
    if r["its2_kept_bp"] in ("", "NA") or r["its2_bp"] in ("", "NA", "0"):
        continue
    if p[1] == "m0":
        native_len[p[0]] = int(r["bp"])
    if int(float(r["its2_kept_bp"])) == 0:
        cut[p[0]].add(p[1])
        if p[1] == "m0":
            native_cut.add(p[0])
print(f"== masked inputs losing all of ITS2 come from {len(cut)} records; "
      f"{len([q for q in cut if q not in native_cut])} of them keep ITS2 when unmasked; lengths "
      + ", ".join(str(native_len.get(q)) for q in sorted(cut)))

# ------------------------------------------------ SINTAX: the revision rerun against the published run
pub = {"full": {r["qid"]: r["sintax_family"] for r in tsv(S + "sintax_perquery.tsv")},
       "its2": {r["qid"]: r["sintax_family"] for r in tsv(S + "sintax_its2_perquery.tsv")}}
rerun = {"full": taxf(R + "sintax/fullq__fullref.tsv"), "its2": taxf(R + "sintax/its2q__its2ref.tsv")}
for loc in ("full", "its2"):
    T = TRUTH[loc]
    same = sum(rerun[loc].get(q, "") == pub[loc].get(q, "") for q in T)
    line = f"== SINTAX {loc}: rerun repeats {same}/{len(T)} published family calls ({100 * same / len(T):.1f}%)"
    for st in ("A", "B"):
        qs = [q for q in T if T[q]["stratum"] == st]
        a = 100 * sum(pub[loc].get(q, "") == T[q]["family"] for q in qs) / len(qs)
        b = 100 * sum(rerun[loc].get(q, "") == T[q]["family"] for q in qs) / len(qs)
        line += f"; {st} published {a:.2f} rerun {b:.2f} (diff {b - a:+.2f})"
    print(line)

# ------------------------------------------------ HiTaC genus recovery, published calls (Table 1 genus column)
def taxg(p):
    out = {}
    with open(p) as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            if c[0] in out:
                continue
            m = re.search(r"g:([^,(\t]+)", c[1] if len(c) > 1 else "")
            out[c[0]] = m.group(1) if m else ""
    return out


P = DATA + "predictions/"
for loc, fn in (("full", "align_ref_sintax__fullits_queries.tsv"), ("its2", "align_ref_its2_sintax__pilot_queries.tsv")):
    g, T = taxg(P + fn), TRUTH[loc]
    qs = [q for q in T if T[q]["stratum"] == "A"]
    print(f"== HiTaC {loc} genus recovery, seen: {100 * sum(g.get(q, '') == T[q]['genus'] for q in qs) / len(qs):.3f}")

# ------------------------------------------------ MycoAI-CNN on the 4-mer-preserving shuffle
nat = {r["id"]: r for r in csv.DictReader(open(P + "fullits_classified.csv"))}
k4 = {r["id"].split("__")[0]: r for r in csv.DictReader(open(R + "arms/arms_cnn.csv")) if "__k4shuf" in r["id"]}
ranks = ["phylum", "class", "order", "family", "genus", "species"]
same = sum(all(nat[q][k] == r[k] for k in ranks) for q, r in k4.items() if q in nat)
print(f"== MycoAI-CNN, 4-mer shuffle: identical calls at every rank for {same} of {len(k4)} inputs")
