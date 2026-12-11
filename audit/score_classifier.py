#!/usr/bin/env python3
"""score_classifier.py -- audit any fungal ITS classifier on the paper's paired queries.

The test set is 5,222 UNITE+INSD 2024 records, one per genus, each given twice: as the
full-length record (fullits_queries.fasta) and as the ITS2 subregion of the same record
(pilot_queries.fasta). Genera are split into "seen" (in the model's genus label space) and
"novel" (absent from it). For your model's predictions this reports:

  * family and genus recovery for seen and novel genera, at each locus, with 95% intervals
    from resampling families (queries of one family are not independent);
  * the drop from full-length ITS to ITS2 on the same records;
  * if the predictions carry a confidence: novelty AUROC (does the confidence separate seen
    from novel genera? 0.5 is chance), the area under the risk-coverage curve (AURC, lower
    is better) and the accuracy of the most confident quarter of calls;
  * optionally, recovery split by how close each query is to your training data, and a
    best-hit alignment baseline built for your label space (see README.md).

Predictions: one CSV or TSV per locus with a query id column (id or qid), the predicted
family and genus, and optionally a confidence for the family call (higher = more
confident). The output of `mycoai-classify --confidence` works as is.

  python audit/score_classifier.py --name "My model" \\
      --full my_model_fullits.csv --its2 my_model_its2.csv --score "P(family)"

Python 3.8+ with numpy. Reference: O'Brien et al., Briefings in Bioinformatics
(BIB-26-2436, under revision); github.com/ayobi/its-classifier-audit.
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TRUTH_DIRS = [REPO / "data" / "truth", REPO / "revision" / "kit" / "ref_data"]
SCORE_GUESSES = ["P(family)", "family_confidence", "confidence", "score", "prob", "probability"]
PREFIXES = ("f__", "g__", "f:", "g:")

# Table 1 of the paper (default strata: MycoAI's genus label space, 3,330 seen and 1,892
# novel genera). Family recovery, seen and novel; genus recovery, seen; novelty AUROC.
PAPER_TABLE1 = {
    "full": [("alignment", 92.3, 67.2, 84.3, 0.872), ("SINTAX", 92.0, 70.3, 84.4, 0.813),
             ("HiTaC", 92.3, 71.4, 84.8, 0.671), ("MycoAI-BERT", 77.9, 57.7, 67.3, 0.688),
             ("MycoAI-CNN", 76.5, 54.3, 71.7, 0.706)],
    "its2": [("alignment", 88.6, 60.5, 81.1, 0.866), ("SINTAX", 88.5, 63.6, 80.9, 0.785),
             ("HiTaC", 89.2, 62.5, 82.0, 0.705), ("MycoAI-BERT", 28.3, 18.8, 15.4, 0.541),
             ("MycoAI-CNN", 18.5, 13.8, 8.6, 0.503)],
}
LOCUS_NAME = {"full": "full-length ITS", "its2": "ITS2"}
TRUTH_FILE = {"full": "fullits_truth.tsv", "its2": "pilot_truth.tsv"}


# ---------------------------------------------------------------- reading
def clean(name):
    name = (name or "").strip()
    for p in PREFIXES:
        if name.startswith(p):
            name = name[len(p):]
    return name.strip()


def read_table(path):
    with open(path, newline="") as f:
        head = f.readline()
        f.seek(0)
        delim = "\t" if (str(path).endswith((".tsv", ".txt")) or head.count("\t") > head.count(",")) else ","
        return list(csv.DictReader(f, delimiter=delim))


def pick(cols, wanted, what, path):
    low = {c.lower().strip(): c for c in cols if c is not None}
    for w in wanted:
        if w is not None and w.lower() in low:
            return low[w.lower()]
    sys.exit(f"[error] {path}: no {what} column (looked for {', '.join(w for w in wanted if w)})")


def read_predictions(path, id_col, fam_col, gen_col, score_col):
    rows = read_table(path)
    if not rows:
        sys.exit(f"[error] {path} is empty")
    cols = list(rows[0].keys())
    ic = pick(cols, [id_col, "id", "qid", "query", "query_id"], "query id", path)
    fc = pick(cols, [fam_col, "family"], "family", path)
    gc = pick(cols, [gen_col, "genus"], "genus", path)
    sc = None
    if score_col:
        sc = pick(cols, [score_col], f"score ({score_col})", path)
    else:
        low = {c.lower().strip(): c for c in cols if c is not None}
        for g in SCORE_GUESSES:
            if g.lower() in low:
                sc = low[g.lower()]
                break
    out = {}
    for r in rows:
        q = (r.get(ic) or "").strip()
        if not q or q in out:
            continue
        s = np.nan
        if sc is not None:
            try:
                s = float(r.get(sc))
            except (TypeError, ValueError):
                s = np.nan
        out[q] = (clean(r.get(fc)), clean(r.get(gc)), s)
    return out, sc


def read_truth(truth_dir, locus, label_space):
    rows = read_table(Path(truth_dir) / TRUTH_FILE[locus])
    for r in rows:
        r["seen"] = (r["genus"] in label_space) if label_space is not None else (r["stratum"] == "A")
    return {r["qid"]: r for r in rows}


def read_best_identity(path):
    """vsearch --userout with query, target, id first (extra columns ignored); best id per query."""
    best = {}
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3:
                continue
            try:
                v = float(p[2])
            except ValueError:
                continue
            if v > best.get(p[0], -1.0):
                best[p[0]] = v
    return best


def read_alignment(hits_path, map_paths):
    """Best-hit alignment calls: first hit per query, labelled through the reference map(s)."""
    taxa = {}
    for mp in map_paths:
        taxa.update({r["target"]: r for r in read_table(mp)})
    out = {}
    with open(hits_path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 3 or p[0] in out:
                continue
            m = taxa.get(p[1].split(";")[0], {})
            try:
                ident = float(p[2])
            except ValueError:
                ident = np.nan
            out[p[0]] = (m.get("family", ""), m.get("genus", ""), ident)
    return out


# ---------------------------------------------------------------- statistics
def family_boot(fams, values, rng, B):
    """Ratio estimates with families resampled with replacement (B draws)."""
    uf = sorted(set(fams))
    idx = {f: i for i, f in enumerate(uf)}
    fi = np.array([idx[f] for f in fams])
    n_f = np.bincount(fi, minlength=len(uf)).astype(float)
    s_f = np.bincount(fi, weights=np.asarray(values, float), minlength=len(uf))
    counts = rng.multinomial(len(uf), np.full(len(uf), 1.0 / len(uf)), size=B)
    return (counts @ s_f) / (counts @ n_f)


def rate_ci(fams, values, rng, B):
    v = np.asarray(values, float)
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    bs = family_boot(fams, v, rng, B)
    return 100 * v.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)


def auroc(pos, neg):
    """P(score of a seen-genus query > score of a novel-genus one), ties counted half."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    x = np.concatenate([pos, neg])
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(len(x))
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1, n0 = len(pos), len(neg)
    return (ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def expected_cum(scores, correct):
    """Expected correct calls among the k most confident, averaged over orderings of ties."""
    s = np.where(np.isnan(np.asarray(scores, float)), -np.inf, np.asarray(scores, float))
    y = np.asarray(correct, float)
    order = np.argsort(-s, kind="mergesort")
    s_o, y_o = s[order], y[order]
    n = len(y_o)
    new = np.ones(n, bool)
    new[1:] = s_o[1:] != s_o[:-1]
    starts = np.flatnonzero(new)
    ends = np.append(starts[1:], n)
    gid = np.cumsum(new) - 1
    cs = np.concatenate([[0.0], np.cumsum(y_o)])
    mean = (cs[ends] - cs[starts]) / (ends - starts)
    k = np.arange(1, n + 1)
    return cs[starts][gid] + (k - starts[gid]) * mean[gid]


# ---------------------------------------------------------------- report
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--full", help="predictions for fullits_queries.fasta")
    ap.add_argument("--its2", help="predictions for pilot_queries.fasta (ITS2 of the same records)")
    ap.add_argument("--name", default="your model")
    ap.add_argument("--score", default=None,
                    help="confidence column (higher = more confident); default: P(family) etc. if present")
    ap.add_argument("--id-col", default=None)
    ap.add_argument("--family-col", default=None)
    ap.add_argument("--genus-col", default=None)
    ap.add_argument("--label-space", default=None,
                    help="your model's genus label space, one genus per line (default: MycoAI's, as in the paper)")
    ap.add_argument("--truth-dir", default=None, help="folder with fullits_truth.tsv and pilot_truth.tsv")
    ap.add_argument("--overlap-full", default=None, help="vsearch userout: full-ITS queries vs your training data")
    ap.add_argument("--overlap-its2", default=None, help="vsearch userout: ITS2 queries vs your training data")
    ap.add_argument("--align-full", default=None, help="best-hit alignment hits for the full-ITS queries")
    ap.add_argument("--align-its2", default=None, help="best-hit alignment hits for the ITS2 queries")
    ap.add_argument("--align-map", default=None, nargs="+",
                    help="target -> genus, family map(s) of the alignment reference(s)")
    ap.add_argument("--out", default=None, help="write summary.tsv here")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    if not (a.full or a.its2):
        ap.error("give --full and/or --its2")
    if (a.align_full or a.align_its2) and not a.align_map:
        ap.error("--align-full/--align-its2 need --align-map")
    tdir = Path(a.truth_dir) if a.truth_dir else next((d for d in TRUTH_DIRS if (d / TRUTH_FILE["full"]).exists()), None)
    if tdir is None:
        sys.exit("[error] truth tables not found; pass --truth-dir (the repo's data/truth)")
    label_space = None
    if a.label_space:
        with open(a.label_space) as f:
            label_space = {clean(x) for x in f if x.strip()}
    rng = np.random.default_rng(a.seed)
    rows_out = []

    def emit(model, locus, metric, stratum, val, lo=np.nan, hi=np.nan, n=""):
        rows_out.append((model, locus, metric, stratum, val, lo, hi, n))

    loci = [l for l in ("full", "its2") if getattr(a, l)]
    truth = {l: read_truth(tdir, l, label_space) for l in ("full", "its2")}
    ok_by_orig = {}

    print(f"\n{a.name}: audit on the paper's paired queries (truth tables: {tdir})")
    if label_space is not None:
        print(f"strata from your label space ({len(label_space)} genera)")
    else:
        print("strata from MycoAI's genus label space, as in the paper")

    for locus in loci:
        T = truth[locus]
        pred, sc = read_predictions(getattr(a, locus), a.id_col, a.family_col, a.genus_col, a.score)
        missing = [q for q in T if q not in pred]
        extra = [q for q in pred if q not in T]
        if len(extra) == len(pred):
            sys.exit(f"[error] none of the ids in {getattr(a, locus)} match {TRUTH_FILE[locus]}; "
                     f"the {LOCUS_NAME[locus]} queries use ids like {next(iter(T))}")
        qs = sorted(T)
        fam_ok = np.array([pred.get(q, ("", "", np.nan))[0] == T[q]["family"] for q in qs], float)
        gen_ok = np.array([pred.get(q, ("", "", np.nan))[1] == T[q]["genus"] for q in qs], float)
        score = np.array([pred.get(q, ("", "", np.nan))[2] for q in qs], float)
        seen = np.array([T[q]["seen"] for q in qs])
        fams = np.array([T[q]["family"] for q in qs])
        ok_by_orig[locus] = {T[q]["orig_id"]: (fam_ok[i], T[q]["seen"], T[q]["family"]) for i, q in enumerate(qs)}

        print(f"\n== {LOCUS_NAME[locus]} ({len(qs):,} queries; {len(missing)} without a prediction, counted wrong)")
        for label, m in (("seen genera", seen), ("novel genera", ~seen)):
            f_v, f_lo, f_hi = rate_ci(fams[m], fam_ok[m], rng, a.boot)
            g_v, g_lo, g_hi = rate_ci(fams[m], gen_ok[m], rng, a.boot)
            print(f"  {label:13s} (n={m.sum():,}): family {f_v:5.1f}% [{f_lo:.1f}, {f_hi:.1f}]   "
                  f"genus {g_v:5.1f}% [{g_lo:.1f}, {g_hi:.1f}]")
            emit(a.name, locus, "family recovery %", label, f_v, f_lo, f_hi, int(m.sum()))
            emit(a.name, locus, "genus recovery %", label, g_v, g_lo, g_hi, int(m.sum()))
        if sc is not None and np.isfinite(score).any():
            fin = np.isfinite(score)
            au = auroc(score[seen & fin], score[~seen & fin])
            cum = expected_cum(score, fam_ok)
            n = len(cum)
            aurc = float(np.mean(1 - cum / np.arange(1, n + 1)))
            k = max(1, int(round(0.25 * n)))
            top = 100 * cum[k - 1] / k
            print(f"  confidence '{sc}' ({int(fin.sum()):,} queries with a value): novelty AUROC {au:.3f}   "
                  f"AURC {aurc:.3f}   most confident quarter correct {top:.1f}%")
            emit(a.name, locus, f"novelty AUROC ({sc})", "seen vs novel", au, n=int(fin.sum()))
            emit(a.name, locus, f"AURC, family ({sc})", "pooled", aurc, n=n)
            emit(a.name, locus, "family accuracy, most confident 25% %", "pooled", top, n=k)
        else:
            print("  (no confidence column: novelty AUROC and risk-coverage skipped; see --score)")

        ov = getattr(a, f"overlap_{locus}")
        if ov:
            best = read_best_identity(ov)
            groups = [("identical sequence in training data", lambda v: v >= 100),
                      ("near-identical (99 to <100%)", lambda v: 99 <= v < 100),
                      ("no match at >=99%", lambda v: v < 99)]
            print("  by closeness to your training data (best-hit identity):")
            for label, m in (("seen", seen), ("novel", ~seen)):
                ids = np.array([best.get(q, -1.0) for q in qs])
                for gname, rule in groups:
                    g = m & np.array([rule(v) for v in ids])
                    if g.sum() == 0:
                        continue
                    v, lo, hi = rate_ci(fams[g], fam_ok[g], rng, a.boot)
                    share = 100 * g.sum() / m.sum()
                    print(f"    {label:5s} | {gname:37s}: {g.sum():5,} queries ({share:4.1f}%), family {v:5.1f}% [{lo:.1f}, {hi:.1f}]")
                    emit(a.name, locus, f"family recovery %, {gname}", label, v, lo, hi, int(g.sum()))
                    emit(a.name, locus, f"share of queries %, {gname}", label, share, n=int(m.sum()))

        al = getattr(a, f"align_{locus}")
        if al:
            calls = read_alignment(al, a.align_map)
            afam = np.array([calls.get(q, ("", "", np.nan))[0] == T[q]["family"] for q in qs], float)
            agen = np.array([calls.get(q, ("", "", np.nan))[1] == T[q]["genus"] for q in qs], float)
            aid = np.array([calls.get(q, ("", "", np.nan))[2] for q in qs], float)
            print("  best-hit alignment baseline on the same strata:")
            for label, m in (("seen genera", seen), ("novel genera", ~seen)):
                f_v, f_lo, f_hi = rate_ci(fams[m], afam[m], rng, a.boot)
                g_v, g_lo, g_hi = rate_ci(fams[m], agen[m], rng, a.boot)
                d_v, d_lo, d_hi = rate_ci(fams[m], afam[m] - fam_ok[m], rng, a.boot)
                print(f"    {label:13s}: family {f_v:5.1f}% [{f_lo:.1f}, {f_hi:.1f}]   genus {g_v:5.1f}%   "
                      f"alignment minus {a.name}: {d_v:+.1f} points [{d_lo:.1f}, {d_hi:.1f}]")
                emit("alignment", locus, "family recovery %", label, f_v, f_lo, f_hi, int(m.sum()))
                emit("alignment", locus, "genus recovery %", label, g_v, g_lo, g_hi, int(m.sum()))
                emit(f"alignment minus {a.name}", locus, "family recovery, points", label, d_v, d_lo, d_hi, int(m.sum()))
            fin = np.isfinite(aid)
            au = auroc(aid[seen & fin], aid[~seen & fin])
            print(f"    novelty AUROC of alignment identity: {au:.3f}")
            emit("alignment", locus, "novelty AUROC (identity)", "seen vs novel", au, n=int(fin.sum()))

    if len(loci) == 2:
        common = sorted(set(ok_by_orig["full"]) & set(ok_by_orig["its2"]))
        print(f"\n== full-length ITS minus ITS2, same {len(common):,} records (family recovery)")
        for label, want in (("seen genera", True), ("novel genera", False)):
            rec = [o for o in common if ok_by_orig["full"][o][1] == want]
            d = [ok_by_orig["full"][o][0] - ok_by_orig["its2"][o][0] for o in rec]
            v, lo, hi = rate_ci([ok_by_orig["full"][o][2] for o in rec], d, rng, a.boot)
            print(f"  {label:13s}: {v:+.1f} points [{lo:.1f}, {hi:.1f}]")
            emit(a.name, "full minus its2", "family recovery, points", label, v, lo, hi, len(rec))

    if label_space is None:
        print("\n== the paper's Table 1 on the same queries and strata "
              "(family seen / novel, genus seen, novelty AUROC)")
        for locus in ("full", "its2"):
            for m, fs, fn, gs, au in PAPER_TABLE1[locus]:
                print(f"  {LOCUS_NAME[locus]:15s} {m:12s} {fs:5.1f}%  {fn:5.1f}%  {gs:5.1f}%  {au:.3f}")
    else:
        print("\nWith your own label space, the paper's Table 1 is on different strata; build a "
              "matching alignment baseline (README.md) and pass --align-full/--align-its2.")

    if a.out:
        os.makedirs(a.out, exist_ok=True)
        p = Path(a.out) / "summary.tsv"
        with open(p, "w") as o:
            o.write("model\tlocus\tmetric\tstratum\tvalue\tci_low\tci_high\tn\n")
            for r in rows_out:
                o.write("\t".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in r) + "\n")
        print(f"\n[out] {p}")


if __name__ == "__main__":
    main()
