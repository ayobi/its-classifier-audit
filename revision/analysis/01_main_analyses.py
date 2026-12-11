#!/usr/bin/env python3
"""revision_analyses.py -- reviewer analyses computable from the deposited per-query
tables of github.com/ayobi/its-classifier-audit (data/scored, data/truth, data/predictions).

Outputs to --out:
  denominators.tsv        queries per arm and stratum, and the record missing from arm (iv)   R1.8
  family_bootstrap.tsv    family-resampled intervals for all 40 pairwise contrasts             R1.7, R4.14
  method_intervals.tsv    family-resampled intervals for every Table 1 family cell             R1.7
  locus_drop.tsv          full-ITS minus ITS2 drop per method, same records, family bootstrap  R1.7
  coverage.tsv            accuracy versus fraction of calls kept, per method and locus        R1.6, R4.12
  coverage_summary.tsv    accuracy at fixed coverage and area under the risk-coverage curve    R1.6, R4.12
  conformal.tsv           conformal flag counts and rates                                      R1.6, R3.L25
  donor_baseline.tsv      arm (i) agreement with query and donor for both models              R1.4, R4.m5
  by_phylum.tsv           family recovery by query phylum                                      R4.14
  itsxrust_subset.tsv     records ITSxRust kept vs skipped: composition and recovery          R4.m6
  sintax_cutoff.txt       how many SINTAX scores fall below the 0.8 cutoff                     R3.L9
  figC_coverage.pdf/.png  accuracy-versus-coverage figure
"""
import argparse
import csv
import os
import re
import sys
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

METHODS = ["alignment", "SINTAX", "HiTaC", "MycoAI-BERT", "MycoAI-CNN"]


def read_tsv(path):
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def load(data):
    sc, tr, pr = (os.path.join(data, d) for d in ("scored", "truth", "predictions"))
    truth = {"full": {r["qid"]: r for r in read_tsv(os.path.join(tr, "fullits_truth.tsv"))},
             "its2": {r["qid"]: r for r in read_tsv(os.path.join(tr, "pilot_truth.tsv"))}}
    # per-query correctness and scores, keyed by the locus's own query ids
    spec = {
        "full": {
            "alignment": ("matched_matched.tsv", "align_fam_ok", "identity"),
            "SINTAX": ("sintax_perquery.tsv", "fam_ok", "family_bootstrap"),
            "HiTaC": ("refit_full_fullits_perquery.tsv", "fam_ok", None),
            "MycoAI-BERT": ("bert_matched.tsv", "clf_fam_ok", "P_family"),
            "MycoAI-CNN": ("matched_matched.tsv", "clf_fam_ok", "P_family"),
        },
        "its2": {
            "alignment": ("its2_cnn_matched.tsv", "align_fam_ok", "identity"),
            "SINTAX": ("sintax_its2_perquery.tsv", "fam_ok", "family_bootstrap"),
            "HiTaC": ("refit_its2_its2_perquery.tsv", "fam_ok", None),
            "MycoAI-BERT": ("its2_bert_matched.tsv", "clf_fam_ok", "P_family"),
            "MycoAI-CNN": ("its2_cnn_matched.tsv", "clf_fam_ok", "P_family"),
        },
    }
    res = {}
    for locus, d in spec.items():
        res[locus] = {}
        for m, (fn, ok_col, score_col) in d.items():
            rows = read_tsv(os.path.join(sc, fn))
            res[locus][m] = {r["qid"]: (int(r[ok_col]), fnum(r[score_col]) if score_col else np.nan)
                             for r in rows}
    donors = {r["qid"]: r for r in read_tsv(os.path.join(tr, "arm4_donors.tsv"))}
    return truth, res, donors, pr


def phylum_map(truth, donors):
    """query phylum for both id spaces; the one record without a donor row takes the
    phylum shared by the other queries in its family."""
    ph_full = {q: r["query_phylum"] for q, r in donors.items()}
    fam_ph = defaultdict(Counter)
    for q, ph in ph_full.items():
        fam_ph[truth["full"][q]["family"]][ph] += 1
    for q, r in truth["full"].items():
        if q not in ph_full and fam_ph[r["family"]]:
            ph_full[q] = fam_ph[r["family"]].most_common(1)[0][0]
    orig2full = {r["orig_id"]: q for q, r in truth["full"].items()}
    ph_its2 = {q: ph_full.get(orig2full.get(r["orig_id"]), "") for q, r in truth["its2"].items()}
    return {"full": ph_full, "its2": ph_its2}, orig2full


# ---------------------------------------------------------------- bootstrap
def family_bootstrap(fams, outcomes, B, rng):
    """fams: list of family per query; outcomes: dict method -> 0/1 array (same order).
    Returns dict method -> array of B bootstrap accuracies (families resampled)."""
    uf = sorted(set(fams))
    idx = {f: i for i, f in enumerate(uf)}
    fi = np.array([idx[f] for f in fams])
    n_f = np.bincount(fi, minlength=len(uf)).astype(float)
    counts = rng.multinomial(len(uf), np.full(len(uf), 1.0 / len(uf)), size=B)
    denom = counts @ n_f
    out = {}
    for m, y in outcomes.items():
        s_f = np.bincount(fi, weights=np.asarray(y, float), minlength=len(uf))
        out[m] = (counts @ s_f) / denom
    return out, len(uf)


def ci(a):
    return np.percentile(a, 2.5), np.percentile(a, 97.5)


# ---------------------------------------------------------------- coverage
def expected_cum(scores, correct):
    """Expected number of correct calls among the k most confident, for every k, averaged
    over all orderings of tied scores (exact, so no random tie-break is needed)."""
    s = np.asarray(scores, float)
    y = np.asarray(correct, float)
    s = np.where(np.isnan(s), -np.inf, s)
    order = np.argsort(-s, kind="mergesort")
    s_o, y_o = s[order], y[order]
    n = len(y_o)
    new_grp = np.ones(n, bool)
    new_grp[1:] = s_o[1:] != s_o[:-1]
    starts = np.flatnonzero(new_grp)
    ends = np.append(starts[1:], n)
    gid = np.cumsum(new_grp) - 1
    cs = np.concatenate([[0.0], np.cumsum(y_o)])
    before = cs[starts]                       # correct calls in all groups above
    mean = (cs[ends] - cs[starts]) / (ends - starts)
    k = np.arange(1, n + 1)
    return before[gid] + (k - starts[gid]) * mean[gid]


def coverage_curve(scores, correct, grid, rng):
    """Accuracy among the most confident fraction c of calls, and the area under the
    risk-coverage curve, both averaged over orderings of tied scores. rng is advanced as
    before, so later random draws are unchanged, but no longer used."""
    rng.random(len(scores))
    cum = expected_cum(scores, correct)
    n = len(cum)
    acc = []
    for c in grid:
        k = max(1, int(round(c * n)))
        acc.append(cum[k - 1] / k)
    risk = 1 - cum / np.arange(1, n + 1)
    aurc = float(np.mean(risk))
    return np.array(acc), aurc


def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    repo = here.parents[1]
    res = repo / "revision" / "results"
    ap.add_argument("--data", default=str(repo / "data"), help="the repo's data/ folder")
    ap.add_argument("--out", default=str(here / "out" / "main"))
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    hf = res / "hitac_filter_paper" / "hitac_conf_fullits.tsv"
    h2 = res / "hitac_filter_paper" / "hitac_conf_its2.tsv"
    ap.add_argument("--hitac-conf-full", default=str(hf) if hf.exists() else None,
                    help="hitac_conf_fullits.tsv from the kit (filter fitted to the full-ITS reference)")
    ap.add_argument("--hitac-conf-its2", default=str(h2) if h2.exists() else None,
                    help="hitac_conf_its2.tsv from the kit (ITS2 query ids)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    truth, res, donors, pr = load(a.data)
    phyla, orig2full = phylum_map(truth, donors)
    log = []
    # HiTaC's filter scores, if given: family call, family-rank and genus-rank confidence
    hconf = {}
    for locus, path in (("full", a.hitac_conf_full), ("its2", a.hitac_conf_its2)):
        if not path:
            continue
        d = {}
        for r in read_tsv(path):
            m_ = re.search(r"f:([^,(\t]+)", r.get("labels", ""))
            d[r["id"]] = (m_.group(1) if m_ else "", fnum(r["conf_rank4"]), fnum(r["conf_rank5"]))
        hconf[locus] = d
        T = truth[locus]
        both = [q for q in T if q in d and q in res[locus]["HiTaC"]]
        agree = sum(int(d[q][0] == T[q]["family"]) == res[locus]["HiTaC"][q][0] for q in both)
        log.append(f"HiTaC filter {locus}: {len(d)} rows, {len(both)} of {len(T)} queries, "
                   f"family correctness agrees with the Table 1 call on {agree}")

    # ------------------------------------------------ denominators (R1.8)
    arm_files = {
        "(i) ITS2 alone, CNN": ("arm1_its2_cnn.csv", "full"),
        "(ii) padded, CNN": ("arm2_padded_cnn.csv", "full"),
        "(ii) padded, BERT": ("arm2_padded_bert.csv", "full"),
        "(iii) native full ITS, CNN": ("arm3_native_cnn.csv", "full"),
        "(iii) native full ITS, BERT": ("fullits_bert_classified.csv", "full"),
        "(iv) donor flanks, CNN": ("arm4_hetero_cnn.csv", "full"),
        "(iv) donor flanks, BERT": ("arm4_hetero_bert.csv", "full"),
        "ITS2 arm, CNN": ("pilot_classified.csv", "its2"),
        "ITS2 arm, BERT": ("its2_bert_classified.csv", "its2"),
        "ITSxRust subset, CNN on release ITS2": ("arm1_subset_cnn.csv", "full"),
        "ITSxRust subset, CNN on ITSxRust ITS2": ("arm5_its2rust_cnn.csv", "full"),
    }
    with open(os.path.join(a.out, "denominators.tsv"), "w") as o:
        o.write("arm\tfile\tn_total\tn_seen\tn_novel\n")
        for name, (fn, sp) in arm_files.items():
            p = os.path.join(pr, fn)
            if not os.path.exists(p):
                continue
            ids = [r["id"] for r in read_csv(p)]
            st = Counter(truth[sp][q]["stratum"] for q in ids if q in truth[sp])
            o.write(f"{name}\t{fn}\t{len(ids)}\t{st['A']}\t{st['B']}\n")
    missing = sorted(set(truth["full"]) - set(donors))
    with open(os.path.join(a.out, "denominators.tsv"), "a") as o:
        for q in missing:
            r = truth["full"][q]
            o.write(f"# record without a donor (absent from arm iv): {q} {r['orig_id']} "
                    f"{r['genus']} ({r['family']}), stratum {r['stratum']}\n")
    log.append(f"records absent from arm (iv): {missing}")

    # ------------------------------------------------ family bootstrap (R1.7)
    boot_rows, interval_rows, n_fam = [], [], {}
    for locus in ("full", "its2"):
        T = truth[locus]
        for st, st_name in (("A", "seen"), ("B", "novel")):
            qs = [q for q in T if T[q]["stratum"] == st and all(q in res[locus][m] for m in METHODS)]
            fams = [T[q]["family"] for q in qs]
            outc = {m: np.array([res[locus][m][q][0] for q in qs]) for m in METHODS}
            bs, nf = family_bootstrap(fams, outc, a.boot, rng)
            n_fam[(locus, st_name)] = (nf, len(qs))
            fam_sizes = Counter(fams)
            for m in METHODS:
                lo, hi = ci(bs[m])
                interval_rows.append((locus, st_name, m, len(qs), nf, outc[m].mean() * 100,
                                      lo * 100, hi * 100))
            for i, m1 in enumerate(METHODS):
                for m2 in METHODS[i + 1:]:
                    d = (bs[m1] - bs[m2]) * 100
                    est = (outc[m1].mean() - outc[m2].mean()) * 100
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    alo, ahi = np.percentile(d, [100 * 0.025 / 40, 100 - 100 * 0.025 / 40])
                    boot_rows.append((locus, st_name, m1, m2, len(qs), nf, outc[m1].mean() * 100,
                                      outc[m2].mean() * 100, est, lo, hi,
                                      "yes" if (lo > 0 or hi < 0) else "no", alo, ahi,
                                      "yes" if (alo > 0 or ahi < 0) else "no"))
            log.append(f"{locus} {st_name}: {len(qs)} queries in {nf} families "
                       f"(median {np.median(list(fam_sizes.values())):.0f}, "
                       f"max {max(fam_sizes.values())} genera per family)")
    with open(os.path.join(a.out, "family_bootstrap.tsv"), "w") as o:
        o.write("locus\tstratum\tmethod1\tmethod2\tn_queries\tn_families\tacc1\tacc2\t"
                "difference\tci_low\tci_high\tinterval_excludes_zero\t"
                "ci_low_adj40\tci_high_adj40\tadjusted_interval_excludes_zero\n")
        for r in boot_rows:
            o.write("\t".join(f"{x:.2f}" if isinstance(x, float) else str(x) for x in r) + "\n")
    with open(os.path.join(a.out, "method_intervals.tsv"), "w") as o:
        o.write("locus\tstratum\tmethod\tn_queries\tn_families\tfamily_recovery\tci_low\tci_high\n")
        for r in interval_rows:
            o.write("\t".join(f"{x:.2f}" if isinstance(x, float) else str(x) for x in r) + "\n")

    # compare with the McNemar grid
    mcn_path = os.path.join(a.data, "scored", "mcnemar_results_v2.tsv")
    if os.path.exists(mcn_path):
        mcn = read_tsv(mcn_path)
        key = lambda loc, st, m1, m2: (loc, st, frozenset((m1, m2)))
        mc = {key("full" if r["locus"] == "full ITS" else "its2",
                  "seen" if r["stratum"].startswith("seen") else "novel",
                  r["method1"], r["method2"]): float(r["p_holm"]) for r in mcn}
        agree = disagree = 0
        flips = []
        for r in boot_rows:
            p = mc.get(key(r[0], r[1], r[2], r[3]))
            if p is None:
                continue
            sig_m = p < 0.05
            sig_b = r[14] == "yes"
            if sig_m == sig_b:
                agree += 1
            else:
                disagree += 1
                flips.append(f"{r[0]} {r[1]} {r[2]} vs {r[3]}: McNemar Holm p={p:.3g}, "
                             f"family bootstrap {r[8]:.1f}, 95% [{r[9]:.1f}, {r[10]:.1f}], "
                             f"adjusted [{r[12]:.1f}, {r[13]:.1f}]")
        log.append(f"Holm-adjusted McNemar vs family bootstrap with 40-way Bonferroni intervals: "
                   f"{agree} of {agree + disagree} contrasts agree on whether a difference is detected")
        log.extend("  differs: " + f for f in flips)

    # ------------------------------------------------ full -> ITS2 drop, same records
    T_full, T_its2 = truth["full"], truth["its2"]
    its2_by_orig = {r["orig_id"]: q for q, r in T_its2.items()}
    with open(os.path.join(a.out, "locus_drop.tsv"), "w") as o:
        o.write("stratum\tmethod\tn_records\tn_families\tfull_ITS\tITS2\tdrop\tci_low\tci_high\n")
        for st, st_name in (("A", "seen"), ("B", "novel")):
            pairs = [(qf, its2_by_orig[r["orig_id"]]) for qf, r in T_full.items()
                     if r["stratum"] == st and r["orig_id"] in its2_by_orig]
            fams = [T_full[qf]["family"] for qf, _ in pairs]
            outc = {}
            for m in METHODS:
                outc[m + "|full"] = np.array([res["full"][m][qf][0] for qf, _ in pairs])
                outc[m + "|its2"] = np.array([res["its2"][m][qi][0] for _, qi in pairs])
            bs, nf = family_bootstrap(fams, outc, a.boot, rng)
            for m in METHODS:
                d = (bs[m + "|full"] - bs[m + "|its2"]) * 100
                f_, i_ = outc[m + "|full"].mean() * 100, outc[m + "|its2"].mean() * 100
                lo, hi = np.percentile(d, [2.5, 97.5])
                o.write(f"{st_name}\t{m}\t{len(pairs)}\t{nf}\t{f_:.2f}\t{i_:.2f}\t{f_ - i_:.2f}\t"
                        f"{lo:.2f}\t{hi:.2f}\n")

    # ------------------------------------------------ coverage (R1.6, R4.12)
    grid = np.round(np.arange(0.05, 1.0001, 0.05), 2)
    cov_rows, cov_sum = [], []
    curves = {}
    for locus in ("full", "its2"):
        T = truth[locus]
        for m in ["alignment", "SINTAX", "MycoAI-BERT", "MycoAI-CNN"]:
            for st_name, sts in (("pooled", "AB"), ("seen", "A"), ("novel", "B")):
                qs = [q for q in T if T[q]["stratum"] in sts and q in res[locus][m]]
                y = [res[locus][m][q][0] for q in qs]
                s = [res[locus][m][q][1] for q in qs]
                acc, aurc = coverage_curve(s, y, grid, rng)
                curves[(locus, m, st_name)] = acc
                for c, v in zip(grid, acc):
                    cov_rows.append((locus, st_name, m, c, v * 100))
                at = dict(zip(grid, acc))
                cov_sum.append((locus, st_name, m, len(qs), np.mean(y) * 100, at[0.25] * 100,
                                at[0.5] * 100, at[0.8] * 100, aurc))
        for st_name, sts in (("pooled", "AB"), ("seen", "A"), ("novel", "B")):
            qs = [q for q in T if T[q]["stratum"] in sts and q in res[locus]["HiTaC"]]
            y = [res[locus]["HiTaC"][q][0] for q in qs]
            cov_sum.append((locus, st_name, "HiTaC (no score)", len(qs), np.mean(y) * 100,
                            np.nan, np.nan, np.nan, np.nan))
    hrng = np.random.default_rng(42)  # separate stream: the other methods' curves are unchanged
    for locus in hconf:
        T = truth[locus]
        cov_sum[:] = [r for r in cov_sum if not (r[0] == locus and r[2] == "HiTaC (no score)")]
        for st_name, sts in (("pooled", "AB"), ("seen", "A"), ("novel", "B")):
            qs = [q for q in T if T[q]["stratum"] in sts]
            y = [int(q in hconf[locus] and hconf[locus][q][0] == T[q]["family"]) for q in qs]
            s_ = [hconf[locus][q][1] if q in hconf[locus] else np.nan for q in qs]
            acc, aurc = coverage_curve(s_, y, grid, hrng)
            curves[(locus, "HiTaC", st_name)] = acc
            for c, v in zip(grid, acc):
                cov_rows.append((locus, st_name, "HiTaC", c, v * 100))
            at = dict(zip(grid, acc))
            cov_sum.append((locus, st_name, "HiTaC", len(qs), np.mean(y) * 100, at[0.25] * 100,
                            at[0.5] * 100, at[0.8] * 100, aurc))
    with open(os.path.join(a.out, "coverage.tsv"), "w") as o:
        o.write("locus\tstratum\tmethod\tcoverage\taccuracy\n")
        for r in cov_rows:
            o.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]:.2f}\t{r[4]:.2f}\n")
    with open(os.path.join(a.out, "coverage_summary.tsv"), "w") as o:
        o.write("locus\tstratum\tmethod\tn\taccuracy_all\tacc_at_25pct\tacc_at_50pct\t"
                "acc_at_80pct\tAURC\n")
        for r in cov_sum:
            o.write("\t".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in r) + "\n")

    # ------------------------------------------------ conformal (R1.6, R3.L25)
    def conformal(score_A, score_B_correct, alpha=0.05, seed=42):
        r = np.random.RandomState(seed)
        s = np.asarray(score_A, float)
        s = s[~np.isnan(s)]
        idx = r.permutation(len(s))
        half = len(idx) // 2
        cal, test = s[idx[:half]], s[idx[half:]]
        n = len(cal)
        flag = lambda x: (1 + np.sum(cal >= x)) / (n + 1) <= alpha
        wrong = [x for x, c in score_B_correct if not c and not np.isnan(x)]
        right = [x for x, c in score_B_correct if c and not np.isnan(x)]
        allb = [x for x, _ in score_B_correct if not np.isnan(x)]
        return dict(n_cal=n, n_test_seen=len(test), n_novel=len(allb), n_wrong=len(wrong),
                    n_right=len(right), false_flag=np.mean([flag(x) for x in test]),
                    det_all=np.mean([flag(x) for x in allb]),
                    det_wrong=np.mean([flag(x) for x in wrong]) if wrong else np.nan,
                    det_right=np.mean([flag(x) for x in right]) if right else np.nan)

    with open(os.path.join(a.out, "conformal.tsv"), "w") as o:
        o.write("locus\tscore\tn_calibration_seen\tn_heldout_seen\tn_novel\tn_novel_wrong\t"
                "n_novel_right\tfalse_flag_heldout_seen\tdetection_all_novel\t"
                "detection_wrong_novel\tdetection_right_novel\n")
        for locus in ("full", "its2"):
            T = truth[locus]
            for m in ["alignment", "SINTAX", "MycoAI-BERT", "MycoAI-CNN"]:
                A_ = [q for q in T if T[q]["stratum"] == "A" and q in res[locus][m]]
                B_ = [q for q in T if T[q]["stratum"] == "B" and q in res[locus][m]]
                sA = [-res[locus][m][q][1] for q in A_]
                sB = [(-res[locus][m][q][1], res[locus][m][q][0] == 1) for q in B_]
                c = conformal(sA, sB)
                o.write(f"{locus}\t{m}\t{c['n_cal']}\t{c['n_test_seen']}\t{c['n_novel']}\t"
                        f"{c['n_wrong']}\t{c['n_right']}\t{c['false_flag'] * 100:.1f}\t"
                        f"{c['det_all'] * 100:.1f}\t{c['det_wrong'] * 100:.1f}\t"
                        f"{c['det_right'] * 100:.1f}\n")
            if locus in hconf:
                H = hconf[locus]
                A_ = [q for q in T if T[q]["stratum"] == "A" and q in H]
                B_ = [q for q in T if T[q]["stratum"] == "B" and q in H]
                sA = [-H[q][1] for q in A_]
                sB = [(-H[q][1], H[q][0] == T[q]["family"]) for q in B_]
                c = conformal(sA, sB)
                o.write(f"{locus}\tHiTaC\t{c['n_cal']}\t{c['n_test_seen']}\t{c['n_novel']}\t"
                        f"{c['n_wrong']}\t{c['n_right']}\t{c['false_flag'] * 100:.1f}\t"
                        f"{c['det_all'] * 100:.1f}\t{c['det_wrong'] * 100:.1f}\t"
                        f"{c['det_right'] * 100:.1f}\n")

    # ------------------------------------------------ HiTaC novelty AUROC, family-resampled 95% intervals
    def auroc(pos, neg):
        x = np.concatenate([pos, neg])
        order = np.argsort(x, kind="mergesort")
        ranks = np.empty(len(x))
        xs = x[order]
        i = 0
        while i < len(xs):
            j = i
            while j + 1 < len(xs) and xs[j + 1] == xs[i]:
                j += 1
            ranks[order[i:j + 1]] = (i + j) / 2 + 1
            i = j + 1
        n1, n0 = len(pos), len(neg)
        return (ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

    if hconf:
        with open(os.path.join(a.out, "hitac_novelty.tsv"), "w") as o:
            o.write("locus\trank\tn_seen\tn_novel\tauroc\tci_low\tci_high\n")
            for locus in hconf:
                T, H = truth[locus], hconf[locus]
                qs = [q for q in T if q in H]
                fams = np.array([T[q]["family"] for q in qs])
                seen = np.array([T[q]["stratum"] == "A" for q in qs])
                ufam = np.unique(fams)
                idx_by_fam = {f: np.where(fams == f)[0] for f in ufam}
                for rank, k in (("family", 1), ("genus", 2)):
                    sc = np.array([H[q][k] for q in qs])
                    sc = np.where(np.isnan(sc), -np.inf, sc)
                    point = auroc(sc[seen], sc[~seen])
                    bs = []
                    for _ in range(a.boot):
                        pick = hrng.choice(ufam, size=len(ufam), replace=True)
                        ii = np.concatenate([idx_by_fam[f] for f in pick])
                        sv, ss = sc[ii], seen[ii]
                        if ss.all() or (~ss).all():
                            continue
                        bs.append(auroc(sv[ss], sv[~ss]))
                    lo, hi = np.percentile(bs, [2.5, 97.5])
                    o.write(f"{locus}\t{rank}\t{int(seen.sum())}\t{int((~seen).sum())}\t"
                            f"{point:.3f}\t{lo:.3f}\t{hi:.3f}\n")
                    log.append(f"HiTaC {locus} {rank}-rank AUROC {point:.3f} [{lo:.3f}, {hi:.3f}]")

    # ------------------------------------------------ donor baseline (R1.4, R4.m5)
    def preds(fn):
        return {r["id"]: r for r in read_csv(os.path.join(pr, fn))}

    cnn_i = preds("arm1_its2_cnn.csv")  # full-ITS ids
    bert_its2 = preds("its2_bert_classified.csv")  # ITS2 ids
    full2its2 = {qf: its2_by_orig.get(r["orig_id"]) for qf, r in T_full.items()}
    bert_i = {qf: bert_its2[qi] for qf, qi in full2its2.items() if qi in bert_its2}
    cnn_iv, bert_iv = preds("arm4_hetero_cnn.csv"), preds("arm4_hetero_bert.csv")
    with open(os.path.join(a.out, "donor_baseline.tsv"), "w") as o:
        o.write("model\tarm\trank\tn\tagree_query\tagree_donor\n")
        for model, arm, P in (("MycoAI-CNN", "(i) ITS2 alone", cnn_i),
                              ("MycoAI-BERT", "(i) ITS2 alone", bert_i),
                              ("MycoAI-CNN", "(iv) donor flanks", cnn_iv),
                              ("MycoAI-BERT", "(iv) donor flanks", bert_iv)):
            for rank in ("phylum", "family", "genus"):
                aq = ad = n = 0
                for qf, d in donors.items():
                    if qf not in P:
                        continue
                    pred = (P[qf].get(rank) or "").strip()
                    if rank == "phylum":
                        tq, td = d["query_phylum"], d["donor_phylum"]
                    else:
                        tq = T_full[qf][rank]
                        td = T_full[d["donor_qid"]][rank]
                    n += 1
                    aq += pred == tq
                    ad += pred == td
                o.write(f"{model}\t{arm}\t{rank}\t{n}\t{aq / n * 100:.1f}\t{ad / n * 100:.1f}\n")

    # ------------------------------------------------ by phylum (R4.14)
    with open(os.path.join(a.out, "by_phylum.tsv"), "w") as o:
        o.write("locus\tstratum\tphylum\tmethod\tn\tfamily_recovery\n")
        for locus in ("full", "its2"):
            T = truth[locus]
            for st, st_name in (("A", "seen"), ("B", "novel")):
                for grp in ("Ascomycota", "Basidiomycota", "other phyla"):
                    qs = [q for q in T if T[q]["stratum"] == st and
                          ((phyla[locus].get(q) == grp) if grp != "other phyla" else
                           phyla[locus].get(q) not in ("Ascomycota", "Basidiomycota"))]
                    for m in METHODS:
                        y = [res[locus][m][q][0] for q in qs if q in res[locus][m]]
                        if y:
                            o.write(f"{locus}\t{st_name}\t{grp}\t{m}\t{len(y)}\t{np.mean(y) * 100:.1f}\n")

    # ------------------------------------------------ ITSxRust subset (R4.m6)
    kept = set(preds("arm5_its2rust_cnn.csv"))
    with open(os.path.join(a.out, "itsxrust_subset.tsv"), "w") as o:
        o.write("group\tn\tshare_seen\tshare_Ascomycota\tshare_Basidiomycota\tlocus\tmethod\t"
                "family_recovery_seen\tfamily_recovery_novel\n")
        for grp_name, grp in (("kept", kept), ("skipped", set(T_full) - kept)):
            n = len(grp)
            share_seen = np.mean([T_full[q]["stratum"] == "A" for q in grp]) * 100
            sa = np.mean([phyla["full"].get(q) == "Ascomycota" for q in grp]) * 100
            sb = np.mean([phyla["full"].get(q) == "Basidiomycota" for q in grp]) * 100
            for locus in ("full", "its2"):
                ids = grp if locus == "full" else {full2its2[q] for q in grp if full2its2.get(q)}
                T = truth[locus]
                for m in METHODS:
                    ys = [res[locus][m][q][0] for q in ids if q in res[locus][m] and T[q]["stratum"] == "A"]
                    yn = [res[locus][m][q][0] for q in ids if q in res[locus][m] and T[q]["stratum"] == "B"]
                    o.write(f"{grp_name}\t{n}\t{share_seen:.1f}\t{sa:.1f}\t{sb:.1f}\t{locus}\t{m}\t"
                            f"{np.mean(ys) * 100:.1f}\t{np.mean(yn) * 100:.1f}\n")

    # ------------------------------------------------ SINTAX cutoff (R3.L9)
    with open(os.path.join(a.out, "sintax_cutoff.txt"), "w") as o:
        for locus in ("full", "its2"):
            s = np.array([v[1] for v in res[locus]["SINTAX"].values()])
            ok = ~np.isnan(s)
            o.write(f"{locus}: {ok.sum()} SINTAX family scores used for AUROC, "
                    f"{int((s[ok] < 0.8).sum())} of them below the 0.8 cutoff, minimum "
                    f"{np.nanmin(s):.2f}\n")

    # ------------------------------------------------ figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"]})
        style = {"alignment": ("#1a2744", "-"), "SINTAX": ("#1f6f54", "--"),
                 **({"HiTaC": ("#7a5195", "-.")} if hconf else {}),
                 "MycoAI-BERT": ("#c8922a", "-"), "MycoAI-CNN": ("#c4293c", "--")}
        hit = {l: np.mean([v[0] for v in res[l]["HiTaC"].values()]) for l in ("full", "its2")}
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
        for ax, locus, title in ((axes[0], "full", "(a) Full-length ITS"),
                                 (axes[1], "its2", "(b) ITS2")):
            for m, (col, ls) in style.items():
                if (locus, m, "pooled") not in curves:
                    continue
                ax.plot(grid, curves[(locus, m, "pooled")] * 100, color=col, ls=ls, lw=1.8, label=m)
            if locus not in hconf:
                ax.scatter([1.0], [hit[locus] * 100], marker="D", s=30, color="#7a5195", zorder=5,
                           label="HiTaC (no score, all calls kept)")
            ax.set_title(title, fontsize=10, loc="left")
            ax.set_xlabel("fraction of queries kept, most confident first")
            ax.set_xlim(0.04, 1.02)
            ax.set_ylim(0, 100)
            ax.grid(alpha=0.25, lw=0.6)
        axes[0].set_ylabel("family accuracy of kept calls (%)")
        axes[1].legend(frameon=False, fontsize=8, loc="lower left")
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(a.out, f"figC_coverage.{ext}"), dpi=200)
    except Exception as exc:  # figure is optional
        log.append(f"figure skipped: {exc}")

    with open(os.path.join(a.out, "summary_log.txt"), "w") as o:
        o.write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
