#!/usr/bin/env python3
"""
fill_classifier_results.py -- transcribe the classifier-run numbers into the
manuscript, replacing the \\verify{} placeholders in section 3.7, the figure 6
caption, and the abstract.

  python3 fill_classifier_results.py \
      --perquery pilot_results_perquery.tsv \
      --tex novelty_manuscript.tex \
      --unplaceable 137 \
      --alpha 0.05

Reads the SAME per-query table that make_fig6.py plots, so the manuscript, the
figure, and the scorer output cannot disagree. Writes a new file by default
(--out) and leaves the original untouched. Reports every substitution made and
every placeholder it could not find.

--unplaceable is the stratum-C count printed by build_pilot_queries.py (queries
whose true family lies outside the model's family space). It is not derivable
from the per-query table, which contains only strata A and B.
"""
import argparse, csv, re, sys
import numpy as np


def stats(perquery, alpha, seed):
    rows = []
    with open(perquery) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                pf = float(r["P_family"])
            except (TypeError, ValueError):
                pf = np.nan
            rows.append((r["stratum"], int(r["correct"]), pf))
    A = [r for r in rows if r[0] == "A"]
    B = [r for r in rows if r[0] == "B"]
    if not A or not B:
        sys.exit("[error] need both strata A and B in the per-query table")

    accA, accB = np.mean([r[1] for r in A]), np.mean([r[1] for r in B])

    from sklearn.metrics import roc_auc_score
    y = np.array([0] * len(A) + [1] * len(B))
    s = np.array([-r[2] for r in A] + [-r[2] for r in B])
    ok = ~np.isnan(s)
    auc = roc_auc_score(y[ok], s[ok])

    rng = np.random.RandomState(seed)
    Apf = np.array([r[2] for r in A], float)
    Apf = Apf[~np.isnan(Apf)]
    idx = rng.permutation(len(Apf))
    half = len(idx) // 2
    cal, a_test = -Apf[idx[:half]], -Apf[idx[half:]]
    n_cal = len(cal)
    if n_cal + 1 < 1 / alpha:
        sys.exit(f"[error] calibration set of {n_cal} cannot reach alpha={alpha} "
                 f"(smallest attainable p-value {1/(n_cal+1):.3f}). "
                 f"Use a larger stratum A or a larger alpha.")
    pval = lambda x: (1 + np.sum(cal >= x)) / (n_cal + 1)
    flag = lambda x: pval(x) <= alpha

    ff = np.mean([flag(x) for x in a_test])
    Bv = [(-r[2], r[1]) for r in B if not np.isnan(r[2])]
    wrong = [x for x, c in Bv if not c]
    det_w = np.mean([flag(x) for x in wrong]) if wrong else float("nan")
    amed = np.nanmedian([r[2] for r in A])
    cw = [r for r in B if (not r[1]) and (not np.isnan(r[2])) and r[2] > amed]

    return dict(nA=len(A), nB=len(B), n_cal=n_cal, accA=accA * 100, accB=accB * 100,
                drop=(accA - accB) * 100, auc=auc, ff=ff * 100, det_w=det_w * 100,
                cw=100 * len(cw) / len(B), amed=amed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perquery", default="pilot_results_perquery.tsv")
    ap.add_argument("--tex", default="novelty_manuscript.tex")
    ap.add_argument("--out", default=None, help="default: <tex stem>_filled.tex")
    ap.add_argument("--unplaceable", type=int, required=True,
                    help="stratum-C count from build_pilot_queries.py")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    st = stats(args.perquery, args.alpha, args.seed)
    print("=== numbers being written ===")
    for k in ("nA", "nB", "n_cal", "accA", "accB", "drop", "auc", "ff", "det_w", "cw"):
        print(f"  {k:8s} {st[k]:.4g}")
    print(f"  unplaceable (from CLI) {args.unplaceable}")

    tex = open(args.tex).read()
    pct = lambda v: f"${v:.1f}\\%$"

    subs = [
        (r"\verify{seen-genus recovery}", pct(st["accA"])),
        (r"\verify{novel-genus recovery}", pct(st["accB"])),
        (r"\verify{drop in percentage points}", f"${st['drop']:.1f}$ percentage points"),
        (r"\verify{unplaceable count}", f"${args.unplaceable}$"),
        (r"\verify{P(family) AUROC}", f"${st['auc']:.3f}$"),
        (r"\verify{flag-rescue rate}", pct(st["det_w"])),
        (r"\verify{confidently-wrong fraction}", pct(st["cw"])),
        (r"\protect\verify{all panel values pending the leakage-controlled classifier run.}",
         f"Seen-genus queries $n={st['nA']}$; novel-to-model $n={st['nB']}$; "
         f"conformal calibration on $n={st['n_cal']}$ held-out seen-genus queries, "
         f"empirical false-flag rate ${st['ff']:.1f}\\%$ against a nominal "
         f"$\\alpha={args.alpha}$."),
    ]

    made, missing = [], []
    for old, new in subs:
        n = tex.count(old)
        if n:
            tex = tex.replace(old, new)
            made.append((old[:46], n))
        else:
            missing.append(old[:60])

    # multiline placeholder in the Methods subsection
    pat = re.compile(r"\\verify\{family recovery per stratum,.*?classifier run\.\}", re.S)
    if pat.search(tex):
        repl = (f"Calibration used $n={st['n_cal']}$ seen-genus queries; the empirical "
                f"false-flag rate on held-out seen-genus queries was "
                f"${st['ff']:.1f}\\%$ against a nominal $\\alpha={args.alpha}$.")
        # NB: pass a function, not a string -- re.sub interprets backslash escapes
        # (\a, \n, ...) in a string replacement, which corrupts LaTeX macros.
        tex = pat.sub(lambda _m: repl, tex)
        made.append(("(methods multiline placeholder)", 1))
    else:
        missing.append("(methods multiline placeholder)")

    out = args.out or args.tex.replace(".tex", "_filled.tex")
    open(out, "w").write(tex)

    print("\n=== substitutions ===")
    for s, n in made:
        print(f"  [ok] x{n}  {s}")
    for s in missing:
        print(f"  [MISSING] {s}")
    left = len(re.findall(r"\\verify\{", tex))
    print(f"\nwrote {out}")
    print(f"remaining \\verify tags in output: {left} "
          f"(expected: fig1 ~23%, tool versions, the fig1 protocol fork, DOIs, "
          f"repo URL, acknowledgements)")
    if missing:
        print("\n[warn] some placeholders were not found -- the .tex may have been "
              "edited. Check those spots by hand.")


if __name__ == "__main__":
    main()
