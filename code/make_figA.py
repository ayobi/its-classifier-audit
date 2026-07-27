#!/usr/bin/env python3
"""
make_figA.py -- four-panel method comparison across two loci for the audit paper.

  python make_figA.py --results results_summary.tsv

results_summary.tsv columns (tab separated, header required):
  locus  method  fam_seen  fam_novel  genus_seen  auroc
locus values "full ITS" and "ITS2"; percentages as numbers, auroc as a fraction.
Every plotted number lives in that file so the figure and the tables cannot diverge.
"""
import argparse, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLOR = {"SINTAX": "#1f6f54", "alignment": "#1a2744", "HiTaC": "#7a5195",
         "MycoAI-BERT": "#c8922a", "MycoAI-CNN": "#c4293c"}
ORDER = ["SINTAX", "alignment", "HiTaC", "MycoAI-BERT", "MycoAI-CNN"]
LOCI = ["full ITS", "ITS2"]

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results_summary.tsv")
ap.add_argument("--out", default="figA_methods.pdf")
a = ap.parse_args()

R = {}
for row in csv.DictReader(open(a.results), delimiter="\t"):
    R[(row["locus"].strip(), row["method"].strip())] = {
        k: float(row[k]) for k in ("fam_seen", "fam_novel", "genus_seen", "auroc")}
missing = [(l, m) for l in LOCI for m in ORDER if (l, m) not in R]
if missing:
    raise SystemExit(f"missing rows: {missing}")

print("plotted values:")
for l in LOCI:
    for m in ORDER:
        d = R[(l, m)]
        print(f"  {l:9s} {m:12s} fam_seen {d['fam_seen']:5.1f}  "
              f"fam_novel {d['fam_novel']:5.1f}  genus_seen {d['genus_seen']:5.1f}  "
              f"auroc {d['auroc']:.3f}")

specs = [("fam_seen", "family recovery, seen genera (%)",
          "(a) seen genera: only the classifiers collapse on ITS2", (0, 100)),
         ("fam_novel", "family recovery, novel genera (%)",
          "(b) novel genera", (0, 100)),
         ("genus_seen", "genus recovery, seen genera (%)",
          "(c) genus rank (novel genera: 0% for all five)", (0, 100)),
         ("auroc", "novelty separability (AUROC)",
          "(d) does the score report novelty", (0.4, 1.0))]

fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5))
w = 0.16
for ax, (key, ylab, title, ylim) in zip(axes.ravel(), specs):
    present = [m for m in ORDER
               if not all(np.isnan(R[(l, m)][key]) for l in LOCI)]
    for i, m in enumerate(present):
        vals = [R[(l, m)][key] for l in LOCI]
        xs = np.arange(len(LOCI)) + (i - (len(present) - 1) / 2) * w
        ax.bar(xs, vals, width=w, color=COLOR[m], label=m)
        for x, v in zip(xs, vals):
            lab = f"{v:.3f}" if key == "auroc" else f"{v:.1f}"
            ax.text(x, v + (ylim[1] - ylim[0]) * 0.015, lab, ha="center", fontsize=7)
    if key == "auroc":
        ax.axhline(0.5, ls="--", lw=1, color="0.4")
        ax.text(-0.45, 0.508, "chance", ha="left", va="bottom", fontsize=8, color="0.4")
    ax.set_xticks(np.arange(len(LOCI))); ax.set_xticklabels(LOCI, fontsize=9)
    ax.set_ylabel(ylab, fontsize=9); ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=10, loc="left")
h, lab = axes.ravel()[0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", ncol=5, frameon=False, fontsize=9,
           bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=[0, 0, 1, 0.955]); fig.savefig(a.out)
print(f"\nwrote {a.out}")
