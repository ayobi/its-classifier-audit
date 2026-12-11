#!/usr/bin/env python3
"""Figure 2: the five methods at both loci (family recovery, genus recovery, novelty AUROC).
Values come from data/scored/results_summary.tsv; HiTaC's novelty AUROC, from its fitted
filter (family-rank confidence), is taken from out/main/hitac_novelty.tsv when
01_main_analyses.py has written it.

  python3 16_figure2.py [--results results_summary.tsv] [--out figA_methods.pdf]
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                            "figure.dpi": 100})  # as in the submitted figures
import matplotlib.pyplot as plt

COLOR = {"alignment": "#1a2744", "SINTAX": "#1f6f54", "HiTaC": "#7a5195",
         "MycoAI-BERT": "#c8922a", "MycoAI-CNN": "#c4293c"}
ORDER = ["alignment", "SINTAX", "HiTaC", "MycoAI-BERT", "MycoAI-CNN"]
LOCI = ["full ITS", "ITS2"]

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--results", default=str(REPO / "data" / "scored" / "results_summary.tsv"))
ap.add_argument("--hitac", default=str(HERE / "out" / "main" / "hitac_novelty.tsv"))
ap.add_argument("--out", default=str(HERE / "out" / "figA_methods.pdf"))
a = ap.parse_args()

R = {}
with open(a.results) as f:
    for row in csv.DictReader(f, delimiter="\t"):
        R[(row["locus"].strip(), row["method"].strip())] = {
            k: float(row[k]) for k in ("fam_seen", "fam_novel", "genus_seen", "auroc")}
if Path(a.hitac).exists():
    with open(a.hitac) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["rank"] == "family":
                R[({"full": "full ITS", "its2": "ITS2"}[row["locus"]], "HiTaC")]["auroc"] = float(row["auroc"])
missing = [(l, m) for l in LOCI for m in ORDER if (l, m) not in R]
if missing:
    raise SystemExit(f"missing rows: {missing}")

print("plotted values:")
for l in LOCI:
    for m in ORDER:
        d = R[(l, m)]
        print(f"  {l:9s} {m:12s} fam_seen {d['fam_seen']:5.1f}  fam_novel {d['fam_novel']:5.1f}  "
              f"genus_seen {d['genus_seen']:5.1f}  auroc {d['auroc']:.3f}")

specs = [("fam_seen", "family recovery, seen genera (%)",
          "(a) seen genera: only the released MycoAI models collapse on ITS2", (0, 100)),
         ("fam_novel", "family recovery, novel genera (%)", "(b) novel genera", (0, 100)),
         ("genus_seen", "genus recovery, seen genera (%)",
          "(c) genus rank (novel genera: 0% for all five)", (0, 100)),
         ("auroc", "novelty separability (AUROC)", "(d) does the score report novelty",
          (0.4, 1.0))]

fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5))
w = 0.16
for ax, (key, ylab, title, ylim) in zip(axes.ravel(), specs):
    present = [m for m in ORDER if not all(np.isnan(R[(l, m)][key]) for l in LOCI)]
    for i, m in enumerate(present):
        vals = [R[(l, m)][key] for l in LOCI]
        xs = np.arange(len(LOCI)) + (i - (len(present) - 1) / 2) * w
        ax.bar(xs, vals, width=w, color=COLOR[m], label=m, zorder=2)
        for x, v in zip(xs, vals):
            lab = f"{v:.3f}" if key == "auroc" else f"{v:.1f}"
            ax.text(x, v + (ylim[1] - ylim[0]) * 0.015, lab, ha="center", fontsize=7, zorder=3)
    if key == "auroc":
        ax.axhspan(ylim[0], 0.5, color="0.92", zorder=0)
        ax.axhline(0.5, ls="--", lw=1.5, color="black", zorder=1)
        ax.text(-0.45, 0.503, "chance (AUROC 0.5)", ha="left", va="bottom", fontsize=8,
                color="0.25", zorder=3,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.8))
    ax.set_xticks(np.arange(len(LOCI)))
    ax.set_xticklabels(LOCI, fontsize=9)
    ax.set_ylabel(ylab, fontsize=9)
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=10, loc="left")
h, lab = axes.ravel()[0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", ncol=5, frameon=False, fontsize=9,
           bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=[0, 0, 1, 0.955])
fig.savefig(a.out)
print(f"\nwrote {a.out}")
