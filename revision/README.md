# Revision (Briefings in Bioinformatics, BIB-26-2436)

Everything added for the revised manuscript. The original harness, its per-query tables and
the label sets are in `code/`, `data/` and `taxa/` at the top of this repository and are
unchanged.

| Folder | What it holds |
|---|---|
| `kit/` | Scripts that rebuild every input from the cited UNITE release and MycoAI data, check each one against the published sizes, and run all five methods on the new analyses. Run on a Linux machine with a GPU (see `kit/README.md`). |
| `results/` | What the kit produced: per-query predictions and scores for every new analysis, plus run logs. |
| `analysis/` | Scripts that compute every new value in the manuscript from `results/` and the repository's `data/` folder. |

## Recomputing the numbers

```bash
cd revision/analysis
bash run_all.sh        # under a minute; writes out/ (one .log per script)
```

Python 3.9 or later, with `numpy` and `matplotlib`. Each script also takes the path to a
results folder as its first argument, so another run of the kit can be checked the same way.

## Where each value comes from

| Manuscript | Script (`analysis/`) | Output (`analysis/out/`) |
|---|---|---|
| Family-resampled intervals (Appendix H), ITS2 drops (Section 3.2), denominators, recovery by phylum (Appendix I), donor baseline, SINTAX cutoff, ITSxRust subset | `01_main_analyses.py` | `main/*.tsv` |
| Risk–coverage and Figure 3, conformal novelty flag (Section 3.5) | `01_main_analyses.py` | `main/coverage*.tsv`, `main/conformal.tsv`, `main/figC_coverage.pdf` |
| HiTaC's filter score: novelty AUROC, coverage, flag (Table 1, Figure 2d, Sections 3.5 and 3.6) | `01_main_analyses.py` | `main/hitac_novelty.tsv`, HiTaC rows in `main/coverage_summary.tsv` and `main/conformal.tsv` |
| Table 2 and the Section 3.1 group contrasts | `02_overlap_groups.py` | `table2_rows.tex`, log |
| Section 3.1, queries with no near neighbour anywhere | `03_no_neighbour_subset.py` | `no_neighbour_subset.txt` |
| Table 4 | `04_donor_agreement.py` | log |
| The transformer's token window (Section 3.3) | `05_token_window_native.py`, `06_token_window_arm4.py` | logs |
| Redesigned perturbation arms: Tables 16–18 (Appendix K), Section 3.3 | `07_arms.py`, `08_arms_tables.py` | `arms_summary.tsv`, `app_*_rows.tex` |
| Every MycoAI score: Table 19 (Appendix L), Section 3.5 | `09_scores_auroc.py`, `10_scores_aurc.py`, `11_scores_table.py` | `tab_scores_rows.tex` |
| Retraining on matched references: Table 8, Section 3.7 | `12_matched_references.py` | `table8_rows.tex`, log |
| ITS1 (Section 3.8) | `13_its1.py` | log |
| Unseen-family genera and the five further draws (Section 3.8) | `14_unseen_families_and_draws.py` | log |
| Values quoted in the text without a table (exact differences, overlap counts, donor length matching, SINTAX run-to-run agreement, and others) | `15_text_checks.py` | log |
| Figure 2 | `16_figure2.py` | `figA_methods.pdf` |
| Calibration of each score, with HiTaC's filter (Table 12, Appendix G) | `17_calibration.py` | log |
| Reproduction of the published results on a second machine (Section 5) | `kit/11_repro_check.py` | `results/repro_check.txt` |
| MycoAI's own test sets (Section 3.8) | `kit/14_mycoai_testsets.py` | `results/testsets/` |
| Training and inference costs (Appendix B) | logged by the kit | `results/logs/`, `results/matched/models/*.json` |

Coverage curves and AURC average over the possible orderings of tied scores, so they do
not depend on a random seed. The bootstrap intervals use fixed seeds (2026 in
`01_main_analyses.py`, 7 in `03_no_neighbour_subset.py`), so reruns give the same values.
