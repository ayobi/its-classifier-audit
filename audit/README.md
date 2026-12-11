# Audit your own ITS classifier

This folder lets you run the paper's test on any fungal ITS classifier, not just MycoAI.
The test asks three questions:

1. **Does accuracy hold on ITS2?** Most surveys sequence ITS2, but many models are trained
   and tested on full-length ITS. Every query here comes twice, as the full-length record
   and as the ITS2 of the same record, so the drop is measured on identical records.
2. **What happens with genera the model has never seen?** Queries are split into genera in
   the model's label space ("seen") and genera outside it ("novel"). For novel genera the
   best possible answer is the right family. The test also checks whether the model's
   confidence can tell the two groups apart.
3. **How much of the score comes from the training data?** Optionally, each query is
   searched against your training sequences, and accuracy is split by how close the
   nearest training sequence is.

The queries are 5,222 records of UNITE+INSD 2024, one per genus (3,330 seen and 1,892 novel
for MycoAI's label space).

## 1. Rebuild the query sets

Download the UNITE+INSD 2024 release prepared for dnabarcoder (UNITE 10.0, 04.04.2024;
Zenodo record [13336328](https://zenodo.org/records/13336328)): the full-ITS FASTA
(`unite2024ITS`) and the ITS2 FASTA (`unite2024ITS2`). Then:

```bash
python audit/make_queries.py --full-fasta ~/unite2024/unite2024ITS.fasta \
    --its2-fasta ~/unite2024/unite2024ITS2.fasta --out queries/
```

This writes `queries/fullits_queries.fasta` and `queries/pilot_queries.fasta` (the ITS2 of
the same records), with the query ids from `data/truth/`. It should report 5,222 of 5,222
for both.

## 2. Run your model

Classify both files with your model and save one table per file. Each table needs a column
with the query id (`id` or `qid`, as in the FASTA), a `family` column and a `genus` column.
A confidence for the family call (higher = more confident) is optional, but it's needed for
the novelty and risk–coverage results. CSV or TSV both work. For MycoAI, the output of
`mycoai-classify` with `--confidence` works as is (its confidence column is `P(family)`).
Prefixes like `f__` and `g__` are removed before names are compared.

## 3. Score

```bash
python audit/score_classifier.py --name "My model" \
    --full my_model_fullits.csv --its2 my_model_its2.csv --score "P(family)" --out audit_out/
```

You need Python 3.8 or later and numpy. For each locus you get:
- family and genus recovery for seen and novel genera;
- the full-ITS-to-ITS2 drop on the same records;
- with a confidence column, novelty AUROC (0.5 is chance), the area under the
  risk–coverage curve (AURC, lower is better) and the accuracy of the most confident
  quarter of calls.

Intervals are 95% intervals from resampling families, because queries from one family
aren't independent. With the default strata, the paper's Table 1 is printed underneath for
comparison: alignment, SINTAX, HiTaC and both MycoAI models on the same queries. Everything
is also written to `audit_out/summary.tsv`.

As a check, running it on the MycoAI models we retrained gives back Table 8 of the paper
exactly. Here is part of the output for the transformer trained on ITS2:

```
== ITS2 (5,222 queries; 0 without a prediction, counted wrong)
  seen genera   (n=3,330): family  89.4% [88.0, 90.7]   genus  80.2% [78.7, 81.8]
  novel genera  (n=1,892): family  56.6% [51.5, 61.1]   genus   0.0% [0.0, 0.0]
```

## 4. Optional: how close are the queries to your training data?

Search both query sets against your training sequences with
[vsearch](https://github.com/torognes/vsearch). These are the settings used in the paper:

```bash
vsearch --fastx_uniques my_training.fasta --fastaout train_uniques.fasta --minuniquesize 1
for q in fullits pilot; do
  vsearch --usearch_global queries/${q}_queries.fasta --db train_uniques.fasta \
    --id 0.75 --maxaccepts 8 --maxrejects 64 --strand both --threads 8 \
    --userfields query+target+id+ql+tl --userout overlap_${q}.tsv
done
```

For millions of training sequences, split `train_uniques.fasta` into chunks and
concatenate the outputs. The paper used 750,000 sequences per chunk.

Then add `--overlap-full overlap_fullits.tsv --overlap-its2 overlap_pilot.tsv` to the
scoring command. Recovery is then split into three groups: queries with an identical
training sequence (100% as vsearch reports it; end gaps aren't counted), a near-identical
one (99 to under 100%), or none at 99% or above.

## 5. Optional: your model has a different label space

The default seen/novel split uses MycoAI's genus label space (`revision/kit/ref_data/genus.txt`).
If your model was trained on a different set of genera, pass its genus list (one per
line) with `--label-space my_genera.txt`.

The paper's Table 1 is then on different strata, so build a best-hit alignment baseline
that knows exactly the genera your model knows, minus the query records themselves:

```bash
python revision/kit/harness/build_align_reference.py \
    --classification ~/unite2024/unite2024ITS.classification --fasta ~/unite2024/unite2024ITS.fasta \
    --genus-file my_genera.txt --exclude-ids data/truth/fullits_truth.tsv --max-per-genus 20 \
    --out-fasta align_ref.fasta --out-map align_ref_map.tsv
vsearch --usearch_global queries/fullits_queries.fasta --db align_ref.fasta \
    --id 0.5 --maxaccepts 1 --top_hits_only --strand both --threads 4 \
    --userfields query+target+id --userout align_full.hits
```

Do the same with the ITS2 files (`unite2024ITS2.*`, `pilot_truth.tsv`, `pilot_queries.fasta`)
for `align_its2.hits`. Then add `--align-full align_full.hits --align-its2 align_its2.hits
--align-map align_ref_map.tsv align_ref_its2_map.tsv` to the scoring command. You get
alignment on the same strata, with the gap to your model and its interval.

A single full-ITS reference for both query sets is a simpler option. In the paper, it
worked at least as well on ITS2 queries as an ITS2 reference did.

## What to report

From the paper's recommendations, when you report accuracy for an ITS classifier:
- the region and length of the sequences it was evaluated on;
- how much of the evaluation set the training data already holds;
- a classical baseline (best-hit alignment, for example) on the same queries.

If you use this, please cite: O'Brien A, Gardette A, Marín C, Parada P. Released MycoAI
models lose most of their accuracy on ITS2-only queries and trail classical baselines on
sequences absent from their training data. *Briefings in Bioinformatics* (in revision).
Code and data: [github.com/ayobi/its-classifier-audit](https://github.com/ayobi/its-classifier-audit),
doi:[10.5281/zenodo.23065594](https://doi.org/10.5281/zenodo.23065594).
