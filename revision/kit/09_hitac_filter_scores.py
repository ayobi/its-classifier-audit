#!/usr/bin/env python3
"""09_hitac_filter_scores.py -- HiTaC's own confidence for its family call
(Reviewer 3 p7 l8-13; Reviewer 4 point 11; Reviewer 1 point 6).

The hitac-filter command computes a confidence from a separately trained hierarchical
filter but, in the released version, writes only the truncated taxonomy. This computes
the same quantity (hitac._utils.compute_confidence: the filter's probability for the
label HiTaC assigned) at every rank, and writes the family and genus values.

  hitac-fit-filter --reference align_ref_sintax_hitac.fasta --filter filter_full.pkl
  python 09_hitac_filter_scores.py --filter filter_full.pkl --reads fullits_queries.fasta \
      --classification align_ref_sintax__fullits_queries.tsv --out hitac_conf_full.tsv
"""
import argparse
import pickle
from multiprocessing import cpu_count

import numpy as np
from hitac._utils import (compute_frequencies, compute_possible_kmers, load_classification,
                          load_fasta, search)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--filter", required=True)
    ap.add_argument("--reads", required=True)
    ap.add_argument("--classification", required=True, help="hitac-classify output for --reads")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kmer", type=int, default=6)
    ap.add_argument("--threads", type=int, default=cpu_count())
    a = ap.parse_args()

    kmers = compute_possible_kmers(a.kmer)
    seqs, ids = load_fasta(fasta_path=a.reads, reference=False)
    x = compute_frequencies(seqs, kmers, a.threads)
    filt = pickle.load(open(a.filter, "rb"))
    proba = filt.predict_proba(x)
    classes = filt.classes_
    cls = load_classification(a.classification)
    if len(cls) != len(ids):
        raise SystemExit(f"[error] {len(cls)} classifications for {len(ids)} reads; "
                         "they must come from the same FASTA in the same order")
    n_rank = len(classes)
    with open(a.out, "w") as o:
        o.write("id\t" + "\t".join(f"conf_rank{r}" for r in range(n_rank)) + "\tlabels\n")
        for row, rid in enumerate(ids):
            vals = []
            for r in range(n_rank):
                lab = cls[row][r] if r < len(cls[row]) else ""
                try:
                    k = search(lab, classes[r])
                    vals.append(float(proba[r][row][k]))
                except Exception:
                    vals.append(float("nan"))
            o.write(f"{rid}\t" + "\t".join("nan" if np.isnan(v) else f"{v:.5f}" for v in vals)
                    + "\t" + ",".join(cls[row]) + "\n")
    print(f"[out] {a.out}: {len(ids)} reads, {n_rank} ranks (rank order as in the reference "
          f"headers, e.g. d,p,c,o,f,g: family is rank 4)")


if __name__ == "__main__":
    main()
