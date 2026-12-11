#!/usr/bin/env python3
"""make_queries.py -- rebuild the paper's two query sets from the public UNITE release.

The queries are 5,222 records of UNITE+INSD 2024 as released for dnabarcoder (UNITE 10.0,
04.04.2024; Zenodo record 13336328), one per genus. The truth tables list each query's id
(qid), the release's record id (orig_id), genus, family and stratum. This writes

  fullits_queries.fasta   the full-length records (from the release's full-ITS FASTA)
  pilot_queries.fasta     the ITS2 of the same records (from the release's ITS2 FASTA)

with the qids as FASTA ids, which is what score_classifier.py expects.

  python audit/make_queries.py --full-fasta ~/unite2024/unite2024ITS.fasta \\
      --its2-fasta ~/unite2024/unite2024ITS2.fasta --out queries/

Plain or gzipped FASTA. Python 3.8+, standard library only.
"""
import argparse
import csv
import gzip
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
TRUTH_DIRS = [REPO / "data" / "truth", REPO / "revision" / "kit" / "ref_data"]


def open_text(path):
    path = str(path)
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def extract(unite_fasta, truth_rows, out_path):
    """Write each truth-table record under its qid; returns the number not found."""
    want = {r["orig_id"]: r["qid"] for r in truth_rows}
    got, cur, keep, buf = {}, None, False, []
    with open_text(unite_fasta) as f:
        for line in f:
            if line.startswith(">"):
                if keep and buf and cur not in got:
                    got[cur] = "".join(buf)
                cur = line[1:].strip().split()[0].split("|")[0]
                keep, buf = cur in want and cur not in got, []
            elif keep:
                buf.append(line.strip())
    if keep and buf and cur not in got:
        got[cur] = "".join(buf)
    with open(out_path, "w") as o:
        for orig, qid in sorted(want.items(), key=lambda kv: kv[1]):
            if orig in got:
                o.write(f">{qid}\n{got[orig]}\n")
    return len(want) - len(got)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--full-fasta", required=True, help="the release's full-ITS FASTA (unite2024ITS)")
    ap.add_argument("--its2-fasta", required=True, help="the release's ITS2 FASTA (unite2024ITS2)")
    ap.add_argument("--truth-dir", default=None, help="folder with fullits_truth.tsv and pilot_truth.tsv")
    ap.add_argument("--out", default="queries")
    a = ap.parse_args()

    tdir = Path(a.truth_dir) if a.truth_dir else next(
        (d for d in TRUTH_DIRS if (d / "fullits_truth.tsv").exists()), None)
    if tdir is None:
        sys.exit("[error] truth tables not found; pass --truth-dir (the repo's data/truth)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bad = 0
    for fasta, truth, name in ((a.full_fasta, "fullits_truth.tsv", "fullits_queries.fasta"),
                               (a.its2_fasta, "pilot_truth.tsv", "pilot_queries.fasta")):
        with open(tdir / truth) as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        missing = extract(fasta, rows, out / name)
        print(f"[out] {out / name}: {len(rows) - missing:,} of {len(rows):,} queries"
              + (f" ({missing} not found in {fasta}: is this the UNITE+INSD 2024 release?)" if missing else ""))
        bad += missing
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
