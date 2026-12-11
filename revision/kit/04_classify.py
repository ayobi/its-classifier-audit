#!/usr/bin/env python3
"""04_classify.py -- the equivalent of `mycoai-classify --confidence`, loading the
checkpoint with the unpickling default overridden (manuscript Appendix A).
Output columns match mycoai-classify: id, phylum..species, P(phylum)..P(species).

  python 04_classify.py --model models/cnn_its2.pt --out preds/cnn_its2__pilot_queries.csv \
      pilot_queries.fasta
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mycoai_compat  # noqa: E402

import torch  # noqa: E402
from mycoai import utils  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("fasta")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    utils.set_device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = mycoai_compat.load_trusted(a.model, map_location=utils.DEVICE)
    prediction = model.classify(a.fasta, return_conf=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    prediction.to_csv(a.out)
    print(f"[out] {a.out} ({len(prediction)} rows)")


if __name__ == "__main__":
    main()
