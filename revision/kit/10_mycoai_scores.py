#!/usr/bin/env python3
"""10_mycoai_scores.py -- other uncertainty scores for a MycoAI model (Reviewer 4 points 11-12).

For each query: the top softmax value and the entropy of the family and genus heads, the
energy score of those heads (minus the log-sum-exp of the logits), and the cosine
distance from the query's representation (the input to the output heads) to its nearest
neighbour among the reference sequences' representations.

  python 10_mycoai_scores.py --model MycoAI-BERT.pt --ref align_ref.fasta \
      --out revision_results/scores/bert fullits_queries.fasta pilot_queries.fasta
Writes <out>__<query file>.tsv for each query file.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mycoai_compat  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from mycoai import utils  # noqa: E402

FAMILY, GENUS = 3, 4  # mycoai utils.LEVELS index


def run(model, fasta):
    td, ids = model._encode_input_data(fasta, return_ids=True)
    dl = torch.utils.data.DataLoader(td, batch_size=utils.PRED_BATCH_SIZE, shuffle=False)
    feats, logit = [], {FAMILY: [], GENUS: []}
    with torch.no_grad():
        for x, _ in dl:
            h = model.base_arch(x.to(utils.DEVICE))
            for layer in model.fcn:
                h = layer(h)
            feats.append(h.float().cpu())
            for lvl in logit:
                logit[lvl].append(model.output.output[lvl](h).float().cpu())
    return (ids.ravel(), torch.cat(feats).numpy(),
            {k: torch.cat(v).numpy() for k, v in logit.items()})


def head_scores(z):
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    s = p.sum(axis=1, keepdims=True)
    p = p / s
    pmax = p.max(axis=1)
    ent = -(p * np.log(np.clip(p, 1e-12, 1))).sum(axis=1)
    return pmax, ent


def energy(z):
    m = z.max(axis=1)
    return -(m + np.log(np.exp(z - m[:, None]).sum(axis=1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", default=None, help="reference FASTA for nearest-neighbour distance")
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("fasta", nargs="+")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    utils.set_device("cuda" if torch.cuda.is_available() else "cpu")
    model = mycoai_compat.load_trusted(a.model, map_location=utils.DEVICE)
    model.eval()

    ref_unit = None
    if a.ref:
        _, rf, _ = run(model, a.ref)
        ref_unit = rf / np.clip(np.linalg.norm(rf, axis=1, keepdims=True), 1e-12, None)
        print(f"[ref] {len(rf)} reference representations of size {rf.shape[1]}")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for fasta in a.fasta:
        ids, f, lg = run(model, fasta)
        pf, hf = head_scores(lg[FAMILY])
        pg, hg = head_scores(lg[GENUS])
        ef, eg = energy(lg[FAMILY]), energy(lg[GENUS])
        knn = np.full(len(ids), np.nan)
        if ref_unit is not None:
            qu = f / np.clip(np.linalg.norm(f, axis=1, keepdims=True), 1e-12, None)
            for i in range(0, len(qu), 2048):
                knn[i:i + 2048] = 1 - (qu[i:i + 2048] @ ref_unit.T).max(axis=1)
        out = f"{a.out}__{os.path.splitext(os.path.basename(fasta))[0]}.tsv"
        with open(out, "w") as o:
            o.write("id\tp_family\tp_genus\tentropy_family\tentropy_genus\tenergy_family\t"
                    "energy_genus\tnn_cosine_distance\n")
            for i, q in enumerate(ids):
                o.write(f"{q}\t{pf[i]:.6f}\t{pg[i]:.6f}\t{hf[i]:.6f}\t{hg[i]:.6f}\t{ef[i]:.6f}\t"
                        f"{eg[i]:.6f}\t{knn[i]:.6f}\n")
        print(f"[out] {out} ({len(ids)} queries)")


if __name__ == "__main__":
    main()
