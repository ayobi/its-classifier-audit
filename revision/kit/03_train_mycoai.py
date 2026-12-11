#!/usr/bin/env python3
"""03_train_mycoai.py -- train a MycoAI model with mycoai-train's default recipe,
offline, on a reference of your choice, with timings.
(Reviewer 1 point 1; Reviewer 3 points 3-4; Reviewer 4 point 1 and minor 7)

Mirrors mycoai/scripts/train.py in mycoai-its 0.0.5: 'kmer-spectral' + SimpleCNN with
one 256-unit layer for the CNN, 'bpe' + BERT() defaults (8 layers, d_model 512) for the
transformer, multi-head output, hierarchical label smoothing, weighted loss 0.5, Adam
with learning rate 1e-4, batch 64, 50 epochs. Two deliberate differences, both so that
the full-ITS and ITS2 models see exactly the same records:
  * duplicates are kept (MycoAI drops identical sequence+species pairs on load, which
    removes more records at ITS2 than at full length), and
  * the 10% validation split is fixed by record id (shared_split.tsv), not random.

  python 03_train_mycoai.py --arch CNN --fasta shared/shared_its2_mycoai.fasta \
      --split shared/shared_split.tsv --out models/cnn_its2.pt
  python 03_train_mycoai.py --arch BERT --benchmark --fasta ... --split ...
      (trains two short epochs on 640 records and projects the full run's time)
"""
import argparse
import json
import os
import platform
import random
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mycoai_compat  # noqa: E402  (must come before mycoai)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from mycoai import utils  # noqa: E402
from mycoai.data import Data  # noqa: E402
from mycoai.modules import BERT, SeqClassNetwork, SimpleCNN  # noqa: E402
from mycoai.train import SeqClassTrainer  # noqa: E402
from mycoai.train.loss import CrossEntropyLoss  # noqa: E402


def read_training_fasta(path):
    parser = Data.__new__(Data)  # unite_parser only needs the instance for a helper
    rows, header, buf = [], None, []

    def flush():
        if header is not None:
            rows.append(parser.unite_parser(header) + ["".join(buf).upper()])

    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(">"):
                flush()
                header, buf = line[1:].strip(), []
            elif line.strip():
                buf.append(line.strip())
    flush()
    return pd.DataFrame(rows, columns=["id"] + utils.LEVELS + ["sequence"])


def gpu_info():
    if not torch.cuda.is_available() or "cuda" not in str(utils.DEVICE):
        return {"gpu": None, "gpu_peak_gb": None}
    return {"gpu": torch.cuda.get_device_name(0),
            "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}


def peak_rss_gb():
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return kb / (1024 ** 3) if platform.system() == "Darwin" else kb / (1024 ** 2)


def build_and_train(df_train, df_valid, arch, epochs, label, batch_size=64):
    encoding = "kmer-spectral" if arch == "CNN" else "bpe"
    t0 = time.time()
    train_data = Data(df_train.reset_index(drop=True), name=f"{label} train").encode_dataset(encoding)
    valid_data = Data(df_valid.reset_index(drop=True), name=f"{label} valid").encode_dataset(
        train_data.dna_encoder, train_data.tax_encoder)
    t_encode = time.time() - t0

    if arch == "CNN":
        base, fcn = SimpleCNN(), [256]
    else:
        base, fcn = BERT(train_data.dna_encoder.vocab_size), []
    model = SeqClassNetwork(base_arch=base, dna_encoder=train_data.dna_encoder,
                            output="multi", tax_encoder=train_data.tax_encoder,
                            fcn_layers=fcn)
    model = model.to(utils.DEVICE)
    loss = train_data.weighted_loss(CrossEntropyLoss, strength=0.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    label_smoothing = [0.02, 0.02, 0.02, 0.02, 0.02, 0]

    run = mycoai_compat.patch_trainer()
    t1 = time.time()
    model, _ = SeqClassTrainer.train(model, train_data, valid_data, epochs=epochs,
                                     loss=loss, batch_size=batch_size, optimizer=optimizer,
                                     levels=utils.LEVELS, label_smoothing=label_smoothing)
    t_train = time.time() - t1
    return model, run.history, t_encode, t_train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["CNN", "BERT"], required=True)
    ap.add_argument("--fasta", required=True, help="MycoAI-format training FASTA")
    ap.add_argument("--split", required=True, help="shared_split.tsv")
    ap.add_argument("--out", default=None, help="where to save the trained model (.pt)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=64,
                    help="mycoai-train default 64; lower it only if memory runs out")
    ap.add_argument("--benchmark", action="store_true",
                    help="train 2 short epochs on 640 records and project the full run")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    utils.set_device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    utils.VERBOSE = 1

    df = read_training_fasta(a.fasta)
    split = pd.read_csv(a.split, sep="\t", dtype=str)
    valid_ids = set(split.loc[split["split"] == "valid", "id"])
    df_valid = df[df["id"].isin(valid_ids)]
    df_train = df[~df["id"].isin(valid_ids)]
    print(f"[data] {a.fasta}: {len(df)} records -> train {len(df_train)}, valid {len(df_valid)} "
          f"| device {utils.DEVICE} | threads {a.threads}")

    if a.benchmark:
        sub_t = df_train.sample(n=min(640, len(df_train)), random_state=0)
        sub_v = df_valid.sample(n=min(64, len(df_valid)), random_state=0)
        _, hist, _, _ = build_and_train(sub_t, sub_v, a.arch, 2, "benchmark", a.batch_size)
        if len(hist) >= 2:
            per_epoch_sub = hist[1]["_time"] - hist[0]["_time"]
        else:
            per_epoch_sub = float("nan")
        scale = len(df_train) / len(sub_t)
        epoch_h = per_epoch_sub * scale / 3600
        msg = (f"[benchmark] {a.arch} on {utils.DEVICE} with {a.threads} threads: "
               f"{per_epoch_sub:.1f} s per epoch on {len(sub_t)} records -> about "
               f"{epoch_h:.2f} h per full epoch -> about {epoch_h * a.epochs:.1f} h for "
               f"{a.epochs} epochs, per model (two models are needed). Peak memory "
               f"{peak_rss_gb():.1f} GB at batch {a.batch_size}.")
        print(msg)
        with open(os.path.splitext(a.out or "benchmark")[0] + "_benchmark.json", "w") as f:
            json.dump({"arch": a.arch, "device": str(utils.DEVICE), "threads": a.threads,
                       "batch_size": a.batch_size, "peak_rss_gb": round(peak_rss_gb(), 2),
                       "sub_records": len(sub_t), "sec_per_epoch_sub": per_epoch_sub,
                       "projected_hours_per_epoch": epoch_h,
                       "projected_hours_total": epoch_h * a.epochs,
                       "epochs": a.epochs, **gpu_info()}, f, indent=1)
        return

    if not a.out:
        sys.exit("[error] --out is required unless --benchmark")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    model, hist, t_encode, t_train = build_and_train(df_train, df_valid, a.arch, a.epochs,
                                                     os.path.basename(a.out), a.batch_size)
    torch.save(model, a.out)
    n_params = int(sum(p.numel() for p in model.parameters()))
    log = {
        "arch": a.arch, "fasta": a.fasta, "model": a.out,
        "n_records": len(df), "n_train": len(df_train), "n_valid": len(df_valid),
        "epochs": a.epochs, "device": str(utils.DEVICE), "threads": a.threads,
        "seed": a.seed, "batch_size": a.batch_size, "encode_seconds": round(t_encode, 1),
        "train_seconds": round(t_train, 1), "peak_rss_gb": round(peak_rss_gb(), 2),
        "parameters": n_params, "torch": torch.__version__, **gpu_info(),
        "history": hist,
    }
    with open(os.path.splitext(a.out)[0] + "_trainlog.json", "w") as f:
        json.dump(log, f, indent=1)
    print(f"[done] {a.out}: {t_train / 3600:.2f} h training, peak memory "
          f"{log['peak_rss_gb']} GB, {n_params:,} parameters")


if __name__ == "__main__":
    main()
