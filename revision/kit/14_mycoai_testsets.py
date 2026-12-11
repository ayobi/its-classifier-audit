#!/usr/bin/env python3
"""14_mycoai_testsets.py -- do the released models reproduce MycoAI's own reported results?
(Reviewer 4, minor point 8)

Runs the released MycoAI-CNN and MycoAI-BERT on MycoAI's own evaluation sets (from the MycoAI
data record, Zenodo 10946477, already downloaded by the overlap audit), scores them the way
mycoai-classify followed by mycoai-evaluate does (every record kept; per rank, only records
whose true label is known), and compares the
predictions record by record with the developers' published classifications (MycoAI results
record, Zenodo 10946511, results.zip, 54 MB).

  python 14_mycoai_testsets.py --data-dir revision_results/overlap/mycoai_data/data \
      --cnn ~/.cache/mycoai/MycoAI-CNN.pt --bert ~/.cache/mycoai/MycoAI-BERT.pt \
      --outdir revision_results/testsets
"""
import argparse
import glob
import os
import subprocess
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mycoai_compat  # noqa: E402

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import accuracy_score, balanced_accuracy_score  # noqa: E402
from mycoai import utils  # noqa: E402
from mycoai.data import Data  # noqa: E402

RESULTS_URL = "https://zenodo.org/records/10946511/files/results.zip?download=1"


def fetch_results(outdir):
    z = os.path.join(outdir, "published_results.zip")
    if not (os.path.exists(z) and zipfile.is_zipfile(z)):
        print("[testsets] downloading the published MycoAI results (Zenodo 10946511, 54 MB)", flush=True)
        subprocess.run(["wget", "-c", "-q", "--tries=5", "--timeout=60", "-O", z, RESULTS_URL], check=False)
    if not zipfile.is_zipfile(z):
        print("[testsets] could not get results.zip; skipping the record-by-record comparison")
        return []
    d = os.path.join(outdir, "published")
    with zipfile.ZipFile(z) as zz:
        zz.extractall(d)
        names = zz.namelist()
    with open(os.path.join(outdir, "published_files.tsv"), "w") as o:
        for n in names:
            o.write(n + "\n")
    return [os.path.join(d, n) for n in names if n.lower().endswith((".csv", ".tsv"))]


def score(true, pred):
    rows = []
    for lvl in utils.LEVELS:
        known = (true[lvl] != utils.UNKNOWN_STR).values
        t, p = true[lvl].values[known], pred[lvl].values[known]
        rows.append((lvl, int(known.sum()),
                     accuracy_score(t, p) if len(t) else float("nan"),
                     balanced_accuracy_score(t, p) if len(t) else float("nan")))
    return rows


def compare(pred, published, model, test):
    """Agreement with any published classification that looks like this model on this set."""
    out = []
    key_m = "bert" if "bert" in model.lower() else "cnn"
    for path in published:
        low = os.path.basename(path).lower()
        if key_m not in low or test.split(".")[0].lower() not in low:
            continue
        try:
            pub = pd.read_csv(path, sep=None, engine="python")
        except Exception as e:  # noqa: BLE001
            out.append((path, "unreadable", str(e)[:80]))
            continue
        levels = [l for l in utils.LEVELS if l in pub.columns]
        if not levels:
            out.append((path, "no rank columns", ",".join(map(str, pub.columns[:8]))))
            continue
        if len(pub) == len(pred):
            for lvl in levels:
                agree = (pub[lvl].astype(str).values == pred[lvl].astype(str).values).mean()
                out.append((path, f"agreement by row, {lvl}", f"{agree:.4f}"))
        else:
            out.append((path, "row counts differ", f"published {len(pub)} vs ours {len(pred)}"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cnn", required=True)
    ap.add_argument("--bert", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--sets", default="test1.fasta,test2.fasta,trainset_valid.fasta,test3.fasta")
    ap.add_argument("--no-published", action="store_true", help="skip the published-results download")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    utils.set_device("cuda" if torch.cuda.is_available() else "cpu")
    published = [] if a.no_published else fetch_results(a.outdir)

    met = open(os.path.join(a.outdir, "metrics.tsv"), "w")
    met.write("model\ttest_set\trecords\trank\tknown\taccuracy\tbalanced_accuracy\n")
    agr = open(os.path.join(a.outdir, "agreement_with_published.tsv"), "w")
    agr.write("model\ttest_set\tpublished_file\twhat\tvalue\n")
    for model_name, path in (("MycoAI-CNN", a.cnn), ("MycoAI-BERT", a.bert)):
        model = mycoai_compat.load_trusted(path, map_location=utils.DEVICE)
        model.to(utils.DEVICE)
        for test in a.sets.split(","):
            fa = os.path.join(a.data_dir, test)
            if not os.path.exists(fa):
                print(f"[testsets] no {fa}; skipped")
                continue
            # as mycoai-classify followed by mycoai-evaluate: every record kept, rows aligned
            true = Data(fa, allow_duplicates=True).data.reset_index(drop=True)
            pred = model.classify(fa).reset_index(drop=True)
            pred.to_csv(os.path.join(a.outdir, f"{model_name}__{test.split('.')[0]}.csv.gz"),
                        index=False, compression="gzip")
            for lvl, known, acc, bal in score(true, pred):
                met.write(f"{model_name}\t{test}\t{len(true)}\t{lvl}\t{known}\t{acc:.4f}\t{bal:.4f}\n")
            met.flush()
            for p, what, val in compare(pred, published, model_name, test):
                agr.write(f"{model_name}\t{test}\t{os.path.relpath(p, a.outdir)}\t{what}\t{val}\n")
            agr.flush()
            print(f"[testsets] {model_name} on {test}: {len(true)} records", flush=True)
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    met.close()
    agr.close()
    print(f"[out] {a.outdir}/metrics.tsv, agreement_with_published.tsv")


if __name__ == "__main__":
    main()
