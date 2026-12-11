#!/usr/bin/env python3
"""01_token_window.py -- does MycoAI-BERT's input window cut ITS2 off? (Reviewer 4, point 8)

MycoAI's BytePairEncoder keeps the first (length - 2) tokens of a sequence and drops
the rest (mycoai/data/encoders.py: self.sp.encode(seq)[:self.length-2]). In every arm
here ITS2 sits at the 3' end, so any truncation removes ITS2 first.

For each FASTA given, every sequence is tokenized with the encoder stored inside the
released BERT checkpoint. The script reports how many inputs exceed the window and how
much of the query's own ITS2 survives inside it. ITS2 is located by finding the query's
ITS2 (from --its2, same query ids) inside each input.

  python 01_token_window.py --model MycoAI-BERT.pt --its2 arm1_its2.fasta \
      --out revision_results/token/token_window arm*.fasta fullits_queries.fasta
"""
import argparse
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mycoai_compat  # noqa: E402  (must come before anything that imports mycoai)


def read_fasta(path):
    seqs, cur, buf = {}, None, []
    with open(path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(buf)
                cur = line[1:].split()[0].split(";")[0].split("|")[0]
                buf = []
            elif line:
                buf.append(line)
    if cur is not None:
        seqs[cur] = "".join(buf)
    return seqs


def clean(seq):
    return re.sub("[^ACTG]", "?", seq.upper())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="released MycoAI-BERT checkpoint")
    ap.add_argument("--its2", required=True,
                    help="FASTA of each query's ITS2 under full-ITS query ids (arm1)")
    ap.add_argument("--out", default="token_window")
    ap.add_argument("fasta", nargs="+")
    a = ap.parse_args()

    model = mycoai_compat.load_trusted(a.model, map_location="cpu")
    enc = model.dna_encoder
    if not hasattr(enc, "sp"):
        sys.exit(f"[error] {type(enc).__name__} is not a BPE encoder; nothing to check")
    window = int(enc.length)
    keep = window - 2  # CLS and SEP take two positions
    sp = enc.sp
    unk = sp.unk_id()
    print(f"[model] {type(enc).__name__}: window {window} tokens, {keep} for sequence, "
          f"vocabulary {getattr(enc, 'vocab_size', '?')}")

    def kept_bp(s, ids):
        """Number of leading bases that fall inside the kept tokens."""
        if len(ids) <= keep:
            return len(s)
        try:  # exact character offsets, sentencepiece >= 0.1.99
            proto = sp.encode(s, out_type="immutable_proto")
            return int(proto.pieces[keep - 1].end)
        except Exception:
            return sum(1 if i == unk else len(sp.id_to_piece(i)) for i in ids[:keep])

    its2 = {k: clean(v) for k, v in read_fasta(a.its2).items()}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    summary = open(a.out + "_summary.tsv", "w")
    summary.write("file\tn\tmedian_bp\tmedian_tokens\tmax_tokens\tn_over_window\t"
                  "n_with_its2\tn_its2_cut\tn_its2_fully_cut\tmean_its2_kept\t"
                  "median_bp_per_token\n")
    per = open(a.out + "_perquery.tsv", "w")
    per.write("file\tqid\tbp\ttokens\tkept_bp\tits2_start\tits2_bp\tits2_kept_bp\n")

    for path in a.fasta:
        name = os.path.basename(path)
        seqs = read_fasta(path)
        toks, lens, ratios, kept_fracs = [], [], [], []
        over = with_its2 = cut = fully = 0
        for q, raw in seqs.items():
            s = clean(raw)
            ids = sp.encode(s)
            n = len(ids)
            kb = kept_bp(s, ids)
            toks.append(n)
            lens.append(len(s))
            if n:
                ratios.append(len(s) / n)
            if n > keep:
                over += 1
            # arm variants are named <query>__<arm>__<n>; their ITS2 is the query's own
            t = its2.get(q) or its2.get(q.split("__")[0])
            start = s.rfind(t) if t else -1
            k2 = ""
            if start >= 0:
                with_its2 += 1
                k2 = max(0, min(len(t), kb - start))
                cut += k2 < len(t)
                fully += k2 == 0
                kept_fracs.append(k2 / len(t))
            per.write(f"{name}\t{q}\t{len(s)}\t{n}\t{kb}\t{start}\t"
                      f"{len(t) if t else ''}\t{k2}\n")

        def med(x):
            return statistics.median(x) if x else float("nan")

        mean_kept = sum(kept_fracs) / len(kept_fracs) if kept_fracs else float("nan")
        summary.write(f"{name}\t{len(seqs)}\t{med(lens)}\t{med(toks)}\t"
                      f"{max(toks) if toks else 0}\t{over}\t{with_its2}\t{cut}\t{fully}\t"
                      f"{mean_kept:.4f}\t{med(ratios):.2f}\n")
        print(f"[{name}] n={len(seqs)}  median tokens={med(toks)}  max={max(toks) if toks else 0}"
              f"  over window={over}  | ITS2 found in {with_its2}, cut in {cut}, fully cut in "
              f"{fully}, mean ITS2 kept {mean_kept:.3f}")

    summary.close()
    per.close()
    print(f"[out] {a.out}_summary.tsv and {a.out}_perquery.tsv")


if __name__ == "__main__":
    main()
