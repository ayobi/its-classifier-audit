#!/usr/bin/env python3
"""
compare_its2_extractions.py -- compare two independent ITS2 extractions of the
same records, and emit the second one re-keyed for the existing harness.

  python compare_its2_extractions.py \
      --a arm1_its2.fasta --a-label dnabarcoder \
      --b itsxrust_out/ITS2.fasta --b-label ITSxRust \
      --out arm5_its2rust.fasta

The point is to test whether the classifier collapse on ITS2 depends on how the
ITS2 boundary was drawn. Both inputs must derive from the same records; --a is
assumed already keyed by query id, and --b is keyed by whatever the extraction
tool produced, so headers are normalized by stripping the region and orientation
suffixes such tools append (|F|ITS2, .ITS2, _ITS2, ;ITS2 and similar).

Reports counts, length distributions, and the per-record relationship between the
two extractions: identical, one contained in the other, or overlapping with
offset boundaries. Boundary disagreement is the quantity of interest, since it is
what a reviewer means when asking whether the result is an extraction artefact.

stdlib only.
"""
import argparse, re, statistics as st, sys

SUFFIX = re.compile(
    r"(\|[FR]\|ITS2|\|ITS2|\.ITS2|_ITS2|;ITS2|\|F\||\|R\|)\s*$", re.IGNORECASE)


def read_fasta(path, normalize=False):
    seqs, cur, buf = {}, None, []
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                if cur:
                    seqs[cur] = "".join(buf).upper()
                h = line[1:].strip()
                if normalize:
                    h = SUFFIX.sub("", h)
                    h = h.split()[0] if h.split() else h
                    h = h.split("|")[0]
                else:
                    h = h.split()[0]
                cur, buf = h, []
            else:
                buf.append(line.strip())
        if cur:
            seqs[cur] = "".join(buf).upper()
    return seqs


def describe(name, seqs):
    L = sorted(len(v) for v in seqs.values())
    if not L:
        print(f"  {name}: empty")
        return
    q = lambda p: L[min(len(L) - 1, int(p * len(L)))]
    print(f"  {name:14s} n={len(seqs):6d}  median {int(st.median(L)):5d} bp  "
          f"IQR {q(0.25)}-{q(0.75)}  range {L[0]}-{L[-1]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--a-label", default="A")
    ap.add_argument("--b-label", default="B")
    ap.add_argument("--out", default=None,
                    help="write B re-keyed to A's ids, restricted to shared ids")
    ap.add_argument("--out-a", default=None,
                    help="write A restricted to the same shared ids, so the two "
                         "extractions can be compared on an identical subset")
    args = ap.parse_args()

    A = read_fasta(args.a)
    B = read_fasta(args.b, normalize=True)
    print("=== extractions ===")
    describe(args.a_label, A)
    describe(args.b_label, B)

    shared = sorted(set(A) & set(B))
    print(f"\nshared ids: {len(shared)}   "
          f"only in {args.a_label}: {len(set(A) - set(B))}   "
          f"only in {args.b_label}: {len(set(B) - set(A))}")
    if not shared:
        sys.exit("[error] no shared ids; header normalization may have failed. "
                 f"Examples: {args.a_label} {list(A)[:3]}, "
                 f"{args.b_label} {list(B)[:3]}")
    if len(set(B) - set(A)):
        ex = sorted(set(B) - set(A))[:3]
        print(f"  unmatched {args.b_label} ids, for checking normalization: {ex}")

    identical = a_in_b = b_in_a = overlap = disjoint = 0
    delta = []
    for k in shared:
        a, b = A[k], B[k]
        delta.append(len(b) - len(a))
        if a == b:
            identical += 1
        elif a in b:
            a_in_b += 1
        elif b in a:
            b_in_a += 1
        else:
            seed = a[:25] if len(a) >= 25 else a
            overlap += 1 if (seed and seed in b) else 0
            disjoint += 0 if (seed and seed in b) else 1

    n = len(shared)
    pct = lambda x: f"{100*x/n:5.1f}%"
    print(f"\n=== per-record relationship (n={n}) ===")
    print(f"  identical                          {identical:6d}  {pct(identical)}")
    print(f"  {args.a_label} contained in {args.b_label:<12s}      {a_in_b:6d}  {pct(a_in_b)}")
    print(f"  {args.b_label} contained in {args.a_label:<12s}      {b_in_a:6d}  {pct(b_in_a)}")
    print(f"  overlapping, offset boundaries      {overlap:6d}  {pct(overlap)}")
    print(f"  no shared 25-mer start              {disjoint:6d}  {pct(disjoint)}")

    delta.sort()
    print(f"\n  length difference ({args.b_label} minus {args.a_label}): "
          f"median {int(st.median(delta))} bp, "
          f"range {delta[0]} to {delta[-1]}")
    agree = identical + a_in_b + b_in_a
    print(f"  boundaries agree exactly or nest: {100*agree/n:.1f}% of records")

    if args.out:
        with open(args.out, "w") as f:
            for k in shared:
                f.write(f">{k}\n{B[k]}\n")
        print(f"\n[out] {len(shared)} sequences -> {args.out}")
    if args.out_a:
        with open(args.out_a, "w") as f:
            for k in shared:
                f.write(f">{k}\n{A[k]}\n")
        print(f"[out] {len(shared)} sequences -> {args.out_a}")
    if args.out and args.out_a:
        print("      classify both and compare: they cover an identical subset of "
              "records, so the difference is the extraction and nothing else. "
              "Absolute values will not match the numbers reported on the full "
              "query set, since the extractable subset is not a random sample.")


if __name__ == "__main__":
    main()
