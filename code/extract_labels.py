#!/usr/bin/env python3
"""
extract_labels.py -- recover a MycoAI model's per-rank label space from the
distributed .pt file, and optionally diff it against a previous extraction.

  python extract_labels.py --model ~/models/MycoAI-BERT.pt \
      --outdir ~/mycoai_taxa_bert --compare ~/mycoai_taxa

The label space IS the model's training taxonomy: a genus the model cannot emit
is a genus it was not trained on. Recovering it from the model rather than from a
reconstructed training set makes the seen/novel stratification exact and
independent of reference release.

--compare diffs against an existing extraction. If the genus sets are identical,
query sets and alignment references built for that model can be reused unchanged,
and the two models become a paired comparison.

Set TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 before running on torch >= 2.6.
"""
import argparse, os, sys

RANK_HINTS = {"phylum": 18, "class": 70, "order": 231, "family": 791,
              "genus": 3695, "species": 14742}


def find_encoders(model):
    """Return [(label, encoder)] for anything exposing sklearn-style classes_."""
    found = []
    containers = [("model", model)]
    te = getattr(model, "tax_encoder", None)
    if te is not None:
        containers.append(("tax_encoder", te))
    for cname, obj in containers:
        for attr in dir(obj):
            if attr.startswith("_"):
                continue
            try:
                v = getattr(obj, attr)
            except Exception:
                continue
            if hasattr(v, "classes_"):
                found.append((f"{cname}.{attr}", v))
            elif isinstance(v, (list, tuple)):
                for i, e in enumerate(v):
                    if hasattr(e, "classes_"):
                        found.append((f"{cname}.{attr}[{i}]", e))
            elif isinstance(v, dict):
                for k, e in v.items():
                    if hasattr(e, "classes_"):
                        found.append((f"{cname}.{attr}[{k!r}]", e))
    # de-duplicate encoders reached by more than one path
    seen, uniq = set(), []
    for label, e in found:
        key = id(e)
        if key not in seen:
            seen.add(key)
            uniq.append((label, e))
    return uniq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--compare", default=None,
                    help="directory of a previous extraction to diff against")
    args = ap.parse_args()

    import torch
    path = os.path.expanduser(args.model)
    print(f"[load] {path}")
    m = torch.load(path, map_location="cpu", weights_only=False)
    print(f"[load] type: {type(m).__name__}")

    enc = find_encoders(m)
    if not enc:
        sys.exit("[error] no label encoders found; paste "
                 "`[a for a in dir(model) if not a.startswith('_')]` and I will locate them")

    outdir = os.path.expanduser(args.outdir)
    os.makedirs(outdir, exist_ok=True)
    written = {}
    print(f"\n[found] {len(enc)} label sets:")
    for label, e in sorted(enc, key=lambda x: len(x[1].classes_)):
        names = [str(x) for x in e.classes_]
        rank = min(RANK_HINTS, key=lambda r: abs(RANK_HINTS[r] - len(names)))
        with open(os.path.join(outdir, rank + ".txt"), "w") as f:
            f.write("\n".join(names) + "\n")
        written[rank] = set(names)
        flag = "" if abs(RANK_HINTS[rank] - len(names)) <= 2 else "   <-- differs from expected"
        print(f"  {label:26s} n={len(names):6d}  -> {rank}.txt  "
              f"(expected ~{RANK_HINTS[rank]}){flag}")
        print(f"       e.g. {names[:3]}")

    if not args.compare:
        print(f"\n[out] {outdir}")
        return

    cmp_dir = os.path.expanduser(args.compare)
    print(f"\n=== diff against {cmp_dir} ===")
    identical = True
    for rank in ("family", "genus"):
        f = os.path.join(cmp_dir, rank + ".txt")
        if not os.path.exists(f) or rank not in written:
            print(f"  {rank}: missing on one side, cannot compare")
            identical = False
            continue
        old = {l.strip() for l in open(f) if l.strip()}
        new = written[rank]
        if old == new:
            print(f"  {rank}: IDENTICAL ({len(new)} labels)")
        else:
            identical = False
            print(f"  {rank}: DIFFERENT  old={len(old)} new={len(new)} "
                  f"shared={len(old & new)}")
            only_new = sorted(new - old)[:5]
            only_old = sorted(old - new)[:5]
            if only_new:
                print(f"    only in new: {only_new}")
            if only_old:
                print(f"    only in old: {only_old}")

    print()
    if identical:
        print("  => label spaces match. Reuse the existing query set, truth table and")
        print("     alignment reference unchanged; the two models are directly paired.")
    else:
        print("  => label spaces differ. The seen/novel stratification is not")
        print("     transferable: rebuild queries and the alignment reference against")
        print("     this model's own genus list before scoring.")


if __name__ == "__main__":
    main()
