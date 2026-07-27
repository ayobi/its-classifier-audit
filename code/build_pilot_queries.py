#!/usr/bin/env python3
"""
build_pilot_queries.py
Build a MycoAI leakage-audit pilot query set from a UNITE reference, stratified by
whether each sequence's genus is in MycoAI's training label space (genus.txt).

Strata:
  A  genus IN  MycoAI genus list                        -> "seen genus" (best case)
  B  genus NOT in genus list, family IN family list      -> "novel genus, KNOWN family"  <-- the test
  C  genus NOT in genus list, family NOT in family list  -> "novel genus + family" (unplaceable)

Stage 1 (diagnosis): pass only --classification. Prints stratum sizes so you can see
whether B (the smoking-gun stratum) is well powered before downloading the big FASTA.
Stage 2 (emit): also pass --fasta. Writes pilot_queries.fasta (clean q-headers) and
pilot_truth.tsv for scoring.

Stdlib only. Column detection is automatic (columns are matched against your genus/
family lists), so it is robust to the exact classification-file layout.
"""
import argparse, csv, gzip, io, random, sys
from collections import Counter


def open_maybe_gz(path):
    if path.endswith(".gz"):
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def clean_taxon(x):
    x = x.strip()
    if len(x) > 3 and x[1:3] == "__":  # strip rank prefix k__/p__/c__/o__/f__/g__/s__
        x = x[3:]
    return x.strip()


_BAD = ("unidentified", "incertae", "metagenome", "environmental", "uncultured",
        "unclassified", "unknown", "_sp", "sp.", "_gen_", "_fam_", "_ord_",
        "group", "clade", "lineage")


def is_real_name(x):
    if not x:
        return False
    xl = x.lower()
    if any(b in xl for b in _BAD):
        return False
    return x[0].isalpha() and x[0].isupper()


def load_set(path):
    s = set()
    with open(path) as f:
        for line in f:
            v = clean_taxon(line)
            if v:
                s.add(v)
    return s


def split_fields(line):
    line = line.rstrip("\n")
    return line.split("\t") if "\t" in line else line.split()


def detect_columns(rows, genus_set, family_set):
    """Return (id_col, genus_col, family_col, genus_score, family_score)."""
    ncol = max(len(r) for r in rows)
    gl = {g.lower() for g in genus_set}
    fl = {f.lower() for f in family_set}
    best_g = (-1.0, None)
    best_f = (-1.0, None)
    for c in range(ncol):
        vals = [clean_taxon(r[c]) for r in rows if len(r) > c and r[c].strip()]
        if not vals:
            continue
        gov = sum(1 for v in vals if v.lower() in gl) / len(vals)
        fov = sum(1 for v in vals if v.lower() in fl or v.lower().endswith("aceae")) / len(vals)
        if gov > best_g[0]:
            best_g = (gov, c)
        if fov > best_f[0]:
            best_f = (fov, c)
    return 0, best_g[1], best_f[1], best_g[0], best_f[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classification", required=True)
    ap.add_argument("--genus-file", required=True)
    ap.add_argument("--family-file", required=True)
    ap.add_argument("--fasta", default=None, help="UNITE fasta; if given, emit sequences")
    ap.add_argument("--out-fasta", default="pilot_queries.fasta")
    ap.add_argument("--out-truth", default="pilot_truth.tsv")
    ap.add_argument("--n-per-stratum", type=int, default=1500)
    ap.add_argument("--max-per-genus", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--restrict-ids", default=None,
                    help="TSV with an orig_id column (e.g. a previous run's "
                         "pilot_truth.tsv): consider only these record IDs, so "
                         "two runs over different regions of the SAME records "
                         "can be compared pairwise")
    args = ap.parse_args()

    restrict = None
    if args.restrict_ids:
        restrict = set()
        with open(args.restrict_ids) as f:
            rd = csv.DictReader(f, delimiter="\t")
            if "orig_id" not in (rd.fieldnames or []):
                sys.exit("[error] --restrict-ids file has no orig_id column")
            for row in rd:
                v = (row["orig_id"] or "").strip()
                if v:
                    restrict.add(v)
        sys.stderr.write(f"[restrict] limiting to {len(restrict)} record IDs "
                         f"from {args.restrict_ids}\n")

    genus_set = load_set(args.genus_file)
    family_set = load_set(args.family_file)
    gl = {g.lower() for g in genus_set}
    fl = {f.lower() for f in family_set}
    sys.stderr.write(f"[load] genus list: {len(genus_set)} | family list: {len(family_set)}\n")

    # --- detect columns from a sample ---
    sample = []
    with open_maybe_gz(args.classification) as f:
        for line in f:
            if line.strip():
                sample.append(split_fields(line))
            if len(sample) >= 300:
                break
    id_col, g_col, f_col, gscore, fscore = detect_columns(sample, genus_set, family_set)
    if g_col is None or f_col is None or gscore == 0:
        sys.stderr.write("[detect] could not auto-detect columns; paste `head -3` of the "
                         ".classification file and I'll hardcode indices.\n")
        sys.exit(2)
    ex = lambda c: [clean_taxon(r[c]) for r in sample if len(r) > c and r[c].strip()][:3]
    sys.stderr.write(f"[detect] id_col={id_col} e.g.{[r[id_col] for r in sample if len(r)>id_col][:3]} | "
                     f"genus_col={g_col} (match {gscore:.2f}) e.g.{ex(g_col)} | "
                     f"family_col={f_col} (match {fscore:.2f}) e.g.{ex(f_col)}\n")

    # --- stream classification, assign strata ---
    per_stratum = {"A": [], "B": [], "C": []}
    genus_of, family_of = {}, {}
    genera_seen = {"A": set(), "B": set(), "C": set()}
    skipped = 0
    with open_maybe_gz(args.classification) as f:
        for line in f:
            if not line.strip():
                continue
            r = split_fields(line)
            if len(r) <= max(id_col, g_col, f_col):
                continue
            sid = r[id_col].strip().split("|")[0]
            if restrict is not None and sid not in restrict:
                continue
            g, fam = clean_taxon(r[g_col]), clean_taxon(r[f_col])
            if g.lower() in ("genus", "g") or fam.lower() in ("family", "f"):
                continue  # header row
            if not is_real_name(g) or not is_real_name(fam):
                skipped += 1
                continue
            st = "A" if g.lower() in gl else ("B" if fam.lower() in fl else "C")
            per_stratum[st].append(sid)
            genus_of[sid] = g
            family_of[sid] = fam
            genera_seen[st].add(g)

    print("\n=== stratum sizes (from classification; sequences / distinct genera) ===")
    for st, desc in [("A", "seen genus (genus in MycoAI training)"),
                     ("B", "NOVEL genus, known family   <-- the test"),
                     ("C", "novel genus + novel family (unplaceable)")]:
        print(f"  {st}: {len(per_stratum[st]):>8d} seqs  {len(genera_seen[st]):>6d} genera   {desc}")
    print(f"  (skipped {skipped} rows lacking a real genus/family)")
    b_g = len(genera_seen["B"])
    print(f"\n  power read: B has {b_g} novel genera. " +
          ("healthy -> stratified figure is viable."
           if b_g >= 100 else
           "thin -> lean on the a-fortiori line; stratified figure underpowered."))

    if not args.fasta:
        print("\n[stage 1 only] no --fasta given; if B looks usable, download "
              "unite2024ITS2.fasta and re-run with --fasta to emit sequences.")
        return

    # --- sample IDs per stratum, capping per-genus for diversity ---
    rng = random.Random(args.seed)
    chosen = {}
    for st in ("A", "B"):
        ids = per_stratum[st][:]
        rng.shuffle(ids)
        by_genus, picked = Counter(), []
        for sid in ids:
            if by_genus[genus_of[sid]] >= args.max_per_genus:
                continue
            by_genus[genus_of[sid]] += 1
            picked.append(sid)
            if len(picked) >= args.n_per_stratum:
                break
        for sid in picked:
            chosen[sid] = st
    sys.stderr.write(f"[sample] A={sum(v=='A' for v in chosen.values())} "
                     f"B={sum(v=='B' for v in chosen.values())} "
                     f"(<= {args.max_per_genus}/genus, seed {args.seed})\n")

    # --- pull sequences for chosen ids; write clean-headered fasta + truth ---
    want = set(chosen)
    written = [0]
    with open_maybe_gz(args.fasta) as fin, \
            open(args.out_fasta, "w") as fout, open(args.out_truth, "w") as tout:
        tout.write("qid\torig_id\tgenus\tfamily\tstratum\n")
        state = {"id": None, "keep": False, "seq": []}

        def flush():
            cid = state["id"]
            if state["keep"] and cid in want and state["seq"]:
                written[0] += 1
                qid = f"q{written[0]:06d}"
                fout.write(f">{qid}\n{''.join(state['seq'])}\n")
                tout.write(f"{qid}\t{cid}\t{genus_of[cid]}\t{family_of[cid]}\t{chosen[cid]}\n")

        for line in fin:
            if line.startswith(">"):
                flush()
                state["id"] = line[1:].strip().split()[0].split("|")[0]
                state["keep"] = state["id"] in want
                state["seq"] = []
            elif state["keep"]:
                state["seq"].append(line.strip())
        flush()

    print(f"\n[emit] wrote {written[0]} sequences -> {args.out_fasta}")
    print(f"[emit] truth table              -> {args.out_truth}")
    miss = len(want) - written[0]
    if miss:
        sys.stderr.write(f"[warn] {miss} chosen IDs had no matching FASTA record "
                         "(ID mismatch between .classification and .fasta) -- tell me if large.\n")


if __name__ == "__main__":
    main()
