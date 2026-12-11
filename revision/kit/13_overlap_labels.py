#!/usr/bin/env python3
"""13_overlap_labels.py -- what label did MycoAI's training data give each query's sequence?
(Reviewer 1, point 2; Reviewer 2, point 1; Reviewer 4, points 3-4)

05_overlap_audit.sh keeps every training hit at >= 75% identity (hits_<locus>_all.tsv, up to
8 per chunk). For each query this takes all hits tied with its best identity and reports the
family and genus those training records carry: the majority label, how much of the tie it
covers, and how many carry no label ('?'). It also tabulates, over every training record, the
family each genus is filed under, so taxonomic changes between UNITE releases can be traced
genus by genus.

Writes into the overlap folder:
  overlap_labels_full.tsv, overlap_labels_its2.tsv
  train_genus_family.tsv   genus, family, records

  python 13_overlap_labels.py --overlap-dir revision_results/overlap
"""
import argparse
import os
import re
from collections import Counter, defaultdict

F = re.compile(r"f__([^;|]*)")
G = re.compile(r"g__([^;|]*)")


def labels(header):
    f, g = F.search(header), G.search(header)
    clean = lambda m: (m.group(1).strip() if m else "") or "?"
    return clean(f), clean(g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overlap-dir", required=True)
    ap.add_argument("--tie", type=float, default=0.05, help="identity within this of the best counts as tied")
    a = ap.parse_args()
    D = a.overlap_dir

    for locus in ("full", "its2"):
        src = os.path.join(D, f"hits_{locus}_all.tsv")
        if not os.path.exists(src):
            print(f"[labels] no {src}; skipped")
            continue
        hits = defaultdict(list)
        with open(src) as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) >= 3:
                    hits[p[0]].append((float(p[2]), p[1]))
        out = os.path.join(D, f"overlap_labels_{locus}.tsv")
        with open(out, "w") as o:
            o.write("qid\tbest_id\tn_tied\tfamily\tfamily_share\tfamilies_named\tgenus\tgenus_share\t"
                    "family_unknown_share\n")
            for q, hs in sorted(hits.items()):
                best = max(i for i, _ in hs)
                tied = [h for i, h in hs if i >= best - a.tie]
                labs = [labels(h) for h in tied]
                fams = Counter(f for f, _ in labs if f != "?")
                gens = Counter(g for _, g in labs if g != "?")
                unk = sum(1 for f, _ in labs if f == "?") / len(labs)
                f1, fn = fams.most_common(1)[0] if fams else ("?", 0)
                g1, gn = gens.most_common(1)[0] if gens else ("?", 0)
                named = sum(fams.values())
                o.write(f"{q}\t{best:.1f}\t{len(tied)}\t{f1}\t{fn / named if named else 0:.3f}\t"
                        f"{len(fams)}\t{g1}\t{gn / max(1, sum(gens.values())):.3f}\t{unk:.3f}\n")
        print(f"[labels] {out}: {len(hits)} queries")

    train = os.path.join(D, "train_all.fasta")
    if os.path.exists(train):
        gf = Counter()
        with open(train, errors="replace") as f:
            for line in f:
                if line.startswith(">"):
                    fam, gen = labels(line)
                    gf[(gen, fam)] += 1
        out = os.path.join(D, "train_genus_family.tsv")
        with open(out, "w") as o:
            o.write("genus\tfamily\trecords\n")
            for (gen, fam), n in sorted(gf.items()):
                o.write(f"{gen}\t{fam}\t{n}\n")
        print(f"[labels] {out}: {len(gf)} genus-family pairs")
    else:
        print(f"[labels] no {train}; genus-family table skipped")


if __name__ == "__main__":
    main()
