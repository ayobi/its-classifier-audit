#!/usr/bin/env python3
"""
score_hitac.py -- score HiTaC predictions against the same truth tables used for
the other methods, with a label-integrity check.

  python score_hitac.py --fullits hitac_fullits.tsv --its2 hitac_its2.tsv \
      --fullits-truth fullits_truth.tsv --its2-truth pilot_truth.tsv \
      --genus-file ~/mycoai_taxa/genus.txt --family-file ~/mycoai_taxa/family.txt

HiTaC output is two columns: query id, then a comma-separated lineage of the form
d:Fungi,p:...,c:...,o:...,f:...,g:...

The integrity check exists because the final field of each line has been observed
truncated by one character. Any systematic mismatch between predicted labels and
the reference label lists shows up as a near-total absence of predicted genera from
genus.txt, which would make genus unscorable while leaving family unaffected. The
check is reported before any accuracy figure, so a broken parse cannot be mistaken
for a biological result.

Family recovery is the quantity of interest: HiTaC was trained on the same
label-space-mirrored reference the k-mer methods consult, so novel-genus queries
are novel to it by construction and the arm is directly comparable.

stdlib only.
"""
import argparse, csv, os, sys


def parse_lineage(s):
    out = {}
    for part in (s or "").strip().split(","):
        part = part.strip()
        if ":" in part:
            pre, name = part.split(":", 1)
            out[pre.strip()] = name.strip()
    return out


def load_hitac(path):
    d = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 2:
                continue
            d[cols[0].strip()] = parse_lineage(cols[1])
    return d


def load_truth(path):
    d = {}
    with open(path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            d[r["qid"]] = (r["orig_id"], r["genus"], r["family"], r["stratum"])
    return d


def load_set(path):
    s = set()
    with open(os.path.expanduser(path)) as f:
        for line in f:
            v = line.strip()
            if v:
                s.add(v)
    return s


def integrity(pred, genus_set, family_set, label):
    fams = {p.get("f", "") for p in pred.values()} - {""}
    gens = {p.get("g", "") for p in pred.values()} - {""}
    fam_ok = len(fams & family_set)
    gen_ok = len(gens & genus_set)
    print(f"  {label}: {len(fams)} distinct predicted families, "
          f"{fam_ok} present in family.txt ({100*fam_ok/max(1,len(fams)):.1f}%)")
    print(f"  {label}: {len(gens)} distinct predicted genera, "
          f"{gen_ok} present in genus.txt ({100*gen_ok/max(1,len(gens)):.1f}%)")
    bad_g = sorted(gens - genus_set)[:4]
    if bad_g:
        print(f"     examples not in genus.txt: {bad_g}")
    # truncation signature: label+1 character would match
    trunc = sum(1 for g in gens if g not in genus_set
                and any(x.startswith(g) and len(x) == len(g) + 1 for x in genus_set))
    if trunc:
        print(f"     [warn] {trunc} predicted genera become valid with one more "
              f"character appended: consistent with the final field being truncated. "
              f"Genus is not scorable; family is unaffected.")
    return fam_ok / max(1, len(fams)) > 0.9, trunc == 0


def score(pred, truth, label, genus_ok, out_path=None):
    rows = [(q, truth[q]) for q in truth if q in pred]
    if not rows:
        print(f"\n{label}: no overlapping query ids")
        return
    if out_path:
        with open(out_path, "w") as o:
            o.write("qid\tstratum\ttrue_family\thitac_family\tfam_ok\n")
            for q, tr in rows:
                pf = pred[q].get("f", "")
                o.write(f"{q}\t{tr[3]}\t{tr[2]}\t{pf}\t{int(pf == tr[2])}\n")
        print(f"  per-query table -> {out_path}")
    print(f"\n=== {label} (n={len(rows)}) ===")
    for st, name in (("A", "seen genus"), ("B", "novel genus")):
        sub = [(q, t) for q, t in rows if t[3] == st]
        if not sub:
            continue
        fam = sum(1 for q, t in sub if pred[q].get("f", "") == t[2]) / len(sub) * 100
        line = f"  {name:12s} n={len(sub):5d}  family {fam:5.1f}%"
        if genus_ok:
            gen = sum(1 for q, t in sub if pred[q].get("g", "") == t[1]) / len(sub) * 100
            line += f"   genus {gen:5.1f}%"
        else:
            line += "   genus not scorable (see integrity check)"
        print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fullits", required=True)
    ap.add_argument("--its2", required=True)
    ap.add_argument("--fullits-truth", default="fullits_truth.tsv")
    ap.add_argument("--its2-truth", default="pilot_truth.tsv")
    ap.add_argument("--genus-file", default="~/mycoai_taxa/genus.txt")
    ap.add_argument("--family-file", default="~/mycoai_taxa/family.txt")
    ap.add_argument("--out-fullits", default="hitac_fullits_perquery.tsv",
                    help="per-query table for McNemar testing")
    ap.add_argument("--out-its2", default="hitac_its2_perquery.tsv")
    a = ap.parse_args()

    genus_set = load_set(a.genus_file)
    family_set = load_set(a.family_file)
    pf, pi = load_hitac(a.fullits), load_hitac(a.its2)
    tf, ti = load_truth(a.fullits_truth), load_truth(a.its2_truth)
    print(f"[load] full ITS {len(pf)} predictions, ITS2 {len(pi)}; "
          f"truth {len(tf)} and {len(ti)}")

    print("\n=== label integrity ===")
    okf, gokf = integrity(pf, genus_set, family_set, "full ITS")
    oki, goki = integrity(pi, genus_set, family_set, "ITS2")
    if not (okf and oki):
        print("\n[error] predicted families largely absent from family.txt; the parse "
              "or the label namespace is wrong. Not reporting accuracy.")
        sys.exit(2)

    score(pf, tf, "full ITS", gokf, a.out_fullits)
    score(pi, ti, "ITS2", goki, a.out_its2)

    print("\n--- comparison ---")
    print("  Compare against the alignment and SINTAX figures for whichever reference")
    print("  HiTaC was trained on: 90.1%/66.1% at 16,352 sequences, or 92.3%/67.2%")
    print("  (alignment) and 92.0%/70.3% (SINTAX) at 55,924. ITS2 retention relative")
    print("  to full ITS is the quantity of interest, since the k-mer search methods")
    print("  retain about 96% and the MycoAI models 24-36%.")


if __name__ == "__main__":
    main()
