#!/usr/bin/env python3
"""12_matched_refs.py -- references holding the same records at both loci, without losing genera.
(Reviewer 1, point 3; Reviewer 3, points 3-4; Reviewer 4, point 1)

02_shared_refs.py intersects the two published 20-per-genus references. Because those were
selected separately from the full-ITS and the ITS2 files, they share only about 34,000
records and 2,706 of 3,319 genera. This script instead takes the published full-ITS
reference (align_ref_sintax.fasta: 20 per genus, lineage completed) and pairs every record
with its own ITS2 from the release's ITS2 file. Records without an ITS2 entry are dropped
from both loci, so the two references hold exactly the same records with the same labels.

Writes into --outdir:
  matched_fullits_sintax.fasta, matched_its2_sintax.fasta   SINTAX / HiTaC / alignment
  matched_fullits_mycoai.fasta, matched_its2_mycoai.fasta   MycoAI training format
  matched_split.tsv     fixed 90/10 train/validation split by record id
  matched_map.tsv       target id -> genus, family, order, class, phylum
  matched_report.txt    counts and what was lost

  python 12_matched_refs.py --full-sintax align_ref_sintax.fasta \
      --its2-fasta ~/unite2024/unite2024ITS2.fasta \
      --classification ~/unite2024/unite2024ITS.classification --outdir revision_results/matched
"""
import argparse
import os
import statistics
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "shared_refs", os.path.join(os.path.dirname(os.path.abspath(__file__)), "02_shared_refs.py"))
_sr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sr)


def read_release_its2(path, wanted):
    """id -> ITS2 sequence for the wanted ids, from the release's ITS2 FASTA."""
    seqs, cur, keep, buf = {}, None, False, []
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith(">"):
                if keep and buf and cur not in seqs:
                    seqs[cur] = "".join(buf).upper()
                cur = line[1:].strip().split()[0].split("|")[0]
                keep, buf = cur in wanted, []
            elif keep:
                buf.append(line.strip())
    if keep and buf and cur not in seqs:
        seqs[cur] = "".join(buf).upper()
    return seqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-sintax", required=True)
    ap.add_argument("--its2-fasta", required=True, help="the release's ITS2 FASTA")
    ap.add_argument("--classification", required=True, help="full-ITS classification (species)")
    ap.add_argument("--outdir", default="matched")
    ap.add_argument("--valid-frac", type=float, default=0.10)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    full = _sr.read_sintax(a.full_sintax)
    its2 = read_release_its2(a.its2_fasta, set(full))
    matched = [rid for rid in full if its2.get(rid)]
    lost = [rid for rid in full if not its2.get(rid)]
    species = _sr.load_species(a.classification, set(matched))
    gen = lambda ids: {full[r][1].get("g", "") for r in ids}
    fam = lambda ids: {full[r][1].get("f", "") for r in ids}

    p = lambda name: os.path.join(a.outdir, name)
    n_valid = 0
    with open(p("matched_fullits_sintax.fasta"), "w") as fs, open(p("matched_its2_sintax.fasta"), "w") as i2s, \
            open(p("matched_fullits_mycoai.fasta"), "w") as fm, open(p("matched_its2_mycoai.fasta"), "w") as i2m, \
            open(p("matched_split.tsv"), "w") as split, open(p("matched_map.tsv"), "w") as mp:
        split.write("id\tsplit\n")
        mp.write("target\tgenus\tfamily\torder\tclass\tphylum\n")
        for rid in matched:
            hdr, lin, seq_full = full[rid]
            seq_its2 = its2[rid]
            fs.write(f">{hdr}\n{seq_full}\n")
            i2s.write(f">{hdr}\n{seq_its2}\n")
            h = _sr.mycoai_header(rid, lin, species.get(rid, ""))
            fm.write(f"{h}\n{seq_full}\n")
            i2m.write(f"{h}\n{seq_its2}\n")
            is_valid = (zlib.crc32(rid.encode()) % 10000) < a.valid_frac * 10000
            n_valid += is_valid
            split.write(f"{rid}\t{'valid' if is_valid else 'train'}\n")
            mp.write(f"{rid}\t{lin.get('g', '')}\t{lin.get('f', '')}\t{lin.get('o', '')}\t"
                     f"{lin.get('c', '')}\t{lin.get('p', '')}\n")

    l2 = [len(its2[r]) for r in matched]
    lines = [
        f"published full-ITS reference: {len(full)} records, {len(gen(full))} genera, {len(fam(full))} families",
        f"matched records (an ITS2 entry exists): {len(matched)}, {len(gen(matched))} genera, "
        f"{len(fam(matched))} families",
        f"dropped (no ITS2 entry): {len(lost)} records; genera lost entirely: "
        f"{len(gen(lost) - gen(matched))}",
        f"ITS2 length in the matched reference: median {statistics.median(l2) if l2 else 'nan'} bp, "
        f"min {min(l2) if l2 else 'nan'}, max {max(l2) if l2 else 'nan'}",
        f"species labels found for {len(species)} of {len(matched)} records",
        f"train/validation split: {len(matched) - n_valid} / {n_valid}",
    ]
    with open(p("matched_report.txt"), "w") as rep:
        rep.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[out] {a.outdir}/")


if __name__ == "__main__":
    main()
