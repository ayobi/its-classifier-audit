#!/usr/bin/env python3
"""02_shared_refs.py -- references holding exactly the same records at both loci.
(Reviewer 1, point 3; Reviewer 4, minor 3; Reviewer 3, p6 l36-37)

The 20-per-genus references were built separately from the full-ITS and the ITS2
classification files, so they need not contain the same records. This keeps only the
records present in both SINTAX-format references, in the same order, and writes:

  shared_fullits_sintax.fasta, shared_its2_sintax.fasta   HiTaC / SINTAX format
  shared_fullits_mycoai.fasta, shared_its2_mycoai.fasta   MycoAI training format
  shared_split.tsv     fixed 90/10 train/validation split by record id
  shared_report.txt    counts, what differs between the two references, species
                       diversity within genera

  python 02_shared_refs.py --full-sintax align_ref_sintax.fasta \
      --its2-sintax align_ref_its2_sintax.fasta \
      --classification ~/unite2024/unite2024ITS.classification --outdir shared
"""
import argparse
import csv
import os
import statistics
import zlib
from collections import Counter, defaultdict

RANK_KEYS = ["d", "p", "c", "o", "f", "g"]


def read_sintax(path):
    """-> ordered dict id -> (header_after_gt, lineage dict, sequence)"""
    recs, cur, buf = {}, None, []

    def flush():
        if cur is None:
            return
        rid, header = cur
        lin = {}
        if ";tax=" in header:
            for part in header.split(";tax=", 1)[1].rstrip(";").split(","):
                if ":" in part:
                    k, v = part.split(":", 1)
                    lin[k.strip()] = v.strip()
        recs[rid] = (header, lin, "".join(buf).upper())

    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(">"):
                flush()
                header = line[1:].strip()
                cur = (header.split(";")[0].split()[0], header)
                buf = []
            elif line.strip():
                buf.append(line.strip())
    flush()
    return recs


def load_species(path, wanted):
    sp = {}
    with open(path) as f:
        rd = csv.reader(f, delimiter="\t")
        hdr = [h.strip().lower() for h in next(rd)]
        if "species" not in hdr:
            return sp
        sc = hdr.index("species")
        for row in rd:
            if len(row) <= sc:
                continue
            rid = row[0].strip().split("|")[0]
            if rid in wanted:
                v = row[sc].strip()
                if len(v) > 3 and v[1:3] == "__":
                    v = v[3:]
                sp[rid] = v.replace(" ", "_").replace(";", "_").replace("|", "_")
    return sp


def mycoai_header(rid, lin, species):
    return (f">{rid}|k__Fungi;p__{lin.get('p', '')};c__{lin.get('c', '')};"
            f"o__{lin.get('o', '')};f__{lin.get('f', '')};g__{lin.get('g', '')};"
            f"s__{species}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-sintax", required=True)
    ap.add_argument("--its2-sintax", required=True)
    ap.add_argument("--classification", required=True,
                    help="full-ITS UNITE classification file, used only for species")
    ap.add_argument("--outdir", default="shared")
    ap.add_argument("--valid-frac", type=float, default=0.10)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    full = read_sintax(a.full_sintax)
    its2 = read_sintax(a.its2_sintax)
    shared = [rid for rid in full if rid in its2]
    only_full = [rid for rid in full if rid not in its2]
    only_its2 = [rid for rid in its2 if rid not in full]
    species = load_species(a.classification, set(shared))

    def taxa(ids, recs, rank):
        return {recs[r][1].get(rank, "") for r in ids}

    lineage_mismatch = sum(1 for r in shared
                           if any(full[r][1].get(k) != its2[r][1].get(k) for k in RANK_KEYS))

    paths = {
        "full_sintax": os.path.join(a.outdir, "shared_fullits_sintax.fasta"),
        "its2_sintax": os.path.join(a.outdir, "shared_its2_sintax.fasta"),
        "full_mycoai": os.path.join(a.outdir, "shared_fullits_mycoai.fasta"),
        "its2_mycoai": os.path.join(a.outdir, "shared_its2_mycoai.fasta"),
    }
    with open(paths["full_sintax"], "w") as fs, open(paths["its2_sintax"], "w") as i2s, \
            open(paths["full_mycoai"], "w") as fm, open(paths["its2_mycoai"], "w") as i2m, \
            open(os.path.join(a.outdir, "shared_split.tsv"), "w") as split:
        split.write("id\tsplit\n")
        n_valid = 0
        for rid in shared:
            hdr_f, lin, seq_f = full[rid]
            hdr_i, _, seq_i = its2[rid]
            fs.write(f">{hdr_f}\n{seq_f}\n")
            i2s.write(f">{hdr_i}\n{seq_i}\n")
            h = mycoai_header(rid, lin, species.get(rid, ""))
            fm.write(f"{h}\n{seq_f}\n")
            i2m.write(f"{h}\n{seq_i}\n")
            is_valid = (zlib.crc32(rid.encode()) % 10000) < a.valid_frac * 10000
            n_valid += is_valid
            split.write(f"{rid}\t{'valid' if is_valid else 'train'}\n")

    # species diversity within genera of the shared reference (Reviewer 3, p6 l36-37)
    per_genus = defaultdict(set)
    per_genus_n = Counter()
    for rid in shared:
        g = full[rid][1].get("g", "")
        per_genus_n[g] += 1
        s = species.get(rid, "")
        if s and not s.lower().endswith("_sp") and "unidentified" not in s.lower():
            per_genus[g].add(s)
    n_sp = [len(per_genus[g]) for g in per_genus_n]
    capped = [g for g, n in per_genus_n.items() if n >= 20]
    n_sp_capped = [len(per_genus[g]) for g in capped]

    lines = [
        f"full-ITS reference:  {len(full)} records, {len(taxa(full, full, 'g'))} genera, "
        f"{len(taxa(full, full, 'f'))} families",
        f"ITS2 reference:      {len(its2)} records, {len(taxa(its2, its2, 'g'))} genera, "
        f"{len(taxa(its2, its2, 'f'))} families",
        f"shared records:      {len(shared)} records, {len(taxa(shared, full, 'g'))} genera, "
        f"{len(taxa(shared, full, 'f'))} families",
        f"only in full-ITS:    {len(only_full)} records "
        f"({len(taxa(only_full, full, 'g') - taxa(shared, full, 'g'))} genera lost entirely)",
        f"only in ITS2:        {len(only_its2)} records "
        f"({len(taxa(only_its2, its2, 'g') - taxa(shared, full, 'g'))} genera lost entirely)",
        f"shared records whose lineage differs between the two files: {lineage_mismatch}",
        f"species labels found for {len(species)} of {len(shared)} shared records",
        f"train/validation split: {len(shared) - n_valid} / {n_valid}",
        f"distinct named species per genus (shared reference): median {statistics.median(n_sp) if n_sp else 'nan'}, "
        f"mean {statistics.mean(n_sp) if n_sp else float('nan'):.2f}, genera with one species or none "
        f"{sum(1 for x in n_sp if x <= 1)} of {len(n_sp)}",
        f"genera at the 20-record cap: {len(capped)}; their distinct named species: median "
        f"{statistics.median(n_sp_capped) if n_sp_capped else 'nan'}, with one species or none "
        f"{sum(1 for x in n_sp_capped if x <= 1)}",
    ]
    with open(os.path.join(a.outdir, "shared_report.txt"), "w") as rep:
        rep.write("\n".join(lines) + "\n")
    with open(os.path.join(a.outdir, "only_in_one_reference.tsv"), "w") as o:
        o.write("id\tpresent_in\tfamily\tgenus\n")
        for rid in only_full:
            o.write(f"{rid}\tfull_only\t{full[rid][1].get('f', '')}\t{full[rid][1].get('g', '')}\n")
        for rid in only_its2:
            o.write(f"{rid}\tits2_only\t{its2[rid][1].get('f', '')}\t{its2[rid][1].get('g', '')}\n")
    print("\n".join(lines))
    print(f"[out] {a.outdir}/")


if __name__ == "__main__":
    main()
