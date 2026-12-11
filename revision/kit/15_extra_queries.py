#!/usr/bin/env python3
"""15_extra_queries.py -- two more query sets, built by the paper's own selection rule.
(Reviewer 4, points 4 and 14)

1. Unseen families (set "unseenfam"): one record per genus for every genus whose family is
   outside MycoAI's family label space (the paper's excluded stratum C), seed 42. No method
   can name the family, so these are scored at order and class rank.
2. Repeated draws (sets "draw<seed>"): the seen- and novel-genus strata drawn again, one record
   per genus, with other seeds. For each draw the 20-per-genus references are rebuilt at both
   loci excluding that draw's records, as for the paper's own draw.

Every record used is present in both the full-ITS and the ITS2 file, so each set is classified
at both loci on identical records. Writes into --outdir, per set:
  <set>/queries_full.fasta, <set>/queries_its2.fasta, <set>/truth.tsv
and for each draw <set>/ref_{full,its2}.fasta, ref_{full,its2}_map.tsv, ref_{full,its2}_sintax.fasta.
Also ref_lineage.tsv.gz: lineage of every record in the paper's two references (to score
unseen families at order rank).
"""
import argparse
import csv
import gzip
import os
import random
import subprocess
import sys
from collections import defaultdict

BAD = ("unidentified", "incertae", "metagenome", "environmental", "uncultured", "unclassified",
       "unknown", "_sp", "sp.", "_gen_", "_fam_", "_ord_", "group", "clade", "lineage")
RANKS = ("phylum", "class", "order", "family", "genus")


def clean(x):
    x = x.strip()
    if len(x) > 3 and x[1:3] == "__":
        x = x[3:]
    return x.strip()


def real(x):
    if not x:
        return False
    xl = x.lower()
    return not any(b in xl for b in BAD) and x[0].isalpha() and x[0].isupper()


def load_set(path):
    return {clean(l) for l in open(path) if clean(l)}


def fasta_ids(path):
    ids = set()
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith(">"):
                ids.add(line[1:].strip().split()[0].split("|")[0])
    return ids


def read_classification(path):
    with open(path, errors="replace") as f:
        rd = csv.reader(f, delimiter="\t")
        hdr = [h.strip().lower() for h in next(rd)]
        col = {r: hdr.index(r) for r in RANKS if r in hdr}
        for row in rd:
            if len(row) <= max(col.values()):
                continue
            yield row[0].strip().split("|")[0], {r: clean(row[col[r]]) if r in col else "" for r in RANKS}


def fetch(path, wanted):
    seqs, cur, keep, buf = {}, None, False, []
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith(">"):
                if keep and buf and cur not in seqs:
                    seqs[cur] = "".join(buf)
                cur = line[1:].strip().split()[0].split("|")[0]
                keep, buf = cur in wanted, []
            elif keep:
                buf.append(line.strip())
    if keep and buf and cur not in seqs:
        seqs[cur] = "".join(buf)
    return seqs


def one_per_genus(ids, lin, seed):
    rng = random.Random(seed)
    ids = sorted(ids)
    rng.shuffle(ids)
    seen, out = set(), []
    for i in ids:
        g = lin[i]["genus"]
        if g not in seen:
            seen.add(g)
            out.append(i)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classification", required=True)
    ap.add_argument("--classification-its2", required=True)
    ap.add_argument("--its-fasta", required=True)
    ap.add_argument("--its2-fasta", required=True)
    ap.add_argument("--genus-file", required=True)
    ap.add_argument("--family-file", required=True)
    ap.add_argument("--harness", required=True, help="folder with build_align_reference.py etc.")
    ap.add_argument("--paper-refs", nargs=2, required=True, help="align_ref.fasta align_ref_its2.fasta")
    ap.add_argument("--seeds", default="101,102,103,104,105")
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    genera, families = load_set(a.genus_file), load_set(a.family_file)
    gl, fl = {g.lower() for g in genera}, {f.lower() for f in families}
    print("[extra] reading record ids at both loci", flush=True)
    both = fasta_ids(a.its_fasta) & fasta_ids(a.its2_fasta)
    lin, strata = {}, defaultdict(list)
    for rid, l in read_classification(a.classification):
        if rid not in both or not real(l["genus"]) or not real(l["family"]):
            continue
        lin[rid] = l
        st = "A" if l["genus"].lower() in gl else ("B" if l["family"].lower() in fl else "C")
        strata[st].append(rid)
    print(f"[extra] records at both loci with real names: A {len(strata['A'])}, B {len(strata['B'])}, "
          f"C {len(strata['C'])}", flush=True)

    sets = {"unseenfam": [(rid, "C") for rid in one_per_genus(strata["C"], lin, 42)]}
    for s in a.seeds.split(","):
        s = int(s)
        sets[f"draw{s}"] = [(rid, st) for st in ("A", "B") for rid in one_per_genus(strata[st], lin, s)]
    wanted = {rid for v in sets.values() for rid, _ in v}
    print(f"[extra] fetching {len(wanted)} sequences at both loci", flush=True)
    full, its2 = fetch(a.its_fasta, wanted), fetch(a.its2_fasta, wanted)

    for name, recs in sets.items():
        d = os.path.join(a.outdir, name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "queries_full.fasta"), "w") as qf, \
                open(os.path.join(d, "queries_its2.fasta"), "w") as q2, \
                open(os.path.join(d, "truth.tsv"), "w") as t:
            t.write("qid\torig_id\tstratum\t" + "\t".join(RANKS) + "\n")
            n = 0
            for rid, st in recs:
                if not full.get(rid) or not its2.get(rid):
                    continue
                n += 1
                q = f"x{n:06d}"
                qf.write(f">{q}\n{full[rid]}\n")
                q2.write(f">{q}\n{its2[rid]}\n")
                t.write(f"{q}\t{rid}\t{st}\t" + "\t".join(lin[rid][r] for r in RANKS) + "\n")
        print(f"[extra] {name}: {n} records", flush=True)
        if not name.startswith("draw"):
            continue
        py = [sys.executable, "-I"]
        H = a.harness
        for locus, cls, fa in (("full", a.classification, a.its_fasta),
                               ("its2", a.classification_its2, a.its2_fasta)):
            ref, mp, sx = (os.path.join(d, f"ref_{locus}.fasta"), os.path.join(d, f"ref_{locus}_map.tsv"),
                           os.path.join(d, f"ref_{locus}_sintax.fasta"))
            if not os.path.exists(sx):
                subprocess.run(py + [os.path.join(H, "build_align_reference.py"), "--classification", cls,
                                     "--fasta", fa, "--genus-file", a.genus_file,
                                     "--exclude-ids", os.path.join(d, "truth.tsv"), "--max-per-genus", "20",
                                     "--out-fasta", ref, "--out-map", mp], check=True,
                               stdout=subprocess.DEVNULL)
                subprocess.run(py + [os.path.join(H, "build_sintax_reference.py"), "--classification", cls,
                                     "--fasta", ref, "--out", sx], check=True, stdout=subprocess.DEVNULL)
            print(f"[extra] {name}: {locus} references built", flush=True)

    # lineage of every record in the paper's references, for order-rank scoring
    ref_ids = fasta_ids(a.paper_refs[0]) | fasta_ids(a.paper_refs[1])
    with gzip.open(os.path.join(a.outdir, "ref_lineage.tsv.gz"), "wt") as o:
        o.write("target\t" + "\t".join(RANKS) + "\n")
        done = set()
        for path in (a.classification, a.classification_its2):
            for rid, l in read_classification(path):
                if rid in ref_ids and rid not in done:
                    done.add(rid)
                    o.write(rid + "\t" + "\t".join(l[r] for r in RANKS) + "\n")
    print(f"[out] {a.outdir}/", flush=True)


if __name__ == "__main__":
    main()
