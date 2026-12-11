#!/usr/bin/env python3
"""06_build_arms.py -- the redesigned perturbation arms, built from the full-ITS queries.
(Reviewer 1 point 4; Reviewer 3 p7 l32-37, p11 l53-57, p16 l22-29; Reviewer 4 points
6, 8-10 and minor 4-5)

Every input keeps the native layout [upstream][ITS2][3' LSU remnant] unless stated, where
'upstream' is everything 5' of the query's ITS2 (ITS1 and 5.8S). Arms:

  far      the upstream region swapped for that of a donor from ANOTHER PHYLUM whose
           upstream length matches the query's (within --len-tol bp), so ITS2 keeps its
           position. --n-donors donors per query.
  near     the same, with donors from the query's own ORDER but another family
           (falls back to the same class, recorded in the manifest).
  dishuf   the query's own upstream region shuffled keeping its dinucleotide counts.
  k4shuf   the query's own upstream region shuffled keeping its 4-mer counts. The
           convolutional model reads a 4-mer spectrum, so this should barely move it;
           an order-sensitive model can respond.
  gcpad    the upstream region replaced by random sequence of the same length and GC.
  trunc    5' truncation (t5_25..t5_100: that share of the upstream region removed) and
           3' truncation (t3_25..t3_100: that share of ITS2 removed, LSU remnant dropped),
           on a stratified subset (--trunc-n).
  mask     sliding 50 bp windows set to N along the full record, on a subset (--mask-n).
  amp      an amplicon-like ITS2: from the 3' end of a gITS7/fITS7 primer match in 5.8S
           to the end of the record (rest of 5.8S, ITS2, LSU remnant).

Writes arms_all.fasta, arms_manifest.tsv and lineage.tsv (query lineage for scoring).

  python 06_build_arms.py --full fullits_queries.fasta --its2 arm1_its2.fasta \
      --truth fullits_truth.tsv --classification ~/unite2024/unite2024ITS.classification \
      [--positions queries.positions.txt] --outdir revision_results/arms
"""
import argparse
import csv
import os
import random
import re
from collections import defaultdict

RANKS = ["phylum", "class", "order", "family", "genus"]
GITS7 = "GTGARTCATCGARTCTTTG"  # gITS7 (Ihrmark et al. 2012); covers fITS7
IUPAC = {"A": "A", "C": "C", "G": "G", "T": "T", "R": "AG", "Y": "CT", "N": "ACGT"}


def read_fasta(path):
    seqs, cur, buf = {}, None, []
    with open(path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(buf).upper()
                cur = line[1:].split()[0].split(";")[0].split("|")[0]
                buf = []
            elif line:
                buf.append(line)
    if cur is not None:
        seqs[cur] = "".join(buf).upper()
    return seqs


def clean_rank(x):
    x = (x or "").strip()
    return x[3:] if len(x) > 3 and x[1:3] == "__" else x


def load_lineage(path, wanted):
    lin = {}
    with open(path) as f:
        rd = csv.reader(f, delimiter="\t")
        hdr = [h.strip().lower() for h in next(rd)]
        col = {r: hdr.index(r) for r in RANKS if r in hdr}
        for row in rd:
            rid = row[0].strip().split("|")[0]
            if rid in wanted:
                lin[rid] = {r: clean_rank(row[c]) if c < len(row) else "" for r, c in col.items()}
    return lin


def read_positions(path):
    pos = {}
    if not path or not os.path.exists(path):
        return pos
    pat = re.compile(r"(ITS1|5\.8S|ITS2):\s*(\d+)-(\d+)")
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            sid = line.split()[0].split(";")[0].split("|")[0]
            rec = {m.group(1): (int(m.group(2)), int(m.group(3))) for m in pat.finditer(line)}
            if rec:
                pos[sid] = rec
    return pos


def klet_shuffle(seq, k, rng):
    """Uniform random sequence with the same k-mer counts (Euler path on the de Bruijn
    graph of (k-1)-mers with a random spanning arborescence, Kandel et al. 1996)."""
    m = k - 1
    if len(seq) <= k:
        return seq
    out_edges = defaultdict(list)
    for i in range(len(seq) - m):
        out_edges[seq[i:i + m]].append(seq[i + 1:i + 1 + m])
    start, end = seq[:m], seq[len(seq) - m:]
    in_tree = {end}
    last = {}
    for u in list(out_edges):
        v, nxt = u, {}
        while v not in in_tree:
            nxt[v] = rng.choice(out_edges[v])
            v = nxt[v]
        v = u
        while v not in in_tree:
            in_tree.add(v)
            last[v] = nxt[v]
            v = nxt[v]
    order = {}
    for u, outs in out_edges.items():
        outs = list(outs)
        if u in last:
            outs.remove(last[u])
            rng.shuffle(outs)
            outs.append(last[u])
        else:
            rng.shuffle(outs)
        order[u] = outs
    ptr = defaultdict(int)
    res, u = [start], start
    for _ in range(len(seq) - m):
        v = order[u][ptr[u]]
        ptr[u] += 1
        res.append(v[-1])
        u = v
    return "".join(res)


def primer_end(seq, primer=GITS7, max_mm=2):
    """3' end (exclusive) of the best primer match, or -1."""
    best, best_mm = -1, max_mm + 1
    L = len(primer)
    for i in range(0, len(seq) - L + 1):
        mm = 0
        for a, b in zip(seq[i:i + L], primer):
            if a not in IUPAC.get(b, b):
                mm += 1
                if mm >= best_mm:
                    break
        if mm < best_mm:
            best, best_mm = i + L, mm
            if mm == 0:
                break
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True, help="fullits_queries.fasta")
    ap.add_argument("--its2", required=True, help="arm1_its2.fasta (ITS2 under full-ITS ids)")
    ap.add_argument("--truth", required=True, help="fullits_truth.tsv")
    ap.add_argument("--classification", required=True)
    ap.add_argument("--positions", default=None, help="ITSx positions for --full (optional)")
    ap.add_argument("--outdir", default="arms")
    ap.add_argument("--n-donors", type=int, default=3)
    ap.add_argument("--len-tol", type=int, default=10)
    ap.add_argument("--trunc-n", type=int, default=2000)
    ap.add_argument("--mask-n", type=int, default=500)
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--step", type=int, default=25)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    os.makedirs(a.outdir, exist_ok=True)

    full, its2 = read_fasta(a.full), read_fasta(a.its2)
    truth = {r["qid"]: r for r in csv.DictReader(open(a.truth), delimiter="\t")}
    orig = {q: r["orig_id"] for q, r in truth.items()}
    lin_by_orig = load_lineage(a.classification, set(orig.values()))
    positions = read_positions(a.positions)

    parts, lin = {}, {}
    for q, s in full.items():
        t = its2.get(q)
        if not t:
            continue
        st = s.rfind(t)
        if st < 0:
            continue
        parts[q] = (s[:st], t, s[st + len(t):])
        L = lin_by_orig.get(orig.get(q), {})
        lin[q] = {r: L.get(r, "") for r in RANKS}
        lin[q]["family"] = lin[q]["family"] or truth[q]["family"]
        lin[q]["genus"] = lin[q]["genus"] or truth[q]["genus"]
    qids = sorted(parts)
    print(f"[load] {len(full)} full-ITS queries, ITS2 located in {len(qids)}")

    with open(os.path.join(a.outdir, "lineage.tsv"), "w") as o:
        o.write("qid\tstratum\t" + "\t".join(RANKS) + "\n")
        for q in qids:
            o.write(f"{q}\t{truth[q]['stratum']}\t" + "\t".join(lin[q][r] for r in RANKS) + "\n")

    fa = open(os.path.join(a.outdir, "arms_all.fasta"), "w")
    man = open(os.path.join(a.outdir, "arms_manifest.tsv"), "w")
    man.write("variant\tarm\tqid\tdonor_qid\tdonor_relation\tq_up_len\td_up_len\tits2_start\t"
              "input_len\tdetail\n")

    def emit(vid, arm, q, seq, its2_start, donor="", rel="", d_up="", detail=""):
        fa.write(f">{vid}\n{seq}\n")
        man.write(f"{vid}\t{arm}\t{q}\t{donor}\t{rel}\t{len(parts[q][0])}\t{d_up}\t"
                  f"{its2_start}\t{len(seq)}\t{detail}\n")

    # ---------------------------------------------------------------- donor swaps
    up_len = {q: len(parts[q][0]) for q in qids}

    def pick(q, ok):
        target = up_len[q]
        pool = [d for d in qids if d != q and ok(d) and abs(up_len[d] - target) <= a.len_tol]
        if len(pool) >= a.n_donors:
            return rng.sample(pool, a.n_donors)
        pool = sorted((d for d in qids if d != q and ok(d)), key=lambda d: abs(up_len[d] - target))
        return pool[:a.n_donors]

    n_far = n_near = 0
    near_rel = defaultdict(int)
    for q in qids:
        up, t, down = parts[q]
        far = pick(q, lambda d: lin[d]["phylum"] and lin[d]["phylum"] != lin[q]["phylum"])
        for k, d in enumerate(far, 1):
            emit(f"{q}__far__{k}", "far", q, parts[d][0] + t + down, len(parts[d][0]),
                 d, "other_phylum", up_len[d])
            n_far += 1
        same_order = lambda d: (lin[d]["order"] and lin[d]["order"] == lin[q]["order"]
                                and lin[d]["family"] != lin[q]["family"])
        rel = "same_order"
        near = pick(q, same_order) if lin[q]["order"] else []
        if not near:
            rel = "same_class"
            near = pick(q, lambda d: lin[d]["class"] and lin[d]["class"] == lin[q]["class"]
                        and lin[d]["order"] != lin[q]["order"]) if lin[q]["class"] else []
        for k, d in enumerate(near, 1):
            emit(f"{q}__near__{k}", "near", q, parts[d][0] + t + down, len(parts[d][0]),
                 d, rel, up_len[d])
            n_near += 1
        if near:
            near_rel[rel] += 1
    print(f"[swap] {n_far} far and {n_near} near grafts; near donors by relation: {dict(near_rel)}")

    # ---------------------------------------------------------------- composition controls
    for q in qids:
        up, t, down = parts[q]
        emit(f"{q}__dishuf__1", "dishuf", q, klet_shuffle(up, 2, rng) + t + down, len(up))
        emit(f"{q}__k4shuf__1", "k4shuf", q, klet_shuffle(up, 4, rng) + t + down, len(up))
        gc = (up.count("G") + up.count("C")) / max(1, len(up))
        rnd = "".join(rng.choices("ACGT", weights=[(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2],
                                  k=len(up)))
        emit(f"{q}__gcpad__1", "gcpad", q, rnd + t + down, len(up), detail=f"gc={gc:.3f}")

    # ---------------------------------------------------------------- stratified subsets
    def stratified(n):
        A = [q for q in qids if truth[q]["stratum"] == "A"]
        B = [q for q in qids if truth[q]["stratum"] == "B"]
        nA = round(n * len(A) / len(qids))
        return sorted(rng.sample(A, min(nA, len(A))) + rng.sample(B, min(n - nA, len(B))))

    for q in stratified(a.trunc_n):
        up, t, down = parts[q]
        for f in (25, 50, 75, 100):
            cut = round(len(up) * f / 100)
            emit(f"{q}__t5_{f}", "trunc", q, up[cut:] + t + down, len(up) - cut,
                 detail=f"5prime_{f}")
            keep = len(t) - round(len(t) * f / 100)
            emit(f"{q}__t3_{f}", "trunc", q, up + t[:keep], len(up) if keep else "",
                 detail=f"3prime_{f}")

    n_mask = 0
    for q in stratified(a.mask_n):
        up, t, down = parts[q]
        s = up + t + down
        p = positions.get(q, {})
        for st in range(0, len(s) - a.window + 1, a.step):
            mid = st + a.window / 2
            if p:
                region = "other"
                for r in ("ITS1", "5.8S", "ITS2"):
                    if r in p and p[r][0] - 1 <= mid < p[r][1]:
                        region = r
            else:
                region = "upstream" if mid < len(up) else ("ITS2" if mid < len(up) + len(t) else "LSU")
            emit(f"{q}__m{st}", "mask", q, s[:st] + "N" * a.window + s[st + a.window:], len(up),
                 detail=f"{st}-{st + a.window}|{region}|{mid / len(s):.3f}")
            n_mask += 1
    print(f"[subsets] truncation on {a.trunc_n} queries, {n_mask} masked windows on {a.mask_n}")

    # ---------------------------------------------------------------- amplicon-like ITS2
    n_amp = 0
    for q in qids:
        up, t, down = parts[q]
        s = up + t + down
        e = primer_end(up)
        if e > 0:
            emit(f"{q}__amp", "amp", q, s[e:], len(up) - e, detail=f"primer_end={e}")
            n_amp += 1
    print(f"[amplicon] gITS7 site found in {n_amp} of {len(qids)} upstream regions")
    fa.close()
    man.close()
    print(f"[out] {a.outdir}/arms_all.fasta, arms_manifest.tsv, lineage.tsv")


if __name__ == "__main__":
    main()
