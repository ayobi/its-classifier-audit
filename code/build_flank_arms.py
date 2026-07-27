#!/usr/bin/env python3
"""
build_flank_arms.py -- construct the four-arm flank ablation that tests why the
classifiers fail on ITS2.

  python build_flank_arms.py \
      --classification ~/unite2024/unite2024ITS.classification \
      --fullits-truth fullits_truth.tsv --fullits-fasta fullits_queries.fasta \
      --its2-truth pilot_truth.tsv --its2-fasta pilot_queries.fasta \
      --target-length 558

Arms, all over the identical records and all sharing the qid namespace of
--fullits-truth so that one truth table scores every arm:

  arm1_its2.fasta      ITS2 alone (the existing ITS2 arm, re-emitted under
                       full-ITS qids so all four arms are directly comparable)
  arm2_padded.fasta    ITS2 extended to the training mean length with random
                       sequence: adds length, adds no information
  arm3_native.fasta    ITS2 with its own flanks, i.e. the existing full-ITS arm
  arm4_hetero.fasta    ITS2 grafted onto the flanks of a donor record from a
                       different phylum: adds flanking context, but the wrong
                       taxon's

Reading the outcome:
  arm4 close to arm3  -> the models key on the presence of conserved-looking
                         context rather than its taxonomic content
  arm4 close to arm1  -> the models are using taxonomic signal in ITS1 and 5.8S
  arm2 close to arm3  -> the effect is a length or padding artefact and should be
                         reported as such

Flanks are recovered by locating each record's ITS2 inside its own full ITS, so no
external annotation is needed. Records where that fails are reported and excluded
from arms 2 and 4.

stdlib only.
"""
import argparse, csv, random, sys

RANKS_NEEDED = ["phylum"]


def read_fasta(path):
    seqs, cur, buf = {}, None, []
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                if cur:
                    seqs[cur] = "".join(buf)
                cur, buf = line[1:].strip().split()[0], []
            else:
                buf.append(line.strip())
        if cur:
            seqs[cur] = "".join(buf)
    return seqs


POS_KEYS = ("SSU", "ITS1", "5.8S", "ITS2", "LSU")


def read_positions(path):
    """Parse the ITSx-style positions table.

    Expected per line: an id, then whitespace/tab separated fields of the form
    'ITS1: 101-300' or 'ITS1: Not found'. ITSxRust is assumed to emit the same
    layout; if it does not, this parser reports how many records it could read so
    the mismatch is visible immediately rather than silently.
    Coordinates are treated as 1-based inclusive.
    """
    out = {}
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t") if "\t" in line else line.split("  ")
            sid = parts[0].strip().split()[0] if parts[0].strip() else None
            if not sid:
                continue
            rec = {}
            for field in parts[1:]:
                field = field.strip()
                for k in POS_KEYS:
                    if field.upper().startswith(k.upper() + ":"):
                        val = field.split(":", 1)[1].strip()
                        if "-" in val:
                            try:
                                s, e = val.split("-")[:2]
                                rec[k] = (int(s) - 1, int(e))
                            except ValueError:
                                pass
            if rec:
                out[sid] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classification", required=True)
    ap.add_argument("--fullits-truth", default="fullits_truth.tsv")
    ap.add_argument("--fullits-fasta", default="fullits_queries.fasta")
    ap.add_argument("--its2-truth", default="pilot_truth.tsv")
    ap.add_argument("--its2-fasta", default="pilot_queries.fasta")
    ap.add_argument("--target-length", type=int, default=558,
                    help="training-corpus mean length for the padding arm")
    ap.add_argument("--pad", choices=["random", "N"], default="random",
                    help="random avoids ambiguity-code handling differences")
    ap.add_argument("--positions", default=None,
                    help="ITSx/ITSxRust .positions.txt for --fullits-fasta. When "
                         "given, ITS1/5.8S/ITS2 boundaries are read from it instead "
                         "of locating ITS2 by substring search, and two extra arms "
                         "are emitted that add 5.8S or ITS1 alone.")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    # qid namespaces differ between the two runs; join on orig_id
    full_by_qid, orig_of_full = {}, {}
    with open(a.fullits_truth) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            full_by_qid[r["qid"]] = r
            orig_of_full[r["qid"]] = r["orig_id"]
    its2_qid_of_orig = {}
    with open(a.its2_truth) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            its2_qid_of_orig[r["orig_id"]] = r["qid"]

    full_seq = read_fasta(a.fullits_fasta)
    its2_seq_by_qid = read_fasta(a.its2_fasta)
    sys.stderr.write(f"[load] {len(full_by_qid)} full-ITS records, "
                     f"{len(its2_seq_by_qid)} ITS2 records\n")

    # phylum, for choosing a donor from a different phylum
    want = set(orig_of_full.values())
    phylum = {}
    with open(a.classification) as f:
        rd = csv.reader(f, delimiter="\t")
        hdr = [h.strip().lower() for h in next(rd)]
        try:
            pc = hdr.index("phylum")
        except ValueError:
            sys.exit(f"[error] classification header lacks 'phylum': {hdr}")
        for row in rd:
            if len(row) <= pc:
                continue
            sid = row[0].strip().split("|")[0]
            if sid in want:
                phylum[sid] = row[pc].strip()
    sys.stderr.write(f"[load] phylum for {len(phylum)} records\n")

    pos = {}
    if a.positions:
        pos = read_positions(a.positions)
        print(f"[pos] parsed coordinates for {len(pos)} records from "
              f"{a.positions}")
        have_its2 = sum(1 for v in pos.values() if "ITS2" in v)
        have_58s = sum(1 for v in pos.values() if "5.8S" in v)
        have_its1 = sum(1 for v in pos.values() if "ITS1" in v)
        print(f"[pos] ITS2 called for {have_its2}, 5.8S for {have_58s}, "
              f"ITS1 for {have_its1}")
        if len(pos) < 0.5 * len(full_by_qid):
            print("[warn] coordinates parsed for under half the records. If "
                  "ITSxRust uses a different layout, paste head -2 of the file "
                  "and the parser can be adjusted; falling back to substring "
                  "search for the remainder.")

    # pair each full-ITS qid with its ITS2 sequence, and recover flanks
    paired, no_its2, no_locate, from_pos, disagree = {}, 0, 0, 0, 0
    for qid, orig in orig_of_full.items():
        iq = its2_qid_of_orig.get(orig)
        if iq is None or iq not in its2_seq_by_qid or qid not in full_seq:
            no_its2 += 1
            continue
        its2, full = its2_seq_by_qid[iq].upper(), full_seq[qid].upper()

        if qid in pos and "ITS2" in pos[qid]:
            s, e = pos[qid]["ITS2"]
            if 0 <= s < e <= len(full):
                sub = dict(its2=its2, full=full, f5=full[:s], f3=full[e:])
                # record whether the annotation agrees with the release's ITS2
                if full[s:e] != its2:
                    disagree += 1
                for k, key in (("5.8S", "s58"), ("ITS1", "its1")):
                    if k in pos[qid]:
                        ks, ke = pos[qid][k]
                        if 0 <= ks < ke <= len(full):
                            sub[key] = full[ks:ke]
                sub["its2_annot"] = full[s:e]
                paired[qid] = sub
                from_pos += 1
                continue

        pos_i = full.find(its2)
        if pos_i < 0 and len(its2) >= 30:        # tolerate trimmed ends
            pos_i = full.find(its2[:30])
            end = pos_i + len(its2) if pos_i >= 0 else -1
        else:
            end = pos_i + len(its2) if pos_i >= 0 else -1
        if pos_i < 0 or end < 0 or end > len(full):
            no_locate += 1
            paired[qid] = dict(its2=its2, full=full, f5=None, f3=None)
            continue
        paired[qid] = dict(its2=its2, full=full, f5=full[:pos_i], f3=full[end:])

    if a.positions:
        print(f"[pos] boundaries taken from annotation for {from_pos} records")
        if disagree:
            print(f"[pos] annotation disagrees with the release ITS2 sequence for "
                  f"{disagree} records ({100*disagree/max(1,from_pos):.1f}%). "
                  f"A low rate is expected from version differences; a high rate "
                  f"means the two definitions of the ITS2 window differ and the "
                  f"arms are not comparable with the published ITS2 numbers.")

    locatable = [q for q, d in paired.items() if d["f5"] is not None]
    print(f"[pair] {len(paired)} records paired ({no_its2} unpaired)")
    print(f"[flank] ITS2 located inside its own full ITS for {len(locatable)} "
          f"of {len(paired)} ({100*len(locatable)/max(1,len(paired)):.1f}%); "
          f"{no_locate} not locatable")
    if locatable:
        f5 = [len(paired[q]["f5"]) for q in locatable]
        f3 = [len(paired[q]["f3"]) for q in locatable]
        f5.sort(); f3.sort()
        print(f"[flank] median 5' flank {f5[len(f5)//2]} bp, "
              f"median 3' flank {f3[len(f3)//2]} bp")

    # donors: for each query, a record from a different phylum with usable flanks
    by_phylum = {}
    for q in locatable:
        by_phylum.setdefault(phylum.get(orig_of_full[q], "?"), []).append(q)
    phyla = [p for p in by_phylum if p and p != "?"]
    print(f"[donor] {len(phyla)} phyla available as donors")

    def pick_donor(q):
        own = phylum.get(orig_of_full[q], "?")
        others = [p for p in phyla if p != own]
        if not others:
            return None
        for _ in range(10):
            cand = by_phylum[rng.choice(others)]
            if cand:
                return rng.choice(cand)
        return None

    pad_alphabet = "ACGT"
    counts = {}

    def emit(name, builder):
        n, skipped = 0, 0
        with open(name, "w") as out:
            for qid in sorted(paired):
                s = builder(qid)
                if not s:
                    skipped += 1
                    continue
                out.write(f">{qid}\n{s}\n")
                n += 1
        counts[name] = n
        print(f"[out] {name}: {n} sequences ({skipped} skipped)")

    emit("arm1_its2.fasta", lambda q: paired[q]["its2"])
    emit("arm3_native.fasta", lambda q: paired[q]["full"])

    def pad(q):
        s = paired[q]["its2"]
        need = a.target_length - len(s)
        if need <= 0:
            return s
        filler = ("N" * need if a.pad == "N"
                  else "".join(rng.choice(pad_alphabet) for _ in range(need)))
        # ITS2 sits towards the 3' end of the ITS region, so pad on the 5' side
        return filler + s
    emit("arm2_padded.fasta", pad)

    if a.positions:
        n58 = sum(1 for d in paired.values() if d.get("s58"))
        n1 = sum(1 for d in paired.values() if d.get("its1"))
        if n58:
            emit("arm5_58s.fasta",
                 lambda q: (paired[q]["s58"] + paired[q]["its2"]
                            if paired[q].get("s58") else None))
        if n1:
            emit("arm6_its1.fasta",
                 lambda q: (paired[q]["its1"] + paired[q]["its2"]
                            if paired[q].get("its1") else None))
        print(f"[arms] 5.8S available for {n58} records, ITS1 for {n1}")

    donor_log = {}

    def hetero(q):
        if paired[q]["f5"] is None:
            return None
        d = pick_donor(q)
        if d is None:
            return None
        donor_log[q] = d
        return paired[d]["f5"] + paired[q]["its2"] + paired[d]["f3"]
    emit("arm4_hetero.fasta", hetero)

    with open("arm4_donors.tsv", "w") as f:
        f.write("qid\tdonor_qid\tquery_orig\tdonor_orig\t"
                "query_phylum\tdonor_phylum\n")
        for q, d in sorted(donor_log.items()):
            f.write(f"{q}\t{d}\t{orig_of_full[q]}\t{orig_of_full[d]}\t"
                    f"{phylum.get(orig_of_full[q],'?')}\t"
                    f"{phylum.get(orig_of_full[d],'?')}\n")
    same = sum(1 for q, d in donor_log.items()
               if phylum.get(orig_of_full[q]) == phylum.get(orig_of_full[d]))
    print(f"[out] arm4_donors.tsv: {len(donor_log)} donor assignments "
          f"({same} share the query's phylum, which should be 0)")

    print("\nnext, for each arm (the transformer takes about 5 minutes per arm):")
    print("  for A in arm1_its2 arm2_padded arm3_native arm4_hetero; do")
    print("    mycoai-classify $A.fasta --model ~/models/MycoAI-CNN.pt \\")
    print("      --confidence --out ${A}_cnn.csv")
    print("    python diagnose_pilot.py --classification "
          "~/unite2024/unite2024ITS.classification \\")
    print(f"      --truth {a.fullits_truth} --classified ${{A}}_cnn.csv "
          "--fasta $A.fasta")
    print("  done")
    print("\nArms 1 and 3 reproduce the ITS2 and full-ITS numbers already reported "
          "and serve as the internal check that the re-emission is faithful.")


if __name__ == "__main__":
    main()
