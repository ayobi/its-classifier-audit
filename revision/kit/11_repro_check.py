#!/usr/bin/env python3
"""11_repro_check.py -- do the inputs and tools on this machine reproduce the paper?

Compares this machine's runs against the published per-query results (shipped in
ref_data/): best-hit alignment (target family and identity), SINTAX (family call) and
HiTaC refitted on the paper's own references (family call), at both loci. Alignment
should agree for essentially every query; SINTAX draws random bootstrap subsamples, so a
few calls near a boundary can change; HiTaC agreement also reflects its version.

  python 11_repro_check.py --out-dir revision_results --ref-data ref_data
"""
import argparse
import csv
import re
from pathlib import Path


def fam(tax):
    m = re.search(r"f:([^,(\t]+)", tax or "")
    return m.group(1) if m else ""


def load_expected(path, col):
    with open(path) as f:
        return {r["qid"]: r for r in csv.DictReader(f, delimiter="\t")}


def load_map(path):
    with open(path) as f:
        return {r["target"]: r for r in csv.DictReader(f, delimiter="\t")}


def load_hits(path):
    out = {}
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3 and p[0] not in out:
                out[p[0]] = (p[1].split(";")[0], float(p[2]))
    return out


def load_tax(path):
    out = {}
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2:
                out[p[0]] = fam(p[1])
    return out


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ref-data", required=True)
    a = ap.parse_args()
    O, D = Path(a.out_dir), Path(a.ref_data)
    lines = ["Reproduction check against the published per-query results", ""]

    for locus, hits, mp, exp in (
            ("full ITS", "hits/fullq__fullref.hits", "hits/map_fullref.tsv", "expected_identity_fullits.tsv"),
            ("ITS2", "hits/its2q__its2ref.hits", "hits/map_its2ref.tsv", "expected_identity_its2.tsv")):
        if not (O / hits).exists():
            lines.append(f"alignment, {locus}: no {hits}")
            continue
        h, m, e = load_hits(O / hits), load_map(O / mp), load_expected(D / exp, "identity")
        n = len(e)
        same_id = same_fam = 0
        for q, r in e.items():
            want_id = float(r["identity"] or 0)
            if q in h:
                tgt, ident = h[q]
                got_fam = m.get(tgt, {}).get("family", "")
            else:
                ident, got_fam = 0.0, ""
            same_id += abs(ident - want_id) < 0.051
            same_fam += got_fam == (r["align_family"] or "")
        lines.append(f"alignment, {locus}: identity reproduced for {same_id}/{n} ({pct(same_id, n)}), "
                     f"hit family for {same_fam}/{n} ({pct(same_fam, n)})")

    for locus, tsv, exp in (("full ITS", "sintax/fullq__fullref.tsv", "expected_sintax_fullits.tsv"),
                            ("ITS2", "sintax/its2q__its2ref.tsv", "expected_sintax_its2.tsv")):
        if not (O / tsv).exists():
            lines.append(f"SINTAX, {locus}: no {tsv}")
            continue
        got, e = load_tax(O / tsv), load_expected(D / exp, "family")
        same = sum(1 for q, r in e.items() if got.get(q, "") == r["family"])
        lines.append(f"SINTAX, {locus}: family call reproduced for {same}/{len(e)} ({pct(same, len(e))})")

    for fit, qset, tsv, exp in (
            ("full-ITS fit", "full-ITS queries", "hitac/align_ref_sintax__fullits_queries.tsv", "expected_hitac_fullfit_fullits.tsv"),
            ("full-ITS fit", "ITS2 queries", "hitac/align_ref_sintax__pilot_queries.tsv", "expected_hitac_fullfit_its2.tsv"),
            ("ITS2 fit", "full-ITS queries", "hitac/align_ref_its2_sintax__fullits_queries.tsv", "expected_hitac_its2fit_fullits.tsv"),
            ("ITS2 fit", "ITS2 queries", "hitac/align_ref_its2_sintax__pilot_queries.tsv", "expected_hitac_its2fit_its2.tsv")):
        if not (O / tsv).exists():
            lines.append(f"HiTaC, {fit}, {qset}: no {tsv}")
            continue
        got, e = load_tax(O / tsv), load_expected(D / exp, "family")
        same = sum(1 for q, r in e.items() if got.get(q, "") == r["family"])
        lines.append(f"HiTaC, {fit}, {qset}: family call reproduced for {same}/{len(e)} ({pct(same, len(e))})")

    out = O / "repro_check.txt"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[repro] -> {out}")


if __name__ == "__main__":
    main()
