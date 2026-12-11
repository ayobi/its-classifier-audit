"""Section 3.1: queries with no neighbour at >= 99% identity in either the search reference
(the published best-hit identity) or MycoAI's training data (the overlap search), with
alignment's lead over each MycoAI model and family-resampled 95% intervals."""
import csv
import random
import sys

# ---- repository paths (revision/analysis/ is two levels below the repository root)
from pathlib import Path as _Path
HERE = _Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "data"                      # the repository's data/ (truth, predictions, scored)
RES = _Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "revision" / "results"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

K = str(DATA / "truth") + "/"
S = str(DATA / "scored") + "/"
TF = {r["qid"]: r for r in csv.DictReader(open(K + "fullits_truth.tsv"), delimiter="\t")}
T2 = {r["qid"]: r for r in csv.DictReader(open(K + "pilot_truth.tsv"), delimiter="\t")}
orig2full = {r["orig_id"]: q for q, r in TF.items()}

# best identity of each full-ITS query to MycoAI's training data (no header: qid, hit, identity, ...)
train_id = {}
with open(RES / "overlap" / "overlap_full.tsv") as f:
    for line in f:
        p = line.rstrip("\n").split("\t")
        train_id[p[0]] = float(p[2])


def per(fn, col):
    return {r["qid"]: r[col] in ("1", "True") for r in csv.DictReader(open(S + fn), delimiter="\t")}


OK = {"full": {"alignment": per("matched_matched.tsv", "align_fam_ok"), "SINTAX": per("sintax_perquery.tsv", "fam_ok"),
               "HiTaC": per("refit_full_fullits_perquery.tsv", "fam_ok"), "MycoAI-BERT": per("bert_matched.tsv", "clf_fam_ok"),
               "MycoAI-CNN": per("matched_matched.tsv", "clf_fam_ok")},
      "its2": {"alignment": per("its2_cnn_matched.tsv", "align_fam_ok"), "SINTAX": per("sintax_its2_perquery.tsv", "fam_ok"),
               "HiTaC": per("refit_its2_its2_perquery.tsv", "fam_ok"), "MycoAI-BERT": per("its2_bert_matched.tsv", "clf_fam_ok"),
               "MycoAI-CNN": per("its2_cnn_matched.tsv", "clf_fam_ok")}}
ident = {r["qid"]: float(r["identity"] or 0) for r in csv.DictReader(open(S + "matched_matched.tsv"), delimiter="\t")}


def far_from_both(qf):  # by record: full-ITS reference identity and full-ITS training identity
    return ident[qf] < 99 and not (qf in train_id and train_id[qf] >= 99)


meths = ["alignment", "SINTAX", "HiTaC", "MycoAI-BERT", "MycoAI-CNN"]
rng = random.Random(7)


def boot(qs, T, L, m1, m2, B=2000):
    fams = {}
    for q in qs:
        fams.setdefault(T[q]["family"], []).append(q)
    keys = list(fams)
    ds = []
    for _ in range(B):
        sm = [q for k in (rng.choice(keys) for _ in keys) for q in fams[k]]
        ds.append(100 * (sum(OK[L][m1][q] for q in sm) - sum(OK[L][m2][q] for q in sm)) / len(sm))
    ds.sort()
    return ds[int(.025 * B)], ds[int(.975 * B) - 1], len(keys)


rows = [f"{'locus':5s} {'stratum':6s} {'n':>5s} {'fam':>4s} " + " ".join(f"{m:>11s}" for m in meths)
        + "   aln-BERT [95%]      aln-CNN [95%]"]
for L, T in (("full", TF), ("its2", T2)):
    for st in ("A", "B"):
        qs = [q for q in T if T[q]["stratum"] == st
              and far_from_both(q if L == "full" else orig2full[T[q]["orig_id"]])]
        v = {m: 100 * sum(OK[L][m][q] for q in qs) / len(qs) for m in meths}
        lb, hb, nf = boot(qs, T, L, "alignment", "MycoAI-BERT")
        lc, hc, _ = boot(qs, T, L, "alignment", "MycoAI-CNN")
        rows.append(f"{L:5s} {'seen' if st == 'A' else 'novel':6s} {len(qs):5d} {nf:4d} "
                    + " ".join(f"{v[m]:11.1f}" for m in meths)
                    + f"   {v['alignment'] - v['MycoAI-BERT']:5.1f} [{lb:5.1f},{hb:5.1f}]"
                    + f"  {v['alignment'] - v['MycoAI-CNN']:5.1f} [{lc:5.1f},{hc:5.1f}]")
print("\n".join(rows))
open(OUT / "no_neighbour_subset.txt", "w").write("\n".join(rows) + "\n")
