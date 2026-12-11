"""Table 2 and the label-drift contrasts, with each record's training label taken from all
training records tied at its best identity (kit part 3, 13_overlap_labels.py): the majority
named family among the tied records; 'no family label' only when none of them names one."""
import csv, random, sys

# ---- repository paths (revision/analysis/ is two levels below the repository root)
from pathlib import Path as _Path
HERE = _Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "data"                      # the repository's data/ (truth, predictions, scored)
RES = _Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "revision" / "results"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
R3 = str(RES / "overlap") + "/"
K = str(DATA / "truth") + "/"
S = str(DATA / "scored") + "/"
P = str(DATA / "predictions") + "/"
TF = {r["qid"]: r for r in csv.DictReader(open(K + "fullits_truth.tsv"), delimiter="\t")}
T2 = {r["qid"]: r for r in csv.DictReader(open(K + "pilot_truth.tsv"), delimiter="\t")}
LAB = {r["qid"]: r for r in csv.DictReader(open(R3 + "overlap_labels_full.tsv"), delimiter="\t")}
def per(fn, col): return {r["qid"]: r[col] in ("1", "True") for r in csv.DictReader(open(S + fn), delimiter="\t")}
OK = {"full": {"alignment": per("matched_matched.tsv", "align_fam_ok"), "SINTAX": per("sintax_perquery.tsv", "fam_ok"),
               "HiTaC": per("refit_full_fullits_perquery.tsv", "fam_ok"), "MycoAI-BERT": per("bert_matched.tsv", "clf_fam_ok"),
               "MycoAI-CNN": per("matched_matched.tsv", "clf_fam_ok")},
      "its2": {"alignment": per("its2_cnn_matched.tsv", "align_fam_ok"), "SINTAX": per("sintax_its2_perquery.tsv", "fam_ok"),
               "HiTaC": per("refit_its2_its2_perquery.tsv", "fam_ok"), "MycoAI-BERT": per("its2_bert_matched.tsv", "clf_fam_ok"),
               "MycoAI-CNN": per("its2_cnn_matched.tsv", "clf_fam_ok")}}
orig2full = {r["orig_id"]: q for q, r in TF.items()}
G = ["training label = 2024 family", "training label: another family", "training label: family unknown",
     "no near-identical training sequence"]


def group_full(qf):
    r = LAB.get(qf)
    if r is None or float(r["best_id"]) < 99:
        return G[3]
    if r["family"] in ("?", "") or int(r["families_named"]) == 0:
        return G[2]
    return G[0] if r["family"] == TF[qf]["family"] else G[1]


meths = ["alignment", "SINTAX", "HiTaC", "MycoAI-BERT", "MycoAI-CNN"]
rows = []
for L, T in (("full", TF), ("its2", T2)):
    for st in ("A", "B"):
        for g in G:
            qs = [q for q in T if T[q]["stratum"] == st and
                  group_full(q if L == "full" else orig2full[T[q]["orig_id"]]) == g]
            v = {m: 100 * sum(OK[L][m][q] for q in qs) / max(1, len(qs)) for m in meths}
            rows.append((L, st, g, len(qs), v))
            print(f"{L:4s} {'seen' if st == 'A' else 'novel':5s} {g:37s} {len(qs):5d} " +
                  " ".join(f"{v[m]:5.1f}" for m in meths))
# mixed ties and agreement with the single best hit
seen99 = [q for q in TF if TF[q]["stratum"] == "A" and q in LAB and float(LAB[q]["best_id"]) >= 99]
mixed = sum(1 for q in seen99 if int(LAB[q]["families_named"]) > 1)
print(f"\nseen records at >=99%: {len(seen99)}; ties naming more than one family: {mixed}")
for st in ("A", "B"):
    qs = [q for q in TF if TF[q]["stratum"] == st and q in LAB]
    print(f"{st}: identical {sum(float(LAB[q]['best_id']) >= 100 for q in qs)}  >=99 {sum(float(LAB[q]['best_id']) >= 99 for q in qs)}")
# share of 'another family' records where the released model returns the training-label family
pred = {"MycoAI-BERT": {r["id"]: r["family"] for r in csv.DictReader(open(P + "fullits_bert_classified.csv"))},
        "MycoAI-CNN": {r["id"]: r["family"] for r in csv.DictReader(open(P + "fullits_classified.csv"))}}
for st in ("A", "B"):
    g2 = [q for q in TF if TF[q]["stratum"] == st and group_full(q) == G[1]]
    for m in pred:
        k = sum(pred[m].get(q) == LAB[q]["family"] for q in g2)
        print(f"another-family group {st} n={len(g2)}: {m} returns the training-label family {100 * k / len(g2):.1f}%")
# family-resampled intervals, alignment minus each model, for the groups quoted in the text
rng = random.Random(1)


def boot(qs, T, L, m1, m2, B=2000):
    fams = {}
    for q in qs:
        fams.setdefault(T[q]["family"], []).append(q)
    keys = list(fams)
    d0 = 100 * (sum(OK[L][m1][q] for q in qs) - sum(OK[L][m2][q] for q in qs)) / len(qs)
    ds = []
    for _ in range(B):
        s = [q for k in (rng.choice(keys) for _ in keys) for q in fams[k]]
        ds.append(100 * (sum(OK[L][m1][q] for q in s) - sum(OK[L][m2][q] for q in s)) / len(s))
    ds.sort()
    return d0, ds[int(0.025 * B)], ds[int(0.975 * B) - 1]


print()
for L, T in (("full", TF),):
    for st in ("A", "B"):
        for g in (G[0], G[3]):
            qs = [q for q in T if T[q]["stratum"] == st and group_full(q) == g]
            for m in ("MycoAI-BERT", "MycoAI-CNN"):
                d, lo, hi = boot(qs, T, L, "alignment", m)
                print(f"{L} {'seen' if st == 'A' else 'novel':5s} {g:37s} n={len(qs):4d} alignment - {m:11s} {d:6.1f} [{lo:.1f}, {hi:.1f}]")
with open(str(OUT / "table2_rows.tex"), "w") as o:
    lab = {G[0]: "same family as in 2024", G[1]: "another family", G[2]: "no family label",
           G[3]: r"none at $\geq 99\%$"}
    for L, st, g, n, v in rows:
        head = (("full ITS" if L == "full" else "ITS2") + (", seen" if st == "A" else ", novel")) if g == G[0] else ""
        nn = f"{n:,}".replace(",", "{,}")
        o.write(f"{head} & {lab[g]} & {nn} & " + " & ".join(f"{v[m]:.1f}" for m in meths) + " \\\\\n")
        if g == G[3]:
            o.write("\\addlinespace\n")
