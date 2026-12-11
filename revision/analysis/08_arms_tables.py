"""LaTeX bodies for the new appendices: redesigned arms (family recovery by arm, stratum and
method; donor agreement; masking) and the uncertainty-score table."""
import csv, re, subprocess, sys

# ---- repository paths (revision/analysis/ is two levels below the repository root)
from pathlib import Path as _Path
HERE = _Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "data"                      # the repository's data/ (truth, predictions, scored)
RES = _Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "revision" / "results"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

R = str(RES)
out = subprocess.run([sys.executable, "-I", str(HERE / "07_arms.py"), R], capture_output=True, text=True).stdout
rows = list(csv.DictReader(open(str(OUT / "arms_summary.tsv")), delimiter="\t"))
M = ["alignment", "SINTAX", "HiTaC", "MycoAI-BERT", "MycoAI-CNN"]
lab = {"far": "far donor", "near": "near donor",
       "dishuf": "dinucleotide shuffle", "k4shuf": "4-mer shuffle",
       "gcpad": "random, GC-matched", "amp": "amplicon-like",
       "t5_25": r"upstream $-25\%$", "t5_50": r"upstream $-50\%$", "t5_75": r"upstream $-75\%$",
       "t5_100": r"upstream removed", "t3_25": r"ITS2 $-25\%$", "t3_50": r"ITS2 $-50\%$",
       "t3_75": r"ITS2 $-75\%$", "t3_100": r"ITS2 removed"}
by = {(r["arm"], r["method"]): r for r in rows}
lines = []
for a in lab:
    n_s = by[(a, "alignment")]["n_seen"]; n_n = by[(a, "alignment")]["n_novel"]
    s = " & ".join(f"{float(by[(a, m)]['seen']):.1f}" for m in M)
    v = " & ".join(f"{float(by[(a, m)]['novel']):.1f}" for m in M)
    fmt = lambda n: f"{int(n):,}".replace(",", "{,}")
    lines.append(f"{lab[a]} & seen & {fmt(n_s)} & {s} \\\\")
    lines.append(f" & novel & {fmt(n_n)} & {v} \\\\")
    if a in ("near", "amp", "t5_100"):
        lines.append(r"\addlinespace")
nat = []
for st, col in (("seen", "native_seen_same_q"), ("novel", "native_novel_same_q")):
    nat.append(f"unaltered & {st} & & " +
               " & ".join(f"{float(by[('far', m)][col]):.1f}" for m in M) + r" \\")
open(str(OUT / "app_arms_rows.tex"), "w").write("\n".join(nat + [r"\addlinespace"] + lines) + "\n")
don = []
for a in ("far", "near"):
    cells = []
    for m in M:
        d = by[(a, m)]["donor"]
        mm = re.match(r"\s*([0-9.]+) \[([0-9.]+)-([0-9.]+)\]", d)
        cells.append(f"{float(mm.group(1)):.1f} ({float(mm.group(2)):.1f}--{float(mm.group(3)):.1f})")
    don.append(f"{lab[a]} & " + " & ".join(cells) + r" \\")
open(str(OUT / "app_donor_rows.tex"), "w").write("\n".join(don) + "\n")
mask = {}
for line in out.splitlines():
    m = re.match(r"\s+(alignment|SINTAX|HiTaC|MycoAI-CNN|MycoAI-BERT)\s+(.*)", line)
    if m and "(n=" in m.group(2):
        mask[m.group(1)] = dict(re.findall(r"(\S+):\s+([0-9.]+) \(n=", m.group(2)))
reg = [("ITS1", "ITS1"), ("5.8S", "5.8S"), ("ITS2", "ITS2"), ("other", "outside ITS1--ITS2")]
mrows = [f"{nm} & " + " & ".join(f"{float(mask[m][k]):.1f}" for m in M) + r" \\" for k, nm in reg]
open(str(OUT / "app_mask_rows.tex"), "w").write("\n".join(mrows) + "\n")
print(open(str(OUT / "app_arms_rows.tex")).read())
print(open(str(OUT / "app_donor_rows.tex")).read())
print(open(str(OUT / "app_mask_rows.tex")).read())
