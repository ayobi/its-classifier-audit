"""Appendix table: novelty AUROC and AURC for each MycoAI uncertainty score, both loci."""
import subprocess, sys, re

# ---- repository paths (revision/analysis/ is two levels below the repository root)
from pathlib import Path as _Path
HERE = _Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "data"                      # the repository's data/ (truth, predictions, scored)
RES = _Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "revision" / "results"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
R = str(RES)
a = subprocess.run([sys.executable, "-I", str(HERE / "09_scores_auroc.py"), R], capture_output=True, text=True).stdout
b = subprocess.run([sys.executable, "-I", str(HERE / "10_scores_aurc.py"), R], capture_output=True, text=True).stdout
cols = ["p_family", "p_genus", "entropy_family", "entropy_genus", "energy_family", "energy_genus", "nn_cosine_distance"]
names = ["family-rank confidence", "genus-rank confidence", "family entropy", "genus entropy",
         "family energy", "genus energy", "distance to nearest reference"]
au, ar = {}, {}
for line in a.splitlines()[1:]:
    p = line.split(); au[(p[0], p[1])] = [float(x) for x in p[2:]]
for line in b.splitlines():
    m = re.match(r"(\w+) (\w+) n=", line)
    if not m: continue
    vals = dict(re.findall(r"(\w+): ([0-9.]+)/", line))
    ar[(m.group(1), m.group(2))] = [float(vals[c]) for c in cols]
rows = []
for i, nm in enumerate(names):
    v = [au[("bert", "full")][i], au[("bert", "ITS2")][i], au[("cnn", "full")][i], au[("cnn", "ITS2")][i],
         ar[("bert", "full")][i], ar[("bert", "ITS2")][i], ar[("cnn", "full")][i], ar[("cnn", "ITS2")][i]]
    rows.append(f"{nm} & " + " & ".join(f"{x:.3f}" for x in v) + r" \\")
open(OUT / "tab_scores_rows.tex", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
