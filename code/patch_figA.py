#!/usr/bin/env python3
"""
patch_figA.py -- adds HiTaC to Figure 1 as a fifth method.

  python patch_figA.py

Edits make_figA.py in place (backing up to make_figA.py.bak) and appends the two HiTaC
rows to results_summary.tsv (backing up to results_summary.tsv.bak). Both steps are
idempotent: run twice and the second run reports nothing to do.

Every match is verified before anything is written, so a failure leaves both files
untouched and names what it could not find.

Changes: HiTaC in COLOR and ORDER; bar width 0.19 -> 0.16 to fit five; bars centred on
the methods actually present in each panel, which keeps panel (d) as a centred four-bar
group since HiTaC has no AUROC; legend to five columns; panel (c) title says five.
"""
import pathlib, shutil, sys

SCRIPT = pathlib.Path("make_figA.py")
RESULTS = pathlib.Path("results_summary.tsv")
HITAC_ROWS = ["full ITS\tHiTaC\t92.3\t71.4\t84.8\tnan",
              "ITS2\tHiTaC\t89.2\t62.5\t82.0\tnan"]

EDITS = [
    ("COLOR dict",
     '''COLOR = {"SINTAX": "#1f6f54", "alignment": "#1a2744",
         "MycoAI-BERT": "#c8922a", "MycoAI-CNN": "#c4293c"}''',
     '''COLOR = {"SINTAX": "#1f6f54", "alignment": "#1a2744", "HiTaC": "#7a5195",
         "MycoAI-BERT": "#c8922a", "MycoAI-CNN": "#c4293c"}'''),
    ("ORDER list",
     'ORDER = ["SINTAX", "alignment", "MycoAI-BERT", "MycoAI-CNN"]',
     'ORDER = ["SINTAX", "alignment", "HiTaC", "MycoAI-BERT", "MycoAI-CNN"]'),
    ("bar width",
     "w = 0.19",
     "w = 0.16"),
    ("panel c title",
     '"(c) genus rank (novel genera: 0% for all four)"',
     '"(c) genus rank (novel genera: 0% for all five)"'),
    ("bar loop",
     """    for i, m in enumerate(ORDER):
        vals = [R[(l, m)][key] for l in LOCI]
        xs = np.arange(len(LOCI)) + (i - 1.5) * w""",
     """    present = [m for m in ORDER
               if not all(np.isnan(R[(l, m)][key]) for l in LOCI)]
    for i, m in enumerate(present):
        vals = [R[(l, m)][key] for l in LOCI]
        xs = np.arange(len(LOCI)) + (i - (len(present) - 1) / 2) * w"""),
    ("legend columns",
     "ncol=4",
     "ncol=5"),
]

if not SCRIPT.exists() or not RESULTS.exists():
    sys.exit(f"run this in the directory holding {SCRIPT} and {RESULTS}")

src = SCRIPT.read_text()
done = [lab for lab, old, new in EDITS if new in src and old not in src]
todo = [(lab, old, new) for lab, old, new in EDITS if new not in src]
missing = [lab for lab, old, new in todo if src.count(old) != 1]
if missing:
    sys.exit("nothing written; could not find: " + ", ".join(missing))

rows = RESULTS.read_text().splitlines()
need_rows = [r for r in HITAC_ROWS if not any(
    line.split("\t")[:2] == r.split("\t")[:2] for line in rows)]

if not todo and not need_rows:
    sys.exit("already patched, nothing to do")

if todo:
    shutil.copy(SCRIPT, str(SCRIPT) + ".bak")
    for lab, old, new in todo:
        src = src.replace(old, new)
    SCRIPT.write_text(src)
    for lab, _, _ in todo:
        print(f"  patched: {lab}")
for lab in done:
    print(f"  already patched: {lab}")

if need_rows:
    shutil.copy(RESULTS, str(RESULTS) + ".bak")
    with RESULTS.open("a") as fh:
        if not RESULTS.read_text().endswith("\n"):
            fh.write("\n")
        for r in need_rows:
            fh.write(r + "\n")
            print(f"  appended: {r.split(chr(9))[0]}  HiTaC")

print("\nnow run:  python make_figA.py")
print("check the printed values against Table 1 before using the pdf")
