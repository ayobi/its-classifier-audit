#!/bin/bash
# collect_results.sh -- zip the small outputs to send back (models and downloads stay here).
source "$(dirname "$0")/kit.conf"
cd "$WORKDIR" || exit 1
"$PY" - "$OUT" "$WORKDIR" <<'EOF'
import fnmatch, os, sys, zipfile
out, work = sys.argv[1], sys.argv[2]
skip = ["*.pt", "*.pkl", "overlap/data.zip*", "overlap/mycoai_data/*", "overlap/train_all.fasta",
        "overlap/train_uniques.fasta", "overlap/chunk_*", "overlap/hits_*_all.tsv",
        "shared/*.fasta", "hitac/*_hitac.fasta", "hitac/hitac_tmp*", "arms/arms_all.fasta",
        "its1/*.fasta", "its1/*_hitac.fasta", "its1/hitac_tmp*",
        "matched/*.fasta", "matched/hitac/*_hitac.fasta", "matched/hitac/hitac_tmp*",
        "extra/*/*.fasta", "testsets/published/*", "testsets/published_results.zip",
        "testsets/*test3*"]
dest = os.path.join(work, "revision_results.zip")
n = 0
with zipfile.ZipFile(dest + ".tmp", "w", zipfile.ZIP_DEFLATED) as z:
    for root, dirs, files in os.walk(out):
        for fn in files:
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, out)
            if any(fnmatch.fnmatch(rel, p) for p in skip):
                continue
            z.write(full, os.path.join("revision_results", rel)); n += 1
    for fn in ("setup_report.json", "run_all.out", "part1.out", "bert.out", "part2.out", "part3.out", "part4.out", "overlap.out"):
        p = os.path.join(work, fn)
        if os.path.exists(p):
            z.write(p, os.path.join("run_logs", fn)); n += 1
os.replace(dest + ".tmp", dest)
print(f"{dest}: {n} files, {os.path.getsize(dest) / 1e6:.1f} MB")
EOF
