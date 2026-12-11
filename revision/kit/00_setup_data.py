#!/usr/bin/env python3
"""00_setup_data.py -- run by 00_setup.sh; not usually run by hand.

Finds every input the kit needs on this machine, rebuilds any that are missing from
UNITE+INSD 2024 with the harness's own scripts (shipped in harness/), checks each one
against the published sizes and truth tables, and links it into the working folder.

Writes only inside the working folder and the UNITE folder (default ~/unite2024).
Standard library only.
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

QUERY_FILES = ("fullits_queries.fasta", "pilot_queries.fasta")
REF_FILES = ("align_ref.fasta", "align_ref_map.tsv", "align_ref_its2.fasta",
             "align_ref_its2_map.tsv", "align_ref_sintax.fasta", "align_ref_its2_sintax.fasta")
ARM_FILES = ("arm1_its2.fasta", "arm2_padded.fasta", "arm3_native.fasta", "arm4_hetero.fasta")
UNITE_FILES = ("unite2024ITS.classification", "unite2024ITS.fasta",
               "unite2024ITS2.classification", "unite2024ITS2.fasta")
SKIP_DIRS = {"miniforge3", "miniconda3", "anaconda3", "mambaforge", "micromamba", "snap",
             "node_modules", "__pycache__", "revision_results", "inputs_rebuilt",
             "site-packages", "proc", "sys", "dev", "lost+found"}
UA = "Mozilla/5.0 (BIB-26-2436 revision kit; python-urllib)"
ZENODO = os.environ.get("KIT_ZENODO_BASE", "https://zenodo.org")  # override only for testing


def say(msg=""):
    print(msg, flush=True)


# ---------------------------------------------------------------- reading
def open_text(path):
    path = str(path)
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def fasta_ids(path):
    ids = []
    with open_text(path) as f:
        for line in f:
            if line.startswith(">"):
                ids.append(line[1:].strip().split()[0])
    return ids


def read_fasta(path):
    seqs, cur, buf = {}, None, []
    with open_text(path) as f:
        for line in f:
            if line.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(buf)
                cur, buf = line[1:].strip().split()[0], []
            else:
                buf.append(line.strip())
    if cur is not None:
        seqs[cur] = "".join(buf)
    return seqs


def tsv_rows(path):
    with open_text(path) as f:
        return sum(1 for _ in f) - 1


def read_truth(path):
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def md5_of(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- searching
def search(roots, names, max_depth, budget_s):
    found = {n: [] for n in names}
    t0 = time.time()
    seen_roots = set()
    for root in roots:
        try:
            root = Path(root).resolve()
        except OSError:
            continue
        if not root.is_dir() or root in seen_roots:
            continue
        seen_roots.add(root)
        base = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            depth = len(Path(dirpath).parts) - base
            if depth >= max_depth:
                dirnames[:] = []
            else:
                dirnames[:] = [d for d in dirnames
                               if d not in SKIP_DIRS and not d.startswith(".")]
            for fn in filenames:
                if fn in found:
                    found[fn].append(Path(dirpath) / fn)
            if time.time() - t0 > budget_s:
                say(f"  [search] stopped after {budget_s} s; searched what it could")
                return found
    return found


def ordered_unique(paths, prefer_dir):
    """Resolve, drop duplicates and broken links; the working folder's copy first, then
    the most recently modified."""
    out, seen = [], set()
    for p in paths:
        try:
            r = p.resolve(strict=True)
        except (OSError, RuntimeError):
            continue
        if r in seen or not r.is_file():
            continue
        seen.add(r)
        out.append((p, r))
    prefer_dir = prefer_dir.resolve()
    out.sort(key=lambda pr: (0 if pr[0].parent.resolve() == prefer_dir else 1,
                             -pr[1].stat().st_mtime))
    return [r for _, r in out]


# ---------------------------------------------------------------- validation
class Check:
    def __init__(self):
        self.lines = []
        self.problems = 0

    def ok(self, name, msg):
        self.lines.append(f"  ok       {name:30s} {msg}")

    def bad(self, name, msg):
        self.lines.append(f"  PROBLEM  {name:30s} {msg}")
        self.problems += 1

    def note(self, name, msg):
        self.lines.append(f"  note     {name:30s} {msg}")


def check_queries(path, truth_qids, n):
    ids = fasta_ids(path)
    if len(ids) != n:
        return False, f"{len(ids)} records, expected {n}"
    if set(ids) != truth_qids:
        return False, "record ids differ from the truth table"
    return True, f"{n} records, ids match the truth table"


def check_count(path, n):
    got = tsv_rows(path) if str(path).endswith(".tsv") else len(fasta_ids(path))
    if got != n:
        return False, f"{got} records, expected {n}"
    return True, f"{got} records, as published"


def check_arm(path, n, truth_qids):
    ids = fasta_ids(path)
    if len(ids) != n:
        return False, f"{len(ids)} records, expected {n}"
    if not set(ids) <= truth_qids:
        return False, "ids are not full-ITS query ids"
    return True, f"{n} records"


def check_classification(path):
    with open_text(path) as f:
        hdr = [h.strip().lower() for h in f.readline().rstrip("\n").split("\t")]
    for col in ("phylum", "family", "genus"):
        if col not in hdr:
            return False, f"header lacks '{col}'"
    return True, f"{Path(path).stat().st_size / 1e6:.0f} MB, header ok"


def check_unite_fasta(path):
    with open_text(path) as f:
        first = f.readline()
    if not first.startswith(">"):
        return False, "does not look like FASTA"
    return True, f"{Path(path).stat().st_size / 1e6:.0f} MB"


def choose(cands, validator):
    """First candidate that validates, with every message seen."""
    msgs = []
    for p in cands:
        good, msg = validator(p)
        msgs.append(f"{p}: {msg}")
        if good:
            return p, msg, msgs
    return None, None, msgs


# ---------------------------------------------------------------- downloading
def http_get(url, headers=None, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


def zenodo_files(record):
    with http_get(f"{ZENODO}/api/records/{record}") as r:
        js = json.load(r)
    files = js.get("files") or []
    if isinstance(files, dict):
        files = list((files.get("entries") or {}).values())
    out = []
    for f in files:
        key = f.get("key") or f.get("filename")
        if not key:
            continue
        links = f.get("links") or {}
        out.append({"key": key, "size": f.get("size") or f.get("filesize"),
                     "md5": (f.get("checksum") or "").replace("md5:", ""),
                     "url": f"{ZENODO}/records/{record}/files/{key}?download=1",
                     "alt": links.get("self") or links.get("content") or links.get("download")})
    return out


def canonical(key):
    k = key.lower()
    for suf in (".gz", ".zip"):
        if k.endswith(suf):
            k = k[: -len(suf)]
    for alt in (".fa", ".fas", ".fna"):
        if k.endswith(alt):
            k = k[: -len(alt)] + ".fasta"
    for name in UNITE_FILES:
        if k == name.lower():
            return name
    return None


def download(entry, dest_dir, attempts=6):
    key, size, md5 = entry["key"], entry["size"], entry["md5"]
    dest = dest_dir / key
    part = dest_dir / (key + ".part")
    if dest.exists() and (not size or dest.stat().st_size == size):
        return dest
    for attempt in range(1, attempts + 1):
        pos = part.stat().st_size if part.exists() else 0
        if size and pos == size:
            break
        url = entry["url"]
        try:
            hdr = {"Range": f"bytes={pos}-"} if pos else {}
            with http_get(url, hdr, timeout=120) as r:
                if pos and r.status != 206:
                    pos = 0
                total = size or (pos + int(r.headers.get("Content-Length") or 0))
                mode = "ab" if pos else "wb"
                last = time.time()
                with open(part, mode) as f:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
                        pos += len(b)
                        if time.time() - last > 15:
                            pct = f"{100 * pos / total:.0f}%" if total else f"{pos / 1e6:.0f} MB"
                            say(f"    {key}: {pct}")
                            last = time.time()
            if not size or pos >= size:
                break
        except urllib.error.HTTPError as e:
            if entry["alt"] and entry["url"] != entry["alt"] and e.code in (403, 404, 410):
                say(f"    {key}: {e.code} from the download link; trying the API link")
                entry["url"] = entry["alt"]
                continue
            say(f"    {key}: attempt {attempt} failed ({e}); retrying")
            time.sleep(min(60, 5 * attempt))
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            say(f"    {key}: attempt {attempt} interrupted ({e}); resuming")
            time.sleep(min(60, 5 * attempt))
    have_bytes = part.stat().st_size if part.exists() else 0
    if have_bytes == 0 or (size and have_bytes != size):
        sys.exit(f"[error] {key}: download incomplete after {attempts} attempts; "
                 f"rerun 00_setup.sh to resume")
    if md5:
        got = md5_of(part)
        if got != md5:
            part.unlink()
            sys.exit(f"[error] {key}: checksum mismatch ({got} vs {md5}); deleted, rerun to fetch again")
    part.rename(dest)
    return dest


def unpack(path, final):
    p = str(path)
    if p.endswith(".gz"):
        with gzip.open(p, "rb") as fi, open(final, "wb") as fo:
            while True:
                b = fi.read(1 << 22)
                if not b:
                    break
                fo.write(b)
    elif p.endswith(".zip"):
        with zipfile.ZipFile(p) as z:
            members = [m for m in z.namelist() if canonical(Path(m).name) == final.name]
            if not members:
                sys.exit(f"[error] {path} holds no {final.name}")
            with z.open(members[0]) as fi, open(final, "wb") as fo:
                while True:
                    b = fi.read(1 << 22)
                    if not b:
                        break
                    fo.write(b)
    elif Path(p) != final:
        Path(p).rename(final)
    return final


# ---------------------------------------------------------------- rebuilding
def extract_queries(unite_fasta, truth_rows, out_path):
    """Re-emit a query set from the release by the truth table's qid -> orig_id, with
    the header and sequence handling of build_pilot_queries.py."""
    want = {r["orig_id"]: r["qid"] for r in truth_rows}
    got, cur, keep, buf = {}, None, False, []
    with open_text(unite_fasta) as f:
        for line in f:
            if line.startswith(">"):
                if keep and buf and cur not in got:
                    got[cur] = "".join(buf)
                cur = line[1:].strip().split()[0].split("|")[0]
                keep, buf = cur in want and cur not in got, []
            elif keep:
                buf.append(line.strip())
    if keep and buf and cur not in got:
        got[cur] = "".join(buf)
    with open(out_path, "w") as o:
        for orig, qid in sorted(want.items(), key=lambda kv: kv[1]):
            if orig in got:
                o.write(f">{qid}\n{got[orig]}\n")
    return len(want) - len(got)


def run(cmd, cwd, log):
    say("    $ " + " ".join(shlex.quote(str(c)) for c in cmd))
    with open(log, "w") as lf:
        r = subprocess.run([str(c) for c in cmd], cwd=str(cwd), stdout=lf,
                           stderr=subprocess.STDOUT)
    if r.returncode != 0:
        say(f"    failed; last lines of {log}:")
        say("".join(open(log).readlines()[-8:]))
    return r.returncode == 0


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--unite-dir", required=True)
    ap.add_argument("--local-conf", required=True, help="kit.local.conf to append to")
    ap.add_argument("--record", default=None, help="Zenodo record for UNITE+INSD 2024")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--max-depth", type=int, default=7)
    ap.add_argument("--search-seconds", type=int, default=240)
    a = ap.parse_args()

    kit, U = Path(a.kit).resolve(), Path(a.unite_dir)
    Path(a.workdir).mkdir(parents=True, exist_ok=True)
    W = Path(a.workdir).resolve()
    R = W / "inputs_rebuilt"
    exp = json.load(open(kit / "ref_data" / "expected.json"))
    record = a.record or exp["zenodo_unite_record"]
    nq = exp["queries"]
    chk = Check()
    chosen = {}

    # ---- truth tables: the published ones, shipped with the kit
    for name in ("fullits_truth.tsv", "pilot_truth.tsv"):
        src, dst = kit / "ref_data" / name, W / name
        if dst.is_symlink() or (dst.exists() and md5_of(dst) != md5_of(src)):
            dst.rename(W / f"{name}.before_setup")
            chk.note(name, f"your earlier copy kept as {name}.before_setup")
        if not dst.exists():
            dst.write_bytes(src.read_bytes())
        chk.ok(name, "published truth table (from the repo)")
    t_full = read_truth(W / "fullits_truth.tsv")
    t_its2 = read_truth(W / "pilot_truth.tsv")
    full_qids = {r["qid"] for r in t_full}
    its2_qids = {r["qid"] for r in t_its2}

    # ---- search
    names = list(QUERY_FILES + REF_FILES + ARM_FILES + UNITE_FILES)
    names += [n + ".gz" for n in UNITE_FILES]
    roots = [W, Path.cwd(), Path.home() / "Downloads", Path.home(), U]
    roots += [Path(p) for p in ("/data", "/mnt", "/media", "/scratch", "/srv", "/storage")]
    say(f"  searching {Path.home()} and data folders for the inputs (up to {a.search_seconds} s) ...")
    found = search(roots, names, a.max_depth, a.search_seconds)
    for n in list(found):
        found[n] = ordered_unique(found[n], W)

    # ---- UNITE files already on this machine
    unite = {}
    for name in UNITE_FILES:
        val = check_classification if name.endswith(".classification") else check_unite_fasta
        cands = found[name] + found[name + ".gz"]
        p, msg, _ = choose(cands, val)
        if p is not None:
            if str(p).endswith(".gz"):
                U.mkdir(parents=True, exist_ok=True)
                say(f"  decompressing {p} -> {U / name}")
                p = unpack(p, U / name)
            unite[name] = p

    # ---- queries, references and arms already on this machine
    def pick(name, validator):
        p, msg, msgs = choose(found.get(name, []), validator)
        if p is not None:
            chosen[name] = p
            return msg
        for m in msgs:
            chk.note(name, f"rejected {m}")
        return None

    m_full = pick("fullits_queries.fasta", lambda p: check_queries(p, full_qids, nq))
    m_its2 = pick("pilot_queries.fasta", lambda p: check_queries(p, its2_qids, nq))
    for name in REF_FILES:
        pick(name, lambda p, n=exp[name]: check_count(p, n))
    for name in ARM_FILES:
        pick(name, lambda p, n=exp[name]: check_arm(p, n, full_qids))

    have = lambda n: n in chosen
    need = set(["unite2024ITS.classification"])
    if not have("fullits_queries.fasta") or not (have("align_ref.fasta") and have("align_ref_map.tsv")):
        need.add("unite2024ITS.fasta")
    if not have("pilot_queries.fasta") or not (have("align_ref_its2.fasta") and have("align_ref_its2_map.tsv")):
        need.add("unite2024ITS2.fasta")
    if not (have("align_ref_its2.fasta") and have("align_ref_its2_map.tsv") and have("align_ref_its2_sintax.fasta")):
        need.add("unite2024ITS2.classification")
    missing_unite = [n for n in UNITE_FILES if n in need and n not in unite]

    # ---- download what is still needed
    if missing_unite:
        if a.no_download:
            sys.exit(f"[error] need {', '.join(missing_unite)} and --no-download was given")
        say(f"  downloading {', '.join(missing_unite)} from Zenodo record {record} into {U}")
        U.mkdir(parents=True, exist_ok=True)
        try:
            entries = zenodo_files(record)
        except Exception as e:  # noqa: BLE001
            sys.exit(f"[error] could not list Zenodo record {record}: {e}\n"
                     f"  Download the files by hand from https://zenodo.org/records/{record} "
                     f"into {U} and rerun 00_setup.sh.")
        by_name = {}
        for e in entries:
            c = canonical(e["key"])
            if c and c not in by_name:
                by_name[c] = e
        lost = [n for n in missing_unite if n not in by_name]
        if lost:
            say("  files in the record: " + ", ".join(e["key"] for e in entries))
            sys.exit(f"[error] the record has no file I recognise as {', '.join(lost)}; "
                     f"download it by hand into {U} and rerun")
        total = sum(by_name[n]["size"] or 0 for n in missing_unite)
        say(f"  {total / 1e9:.1f} GB to fetch; downloads resume if interrupted")
        for n in missing_unite:
            e = by_name[n]
            say(f"  fetching {e['key']} ({(e['size'] or 0) / 1e6:.0f} MB)")
            got = download(e, U)
            unite[n] = unpack(got, U / n)
            if got != unite[n] and got.exists() and got.suffix in (".gz", ".zip"):
                got.unlink()
    for n in UNITE_FILES:
        if n in unite:
            chk.ok(n, f"{unite[n]}")
        elif n in need:
            chk.bad(n, "missing")

    cls_full = unite.get("unite2024ITS.classification")
    cls_its2 = unite.get("unite2024ITS2.classification")
    fa_full = unite.get("unite2024ITS.fasta")
    fa_its2 = unite.get("unite2024ITS2.fasta")
    py = [sys.executable, "-I"]
    H = kit / "harness"

    # ---- rebuild queries
    for qname, fa, rows, qset in (("fullits_queries.fasta", fa_full, t_full, full_qids),
                                  ("pilot_queries.fasta", fa_its2, t_its2, its2_qids)):
        if have(qname) or fa is None:
            continue
        R.mkdir(parents=True, exist_ok=True)
        say(f"  rebuilding {qname} from {fa.name} by the truth table")
        miss = extract_queries(fa, rows, R / qname)
        good, msg = check_queries(R / qname, qset, nq)
        if good:
            chosen[qname] = R / qname
            chk.note(qname, "rebuilt from the release")
        else:
            chk.bad(qname, f"rebuilt copy failed its check ({msg}; {miss} ids absent from {fa.name})")

    # ---- rebuild references
    def rebuild_align(fa, cls, truth, out_fa, out_map):
        if have(out_fa) and have(out_map):
            return
        if fa is None or cls is None:
            return
        R.mkdir(parents=True, exist_ok=True)
        say(f"  rebuilding {out_fa} (20 per genus, first in file order)")
        okr = run(py + [H / "build_align_reference.py", "--classification", cls, "--fasta", fa,
                        "--genus-file", kit / "ref_data" / "genus.txt", "--exclude-ids", W / truth,
                        "--max-per-genus", "20", "--out-fasta", R / out_fa, "--out-map", R / out_map],
                  R, R / f"{out_fa}.log")
        if not okr:
            return
        for name in (out_fa, out_map):
            good, msg = check_count(R / name, exp[name])
            if good:
                chosen[name] = R / name
                chk.note(name, "rebuilt from the release")
            else:
                chk.bad(name, f"rebuilt copy failed its check: {msg}")

    rebuild_align(fa_full, cls_full, "fullits_truth.tsv", "align_ref.fasta", "align_ref_map.tsv")
    rebuild_align(fa_its2, cls_its2, "pilot_truth.tsv", "align_ref_its2.fasta", "align_ref_its2_map.tsv")

    for out, base, cls in (("align_ref_sintax.fasta", "align_ref.fasta", cls_full),
                           ("align_ref_its2_sintax.fasta", "align_ref_its2.fasta", cls_its2)):
        if have(out) or not have(base) or cls is None:
            continue
        R.mkdir(parents=True, exist_ok=True)
        say(f"  rebuilding {out} (lineage headers)")
        if run(py + [H / "build_sintax_reference.py", "--classification", cls,
                     "--fasta", chosen[base], "--out", R / out], R, R / f"{out}.log"):
            good, msg = check_count(R / out, exp[out])
            if good:
                chosen[out] = R / out
                chk.note(out, "rebuilt from the release")
            else:
                chk.bad(out, f"rebuilt copy failed its check: {msg}")

    # ---- the paper's arms (i)-(iv), seed 42, rebuilt and compared with the published donors
    if have("fullits_queries.fasta") and have("pilot_queries.fasta") and cls_full is not None \
            and not all(have(n) for n in ARM_FILES):
        A = R / "arms"
        A.mkdir(parents=True, exist_ok=True)
        say("  rebuilding the paper's arms (i)-(iv) with build_flank_arms.py (seed 42)")
        if run(py + [H / "build_flank_arms.py", "--classification", cls_full,
                     "--fullits-truth", W / "fullits_truth.tsv",
                     "--fullits-fasta", chosen["fullits_queries.fasta"],
                     "--its2-truth", W / "pilot_truth.tsv",
                     "--its2-fasta", chosen["pilot_queries.fasta"]], A, A / "build_flank_arms.log"):
            with open(kit / "ref_data" / "expected_arm4_donors.tsv") as f:
                want = {r["qid"]: r["donor_qid"] for r in csv.DictReader(f, delimiter="\t")}
            with open(A / "arm4_donors.tsv") as f:
                gotd = {r["qid"]: r["donor_qid"] for r in csv.DictReader(f, delimiter="\t")}
            same = sum(1 for q in want if gotd.get(q) == want[q])
            donors_ok = same == len(want) == len(gotd)
            arm1_ok = True
            if have("arm1_its2.fasta"):
                arm1_ok = read_fasta(chosen["arm1_its2.fasta"]) == read_fasta(A / "arm1_its2.fasta")
            if donors_ok:
                chk.ok("arm4 donors", f"all {same} donor assignments match the published ones")
            for name in ARM_FILES:
                if have(name):
                    continue
                good, msg = check_arm(A / name, exp[name], full_qids)
                if good and donors_ok and arm1_ok:
                    chosen[name] = A / name
                    chk.note(name, "rebuilt; matches the published donors and arm (i)")
                elif good:
                    chk.bad(name, f"rebuilt, but donors match for {same} of {len(want)} and "
                                  f"arm (i) {'matches' if arm1_ok else 'differs'}; not used")
                else:
                    chk.bad(name, f"rebuilt copy failed its check: {msg}")

    # ---- cross-checks between independent copies
    if have("arm1_its2.fasta") and have("pilot_queries.fasta"):
        arm1 = read_fasta(chosen["arm1_its2.fasta"])
        pil = read_fasta(chosen["pilot_queries.fasta"])
        its2_of = {r["orig_id"]: r["qid"] for r in t_its2}
        diff = sum(1 for r in t_full if r["qid"] in arm1 and
                   arm1[r["qid"]] != pil.get(its2_of.get(r["orig_id"]), "").upper())
        if diff:
            chk.bad("pilot_queries.fasta", f"ITS2 differs from arm1_its2.fasta for {diff} records")
        else:
            chk.ok("pilot_queries.fasta", "ITS2 identical to arm1_its2.fasta for every record")
    if fa_full is not None and have("fullits_queries.fasta") \
            and R not in Path(chosen["fullits_queries.fasta"]).resolve().parents:
        R.mkdir(parents=True, exist_ok=True)
        tmp = R / "_fullits_from_release.fasta"
        extract_queries(fa_full, t_full, tmp)
        mine, rel = read_fasta(chosen["fullits_queries.fasta"]), read_fasta(tmp)
        tmp.unlink()
        diff = sum(1 for q in mine if mine[q] != rel.get(q))
        if diff == 0:
            chk.ok("unite2024ITS.fasta", f"the release the queries came from (all {len(mine):,} identical)")
        else:
            chk.bad("unite2024ITS.fasta", f"{diff} query sequences differ from this UNITE file: "
                                          f"a different release? (try UNITE_RECORD=12580255)")

    # ---- link into the working folder
    for name, src in sorted(chosen.items()):
        dst = W / name
        src = Path(src).resolve()
        if dst.exists() or dst.is_symlink():
            if dst.resolve() == src:
                continue
            if dst.is_symlink():
                dst.unlink()
            else:
                dst.rename(W / f"{name}.before_setup")
                chk.note(name, f"your earlier copy kept as {name}.before_setup")
        if W in src.parents:
            dst.symlink_to(src)          # built here
        else:
            shutil.copy2(src, dst)       # found elsewhere: keep a copy that can't move away
    for name in QUERY_FILES + REF_FILES + ARM_FILES:
        if name in chosen:
            if name in QUERY_FILES:
                msg = m_full if name == "fullits_queries.fasta" else m_its2
            else:
                msg = None
            src = chosen[name]
            chk.ok(name, f"-> {src}" + (f"  ({msg})" if msg else ""))
        elif name in ("arm2_padded.fasta", "arm3_native.fasta", "arm4_hetero.fasta"):
            chk.note(name, "not available; the token check will skip it")
        else:
            chk.bad(name, "missing")

    # ---- settings for the other scripts
    with open(a.local_conf, "a") as f:
        f.write("\n# --- data, from 00_setup_data.py ---\n")
        f.write(f"WORKDIR={shlex.quote(str(W))}\n")
        f.write(f"UNITE_DIR={shlex.quote(str(U))}\n")
        for var, n in (("CLS_FULL", "unite2024ITS.classification"),
                       ("CLS_ITS2", "unite2024ITS2.classification"),
                       ("FA_FULL", "unite2024ITS.fasta"), ("FA_ITS2", "unite2024ITS2.fasta")):
            if n in unite:
                f.write(f"{var}={shlex.quote(str(unite[n]))}\n")

    report = {"workdir": str(W), "unite": {k: str(v) for k, v in unite.items()},
              "inputs": {k: str(v) for k, v in chosen.items()}, "problems": chk.problems,
              "zenodo_record": record, "time": time.strftime("%F %T")}
    (W / "setup_report.json").write_text(json.dumps(report, indent=1))
    say("\n== inputs")
    say("\n".join(chk.lines))
    sys.exit(1 if chk.problems else 0)


if __name__ == "__main__":
    main()
