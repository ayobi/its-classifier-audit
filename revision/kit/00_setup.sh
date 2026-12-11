#!/bin/bash
# 00_setup.sh -- run once before anything else (safe to rerun; it picks up where it left off).
#   conda activate mycoai
#   bash ~/revision_kit/00_setup.sh
#
# 1. finds the mycoai python, and vsearch, HiTaC and ITSx in any of your conda envs
#    (offers to install the missing ones into a new env called itstools)
# 2. tests the GPU with a real computation
# 3. finds the harness inputs on this machine, or rebuilds them from UNITE+INSD 2024
#    with the harness's own scripts, checks them against the published sizes, and links
#    them into one working folder (default ~/revision_work)
# 4. writes what it found to kit.local.conf, which every other script reads
set -u
KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKDIR="${WORKDIR:-$HOME/revision_work}"
UNITE_DIR="${UNITE_DIR:-$HOME/unite2024}"
LOCAL="$KIT_DIR/kit.local.conf"
mkdir -p "$WORKDIR" "$KIT_DIR/bin"
say() { echo "$*"; }

say "== earlier runs"
if pgrep -f "revision_kit/(run_part1|run_part2|run_all|run_bert|05_overlap_audit)" >/dev/null 2>&1 \
   || pgrep -f "records/10946477" >/dev/null 2>&1; then
  pgrep -af "revision_kit/|records/10946477" | grep -v 00_setup | sed 's/^/  still running: /'
  say "  Stop these first:  pkill -f revision_kit/ ; pkill -f records/10946477"
  exit 1
fi
say "  none running"

# ------------------------------------------------------------------ python with mycoai
say "== python"
has_mycoai() { "$1" -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('mycoai') else 1)" >/dev/null 2>&1; }
PY_FOUND=""
for p in "${PY:-}" "$(command -v python 2>/dev/null)" "${CONDA_PREFIX:-/nonexistent}/bin/python" \
         "$HOME"/miniforge3/envs/mycoai/bin/python "$HOME"/mambaforge/envs/mycoai/bin/python \
         "$HOME"/miniconda3/envs/mycoai/bin/python "$HOME"/anaconda3/envs/mycoai/bin/python \
         "$HOME"/miniforge3/envs/*/bin/python "$HOME"/miniconda3/envs/*/bin/python; do
  [ -n "$p" ] && [ -x "$p" ] || continue
  if has_mycoai "$p"; then PY_FOUND="$p"; break; fi
done
if [ -z "$PY_FOUND" ]; then
  say "  no python with mycoai found. Activate your mycoai env and rerun."; exit 1
fi
say "  $PY_FOUND"

# ------------------------------------------------------------------ tools
say "== tools"
ENV_BINS=( "$HOME"/miniforge3/envs/*/bin "$HOME"/mambaforge/envs/*/bin "$HOME"/miniconda3/envs/*/bin
           "$HOME"/anaconda3/envs/*/bin "$HOME"/.conda/envs/*/bin "$HOME"/micromamba/envs/*/bin
           "$HOME"/miniforge3/bin "$HOME"/miniconda3/bin "$HOME"/anaconda3/bin "$HOME"/.local/bin
           "$HOME"/bin /usr/local/bin /usr/bin /opt/*/bin )
find_tool() {   # prints the first executable called $1 outside the kit's own bin/
  local t="$1" d
  IFS=: read -r -a PDIRS <<< "$PATH"
  for d in "${PDIRS[@]}" "${ENV_BINS[@]}"; do
    [ -n "$d" ] && [ "$d" != "$KIT_DIR/bin" ] || continue
    [ -x "$d/$t" ] && [ ! -d "$d/$t" ] && { echo "$d/$t"; return 0; }
  done
  return 1
}
find_hitac() {  # an env that has all three HiTaC commands
  local d
  IFS=: read -r -a PDIRS <<< "$PATH"
  for d in "${PDIRS[@]}" "${ENV_BINS[@]}"; do
    [ -n "$d" ] && [ "$d" != "$KIT_DIR/bin" ] || continue
    [ -x "$d/hitac-fit" ] && [ -x "$d/hitac-classify" ] && [ -x "$d/hitac-fit-filter" ] && { echo "$d"; return 0; }
  done
  return 1
}
scan_tools() {
  VSEARCH="$(find_tool vsearch || true)"
  ITSX_REAL="$(find_tool ITSx || true)"
  HITAC_BIN="$(find_hitac || true)"
  MISSING=()
  [ -z "$VSEARCH" ] && MISSING+=("vsearch")
  [ -z "$HITAC_BIN" ] && MISSING+=("HiTaC")
  [ -z "$ITSX_REAL" ] && MISSING+=("ITSx")
}
scan_tools
if [ "${#MISSING[@]}" -gt 0 ]; then
  MAMBA="$(command -v mamba || ls "$HOME"/miniforge3/bin/mamba "$HOME"/mambaforge/bin/mamba 2>/dev/null | head -1 || true)"
  [ -z "$MAMBA" ] && MAMBA="$(command -v conda || echo "${CONDA_EXE:-conda}")"
  INSTALL=("$MAMBA" create -y -n itstools -c conda-forge -c bioconda python=3.11
           vsearch=2.31.0 itsx=1.1.3 hitac=2.2.2)
  LOOSE=("$MAMBA" create -y -n itstools -c conda-forge -c bioconda python=3.11 vsearch itsx hitac)
  say "  not found: ${MISSING[*]}"
  say "  They can go in a new conda env called 'itstools' (your mycoai env is not touched):"
  say "    ${INSTALL[*]}"
  if [ -t 0 ]; then
    read -r -p "  Install them now? [y/N] " ans
    if [[ "$ans" =~ ^[Yy] ]]; then
      if ! "${INSTALL[@]}"; then
        say "  The exact versions didn't install; trying the current ones (versions are logged)."
        "${LOOSE[@]}"
      fi
      scan_tools
    fi
  fi
fi
rm -f "$KIT_DIR"/bin/*
wrap() {  # wrap NAME REALPATH: a tiny launcher that runs a tool from its own env
  local name="$1" real="$2"
  cat > "$KIT_DIR/bin/$name" <<EOF
#!/bin/bash
# written by 00_setup.sh: runs $name from its own conda env
export PATH="$(dirname "$real"):\$PATH"
exec "$real" "\$@"
EOF
  chmod +x "$KIT_DIR/bin/$name"
}
[ -n "$VSEARCH" ] && wrap vsearch "$VSEARCH"
[ -n "$ITSX_REAL" ] && wrap ITSx "$ITSX_REAL"
if [ -n "$HITAC_BIN" ]; then
  for t in hitac-fit hitac-classify hitac-fit-filter hitac-filter; do
    [ -x "$HITAC_BIN/$t" ] && wrap "$t" "$HITAC_BIN/$t"
  done
fi
HITAC_PY_FOUND=""
[ -n "$HITAC_BIN" ] && [ -x "$HITAC_BIN/python" ] && HITAC_PY_FOUND="$HITAC_BIN/python"
printf "  %-10s %s\n" vsearch "${VSEARCH:-MISSING}" HiTaC "${HITAC_BIN:-MISSING}" ITSx "${ITSX_REAL:-MISSING}"

# ------------------------------------------------------------------ GPU and threads
say "== GPU"
GPU_LINE="$("$PY_FOUND" - <<'EOF' 2>&1
import os, sys, warnings
warnings.filterwarnings("ignore")
try:
    import torch
except Exception as e:
    print(f"torch not importable: {e}"); sys.exit(3)
if not torch.cuda.is_available():
    print("no CUDA device visible to torch; the kit will use the CPU"); sys.exit(2)
try:
    x = torch.randn(2048, 2048, device="cuda")
    s = float((x @ x).sum()); torch.cuda.synchronize()
    p = torch.cuda.get_device_properties(0)
    print(f"{p.name}, {p.total_memory / 1e9:.0f} GB: test computation ok (torch {torch.__version__})")
except Exception as e:
    print(f"torch sees CUDA but a test computation failed: {type(e).__name__}: {e}"); sys.exit(3)
EOF
)"
GPU_RC=$?
say "  $GPU_LINE"
if [ "$GPU_RC" -eq 3 ]; then
  say "  The kit will use the CPU. 'Driver/library version mismatch' usually means the NVIDIA"
  say "  driver was updated without a reboot; after a reboot, rerun this setup to use the GPU."
fi
NPROC="$(nproc)"
THREADS_SET="${THREADS:-$(( NPROC / 2 ))}"
[ "$THREADS_SET" -gt 16 ] && [ -z "${THREADS:-}" ] && THREADS_SET=16
[ "$THREADS_SET" -lt 2 ] && THREADS_SET=2
say "== threads: $THREADS_SET of $NPROC (set THREADS=... before setup to change)"

# ------------------------------------------------------------------ settings, part 1
{
  echo "# kit.local.conf -- written by 00_setup.sh on $(date '+%F %T'); rerun setup to refresh"
  echo "PY=$(printf %q "$PY_FOUND")"
  [ -n "$HITAC_PY_FOUND" ] && echo "HITAC_PY=$(printf %q "$HITAC_PY_FOUND")"
  echo "THREADS=$THREADS_SET"
  [ "$GPU_RC" -eq 3 ] && echo 'export CUDA_VISIBLE_DEVICES=""   # GPU failed its test in setup'
} > "$LOCAL"

# ------------------------------------------------------------------ the earlier overlap download
OLD_OVR="$HOME/Downloads/revision_results/overlap"
NEW_OVR="$WORKDIR/revision_results/overlap"
if [ -s "$OLD_OVR/data.zip" ] && [ ! -e "$NEW_OVR/data.zip" ] && [ ! -e "$NEW_OVR/data.zip.part" ]; then
  mkdir -p "$NEW_OVR"
  mv "$OLD_OVR/data.zip" "$NEW_OVR/data.zip.part"
  say "== moved the earlier MycoAI data download to $NEW_OVR (the overlap audit resumes it)"
fi

# ------------------------------------------------------------------ inputs
say "== inputs (finding, rebuilding where needed, checking)"
"$PY_FOUND" -I "$KIT_DIR/00_setup_data.py" --kit "$KIT_DIR" --workdir "$WORKDIR" \
  --unite-dir "$UNITE_DIR" --local-conf "$LOCAL" ${UNITE_RECORD:+--record "$UNITE_RECORD"}
DATA_RC=$?

say
if [ "$DATA_RC" -eq 0 ] && [ "${#MISSING[@]}" -eq 0 ]; then
  say "Setup complete. Everything runs from $WORKDIR. Start it all with:"
  say "  cd $WORKDIR && nohup bash $KIT_DIR/run_all.sh > run_all.out 2>&1 &"
else
  [ "${#MISSING[@]}" -gt 0 ] && say "Still missing tools: ${MISSING[*]} (install them as above, then rerun setup)."
  [ "$DATA_RC" -ne 0 ] && say "Some inputs have a PROBLEM line above; send me this output."
  exit 1
fi
