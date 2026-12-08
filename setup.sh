#!/usr/bin/env bash
# Set up everything reproduce.sh needs: check the host tools, create the Python env, and unpack the
# shipped data (data/*.tar.xz).
#
#   ./setup.sh            # what the default ./reproduce.sh needs (about 1 GB on disk, a few minutes)
#   ./setup.sh --full     # also what `./reproduce.sh corpus` (rebuilding the PTX from source) needs:
#                         # CUTLASS, the TileLang/Triton venvs and the bug-corpus sources (about 5 GB more)
#   ./setup.sh --force    # unpack the data again over what is there
#
# Needs network access (PyPI; with --full also GitHub and download.pytorch.org).
set -euo pipefail
SELF=$(realpath "$0")
cd "$(dirname "$SELF")"
ROOT=$PWD

full=0 force=0
for arg in "$@"; do
    case $arg in
        --full) full=1 ;;
        --force) force=1 ;;
        -h|--help) sed -n '2,10p' "$SELF" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $arg" >&2; exit 2 ;;
    esac
done

say() { printf '\n== %s\n' "$*"; }
missing=()
need() { command -v "$1" >/dev/null 2>&1 || missing+=("$1 ($2)"); }

say "Host tools"
need nvcc "CUDA 13.5 toolkit: nvcc, ptxas, cuobjdump, nvdisasm on PATH"
need ptxas "CUDA 13.5 toolkit"
need cuobjdump "CUDA 13.5 toolkit"
need nvdisasm "CUDA 13.5 toolkit"
need uv "https://docs.astral.sh/uv/"
need python3 "runs runpod/client.py and corpus/build.py"
need systemd-run "scripts/capped.sh runs heavy steps in a memory-capped user scope"
need flock "util-linux; scripts/heavy.sh"
need dot "graphviz; the Figure 2 graph"
need xz "unpacking data/*.tar.xz"
need sha256sum "coreutils; checking data/*.tar.xz"
if ((full)); then
    need curl "fetching sources"
    need git "fetching CUTLASS"
fi
if ((${#missing[@]})); then
    printf 'missing: %s\n' "${missing[@]}" >&2
    exit 1
fi
cuda=$(nvcc --version | sed -n 's/.*release \([0-9.]*\),.*/\1/p')
if [[ $cuda != 13.5 ]]; then
    echo "warning: nvcc is CUDA $cuda; the results were made with 13.5 (V13.5.37). ptxas output may differ." >&2
fi
if ! systemd-run --user --scope -q -p MemoryMax=64M -p MemorySwapMax=0 -- true 2>/dev/null; then
    echo "systemd-run --user cannot make a memory-capped scope (needs a systemd user session with cgroup v2)." >&2
    echo "scripts/capped.sh, which every heavy step uses, would fail." >&2
    exit 1
fi
mem=$(awk '/MemTotal/ {print int($2/1048576)}' /proc/meminfo)
echo "nvcc $cuda, $(uv --version), ${mem} GB RAM: ok"
((mem >= 8)) || echo "warning: under 8 GB of RAM; the heaviest steps are capped at 6 GB" >&2

say "Python env (.venv: Python 3.12, networkx, scipy, triton 3.9.0, pytest, matplotlib)"
uv sync --locked --python 3.12 --extra dev --extra corpus   # 3.12: the corpus metadata names its paths

if ((full)); then
    say "Third-party sources (third_party/), for rebuilding the corpus"
    scripts/fetch_third_party.sh --venvs
    .venv/bin/python corpus/build_bugs.py fetch
fi

say "Shipped data (data/*.tar.xz)"
if ! (cd data && sha256sum -c --quiet SHA256SUMS); then
    echo "data/*.tar.xz do not match data/SHA256SUMS (an incomplete download?)" >&2
    exit 1
fi
echo "data/*.tar.xz: checksums ok"
# Each archive is unpacked once; a stamp in build/.setup/ records it, so an interrupted unpack is redone.
unpack() {     # unpack ARCHIVE WHAT
    local archive=$1 what=$2 stamp
    stamp=build/.setup/$(basename "$archive").sha256
    if ((!force)) && [[ -f $stamp ]] && [[ $(cat "$stamp") == "$(sha256sum < "$archive")" ]]; then
        echo "$archive: already unpacked ($what)"
        return
    fi
    tar -xJf "$archive"
    mkdir -p build/.setup
    sha256sum < "$archive" > "$stamp"
    echo "$archive: unpacked ($what)"
}
unpack data/corpus.tar.xz "corpus/out: the PTX corpus the results were computed on"
unpack data/tma-litmus.tar.xz "third_party/tma-litmus: CPSC 521 litmus sources, model predictions"
unpack data/raw-runpod.tar.xz "results/raw/runpod: every GPU job's raw output"
unpack data/bundles.tar.xz "build/jobs, build/stress, build/p9/bin, build/p6a: the job bundles as submitted"

# The corpus metadata records absolute paths as they were on the machine that built it, among them
# Triton's bundled ptxas in .venv, which the ptxas checks run again. Point them at this checkout.
# Only the .json metadata changes; the PTX is untouched.
.venv/bin/python - "$ROOT" <<'PY'
import pathlib, re, sys
root = sys.argv[1]
meta = pathlib.Path("corpus/out/triton/meta.json").read_text()
old = re.search(r'"(/[^"]*)/\.venv/[^"]*ptxas-blackwell"', meta).group(1)
if old != root:
    n = 0
    for p in pathlib.Path("corpus/out").rglob("*.json"):
        s = p.read_text()
        if old + "/" in s:
            p.write_text(s.replace(old + "/", root + "/"))
            n += 1
    print(f"corpus/out: paths in {n} metadata files moved from {old} to {root}")
ptxas = re.search(r'"([^"]*ptxas-blackwell)"', pathlib.Path("corpus/out/triton/meta.json").read_text()).group(1)
if not pathlib.Path(ptxas).is_file():
    sys.exit(f"missing {ptxas}, Triton's ptxas, which the ptxas checks of the Triton kernels run")
PY

say "Done"
echo "Next: ./reproduce.sh --list   (stages and times), then ./reproduce.sh"
