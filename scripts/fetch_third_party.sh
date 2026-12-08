#!/usr/bin/env bash
# Fetch the pinned third-party sources the corpus is built from (third_party/ is not tracked).
#
#   scripts/fetch_third_party.sh            # sources only
#   scripts/fetch_third_party.sh --venvs    # also the TileLang venvs (about 1.2 GB each, CPU torch)
#                                           # and the Triton venvs of the compiler bugs (no torch)
set -euo pipefail
cd "$(dirname "$0")/.."

CUTLASS_COMMIT=0383f97e16189dd5872503395e2f9be7dcf26c3f   # v4.9.0
TRITON_TAG=v3.9.0
RAW=https://raw.githubusercontent.com

if [[ ! -d third_party/cutlass ]]; then
    git clone --depth 1 --branch v4.9.0 https://github.com/NVIDIA/cutlass.git third_party/cutlass
fi
test "$(git -C third_party/cutlass rev-parse HEAD)" = "$CUTLASS_COMMIT" || { echo "third_party/cutlass is not at $CUTLASS_COMMIT"; exit 1; }

mkdir -p third_party/triton-tutorials
for f in 06-fused-attention.py 09-persistent-matmul.py; do
    curl -sfL -o "third_party/triton-tutorials/$f" "$RAW/triton-lang/triton/$TRITON_TAG/python/tutorials/$f"
done
echo "triton $TRITON_TAG python/tutorials" > third_party/triton-tutorials/SOURCE

mkdir -p third_party/tilelang-examples/0.1.16
curl -sfL -o third_party/tilelang-examples/0.1.16/example_mha_fwd_bhsd.py \
    "$RAW/tile-ai/tilelang/v0.1.16/examples/flash_attention/example_mha_fwd_bhsd.py"
echo "tilelang v0.1.16 examples/flash_attention/example_mha_fwd_bhsd.py" > third_party/tilelang-examples/SOURCE

# Bug-hunt sources (corpus/build.py suite `bughunt`): GitHub tarballs of pinned commits, no git and
# no submodules (DeepGEMM is built against third_party/cutlass). Nothing from a tarball is run.
fetch_tarball() {   # fetch_tarball <dir> <owner/repo> <full sha>
    local dir=$1 repo=$2 sha=$3 tmp
    if [[ -f "$dir/SOURCE" ]] && grep -q "$sha" "$dir/SOURCE"; then return; fi
    tmp=$(mktemp -d third_party/.fetch.XXXXXX) && chmod 755 "$tmp"
    curl -sfL "https://codeload.github.com/$repo/tar.gz/$sha" | tar -xz -C "$tmp" --strip-components=1
    rm -rf "$dir"
    mv "$tmp" "$dir"
    echo "github.com/$repo $sha (codeload tarball)" > "$dir/SOURCE"
}
fetch_tarball third_party/thunderkittens HazyResearch/ThunderKittens 67845f5fa48d05343dbbc1ba1403f11061f08d2d
fetch_tarball third_party/deepgemm deepseek-ai/DeepGEMM 09e7d8e7edfb12b84042526bff814844b2c1dbbf

# FlashAttention-3 (bug-hunt targets fa3_*): only hopper/ of the pinned commit, and the cutlass its
# csrc/cutlass submodule pins at that commit (7127592, 2026-01-05; not v4.9.0), include/ only.
fetch_tarball_subset() {   # fetch_tarball_subset <dir> <owner/repo> <full sha> <path in repo>...
    local dir=$1 repo=$2 sha=$3 tmp p; shift 3
    if [[ -f "$dir/SOURCE" ]] && grep -q "$sha" "$dir/SOURCE"; then return; fi
    tmp=$(mktemp -d third_party/.fetch.XXXXXX) && chmod 755 "$tmp"
    local members=()
    for p in "$@"; do members+=("*/$p"); done
    curl -sfL "https://codeload.github.com/$repo/tar.gz/$sha" \
        | tar -xz -C "$tmp" --strip-components=1 --wildcards "${members[@]}"
    rm -rf "$dir"
    mv "$tmp" "$dir"
    echo "github.com/$repo $sha (codeload tarball, only: $*)" > "$dir/SOURCE"
}
fetch_tarball_subset third_party/flash-attention Dao-AILab/flash-attention a135446e42dc6af8c8e9047d55ec7632dc09dfe9 hopper LICENSE
fetch_tarball_subset third_party/cutlass-fa3 NVIDIA/cutlass 7127592069c2fe01b041e174ba4345ef9b279671 include LICENSE.txt

if [[ "${1:-}" == "--venvs" ]]; then
    # TileLang: 0.1.16 and 0.1.14 (corpus), 0.1.15 (bug A1 after), 0.1.8 / 0.1.9 (bug B4). The old
    # releases import only with the apache-tvm-ffi they were built against (newer ones fail with
    # "attribute '__dict__' of 'type' objects is not writable").
    declare -A TVM_FFI=([0.1.8]=0.1.8.post2 [0.1.9]=0.1.10)
    for version in 0.1.16 0.1.14 0.1.15 0.1.8 0.1.9; do
        venv=third_party/venvs/tilelang-$version
        [[ -x "$venv/bin/python" ]] && continue
        uv venv -q -p 3.12 "$venv"
        uv pip install -q --python "$venv/bin/python" torch --index-url https://download.pytorch.org/whl/cpu
        uv pip install -q --python "$venv/bin/python" "tilelang==$version"
        if [[ -n "${TVM_FFI[$version]:-}" ]]; then
            uv pip install -q --python "$venv/bin/python" "apache-tvm-ffi==${TVM_FFI[$version]}"
        fi
    done
    # Triton (B6: 3.3.1 before, 3.4.0 after; B1: 3.4.0 before, 3.5.0 after): wheels only, no GPU.
    for version in 3.3.1 3.4.0 3.5.0; do
        venv=third_party/venvs/triton-$version
        [[ -x "$venv/bin/python" ]] && continue
        uv venv -q -p 3.12 "$venv"
        uv pip install -q --python "$venv/bin/python" "triton==$version"
    done
fi
echo "third_party is ready"
