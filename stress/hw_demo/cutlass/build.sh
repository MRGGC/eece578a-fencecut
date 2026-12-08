#!/usr/bin/env bash
# Hardware smoke test of fencecut's rewritten PTX of the CUTLASS Hopper GEMM (corpus/src/cutlass_gemm.cu,
# -DGEMM_SM90 -DCLUSTER_M=1): build one host program with three device-code variants by a PTX swap.
#
#   stress/hw_demo/cutlass/build.sh original     # nvcc --keep build (+ dryrun step list), in the container
#   stress/hw_demo/cutlass/build.sh plain        # the same nvcc build without --keep (A/A reference)
#   stress/hw_demo/cutlass/build.sh swap aa corpus relaxed defensive
#                                                # copy original's intermediates, replace the sm_90a PTX,
#                                                # replay the dryrun steps from ptxas onward
#   python3 stress/hw_demo/cutlass/verify.py     # SASS fence counts, sha256s, A/A, bundle
#
# The repo is mounted at its own absolute path, so the -I paths (and the PTX .file table) match the
# corpus build in corpus/out/cutlass/meta.json. Every container run holds a heavy.sh slot and a 6 GB
# memory cap without swap (CLAUDE.md, laptop memory). Outputs: build/hw_demo/cutlass/<variant>/.
set -euo pipefail
F=$(cd "$(dirname "$0")/../../.." && pwd)
IMAGE=nvidia/cuda:13.5.0-devel-ubuntu24.04
CAP=${CAP:-6g}
OUT=build/hw_demo/cutlass
CUT=$F/third_party/cutlass
# the flags of corpus/out/cutlass/meta.json files["gemm_sm90_coop_c1.sm_90a.ptx"]["cmd"], without -ptx/-o
FLAGS=(-arch=sm_90a -O3 -std=c++17 -lineinfo --expt-relaxed-constexpr -DNDEBUG
       -I$CUT/include -I$CUT/tools/util/include -I$CUT/examples/common -DGEMM_SM90 -DCLUSTER_M=1)
SRC=$F/corpus/src/cutlass_gemm.cu
LINK=(-cudart static)   # as stress/ex77_empty (ran on the Runpod worker): static cudart, dynamic libstdc++

wait_mem() {
  while (( $(free -m | awk '/^Mem:/{print $7}') < 8000 )); do
    echo "[build.sh] available memory < 8000 MB, waiting" >&2; sleep 30
  done
}

# container NAME SCRIPT ARGS...: run SCRIPT (bash) in the capped container, under a heavy slot,
# and write $OUT/NAME/build.json (rc, seconds, memory.peak).
container() {
  local name=$1 script=$2; shift 2
  wait_mem
  "$F/scripts/heavy.sh" docker run --rm --memory="$CAP" --memory-swap="$CAP" --userns=host --entrypoint= \
      -u "$(id -u):$(id -g)" -v "$F:$F" -w "$F" "$IMAGE" bash -c '
    name=$1; script=$2; shift 2
    t0=$(date +%s.%N)
    bash -c "$script" _ "$@" > '"$OUT"'/$name/build.log 2>&1; rc=$?
    t1=$(date +%s.%N)
    peak=$(cat /sys/fs/cgroup/memory.peak 2>/dev/null || echo null)
    printf "{\"variant\": \"%s\", \"rc\": %d, \"seconds\": %.1f, \"memory_peak_bytes\": %s, \"cap\": \"%s\", \"image\": \"%s\", \"nvcc\": \"%s\"}\n" \
      "$name" $rc $(awk "BEGIN{print $t1-$t0}") $peak '"$CAP"' '"$IMAGE"' "$(nvcc --version | tail -1)" > '"$OUT"'/$name/build.json
    exit $rc' _ "$name" "$script" "$@"
  cat "$F/$OUT/$name/build.json"
}

phase=${1:?usage: build.sh original|plain|swap VARIANT...}; shift
cd "$F"
case $phase in
  original)
    d=$F/$OUT/original; rm -rf "$d"; mkdir -p "$d/keep"
    cmd=(nvcc "${FLAGS[@]}" "${LINK[@]}" -o "$d/gemm_original" --keep --keep-dir "$d/keep" "$SRC")
    printf '%q ' "${cmd[@]}" > "$d/cmd.txt"
    # the step list (nvcc -dryrun prints "#$ step" lines on stderr), then the real build
    container original '"$@" -dryrun > '"$d"'/dryrun.txt 2>&1 && "$@"' "${cmd[@]}"
    ;;
  plain)
    d=$F/$OUT/plain; rm -rf "$d"; mkdir -p "$d"
    cmd=(nvcc "${FLAGS[@]}" "${LINK[@]}" -o "$d/gemm_plain" "$SRC")
    printf '%q ' "${cmd[@]}" > "$d/cmd.txt"
    container plain '"$@"' "${cmd[@]}"
    ;;
  swap)
    for v in "$@"; do
      case $v in
        aa)        ptx=$F/$OUT/original/keep/cutlass_gemm.compute_90a.ptx ;;   # identity swap
        corpus)    ptx=$F/corpus/out/cutlass/gemm_sm90_coop_c1.sm_90a.ptx ;;  # fencecut's input
        relaxed)   ptx=$F/results/place-demo/gemm_sm90_coop_c1.optimize.relaxed.ptx ;;
        defensive) ptx=$F/results/place-demo/gemm_sm90_coop_c1.optimize.defensive.ptx ;;
        *) echo "unknown variant $v" >&2; exit 1 ;;
      esac
      d=$F/$OUT/$v; rm -rf "$d"; mkdir -p "$d"
      cmd=(nvcc "${FLAGS[@]}" "${LINK[@]}" -o "$d/gemm_$v" --keep --keep-dir "$d/keep" "$SRC")
      printf '%q ' "${cmd[@]}" > "$d/cmd.txt"
      # 1. this variant's step list (light: no compilation)
      docker run --rm --memory=1g --memory-swap=1g --userns=host --entrypoint= -u "$(id -u):$(id -g)" \
          -v "$F:$F" -w "$F" "$IMAGE" "${cmd[@]}" -dryrun > "$d/dryrun.txt" 2>&1
      # 2. original's intermediates + the variant PTX; the replay script = env lines + steps from ptxas sm_90a on
      python3 "$F/stress/hw_demo/cutlass/replay.py" --from "$F/$OUT/original" --to "$d" --ptx "$ptx"
      # 3. replay
      container "$v" 'bash -e '"$d"'/replay.sh'
    done
    ;;
  *) echo "unknown phase $phase" >&2; exit 1 ;;
esac
