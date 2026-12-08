#!/usr/bin/env bash
# Build the ex77_empty stress binary for sm_100a in the pinned CUDA 13.5 container, one variant at a
# time, under the shared 2-slot heavy lock and a 6 GB container memory cap (no swap).
#
#   stress/ex77_empty/build.sh none fenced        # -> build/stress/ex77_empty/<variant>/ex77_empty (individual)
#   PERSISTENT=1 stress/ex77_empty/build.sh none  # -> build/stress/ex77_empty/<variant>_persistent/ (persistent)
#
# Writes build/stress/ex77_empty/<variant>/build.json (command, seconds, container memory.peak).
set -euo pipefail
F=$(cd "$(dirname "$0")/../.." && pwd)
IMAGE=nvidia/cuda:13.5.0-devel-ubuntu24.04
CAP=${CAP:-6g}
PERSISTENT=${PERSISTENT:-0}
suffix=$([ "$PERSISTENT" = 1 ] && echo _persistent || true)
CUT=third_party/cutlass
for variant in "$@"; do
  case $variant in
    none)   overlay=() ;;
    fenced) overlay=(-Istress/ex77_empty/overlay_fenced) ;;
    *) echo "unknown variant $variant" >&2; exit 1 ;;
  esac
  out=build/stress/ex77_empty/$variant$suffix
  mkdir -p "$F/$out"
  while (( $(free -m | awk '/^Mem:/{print $7}') < 8000 )); do
    echo "[build.sh] available memory < 8000 MB, waiting" >&2; sleep 30
  done
  cmd=(nvcc -arch=sm_100a -O3 -std=c++17 -lineinfo --threads 1
       --expt-relaxed-constexpr -DNDEBUG --use_fast_math -ftemplate-backtrace-limit=0
       "-DEX77_VARIANT=\"$variant\"" -DEX77_PERSISTENT=$PERSISTENT
       "${overlay[@]}" -I$CUT/examples/77_blackwell_fmha -I$CUT/include -I$CUT/tools/util/include
       -I$CUT/examples/common
       stress/ex77_empty/ex77_empty.cu -o "$out/ex77_empty")
  printf '%q ' "${cmd[@]}" > "$F/$out/cmd.txt"
  "$F/scripts/heavy.sh" docker run --rm --memory="$CAP" --memory-swap="$CAP" --userns=host --entrypoint= \
      -u "$(id -u):$(id -g)" -v "$F:/w" -w /w "$IMAGE" bash -c '
    t0=$(date +%s.%N)
    "$@" > '"$out"'/build.log 2>&1; rc=$?
    t1=$(date +%s.%N)
    peak=$(cat /sys/fs/cgroup/memory.peak 2>/dev/null || echo null)
    printf "{\"variant\": \"%s\", \"persistent\": %s, \"rc\": %d, \"seconds\": %.1f, \"memory_peak_bytes\": %s, \"cap\": \"%s\", \"image\": \"%s\", \"nvcc\": \"%s\"}\n" \
      '"$variant"' '"$PERSISTENT"' $rc $(awk "BEGIN{print $t1-$t0}") $peak '"$CAP"' '"$IMAGE"' "$(nvcc --version | tail -1)" > '"$out"'/build.json
    exit $rc' _ "${cmd[@]}"
  cat "$F/$out/build.json"
done
