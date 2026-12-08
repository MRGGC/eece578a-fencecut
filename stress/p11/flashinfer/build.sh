#!/usr/bin/env bash
# Build the C4 stress executables (one per source version) in the pinned CUDA 13.5 container,
# one version at a time, under the shared 2-slot heavy lock and a 6 GB container memory cap (no swap).
#
#   stress/p11/flashinfer/build.sh [before] [main] [patched]      # default: all three
#
# Versions (sources prepared under build/stress/p11/flashinfer/src/<version>/csrc/ by prep_src.py):
#   before  = flashinfer f77a20b (#6138's parent)       -> arm pos
#   main    = flashinfer 5013c18 (== 84eb132, the fix)  -> arms pos_fixed and none
#   patched = main + results/candidate-patches/flashinfer_general.diff -> arm patched
#
# Per version, build/stress/p11/flashinfer/bin/<version>/:
#   msa_stress   the executable (static cudart, static libstdc++/libgcc; glibc of Ubuntu 24.04)
#   msa.cubin    the sm_100a cubin of the FlashInfer translation unit (cuobjdump -xelf of msa.o)
#   msa.sass     cuobjdump -sass of msa.cubin;  msa.nvdisasm: nvdisasm -c -g -hex (line info)
#   build.json   command, seconds, container memory.peak, nvcc version; cmd.txt, build.log
# The FlashInfer TU uses the known-bugs study's flags (corpus/bugs/b2_flashinfer_6138.py) with -arch=sm_100a spelled -gencode arch=compute_100a,code=sm_100a (nvcc 13.5 -c -arch=sm_100a
# also emits a compute_100 PTX that cannot hold tcgen05) and -c; the harness TU
# also carries sm_89 code so that the laptop (RTX 4050) can run the --dry mode.
set -euo pipefail
F=$(cd "$(dirname "$0")/../../.." && pwd)
IMAGE=nvidia/cuda:13.5.0-devel-ubuntu24.04
CAP=${CAP:-6g}
versions=("$@")
[ ${#versions[@]} -eq 0 ] && versions=(before main patched)
for v in "${versions[@]}"; do
  case $v in before|main|patched) ;; *) echo "unknown version $v" >&2; exit 1 ;; esac
  src=build/stress/p11/flashinfer/src/$v
  out=build/stress/p11/flashinfer/bin/$v
  [ -f "$F/$src/csrc/msa_decode_nvfp4_specialized.cu" ] || { echo "missing $src (run prep_src.py)" >&2; exit 1; }
  mkdir -p "$F/$out"
  while (( $(free -m | awk '/^Mem:/{print $7}') < 8000 )); do
    echo "[build.sh] available memory < 8000 MB, waiting" >&2; sleep 30
  done
  cat > "$F/$out/cmd.txt" <<EOF
nvcc -std=c++17 -O3 --expt-relaxed-constexpr -DNDEBUG -lineinfo -w -gencode arch=compute_100a,code=sm_100a -Istress/p11/flashinfer/shim -c $src/csrc/msa_decode_nvfp4_specialized.cu -o $out/msa.o
nvcc -std=c++17 -O3 -lineinfo -w -gencode arch=compute_100a,code=sm_100a -gencode arch=compute_89,code=sm_89 -Istress/p11/flashinfer/shim -DFENCECUT_SOURCE_VERSION="$v" -c stress/p11/flashinfer/harness.cu -o $out/harness.o
nvcc -o $out/msa_stress $out/msa.o $out/harness.o -cudart static -Xcompiler -static-libstdc++ -Xcompiler -static-libgcc
cuobjdump -xelf all $out/msa.o  (in a temp dir) -> $out/msa.cubin ; cuobjdump -sass $out/msa.cubin > $out/msa.sass ; nvdisasm -c -g -hex $out/msa.cubin > $out/msa.nvdisasm
EOF
  "$F/scripts/heavy.sh" docker run --rm --memory="$CAP" --memory-swap="$CAP" --userns=host --entrypoint= \
      -u "$(id -u):$(id -g)" -v "$F:/w" -w /w "$IMAGE" bash -c '
    set -o pipefail
    src=$1; out=$2; v=$3
    t0=$(date +%s.%N)
    {
      nvcc -std=c++17 -O3 --expt-relaxed-constexpr -DNDEBUG -lineinfo -w -gencode arch=compute_100a,code=sm_100a \
          -Istress/p11/flashinfer/shim -c $src/csrc/msa_decode_nvfp4_specialized.cu -o $out/msa.o &&
      nvcc -std=c++17 -O3 -lineinfo -w -gencode arch=compute_100a,code=sm_100a \
          -gencode arch=compute_89,code=sm_89 -Istress/p11/flashinfer/shim \
          "-DFENCECUT_SOURCE_VERSION=\"$v\"" -c stress/p11/flashinfer/harness.cu -o $out/harness.o &&
      nvcc -o $out/msa_stress $out/msa.o $out/harness.o -cudart static \
          -Xcompiler -static-libstdc++ -Xcompiler -static-libgcc &&
      tmp=$(mktemp -d) && (cd $tmp && cuobjdump -xelf all /w/$out/msa.o) &&
      n=$(ls $tmp/*.cubin | wc -l) && [ "$n" = 1 ] && mv $tmp/*.cubin $out/msa.cubin && rmdir $tmp &&
      cuobjdump -sass $out/msa.cubin > $out/msa.sass &&
      nvdisasm -c -g -hex $out/msa.cubin > $out/msa.nvdisasm
    } > $out/build.log 2>&1; rc=$?
    t1=$(date +%s.%N)
    peak=$(cat /sys/fs/cgroup/memory.peak 2>/dev/null || echo null)
    printf "{\"version\": \"%s\", \"rc\": %d, \"seconds\": %.1f, \"memory_peak_bytes\": %s, \"cap\": \"%s\", \"image\": \"%s\", \"nvcc\": \"%s\"}\n" \
      "$v" $rc $(awk "BEGIN{print $t1-$t0}") $peak '"$CAP"' '"$IMAGE"' "$(nvcc --version | tail -1)" > $out/build.json
    exit $rc' _ "$src" "$out" "$v"
  cat "$F/$out/build.json"
done
