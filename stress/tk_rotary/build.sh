#!/usr/bin/env bash
# Build the S2 rotary stress binary in the pinned CUDA container, under the shared heavy-job lock and a
# 6 GB container memory cap (CLAUDE.md, laptop memory), then dump its SASS and check its runtime
# dependencies in the worker image.
#
#   stress/tk_rotary/build.sh            # -> build/stress/tk_rotary/{bundle/rotary_stress, *.sass, ldd.txt}
#
# Flags: kernels/common.mk (ARCH=SM90) as corpus/build.py bughunt_targets(), plus -O3 -lineinfo (also in
# common.mk) and the host link flags of common.mk: static cudart (nvcc's default) and -lcuda for
# cuTensorMapEncodeTiled (libcuda is injected into the worker at run time).
set -euo pipefail
F=$(cd "$(dirname "$0")/../.." && pwd)
OUT=build/stress/tk_rotary
IMAGE=nvidia/cuda:13.5.0-devel-ubuntu24.04
WORKER=mrggc/tma-litmus-worker:v1
mkdir -p "$F/$OUT/bundle"

avail=$(free -m | awk '/^Mem:/ {print $7}')
if (( avail < 8000 )); then echo "only ${avail} MB available; wait" >&2; exit 1; fi

DOCKER=(docker run --rm --memory=6g --memory-swap=6g --userns=host --entrypoint= -u "$(id -u):$(id -g)"
        -v "$F:/w" -w /w "$IMAGE")
TK=third_party/thunderkittens
"$F/scripts/heavy.sh" "${DOCKER[@]}" nvcc -gencode=arch=compute_90a,code=sm_90a -std=c++20 -O3 --use_fast_math -lineinfo \
  --expt-extended-lambda --expt-relaxed-constexpr -DNDEBUG -DKITTENS_HOPPER \
  -I$TK/include -I$TK/prototype -I$TK -Istress/tk_rotary -Xptxas=--warn-on-spills -Xcompiler=-Wno-psabi \
  -Xcompiler=-fno-strict-aliasing \
  stress/tk_rotary/rotary_stress.cu -o $OUT/bundle/rotary_stress -L/usr/local/cuda/lib64/stubs -lcuda \
  > "$F/$OUT/build.log" 2>&1 || { tail -40 "$F/$OUT/build.log"; exit 1; }
grep -E "error|ptxas (warning|info)|spill" "$F/$OUT/build.log" | grep -v "#2361" | tail -20 || true

"${DOCKER[@]}" bash -c "cuobjdump -sass $OUT/bundle/rotary_stress > $OUT/rotary_stress.sass"
"${DOCKER[@]}" bash -c "cd $OUT && rm -f *.cubin && cuobjdump -xelf all bundle/rotary_stress >/dev/null &&
  for c in *.cubin; do nvdisasm --print-line-info-inline --print-code \$c > \${c%.cubin}.nvdisasm; done; ls"
docker run --rm --entrypoint= -v "$F/$OUT/bundle:/b:ro" "$WORKER" ldd /b/rotary_stress | tee "$F/$OUT/ldd.txt"
ls -la "$F/$OUT/bundle"; sha256sum "$F/$OUT/bundle/rotary_stress" | tee "$F/$OUT/sha256.txt"
python3 "$F/stress/tk_rotary/sass_check.py" "$F/$OUT/rotary_stress.sass" > "$F/$OUT/sass_check.txt"
grep -E -- "->|IDENTICAL|DIFFERENT|producer poll" "$F/$OUT/sass_check.txt"
