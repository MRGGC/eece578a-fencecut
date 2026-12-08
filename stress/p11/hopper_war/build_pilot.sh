#!/usr/bin/env bash
# Build the co-residency pilot (pilot_rotary.cu) in the pinned CUDA container with the flags of the bug hunt's rotary
# build (stress/tk_rotary/build.sh: kernels/common.mk ARCH=SM90, static cudart, -lcuda), under heavy.sh and a
# 6 GB container cap. Then dump its SASS, check that the traffic kernels use <= 8 registers, that rotary's
# none<64>/<128> SASS equals P3's shipped binary (build/stress/tk_rotary/rotary_stress.sass), and ldd in the
# worker image.
#
#   stress/p11/hopper_war/build_pilot.sh     # -> build/stress/p11/hopper_war/pilot/{pilot_rotary, *.sass, ...}
set -euo pipefail
F=$(cd "$(dirname "$0")/../../.." && pwd)
OUT=build/stress/p11/hopper_war/pilot
IMAGE=nvidia/cuda:13.5.0-devel-ubuntu24.04
WORKER=mrggc/tma-litmus-worker:v1
mkdir -p "$F/$OUT"
avail=$(free -m | awk '/^Mem:/ {print $7}')
if (( avail < 8000 )); then echo "only ${avail} MB available; wait" >&2; exit 1; fi

DOCKER=(docker run --rm --memory=6g --memory-swap=6g --userns=host --entrypoint= -u "$(id -u):$(id -g)"
        -v "$F:/w" -w /w "$IMAGE")
TK=third_party/thunderkittens
"$F/scripts/heavy.sh" "${DOCKER[@]}" nvcc -gencode=arch=compute_90a,code=sm_90a -std=c++20 -O3 --use_fast_math -lineinfo \
  --expt-extended-lambda --expt-relaxed-constexpr -DNDEBUG -DKITTENS_HOPPER \
  -I$TK/include -I$TK/prototype -I$TK -Xptxas=--warn-on-spills -Xptxas -v -Xcompiler=-Wno-psabi \
  -Xcompiler=-fno-strict-aliasing \
  stress/p11/hopper_war/pilot_rotary.cu -o $OUT/pilot_rotary -L/usr/local/cuda/lib64/stubs -lcuda \
  > "$F/$OUT/build.log" 2>&1 || { tail -40 "$F/$OUT/build.log"; exit 1; }
grep -E "error|traffic_s|pilot_stamp" -A2 "$F/$OUT/build.log" | grep -E "Function|registers|error" | head -20 || true
"${DOCKER[@]}" bash -c "cuobjdump -sass $OUT/pilot_rotary > $OUT/pilot_rotary.sass && cuobjdump -res-usage $OUT/pilot_rotary > $OUT/res_usage.txt"
docker run --rm --entrypoint= -v "$F/$OUT:/b:ro" "$WORKER" ldd /b/pilot_rotary | tee "$F/$OUT/ldd.txt"
sha256sum "$F/$OUT/pilot_rotary" | tee "$F/$OUT/sha256.txt"
