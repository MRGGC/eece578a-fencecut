#!/usr/bin/env bash
# Build the J1 cubins other than #3529 (build3529.py) and the pilot (build_pilot.sh):
#   twin/war_ldsm.cubin   the war_ldsm twin, 8 kernels (local nvcc 13.5, sm_90a)
#   twin/traffic.cubin    condition X's traffic_s (traffic.cuh), checked <= 8 registers by sass_twin.py
#   litmus/build/sm_90a/{war,util}.cubin   CPSC 521's war family (the known-weak anchor), rebuilt read-only from
#                         the tma-litmus tree in the pinned container with its Makefile flags; sass_twin.py checks
#                         they are byte-identical to tma-litmus/build/manifest.json.
# Every compile runs under heavy.sh and a 6 GB cap.
set -euo pipefail
F=$(cd "$(dirname "$0")/../../.." && pwd)
H=$F/stress/p11/hopper_war
B=$F/build/stress/p11/hopper_war
L=$(cd "$F/../../../CPSC_521/project/tma-litmus" && pwd)
mkdir -p "$B/twin" "$B/litmus/build/sm_90a"
avail=$(free -m | awk '/^Mem:/ {print $7}')
if (( avail < 8000 )); then echo "only ${avail} MB available; wait" >&2; exit 1; fi
CAP=("$F/scripts/heavy.sh" "$F/scripts/capped.sh" -m 6G)
FLAGS=(-cubin -O3 -std=c++17 -lineinfo -gencode arch=compute_90a,code=sm_90a -Xptxas -v)
for k in war_ldsm traffic; do
  "${CAP[@]}" nvcc "${FLAGS[@]}" -o "$B/twin/$k.cubin" "$H/$k.cu" > "$B/twin/$k.ptxas.log" 2>&1 \
    || { cat "$B/twin/$k.ptxas.log"; exit 1; }
  cuobjdump -sass "$B/twin/$k.cubin" > "$B/twin/$k.sass"
done
nvcc --version | tail -2 > "$B/twin/nvcc_version.txt"
grep -E "registers" "$B/twin/"*.ptxas.log | sed 's/^.*twin\///' | sort | uniq -c

IMAGE=nvidia/cuda:13.5.0-devel-ubuntu24.04
for k in war util; do
  "$F/scripts/heavy.sh" docker run --rm --memory=6g --memory-swap=6g --userns=host --entrypoint= -u "$(id -u):$(id -g)" \
    -v "$L:/w:ro" -v "$B/litmus/build/sm_90a:/out" -w /w "$IMAGE" \
    nvcc -arch=sm_90a -cubin -O3 -lineinfo -std=c++17 -Iinclude -Xptxas -v -o "/out/$k.cubin" "kernels/$k.cu" \
    > "$B/litmus/build/sm_90a/$k.ptxas.log" 2>&1 || { tail -20 "$B/litmus/build/sm_90a/$k.ptxas.log"; exit 1; }
done
sha256sum "$B/twin/"*.cubin "$B/litmus/build/sm_90a/"*.cubin
