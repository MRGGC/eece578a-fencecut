#!/usr/bin/env bash
# The live run for the demo: fencecut on two real kernels, each command echoed, timed and checked.
#
#   eval/demo.sh [--pause]        # --pause: wait for Enter before each step
#
# Outputs go to $DEMO_OUT (default: a new mktemp -d directory); the path is printed first.
# 1. check   TileLang #2634 (sparse wgmma, no proxy fence): the known issue is found
# 2. repair  the same file under Relaxed (M*): 1 fence, cost 40 = lower bound, every check ok
# 2b. repair the same file under Strict (every writer fences): 10 fences, cost 400 (the M* gap)
# 3. optimize the CUTLASS SM90 cooperative GEMM (--entry device_kernel): 4 fences moved,
#    cost 320 -> 110, exact (a measurement of what M* is worth, never shipped)
# 4. diff    of the CUTLASS input and output
# A step whose result differs from the expected one prints UNEXPECTED and the run goes on; the
# summary at the end lists them (exit 1 if any). Long C++ kernel names are shortened on screen
# only; the logs in the output folder keep them.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PAUSE=0
for a in "$@"; do
  case "$a" in
    --pause) PAUSE=1 ;;
    -h|--help) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $a (use --pause or --help)" >&2; exit 2 ;;
  esac
done

OUT="${DEMO_OUT:-$(mktemp -d -t fencecut-demo.XXXXXX)}"
mkdir -p "$OUT"
[[ -d /opt/cuda/bin && ":$PATH:" != *":/opt/cuda/bin:"* ]] && PATH="/opt/cuda/bin:$PATH"

if [[ -t 1 ]]; then B=$'\e[1m'; C=$'\e[36m'; G=$'\e[32m'; R=$'\e[31m'; N=$'\e[0m'; else B=; C=; G=; R=; N=; fi
FC=.venv/bin/fencecut
CAP=(scripts/capped.sh -m 3G)
TIL=corpus/out/tilelang/issue2634_sparse.sm_90a.ptx
CUT=corpus/out/cutlass/gemm_sm90_coop_c1.sm_90a.ptx
UNEXPECTED=()
# on screen only: the CUTLASS kernel's ~1,200-character mangled name -> a short label
SHORTEN='s/_ZN7cutlass13device_kernel[A-Za-z0-9_]+/cutlass::device_kernel<GemmUniversal<...>>/g'
TIMES=()

step() {   # step N TITLE
  echo
  echo "${B}== Step $1: $2${N}"
  if (( PAUSE )); then read -r -p "   [Enter] " _ </dev/tty || true; fi
}

run() {    # run LOG CMD...: echo the command, run it, tee its output to LOG, time it
  local log="$1"; shift
  echo "${C}\$ $*${N}"
  local t0=$EPOCHREALTIME rc
  set +e
  "$@" 2>&1 | tee "$log" | sed -E "$SHORTEN"
  rc=${PIPESTATUS[0]}
  set -e
  local dt; dt=$(awk -v a="$t0" -v b="$EPOCHREALTIME" 'BEGIN { printf "%.2f", b - a }')
  echo "   (${dt} s, exit $rc)"
  TIMES+=("$(basename "$log" .log): ${dt} s")
  LAST_RC=$rc
}

expect() { # expect WHAT OK? : one line per check, never aborts
  if [[ "$2" == 1 ]]; then echo "   ${G}OK${N}  $1"
  else echo "   ${R}UNEXPECTED${N}: $1"; UNEXPECTED+=("$1"); fi
}
has()   { grep -qF -- "$2" "$1" && echo 1 || echo 0; }        # has LOG TEXT
count() { grep -c -- "$2" "$1" || true; }                      # count LOG REGEX

# ---- step 0: what runs
echo "${B}fencecut $(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml)${N}: PTX-to-PTX checker and minimum-cut placer for fence.proxy.async.shared::cta (sm_90a / sm_100a)"
echo "  kernel A: $TIL"
echo "            TileLang 0.1.14, issue #2634: sparse GEMM, st.shared writes the sparsity metadata, wgmma.mma_async.sp reads it, no proxy fence ($(wc -l <"$TIL") PTX lines)"
echo "  kernel B: $CUT"
echo "            CUTLASS 4.9.0 SM90 TMA warp-specialized cooperative GEMM, cluster 1x1, ships 4 proxy fences in its epilogue ($(wc -l <"$CUT") PTX lines)"
echo "  ptxas:    $(ptxas --version 2>/dev/null | tail -1 || echo 'NOT FOUND')"
echo "  outputs:  $OUT (long C++ kernel names are shortened on screen; the logs keep them)"
if ! systemd-run --user --scope -q -p MemoryMax=64M true 2>/dev/null; then
  echo "  ${R}WARNING${N}: systemd-run --user failed (no user session?): scripts/capped.sh, and so every step, will fail"
fi

# ---- step 1
step 1 "check: is the TileLang #2634 kernel's shared memory ordered before its async reads? (Relaxed = M*)"
run "$OUT/1-check.log" "${CAP[@]}" $FC check "$TIL" --reading relaxed --findings 2
L="$OUT/1-check.log"
expect "exit 0" "$(( LAST_RC == 0 ))"
expect "verdict: relaxed unfenced" "$(has "$L" "verdict   relaxed unfenced")"
expect "36 Relaxed findings, the first a store -> wgmma.mma_async.sp (w->async-r, program order)" \
  "$(( $(has "$L" "relaxed   36 findings") && $(has "$L" "pair w->async-r layer po: wgmma.mma_async.sp") ))"

# ---- step 2
step 2 "repair: add the cheapest fences that close every Relaxed path, then verify (diff, checker rerun, ptxas, SASS)"
run "$OUT/2-repair.log" "${CAP[@]}" $FC repair "$TIL" -o "$OUT/issue2634_sparse.relaxed.ptx" --mode relaxed --verify --ptxas --sass
L="$OUT/2-repair.log"
expect "exit 0" "$(( LAST_RC == 0 ))"
expect "1 fence added, cost 40 static units = lower bound 40 (exact)" \
  "$(has "$L" "1 added; cost 40 static units, lower bound 40 (exact)")"
expect "verify: diff ok, rerun ok (relaxed 0), ptxas ok, sass ok" \
  "$(( $(has "$L" "diff ok; rerun ok (left 0, relaxed 0)") && $(has "$L" "ptxas ok") && $(has "$L" "sass ok") ))"
run "$OUT/2-diff.log" diff -U0 "$TIL" "$OUT/issue2634_sparse.relaxed.ptx"
expect "diff: one inserted line, the fence before line 1472 (the wgmma group)" \
  "$(( LAST_RC == 1 && $(count "$OUT/2-diff.log" '^+[^+]') == 1 && $(has "$OUT/2-diff.log" "+	fence.proxy.async.shared::cta;") ))"

# ---- step 2b
step 2b "repair the same kernel under Strict (every writer fences before its barrier): the M* gap"
run "$OUT/2b-strict.log" "${CAP[@]}" $FC repair "$TIL" -o "$OUT/issue2634_sparse.strict.ptx" --mode strict --verify --ptxas --sass
L="$OUT/2b-strict.log"
expect "exit 0" "$(( LAST_RC == 0 ))"
expect "10 fences added, cost 400 static units = lower bound 400 (exact): 10x the Relaxed repair" \
  "$(has "$L" "10 added; cost 400 static units, lower bound 400 (exact)")"
expect "verify: diff ok, rerun ok, ptxas ok, sass ok" \
  "$(( $(has "$L" "diff ok; rerun ok (left 0, relaxed 0)") && $(has "$L" "ptxas ok") && $(has "$L" "sass ok") ))"

# ---- step 3
step 3 "optimize: remove the 4 fences CUTLASS ships, re-place them on a minimum cut, verify"
run "$OUT/3-optimize.log" "${CAP[@]}" $FC optimize "$CUT" --entry device_kernel -o "$OUT/coop_c1.relaxed.ptx" --mode relaxed --verify --ptxas --sass
L="$OUT/3-optimize.log"
expect "exit 0" "$(( LAST_RC == 0 ))"
expect "4 added, 4 removed; cost 110 static units = lower bound 110 (exact), shipped 320" \
  "$(has "$L" "4 added, 0 kept, 4 removed, 0 pinned; cost 110 static units, lower bound 110 (exact), shipped 320")"
expect "verify: diff ok, rerun ok, async->generic ok, ptxas ok, sass ok" \
  "$(( $(count "$L" '^verify .*diff ok; rerun ok .*async->generic ok; ptxas ok .*sass ok$') == 1 ))"
echo "   note: 'worse strict' is by design: this placement relies on M* and opens Strict findings;"
echo "         optimize --mode relaxed is a measurement of what M* is worth, never shipped (repair is the default)"

# ---- step 4
step 4 "diff: what optimize changed in the CUTLASS PTX"
run "$OUT/4-diff.log" diff -U1 "$CUT" "$OUT/coop_c1.relaxed.ptx"
L="$OUT/4-diff.log"
expect "diff exit 1 (files differ), 8 hunks" "$(( LAST_RC == 1 && $(count "$L" '^@@') == 8 ))"
expect "4 fences commented out, 4 fences inserted" \
  "$(( $(count "$L" '^+.*/\* removed by fencecut: fence.proxy.async.shared::cta; \*/') == 4 \
       && $(count "$L" '^+	fence.proxy.async.shared::cta;$') == 4 ))"

# ---- summary
echo
echo "${B}== Summary${N}"
for t in "${TIMES[@]}"; do echo "   $t"; done
echo "   outputs in $OUT"
if (( ${#UNEXPECTED[@]} )); then
  echo "   ${R}${#UNEXPECTED[@]} UNEXPECTED${N}:"
  for u in "${UNEXPECTED[@]}"; do echo "     - $u"; done
  exit 1
fi
echo "   ${G}all checks OK${N}"
