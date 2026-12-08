#!/usr/bin/env bash
# Regenerate fencecut's results from the shipped corpus and raw GPU data (run ./setup.sh first).
#
#   ./reproduce.sh                 # the default stages: static profiled bugs hw tests (about 2 h, CPU only)
#   ./reproduce.sh hw profiled     # only the named stages, in the order given
#   ./reproduce.sh --list          # the stages, what they write, and their cost
#   ./reproduce.sh --dry-run ...   # print the commands without running them
#   ./reproduce.sh corpus          # opt-in: rebuild the PTX corpus from source, compare with the shipped one
#   ./reproduce.sh gpu [--studies litmus,production,profiled,timing,candidates] [--yes]
#                                  # opt-in: resubmit the shipped job bundles on Runpod (costs money)
#
# Every heavy step runs through scripts/heavy.sh (at most two at once) and scripts/capped.sh (a memory
# cap, no swap). Logs: build/reproduce/<stage>.log. Outputs that hold run times or absolute paths
# differ from the tracked copies in those fields only; `git status results/` shows what changed.
set -euo pipefail
SELF=$(realpath "$0")
cd "$(dirname "$SELF")"
ROOT=$PWD
export TMA_LITMUS=${TMA_LITMUS:-$ROOT/third_party/tma-litmus}
export PYTHONDONTWRITEBYTECODE=1

PY=.venv/bin/python
FC=.venv/bin/fencecut
H=scripts/heavy.sh
C=scripts/capped.sh
R=results/raw/runpod
LOGS=build/reproduce
DEFAULT_STAGES=(static profiled bugs hw tests)

DRY=0 YES=0 STUDIES=litmus,production,profiled,timing,candidates
stages=()
while (($#)); do
    case $1 in
        --list) sed -n '/^# Stages$/,/^# End of stages$/p' "$SELF" | sed 's/^# \{0,1\}//'; exit 0 ;;
        --dry-run) DRY=1 ;;
        --yes) YES=1 ;;
        --studies) STUDIES=${2:?--studies needs a list, e.g. litmus,timing}; shift ;;
        --studies=*) STUDIES=${1#*=} ;;
        -h|--help) sed -n '2,14p' "$SELF" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*) echo "unknown option: $1" >&2; exit 2 ;;
        *) stages+=("$1") ;;
    esac
    shift
done
((${#stages[@]})) || stages=("${DEFAULT_STAGES[@]}")

# Stages
#   static  The 872-kernel corpus: graph and site gates, the checker, async->generic warnings,
#           the litmus oracle and re-placement, the placer gate (every kernel x repair/optimize x 6 modes,
#           with ptxas and the SASS check), the static tables, the demo placements.
#           Writes results/{corpus-inventory,graph-stats,sites-check,checker*,async-generic,litmus-oracle,
#           litmus-replace*,place*,count-study}.*, results/fig2_none.*, results/place-demo/, results/worked/.
#           About 75 min (the placer gate alone 50 min; ex77 takes 27 of them), at most 6 GB.
#   profiled  Profiled weights: placements weighted by the measured profiles, dynamic fence counts,
#           counter checks, and the hardware reports (bit-exact, measured = predicted) from the raw data.
#           Writes results/profiled-*. About 2 min.
#   bugs    The 13 known bugs: per-site scoring before and after their fixes (recall), the changes each
#           fix makes, the checker on current releases and merged fixes, the triage and precision tables.
#           Writes results/known-bugs-*. About 40 min, at most 6 GB.
#   hw      Hardware tables from the raw GPU data: litmus tests, production kernels, timing (with plots),
#           the new bug candidates' scores; checks the frozen pre-registrations.
#           Writes results/{litmus-hw,production-hw,timing,candidates-score}*. About 1 min.
#   tests   The unit tests (pytest), about 4 min.
#   corpus  Opt-in. Rebuild the PTX corpus from source (nvcc 13.5, Triton 3.9.0, TileLang; needs
#           ./setup.sh --full and >= 16 GB of RAM for CUTLASS example 88) into build/reproduce/corpus,
#           compare it with the shipped corpus (equal apart from source paths in `.file` lines),
#           and rerun the A/A ptxas check (results/check_ptxas.json). About 40 min.
#   gpu     Opt-in. Resubmit the shipped job bundles (byte for byte what ran) on Runpod and write the
#           tables of the new jobs to results/rerun/. Needs RUNPOD_API_KEY and your own H100 and B200
#           serverless endpoints in runpod/endpoints.json, on the public worker image
#           docker.io/mrggc/tma-litmus-worker:v1 (source: runpod/worker/). Studies and cost: see gpu_plan.
# End of stages

mkdir -p "$LOGS"
q() { printf '%q ' "$@"; }
run() {     # run CMD...: echo it, then run it (unless --dry-run)
    echo "+ $(q "$@")"
    ((DRY)) || "$@"
}
heavy() { run $H $C "$@"; }          # heavy "-m 6G" CMD...: a heavy slot and a memory cap
heavy_ok() { echo "+ free -m"; ((DRY)) || free -m | sed -n 2p; }

require() {     # require WHAT PATH...: inputs made by ./setup.sh or an earlier stage
    local what=$1 p; shift
    for p in "$@"; do
        [[ -e $p ]] || { echo "missing $p: run $what first" >&2; ((DRY)) || exit 1; }
    done
}

# ---- static ---------------------------------------------------------------------------------
stage_static() {
    require ./setup.sh corpus/out "$TMA_LITMUS"
    echo "+ $PY corpus/inventory.py --json results/corpus-inventory.json > results/corpus-inventory.txt"
    ((DRY)) || $PY corpus/inventory.py --json results/corpus-inventory.json > results/corpus-inventory.txt
    run $C -m 3G $PY scripts/check_graph.py                         # -> results/graph-stats.json (the checker's pair gate)
    heavy_ok; heavy -m 3G $PY scripts/check_sites.py                # -> results/sites-check.json
    run $FC graph corpus/out/synthetic/fig2_none.sm_90a.ptx --entry fig2 --stats \
        --dot results/fig2_none.dot --png results/fig2_none.png
    heavy -m 3G $PY scripts/check_corpus.py                         # -> results/checker{.jsonl,-signatures.json,-summary.json}
    heavy -m 3G $PY scripts/async_generic_corpus.py                 # -> results/async-generic.json
    run $C -m 3G $PY scripts/litmus_oracle.py                       # -> results/litmus-oracle.{json,md}
    heavy -m 3G $PY scripts/litmus_replace.py                       # -> results/litmus-replace{.json,.md,/}
    # the placer gate: every kernel x repair/optimize x the 6 modes of the paper (strict-unweighted, a 7th, on a subset below)
    heavy_ok; heavy -m 6G $PY scripts/check_place.py --ptxas --sass \
        --modes relaxed strict defensive unweighted at-use at-use+hoist   # -> results/place{.jsonl,-files.jsonl,-summary.json}
    heavy -m 6G $PY scripts/check_place.py --ptxas --sass --modes strict-unweighted \
        --out results/place-strict-unweighted.jsonl \
        --files 'litmus/*' 'synthetic/*' 'tilelang/*' 'triton/*' 'bughunt/*' 'cutlass/cutlass_ex49*' \
                'cutlass/cutlass_ex52*' 'cutlass/cutlass_ex55*' 'cutlass/cutlass_ex71*' 'cutlass/gemm_*'
    run $PY eval/static.py                                          # -> results/place-table.md, results/count-study.{md,json}

    # The placements shown in the demo and the worked examples (results/place-demo/, results/worked/)
    local D=results/place-demo m a
    to() { local log=$1; shift; echo "+ $(q "$@") > $log 2>&1"; ((DRY)) || "$@" > "$log" 2>&1; }
    to $D/issue2634_sparse.relaxed.log $C -m 4G $FC repair corpus/out/tilelang/issue2634_sparse.sm_90a.ptx \
        -o $D/issue2634_sparse.relaxed.ptx --mode relaxed --verify --ptxas --sass
    to $D/fa_fwd_sm100.relaxed.log $C -m 4G $FC repair corpus/out/tilelang/fa_fwd.sm_100a.ptx \
        -o $D/fa_fwd.sm_100a.relaxed.ptx --mode relaxed --verify --ptxas --sass
    to $D/tk_rotary.relaxed.log $C -m 4G $FC repair corpus/out/bughunt/tk_rotary.sm_90a.ptx \
        -o $D/tk_rotary.relaxed.ptx --mode relaxed --verify --ptxas --sass
    for m in relaxed strict defensive; do
        to $D/coop_c1.optimize.$m.log $C -m 3G $FC optimize corpus/out/cutlass/gemm_sm90_coop_c1.sm_90a.ptx \
            -o $D/gemm_sm90_coop_c1.optimize.$m.ptx --mode $m --verify --ptxas --sass
    done
    to $D/ex52.relaxed.log $H $C -m 4G $FC repair corpus/out/cutlass/cutlass_ex52.sm_90a.ptx \
        -o $D/cutlass_ex52.relaxed.ptx --mode relaxed --verify --ptxas --sass
    to $D/ex77.relaxed.log $H $C -m 6G $FC repair corpus/out/cutlass/cutlass_ex77.sm_100a.ptx \
        -o $D/cutlass_ex77.relaxed.ptx --mode relaxed --verify
    to $D/ex77.relaxed.ptxas.log $H $C -m 6G $FC repair corpus/out/cutlass/cutlass_ex77.sm_100a.ptx \
        -o $D/cutlass_ex77.relaxed.ptx --mode relaxed --verify --ptxas --sass
    for a in sm_90a sm_100a; do
        for m in relaxed strict at-use; do
            to results/worked/fig2_none.$a.$m.log $FC repair corpus/out/synthetic/fig2_none.$a.ptx \
                -o results/worked/fig2_none.$a.$m.ptx --mode $m --verify --ptxas --sass
        done
    done
}

# ---- profiled -------------------------------------------------------------------------------
PROF_HW=($R/68ac9282-ada5-477a-abcb-83d1957ab35d-u2.json $R/74c06d66-f8c1-47e0-96ed-bd220d33edfb-u1.json)   # h100, b200
PROF_FU=($R/27e6ddd7-384c-4d43-bf33-a636a243add2-u2.json $R/890852cd-0b59-4c85-ba3e-fe0ea367ee7b-u2.json)

profiles_guard() {    # the profiles are tied to the exact PTX they were measured on
    run $PY - <<'EOF'
import glob, hashlib, json, pathlib, sys
bad = []
for m in sorted(glob.glob("results/p7-profiles/*/*/MAP.json")):
    raw = json.load(open(m)); key = "/".join(m.split("/")[2:4])
    want = raw["sha256"] if raw["declared"] == "added" else \
        json.load(open(f"results/p7-kept/{raw['sha256']}.json"))["base_sha256"]
    if hashlib.sha256(pathlib.Path(f"corpus/out/{key}.ptx").read_bytes()).hexdigest() != want:
        bad.append(key)
sys.exit(f"corpus/out differs from the PTX the profiles were taken on: {bad}" if bad else 0)
EOF
}

stage_profiled() {
    require ./setup.sh corpus/out "${PROF_HW[@]}" "${PROF_FU[@]}"
    profiles_guard
    heavy -m 6G $PY scripts/p7_place.py --ptxas --save build/p7/outputs   # -> results/profiled-place{.jsonl,-summary.json}
    run $PY eval/dynamic.py                                     # -> results/profiled-dynamic.{md,json}, results/profiled-plots/
    run $PY eval/p7_r2_report.py "${PROF_HW[@]}"                # -> results/profiled-hw.{md,json}, results/p7-atf/
    run $PY eval/p7_fu_report.py "${PROF_FU[@]}"                # -> results/profiled-hw-followup.{md,json}, results/p7-fu/
    run $C -m 4G $PY eval/p7_counters.py                        # -> results/profiled-counters.{md,json} (after p7_fu_report)
}

# ---- bugs -----------------------------------------------------------------------------------
BUGS=(a1_tilelang_2634 a4_cutlass_3721 a5_fa3_3009 a6_tilelang_3446 b1_triton_7262 b2_flashinfer_6138
      b4_tilelang_1850 b5_flashinfer_7428 b6_triton_6405 h1_torchao_4278 h2_fbgemm_hstu_5637 h3_deepep_642)
# (b3_trtllm_17621, the 13th, is scored cells only, one entry at a time: the full scorer needs > 9 GB on it)
MERGED_AFTERS=(a1_tilelang_2634 b1_triton_7262 b2_flashinfer_6138 b3_trtllm_17621 b4_tilelang_1850
               b5_flashinfer_7428 b6_triton_6405 h1_torchao_4278 h2_fbgemm_hstu_5637 h3_deepep_642)

# The known-bugs pre-registration (results/p8-prereg.md) hashes the checker's code. One hashed file changed
# after every result: fencecut/cli.py's help text (deviation D5). Exactly that change is accepted.
CLI_SHA=704600679fbe1bebcb5c607b34eba9bad1fdaaa41fb6949dc28a46d6cf9e43d3
verify_bugs_prereg() {
    echo "+ $PY eval/prereg.py verify results/p8-prereg.md"
    ((DRY)) && return 0
    local out rc=0
    out=$($PY eval/prereg.py verify results/p8-prereg.md) || rc=$?
    echo "$out"
    ((rc == 0)) && return 0
    if [[ $(grep -c '^CHANGED' <<< "$out") == 1 ]] && grep -q "^CHANGED fencecut/cli.py: ${CLI_SHA:0:12} " <<< "$out" &&
        [[ $(sha256sum fencecut/cli.py | cut -c1-64) == "$CLI_SHA" ]]; then
        echo "the one change is deviation D5 in results/p8-prereg.md (help text only)"
        return 0
    fi
    echo "files changed since the freeze that no deviation covers" >&2
    return 1
}

stage_bugs() {
    require ./setup.sh corpus/out/bugs
    require "the static stage" results/graph-stats.json
    run $PY corpus/build_bugs.py records
    verify_bugs_prereg                                          # the frozen predictions and their inputs
    run $PY corpus/build_bugs.py gate                           # the before/after pair gates
    heavy_ok
    heavy -m 6G $PY eval/bugcorpus.py --repair --ids "${BUGS[@]}" --out build/bugs/score-partA
    heavy -m 6G $PY eval/p8_cells_streaming.py b3_trtllm_17621 build/bugs/score-partB-cells-sm_90a sm_90a
    heavy -m 6G $PY eval/p8_cells_streaming.py b3_trtllm_17621 build/bugs/score-partB-cells-sm_100a sm_100a
    run $PY eval/p8_merge.py results/known-bugs-recall build/bugs/score-partA.json \
        build/bugs/score-partB-cells-sm_90a.json build/bugs/score-partB-cells-sm_100a.json   # -> results/known-bugs-recall.{md,json}
    echo "+ $H $C -m 6G $PY eval/p8_changes_seen.py ${BUGS[*]} > results/known-bugs-changes-seen.md"
    ((DRY)) || $H $C -m 6G $PY eval/p8_changes_seen.py "${BUGS[@]}" > results/known-bugs-changes-seen.md
    local afters=() b
    for b in "${MERGED_AFTERS[@]}"; do afters+=(corpus/out/bugs/$b/after.*.ptx); done
    heavy -m 6G $PY eval/precision.py --block after-builds --ptx "${afters[@]}"   # -> results/known-bugs-checker-after*
    # the checker on the current releases (34 real-code PTX files); check_corpus writes its fixed-name
    # siblings next to --out, so it writes to a temp dir and the three files are copied
    local t; t=$(mktemp -d)
    heavy -m 6G $PY scripts/check_corpus.py --out "$t/checker.jsonl" \
        corpus/out/bughunt/*.ptx corpus/out/cutlass/*.ptx corpus/out/triton/*.ptx corpus/out/tilelang/*.ptx
    for f in checker.jsonl checker-signatures.json checker-summary.json; do
        run cp "$t/$f" "results/known-bugs-$f"
    done
    rm -rf "$t"
    run $PY scripts/p8_build_triage.py                          # hand verdicts -> results/known-bugs-triage.json
    run $PY scripts/p8_build_triage_after.py                    # -> results/known-bugs-triage-after.json
    run $PY eval/precision.py --check --md                      # coverage gate -> results/known-bugs-precision.md
}

# ---- hw -------------------------------------------------------------------------------------
LITMUS_JOBS=($R/b254dddd-86e1-43d0-a1aa-4f39104d1ca9-u1 $R/1cc33324-74db-47f1-81bd-9ef7dcc3b176-u2   # h100 s710, s730
          $R/f5e4005a-5db8-448c-8ed5-fe566865aa7a-u2)                                            # b200 s750
PROD_JOBS=($R/4efa9ac6-9514-4045-8945-1d8c3c773c8c-u1 $R/e13cc155-02ca-4a44-99a1-cf50f80f5e70-u2    # H100, B200
         $R/cb63f262-eb90-4577-a592-54156ab1bfe6-u1 $R/26c5ad4e-e0c4-4d53-b7c5-44a2f82a4ddc-u2)   # ex88, follow-up
TIMING_JOBS=($R/4d15ff67-8bf6-4643-a497-8fe3150b7780-u1 $R/cf2e18f3-7434-4a83-a81c-ce4345404b5d-u1    # GEMMs, H100 x3
         $R/4a65ff5d-8636-4887-910c-e2a3e48194f9-u2
         $R/54471545-7a2c-4b11-ba96-563fa7d91e81-u2 $R/89722684-1f38-4bcd-b11c-988c41a6c42a-u1    # Triton/TileLang/Fig. 2, H100 x4
         $R/a4dea5ea-ebc0-40f6-a012-94db13512475-u1 $R/6969965b-dedf-4a26-b068-d1bf914df386-u2
         $R/8caa9089-75ed-4661-911c-110b9ee8fbb9-u2 $R/f5522357-5df4-4cf3-b550-b2edf21363b3-u2)   # B200 x2
CAND_J1=$R/12276793-f2d7-4b80-a9d7-a31346a7ea52-u2
CAND_J2=$R/26a34789-4375-46f3-869e-224de9af9cf7-u1
CAND_J3=$R/1196dcac-bc00-47e6-8546-7b8fd5f173aa-u1

stage_hw() {
    require ./setup.sh "${LITMUS_JOBS[@]}" "${PROD_JOBS[@]}" "${TIMING_JOBS[@]}" $CAND_J1 $CAND_J2 $CAND_J3 \
        build/p6a/plan.json build/p6a/dedupe.json build/jobs/p6a_h100/build/registry.json build/p9/bin
    require "the profiled stage" results/profiled-plots/profiled-plot-a.csv
    run $C -m 4G $PY scripts/p6a_pair_twins.py              # -> results/litmus-hw-pair-twins.json (read by p6a_analyze)
    run $PY eval/p6a_analyze.py "${LITMUS_JOBS[@]}"         # -> results/litmus-hw.{md,json}
    run $PY eval/p6_report.py "${PROD_JOBS[@]}"             # -> results/production-hw.{md,json}
    run $PY eval/prereg.py verify results/p9-prereg.md      # the frozen timing rules and their 104 inputs
    run $PY eval/p9_timing.py --predictions                 # -> results/p9-predictions.{md,json}
    run $C -m 3G $PY eval/p9_timing.py "${TIMING_JOBS[@]}" --prereg-config results/p9-prereg-config.json \
        --out results/timing --plots-dir results/timing-plots   # -> results/timing.{md,json}, the CSVs in results/timing-plots/
    run $PY eval/p9_plots.py --csv-dir results/timing-plots \
        --p7-plot-a results/profiled-plots/profiled-plot-a.csv  # -> the PNGs in results/timing-plots/
    run $PY eval/p11_score.py hopper $CAND_J1/result.json --md results/candidates-score-hopper-war.md
    run $PY eval/p11_score.py flashinfer $CAND_J2/result.json --md results/candidates-score-flashinfer-pilot.md
    run $PY eval/p11_score.py flashinfer $CAND_J2/result.json $CAND_J3/result.json --md results/candidates-score-flashinfer.md
}

# ---- tests ----------------------------------------------------------------------------------
stage_tests() {
    # Deselected (they pass on the author's machine): two tests compare paths recorded there with this
    # checkout's; one compares a re-assembled Triton cubin byte for byte with the shipped one, whose embedded
    # source path was rewritten for release (padded to keep its length), so only that path differs and the
    # SASS is identical; and five check the timing-bundle builder on its intermediates (build/p9/*,
    # build/jobs/p7_parts), which are not shipped; the bundles they made are, and the hw stage checks their
    # pre-registered hashes.
    heavy -m 4G $PY -m pytest -q -p no:cacheprovider \
        --deselect tests/test_srcloc.py::test_litmus_war_knob_reads_untagged \
        --deselect tests/test_triton_launcher.py::test_aa_gate_byte_identical \
        --deselect tests/test_p9_gemm.py::test_build_json_if_built \
        --deselect tests/test_p9_jobs.py::test_bundle_build \
        --deselect tests/test_p9_jobs.py::test_bundle_controls_only_and_subset \
        --deselect tests/test_p9_jobs.py::test_bundle_refusals \
        --deselect tests/test_p9_jobs.py::test_bundle_dry_run_end_to_end \
        --deselect tests/test_p9_variants.py::test_manifest_schema
}

# ---- corpus (opt-in) ------------------------------------------------------------------------
stage_corpus() {
    require "./setup.sh --full" third_party/cutlass third_party/venvs/tilelang-0.1.16 third_party/bugs "$TMA_LITMUS"
    local shipped=build/reproduce/corpus-shipped rebuilt=build/reproduce/corpus
    # corpus/build.py and the generators write to corpus/out: the shipped corpus moves aside meanwhile
    # and comes back at the end, so every other stage keeps using the PTX the results were made from.
    if [[ -d $shipped ]]; then      # an earlier run was killed before it put the shipped corpus back
        run rm -rf corpus/out.partial
        [[ -d corpus/out ]] && run mv corpus/out corpus/out.partial
        run mv $shipped corpus/out
    fi
    run rm -rf $rebuilt
    run mv corpus/out $shipped
    ((DRY)) || trap 'rm -rf corpus/out.partial; [[ -d corpus/out ]] && mv corpus/out corpus/out.partial; mv '"$shipped"' corpus/out' EXIT
    heavy_ok
    run python3 corpus/build.py litmus synthetic bughunt
    run python3 corpus/build.py cutlass_ex49 cutlass_ex52 cutlass_ex55 cutlass_ex71 cutlass_ex77 \
        gemm_sm90_coop_c1 gemm_sm90_coop_c2 gemm_sm90_pingpong_c1 gemm_sm100_1sm_c1 gemm_sm100_2sm_c2
    local avail; avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
    if ((avail >= 16)); then
        run env CORPUS_MEM=12G python3 corpus/build.py cutlass_ex88     # cicc peaks near 11 GB
    else
        echo "skipping CUTLASS example 88: its cicc needs about 11 GB, and only ${avail} GB are available"
    fi
    run $C $PY corpus/triton_gen.py
    run $C third_party/venvs/tilelang-0.1.16/bin/python corpus/tilelang_gen.py
    run $C third_party/venvs/tilelang-0.1.14/bin/python corpus/tilelang_gen.py
    run $PY corpus/build_bugs.py build
    heavy_ok
    run $H $PY scripts/check_ptxas.py                       # A/A: re-assembled PTX gives the producer's SASS
    run mv corpus/out $rebuilt
    run mv $shipped corpus/out
    ((DRY)) || trap - EXIT
    run $PY - $rebuilt corpus/out <<'EOF'
import pathlib, re, sys
new, old = map(pathlib.Path, sys.argv[1:3])
FILE = re.compile(rb"^\s*\.file\s")       # source paths: the only lines that depend on where things live
same = paths = 0; differ = []; missing = []
for p in sorted(old.rglob("*.ptx")):
    q = new / p.relative_to(old)
    if not q.exists():
        missing.append(str(p.relative_to(old))); continue
    a, b = p.read_bytes(), q.read_bytes()
    if a == b: same += 1
    elif [l for l in a.splitlines() if not FILE.match(l)] == [l for l in b.splitlines() if not FILE.match(l)]: paths += 1
    else: differ.append(str(p.relative_to(old)))
print(f"rebuilt corpus vs shipped: {same} identical, {paths} identical apart from .file paths, "
      f"{len(differ)} different, {len(missing)} not rebuilt")
for d in differ: print("  different:", d)
for m in missing: print("  not rebuilt:", m)
sys.exit(1 if differ else 0)
EOF
}

# ---- gpu (opt-in) ---------------------------------------------------------------------------
# name | gpu | bundle | timeout | command. One block per study; the jobs of a line group run together
# (as they did originally, so that replicates land on different GPUs). Costs from the ledger.
gpu_plan() {
    case $1 in
    litmus) cat <<'EOF'   # litmus tests re-placed: 2 H100 seeds + 1 B200 seed; was $1.14 (worst case $3.22)
p6a-h100-s710|h100|build/jobs/p6a_h100|480|python3 p6a_job.py --config configs/p6a_h100_s710.json --gate configs/p6a_h100_gate_s710.json --out out --deadline 470
p6a-h100-s730|h100|build/jobs/p6a_h100|480|python3 p6a_job.py --config configs/p6a_h100_s730.json --gate configs/p6a_h100_gate_s730.json --out out --deadline 470
p6a-b200-s750|b200|build/jobs/p6a_b200|360|python3 p6a_job.py --config configs/p6a_b200_s750.json --gate configs/p6a_b200_gate_s750.json --out out --deadline 350
EOF
    ;;
    production) cat <<'EOF'   # production kernels; was $1.43 (worst case $4.05)
p6-h100|h100|build/jobs/p6_h100|475|python3 run_all.py --out out
p6-b200|b200|build/jobs/p6_b200|475|python3 run_all.py --out out
p6-h100-ex88|h100|build/jobs/p6_h100_ex88|385|python3 run_all.py --out out
p6-h100-followup|h100|build/jobs/p6_h100_followup|300|python3 run_all.py --out out
EOF
    ;;
    profiled) cat <<'EOF'   # profiled weights: bit-exact, measured = predicted, and the follow-up; was $0.56 (worst case $3.77)
p7r2-h100|h100|build/jobs/p7r2_h100|444|python3 run_all.py --out out
p7r2-b200|b200|build/jobs/p7r2_b200|479|python3 run_all.py --out out
p7fu-h100|h100|build/jobs/p7fu_h100|220|python3 run_all.py --out out
p7fu-b200|b200|build/jobs/p7fu_b200|120|python3 run_all.py --out out
EOF
    ;;
    timing) cat <<'EOF'   # timing: 3 + 4 H100 jobs and 2 B200 jobs, order seeds in the bundles; was $4.07 (worst case $8.84)
p9-main-g-h100-1|h100|build/jobs/p9/p9-main-g-h100-1|394|python3 -m hw.p9.run_job --job job.json --out out
p9-main-g-h100-2|h100|build/jobs/p9/p9-main-g-h100-2|394|python3 -m hw.p9.run_job --job job.json --out out
p9-main-g-h100-3|h100|build/jobs/p9/p9-main-g-h100-3|394|python3 -m hw.p9.run_job --job job.json --out out
p9-main-t-h100-1|h100|build/jobs/p9/p9-main-t-h100-1|377|python3 -m hw.p9.run_job --job job.json --out out
p9-main-t-h100-2|h100|build/jobs/p9/p9-main-t-h100-2|377|python3 -m hw.p9.run_job --job job.json --out out
p9-main-t-h100-3|h100|build/jobs/p9/p9-main-t-h100-3|377|python3 -m hw.p9.run_job --job job.json --out out
p9-main-t-h100-4|h100|build/jobs/p9/p9-main-t-h100-4|377|python3 -m hw.p9.run_job --job job.json --out out
p9-main-b200-1|b200|build/jobs/p9/p9-main-b200-1|480|python3 -m hw.p9.run_job --job job.json --out out
p9-main-b200-2|b200|build/jobs/p9/p9-main-b200-2|480|python3 -m hw.p9.run_job --job job.json --out out
EOF
    ;;
    candidates) cat <<'EOF'   # new bug candidates: Hopper WAR twin (J1), FlashInfer pilot (J2) and main (J3); was $1.22 (worst case $2.82)
p11-j1|h100|build/stress/p11/hopper_war/bundle|240|python3 run.py --out out
p11-j2|b200|build/stress/p11/flashinfer/bundle|155|python3 run.py --out out --profile pilot --seed 2
p11-j3|b200|build/stress/p11/flashinfer/bundle|400|python3 run.py --out out --profile main --seed 3
EOF
    ;;
    *) echo "unknown study $1 (litmus production profiled timing candidates)" >&2; return 1 ;;
    esac
}
# Jobs that run at the same time (one group per line; the rest run one after another)
GPU_GROUPS="p6a-h100-s710 p6a-h100-s730 p6a-b200-s750
p6-h100 p6-b200
p9-main-g-h100-1 p9-main-g-h100-2 p9-main-g-h100-3
p9-main-t-h100-1 p9-main-t-h100-2 p9-main-t-h100-3 p9-main-t-h100-4
p9-main-b200-1 p9-main-b200-2"

declare -A JOB      # job name -> raw path results/raw/runpod/<job id>
GPU_FAILED=0
submitted() { [[ -f results/rerun/jobs.tsv ]] && grep -q "^$1	" results/rerun/jobs.tsv; }
submit() {          # submit NAME GPU BUNDLE TIMEOUT CMD: run one job, record its id in results/rerun/jobs.tsv
    local name=$1 gpu=$2 bundle=$3 timeout=$4 cmd=$5 log=$LOGS/gpu/$1.log
    local client=(python3 runpod/client.py run --gpu "$gpu" --bundle "$bundle" --timeout "$timeout"
                  --max-wait 1500 --yes --note "rerun $name" -- $cmd)
    if submitted "$name"; then echo "$name: already in results/rerun/jobs.tsv, not submitted again"; return 0; fi
    echo "+ $(q "${client[@]}") > $log"
    ((DRY)) && return 0
    [[ -d $bundle ]] || { echo "$name: missing bundle $bundle (run ./setup.sh)" >&2; return 1; }
    "${client[@]}" > "$log" 2>&1 || true
    local id; id=$(sed -n 's/^\([^ :]*\): COMPLETED,.*/\1/p' "$log" | tail -1)
    if [[ -z $id ]]; then
        echo "$name: no completed job (see $log; 'python3 runpod/client.py collect' fetches one still running," \
             "then add '$name<TAB><job id>' to results/rerun/jobs.tsv and rerun this stage)" >&2
        return 1
    fi
    printf '%s\t%s\n' "$name" "$id" >> results/rerun/jobs.tsv
    echo "$name: $id"
}

stage_gpu() {
    [[ -n ${RUNPOD_API_KEY:-} ]] || ((DRY)) || { echo "RUNPOD_API_KEY is not set" >&2; exit 1; }
    export RUNPOD_LEDGER=${RUNPOD_LEDGER:-$ROOT/results/rerun/ledger.jsonl}
    local studies study lines=() line name gpu bundle timeout cmd
    IFS=, read -ra studies <<< "$STUDIES"
    for study in "${studies[@]}"; do
        gpu_plan "$study" > /dev/null || exit 1
        while IFS= read -r line; do lines+=("$line"); done < <(gpu_plan "$study")
        sed -n "/^    $study) cat/s/.*# //p" "$SELF"
    done
    echo "${#lines[@]} jobs on the endpoints in runpod/endpoints.json. Their costs go to a ledger of their own,"
    echo "$RUNPOD_LEDGER (results/ledger.jsonl keeps the original runs), and runpod/client.py refuses any"
    echo "job that would take it past cap_usd in runpod/budget.json. Jobs already listed in"
    echo "results/rerun/jobs.tsv (from an earlier, interrupted run of this stage) are not submitted again."
    if ((!YES && !DRY)); then
        read -r -p "Submit them? [y/N] " answer
        [[ $answer == [yY]* ]] || exit 1
    fi
    ((DRY)) || mkdir -p "$LOGS/gpu" results/rerun
    declare -A spec
    for line in "${lines[@]}"; do spec[${line%%|*}]=$line; done
    # submit the groups first (in the background, together), then the rest one by one
    local done_names=" " group g pids
    while IFS= read -r group; do
        pids=()
        for g in $group; do
            [[ -n ${spec[$g]:-} ]] || continue
            IFS='|' read -r name gpu bundle timeout cmd <<< "${spec[$g]}"
            submit "$name" "$gpu" "$bundle" "$timeout" "$cmd" & pids+=($!)
            done_names+="$g "
        done
        for g in "${pids[@]}"; do wait "$g" || GPU_FAILED=1; done
    done <<< "$GPU_GROUPS"
    for line in "${lines[@]}"; do
        IFS='|' read -r name gpu bundle timeout cmd <<< "$line"
        [[ $done_names == *" $name "* ]] && continue
        if [[ $name == p11-j3 ]] && ((!DRY)) && ! p11_j3_gate; then
            echo "p11-j3: not submitted, J2 did not pass the pre-registered gate (valid, positive control reproduced)" >&2
            GPU_FAILED=1; continue
        fi
        submit "$name" "$gpu" "$bundle" "$timeout" "$cmd" || GPU_FAILED=1
    done
    ((DRY)) && return 0
    [[ -f results/rerun/jobs.tsv ]] || { echo "no job completed" >&2; return 1; }
    gpu_tables || GPU_FAILED=1
    echo "new tables in results/rerun/; compare them with the tracked ones in results/"
    return $GPU_FAILED
}

p11_j3_gate() {     # the candidates pre-registration runs J3 only after a valid J2 that reproduced the positive control
    local j2; j2=$(sed -n 's/^p11-j2\t//p' results/rerun/jobs.tsv 2>/dev/null)
    [[ -n $j2 ]] || return 1
    $PY eval/p11_score.py flashinfer $R/$j2/result.json --md results/rerun/candidates-score-flashinfer-pilot.md \
        --json results/rerun/candidates-score-flashinfer-pilot.json > /dev/null &&
    $PY -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["gates_for_next_jobs"]["J3"] else 1)' \
        results/rerun/candidates-score-flashinfer-pilot.json
}

gpu_tables() {      # the tables of the new jobs, next to (not over) the tracked ones
    local name id rc=0 out=$ROOT/results/rerun
    while IFS=$'\t' read -r name id; do JOB[$name]=$R/$id; done < results/rerun/jobs.tsv
    have() { local n; for n; do [[ -n ${JOB[$n]:-} ]] || return 1; done; }
    if have p6a-h100-s710 p6a-h100-s730 p6a-b200-s750; then
        run $PY eval/p6a_analyze.py ${JOB[p6a-h100-s710]} ${JOB[p6a-h100-s730]} ${JOB[p6a-b200-s750]} \
            --md $out/litmus-hw.md --json $out/litmus-hw.json || rc=1
    fi
    if have p6-h100 p6-b200 p6-h100-ex88 p6-h100-followup; then
        run $PY eval/p6_report.py ${JOB[p6-h100]} ${JOB[p6-b200]} ${JOB[p6-h100-ex88]} ${JOB[p6-h100-followup]} \
            --md $out/production-hw.md --json $out/production-hw.json || rc=1
    fi
    if have p7r2-h100 p7r2-b200 p7fu-h100 p7fu-b200; then
        # these two reports write in place: the tracked files are kept aside and always put back
        local keep f; keep=$(mktemp -d)
        local PROF_OUT=(results/profiled-hw.md results/profiled-hw.json results/p7-atf
                        results/profiled-hw-followup.md results/profiled-hw-followup.json results/p7-fu)
        cp -a "${PROF_OUT[@]}" "$keep"/
        run $PY eval/p7_r2_report.py ${JOB[p7r2-h100]}.json ${JOB[p7r2-b200]}.json || rc=1
        run $PY eval/p7_fu_report.py ${JOB[p7fu-h100]}.json ${JOB[p7fu-b200]}.json || rc=1
        rm -rf "$out/profiled"; mkdir -p "$out/profiled"
        for f in "${PROF_OUT[@]}"; do [[ -e $f ]] && mv "$f" "$out/profiled/"; done
        cp -a "$keep"/. results/
        rm -rf "$keep"
    fi
    if have p9-main-g-h100-1 p9-main-g-h100-2 p9-main-g-h100-3 p9-main-t-h100-1 p9-main-t-h100-2 \
            p9-main-t-h100-3 p9-main-t-h100-4 p9-main-b200-1 p9-main-b200-2; then
        run $C -m 3G $PY eval/p9_timing.py ${JOB[p9-main-g-h100-1]} ${JOB[p9-main-g-h100-2]} ${JOB[p9-main-g-h100-3]} \
            ${JOB[p9-main-t-h100-1]} ${JOB[p9-main-t-h100-2]} ${JOB[p9-main-t-h100-3]} ${JOB[p9-main-t-h100-4]} \
            ${JOB[p9-main-b200-1]} ${JOB[p9-main-b200-2]} --prereg-config results/p9-prereg-config.json \
            --out results/rerun/timing --plots-dir results/rerun/timing-plots || rc=1
        run $PY eval/p9_plots.py --csv-dir results/rerun/timing-plots \
            --p7-plot-a results/profiled-plots/profiled-plot-a.csv || rc=1
    fi
    if have p11-j1; then
        run $PY eval/p11_score.py hopper ${JOB[p11-j1]}/result.json --md $out/candidates-score-hopper-war.md || rc=1
    fi
    if have p11-j2 p11-j3; then
        run $PY eval/p11_score.py flashinfer ${JOB[p11-j2]}/result.json ${JOB[p11-j3]}/result.json \
            --md $out/candidates-score-flashinfer.md || rc=1
    fi
    return $rc
}

# ---- main -----------------------------------------------------------------------------------
for s in "${stages[@]}"; do
    declare -F "stage_$s" > /dev/null || { echo "unknown stage $s (see --list)" >&2; exit 2; }
done
for s in "${stages[@]}"; do
    printf '\n== %s (log: %s/%s.log)\n' "$s" "$LOGS" "$s"
    start=$SECONDS
    if ((DRY)); then
        "stage_$s"
    else
        "stage_$s" 2>&1 | tee "$LOGS/$s.log"
    fi
    printf '== %s: done in %d min\n' "$s" $(((SECONDS - start + 59) / 60))
done
((DRY)) || git status --short results/ 2>/dev/null | head -40 || true
