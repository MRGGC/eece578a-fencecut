# Command reference

Every command of the project, study by study, as it was run (from the repo root). `reproduce.sh` wraps
the CPU ones; this list also has the build and submission steps behind the GPU jobs, whose bundles ship
in `data/bundles.tar.xz`. The studies are those of `results/README.md`, whose glossary also gives the internal
study numbers that prefix the scripts (`scripts/p6a_build.py`, `eval/p9_timing.py`, ...).

Notes:
- The litmus scripts read the CPSC 521 tma-litmus tree from `$TMA_LITMUS`, else `third_party/tma-litmus`
  (the snapshot setup.sh unpacks), else a sibling checkout `../../../CPSC_521/project/tma-litmus`. Building
  the Hopper bundles of the litmus and bug-candidate studies (`scripts/p6a_build.py`, `stress/p11/hopper_war/`) needs a full checkout.
- `scripts/p7_instrument.py` regenerates `results/p7-profiles/*/MAP.json`; the tracked profiles are tied
  to the exact bytes of those maps, so run it only to take new profiles.
- Run heavy steps through `scripts/heavy.sh` and `scripts/capped.sh`, as below.
- `reproduce.sh` has the exact job ids behind every hardware table (`LITMUS_JOBS`, `PROD_JOBS`, `PROF_HW`, `PROF_FU`, `TIMING_JOBS`, `CAND_J*`).

```bash
scripts/fetch_third_party.sh --venvs   # CUTLASS, Triton tutorials, TileLang example, TileLang venvs
uv sync --extra dev --extra corpus     # Python 3.12 env: networkx, scipy, pytest, triton
python3 corpus/build.py --list         # nvcc targets
python3 corpus/build.py                # generate PTX (cached; one compile at a time, memory-capped 6G)
CORPUS_MEM=12G python3 corpus/build.py cutlass_ex88   # alone, with >= 16 GB free: its cicc peaks near 11 GB
scripts/capped.sh .venv/bin/python corpus/triton_gen.py
scripts/capped.sh third_party/venvs/tilelang-0.1.16/bin/python corpus/tilelang_gen.py
scripts/capped.sh third_party/venvs/tilelang-0.1.14/bin/python corpus/tilelang_gen.py
python3 corpus/inventory.py --json results/corpus-inventory.json > results/corpus-inventory.txt   # -> results/corpus-inventory.{json,txt} (84 files, 872 entries)
.venv/bin/python -m pytest -q           # all unit tests (two run kernels on a local GPU)
scripts/capped.sh .venv/bin/python scripts/check_graph.py   # build every entry's graph -> results/graph-stats.json
scripts/capped.sh -m 6G .venv/bin/python scripts/check_sites.py   # a fence at every site assembles and blocks -> results/sites-check.json
.venv/bin/fencecut graph corpus/out/synthetic/fig2_none.sm_90a.ptx --entry fig2 --stats --dot results/fig2_none.dot --png results/fig2_none.png
.venv/bin/python scripts/check_ptxas.py # A/A: re-assembled PTX gives the producer's SASS -> results/check_ptxas.json
.venv/bin/fencecut check corpus/out/tilelang/issue2634_sparse.sm_90a.ptx --reading all   # verdicts, findings, fence classes
.venv/bin/fencecut check FILE.ptx --async-generic           # also the async->generic warnings (off by default)
.venv/bin/fencecut repair FILE.ptx -o FILE.fixed.ptx --verify   # cheapest fences under the relaxed (path) rule, re-checked
.venv/bin/fencecut repair FILE.ptx -o OUT.ptx --mode strict --verify --ptxas --sass   # modes: relaxed strict defensive unweighted at-use at-use+hoist
.venv/bin/fencecut optimize FILE.ptx -o OUT.ptx --mode relaxed --verify   # delete owned fences, re-place them (evaluation: what the relaxed rule is worth)
scripts/heavy.sh scripts/capped.sh -m 6G .venv/bin/python scripts/check_place.py --ptxas --sass   # -> results/place.jsonl, place-summary.json
.venv/bin/python eval/static.py                                     # -> results/place-table.md, results/count-study.{md,json} (--no-count-study skips it)
eval/demo.sh [--pause]                  # the live run: check, repair, optimize, diff on two real kernels
# H100 smoke run of the demo's outputs (an early check; its raw output is in results/raw/runpod/): build the bundle, then submit it
stress/hw_demo/cutlass/build.sh original && stress/hw_demo/cutlass/build.sh plain && stress/hw_demo/cutlass/build.sh swap aa corpus relaxed defensive && python3 stress/hw_demo/cutlass/verify.py   # containers, 6 GB cap
scripts/capped.sh -m 3G third_party/venvs/tilelang-0.1.14/bin/python stress/hw_demo/tilelang/gen.py   # #2634 host dumps
scripts/capped.sh -m 3G .venv/bin/fencecut repair corpus/out/tilelang/issue2634_sparse.sm_90a.ptx -o build/hw_demo/tilelang/issue2634_sparse.strict.ptx --mode strict --verify --ptxas --sass
python3 stress/hw_demo/tilelang/build.py
cp stress/hw_demo/run_all.py build/jobs/hw_demo/run_all.py
python3 runpod/client.py run --gpu h100 --bundle build/jobs/hw_demo --timeout 560 -- python3 run_all.py --out out
# results/worked-examples.md: worked placement examples (CUTLASS epilogue, Figure 2), written by hand, not generated
scripts/capped.sh -m 3G .venv/bin/python scripts/litmus_replace.py  # -> results/litmus-replace.{md,json}, results/litmus-replace/
scripts/capped.sh -m 3G .venv/bin/python scripts/litmus_oracle.py      # -> results/litmus-oracle.{json,md}, allowlist gate
scripts/heavy.sh scripts/capped.sh .venv/bin/python scripts/check_corpus.py   # -> results/checker.jsonl, signatures, summary
scripts/heavy.sh scripts/capped.sh .venv/bin/python scripts/async_generic_corpus.py   # -> results/async-generic.json
scripts/capped.sh -m 3G .venv/bin/python scripts/sass_window.py PTX --arch sm_90a --func NAME --at file.cu:LINE
python3 runpod/client.py run --gpu h100 --bundle <dir> -- <command>   # needs RUNPOD_API_KEY
# Hardware litmus study: litmus tests re-placed by fencecut (rules: results/p6a-prereg.md)
scripts/heavy.sh scripts/capped.sh -m 6G .venv/bin/python scripts/p6a_build.py --no-local   # (--no-local: no local GPU run) dedupe -> build/p6a/, bundles build/jobs/p6a_{h100,b200}
python3 runpod/client.py run --gpu h100 --bundle build/jobs/p6a_h100 --timeout 480 -- python3 p6a_job.py --config configs/p6a_h100_s710.json --gate configs/p6a_h100_gate_s710.json --out out --deadline 470   # and s730; b200: s750, --timeout 360
.venv/bin/python eval/p6a_analyze.py results/raw/runpod/<job> ...   # -> results/litmus-hw.{md,json}; inherited evidence: results/litmus-hw-dedupe.md
# Production-kernel study (rules: results/p6-prereg.md)
scripts/heavy.sh scripts/capped.sh -m 6G .venv/bin/python scripts/p6_variants.py coop_c1   # fencecut variants + stripped -> build/p6/<kernel>/
.venv/bin/python -m hw.ptxswap.kit original|ptxcheck|swap|verify KERNEL   # PTX-swap kit in the CUDA 13.5 container (6 GB cap; ex88: --cap 12g --solo)
scripts/heavy.sh scripts/capped.sh -m 6G third_party/venvs/tilelang-0.1.16/bin/python hw/tilelang/gen.py   # TileLang host dumps -> build/p6/tilelang/src/
scripts/heavy.sh .venv/bin/python hw/tilelang/build.py all                 # TileLang parts
.venv/bin/python -m hw.ptxswap.part h100 && python3 hw/assemble_bundle.py --gpu h100   # -> build/jobs/p6_h100 (b200 likewise)
python3 runpod/client.py run --gpu h100 --bundle build/jobs/p6_h100 --timeout 475 -- python3 run_all.py --out out
.venv/bin/python eval/p6_report.py results/raw/runpod/<job> ...   # -> results/production-hw.{md,json}; claims: results/summary-hw-correctness.md
# Production-kernel follow-up E2 (tile count, MEMBAR-only twins, repairs of the stripped kernel): build/hw_followup/, build/jobs/p6_h100_followup
scripts/heavy.sh scripts/capped.sh -m 6G .venv/bin/python scripts/p6_followup.py variants coop_c1   # then: kit swap/verify coop_c1 --tag followup; p6_followup.py gate
python3 runpod/client.py run --gpu h100 --bundle build/jobs/p6_h100_followup --timeout 300 -- python3 run_all.py --out out
scripts/capped.sh -m 4G .venv/bin/python scripts/p6a_pair_twins.py   # deviation D1 of results/p6a-prereg.md: which pair twins are closed under relaxed -> results/litmus-hw-pair-twins.json
# Profiled-weights study (rules: results/p7-prereg.md; claims: results/summary-profiled.md)
.venv/bin/fencecut instrument FILE.ptx -o FILE.prof.ptx --map MAP.json --ptxas   # profiling copy: a warp-execution counter per block, guarded run and critical edge
.venv/bin/fencecut instrument OUT.ptx -o OUT.atf.ptx --map MAP.json --at-fences  # one counter right before each proxy fence (measured = predicted)
.venv/bin/fencecut repair FILE.ptx -o OUT.ptx --mode relaxed --profile P1.json --profile P2.json --map MAP.json --verify   # min cut weighted by measured counts (relaxed|strict)
.venv/bin/fencecut repair FILE.ptx -o OUT.ptx --mode at-use --score-profile P1.json --map MAP.json   # any mode: dynamic fence executions of the output under a profile
scripts/heavy.sh scripts/capped.sh -m 6G .venv/bin/python scripts/p7_instrument.py   # profiling copies of the profiled kernels -> build/p7/inst/, results/p7-profiles/*/MAP.json
.venv/bin/python -m hw.p7.gemm all coop_c1 coop_c2 pingpong_c1 sm100_1sm_c1 sm100_2sm_c2   # our GEMMs with -DFENCECUT_PROF (container, 6 GB cap, one at a time); then p7_instrument.py --input KEPT --key cutlass/<name> --reuse
.venv/bin/python -m hw.p7.build round1 h100 && .venv/bin/python -m hw.p7.build bundle h100   # Figure 2, GEMM, TileLang parts; Triton parts: hw/triton/build.py part --gpu h100 --round 1 --require-profile
python3 runpod/client.py run --gpu h100 --bundle build/jobs/p7r1_h100 --timeout 370 -- python3 run_all.py --out out   # b200: --timeout 422; profiles -> results/p7-profiles/
scripts/heavy.sh scripts/capped.sh -m 6G .venv/bin/python scripts/p7_place.py --ptxas --save build/p7/outputs   # static + profiled placements, scored, placer gates -> results/profiled-place.jsonl, profiled-place-summary.json
.venv/bin/python eval/dynamic.py                                     # -> results/profiled-dynamic.{md,json}, results/profiled-plots/*.csv (PNG if matplotlib is installed)
scripts/capped.sh -m 6G .venv/bin/python eval/p7_counters.py   # counter checks: GEMM rule 3 and structural fits (out of sample on results/p7-fu/), first-sink path, varying slots and the gates -> results/profiled-counters.{md,json}
python3 runpod/client.py run --gpu h100 --bundle build/jobs/p7r2_h100 --timeout 444 -- python3 run_all.py --out out   # round 2 (b200: p7r2_b200, --timeout 479)
.venv/bin/python eval/p7_r2_report.py results/raw/runpod/<h100 job>.json results/raw/runpod/<b200 job>.json   # -> results/profiled-hw.{md,json}, results/p7-atf/ (bit-exact + measured = predicted)
scripts/capped.sh -m 4G .venv/bin/python scripts/p7_kept_patch.py   # GEMM maps: corpus PTX -> nvcc kept PTX patches (results/p7-kept/), so check_map works without build/
scripts/heavy.sh .venv/bin/python -m hw.p7.followup all   # large-tile follow-up (prereg Deviation 5): atf, maps, parts, bundle -> build/jobs/p7fu_{h100,b200}
python3 runpod/client.py run --gpu h100 --bundle build/jobs/p7fu_h100 --timeout 220 -- python3 run_all.py --out out   # b200: p7fu_b200, --timeout 120
.venv/bin/python eval/p7_fu_report.py results/raw/runpod/<h100 job>.json results/raw/runpod/<b200 job>.json   # -> results/profiled-hw-followup.{md,json}
# Known-bugs study: the 13 known bugs (rules: results/p8-prereg.md; claims: results/summary-known-bugs.md)
.venv/bin/python corpus/build_bugs.py list && .venv/bin/python corpus/build_bugs.py records   # the 13 bug records (corpus/bugs/<id>.py) and their schema check
.venv/bin/python corpus/build_bugs.py fetch && .venv/bin/python corpus/build_bugs.py build && .venv/bin/python corpus/build_bugs.py gate   # sources, both versions to PTX (heavy.sh + capped.sh inside), pair gates -> corpus/out/bugs/<id>/
.venv/bin/python eval/prereg.py verify results/p8-prereg.md          # re-hash every file the frozen predictions depend on
.venv/bin/python eval/bugcorpus.py --models-only --out build/bugs/models   # the predictions, from tests/bugmodels/ (no built PTX)
scripts/heavy.sh scripts/capped.sh -m 6G .venv/bin/python eval/bugcorpus.py --repair --ids <every id but b3_trtllm_17621> --out build/bugs/score-partA   # scoring + repair vs maintainers
scripts/heavy.sh scripts/capped.sh -m 6G .venv/bin/python eval/p8_cells_streaming.py b3_trtllm_17621 build/bugs/score-partB-cells-sm_90a sm_90a   # B3: cells only, one entry at a time (the full scorer exceeds 9G); same for sm_100a
.venv/bin/python eval/p8_merge.py results/known-bugs-recall build/bugs/score-partA.json build/bugs/score-partB-cells-sm_90a.json build/bugs/score-partB-cells-sm_100a.json   # -> results/known-bugs-recall.{md,json}; written causes: results/known-bugs-recall-causes.md
scripts/heavy.sh scripts/capped.sh -m 6G .venv/bin/python eval/p8_changes_seen.py <every id but b3_trtllm_17621> > results/known-bugs-changes-seen.md   # predicted Changes observed; predicate-name resolution
.venv/bin/python scripts/p8_build_triage.py && .venv/bin/python scripts/p8_build_triage_after.py && .venv/bin/python eval/precision.py --check --md   # hand verdicts -> results/known-bugs-triage*.json, coverage gate, results/known-bugs-precision.md
scripts/heavy.sh scripts/capped.sh -m 6G .venv/bin/python eval/precision.py --block after-builds --ptx corpus/out/bugs/{a1_tilelang_2634,b1_triton_7262,b2_flashinfer_6138,b3_trtllm_17621,b4_tilelang_1850,b5_flashinfer_7428,b6_triton_6405,h1_torchao_4278,h2_fbgemm_hstu_5637,h3_deepep_642}/after.*.ptx   # the merged afters only (A4, A5, A6 are open PRs) -> results/known-bugs-checker-after*.json[l]
.venv/bin/python stress/torchao_rearrange/build.py && .venv/bin/python stress/torchao_rearrange/bundle.py   # torchao arms, SASS check, bundle (dryrun.py: local checks)
python3 runpod/client.py run --gpu h100 --bundle build/stress/torchao_rearrange/bundle --timeout 480 -- python3 runner.py --n 1000 --budget 420 --seed 4278 --out out   # and --seed 4279, concurrently -> results/known-bugs-torchao-hw.md
# Timing study (rules: results/p9-prereg.md; claims: results/summary-timing.md; harness: hw/p9/README.md)
free -m && scripts/heavy.sh scripts/capped.sh -m 6G .venv/bin/python scripts/p9_variants.py --group all   # placements, controls, dose variants, SASS classes -> build/p9/, results/p9-variants.json
.venv/bin/python scripts/p9_reclass.py   # SASS classes clean / local / rename / unclean (fencecut/sassclean.py) into the manifest
.venv/bin/python -m hw.p9.build_gemm coop_c1 coop_c2 pingpong_c1 sm100_1sm_c1 sm100_2sm_c2 --cap 6g   # multi-cubin GEMM timers in the CUDA 13.5 container, ABI gates
.venv/bin/python -m hw.p9.prof_extra bundle   # untimed profiling copies for the K = 64 counts the profiled-weights study lacked (D9 in results/p9-prereg.md) -> results/p9-profiles/
.venv/bin/python eval/prereg.py verify results/p9-prereg.md   # re-hash the 104 files the frozen rules depend on
python3 hw/p9/bundle.py --desc hw/p9/jobs/main_g_h100.json --job p9-main-g-h100-1 --order-seed 9101 --dry   # replicates and seeds: prereg section 4 (main_t_h100, main_b200 likewise)
python3 runpod/client.py run --gpu h100 --bundle build/jobs/p9/p9-main-g-h100-1 --timeout 394 -- python3 -m hw.p9.run_job --job job.json --out out   # b200: --timeout 480
.venv/bin/python eval/p9_timing.py --predictions   # -> results/p9-predictions.{md,json}
.venv/bin/python eval/p9_timing.py results/raw/runpod/<the 9 main jobs, prereg Deviation 4> --prereg-config results/p9-prereg-config.json --out results/timing --plots-dir results/timing-plots   # -> results/timing.{md,json}, plot CSVs
.venv/bin/python eval/p9_plots.py --csv-dir results/timing-plots --p7-plot-a results/profiled-plots/profiled-plot-a.csv   # plots A/B/C (plot A's default input has its original name)
```

## Profiled-weights study, round 2: the builds between the placements and the bundles

These were run by hand (reconstructed from the build records). The `atf` maps were then copied from
`build/p7/r2/atf/<suite>/<stem>/<name>.MAP.json` to `results/p7-atf/<suite>/<stem>.<name>/MAP.json`.

```bash
P=.venv/bin/python
$P -m hw.p7.round2 atf synthetic/fig2_none.sm_90a  b51100502ad3 --name atf_prof
$P -m hw.p7.round2 atf synthetic/fig2_none.sm_90a  a354058b1d0f --name atf_rr_static
$P -m hw.p7.round2 atf synthetic/fig2_none.sm_100a 86722dff7210 --name atf_prof_cde3
$P -m hw.p7.round2 atf synthetic/fig2_none.sm_100a 58a62dae7d01 --name atf_prof_a90e
$P -m hw.p7.round2 atf synthetic/fig2_none.sm_100a b11a8f0024ad --name atf_rr_static
$P -m hw.p7.round2 decl cutlass/gemm_sm90_coop_c1.sm_90a   10f57049c092 --name rr_prof
$P -m hw.p7.round2 decl cutlass/gemm_sm90_coop_c1.sm_90a   371a16e7687f --name rr_static
$P -m hw.p7.round2 decl cutlass/gemm_sm100_1sm_c1.sm_100a  fcc0e6276e4f --name rr_prof
$P -m hw.p7.round2 atf cutlass/gemm_sm90_coop_c1.sm_90a    10f57049c092 --name atf_rr_prof
$P -m hw.p7.round2 atf cutlass/gemm_sm90_coop_c1.sm_90a    371a16e7687f --name atf_rr_static
D=build/p7/r2/decl/cutlass; A=build/p7/r2/atf/cutlass/gemm_sm90_coop_c1.sm_90a
$P -m hw.p7.gemm swap coop_c1 --only-extra --extra rr_prof=$D/gemm_sm90_coop_c1.sm_90a/rr_prof.ptx rr_static=$D/gemm_sm90_coop_c1.sm_90a/rr_static.ptx \
   atf_rr_prof=$A/atf_rr_prof.ptx:$A/atf_rr_prof.MAP.json atf_rr_static=$A/atf_rr_static.ptx:$A/atf_rr_static.MAP.json && $P -m hw.p7.gemm verify coop_c1
$P -m hw.p7.gemm swap sm100_1sm_c1 --only-extra --extra rr_prof=$D/gemm_sm100_1sm_c1.sm_100a/rr_prof.ptx && $P -m hw.p7.gemm verify sm100_1sm_c1
O=build/p7/outputs/synthetic; R=build/p7/r2/atf/synthetic
$P -m hw.p7.build fig2 h100 --name fig2_r2_h100 --no-profile \
   --variant rr_prof=$O/fig2_none.sm_90a/b51100502ad3e235.ptx rr_static=$O/fig2_none.sm_90a/a354058b1d0f7286.ptx \
             rs_static=$O/fig2_none.sm_90a/401479aad2ad658a.ptx atuse=$O/fig2_none.sm_90a/3cb6d732df68abeb.ptx \
   --at-fences atf_prof=$R/fig2_none.sm_90a/atf_prof.ptx:$R/fig2_none.sm_90a/atf_prof.MAP.json \
               atf_rr_static=$R/fig2_none.sm_90a/atf_rr_static.ptx:$R/fig2_none.sm_90a/atf_rr_static.MAP.json
$P -m hw.p7.build fig2 b200 --name fig2_r2_b200 --no-profile \
   --variant rr_prof_cde3=$O/fig2_none.sm_100a/86722dff7210ac71.ptx rr_prof_a90e=$O/fig2_none.sm_100a/58a62dae7d019967.ptx \
             rr_static=$O/fig2_none.sm_100a/b11a8f0024ad58e2.ptx rs_static=$O/fig2_none.sm_100a/2927e01f58832c9d.ptx atuse=$O/fig2_none.sm_100a/2fa589e95bf68d14.ptx \
   --at-fences atf_prof_cde3=$R/fig2_none.sm_100a/atf_prof_cde3.ptx:$R/fig2_none.sm_100a/atf_prof_cde3.MAP.json \
               atf_prof_a90e=$R/fig2_none.sm_100a/atf_prof_a90e.ptx:$R/fig2_none.sm_100a/atf_prof_a90e.MAP.json \
               atf_rr_static=$R/fig2_none.sm_100a/atf_rr_static.ptx:$R/fig2_none.sm_100a/atf_rr_static.MAP.json
$P -m hw.p7.build gemm h100 --name gemm_r2_h100 --configs coop_c1 --bitexact coop_c1:rr_prof \
   --at-fences coop_c1:atf_rr_prof=$A/atf_rr_prof.MAP.json coop_c1:atf_rr_static=$A/atf_rr_static.MAP.json --timeout 200
$P -m hw.p7.build gemm b200 --name gemm_r2_b200 --configs sm100_1sm_c1 --bitexact sm100_1sm_c1:rr_prof --timeout 180
scripts/heavy.sh $P hw/triton/build.py candidates
scripts/heavy.sh $P hw/triton/build.py part --gpu h100 --round 2 --variants build/p7/triton/variants.json
scripts/heavy.sh $P hw/triton/build.py part --gpu b200 --round 2 --variants build/p7/triton/variants.json
$P -m hw.p7.build bundle h100 --name p7r2_h100 --parts fig2_r2_h100 gemm_r2_h100 triton_h100_r2
$P -m hw.p7.build bundle b200 --name p7r2_b200 --parts fig2_r2_b200 gemm_r2_b200 triton_b200_r2
```

## Bug-candidates study (bundles, jobs, scores)

```bash
# J1, the Hopper WAR twin (H100); needs the full CPSC 521 tma-litmus checkout and docker
scripts/heavy.sh scripts/capped.sh -m 6G third_party/venvs/tilelang-0.1.15/bin/python stress/p11/hopper_war/gen3529.py
.venv/bin/python stress/p11/hopper_war/build3529.py && .venv/bin/python stress/p11/hopper_war/sass3529.py
stress/p11/hopper_war/build_twin.sh && stress/p11/hopper_war/build_pilot.sh
.venv/bin/python stress/p11/hopper_war/sass_twin.py
python3 stress/p11/hopper_war/pack.py                     # -> build/stress/p11/hopper_war/bundle/
# J2, J3: FlashInfer (B200), in nvidia/cuda:13.5.0-devel-ubuntu24.04.
# Note: prep_src.py applies results/candidate-patches/flashinfer_general.diff, the patch proposed upstream; the
# jobs measured flashinfer_general.measured.diff (build/stress/p11/flashinfer/src/SOURCES.json records it).
# For an exact repeat, point PATCH in prep_src.py at the .measured.diff, or use the shipped bundle.
python3 stress/p11/flashinfer/prep_src.py && stress/p11/flashinfer/build.sh
scripts/heavy.sh scripts/capped.sh -m 6G .venv/bin/python stress/p11/flashinfer/bundle.py
# jobs, one at a time; J3 only if the J2 score shows its gate "J3: True"
python3 runpod/client.py run --gpu h100 --bundle build/stress/p11/hopper_war/bundle --timeout 240 --note "J1" -- python3 run.py --out out
python3 runpod/client.py run --gpu b200 --bundle build/stress/p11/flashinfer/bundle --timeout 155 --note "J2" -- python3 run.py --out out --profile pilot --seed 2
.venv/bin/python eval/p11_score.py flashinfer results/raw/runpod/<J2>/result.json --md results/candidates-score-flashinfer-pilot.md
python3 runpod/client.py run --gpu b200 --bundle build/stress/p11/flashinfer/bundle --timeout 400 --note "J3" -- python3 run.py --out out --profile main --seed 3
.venv/bin/python eval/p11_score.py hopper results/raw/runpod/<J1>/result.json --md results/candidates-score-hopper-war.md
.venv/bin/python eval/p11_score.py flashinfer results/raw/runpod/<J2>/result.json results/raw/runpod/<J3>/result.json --md results/candidates-score-flashinfer.md
```
