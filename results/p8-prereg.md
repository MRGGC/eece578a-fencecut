# P8 pre-registration: the bug corpus (recall by fix-differential)

*Written 2026-12-06 from the approved plan (`personal/p8-plan.md`, decisions U1–U3, D1–D6, Parts 1–7), the bug notes (`corpus/bugs/notes/`) and the checker's output on hand-written PTX models of each bug (`tests/bugmodels/`). Reviewed by Fable 5.2 (high) before the freeze; its must-fix items are applied. No held-out bug's real PTX existed when this was written: the build driver refuses held-out builds until the status line below reads FROZEN. After the freeze, only the "Deviations" section and the dated "GPU addendum" may change.*

**Status: FROZEN** 2026-12-06, before any held-out bug PTX existed. After this line only "Deviations" and the dated "GPU addendum" may change; `eval/prereg.py verify` checks the hashed files.

## Questions

1. **Recall.** On proxy-fence bugs that maintainers fixed, does the checker flag the bug's site in the before version, per reading, and is the site clean after the fix (differential recall)?
2. **Fix acceptance.** Is the fixed version clean at the site in the readings its fence placement satisfies?
3. **Prediction.** Does the checker give the same site cells on the real PTX as on the bug's PTX model, written from the source and the patch only?
4. **The MT-only class.** Are the misplaced-fence bugs (fence after the hand-off: torchao #4278, TileLang #3446) flagged by Strict and not by Relaxed?
5. **Repair vs maintainers** (descriptive). What do fencecut's repairs of each before cost, next to the maintainers' fix?
6. **Hardware** (Part 7). Does the pre-fix torchao source, compiled by us for sm_90a, ever let a TMA store read stale shared memory on an H100?

## Population and inclusion rule

**Inclusion.** Every proxy-fence bug found by the 2026-12-06 search with a public fix:
- a bug is a missing or misplaced `fence.proxy.async` between generic-proxy and async-proxy accesses to the same shared memory (TMA, `wgmma`, `tcgen05`, bulk copies);
- a fix is a merged commit, an open PR, or a compiler release whose pass inserts the fence;
- sources searched: GitHub issues and PRs of CUTLASS, FA3, TileLang, Triton, torchao, FBGEMM, DeepEP, FlashInfer, TensorRT-LLM, ThunderKittens, DeepGEMM, JAX and sglang, plus the NVIDIA forum post dev-discuss #3355.

These are **maintainer fixes**. Only two had a wrong output reported on hardware before the fix (H3 on GB200, B2 on GR100: the "hw failure" column); the others were found by reading code.

**Tiers** (user decision U1: A + B, time-boxed):
- **A (must do):** the bugs the proposal's goals name (torchao, FBGEMM, CUTLASS #3721), DeepEP #642, and the P3 development bugs (TileLang #2634, FA3 #3009, TileLang #3446).
- **B (held-out, time-boxed):** merged fixes with one buildable kernel.
- **C (listed, not attempted unless time remains):** FlashKDA #25; CUTLASS #3948 / PR #3799 and #3983; CuTe-DSL fixes (FA4 `d91ea94`, FlashInfer #9229, #9769); JAX Mosaic GPU `cdae5fc`, `4b7e790`; Triton #8317, #9610; sglang #39124; negative controls FA #2462 and vllm-fa #203.

**Time boxes.** Wave 1 (notes, models, recipes) took: B1 about 1 h of its 3 h box, B2 1 h 40 min of 2 h, B3 1 h 10 min, B4 1 h, B5 55 min, B6 35 min. To keep the post-freeze work equal across bugs, every held-out bug gets a **fixed post-freeze build box of 1 h** (H2, the heavy FBGEMM compile, 2 h), whatever its wave-1 time. A bug not built and gated in its box stays in every table as "not evaluated", with the reason (plan D3).

**Not in the population:** the forum post's WAR re-creation. Its three variants are the litmus rows `war/none`, `war/pf_p` and `war/pf_r` (`results/litmus-oracle.md:86-88`), which are cited instead.

**Split and provenance** (the reporting groups):
- **Development (dev):** A1, A4, A5, A6. P3 ran the checker on these code bases; they are reported apart and never enter the headline.
- **Held-out, upstream:** H1, H2, H3, B2, B3: upstream kernels never compiled before the freeze.
- **Held-out, probe-checked:** B4, B6: compiler bugs; each compiler version was compiled once before the freeze and the output only `grep`ped for fence opcodes (plan Part 1 exception), to show the pass fires.
- **Held-out, own-kernel:** B1: the compiler bug is upstream, the user kernel is ours (also probe-checked).
- **Held-out, out-of-model:** B5 (cluster scope), in its own row of every table.

**The probes** (no checker or scorer ran on probe output, `build/bugs/probe/`):
- B1 (Triton 3.4.0 → 3.5.0): 0 → 1 `fence.proxy.async`, sm_90a and sm_100a. **The user kernel is ours** (`corpus/src/triton_issue7262.py`): no upstream tutorial triggers the WAR pass through a plain buffer (tutorial 06 does so only through mbarrier-slot reuse, which is outside the model). Its site is the whole kernel: every generic access, any `bar.sync`, the only sink;
- B4 (TileLang 0.1.8 → 0.1.9): 0.1.8's only fence sits between `cp.async.commit_group` and `wait_group` (it orders nothing); 0.1.9 fences after the `bar.sync`. Upstream `examples/gemm/example_gemm.py`, but **only with TMA lowering and warp specialization disabled and `TILELANG_USE_GEMM_V1=1`**: under the default lowering 0.1.8 already fences every wgmma. The two versions also differ in lowering, so B4 is scored by the predicate method;
- B6 (Triton 3.3.1 → 3.4.0, sm_100a): 0 → 2 fences, upstream tutorial 03.

**Before the freeze, outside the prediction channel (disclosed):**
- dev bugs A1, A4, A5, A6 were compiled (allowed: plan Part 3); no checker or scorer ran on their real PTX. `eval/bugcorpus.py` refuses only held-out built PTX before the freeze; it was run only with `--models-only`;
- agent E timed the scorer on the P3 corpus files `cutlass_ex52` and FA3 PackGQA (the code bases of dev bugs A4 and A5, which P3 had already checked) and reported finding counts (ex52: 96 Relaxed findings by ordinal). No held-out code base was touched;
- H2's after is our application of the merged line to `3c4ae35` (the upstream commit `43791a0` also restructures the pipeline): it is grouped as merged and labelled "merged line".

## What is scored

**Cells** (`corpus/bugs/_schema.py`, `fencecut/fixdiff.py` `_site_hit`). Per site, version and reading: 'U' = flagged at the site, 'c' = clean there. CTA-scope findings only. **Cells always use the site matchers**, whatever the method.
- Relaxed, Issuer: some finding of that reading whose target matches the site's sink and some of whose sources match the site's source.
- Strict: some Strict finding whose sources match the site's source and whose target matches the site's **release** (kind `handoff`), or the site's sink (kind `same-thread`), or nothing (kind `unfixable`, which `readings.py` makes a property of a `cpasync_mbar` source: its target is one representative sink, so it matches on its sources alone); class ignored. **A Strict cell therefore means "handed off unfenced at the site's release"** (or an unfixable source); the sink is not checked. A Strict U credited only by an `unfixable` finding is labelled "U (source-only)" in the report (dev bugs A4 and A5: their dev Strict recall is reported as structural).
- Defensive: U if Strict or Issuer is U.
- A matcher is an opcode prefix plus `.loc` lines of the user source, matched in **any** frame of the instruction's inlining chain; `entry` restricts the kernel. A site is U when **any** instantiation hits it; the report also gives "k of n instantiations flagged".
- A site whose expected class is `out-of-model` (cluster scope) is scored on cluster-scope findings instead.

**Method per after (changed set only).** If before and after are strip-equal (same entries; per entry the same instruction sequence after removing `fence.proxy.*` and `bra`), findings are compared by instruction ordinal (exact). Otherwise by the site and Change matchers and the first user frame (predicate method). The method is recorded per pair; it does not affect the cells.

**Changed set.** A finding is keyed by (entry, reading, kind, scope, target, via), after merging the checker's class / layer / tag splits; its sources are compared one by one. A source present only in the before is a "disappears" item, only in the after an "appears" item. (The wave-0 docstring keyed on the whole source set, which gave a spurious "appears" item whenever a fix fenced one of a target's two sources; this rule was settled before the freeze, on synthetic snippets.) Each item is marked in-site (it matches a site) and predicted (it matches a `Change` of the record). **Wide Changes** (no source lines or no target lines: A1's three, B4's six line-shift entries, B3's third) are reported apart: extras they absorb are counted in their own column. Findings present in both versions are the background, counted only; background counts are comparable only within one method.

## Metrics

All counts are bugs, from **built PTX only** (model rows never enter these tables; they are shown apart as predictions). A bug with several archs counts as flagged only if every arch built flags it. Every table is split by group (above) and by fix status (merged vs synthetic: open PR, first commit, hand patch). Each is reported as "x of the evaluated bugs" and against the full population of the group (not-evaluated bugs counted as missing).

1. **Differential recall** (the paired headline). For each reading in `violates` ∩ the primary fix's `fix_satisfies` (the primary fix is `versions[1]`): the before is U **and** the primary after is c at every site. A checker that flags everything fails it.
2. **Recall per reading** (the headline's other half). Denominator: the bugs whose before violates that reading, from the memory model, never from the checker (`Bug.violates`): a missing fence violates all four readings; a fence placed after the hand-off violates Strict and Defensive only. A bug is recalled when its before is U at every site. **Headline numbers: held-out, upstream, merged differential recall and recall, Relaxed and Strict.** Site recall (per site) is reported too.
3. **Detection where predicted.** The same, over the bugs whose before cell is predicted U. Recall minus this is the cost of the misses the models predicted.
4. **Fix acceptance.** Per (after, reading) in `fix_satisfies`: the after is c at every site.
5. **Prediction agreement.** Matching cells / predicted cells over Relaxed, Strict and Issuer (Defensive is derived and not counted), per group; plus the unpredicted changed-set items outside every site (extras), those absorbed only by wide Changes, and the unpredicted items inside a site.
6. **MT-only class.** H1 and A6: before Strict U and Relaxed c, at every site.

**What makes this informative.** The models predict that every before is flagged, by construction: a model mirrors its source, and a before-U is nearly unfalsifiable for a checker that over-approximates. The falsifiable parts are: (a) the after cells, which require every instantiation and every route of the real fixed kernel to be clean at the site; (b) the frozen matchers reaching the real PTX (`gate`); (c) model-vs-real disagreement, reported cell by cell with a written cause. Differential recall and agreement are therefore the numbers to read first.

Every cell disagreement, every unpredicted extra and every "not evaluated" bug gets a written cause in `results/p8-recall.md`.

## Predictions (from the models; generated tables below)

The models predict (`eval/bugcorpus.py --models-only`, 2026-12-06):

**Differential recall** (before U and primary after c, per reading in violates ∩ fix_satisfies):

| group | relaxed | strict | issuer | defensive |
|---|---|---|---|---|
| held-out, upstream, merged | 3/4 | 4/5 | - | - |
| held-out, probe-checked, merged | 2/2 | 1/1 | 1/1 | - |
| held-out, own-kernel, merged | 0/1 | 0/1 | - | - |
| held-out, out-of-model | 1/1 | 0/1 | - | - |
| dev, merged | 1/1 | - | 1/1 | - |
| dev, synthetic | 2/2 | 2/2 | 1/1 | - |

**Recall** (flagged / bugs whose before violates the reading):

| group | relaxed | strict | issuer | defensive |
|---|---|---|---|---|
| held-out, upstream, merged | 4/4 | 5/5 | 4/4 | 5/5 |
| held-out, probe-checked, merged | 2/2 | 2/2 | 2/2 | 2/2 |
| held-out, own-kernel, merged | 1/1 | 1/1 | 1/1 | 1/1 |
| held-out, out-of-model | 1/1 | 0/1 | 1/1 | 1/1 |
| dev, merged | 1/1 | 1/1 | 1/1 | 1/1 |
| dev, synthetic | 2/2 | 3/3 | 2/2 | 3/3 |

**Fix acceptance** (accepted / (after, reading) pairs in `fix_satisfies`):

| group | relaxed | strict | issuer | defensive |
|---|---|---|---|---|
| held-out, upstream, merged | 4/5 | 4/5 | - | - |
| held-out, upstream, synthetic | 1/1 | - | 1/1 | - |
| held-out, probe-checked, merged | 2/2 | 1/1 | 1/1 | - |
| held-out, own-kernel, merged | 0/1 | 0/1 | - | - |
| held-out, out-of-model | 1/1 | 1/1 | - | - |
| dev, merged | 1/1 | - | 1/1 | - |
| dev, synthetic | 4/4 | 2/2 | 2/2 | - |

Held-out, all groups except out-of-model: differential recall Relaxed 5/7 and Strict 5/7 (B1 and B3 fail by prediction). Agreement on the models is complete by construction (`tests/test_bugmodels.py`).

What the models predict, in words:
- **Missing-fence bugs** (H2, H3, B1–B4, B6, and the dev bugs A1, A4, A5) are flagged at the site by every reading.
- **The misplaced-fence bugs** (H1, A6) are flagged by Strict and Defensive only: Relaxed and Issuer accept a fence after the barrier in every thread or in the issuing thread.
- **Writer-side fixes** (H1, H2, H3 merged, A5, A6 final, B2, B6) are accepted by Relaxed and Strict, and **rejected by Issuer**: the issuing thread has no fence after its acquire. **Issuer-side fixes** (H3's first commit; the compiler fences of A1 and B4, placed after the barrier at the use) are accepted by Relaxed and Issuer, not Strict. A6's first commit keeps the fence after the barrier, so its cells equal the before's.
- **Two merged fixes are predicted to be rejected** by Relaxed and Strict, from known imprecisions, not a wrong fix (so their differential recall is predicted to fail):
  - **B3** (TensorRT-LLM #17621). Relaxed: a route through the warp hub skips every fence. Strict: the reading stops at the memmove's own `__syncwarp` (its first release) and does not credit the later fenced hand-off;
  - **B1** (Triton #7262). Relaxed: every `bar.sync 0` shares one hub, so a route skips the new fence. Strict: the first qualifying release is taken. Its Issuer U is genuine (the pass fences writer-side).
- **B5** (FlashInfer #7428) is out of model: the consumer is `tcgen05.cp.cta_group::2` and the producer arrives on the leader CTA's barrier. Relaxed and Issuer report it at cluster scope. The Strict hand-off is reported at CTA scope (its source and release are local), so the out-of-model Strict cell reads c: a predicted scope-assignment gap, and its Strict fix acceptance is guaranteed by that rule (hence its own row).
- **A4** (CUTLASS #3721, open PR #3724): the consumer-side fence after `consumer_wait` satisfies Relaxed and Issuer; Strict stays U (`unfixable`: the `cp.async` writers cannot fence before an `mbarrier` arrive that the hardware performs). A5's before Strict cell is U (source-only) for the same reason.
- **Expected changes** outside the sites, among them findings from known imprecisions (the `bar 0` hub in H1 and B2, the wildcard mbarrier hub in H3), are listed per bug below.

## Builds and gates

- Every version of a bug is compiled from the same stage path (`build/bugs/stage/<id>/`) with the same command, through `scripts/heavy.sh` + `scripts/capped.sh` (6 G; 9 G solo at most).
- Gates (`corpus/build_bugs.py gate <id>`), each recorded in `corpus/out/bugs/<id>/gates.json`:
  - the same command for every version;
  - every file assembles with ptxas (`-c` for relocatable `-rdc=true` PTX);
  - the site opcodes occur in every version;
  - every site matcher with `.loc` lines matches at least one instruction in every version (`fixdiff.pair_gates`);
  - the strip-equal result (method) is recorded.
- A build that fails a gate because of the build (flags, stubs, includes) is fixed and rebuilt; that is not a deviation if the site's source is unchanged. A matcher that does not reach the real PTX is handled under Deviations.

## Deviations: what is allowed

- **Allowed, logged with a new sha256:**
  - (a) **refining a site matcher**, only from `build_bugs.py gate` output (opcodes and `.loc` frames; no checker), and only **before that bug's first scoring**: for example a helper's line that appears instead of the user line. After scoring, the cells under the **frozen** matchers are the headline; cells under refined matchers are reported as secondary, next to them;
  - (b) build fixes as above;
  - (c) a checker defect that blocks scoring (a crash, not a wrong answer) fixed as a written deviation, with results before and after the fix (plan D4).
- **Never after the freeze:** a predicted cell, a `Change` or its matchers, `violates`, `fix_satisfies`, `provenance`; a checker change for a wrong answer; moving a bug between groups. An unpredicted extra gets a written cause, never a new Change.
- `.venv/bin/python eval/prereg.py verify results/p8-prereg.md` re-hashes every file in the table at the end (the checker `fencecut/*.py`, the scorer, the build driver and generators, our kernels, stubs and shims, every record, note, model and patch) and lists each file changed since the freeze; each must have an entry under Deviations.

## Repair vs maintainers (Part 5, descriptive)

For each built before: fencecut `repair --mode relaxed|strict|defensive`, and `optimize --mode strict` where the maintainers moved a fence (H1, A6, H3's first commit vs merged). Reported per mode: fences, static cost (`weights.instr_static`), and the readings clean at the site; the maintainers' after gets the same columns. Expected pattern, not a prediction: fencecut's Relaxed repair is never dearer than the maintainers' fix; the maintainers' fixes are mostly writer-side, so they satisfy Strict and cost more under M★ weights.

## Precision (Part 6)

Measured before this freeze on the existing corpus, which contains no held-out bug (`results/p8-precision.md`, `results/p8-triage.json`). It is not a prediction. After scoring, the background findings of the **merged** afters are triaged with the same categories, in a separate block labelled "fix-commit versions, not current releases" (user decision U3).

## GPU test (Part 7): rules fixed now

**Question.** Does the pre-fix torchao source (fence after `__syncthreads()`, in every thread), compiled by us for sm_90a, ever let the TMA store read stale shared memory on an H100? Upstream builds this file for sm_100 only, so this is our build of their source, not their binary. M★ and MI say the placement is correct; MT says it is racy. No failure was reported upstream.

**Kernels.** Both kernels of `mx_block_rearrange_2d_M_groups.cu` at the before commit (`00ef369`):
- **primary: the pipelined kernel** `mx_blocked_layout_2d_M_groups_kernel` (taken when `cols % 16 == 0`; `chunks_per_tb = 4`, double-buffered). Per chunk: TMA load of the raw row-major chunk into `smem_buffers[buf]`, mbarrier wait, fence (`:291`), each thread reads its 16 bytes, `__syncthreads()` (`:304`), each thread scatters them **in place into the same buffer** in blocked layout (`:314`), `__syncthreads()` (`:319`), the site fence (`:322`), thread 0's TMA stores of the 512-byte SF tiles (`:352`). A stale store therefore sends **this chunk's own raw input bytes** at the store's offsets, from chunk 0 on. Shape: torchao's wrapper with `cols = 128` (K = 4096), `rows = 32768`, 4 groups; its TMA loads need a host-encoded `CUtensorMap`;
- **secondary: the simple kernel** `mx_blocked_layout_2d_simple_kernel` (`cols % 16 != 0`; torchao's test shape `(m, K, groups) = (32768, 1408, 4)`, `cols = 44`, CW 32, 256 threads): one chunk per CTA, plain global loads, scatter into `smem_chunk_buffer`, `:788` barrier, `:789` site fence, TMA stores. Stale data can only be what an earlier CTA left in that buffer. P6's GEMM at one tile per CTA was correct 15/15, so this kernel may show no window.

**Arms** (per kernel; made from our sm_90a before PTX by the `stress/` editor, so the SASS is identical apart from the site fence; checked with `cuobjdump -sass` before the job):
1. **stripped:** only the **site** fence removed (pipelined: both inlined copies of `:322`; simple: `:789`). The `:291` fence (async → generic, before the `ld.shared`) and the mbarrier-init fence stay: removing them would test other races or hang;
2. **before:** as compiled (barrier, then fence in every thread);
3. **after:** the merged fix's placement (fence, then barrier). Its fence positions are checked to equal those of our real after build (`de873d1`, sm_90a) by ordinal comparison.

**Harness** (`stress/torchao_rearrange/`, after the freeze; it compiles H1): a ctypes runner; a pure-Python reference of the rearrangement (`to_blocked` per group, as `torch_to_blocked_2d_M_groups` does); **fresh seeded random input every launch** (constant input could make stale data equal correct data); output prefilled with a sentinel before every launch; every output byte compared; arms interleaved; the first launch of each arm discarded; GPU UUID, driver and clocks recorded. **Control:** an injected-stale arm (the scatter into one tile skipped, so the TMA store sends that tile's raw input) must be caught in 100 % of its launches.

**Signature of each wrong tile:**
- (i) **RAW-stale:** pipelined: the tile equals this chunk's raw input bytes at the same buffer offsets; simple: the tile equals bytes of another chunk of this or the previous launch;
- (ii) **WAW** (pipelined): chunk k+2's tile holds chunk k's bytes (the double buffer's previous contents);
- (iii) other.
Only (i) counts toward a window or toward any before/after claim. (ii) and (iii) are reported, never claimed.

**Counts and rules** (per kernel; N ≥ 1,000 launches per arm per job, fixed in the GPU addendum; reported as wrong launches, wrong tiles over total tiles, and the chunk index of each wrong tile):
- a **window exists** if the stripped arm is wrong with signature (i) in ≥ 3 launches in each of 2 jobs on **two different GPU UUIDs**;
- if no window exists: "no window found; before and after are uninformative", whatever they show;
- before and after are reported as "k of N"; with k = 0 as "0 of N, ≤ 3/N (95 %)";
- **interpretation, fixed now:**
  - window, before clean, after clean: consistent with M★ and MI (no counterexample to the placement); MT's race is not observed;
  - window, and **before wrong with signature (i) in ≥ 3 launches in each of the 2 jobs**, after clean: a counterexample to the issuer reading (MI) and to M★ for this shape, supporting MT. Anything less (fewer launches, one job, signature (ii)/(iii)) is "investigated, not claimed";
  - after wrong in any launch: a harness or different-race problem; investigated before anything is claimed.
- **void conditions** (the job's arms are not used): the SASS check fails; any arm hangs or the job times out; the injected-stale control is caught in less than 100 % of its launches; the reference disagrees with the after arm on its discarded first launch. If both jobs ran on the same GPU UUID: "not replicated", no window or counterexample is claimed.
- **Every submitted job is reported**, voided or not.
- **prediction:** pipelined kernel: a window exists; before and after clean. Simple kernel: no window found.

**Budget.** Runpod serverless (the CPSC 521 endpoints): one H100 job (timeout ≤ 480 s, worst case $0.89) and one replication job on a second H100; **≤ $2 in all**. The cost is stated, and `runpod/client.py spent` checked, before submitting. If the kernel turned out to need sm_100a, the GPU test is not run (one B200 job cannot meet the two-job rule within $2), and this is reported.

**GPU addendum.** The harness is built after the freeze (it compiles H1), so its bundle sha256s, N and the exact launch configuration are added below in a dated addendum before the first GPU job. The addendum may fix only those; it may not change a rule above.

## Bug records (generated)

<!-- BEGIN GENERATED: eval/prereg.py render -->

### Population (generated)

hw failure: a wrong output reported upstream on hardware before the fix (else none reported).

| id | tier | set | provenance | kind | lang | archs | afters | violates | hw failure | status |
|---|---|---|---|---|---|---|---|---|---|---|
| `h1_torchao_4278` | A | held-out | upstream | kernel | CUDA C++ | sm_90a, sm_100a | after (merged) | S, D | none | noted |
| `h2_fbgemm_hstu_5637` | A | held-out | upstream | kernel | CUTLASS C++ | sm_90a | after (merged) | R, S, I, D | none | noted |
| `h3_deepep_642` | A | held-out | upstream | kernel | CUDA C++ | sm_90a, sm_100a | after (merged), after_first (first-commit) | R, S, I, D | yes | noted |
| `a1_tilelang_2634` | A | dev | - | compiler | TileLang | sm_90a | after (merged) | R, S, I, D | none | built |
| `a4_cutlass_3721` | A | dev | - | kernel | CUTLASS C++ | sm_90a | after (open-pr) | R, S, I, D | none | built |
| `a5_fa3_3009` | A | dev | - | kernel | CUTLASS C++ | sm_90a | after (open-pr) | R, S, I, D | none | built |
| `a6_tilelang_3446` | A | dev | - | kernel | TileLang | sm_90a, sm_100a | after_final (open-pr), after_first (first-commit) | S, D | none | built |
| `b1_triton_7262` | B | held-out | own-kernel | compiler | Triton | sm_90a, sm_100a | after (merged) | R, S, I, D | none | noted |
| `b2_flashinfer_6138` | B | held-out | upstream | kernel | CUDA C++ | sm_100a | after (merged) | R, S, I, D | yes | noted |
| `b3_trtllm_17621` | B | held-out | upstream | kernel | CUDA C++ | sm_90a, sm_100a | after (merged) | R, S, I, D | none | noted |
| `b4_tilelang_1850` | B | held-out | probe-checked | compiler | TileLang | sm_90a | after (merged) | R, S, I, D | none | noted |
| `b5_flashinfer_7428` | B | held-out | out-of-model | kernel | CUDA C++ | sm_100a | after (merged) | R, S, I, D | none | noted |
| `b6_triton_6405` | B | held-out | probe-checked | compiler | Triton | sm_100a | after (merged) | R, S, I, D | none | noted |

### `h1_torchao_4278`: torchao #4278: proxy fence after __syncthreads() before thread 0's TMA stores (mx block rearrange)

- **Shape:** RAW st.shared (all threads) -> __syncthreads() -> fence (all threads) -> thread 0 TMA store (misplaced: the fence is after the hand-off)
- **Links:** https://github.com/pytorch/ao/pull/4278 https://github.com/pytorch/ao/commit/de873d151eb66d3b2e5793cadc090acd73918e5a https://github.com/pytorch/ao/blob/00ef3690694ad6b9580b9cc00a0904379e7a8754/torchao/csrc/cuda/mx_kernels/mx_block_rearrange_2d_M_groups.cu#L319-L356
- **Versions:** before (upstream, bug): pytorch/ao@`00ef3690694a`; after (upstream, merged): pytorch/ao@`de873d151eb6`
- **Status note:** note and models done 2026-12-06 (agent C1, about 2.5 h); build() written, not run (held-out)
- **Upstream failure:** none reported: the PR says 'a race condition was present' from reading the code (citing the CUDA programming guide's TMA example); no wrong output, issue or test failure is linked. The forum post (dev-discuss #3355) lists this fix as part of a later sweep
- **Site `simple`** (class strict-only; entry mx_blocked_layout_2d_simple_kernel): st.shared smem_chunk_buffer (every thread, 4 per thread) -> __syncthreads() -> [before: fence, every thread] -> thread 0: cp.async.bulk.global.shared::cta per SF tile
  - before: source `st.shared` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:783; release `bar.sync|barrier.sync` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:788; sink `cp.async.bulk.global.shared::cta` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:806-810
  - after: source `st.shared` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:782; release `bar.sync|barrier.sync` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:788; sink `cp.async.bulk.global.shared::cta` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:805-809
- **Site `pipelined`** (class strict-only; entry mx_blocked_layout_2d_M_groups_kernel): process_chunk (inlined at :381 and :387): st.shared smem_buffers[buf] (every thread) -> __syncthreads() -> [before: fence, every thread] -> thread 0: cp.async.bulk.global.shared::cta per SF tile. The kernel is flagged under every reading in both versions (the TMA-loaded tile is read, then reloaded through the bar 0 hub); the site cells are not
  - before: source `st.shared` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:314-316; release `bar.sync|barrier.sync` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:319; sink `cp.async.bulk.global.shared::cta` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:352-356
  - after: source `st.shared` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:314-316; release `bar.sync|barrier.sync` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:321; sink `cp.async.bulk.global.shared::cta` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:351-355

| site | version | predicted cells (R / S / I / D) |
|---|---|---|
| simple | before | R c / S U / I c / D U |
| simple | after | R c / S c / I U / D U |
| pipelined | before | R c / S U / I c / D U |
| pipelined | after | R c / S c / I U / D U |

- **Fix should satisfy:** after: relaxed, strict
- **Expected changes (8):**
  - relaxed appears in after: target `cp.async.bulk.global.shared::cta` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:805-809 from `st.shared` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:95,97,694-696: false positive of the bar 0 hub: thread 0's bookkeeping stores (:95/:97 via find_group, :694-696) reach the TMA store through in(bar :100 or :699) -> hub -> out(bar :788) once the fence moved before :788; tagged one-location-only (different __shared__ arrays)
  - issuer appears in after: target `cp.async.bulk.global.shared::cta` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:805-809 from `st.shared` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:782: the site's own Issuer finding (also the after Issuer cell): thread 0 has no fence between the acquire bar :788 and its TMA store
  - strict disappears in after: target `bar.sync|barrier.sync` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:788 from `st.shared` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:783: the site's own Strict handoff (st :783 -> bar :788), fixed (also the Strict cells)
  - relaxed appears in after: target `cp.async.bulk.global.shared::cta` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:351-355 from `st.shared` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:95,97,210-213: bar 0 hub false positive, as in the simple kernel: bookkeeping stores (:95/:97 via find_group inlined at :190, :210-212) -> hub -> out(bar :321) -> TMA store
  - relaxed disappears in after: target `cp.async.bulk.tensor.2d.shared::cluster.global` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:267-275 from `st.shared` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:314-316: before: the scatter st :314 -> in(bar :319) -> hub -> out(bar :255 in load_chunk) -> next TMA load into the same buffer (w->async-w), a hub route that skips the fence :322; after, the fence :320 precedes every barrier on the store's paths
  - strict disappears in after: target `bar.sync|barrier.sync` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:319 from `st.shared` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:314-316: the site's own Strict handoff (st :314 -> bar :319), fixed (also the Strict cells)
  - issuer appears in after: target `cp.async.bulk.global.shared::cta` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:351-355 from `st.shared` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:314-316: the site's own Issuer finding (also the after Issuer cell): via the acquire bar :321
  - issuer appears in after: target `cp.async.bulk.tensor.2d.shared::cluster.global` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:267-275 from `st.shared` @ mx_kernels/mx_block_rearrange_2d_M_groups.cu:314-316: two Issuer findings (r->async-w and w->async-w) on the next TMA load via the new unfenced acquire bar :321 (before, out(bar :319) was followed by the fence :322). Their source sets equal those of the background findings via the other acquires (bar :100, :215, :255 and initialize_barriers' bar), so a scorer that keys findings without `via` sees no change

### `h2_fbgemm_hstu_5637`: FBGEMM #5637: HSTU FP8 forward V transpose (ldmatrix/stmatrix) with no fence before wgmma / TMA reload

- **Shape:** RAW stmatrix sVt -> NamedBarrier::sync + PipelineAsync commit -> wait -> PV wgmma; WAR ldmatrix sV -> consumer_release -> producer_acquire -> TMA reload; no fence
- **Links:** https://github.com/pytorch/FBGEMM/pull/5637 https://github.com/pytorch/FBGEMM/commit/43791a0ade113a0ad5530c2a4948870dd0f7e417
- **Versions:** before (upstream, bug): pytorch/FBGEMM@`3c4ae35dab80`; after (patch, merged): before + `h2_fbgemm_hstu_5637.patch`
- **Status note:** held-out: not compiled before the prereg freeze (D2); fetch() and build() written, not run. Expected cost: one HSTU FP8 instantiation per version, solo under the 6G cap (9G retry solo)
- **Upstream failure:** none known: the PR (Luca Wehrstedt, 2026-04-15, 'Add missing async proxy fence') reports no failure; the line landed upstream in #4998 (2026-07-25)
- **Site `transpose_raw`** (class tier1; entry compute_attn_ws_fp8): do_transpose_V (M:874/913/953): stmatrix of sVt (M:84) -> ProducerWG bar.sync (M:636) -> pipeline_vt.producer_commit (M:875/914/954) -> MMA WGs consumer_wait(pipeline_vt) (M:1548/1684/1817) -> PV wgmma reads sVt (M:1549/1686/1821)
  - before: source `stmatrix` @ hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:84; release `bar.sync|barrier.sync|mbarrier.arrive` @ hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:636-638,875,914,954; sink `wgmma.mma_async` @ hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:1549-1550,1686-1687,1821-1822
  - after: source `stmatrix` @ hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:84; release `bar.sync|barrier.sync|mbarrier.arrive` @ hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:637-639,876,915,955; sink `wgmma.mma_async` @ hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:1550-1551,1687-1688,1822-1823
- **Site `transpose_war`** (class tier1; entry compute_attn_ws_fp8): do_transpose_V: ldmatrix of the sV stage (M:72) -> ProducerWG bar.sync (M:636) -> pipeline_v.consumer_release (M:876/915/955) -> the elected producer thread's producer_acquire (M:903/942) -> TMA load of V into the same stage (M:904/943)
  - before: source `ldmatrix` @ hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:72; release `bar.sync|barrier.sync|mbarrier.arrive` @ hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:636-638,876,915,955; sink `cp.async.bulk.tensor` @ hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:861-866,904-909,943-948
  - after: source `ldmatrix` @ hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:72; release `bar.sync|barrier.sync|mbarrier.arrive` @ hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:637-639,877,916,956; sink `cp.async.bulk.tensor` @ hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:862-867,905-910,944-949

| site | version | predicted cells (R / S / I / D) |
|---|---|---|
| transpose_raw | before | R U / S U / I U / D U |
| transpose_raw | after | R c / S c / I U / D U |
| transpose_war | before | R U / S U / I U / D U |
| transpose_war | after | R c / S c / I U / D U |

- **Fix should satisfy:** after: relaxed, strict
- **Expected changes (3):**
  - relaxed disappears in after: target `cp.async.bulk.tensor` @ hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:718-722,852-859,887-892,926-931 from `ldmatrix|stmatrix` @ hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:72,84: transpose ldmatrix/stmatrix -> the TMA loads of K and Q (may-alias: the transpose touches sV/sVt, these write sK/sQ): the producer's new fence lies before them in program order
  - relaxed disappears in after: target `wgmma.mma_async` @ hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:1457-1458,1640-1641,1771-1772 from `ldmatrix|stmatrix` @ hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:72,84: stmatrix sVt -> the QK wgmma (reads sQ/sK; may-alias): blocked by the same fence
  - issuer disappears in after: target `cp.async.bulk.tensor` @ hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:718-722,852-859,887-892,926-931 from `ldmatrix|stmatrix` @ hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:72,84: issuer findings at the K/Q TMA loads whose source set includes the transpose: the elected producer thread now fences (M:636) between its own transpose and these loads; the epilogue sources (E:177, utils.h:400) keep their findings at the same targets

### `h3_deepep_642`: DeepEP #642: LL combine receive, generic reads of the TMA buffer before its TMA reload (WAR)

- **Shape:** WAR ld.shared (decode warps) -> mbarrier.arrive(empty) -> [TMA-load warp] mbarrier wait -> cp.async.bulk.shared::cluster.global (missing fence)
- **Links:** https://github.com/deepseek-ai/DeepEP/pull/642 https://github.com/deepseek-ai/DeepEP/commit/d4f41e4e93602a15e95f55f6ee8df8f1aaa0e4bb https://github.com/deepseek-ai/DeepEP/commit/1185547946bd549d804f8329442785c1976a93c8 https://github.com/deepseek-ai/DeepEP/issues/621
- **Versions:** before (upstream, bug): deepseek-ai/DeepEP@`723716fc11ee`; after (upstream, merged): deepseek-ai/DeepEP@`d4f41e4e9360`; after_first (patch, first-commit): before + `h3_deepep_642_first_commit.patch`
- **Status note:** note and models done 2026-12-06 (agent C1, about 3.5 h); build() written, not run (held-out)
- **Upstream failure:** issue #621 (2026-05-06, closed 2026-05-26 by a maintainer: 'Fixed in #642'): one GB200 NVL72 node, 4 GPUs, LL combine, topk=2, only rank 0 has tokens: T=256 correct 1024/1024, T=1024 correct 229/1024; a topk=8, H=7168 repro gave 74/1024 correct rows. The reporter's two fixes (replace the TMA load of rdma_recv_x by __ldg copies, or `fence.proxy.async` before tma_load_1d, i.e. issuer-side like the first commit) both made the first test pass. Not established: that the merged reader-side fence fixes it (no one reports a rerun), the combine precision (LogFMT or BF16), or any failure on H100/H800
- **Site `combine_recv_war`** (class tier1; entry combine): decode_and_accumulate's ld.shared of tma_ld_buffers[stage] (reduction warps, inlined at :1098/:1108) -> elected lane mbarrier.arrive(empty_barriers[stage]) :1118 -> TMA-load warp: mbarrier wait(empty) :1045 -> elected lane cp.async.bulk.shared::cluster.global into the same stage :1063
  - before: source `ld.shared` @ kernels/legacy/internode_ll.cu:689,692-693,695,707; release `mbarrier.arrive.shared` @ kernels/legacy/internode_ll.cu:1118; sink `cp.async.bulk.shared::cluster.global` @ kernels/legacy/internode_ll.cu:1063-1064
  - after: source `ld.shared` @ kernels/legacy/internode_ll.cu:689,692-693,695,707; release `mbarrier.arrive.shared` @ kernels/legacy/internode_ll.cu:1118; sink `cp.async.bulk.shared::cluster.global` @ kernels/legacy/internode_ll.cu:1063-1064
  - after_first: source `ld.shared` @ kernels/legacy/internode_ll.cu:689,692-693,695,707; release `mbarrier.arrive.shared` @ kernels/legacy/internode_ll.cu:1119; sink `cp.async.bulk.shared::cluster.global` @ kernels/legacy/internode_ll.cu:1064-1065

| site | version | predicted cells (R / S / I / D) |
|---|---|---|
| combine_recv_war | before | R U / S U / I U / D U |
| combine_recv_war | after | R c / S c / I U / D U |
| combine_recv_war | after_first | R c / S U / I c / D U |

- **Fix should satisfy:** after: relaxed, strict; after_first: relaxed, issuer
- **Expected changes (14):**
  - relaxed disappears in after: target `cp.async.bulk.shared::cluster.global` @ kernels/legacy/internode_ll.cu:1063-1064 from `ld.shared` @ kernels/legacy/internode_ll.cu:689,692-693,695,707: the site (also the Relaxed cells)
  - strict disappears in after: target `mbarrier.arrive.shared` @ kernels/legacy/internode_ll.cu:1118 from `ld.shared` @ kernels/legacy/internode_ll.cu:689,692-693,695,707: the site's handoff (decode reads, cast_info :1092 and log_amax/amin :1102/:1103 -> arrive :1118)
  - relaxed disappears in after: target `cp.async.bulk.shared::cluster.global` @ kernels/legacy/internode_ll.cu:827 from `ld.shared` @ kernels/legacy/internode_ll.cu:689,692-693,695,707: hub artifact: the receive-phase reads reached the send phase's TMA loads (which run earlier) through arrive(empty) -> mbar wildcard hub -> wait(full) :875; now fenced before the arrive
  - relaxed appears in after: target `cp.async.bulk.shared::cluster.global` @ kernels/legacy/internode_ll.cu:827 from `ld.shared` @ kernels/legacy/internode_ll.cu:1059: source-set churn, not a new route: the same send-load finding keeps only the producer's cast_info read :1059 once the decode reads drop out of its merged source set
  - relaxed disappears in after_first: target `cp.async.bulk.shared::cluster.global` @ kernels/legacy/internode_ll.cu:1063-1064 from `ld.shared` @ kernels/legacy/internode_ll.cu:689,692-693,695,707: the site (also the Relaxed cells)
  - issuer disappears in after_first: target `cp.async.bulk.shared::cluster.global` @ kernels/legacy/internode_ll.cu:1063-1064 from `ld.shared` @ kernels/legacy/internode_ll.cu:689,692-693,695,707: the site: every issuer finding on the receive load (via the empty wait :1045, the warp syncs, the named barrier :1029, the grid sync :976, ...) disappears
  - relaxed disappears in after_first: target `cp.async.bulk.shared::cluster.global` @ kernels/legacy/internode_ll.cu:1063-1064 from `ld.shared` @ kernels/legacy/internode_ll.cu:1059: the producer's own cast_info read :1059 (and the send phase's ld.shared :580) before its TMA load, program order in one lane; LogFMT instantiations only; disjoint buffers (may-alias tag)
  - relaxed disappears in after_first: target `cp.async.bulk.shared::cluster.global` @ kernels/legacy/internode_ll.cu:1063-1064 from `st.shared` @ kernels/legacy/internode_ll.cu:599,625-630,660-661,668: logfmt_check_amaxmin's st.shared :660/:661/:668 (other producer lanes, through __syncwarp :669) and the send phase's LogFMT stores :599/:625-630 (program order); LogFMT only; disjoint buffers
  - issuer disappears in after_first: target `cp.async.bulk.shared::cluster.global` @ kernels/legacy/internode_ll.cu:1063-1064 from `st.shared` @ kernels/legacy/internode_ll.cu:599,625-630,660-661,668: the issuer and same-thread findings of the same stores
  - issuer disappears in after_first: target `cp.async.bulk.shared::cluster.global` @ kernels/legacy/internode_ll.cu:1063-1064 from `ld.shared` @ kernels/legacy/internode_ll.cu:1059: same-thread (the cast_info read :1059 -> TMA load)
  - strict disappears in after_first: target `mbarrier.arrive.expect_tx` @ kernels/legacy/internode_ll.cu:1065 from `ld.shared` @ kernels/legacy/internode_ll.cu:1059: handoff of the producer's read :1059 to its own arrive.expect_tx :1065: the fence now sits between
  - strict disappears in after_first: target `cp.async.bulk.shared::cluster.global` @ kernels/legacy/internode_ll.cu:1063-1064 from `ld.shared` @ kernels/legacy/internode_ll.cu:1059: same-thread (:1059 -> TMA load)
  - relaxed disappears in after_first: target `cp.async.bulk.shared::cluster.global` @ kernels/legacy/internode_ll.cu:827 from `ld.shared` @ kernels/legacy/internode_ll.cu:1059: source-set churn on the send-load hub artifact: :1059 is now fenced before every release
  - relaxed appears in after_first: target `cp.async.bulk.shared::cluster.global` @ kernels/legacy/internode_ll.cu:827 from `ld.shared` @ kernels/legacy/internode_ll.cu:689,692-693,695,707: the same send-load hub artifact with only the decode reads left in its source set

### `a1_tilelang_2634`: TileLang #2634: no fence.proxy.async before sparse wgmma (T.gemm_sp) after generic stores

- **Shape:** RAW st.shared -> wgmma.mma_async.sp (missing fence; compiler pass misses the opcode)
- **Links:** https://github.com/tile-ai/tilelang/issues/2634 https://github.com/tile-ai/tilelang/pull/3139 https://github.com/tile-ai/tilelang/commit/c9192939ceefc0cdf9f72e9ee6284b843c7f855b
- **Versions:** before (upstream, bug): tile-ai/tilelang@`7e3bbf3703e7`, `tilelang==0.1.14`; after (compiler, merged): before source, `tilelang==0.1.15`
- **Upstream failure:** none reported
- **Site `b_s_store_to_wgmma_sp`** (class tier1; entry main_kernel): RAW: every consumer thread's st.shared into B_s (the `B_s += 3` loop), bar.sync 3,128, then the warpgroup's wgmma.mma_async.sp reads B_s through its descriptor
  - before: source `st.shared` @ issue2634_sparse.sm_90a.cu:85; release `bar.sync|barrier.sync`; sink `wgmma.mma_async.sp`
  - after: source `st.shared` @ issue2634_sparse.sm_90a.cu:85; release `bar.sync|barrier.sync`; sink `wgmma.mma_async.sp`

| site | version | predicted cells (R / S / I / D) |
|---|---|---|
| b_s_store_to_wgmma_sp | before | R U / S U / I U / D U |
| b_s_store_to_wgmma_sp | after | R c / S U / I c / D U |

- **Fix should satisfy:** after: relaxed, issuer
- **Expected changes (3):**
  - relaxed disappears in after: target `cp.async.bulk.tensor` from `ld.shared`: WAR: the consumer's generic reads of B_s / E_s, then the producer's TMA reload after the empty-barrier hand-off; 0.1.15's fence sits between the reads and the arrive
  - relaxed disappears in after: target `cp.async.bulk.tensor` from `st.shared`: WAW: the consumer's st.shared to B_s (and E_s, which the address analysis cannot separate from the TMA tiles), then the TMA reload; fenced in 0.1.15
  - strict disappears in after: target `mbarrier.arrive` from `ld.shared`: the consumer's ld.shared of E_s (E_local, after the last bar.sync) handed off by the empty-barrier arrive: 0.1.15's fence now sits between them

### `a4_cutlass_3721`: CUTLASS #3721: SM90 cp.async + GMMA mainloop, no fence between cp.async/clear() writes and wgmma

- **Shape:** RAW cp.async (mbarrier completion) and clear() st -> producer_commit(cpasync_barrier_arrive) -> consumer_wait -> wgmma, no fence
- **Links:** https://github.com/NVIDIA/cutlass/issues/3721 https://github.com/NVIDIA/cutlass/pull/3724
- **Versions:** before (upstream, bug): NVIDIA/cutlass@`0383f97e1618`; after (patch, open-pr): before + `a4_cutlass_3721_pr3724.patch`
- **Upstream failure:** none: the issue says it was not run on hardware; the CPSC 521 probes (mpa_ca, and mbar_ref_st through this cp.async.mbarrier.arrive hand-off) never showed a stale read
- **Site `cpasync_wgmma`** (class tier1; entry MainloopSm90CpAsyncGmmaWarpSpecialized): cp.async copies (:271/:281/:305/:306) completing through cp.async.mbarrier.arrive (:291/:310; the checker's cpasync_mbar source sits on that instruction) -> consumer try_wait/wait (:410/:411, :459/:460) -> wgmma (:421, :467). Strict reports it 'unfixable' whatever the fences (target = the wgmma)
  - before: source `cp.async.mbarrier.arrive` @ cutlass/gemm/collective/sm90_mma_multistage_gmma_ss_warpspecialized.hpp:291,310; release `cp.async.mbarrier.arrive|mbarrier.arrive` @ cutlass/gemm/collective/sm90_mma_multistage_gmma_ss_warpspecialized.hpp:291,310; sink `wgmma.mma_async` @ cutlass/gemm/collective/sm90_mma_multistage_gmma_ss_warpspecialized.hpp:421,443,467
  - after: source `cp.async.mbarrier.arrive` @ cutlass/gemm/collective/sm90_mma_multistage_gmma_ss_warpspecialized.hpp:291,310; release `cp.async.mbarrier.arrive|mbarrier.arrive` @ cutlass/gemm/collective/sm90_mma_multistage_gmma_ss_warpspecialized.hpp:291,310; sink `wgmma.mma_async` @ cutlass/gemm/collective/sm90_mma_multistage_gmma_ss_warpspecialized.hpp:423,447,473
- **Site `zfill_wgmma`** (class tier1; entry MainloopSm90CpAsyncGmmaWarpSpecialized): clear(tAsA/tBsB) residue-K zero fill (generic st.u16 via cute/algorithm/fill.hpp:73, :274/:284) -> producer_commit :291 (Strict handoff target: the cp.async.mbarrier.arrive) -> consumer wait -> wgmma
  - before: source `st.` @ cutlass/gemm/collective/sm90_mma_multistage_gmma_ss_warpspecialized.hpp:274,284; release `cp.async.mbarrier.arrive|mbarrier.arrive` @ cutlass/gemm/collective/sm90_mma_multistage_gmma_ss_warpspecialized.hpp:291,310; sink `wgmma.mma_async` @ cutlass/gemm/collective/sm90_mma_multistage_gmma_ss_warpspecialized.hpp:421,443,467
  - after: source `st.` @ cutlass/gemm/collective/sm90_mma_multistage_gmma_ss_warpspecialized.hpp:274,284; release `cp.async.mbarrier.arrive|mbarrier.arrive` @ cutlass/gemm/collective/sm90_mma_multistage_gmma_ss_warpspecialized.hpp:291,310; sink `wgmma.mma_async` @ cutlass/gemm/collective/sm90_mma_multistage_gmma_ss_warpspecialized.hpp:423,447,473

| site | version | predicted cells (R / S / I / D) |
|---|---|---|
| cpasync_wgmma | before | R U / S U / I U / D U |
| cpasync_wgmma | after | R c / S U / I c / D U |
| zfill_wgmma | before | R U / S U / I U / D U |
| zfill_wgmma | after | R c / S U / I c / D U |

- **Fix should satisfy:** after: relaxed, issuer

### `a5_fa3_3009`: FlashAttention-3 PR #3009: PackGQA/PagedKV Q by cp.async -> barrier_Q -> QK wgmma, no fence

- **Shape:** RAW cp.async Q -> cpasync_barrier_arrive + arrive(barrier_Q) -> wait -> QK wgmma, no fence
- **Links:** https://github.com/Dao-AILab/flash-attention/pull/3009 https://github.com/NVIDIA/cutlass/issues/3721
- **Versions:** before (upstream, bug): Dao-AILab/flash-attention@`a135446e42dc`; after (patch, open-pr): before + `a5_fa3_3009.patch`
- **Upstream failure:** none: the PR says 'found by reading FA3's PTX against the ISA; we have not seen wrong output'; the CPSC 521 mpa_ca probe (TMA-store reader) never showed a stale tile after a completed wait
- **Site `q_cpasync`** (class tier1; entry FlashAttnFwdSm90): PackGQAManager::load_Q cp.async.cg zfill (pack_gqa.h:118 via M:840) -> cp.async.mbarrier.arrive + mbarrier.arrive on barrier_Q (M:842/843) -> MMA warp groups barrier_Q.wait (M:1124) -> pipeline_k wait -> QK wgmma (M:1169, :1207). Before: a cpasync_mbar source (Strict 'unfixable'); after: a cpasync_wait source at the wait_all, fenced at :845
  - before: source `cp.async` @ hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:840,842; release `cp.async.mbarrier.arrive|mbarrier.arrive` @ hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:842-843; sink `wgmma.mma_async` @ hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:1169,1207
  - after: source `cp.async` @ hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:840,844,847; release `cp.async.mbarrier.arrive|mbarrier.arrive` @ hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:847-848; sink `wgmma.mma_async` @ hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:1177,1215

| site | version | predicted cells (R / S / I / D) |
|---|---|---|
| q_cpasync | before | R U / S U / I U / D U |
| q_cpasync | after | R c / S c / I U / D U |

- **Fix should satisfy:** after: relaxed, strict
- **Expected changes (5):**
  - relaxed disappears in after: target `cp.async.bulk.tensor` @ hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:815,878,881,892 from `cp.async` @ hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:840,842: Q copies -> TMA K/V loads (w->async-w, may-alias; fp-disjoint in P3, bughunt-fa3 row C): the producer's new fence after the wait_all blocks them
  - relaxed disappears in after: target `wgmma.mma_async` @ hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:1212,1270 from `cp.async` @ hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:840,842: Q copies -> PV wgmma (reads sV; disjoint in reality): blocked by the same fence
  - strict disappears in after: target `cp.async.bulk.tensor|wgmma.mma_async` @ hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:815,878,881,892,1169,1207,1212,1270 from `cp.async` @ hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:840,842: the Q cpasync_mbar source's one 'unfixable' finding (at the first TMA K load, M:815, in the model); the after's cpasync_wait source is fenced in program order
  - issuer disappears in after: target `cp.async.bulk.tensor|wgmma.mma_async` @ hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:815,878,881,892,1212,1270 from `cp.async` @ hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:840,842: issuer findings at the TMA K/V loads and PV wgmma whose sources include the Q copies: they remain after the fix, with the wait_all (M:844) as the Q source (next entry); the predicate method sees a source change as disappear + appear
  - issuer appears in after: target `cp.async.bulk.tensor|wgmma.mma_async` @ hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:815,886,889,900,1220,1278 from `cp.async` @ hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:840,844,847: the same issuer findings, Q source now the cp.async.wait_all

### `a6_tilelang_3446`: TileLang #3446: FlashAttention epilogue fence in the elected thread after the barrier (MT-only)

- **Shape:** RAW stmatrix -> bar.sync 3,128 -> [elected] fence -> TMA store (misplaced: issuer-side fence)
- **Links:** https://github.com/tile-ai/tilelang/issues/3446 https://github.com/tile-ai/tilelang/pull/3462 https://github.com/tile-ai/tilelang/commit/4d467bb85161cd1d1047d4748715ec05a99a6014 https://github.com/tile-ai/tilelang/commit/ce8e4bdf51bef782b037f7cdf388f5d56b8523ea
- **Versions:** before (upstream, bug): tile-ai/tilelang@`640fdcae3cd9`, `tilelang==0.1.16`; after_final (patch, open-pr): before + `a6_tilelang_3446_after_final.patch`; after_first (patch, first-commit): before + `a6_tilelang_3446_after_first.patch`
- **Upstream failure:** none from this placement: #3446 reports 0 stale in 56-79 million CTA runs of the issuer-side placement; its 10.7% stale figure is a separate no-fence stmatrix litmus test (CPSC 521 handoff, TileLang row)
- **Site `epilogue_O`** (class strict-only; entry main_kernel): stmatrix O_shared (every consumer thread) -> bar.sync 3,128 -> elected thread: fence (before only) -> cp.async.bulk.global.shared::cta (TMA store of O)
  - before: source `stmatrix` @ fa_fwd.sm_90a.cu:233; fa_fwd.sm_100a.cu:220; release `bar.sync` @ fa_fwd.sm_90a.cu:235; fa_fwd.sm_100a.cu:222; sink `cp.async.bulk.global.shared` @ fa_fwd.sm_90a.cu:238; fa_fwd.sm_100a.cu:225
  - after_final: source `stmatrix` @ fa_fwd.sm_90a.cu:233; fa_fwd.sm_100a.cu:220; release `bar.sync` @ fa_fwd.sm_90a.cu:236; fa_fwd.sm_100a.cu:223; sink `cp.async.bulk.global.shared` @ fa_fwd.sm_90a.cu:238; fa_fwd.sm_100a.cu:225
  - after_first: source `stmatrix` @ fa_fwd.sm_90a.cu:233; fa_fwd.sm_100a.cu:220; release `bar.sync` @ fa_fwd.sm_90a.cu:235; fa_fwd.sm_100a.cu:222; sink `cp.async.bulk.global.shared` @ fa_fwd.sm_90a.cu:238; fa_fwd.sm_100a.cu:225

| site | version | predicted cells (R / S / I / D) |
|---|---|---|
| epilogue_O | before | R c / S U / I c / D U |
| epilogue_O | after_final | R c / S c / I U / D U |
| epilogue_O | after_first | R c / S U / I c / D U |

- **Fix should satisfy:** after_final: relaxed, strict; after_first: relaxed, issuer

### `b1_triton_7262`: Triton #7262: no fence.proxy.async between generic reads of a buffer and a TMA load over it

- **Shape:** WAR ld.shared (local_load + reduction scratch) -> TMA load into the same buffer, persistent loop
- **Links:** https://github.com/triton-lang/triton/pull/7262 https://github.com/triton-lang/triton/commit/d4432f6b89ef554007a53ef90f2499d90792d7e7
- **Versions:** before (upstream, bug): triton-lang/triton@`c817b9b63d40`, `triton==3.4.0`; after (compiler, merged): before source, `triton==3.5.0`
- **Upstream failure:** none reported
- **Site `x_reads_to_tma_reload`** (class tier1; entry persistent_rmsnorm_tma): WAR/WAW: every thread's generic reads of the TMA tile x (local_load) and the row-sum scratch (st/ld.shared at offset 0, aliasing x), then the next iteration's TMA load into x, issued by elected lanes after bar.sync
  - before: source `ld.shared|ldmatrix|st.shared` @ triton_issue7262_kernels.py:14-15; release `bar.sync|barrier.sync`; sink `cp.async.bulk.tensor` @ triton_issue7262_kernels.py:14
  - after: source `ld.shared|ldmatrix|st.shared` @ triton_issue7262_kernels.py:14-15; release `bar.sync|barrier.sync`; sink `cp.async.bulk.tensor` @ triton_issue7262_kernels.py:14

| site | version | predicted cells (R / S / I / D) |
|---|---|---|
| x_reads_to_tma_reload | before | R U / S U / I U / D U |
| x_reads_to_tma_reload | after | R U / S U / I U / D U |

- **Fix should satisfy:** after: relaxed, strict

### `b2_flashinfer_6138`: FlashInfer #6138: pinned NVFP4 MSA decode, generic st.shared of K/P/V -> __syncthreads -> tcgen05.mma with no proxy fence

- **Shape:** RAW st.shared (all threads) -> __syncthreads -> elected tcgen05.mma, x4 (missing fence)
- **Links:** https://github.com/flashinfer-ai/flashinfer/pull/6138 https://github.com/flashinfer-ai/flashinfer/commit/84eb132c81cddec73cf1d5343bd2a1424bc08af8 https://github.com/flashinfer-ai/flashinfer/blob/f77a20b2afb9664b5d2be3b452ee460fa61e2f64/csrc/msa_decode_nvfp4_specialized.cu#L1867-L1880
- **Versions:** before (upstream, bug): flashinfer-ai/flashinfer@`f77a20b2afb9`; after (upstream, merged): flashinfer-ai/flashinfer@`84eb132c81cd`
- **Status note:** note and model done 2026-12-06 (about 1 h 40 min); build() written, not run (held-out)
- **Upstream failure:** wrong output (run-to-run non-determinism) before the fix: b64 pinned split-1 51/3000 calls on GR100 and 3/3000 on B200, b128 96/3000 and 19/3000; 0/3000 after (PR #6138)
- **Site `qk_first`** (class tier1; entry kernel_msa_decode_nvfp4_kv_paged_pinned): store_tile(K first half) -> __syncthreads -> elected: tcgen05.mma S=K.Q^T (tiles 0..kHalf)
  - before: source `st.` @ csrc/msa_decode_nvfp4_specialized.cu:1867; release `bar.sync|barrier.sync` @ csrc/msa_decode_nvfp4_specialized.cu:1872; sink `tcgen05.mma` @ csrc/msa_decode_nvfp4_specialized.cu:1880-1881
  - after: source `st.` @ csrc/msa_decode_nvfp4_specialized.cu:1872; release `bar.sync|barrier.sync` @ csrc/msa_decode_nvfp4_specialized.cu:1878; sink `tcgen05.mma` @ csrc/msa_decode_nvfp4_specialized.cu:1886-1887
- **Site `qk_second`** (class tier1; entry kernel_msa_decode_nvfp4_kv_paged_pinned): store_tile(K second half) -> __syncthreads -> elected: tcgen05.mma (tiles kHalf..kChunk)
  - before: source `st.` @ csrc/msa_decode_nvfp4_specialized.cu:1889; release `bar.sync|barrier.sync` @ csrc/msa_decode_nvfp4_specialized.cu:1893; sink `tcgen05.mma` @ csrc/msa_decode_nvfp4_specialized.cu:1901-1903
  - after: source `st.` @ csrc/msa_decode_nvfp4_specialized.cu:1895; release `bar.sync|barrier.sync` @ csrc/msa_decode_nvfp4_specialized.cu:1900; sink `tcgen05.mma` @ csrc/msa_decode_nvfp4_specialized.cu:1908-1910
- **Site `pv_first`** (class tier1; entry kernel_msa_decode_nvfp4_kv_paged_pinned): softmax st.shared of P (sP) -> __syncthreads [-> rescale __syncthreads when c != 0] -> elected: tcgen05.mma O+=P.V (first half)
  - before: source `st.` @ csrc/msa_decode_nvfp4_specialized.cu:2001; release `bar.sync|barrier.sync` @ csrc/msa_decode_nvfp4_specialized.cu:2005; sink `tcgen05.mma` @ csrc/msa_decode_nvfp4_specialized.cu:2036-2037
  - after: source `st.` @ csrc/msa_decode_nvfp4_specialized.cu:2008; release `bar.sync|barrier.sync` @ csrc/msa_decode_nvfp4_specialized.cu:2013; sink `tcgen05.mma` @ csrc/msa_decode_nvfp4_specialized.cu:2044-2045
- **Site `pv_second`** (class tier1; entry kernel_msa_decode_nvfp4_kv_paged_pinned): store_tile(V second half) [-> mbarrier_wait when split != 1] -> __syncthreads -> elected: tcgen05.mma O+=P.V (second half)
  - before: source `st.` @ csrc/msa_decode_nvfp4_specialized.cu:2047; release `bar.sync|barrier.sync` @ csrc/msa_decode_nvfp4_specialized.cu:2058; sink `tcgen05.mma` @ csrc/msa_decode_nvfp4_specialized.cu:2067-2068
  - after: source `st.` @ csrc/msa_decode_nvfp4_specialized.cu:2055; release `bar.sync|barrier.sync` @ csrc/msa_decode_nvfp4_specialized.cu:2067; sink `tcgen05.mma` @ csrc/msa_decode_nvfp4_specialized.cu:2076-2077

| site | version | predicted cells (R / S / I / D) |
|---|---|---|
| qk_first | before | R U / S U / I U / D U |
| qk_first | after | R c / S c / I U / D U |
| qk_second | before | R U / S U / I U / D U |
| qk_second | after | R c / S c / I U / D U |
| pv_first | before | R U / S U / I U / D U |
| pv_first | after | R c / S c / I U / D U |
| pv_second | before | R U / S U / I U / D U |
| pv_second | after | R c / S c / I U / D U |

- **Fix should satisfy:** after: relaxed, strict
- **Expected changes (1):**
  - relaxed appears in after: target `tcgen05.mma` @ csrc/msa_decode_nvfp4_specialized.cu:1886-1887,1908-1910,2044-2045,2076-2077 from `st.` @ csrc/msa_decode_nvfp4_specialized.cu:1786: not a new pair: the before's Relaxed finding at each of the four MMAs minus the fixed K/P/V sources. The rest (Q staging 1786, the TMEM slot written by tcgen05.alloc, the bookkeeping stores, V first half, sS, the epilogue) still reach the MMAs through the one bar 0 hub (tag alt-route-fenced): a new finding key, the same false positive as before

### `b3_trtllm_17621`: TensorRT-LLM #17621: fused MoE all-to-all receiver, generic unpack writes in shared memory -> __syncwarp -> lane 0 cp.async.bulk S2G with no proxy fence

- **Shape:** RAW st.shared (all lanes: LL128 unpack + field memmove) -> __syncwarp -> lane 0 cp.async.bulk.global.shared::cta (missing fence; fix fences after the memmove's own __syncwarps)
- **Links:** https://github.com/NVIDIA/TensorRT-LLM/pull/17621 https://github.com/NVIDIA/TensorRT-LLM/commit/e5323835d8ae4748f85c2eea65f2241d73e9fec7 https://github.com/NVIDIA/TensorRT-LLM/blob/2562a0a3d8f4729847552fbc6d1b7a35189228a9/cpp/tensorrt_llm/kernels/fusedMoeCommKernels.cu#L680-L695 https://github.com/NVIDIA/TensorRT-LLM/pull/20221
- **Versions:** before (upstream, bug): NVIDIA/TensorRT-LLM@`2562a0a3d8f4`; after (upstream, merged): NVIDIA/TensorRT-LLM@`e5323835d8ae`
- **Status note:** note and model done 2026-12-06 (about 1 h 15 min); build() written, not run (held-out)
- **Upstream failure:** none reported
- **Site `unpack_s2g`** (class tier1; entry moeAllToAllKernel): doReceive: protoUnpack + unpackAllFields st.shared (every lane) -> __syncwarp(s) -> s2gAllFields: [after: fence; __syncwarp] -> lane 0 cp.async.bulk S2G of each field
  - before: source `st.` @ cpp/tensorrt_llm/kernels/fusedMoeCommKernels.cu:553,924; release `bar.warp.sync` @ cpp/tensorrt_llm/kernels/fusedMoeCommKernels.cu:553,555,687,924; sink `cp.async.bulk.global.shared` @ cpp/tensorrt_llm/kernels/fusedMoeCommKernels.cu:692
  - after: source `st.` @ cpp/tensorrt_llm/kernels/fusedMoeCommKernels.cu:553,929; release `bar.warp.sync` @ cpp/tensorrt_llm/kernels/fusedMoeCommKernels.cu:553,555,693,929; sink `cp.async.bulk.global.shared` @ cpp/tensorrt_llm/kernels/fusedMoeCommKernels.cu:697

| site | version | predicted cells (R / S / I / D) |
|---|---|---|
| unpack_s2g | before | R U / S U / I U / D U |
| unpack_s2g | after | R U / S U / I U / D U |

- **Fix should satisfy:** after: relaxed, strict
- **Expected changes (3):**
  - relaxed disappears in after: target `cp.async.bulk.shared::cta.global|cp.async.bulk.shared::cluster.global` @ cpp/tensorrt_llm/kernels/fusedMoeCommKernels.cu:823,911 from `ld.shared` @ cpp/tensorrt_llm/kernels/fusedMoeCommKernels.cu:669,673: WAR: s2gBasicFields' ld.shared of the slots/scales -> the next token's TMA load (G2S) into the same buffer; the new fence follows those reads
  - strict disappears in after: target `bar.warp.sync` @ cpp/tensorrt_llm/kernels/fusedMoeCommKernels.cu:687 from `ld.shared` @ cpp/tensorrt_llm/kernels/fusedMoeCommKernels.cu:669,673: the reads' hand-off __syncwarp (687) is gone; their new hand-off (693) is fenced
  - issuer disappears in after: target `cp.async.bulk.shared::cta.global|cp.async.bulk.shared::cluster.global` @ cpp/tensorrt_llm/kernels/fusedMoeCommKernels.cu:911: issuer findings at the receiver's TMA load via acquires before the new fence: the backward reach from the load now stops at the fence

### `b4_tilelang_1850`: TileLang #1850: cp.async treated as async proxy, no effective fence before wgmma

- **Shape:** RAW cp.async (completed at cp.async.wait_group) -> wgmma.mma_async, pipelined GEMM without TMA
- **Links:** https://github.com/tile-ai/tilelang/pull/1850 https://github.com/tile-ai/tilelang/commit/a60d619b3d4b7aee13f4f28427727ec5d0bec4dd
- **Versions:** before (upstream, bug): tile-ai/tilelang@`41b25527cd67`, `tilelang==0.1.8`; after (compiler, merged): before source, `tilelang==0.1.9`
- **Upstream failure:** none reported
- **Site `cpasync_to_wgmma_mainloop`** (class tier1; entry any): RAW: every thread's cp.async into the A/B ring, completed at its cp.async.wait_group 2 (the checker's source is the wait), bar.sync (__syncthreads), then the warpgroup's wgmma on that stage, in the main loop
  - before: source `cp.async.wait_group` @ gemm.sm_90a.cu:51; release `bar.sync|barrier.sync`; sink `wgmma.mma_async` @ gemm.sm_90a.cu:53
  - after: source `cp.async.wait_group` @ gemm.sm_90a.cu:51; release `bar.sync|barrier.sync`; sink `wgmma.mma_async` @ gemm.sm_90a.cu:65

| site | version | predicted cells (R / S / I / D) |
|---|---|---|
| cpasync_to_wgmma_mainloop | before | R U / S U / I U / D U |
| cpasync_to_wgmma_mainloop | after | R c / S U / I c / D U |

- **Fix should satisfy:** after: relaxed, issuer
- **Expected changes (6):**
  - relaxed disappears in after: target `wgmma.mma_async` @ gemm.sm_90a.cu:57,60: line-shift artifact: the epilogue is unfenced in both versions; only its .cu lines move
  - relaxed appears in after: target `wgmma.mma_async` @ gemm.sm_90a.cu:86,106: line-shift artifact: the epilogue is unfenced in both versions; only its .cu lines move
  - strict disappears in after: target `bar.sync|barrier.sync` @ gemm.sm_90a.cu:56,59: line-shift artifact: the epilogue is unfenced in both versions; only its .cu lines move
  - strict appears in after: target `bar.sync|barrier.sync` @ gemm.sm_90a.cu:74,94: line-shift artifact: the epilogue is unfenced in both versions; only its .cu lines move
  - issuer disappears in after: target `wgmma.mma_async` @ gemm.sm_90a.cu:57,60: line-shift artifact: the epilogue is unfenced in both versions; only its .cu lines move
  - issuer appears in after: target `wgmma.mma_async` @ gemm.sm_90a.cu:86,106: line-shift artifact: the epilogue is unfenced in both versions; only its .cu lines move

### `b5_flashinfer_7428`: FlashInfer #7428: Cake StepFun MoE, SFB loader cp.async -> wait_group -> remote mbarrier.arrive -> leader CTA tcgen05.cp.cta_group::2 with no proxy fence

- **Shape:** RAW cp.async.ca (non-bulk, generic proxy) -> cp.async.wait_group -> mbarrier.arrive.release (remote, to the pair's leader CTA) -> try_wait -> tcgen05.cp.cta_group::2 (reads both CTAs' shared memory); the fix fences after each wait_group
- **Links:** https://github.com/flashinfer-ai/flashinfer/pull/7428 https://github.com/flashinfer-ai/flashinfer/commit/6bd679e419be65e18c552edf3c7ab00a613f06d1 https://github.com/flashinfer-ai/flashinfer/blob/05e425835b0abc8ee57852ee1815e67e937f0ccc/flashinfer/experimental/cake_stepfun_moe/csrc/cake_stepfun_moe/cake_stepfun_moe_c16c727913eac39c7f25_kernel.cu#L660-L715
- **Versions:** before (upstream, bug): flashinfer-ai/flashinfer@`05e425835b0a`; after (upstream, merged): flashinfer-ai/flashinfer@`6bd679e419be`
- **Status note:** note and model done 2026-12-06; build() written, not run (held-out)
- **Upstream failure:** none reported
- **Site `sfb_cp`** (class out-of-model; entry kernel_cake_stepfun_moe_c16c727913eac39c7f25): load_sfb (every CTA): cp.async.ca x4 -> commit -> wait_group 1|0 -> [after: fence] -> mbarrier.arrive.release.cta.shared::cluster [sfb_full & 0xFEFFFFFF] (the leader CTA's) -> copy_sfab_mma (leader only): try_wait sfb_full -> tcgen05.fence::after_thread_sync -> tcgen05.cp.cta_group::2 of SFB (reads the pair's two CTAs)
  - before: source `cp.async.wait_group` @ flashinfer/experimental/cake_stepfun_moe/csrc/cake_stepfun_moe/cake_stepfun_moe_c16c727913eac39c7f25_kernel.cu:700,709; release `mbarrier.arrive` @ flashinfer/experimental/cake_stepfun_moe/csrc/cake_stepfun_moe/cake_stepfun_moe_c16c727913eac39c7f25_kernel.cu:701-703,710-712; sink `tcgen05.cp` @ flashinfer/experimental/cake_stepfun_moe/csrc/cake_stepfun_moe/cake_stepfun_moe_c16c727913eac39c7f25_kernel.cu:1094-1098,1105-1109,1116-1120,1127-1131
  - after: source `cp.async.wait_group` @ flashinfer/experimental/cake_stepfun_moe/csrc/cake_stepfun_moe/cake_stepfun_moe_c16c727913eac39c7f25_kernel.cu:700,710; release `mbarrier.arrive` @ flashinfer/experimental/cake_stepfun_moe/csrc/cake_stepfun_moe/cake_stepfun_moe_c16c727913eac39c7f25_kernel.cu:702-704,712-714; sink `tcgen05.cp` @ flashinfer/experimental/cake_stepfun_moe/csrc/cake_stepfun_moe/cake_stepfun_moe_c16c727913eac39c7f25_kernel.cu:1096-1100,1107-1111,1118-1122,1129-1133

| site | version | predicted cells (R / S / I / D) |
|---|---|---|
| sfb_cp | before | R U / S c / I U / D U |
| sfb_cp | after | R c / S c / I U / D U |

- **Fix should satisfy:** after: relaxed, strict
- **Expected changes (4):**
  - relaxed disappears in after: target `tcgen05.cp` @ flashinfer/experimental/cake_stepfun_moe/csrc/cake_stepfun_moe/cake_stepfun_moe_c16c727913eac39c7f25_kernel.cu:1072-1076,1083-1087 from `cp.async.wait_group` @ flashinfer/experimental/cake_stepfun_moe/csrc/cake_stepfun_moe/cake_stepfun_moe_c16c727913eac39c7f25_kernel.cu:700,709: cluster scope: the same SFB completions reach the SFA tcgen05.cp (address-insensitive pairing; SFA itself is TMA-loaded); the fence cuts them
  - relaxed disappears in after: target `tcgen05.mma` @ flashinfer/experimental/cake_stepfun_moe/csrc/cake_stepfun_moe/cake_stepfun_moe_c16c727913eac39c7f25_kernel.cu:1139-1161 from `cp.async.wait_group` @ flashinfer/experimental/cake_stepfun_moe/csrc/cake_stepfun_moe/cake_stepfun_moe_c16c727913eac39c7f25_kernel.cu:700,709: cluster scope: SFB completions -> the block-scaled tcgen05.mma.cta_group::2 (it reads A/B shared memory, not SFB); the fence cuts them
  - relaxed disappears in after: target `cp.async.bulk.tensor` @ flashinfer/experimental/cake_stepfun_moe/csrc/cake_stepfun_moe/cake_stepfun_moe_c16c727913eac39c7f25_kernel.cu:448 from `cp.async.wait_group` @ flashinfer/experimental/cake_stepfun_moe/csrc/cake_stepfun_moe/cake_stepfun_moe_c16c727913eac39c7f25_kernel.cu:700,709: CTA scope: SFB completions -> sfb_full -> MMA warp -> tcgen05.commit mma_full -> epilogue -> bar 7 -> TMA store of epi_staging (a real chain, different memory: may-alias only); the fence cuts it
  - strict disappears in after: target `mbarrier.arrive` @ flashinfer/experimental/cake_stepfun_moe/csrc/cake_stepfun_moe/cake_stepfun_moe_c16c727913eac39c7f25_kernel.cu:701-703,710-712 from `cp.async.wait_group` @ flashinfer/experimental/cake_stepfun_moe/csrc/cake_stepfun_moe/cake_stepfun_moe_c16c727913eac39c7f25_kernel.cu:700,709: CTA scope: the Strict hand-off of each SFB completion at its sfb_full arrive (a hand-off finding's scope follows its source, which is local); fenced in the after

### `b6_triton_6405`: Triton #6405: no fence.proxy.async between generic stores of MMA operands and tcgen05.mma

- **Shape:** RAW st.shared (operands from registers) -> bar.sync -> elected tcgen05.mma, matmul loop
- **Links:** https://github.com/triton-lang/triton/pull/6405 https://github.com/triton-lang/triton/commit/8a1a77ac3b1cd8a9f17e62f04560410858620cf7
- **Versions:** before (upstream, bug): triton-lang/triton@`d654e0f2d91f`, `triton==3.3.1`; after (compiler, merged): before source, `triton==3.4.0`
- **Upstream failure:** none reported
- **Site `ab_stores_to_tcgen05_mma`** (class tier1; entry matmul_kernel): RAW: every thread's st.shared of its part of the A and B tiles (tl.load into registers, then local_alloc for tl.dot), bar.sync, then one elected thread's tcgen05.mma
  - before: source `st.shared` @ 03_matrix_multiplication_kernels.py:62-63; release `bar.sync|barrier.sync`; sink `tcgen05.mma` @ 03_matrix_multiplication_kernels.py:65
  - after: source `st.shared` @ 03_matrix_multiplication_kernels.py:62-63; release `bar.sync|barrier.sync`; sink `tcgen05.mma` @ 03_matrix_multiplication_kernels.py:65

| site | version | predicted cells (R / S / I / D) |
|---|---|---|
| ab_stores_to_tcgen05_mma | before | R U / S U / I U / D U |
| ab_stores_to_tcgen05_mma | after | R c / S c / I U / D U |

- **Fix should satisfy:** after: relaxed, strict

### File hashes (generated)

| file | sha256 |
|---|---|
| `fencecut/__init__.py` | `1acb41bfb7ed0c57cb2bf0dad46b11a64ac5e574227fd18d9625cb4e28e89d6e` |
| `fencecut/address.py` | `121c7ef88b23042130ec8090395d2405a8733c4c95fc4ed035e36bbd7c17f4cd` |
| `fencecut/asyncgen.py` | `5f022d00ea9fa9fcde202a6df873c4476ec25e2bf92d99bfe5416bbde5b93d31` |
| `fencecut/cfg.py` | `fc6b5540721c7196853975a7416c865d87fd3c7f88ef1c197b68c48c29cf9bd0` |
| `fencecut/check.py` | `c07d537f7ffe3674cac155640dbac0523bde0ac083beb8242eec3939c59fe451` |
| `fencecut/classify.py` | `e784c72e9adfa7f6163592947354afd652710b2e108b624042e0d7cb620007e5` |
| `fencecut/cli.py` | `21649d0306928c227e7fe2bd0fd3cd4f79f627872d0846933bc4b75af0574d35` |
| `fencecut/dot.py` | `3baff6839d4b64590c9d8a3a7db89e165ff7a251e60e2ac4f09b0ffe956d6438` |
| `fencecut/dyncost.py` | `dcc9941888ad9cf11a9c32058164b28df335699587f56faef37f2fc8d256daaf` |
| `fencecut/edit.py` | `029ce6bdc36531bf56f11fc2e7ac29355f95e5b275524930b574325c69abe34c` |
| `fencecut/explain.py` | `5b00465cb7413fc13c3c488c388124bebdb43abc18935a481148186ed522d835` |
| `fencecut/fixdiff.py` | `eeba172359bc2f7f5aa88b64a6f69001a815ec4c37a219be2cb5a81270652138` |
| `fencecut/graph.py` | `dd6aeee1c4766994d2f09c792ab0983dad28aa2c57610650414f97beb614c6b6` |
| `fencecut/guards.py` | `e72f5594b294fb0cea4b4a1259536c7a4710b1012eb9aaaf6518ee6b9e5ec01c` |
| `fencecut/hoist.py` | `b8dfe4eaf1bb58787386d041c314c31a47d0d098a32b6b322c778669ce55d829` |
| `fencecut/milp.py` | `7545689c25aa9aedb39456ba5e0feb317c0ef521dfbbb82b794d79b13fbdc138` |
| `fencecut/mincut.py` | `0923a4685a4c20b537f5b0391cfa11971741aa7c38f01acb7c96dd7c11ab40be` |
| `fencecut/ownership.py` | `c01717cf34acf36872aeb6f140da04372e05e5ba5715f9c25c3e3843609f0080` |
| `fencecut/place.py` | `5499e6e324885312717b12eaecced80d86137921fcef1b64230d667ab7c7930f` |
| `fencecut/placecheck.py` | `2b9a9ca5ebe83bbb5277daf77538bc84ea958ad8e1358c1f4d04b0269e4ebda7` |
| `fencecut/profile.py` | `195890060df2f20a2e03a0613345b05c63d8eee2389f43a00e73ddfa87073b84` |
| `fencecut/profkeys.py` | `36bbb9dd56053e5521d27d1ba5e73f987462550acccb76f876cef35391b0464b` |
| `fencecut/ptx.py` | `b06a6a1e8326de10ebb79f9e5e512b8a61f95790a4c21c5be15bcefd824a5f59` |
| `fencecut/reach.py` | `4d48d454e9813d401b00e80301b3e89f864a93a3e95165132398b9f30255dff6` |
| `fencecut/readings.py` | `cda254fb6bb29bb4c6033f13db9e6f2d17b5f3d8730def06f2b855835f67bd01` |
| `fencecut/repair.py` | `f6d7895607796d1902cb34d83a4a17dd33748d248cdf0ca4da12f28991234de6` |
| `fencecut/sasslib.py` | `20c18d437b812f793a350e6972bd741c0eb7dfa5f6f761cb0408bbc74c1a8196` |
| `fencecut/sasspos.py` | `765586e0a639806a28593782cdb5b1254dae6237af304dae5320d8bf5686af7f` |
| `fencecut/sites.py` | `c4b51a1bb791b562009448f1289bcef93c44f717f4f1ef886938a669062853b9` |
| `fencecut/srcloc.py` | `7b5d40207201128a536d3ad9e02cd677bd9a091740704fd841b1960e01505612` |
| `fencecut/sync.py` | `d1e1211f606720eeb8f323dfaf0c3c98a055db29999d8e15ff5157e332296f0a` |
| `fencecut/toolchain.py` | `9b3104de0dd326fe704036661a89ee8c9b16b76fc61be85bb29a9013513b800e` |
| `fencecut/verify.py` | `0b9fcbe08ec3d4632d851faba2c16cc7340053c753b14b85cbeabe4c98c94700` |
| `fencecut/weights.py` | `d6fa8b12b8fe6cb9f689b71f8709338329128fc98a49e2356cb28ad0cc7959d4` |
| `corpus/bugs/_schema.py` | `0b4f2831c1c2a8c160c662df999efb2db49ccc7d5dfb9c0eee6afcd065173a68` |
| `corpus/build_bugs.py` | `53d4fb7ddafda6f987844ddf2e46ac9c8fa37bc9deaf8035de2f4227db7bfe94` |
| `corpus/tilelang_gen.py` | `33374c476a1b44ee491b95550aee106b17716e9e34a0c53d3656670f720de3f4` |
| `corpus/triton_bugs_gen.py` | `4bfcc65f1a074d1ffc996af2f46b988d9e3887ad220ee771d8f543213f56b9a4` |
| `corpus/src/triton_issue7262.py` | `0ee2e7f141662f5d46684f73ee7c96991e2a0328b891c82e2e8c9b01c669a51b` |
| `corpus/src/bugs/b2_flashinfer_6138/tvm_ffi_utils.h` | `81def8439e2efe515f8da041a6abc2aa71e7830651b4f1946bc4f74128ad3faf` |
| `corpus/bugs/src/a5_fa3_3009_fwd_sm90.cu` | `d2b4daad43ea2279d3d59c13ece0b6b19f4a6af3c3f096a6ad1154b1dae19ea5` |
| `corpus/bugs/src/h2_fbgemm_hstu_5637_fwd_fp8.cu` | `6bdd91ad37478d2a820e1585b6f8b514281cb318291cedaf97c6aa7f71d8c910` |
| `eval/bugcorpus.py` | `a15442b0ceaf6860590d5b14e3426d7a61c69148120f2ec2480c8cb021831d89` |
| `eval/prereg.py` | `5b786b92f5bee4817f55618f2654c5a0b2fdb598df770625175aceb56f2b0443` |
| `tests/test_bugmodels.py` | `b4058952b46e54a296fced9fb795ed101e7d4953439b43cf1ac8e54f10846c04` |
| `tests/test_fixdiff.py` | `930716bd30d2d8b622c10b73cb97f7b7f7106aa9e7af4293368bfb27e193de8e` |
| `tests/bugmodels/gen/b2_template.ptx` | `f9d3670187b36a0f1ded28b81d0e902e6958407b795151f734e9e99fe2526abc` |
| `tests/bugmodels/gen/b3_template.ptx` | `7a2f3bb77a83e72227fc66b23b2e937b2f9f4cd2549fefc2011a55bafac31714` |
| `tests/bugmodels/gen/b5_template.ptx` | `67459740b0b9360433f744ba6a2bd645f79bce105bfc6f7cb07b7dc06719a690` |
| `tests/bugmodels/gen/gen_b2.py` | `22a6c323e3610e7474a83bbe42afb2e741f10cfa54cbff8c1170dea15d0fb201` |
| `tests/bugmodels/gen/gen_b3.py` | `f35b3e750f4d007e822d336b2da19bc4d6b2481c921f40640590772206a89240` |
| `tests/bugmodels/gen/gen_b5.py` | `8980e5e26e16294350b3d9f420dbdd281217a672781a4f4a4e2ae54cd88cf1cf` |
| `tests/bugmodels/gen/gen_h2.py` | `f64100d7c7a03f113379be456b58ad5dd3a564a55713fb7378502deb39807e71` |
| `corpus/bugs/h1_torchao_4278.py` | `71f563eee43d5df7d8ca372499e2eef44242836f5fddf64eedd7d336ea29fe7c` |
| `corpus/bugs/notes/h1_torchao_4278.md` | `f460b6e7bbf8127135eb4c8d1f4eeef5b1e7601e6e5cdf49c49deedd8200eedf` |
| `tests/bugmodels/h1_torchao_4278.after.ptx` | `6c84a7d29a207c4541b8f47378aaaf7ae156bb08c53faec4c3b89397b435455f` |
| `tests/bugmodels/h1_torchao_4278.before.ptx` | `75d79551c3450cf82536e284c96693375147a3e657a78e76c0242ff5a04694be` |
| `corpus/bugs/h2_fbgemm_hstu_5637.py` | `a9c8ac4ff5979b9e3af72e67610b3d36041f916f5f9b099f6f62cfc2bba49634` |
| `corpus/bugs/notes/h2_fbgemm_hstu_5637.md` | `9b7a86bab64e670280f0f0036976e7561b3e75527428a492254fd8ab49ce594e` |
| `tests/bugmodels/h2_fbgemm_hstu_5637.after.ptx` | `62c874f15ea4d1dd5a04ec042f954bffffcb150912fc02ef0fe65ebdf7c86674` |
| `tests/bugmodels/h2_fbgemm_hstu_5637.before.ptx` | `12c104d09b6f009aa5e721daab202619a5c58204a339aa7e140d41b38257e3bf` |
| `corpus/bugs/patches/h2_fbgemm_hstu_5637.patch` | `0c7b70fe5d4a8db89c91de774ed624ca3eef0662eb73a61f40d01dced76da35a` |
| `corpus/bugs/h3_deepep_642.py` | `321d8949da20105c4bef87a593acd376f6137eb5d6f42f433a74f23be59c2099` |
| `corpus/bugs/notes/h3_deepep_642.md` | `a1528010c4f44bb8f431cc3e408890f8703e2d65f2ce80fa33fdb2db4d5a1c4f` |
| `tests/bugmodels/h3_deepep_642.after.ptx` | `eea9d97218b2d2f8e4800a5bf32a3ae455bb7616ecd86a18ff8b50a9e1ce7401` |
| `tests/bugmodels/h3_deepep_642.after_first.ptx` | `5d6606f9d50ddba775d9cefff520219bad096b99f620b511863c7c13d7f79a86` |
| `tests/bugmodels/h3_deepep_642.before.ptx` | `89ce817ab46d459adb458bec1e110c0be83988dafe0de75283d39d0081a631ca` |
| `corpus/bugs/patches/h3_deepep_642_first_commit.patch` | `7c9d1ba4f007206b47d21c4d121933923fc74d01427229e0105be919997f81d0` |
| `corpus/bugs/a1_tilelang_2634.py` | `3779b9a6db787bd54ac5db65cd1eeb3b53af44bad37d4539cabdbb1e54f8d70a` |
| `corpus/bugs/notes/a1_tilelang_2634.md` | `3a2e663b3545b54b0eda844c71dba0b32fa8efb2a7ea199562e7ce0e584ed597` |
| `tests/bugmodels/a1_tilelang_2634.after.ptx` | `c05082e1d35ac95abb23eff1d9a5a1a6c0d31d07302d5216a2f2effbd59e4d9b` |
| `tests/bugmodels/a1_tilelang_2634.before.ptx` | `8926ef4a3e7744d57817f784553bb9d7d1f7a9204ba88c9c3ba636644ecfa089` |
| `corpus/bugs/a4_cutlass_3721.py` | `cb484dc0986309a842ad57676a0b093a49e47e05a37c33d9cc488a7ced95175d` |
| `corpus/bugs/notes/a4_cutlass_3721.md` | `a258fbc79458934776ac67d609b5175e0bd8d8c7cbb6a2236a5bfa017fdb5040` |
| `tests/bugmodels/a4_cutlass_3721.after.ptx` | `2f691951b9ea4203a6a1e0d88904914d08e8f9ede91ec26dd837d83293abf6d9` |
| `tests/bugmodels/a4_cutlass_3721.before.ptx` | `616a46de0e9b0ca0b76157e6a57916d858815c3a983b0cb2dec545a04620af2e` |
| `corpus/bugs/patches/a4_cutlass_3721_pr3724.patch` | `fc90c8e8c9900af5bd5c1d966e16fe86ac2856ecfd50b9b1d7498c14cc543a42` |
| `corpus/bugs/a5_fa3_3009.py` | `d6c7a92833ad7ea02e23323db3aa52a4c6933a925ee691f0fa89e9ba01d1e3f0` |
| `corpus/bugs/notes/a5_fa3_3009.md` | `258f7e4cd457fe641c7516ece8adfdb2fdeea8b8cc63bb21bf04a01d126e8ba0` |
| `tests/bugmodels/a5_fa3_3009.after.ptx` | `31a26798a27bcb7898ae962777df1b719628b36932f9106c1ba5325163737a65` |
| `tests/bugmodels/a5_fa3_3009.before.ptx` | `d5b75508038ab139d97ac532fe142a0c80a5bb10928d469a65eb2e54b4d5142b` |
| `corpus/bugs/patches/a5_fa3_3009.patch` | `25edb56f65107d9f8b448946602fd71c047d3255bbba4702d7c6be373a330dac` |
| `corpus/bugs/a6_tilelang_3446.py` | `a97f933d52c6475d89b1fa6e2069ff56d474febb72bda2adeca21c3587e24aa0` |
| `corpus/bugs/notes/a6_tilelang_3446.md` | `d31d0d4b34b85a8028de079c43e96e63bdfa5f5d872e92f68f363ec71a3bd1b6` |
| `tests/bugmodels/a6_tilelang_3446.after_final.ptx` | `2822d0232d6ea920ffdd4166ace537d18ca3931da1f9679b9c7eaa600d6571fb` |
| `tests/bugmodels/a6_tilelang_3446.after_first.ptx` | `d7d4574317af2cca209f4b26cc20f4a59bd59155495038622e67c1995cda0e8d` |
| `tests/bugmodels/a6_tilelang_3446.before.ptx` | `69331ca8fff573c44edabbc0ac39a897792028dcdc7d74a71f7f9b007b140184` |
| `corpus/bugs/patches/a6_tilelang_3446_after_final.patch` | `c1e6f108dbb51ffb21e9d6609516cb164eae0dea9a33172aab94c2aefe651f44` |
| `corpus/bugs/patches/a6_tilelang_3446_after_first.patch` | `59beaa870956c7d6615fdece8307d4aad0f893f54abf8d17c8095bae6c92d57e` |
| `corpus/bugs/b1_triton_7262.py` | `ac22662745b89d96a8cf9480b6f71ad48e80d7bf89ce3157a3b992fbd47ea3a1` |
| `corpus/bugs/notes/b1_triton_7262.md` | `aa17cb6a791b2d6ae2ab23ba4654df00e10cbe1c5049bde931fa1a2d240f29ea` |
| `tests/bugmodels/b1_triton_7262.after.ptx` | `e8a5c3da0699a35583f31e7b9d7290f9ba42c2d038054dd83c8053c343e8f24a` |
| `tests/bugmodels/b1_triton_7262.before.ptx` | `6ec9b8792b1401d412b90ef629ac1219ceab77cd31fe182a899d306ddb185de6` |
| `corpus/bugs/b2_flashinfer_6138.py` | `27e70ef04f9fd105bb413844d330f9e8628bb1205d45d76f4f6a6bbbee61de66` |
| `corpus/bugs/notes/b2_flashinfer_6138.md` | `131f666d5e773c25d2a32d7acadac96ef596e299e9d37b7288afeab9da6111ce` |
| `tests/bugmodels/b2_flashinfer_6138.after.ptx` | `1925aa82e5d1e51bb1559c2d12183030bc65542783f84ab7e357983816b04bf5` |
| `tests/bugmodels/b2_flashinfer_6138.before.ptx` | `daf7a00c286e0a40d34de30e0d0ca7c9ab05e1a20bf0212dba4dfacc92f5fcec` |
| `corpus/bugs/b3_trtllm_17621.py` | `66eeeb71ecc88ecd96fe6bf04fd382e4d8f0664b269c5cc72d5ebc642b331396` |
| `corpus/bugs/notes/b3_trtllm_17621.md` | `b2b010f0f9f78221a87b7229b1341b3add7147424d1a74fae20fe6195cdf9320` |
| `tests/bugmodels/b3_trtllm_17621.after.ptx` | `c90b20d6381ef2302a65da851b183bc902d5c2071f5371774db1effa33c4edea` |
| `tests/bugmodels/b3_trtllm_17621.before.ptx` | `f0fad7cb7deeba03841e8993cf1e51307850afbccca91d37568ce3ebef162114` |
| `corpus/bugs/b4_tilelang_1850.py` | `9cca0ec6c0165af8b4bbe4fa670c4d309e370af3c9b96784269b20d414f98448` |
| `corpus/bugs/notes/b4_tilelang_1850.md` | `4bf3adad3f9f4129df2e3f3bcf5b1f900c96b908019749458a30f1264f1a086a` |
| `tests/bugmodels/b4_tilelang_1850.after.ptx` | `fa1237ca62bda3cb51180e1c7b4e67a0c2601a416c579088f6457ace83d874d5` |
| `tests/bugmodels/b4_tilelang_1850.before.ptx` | `69bd15a8d3e037397f7d8df86d2f6976b22f61fd760c9f6ee35a8c4678e7dfb6` |
| `corpus/bugs/b5_flashinfer_7428.py` | `e0da8ae6ecc68224a5c697118163554e3f8d9351000fffc25c2cebac014cac0e` |
| `corpus/bugs/notes/b5_flashinfer_7428.md` | `c40b1bff7a9406b56d82b011365ddd376d23080de2f279c85ce5824a987197c5` |
| `tests/bugmodels/b5_flashinfer_7428.after.ptx` | `d9e42e10976db679e750231cb046c5c7849349577b3bfff6cabb451d2b596c4d` |
| `tests/bugmodels/b5_flashinfer_7428.before.ptx` | `6301f89d134f3a1178c990853f66026006c3e97c41befb9f8419244c3aa6b037` |
| `corpus/bugs/b6_triton_6405.py` | `0bb61f4ccaaf489bd0ba582767d0b698e6d903d10abeccb06de38311a2e58687` |
| `corpus/bugs/notes/b6_triton_6405.md` | `e43150b48e256092f645e67ed8fca68940e821f9be31120b43fc0a7645592acb` |
| `tests/bugmodels/b6_triton_6405.after.ptx` | `37eb112712d330d96fffe846a531bdbc28c6c1b46c6df7682f3b0c585a8f2ddd` |
| `tests/bugmodels/b6_triton_6405.before.ptx` | `181910530da48a5bd125e3cdbe7d1605f6d38cb3d6b10899461f20961ab80ff6` |

<!-- END GENERATED -->

## Deviations

Each entry is dated. D1–D3 were written before the result they concern; D4 was written after (it says so). The frozen text above is unchanged; `eval/prereg.py verify` re-hashes the files in the table.

**D1 (2026-12-06, before the first GPU job; Part 7 "Arms" and the void condition "the SASS check fails"; accepted by the advisor, Fable 5.2).** Part 7 says the arms' SASS is identical apart from the site fence. That holds as text for the simple kernel (branch targets compared by ordinal). It does not hold for the pipelined kernel: ptxas (13.5, `-O3`) reschedules a few instructions when the fence pair `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S` is removed or moved. Stripped vs before: 22 diff lines (a predicate register renamed, a `BSSY`/`ISETP` swap, three `IMAD.U32`/`ULEA` moved). After vs before: the site `BAR.SYNC` moved 3 non-memory instructions later. For the pipelined kernel the SASS check is therefore replaced by a weaker condition, fixed now:
- (a) fence-pair counts: stripped = before − 2, after = before;
- (b) the opcode multisets without the fence pairs are equal;
- (c) the sequence of memory and synchronization instructions (every shared/global access, barrier, mbarrier, TMA op) is equal apart from the fence pairs;
- (d) between the last scatter `STS` and the first `UBLKCP` of each site copy the sync sequence is `BAR` (stripped), `BAR, MEMBAR, FENCE` (before), `MEMBAR, FENCE, BAR` (after).

"The SASS check fails" means this condition fails (`sass_check.json`, its sha256 in the GPU addendum). Measured effect: the non-fence instruction count from the last `STS` to the first `UBLKCP` is equal in all three arms (37 and 43 in the two site copies), but stripped has 1 and 2 fewer non-fence instructions than before between the site barrier and the first TMA store (34 vs 35; 39 vs 41), which slightly favours a window in stripped (the predicted direction). Consequences for claims:
- a pipelined "window" is a statement about ptxas's build of the source without the site fence, not about "before with only the fence deleted";
- a stripped-wrong / before-clean contrast is attributed to the fence pair together with this 1–2 instruction reschedule;
- no rate or window-width comparison between arms is made;
- the before and after arms and every rule about them are unchanged; the simple kernel keeps the strict condition.

**D2 (2026-12-06, before the first GPU job; Part 7 "Signature of each wrong tile").** The signatures are applied per 4-byte word: a pipelined tile is (i) if every wrong word equals this chunk's raw TMA-loaded bytes at the same buffer offset, so a **partly** stale tile counts as (i) (a tile is written by 128 threads across 16 warps, one word each, so a real stale read is expected to be partial); (ii) if every wrong word equals chunk k−2's blocked tile; mixed or unwritten tiles are (iii). Simple (i): every wrong word is an input word of another chunk of this launch or of the immediately previous launch of the same kernel (stale data from older launches or from the pipelined kernel lands in (iii), which biases toward "no window" for the simple kernel only; the signature split of the simple control is reported next to its stripped result). This relaxes "the tile equals …" and makes (i) easier to reach in every arm, for the window and for the counterexample alike: fully-raw and partly-raw (i) tiles are reported separately, and a claim that holds only with partly-raw tiles says so. Chance agreement is negligible (2 of 2,048 words per chunk are fixed points; a random word matches with probability 2^-32 pipelined, about 1.7e-4 simple).

**D3 (2026-12-06, before the first GPU job; Part 7 readings left implicit).**
- A launch is "wrong with signature (i)" if at least one of its tiles is (i); an arm is "clean" if it has 0 wrong launches of any signature.
- The void conditions apply per kernel (Part 7's counts and rules are per kernel); a job timeout voids both kernels.
- If the 420 s budget cuts a kernel short of N = 1,000 (`short_of_n`), that is logged here as a deviation and the actual N is used in the "0 of N" bound.
- The two jobs are submitted concurrently (two workers), so that they can run on two GPU UUIDs; a same-UUID pair is "not replicated" as Part 7 says.

**D4 (2026-12-06, written AFTER B3's cells were computed: the one deviation not written before its result; "What is scored", Metrics, Part 5).** The frozen scorer could not score B3 within the memory rule (at most 9G for one job). It was killed by its cap three times: at 6G (every bug, while on B3, 1,003 s), at 9G (B3 alone, 829 s) and at 9G (B3 on sm_90a alone, through `eval/p8_score_arch.py`, 796 s). It keeps every checked entry of both versions in memory to compute the changed set; B3 has 9 matching entries of 17 per file (285k lines on sm_90a, 300k on sm_100a).
- B3's cells were computed instead by `eval/p8_cells_streaming.py` (new, not in the hashed table; sha256 `9852f9b2dca4d5e662c16ac20268b51d269b206780322fdaff0541b38a3b78b9`). It calls the frozen `fixdiff._run_checker` and `fixdiff.finding_hits_site` one entry at a time, dropping each entry after use, and repeats `cells_of`'s aggregation (U if any instantiation hits; witness and source-only label) and `score_checked`'s detection, recall, differential-recall, fix-acceptance and agreement formulas. Run on B4 and A5, it reproduces the frozen scorer's rows (cells, witnesses, instance counts, site notes, detection, recall, differential, fix acceptance, agreement, method); the check was repeated on the file with this sha256.
- **Not computed for B3:** the changed set (so the held-out upstream row's unpredicted extras and site changes exclude B3), the background counts, and Part 5 (repair vs the maintainers). B3 is "not evaluated" for those, and counts in detection, recall, site recall, differential recall, fix acceptance and cell agreement.
- B3's 12 predicted cells are all U, the least falsifiable kind (a checker that flags everything matches them). Its after's Relaxed U is corroborated independently: the precision pipeline's checker run (`results/p8-checker-after.jsonl`) has the same site findings.

**D5 (2026-12-08, written after every result; no result is affected).** For the public release, the help and usage text of `fencecut/cli.py` was reworded: the internal study numbers and the references to planning notes were taken out. No option, default, code path or output changed, and no other hashed file changed. sha256 frozen `21649d0306928c227e7fe2bd0fd3cd4f79f627872d0846933bc4b75af0574d35`, now `704600679fbe1bebcb5c607b34eba9bad1fdaaa41fb6949dc28a46d6cf9e43d3`. `eval/prereg.py verify` therefore lists this one file as changed; `reproduce.sh` accepts exactly this change and fails on any other.

**Notes (not deviations: no hashed file changed).**
- 2026-12-06: the first full scoring run (`eval/bugcorpus.py --repair`, 6G cap) was killed by its memory cap on B3 (285k lines; *corrected later the same day:* 9 of its 17 entries match the site's entry filter, not 45). Scoring is run in two processes (every bug but B3 at 6G; B3 alone at 9G with both heavy slots) and merged by `eval/p8_merge.py`, which concatenates the rows and calls the frozen `bugcorpus.write_reports`. *Superseded for B3 by D4:* the 9G runs failed too.
- 2026-12-06: scripts added after the freeze, outside the hashed scorer: `eval/p8_changes_seen.py` (descriptive: which predicted Changes were observed, and the predicate method's name resolution), `eval/p8_merge.py` (joins parts; marks cells-only rows "not computed"), `eval/p8_score_arch.py` (one bug × arch per process; used for B3's failed 9G attempt) and `eval/p8_cells_streaming.py` (D4).
- 2026-12-06: the written causes that "Metrics" puts in `results/p8-recall.md` are in `results/p8-recall-causes.md`, because `p8-recall.md` is generated and is rewritten by each merge.

## GPU addendum (2026-12-06, before the first GPU job)

Fixes only what Part 7 leaves to it (bundle sha256s, N, launch configuration, command, runtime and cost); the rule changes are D1-D3 above. Text from `stress/torchao_rearrange/ADDENDUM.md`, headings demoted.


Text for the dated GPU addendum. It fixes only what Part 7 leaves to the addendum: the bundle
sha256s, N, and the launch configuration (with the exact command, runtime and cost). It changes no
rule of Part 7.

### Bundle

`build/stress/torchao_rearrange/bundle/`, assembled by `stress/torchao_rearrange/bundle.py`, which
refuses unless `sass_check.py` passes on the shipped cubins. sha256 per file (the list is also in
`build/stress/torchao_rearrange/bundle.sha256`):

```
787905b52596e613127ccc549bbc7b3fc4136c72abea8fc156e0cc595ca8043a  cubin/after.cubin
ea725ea9712bf388062c6b45c5f28ff892096950b394206bab4366da7165b5f0  cubin/before.cubin
bd0b46089d490333ab53aaefbb78b671587bf166a2edd5a5be8f38f80c0d9615  cubin/control.cubin
2d1083182184889fc1a3d9fe2cb7c689a3c90740dff20c13c2abbd275b0fe1f9  cubin/stripped.cubin
1ef7681f761dd492049c3028c305b34d44e68683ebeff5513dc20fdf6e9fe11b  cudrv.py
6d1d29c5e47114e62f9189bff0b71ff7f8f0f9b0673d23a53ce231fa445a9bc2  manifest.json
4a558e9f01f0ee21b11a2e1ab79dbb3a315f90c31ebe0925e48c2f3369a6c0ef  runner.py
49e978e9adc290c5062a5aadd9d44e8ecbc936a84ad4a150815f5c8ffed5e0f6  sass_check.json
# sha256 of the lines above: 069b02ca327d86d1d5f83382b1a1921231595806a95d99adedd7af76feafb25b
```

Arms (`build.py`, from `corpus/out/bugs/h1_torchao_4278/before.sm_90a.ptx`, sha256
`553faf289875daefd5ab7da2d4e0ec18537a7f6ab073217c2f138e64d321e658`, cut to the two kernels under test; edits by `fencecut.edit.Editor`):
- **stripped:** the site fence commented out (pipelined: both inlined copies of `:322`; simple: `:789`).
  The `:291` fence and the mbarrier-init fence stay.
- **before:** as compiled.
- **after:** the site fence moved to just before the site barrier (`bar.sync` of `:319` / `:788`).
  Checked against our real after build (`after.sm_90a.ptx`, `de873d1`): per kernel, the PTX opcode
  streams without fences and branches are identical (pipelined 571 ops, simple 467) and the fence
  ordinals are equal (pipelined [244, 326, 350, 450, 480], simple [289]).
- **control (injected stale):** the after arm, plus: the scatter store of SF tile 0 of every chunk is
  skipped. That store is the `i = 0` store of the threads with `col_idx == 0`; it is replaced by the
  same store guarded by `tid % THREADS_PER_ROW != 0` (4 in the pipelined kernel, 2 in the simple
  one). Pipelined: tile 0's 512 buffer bytes keep the chunk's raw TMA-loaded rows 0-7, which the TMA
  store sends (signature (i), deterministic). Simple: they keep what an earlier CTA left in the buffer.
  "Every chunk" = every 128-row chunk of every column chunk: SF columns 0 and 16 (pipelined) and
  0 and 8 (simple) of every SF row, i.e. 512 of 8,192 and 512 of 2,816 written tiles per launch.
- Assembled with `ptxas -arch=sm_90a -O3 -lineinfo` (CUDA 13.5, V13.5.37). SASS check
  (`cuobjdump -sass`): **passed** (`build/stress/torchao_rearrange/sass_check.json`).
  ptxas lowers the fence to the pair `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S`. Between the last scatter
  `STS` and the first TMA store (`UBLKCP`) of each site copy: stripped `BAR`; before `BAR, MEMBAR,
  FENCE`; after and control `MEMBAR, FENCE, BAR` (pipelined: both copies; simple: one).
  - simple kernel: stripped, before and after are **identical as text** apart from the fence pair
    (branch targets compared by ordinal).
  - pipelined kernel: **not identical as text**. Removing or moving the fence pair lets ptxas
    reschedule a few instructions (stripped vs before: 22 diff lines, e.g. a predicate register
    P3/P2 -> P0, a `BSSY` and an `ISETP` swapped, three `IMAD.U32`/`ULEA` moved; after vs before:
    a `BSSY` and the site `BAR.SYNC` swapped). The opcode multisets are equal, and the
    memory/sync instruction sequences (every shared/global access, barrier, mbarrier, TMA op) are
    equal apart from the fence pairs.
  - control vs after: same memory/sync sequence and the same number of `STS`; the control has one
    extra `S2R SR_TID.X` for the guard (pipelined: two more predicated `STS`, plus register
    reallocation; simple: the guard is folded into the store's existing predicate, `ISETP.GE.OR`).
  - **Gate** (`sass_check.py`, per kernel; `bundle.py` refuses unless both pass). Pipelined: (a)
    fence-pair counts stripped = before - 2, after = control = before (FENCE 4/6/6/6, MEMBAR alike);
    (b) opcode multisets without the fence pairs equal (stripped = before = after); (c) the
    memory/sync instruction sequence equal apart from the fence pairs; (d) between the last scatter
    `STS` and the first `UBLKCP` of each site copy: `BAR` (stripped); `BAR, MEMBAR, FENCE` (before);
    `MEMBAR, FENCE, BAR` (after, control); plus the control check above. Simple: the same, plus
    text equality of stripped, before and after apart from the fence pair.
  - Instructions per site copy, fence pair excluded, strictly between (last `STS`, first `UBLKCP`)
    / (site `BAR.SYNC`, first `UBLKCP`):

    | arm | pipelined copy 1 | pipelined copy 2 | simple |
    |---|---|---|---|
    | stripped | 37 / 34 | 43 / 39 | 51 / 50 |
    | before | 37 / 35 | 43 / 41 | 51 / 50 |
    | after | 37 / 32 | 43 / 38 | 51 / 50 |
    | control | 37 / 32 | 43 / 38 | 51 / 50 |

### N and order

- **N = 1,000** counted launches per arm per kernel per job, plus one discarded launch per arm
  (round 0). Each round launches the four arms once, in an order drawn by `random.Random("<seed>:<kernel>")`;
  every launch gets fresh input bytes from its own recorded 64-bit seed.
- The pipelined kernel runs first (all its rounds), then the simple kernel.
- **Fail fast:** after round 0 of each kernel, if the after arm's output differs from the reference
  or the control's output is not wrong, that kernel's void is recorded, `result.json` written and the
  runner exits (code 6) before any counted round (a broken tensor map or parameter set then costs one
  short job, about $0.10).
- **Control classification:** in **both** kernels, the control's wrong tiles are classified by
  signature only in its first 50 wrong launches (`--control-classify 50`); every control launch is
  still counted as caught or not, and its wrong-tile count is recorded (`wrong_tiles_per_launch`).
  The pipelined control is expected to have exactly **512 wrong tiles per launch, all (i)** and fully
  raw (tile 0 of every chunk and column chunk). The simple control's tiles hold whatever an earlier
  CTA left; only "caught" is expected of them.
- **Readings** (per arm and kernel, `result.json` -> `kernels.<k>.arms.<arm>`): a launch is **"wrong
  with (i)"** if at least one of its tiles has signature (i) (`wrong_launches_by_sig.i`,
  `reading.wrong_with_i_launches`); an arm is **"clean"** if it has 0 wrong launches of any signature
  (`reading.clean`). (i) tiles are also counted as fully raw/stale (`i_tiles_full`: every word stale)
  vs partly (`i_tiles_partial`: some words still correct). Every non-control wrong tile is listed as
  [round, tile, chunk in superblock, signature, wrong words of 128] (first 2,000 per arm).
- **Voids** are per kernel (`result.json` -> `void.<kernel>`): control caught in < 100 % of its
  launches; the reference disagrees with the after arm on its discarded first launch. A hang (a launch
  unfinished after 10 s), a CUDA error (`void.job`) or a job timeout (no complete result) voids both
  kernels. The SASS check is gated before the job.
- `--budget 420` s: the pipelined kernel stops starting rounds after 0.7 x 420 s from the job start,
  the simple kernel after 420 s. If a kernel stops short of N, `short_of_n` is recorded (it is
  reported; it is not a void condition of Part 7).

### Launch configuration (torchao's host wrappers at `00ef369`)

| | pipelined | simple |
|---|---|---|
| kernel | `mx_blocked_layout_2d_M_groups_kernel<64, 4>` | `mx_blocked_layout_2d_simple_kernel<32>` |
| scales (rows x cols, uint8) | 32768 x 128 (K = 4096) | 32768 x 44 (K = 1408) |
| group end offsets (int32) | 8192, 16384, 24576, 32768 | 8192, 16384, 24576, 32768 |
| chunk width / chunks per CTA | 64 (`cols >= 64`) / 4 | 32 (`cols >= 32`) / 1 |
| grid | (2, 32768/512 + 4) = (2, 68) | (2, 32768/128 + 4) = (2, 260) |
| block | 512 | 256 |
| dynamic smem | 0 (static only) | 0 (static only) |
| ptxas (all four arms) | 30 registers, 16,672 B static smem, 8 B stack | 29 registers, 4,364 B static smem |
| output | 33280 x 128 B = 4,259,840 B | 33280 x 44 B = 1,464,320 B |
| `output_stride_per_row_of_sf_tiles` | 512 x 32 = 16384 | 512 x 11 = 5632 |
| tensor map | `cuTensorMapEncodeTiled`: UINT8, rank 2, dims {128, 32768}, stride {128} B, box {64, 128}, element strides {1, 1}, interleave NONE, swizzle NONE, L2 promotion NONE, OOB fill NONE; passed by value (`__grid_constant__`) | none |

The pipelined kernel's `input_scale_stride_dim0` and `padded_rows` are unused by the kernel; the
runner passes 128 and 33280. Group sizes are equal multiples of 512 rows, so every superblock has 4
chunks and every output byte the kernel writes is data (no padding rows). The output is prefilled
with 0xA5 before every launch (torchao zero-fills it); the input copy and the prefill complete
(`cuCtxSynchronize`) before each launch. A launch not finished after 10 s is a hang (void).

### Command

```
python3 runpod/client.py spent
python3 runpod/client.py health --gpu h100
python3 runpod/client.py run --gpu h100 --bundle build/stress/torchao_rearrange/bundle --timeout 480 \
    --note "P8 Part 7 H1 torchao GPU test, job 1" -- python3 runner.py --n 1000 --budget 420 --seed 4278 --out out
python3 runpod/client.py run --gpu h100 --bundle build/stress/torchao_rearrange/bundle --timeout 480 \
    --note "P8 Part 7 H1 torchao GPU test, job 2 (replication)" -- python3 runner.py --n 1000 --budget 420 --seed 4279 --out out
```

The two jobs are submitted **concurrently**: first `python3 runpod/client.py health --gpu h100` must
show room for 2 workers; then the two `client.py run` commands above are started together (two
processes), so that the jobs run on two workers. Job 2 must report a different GPU UUID from job 1
(`result.json` -> `device.uuid`); serverless cannot pin it, so the UUIDs are checked after the fact
(Part 7: same UUID = "not replicated").

### Runtime and cost

- Host cost measured locally (`dryrun.py`, laptop CPU): fresh input + reference + compare = 19 ms per
  pipelined launch, 4 ms per simple launch. With the copies (about 8.5 MB and 3 MB per launch) and a
  worker CPU assumed 1.5x slower: about 37 ms and 9 ms per launch, so 4 x 1001 x 37 ms = 150 s
  (pipelined) + 4 x 1001 x 9 ms = 36 s (simple) + about 15 s setup and control classification:
  **about 200 s** of the 420 s budget.
- H100 serverless at $0.0016361/s (`runpod/endpoints.json`): expected about (200 + 5 idle + cold
  start) s = **$0.35-0.45 per job**; worst case (480 + 60 cold start + 5 idle) s = **$0.89 per job**,
  **$1.78 for both** (Part 7 cap: $2).
