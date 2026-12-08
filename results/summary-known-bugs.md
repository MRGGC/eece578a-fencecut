# Known-bugs study summary: does fencecut find real proxy-fence bugs, and are its reports real?

*2026-12-06. The known-bugs study asked whether fencecut flags 13 fixed proxy-fence bugs and clears their fixes, and how many of its reports are real; the detailed tables are listed below.*

*Predictions: the known-bugs pre-registration, `results/p8-prereg.md`. It was frozen before any held-out kernel was checked (sha256 `fd2e97da…4cf1`), and the author git-committed it before the first held-out build. Deviations were added later:*
- *D1–D3 and the GPU addendum, before the GPU job;*
- *D4 (B3 scored cells only), after B3's cells were computed, and it says so.*

*Current sha256 `c5cd139e…2491`; `eval/prereg.py verify`: 113 hashed files, 1 changed: `fencecut/cli.py`'s help text (deviation D5, after every result).*

*Detailed results:*
- *`results/known-bugs-recall.{md,json}`: scoring;*
- *`results/known-bugs-recall-causes.md`: a written cause for every unpredicted item;*
- *`results/known-bugs-changes-seen.md`: which predicted changes were observed;*
- *`results/known-bugs-precision.md`: precision;*
- *`results/known-bugs-torchao-hw.md`: hardware.*

*Reviewed; the review's must-fix items are applied here.*

## In one paragraph

**The corpus.**
- 13 proxy-fence bugs that someone fixed: 10 with merged fixes and 3 open PRs (A4, A5, A6). B1's user kernel is ours.
- A wrong output on hardware was reported for only two (H3, B2). The others were fixed after reading the code, or no failure is recorded.
- Both versions of each bug were built to PTX and checked under the four readings: Relaxed = M★, Strict = MT, Issuer = MI, Defensive = Strict ∪ Issuer.

**Predictions.** Each was written from the source and the patch, through a small PTX model. They were frozen before any held-out kernel was checked:
- six held-out kernels were never compiled before the freeze;
- B1, B4 and B6 had each been compiled once and grepped for fence opcodes (disclosed probes).

All 13 bugs were scored. B3's kernel is a 285k-line PTX file, so only its site cells could be computed, one instantiation at a time (D4).

**What fencecut found.**
- It flagged all eight in-model held-out bugs at the site, in every reading each bug violates.
- The out-of-model bug (B5, cluster scope) was flagged by Relaxed and Issuer and missed by Strict, as predicted.
- The merged fixes cleared the site in the readings they satisfy. The exceptions are B1 and B3, as predicted: two known imprecisions of the checker keep their fixed versions flagged.
- The two misplaced-fence bugs (torchao #4278, TileLang #3446) are flagged at the site by Strict and not by Relaxed, as the MT-only class predicts.

**How fixes are placed.** In 7 of the 10 bugs whose fix side the cells show, the fix fences on the accessor side, before the hand-off. Issuer flags each of these, and Strict accepts them.

**Precision is low.** On current library versions, 37 % of report groups are real at the text level, and 10 % at the bug level. The main false-positive causes are the address analysis, then one-location findings and the barrier hubs.

**Hardware.** We built torchao's two kernels for sm_90a and ran them on two H100s, 2,000 launches per arm. They never produced a wrong output, even with the site fence removed. No window was found, so this test cannot separate M★/MI from MT for this shape.

## Population

| set | bugs | fix status | built and scored |
|---|---|---|---|
| dev (checked while building the checker) | A1 TileLang #2634, A4 CUTLASS #3721, A5 FA3 #3009, A6 TileLang #3446 | A1 merged; A4, A5, A6 open PRs by third parties (synthetic after) | 4/4 |
| held-out, upstream | H1 torchao #4278, H2 FBGEMM HSTU #5637, H3 DeepEP #642, B2 FlashInfer #6138, B3 TensorRT-LLM #17621 | merged | 5/5 (B3: cells only) |
| held-out, probe-checked (compiler bugs) | B4 TileLang #1850, B6 Triton #6405 | merged | 2/2 |
| held-out, own kernel | B1 Triton #7262 (the user kernel is ours) | merged | 1/1 |
| held-out, out of model (cluster) | B5 FlashInfer #7428 | merged | 1/1 |

Every held-out bug was built and passed its gates:
- the same command and staging path for both versions;
- ptxas;
- the site opcodes and the site `.loc` lines present in both versions.

Tier C bugs and the two negative controls were not attempted.

## Headline: held-out, upstream, merged fixes

| | Relaxed | Strict | Issuer | Defensive |
|---|---|---|---|---|
| **Differential recall** (flagged before and clean after the merged fix, per reading in violates ∩ fix_satisfies) | **3/4** | **4/5** | - | - |
| **Recall** (flagged before / bugs whose before violates the reading) | 4/4 | 5/5 | 4/4 | 5/5 |
| Predicted (models, frozen): differential, recall | 3/4, 4/4 | 4/5, 5/5 | -, 4/4 | -, 5/5 |

- H1 violates only Strict and Defensive (its fence is placed after the barrier), so it is not counted under Relaxed or Issuer.
- Every number equals its frozen prediction.
- Site recall is 8/8, 10/10, 8/8 and 10/10 (H1 and H2 have two sites each, B2 has four).

**B3 is the one miss in each differential column, as predicted.** Its merged fix is correct by the source:
- every lane fences unconditionally at `fusedMoeCommKernels.cu:692`;
- that fence is before the `__syncwarp` at `:693`, which hands the buffer to lane 0's bulk store.

No upstream failure was reported for B3. The checker still flags the after at the site, in all 9 instantiations on both archs:
- **Relaxed:** on each arch, the stored witness runs from a site store through its `__syncwarp` into the checker's single warp hub, and out of the hub to the bulk store, skipping the new fence.
  - sm_90a: the unpack store `ll128Proto.cuh:140`, through `:144`.
  - sm_100a: the field memmove store `fusedMoeCommKernels.cu:489`, through its own `__syncwarp`.
- **Strict:** the reading takes the store's first release, the `:144` `__syncwarp`, which no fence precedes, and does not credit the later fenced hand-off. It is the same hand-off finding before and after, so B3's Strict recall is nominal.

These are two known kinds of imprecision: a shared sync hub, and Strict's first-release rule. The same two kinds fail B1, where the hub is the `bar.sync 0` hub. One witness per cell and arch was inspected.

**Other held-out groups:**
- **Probe-checked (B4, B6):** differential recall Relaxed 2/2, Strict 1/1, Issuer 1/1.
- **Own kernel (B1, Triton #7262):** recall 1/1 in every reading. Differential recall is 0/1 in Relaxed and Strict, **as predicted**. Triton's pass places a correct fence, but the checker still flags the after:
  - in Relaxed, every `bar.sync 0` shares one hub, so a route skips the new fence;
  - in Strict, the reading takes the first qualifying release.
- **Out of model (B5, `tcgen05.cp.cta_group::2`):** Relaxed and Issuer flag it at cluster scope. The Strict cell is c before and after. This is the predicted scope-assignment gap: a Strict hand-off into a `cta_group::2` consumer is not marked cluster.

## Prediction agreement

| group | cells matching (Relaxed, Strict, Issuer) |
|---|---|
| held-out, upstream | 90/90 |
| held-out, probe-checked | 12/12 |
| held-out, own kernel | 12/12 |
| held-out, out of model | 6/6 |
| dev | 42/42 |
| **all** | **162/162** |

**Every cell is as pre-registered.** That is less than it sounds. A model mirrors its source, so the before cells were nearly certain. The informative part is the before → after transitions. The 120 held-out cells form 63 before → after pairs:
- 29 are U → c: the fix cleared the site;
- 4 are c → U: H1's Issuer cells, where the accessor-side fix leaves the issuing thread unfenced;
- 25 are U → U and 5 are c → c.

24 held-out cells (B1, B3) are U everywhere; a checker that flags everything would match those too. Every transition was observed as predicted, in every instantiation of the real fixed kernel.

**Unpredicted extras.** These are changed-set items outside the sites that no `Change` predicted: B1 12, B5 10, H3 1,152. B3's were not computed (cells only). Each has a written cause in `results/known-bugs-recall-causes.md`:
- B1's, and 1,096 of H3's, are line shifts seen by the predicate method;
- H3's other 56, and B5's 10, are real disappearances of false-positive routes that the fix's fence cuts.

No extra is a new finding about a bug.

**Two limits of the changed set:**
- The predicate method names an instruction by its outermost user frame. That collapses FA3 (A5) to 1 name per entry and B1 to 2, so their changed sets say little.
- 8 of 66 predicted Changes were not observed (`results/known-bugs-changes-seen.md`):
  - A5's 4 are lost to that collapse;
  - B2's 1 and H3's 3 are "appears" items that the per-source rule (settled before the freeze) cannot produce, in the models as well as in the real kernels.

## The MT-only class

- **TileLang #3446 (A6)**, FlashAttention epilogue, sm_90a and sm_100a. At the site:
  - before: R c / S U / I c;
  - the PR's final placement (fence before the barrier, every thread): R c / S c / I U;
  - its first commit (fence hoisted, still after the barrier) leaves the cells unchanged.
- **torchao #4278 (H1)**, both kernels, sm_90a and sm_100a. At the site:
  - before: R c / S U / I c, with Strict U in 4/4 and 16/16 instantiations;
  - after: R c / S c / I U.
- The kernels have other findings, so "MT-only" is a statement about the site only:
  - H1's pipelined kernel has Relaxed findings elsewhere, before and after;
  - the merged torchao fix makes the kernel *noisier* under Relaxed: two `bar 0` hub routes from bookkeeping stores now skip the moved fence. This was predicted, and the routes are triaged false.

## Where the fixes put the fence

*Accessor side* means the thread that made the generic access fences before its hand-off. It is the writer for RAW bugs and the reader for WAR bugs (H3, H2's second site, B1).

| fix | fence placement | Relaxed | Strict | Issuer (after, at the site) |
|---|---|---|---|---|
| merged: H1, H2, H3, B2, B6; open PRs: A5, A6 (final) | accessor side, before the hand-off | c | c | **U** |
| merged: A1, B4 (both TileLang's compiler pass); open PR: A4; superseded: H3's first commit | at the use, after the acquire | c | **U** | c |

**Counting each bug's final fix once:**
- 7 of the 10 bugs whose fix side the cells show are accessor-side, and 3 fence at the use.
- Merged fixes only: 5 of 7 are accessor-side; the two at-use fixes both come from TileLang's compiler pass.
- B1, B3 and B5 are accessor-side by their source, but their after cells cannot show it.

**Two PRs changed side during review.** DeepEP's PR moved from an at-use first commit to an accessor-side merge. TileLang's PR #3462 moved its fence from after the barrier to before it.

So most fixes in this corpus satisfy MT, which M★ does not require. This is not a claim about libraries in general:
- current releases still contain issuer-side placements: 8 Strict-only groups in the precision block, with the reason "issuer-side fence";
- H1's and A6's buggy versions shipped one.

Issuer flags every accessor-side fix, so a tool that checked only MI would reject most of these fixes.

## Repair vs the maintainers (descriptive)

**What is compared.** Static cost under the same weights (`weights.instr_static`): the total over every two-way CTA proxy fence in the scored entries, including fences that were already there. H1's 8,848 is all pre-existing fences; its fix only moves one.

**Why the comparison favours the maintainers.** fencecut repairs **every** finding of the reading in those entries, false positives included. A maintainer fixes one site. "Clean" below means clean at the site, in R(elaxed), S(trict) and I(ssuer).

| bug | maintainers' after: fences, cost, clean | fencecut Relaxed repair | fencecut Strict (repair, or `optimize` for A6/H1) |
|---|---|---|---|
| A1 | 1, 40, R I | 1, 40, R I (equal cost; the fence one instruction earlier) | 10, 400, R S I |
| A4 | 12, 264, R I | 12, 264, R I (same count and cost as PR #3724; placement matched by text, not by ordinal) | 18, 312, R I |
| A5 | 5, 320, R S | 19, 5,490, R I | 31, 5,953, R I |
| A6 sm_90a | 1, 4, R S | 1, 1, R I (before is Relaxed-clean; nothing added) | optimize 1, 4, R S (exactly the PR's final placement) |
| A6 sm_100a | 1, 4, R S | 9, 9, R I | optimize 3, 84, R S |
| H1 sm_90a | 76, 8,848, R S | 92, 8,972, R I (before is Relaxed-clean at the site) | optimize 172, 9,936, R S |
| H1 sm_100a | 252, 7,568, R S | 368, 7,684, R I | optimize 388, 8,696, R S |
| H2 | 6, 100, R S | 6, 100, R S | 6, 100, R S |
| H3 | 40, 81,920, R S | 176, 249,856, R I | 200, 275,968 (sm_90a) / 275,472 (sm_100a), R S I |
| B1 | 1, 40, none | 1, 20, R I | 4, 160, R S |
| B2 | 24, 2,112, R S | 24, 462, R I | 71, 2,966, R S |
| B4 | 1, 40, R I | 4, 88, R I (3 added, 48; the before's own fence is kept) | 4, 88, R S |
| B5 | 17, 1,101, R S | 16, 761, S only (site still flagged at cluster scope) | 20, 1,522, R S |
| B6 | 2, 88, R S | 1, 10, R I | 3, 89, R S |
| B3 | - | not run (D4) | - |

**The frozen expectation: fencecut's Relaxed repair is never dearer.** It is tested on the 9 missing-fence bugs where the comparison is valid. B5 is excluded because its repair leaves the site flagged, and B3 was not run.
- It holds for 6: A1, A4 and H2 are equal; B1, B2 and B6 are cheaper.
- It fails for 3:
  - A5: the maintainers' fix is not only fences (it also adds `cp_async_wait<0>`);
  - H3 and B4: fencecut also repairs the kernel's other findings, most of them false positives.

**The three cheaper repairs clear only Relaxed and Issuer.** The maintainers' B2 and B6 fixes also clear Strict. fencecut's Strict repair is dearer than the maintainers' fix for all three: B1 160 vs 40, B2 2,966 vs 2,112, B6 89 vs 88.

**The two misplaced-fence bugs are outside the expectation**, because their before is Relaxed-clean at the site. Under `optimize --mode strict`:
- A6 equals the PR on sm_90a and is dearer on sm_100a (84 vs 4);
- H1 is dearer on both archs (9,936 vs 8,848; 8,696 vs 7,568), because it also fences the bookkeeping hand-offs that the maintainers left.

**One comparison was not run.** The prereg named `optimize --mode strict` for H3 (first commit vs merged). The scorer runs `optimize` only when the fix moves a fence, and H3's adds fences, so it was not run.

**Costs are static only.** No repaired kernel was run.

## Precision (`results/known-bugs-precision.md`)

| block | site groups | text-level | bug-level | false-positive causes (groups) |
|---|---|---|---|---|
| current releases (CUTLASS v4.9.0, Triton 3.9.0, TileLang 0.1.16 plus our TileLang 0.1.14 #2634 reproducer, ThunderKittens, DeepGEMM, FA3) | 175 | **37 %** (65/175) | **10 %** (18/175: 8 candidates; 10 known issues, which are the dev bugs A1, A4, A5) | address analysis 69, one-location 29, hubs 12 (FA3 named-barrier wildcard 6, `bar 0` 4, `[mbar]` 2) |
| merged after-builds (fix-commit versions, not current releases) | 52 | 29 % (15/52) | 10 % (5/52) | hubs 21 (`bar 0` / named 13, warp 5, `[mbar]` 3), address 12, one-location 4 |

**What counts as real:**
- Text-level counts the reports that point at a real missing ordering under some reading, including model-only ones (registers consumed before the hand-off; an issuer-side fence).
- Bug-level counts candidates and known issues only.
- No bug-level group has failed on hardware: every candidate stress-tested in the checker's bug hunt gave a valid null.

**What was triaged.** Every Relaxed and Strict-only report group has a recorded verdict. Issuer is not triaged.

**What to fix first.** Over both blocks, the address analysis causes 81 of the 147 false-positive groups. One-location findings and the barrier hubs cause 33 each.

**New bug-level groups in the after-builds block.** There are five, none hardware-checked:
- 2 in FlashInfer's untouched general family `kernel_msa_decode_nvfp4_kv_paged`, which has the same shape as #6138 and no proxy fence anywhere;
- 2 in TileLang 0.1.9's pipelined epilogue (non-default flags);
- 1 in DeepEP's send-phase `meta_buffers` store, which is fenced only when casting.

## Hardware (`results/known-bugs-torchao-hw.md`)

**What ran.** Our sm_90a build of torchao's source; upstream builds it for sm_100 only.
- Two H100 jobs ran concurrently on two GPU UUIDs, for $0.62.
- Each job: 1,000 launches per arm per kernel, fresh random input each launch, every output byte compared.
- The injected-stale control was caught 1,000/1,000.

**Result.** Stripped, before and after were 0 wrong in every case. Pooled over the two jobs: 0 of 2,000 per arm (≤ 1.5/1,000 at 95 %). By the frozen rule, **no window was found, so before and after are uninformative**.

**Prediction.** A window in the pipelined kernel was predicted. It was **not confirmed**.

**Limits:**
- one shape per kernel;
- short kernels (13–16 µs);
- no bystander load;
- the simple kernel's "no window" is weaker, because only 90–92 % of its control's tiles get signature (i);
- no power statement.

**Consequence.** We could not make torchao's pre-fix kernel fail on H100, even with the site fence removed.

## Threats to validity

- **Corpus:**
  - It is bugs that someone found and fixed by search, biased toward shapes that are easy to see.
  - Tier C (about 11 more known fixes) and the two negative controls (FA #2462, vllm-fa #203) were not run.
  - Three fixes are open PRs, not merged code. All three are by third parties, not by us (confirmed by the author, 2026-12-06), so they are independent evidence of how fixes are placed, but not of what maintainers accept.
- **Judgments:** `violates` and `fix_satisfies` are our own judgments from the memory model, and the models and predictions were written with knowledge of the checker.
- **Site cells:** a site is U when any finding matches its line matchers. One witness per cell was read, not every route.
- **Precision:** one person triaged it, and Issuer is untriaged.
- **Repair:** costs are static, and the repaired kernels were never run.
- **Builds:** one build configuration per bug (flags, one or two archs).
- **Hardware:** the null result has no power statement.

## What the known-bugs study supports, and what it does not

**Supports:**
- **Recall.** On the eight in-model held-out bugs, fencecut flags the site in every reading the bug violates. On the merged fixes, it clears the site in the readings each fix satisfies, except B1 and B3. Every cell was frozen beforehand.
  - B1 and B3 fail by prediction, because of two known imprecisions (a shared sync hub; Strict's first-release rule).
  - B5 (out of model) is missed by Strict, as predicted.
- **Fix placement.** Most fixes in this corpus fence on the accessor side, so they satisfy MT. fencecut's Strict reading accepts those fixes, and its Issuer reading rejects them.
- **Precision.** The checker's reports on current libraries are mostly not bugs (10 % bug-level). The cost list names what to fix first: the address analysis, then one-location findings and the barrier hubs.

**Does not support:**
- recall on bugs nobody has found;
- that a flagged site fails on hardware (the one test found no window);
- anything about speed (see the timing study).

## Corrections for the report

- The proposal says missing WAR fences gave wrong outputs in FBGEMM and torchao. The forum says otherwise: those two fixes came from a sweep, with no wrong output reported, and both are RAW, not WAR.
- DeepEP #642's merged fix is accessor-side (a reader-side fence before the hand-off), not issuer-side as the CPSC 521 handoff says.
- We could not make torchao's pre-fix kernel fail on H100, even with the site fence removed.
