## Notable rows

*Hand-written after reading the run (`results/litmus-replace/notable.md`, spliced in by the script).
Both archs give the same placements and classes; the only differences are the families built for
one arch (`wga` on sm_90a, `tca` on sm_100a).*

**1. On the test pair, fencecut never costs more than the hand placement.** Every optimize row of a
hand variant meant for the mode is *same placement*, *equivalent* or *cheaper*. The repair of each baseline costs
exactly what the cheapest hand variant for that reading costs. There is no *more expensive* row.

**2. The *cheaper* rows are the doubly fenced variants.** `mpa/pf_wi`, `war/pf_rp`, `wga/pf_wi`
and `tca/pf_wi` fence both sides. They are meant for defensive, and under defensive fencecut keeps
both fences. Under relaxed or strict it keeps one: the issuer-side fence for relaxed (any fence on
the route closes it), the writer-side fence for strict (it must sit before the release). Cost 640 →
320 (`tca`: 330 → 10 relaxed, 330 → 320 strict).

**3. `tca/pf_w` under relaxed: the writer-side fence moves to the issuer, 320 → 10.** The writers
run on every warp, the issuer on one. The relaxed cut puts one fence before the
`tcgen05.mma`. That is the same cost as the hand `pf_i` row, but a later site: after `elect.sync` and
`tcgen05.fence::after_thread_sync`, not before `elect.sync`. Both close every route. The cut prefers
the latest gap among equal costs (sink-side). The SASS position check finds the `UTCMMA` hand-off
waiting on the fence's scoreboard (status `waits`).

**4. *Equivalent* rows: the same cost at a later gap.**
- `mpa_relay/pf_l` (relaxed): the hand fence sits in the relay thread. fencecut moves it to just
  before the TMA store. The checker does **not** count the hand fence as closing the pair: the
  writer reaches the issuer through `bar 2` and bypasses the relay (every-path vs some-path, the
  allowlisted row of the litmus oracle). So the fencecut placement is stronger at the same cost.
- Repairs of `corw`, `war`, `mpa_t`, `mpa_ca_wg1`, `tca` (relaxed) and `corw`, `war`, `tca`
  (strict/defensive): the hand fence sits early in its slot. fencecut's fence lands at the end of the
  same thread's segment, just before the issue (relaxed) or just before the `mbarrier.arrive` (strict).
  For example: `corw` relaxed, before the TMA load instead of after the store X. Same thread, same
  loop depth, same cost.

**5. The whole entry costs more than the test pair, by design.** The hand variants fence only the
litmus test pair. Each kernel has other shared-memory routes to the async ops, and fencecut fences
those too:
- the issuer's own store `Xi` before `bar:hi` → the TMA store (`mpa*` strict: a second fence before
  `bar:hi`, whole 640 vs pair 320);
- the prologue TMA load (`[init]`) in `war` (relaxed: a fence before it, whole 640 vs pair 320;
  strict: also one before the init `arrive.expect_tx`, whole 960);
- the stress warp (defensive: one fence after its setup `mov`, 32 units);
- in `gla`, the reader's record store → the next TMA load (three fences at depth 0, 96 units).
For the relaxed reading, whole-entry optimize therefore **moves** writer-side hand fences (`mpa/pf_w`,
`mpa_t/pf_w`, `mpa_ca/pf_w`, `war/pf_r`, ...) to the issuer: one fence before the issue closes the
test pair and the issuer's own routes at once. The pair-restricted run keeps them.
"Moved" in the tables means: fencecut deleted the hand fence and placed at least one fence
elsewhere.

**6. The optimize safety loop kept a fence in four optimize rows, on both archs; all are clean.** The rows are
`mpa_relay/pf_i`, `mpa_relay_lat/pf_i` and `mpx/pf_i` under strict, and `mpa_ca/pf_pre` under
relaxed. In each, the first cut moved the hand fence away. That fence happened to block an
async→generic route: from the TMA store's `cp.async.bulk.wait_group`, through the mbarrier hub,
around the loop, to a generic write. The write is the harness `status` store after the loop (`mpx`,
`mpa_relay*`), or the next iteration's `cp.async.wait_group` (`mpa_ca`). The safety loop in `place.py` keeps that
fence ("async->generic route") and solves again: one re-solve each (note `optimize safety: 1
re-solve(s); kept {...}`).
The output keeps the hand fence and adds the fence the reading needs: before `bar:hw` for strict,
before the issue for `pf_pre`. The kept fence is in `kept` and counted in `cost`, `shipped` and
`by_role` (since the 2026-12-04 re-review). These four rows are all *hand not meant for this reading* rows (`pf_i` targets relaxed;
`pf_pre` targets no reading), so the classification does not change. The pair-restricted runs need
no such pin. The async→generic check now passes on every output (before the D4.6 change: 4 test ×
mode cells per arch failed it).

**7. `cowr/pf_all` (unqualified hand fence) is kept whole in every hardware output.** The outputs use
`keep_unqualified=True`, so the fence is pinned ("unqualified (kept whole)"). The row is *not
comparable* (the cowr reference is `pf_cta`), and its cubins pass the SASS position check. One extra
row, under `results/litmus-replace/f4-split/` and not in the manifest's hardware set, shows what the F4
split ships: relaxed optimize of `tl_cowr__pf_all` with `keep_unqualified=False`. The statement diff,
checker rerun, async→generic and ptxas pass. The SASS position check fails, and it is report only
here. The unqualified fence was `MEMBAR.ALL.CTA; MEMBAR.ALL.GPU; FENCE.VIEW.ASYNC.S` after the
`STS.128`. After the split, ptxas hoists the `.global` half (`FENCE.VIEW.ASYNC.G`) above the
`STS.128`, and `MEMBAR.ALL.GPU` is gone. That is harmless for the shared-memory test pair, but it is
an edit at GPU scope.

**8. No residue anywhere.** Strict's unfixable source appears only in `mpa_ca_mbar` (the
`cp.async.mbarrier.arrive` [arrive]). As planned, strict and defensive repair it with the relaxed
stage-2 fence before the issue (cost 320). No hand variant of `mpa_ca_mbar` is meant for strict
(MT = A).

**9. `war/uni` (one-way `::read` release/acquire)** is *not comparable*. The one-way fences are
pinned. The checker does not credit the pair in v1, so fencecut adds the same two-way fences as in the repair of `none`
(relaxed 640, strict 960, defensive 992 static units). Under strict and defensive ptxas then needs one
more register (39 → 40, the count of `none`), the only register change in the suite.

**10. Not comparable by design: `cld`** (cluster scope, out of model) and **`gla`** (the test pair is
in global memory). `cld` repair adds nothing under relaxed and strict: its only routes are cluster
scope. Under defensive it adds one CTA-scope issuer fence. `gla`'s whole-entry fences protect its
shared-memory record word only.

