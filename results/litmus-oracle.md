# Litmus oracle

Generated 2026-12-03 22:28 by `scripts/litmus_oracle.py`. Model A <=> checker `unfenced` or `race`. Test pair selected on the input side by source tags ['X', 'Xb', 'Xc', 'Xr', 'Xs', 'burst'] (+ ['arrive', 'ca_wait', 'young'] in mpa_ca*) and sink tags ['issue', 'mma'].

**Gate: PASS** (0 failure(s))

**How to read these numbers.** This is a regression suite, not a held-out test: the readings were designed with these rows in view (the Strict `unfixable` rule of p3-plan D1 fixed `mbar_cut_pf_i`). Agreement is for the tagged test pair only; whole-kernel verdicts without the tag filter agree less often. Delay and spin variants have the same event sequence as `none`, so the distinct-sequence count is the fair one. Most rows are allowed (A), so a checker that always says `unfenced` already scores high: the informative numbers are the forbidden rows and the unsound cells (model A, checker clean), listed under each table. Defensive is Strict ∪ Issuer, not an independent test. Cluster-scope rows are excluded (`clean` means clean at CTA scope).

- predictions: 256/256 row × reading cells give the same verdict on sm_90a and sm_100a, so the second arch is a consistency check, not independent evidence.
- p7: 124/124 row × reading cells give the same verdict on sm_90a and sm_100a, so the second arch is a consistency check, not independent evidence.

## predictions, sm_90a (64 compared rows)

| reading vs column | agree | model A, chk A | model A, chk F | model F, chk A | model F, chk F |
|---|---|---|---|---|---|
| relaxed vs MC-blk (MC) | 62/64 | 48 | 0 | 2 | 14 |
| strict vs MT | 63/64 | 54 | 0 | 1 | 9 |
| issuer vs MI | 63/64 | 54 | 0 | 1 | 9 |
| defensive vs MT∨MI | 63/64 | 58 | 0 | 1 | 5 |

- relaxed: 39/41 on distinct event sequences; forbidden rows 14/16; unsound cells (model A, checker clean) 0; always-`unfenced` baseline 48/64.
- strict: 40/41 on distinct event sequences; forbidden rows 9/10; unsound cells (model A, checker clean) 0; always-`unfenced` baseline 54/64.
- issuer: 40/41 on distinct event sequences; forbidden rows 9/10; unsound cells (model A, checker clean) 0; always-`unfenced` baseline 54/64.
- defensive: 40/41 on distinct event sequences; forbidden rows 5/6; unsound cells (model A, checker clean) 0; always-`unfenced` baseline 58/64.

- Rows sharing an identical PTX text (modulo names, `.loc`) with another row of the same family: 0 beyond the first of 0 group(s).
- Rows sharing an identical event sequence (delay/spin loops vanish) with another row of the same family: 23 beyond the first of 6 group(s): corw/delay, corw/none, corw/spin, corw/view_only; cowr/delay, cowr/none, cowr/post_delay, cowr/spin, cowr/view_only; mpa/delay_i, mpa/delay_w, mpa/none, mpa/spin_i, mpa/spin_w, mpa/view_only_i; mpa_relay/delay_l, mpa_relay/none, mpa_relay/spin_l, mpa_relay/view_only_l; mpx/none, mpx/spin_l, mpx/view_only_l; war/delay_p, war/delay_r, war/none, war/spin_p, war/spin_r, war/view_only_p, war/view_only_r

| row | src | snk | noise | relaxed | strict | issuer | defensive | note |
|---|---|---|---|---|---|---|---|---|
| corw/acqrel_cta | 4 | 1 | 2 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| corw/delay | 4 | 1 | 2 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| corw/drain | 4 | 1 | 2 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| corw/none | 4 | 1 | 2 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| corw/pf_cta | 4 | 1 | 0 | F/clean | F/clean | F/clean | F/clean |  |
| corw/spin | 4 | 1 | 2 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| corw/view_only | 4 | 1 | 2 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| cowr/acqrel_cta | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| cowr/delay | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| cowr/drain_only | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| cowr/none | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| cowr/pf_all | 2 | 1 | 0 | F/clean | F/clean | F/clean | F/clean |  |
| cowr/pf_cta | 2 | 1 | 0 | F/clean | F/clean | F/clean | F/clean |  |
| cowr/post_delay | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| cowr/post_pf | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| cowr/readback_drain | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| cowr/spin | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| cowr/syncs_only | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| cowr/view_only | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/acqrel_i | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/acqrel_w | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/delay_i | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/delay_w | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/glob_b | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/glob_i | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/none | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/pf_b | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/pf_i | 2 | 1 | 0 | F/clean | A/unfenced | F/clean | A/unfenced |  |
| mpa/pf_ib | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/pf_w | 2 | 1 | 1 | F/clean | F/clean | A/unfenced | A/unfenced |  |
| mpa/pf_wi | 2 | 1 | 0 | F/clean | F/clean | F/clean | F/clean |  |
| mpa/readback_i | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/spin_i | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/spin_w | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/view_only_i | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_relay/acqrel_l | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_relay/delay_l | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_relay/none | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_relay/pf_i | 2 | 1 | 0 | F/clean | A/unfenced | F/clean | A/unfenced |  |
| mpa_relay/pf_l | 2 | 1 | 0 | **F/unfenced** (allowlisted) | A/unfenced | A/unfenced | A/unfenced | relaxed: every-path vs some-path: the writer -> bar 2 -> issuer route bypasses the relay's fence; alt-route-fenced |
| mpa_relay/pf_w | 2 | 1 | 0 | F/clean | F/clean | A/unfenced | A/unfenced |  |
| mpa_relay/spin_l | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_relay/view_only_l | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpx/acqrel_l | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpx/none | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpx/pf_i | 2 | 1 | 0 | F/clean | A/unfenced | F/clean | A/unfenced |  |
| mpx/pf_l | 2 | 1 | 0 | F/clean | A/unfenced | A/unfenced | A/unfenced |  |
| mpx/pf_w | 2 | 1 | 0 | F/clean | F/clean | A/unfenced | A/unfenced |  |
| mpx/spin_l | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpx/view_only_l | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| war/acqrel_p | 4 | 1 | 18 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| war/acqrel_r | 4 | 1 | 18 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| war/bar_handoff | 4 | 1 | 18 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| war/delay_p | 4 | 1 | 18 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| war/delay_r | 4 | 1 | 18 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| war/none | 4 | 1 | 18 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| war/pf_p | 4 | 1 | 4 | F/clean | A/unfenced | F/clean | A/unfenced |  |
| war/pf_r | 4 | 1 | 11 | F/clean | F/clean | A/unfenced | A/unfenced |  |
| war/pf_rp | 4 | 1 | 4 | F/clean | F/clean | F/clean | F/clean |  |
| war/spin_p | 4 | 1 | 18 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| war/spin_r | 4 | 1 | 18 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| war/uni | 4 | 1 | 18 | **F/unfenced** (allowlisted) | **F/unfenced** (allowlisted) | **F/unfenced** (allowlisted) | **F/unfenced** (allowlisted) | relaxed, strict, issuer, defensive: one-way ::read release/acquire pair not credited in v1; conservative |
| war/view_only_p | 4 | 1 | 18 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| war/view_only_r | 4 | 1 | 18 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |

## predictions, sm_100a (64 compared rows)

| reading vs column | agree | model A, chk A | model A, chk F | model F, chk A | model F, chk F |
|---|---|---|---|---|---|
| relaxed vs MC-blk (MC) | 62/64 | 48 | 0 | 2 | 14 |
| strict vs MT | 63/64 | 54 | 0 | 1 | 9 |
| issuer vs MI | 63/64 | 54 | 0 | 1 | 9 |
| defensive vs MT∨MI | 63/64 | 58 | 0 | 1 | 5 |

- relaxed: 39/41 on distinct event sequences; forbidden rows 14/16; unsound cells (model A, checker clean) 0; always-`unfenced` baseline 48/64.
- strict: 40/41 on distinct event sequences; forbidden rows 9/10; unsound cells (model A, checker clean) 0; always-`unfenced` baseline 54/64.
- issuer: 40/41 on distinct event sequences; forbidden rows 9/10; unsound cells (model A, checker clean) 0; always-`unfenced` baseline 54/64.
- defensive: 40/41 on distinct event sequences; forbidden rows 5/6; unsound cells (model A, checker clean) 0; always-`unfenced` baseline 58/64.

- Rows sharing an identical PTX text (modulo names, `.loc`) with another row of the same family: 0 beyond the first of 0 group(s).
- Rows sharing an identical event sequence (delay/spin loops vanish) with another row of the same family: 23 beyond the first of 6 group(s): corw/delay, corw/none, corw/spin, corw/view_only; cowr/delay, cowr/none, cowr/post_delay, cowr/spin, cowr/view_only; mpa/delay_i, mpa/delay_w, mpa/none, mpa/spin_i, mpa/spin_w, mpa/view_only_i; mpa_relay/delay_l, mpa_relay/none, mpa_relay/spin_l, mpa_relay/view_only_l; mpx/none, mpx/spin_l, mpx/view_only_l; war/delay_p, war/delay_r, war/none, war/spin_p, war/spin_r, war/view_only_p, war/view_only_r

| row | src | snk | noise | relaxed | strict | issuer | defensive | note |
|---|---|---|---|---|---|---|---|---|
| corw/acqrel_cta | 4 | 1 | 2 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| corw/delay | 4 | 1 | 2 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| corw/drain | 4 | 1 | 2 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| corw/none | 4 | 1 | 2 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| corw/pf_cta | 4 | 1 | 0 | F/clean | F/clean | F/clean | F/clean |  |
| corw/spin | 4 | 1 | 2 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| corw/view_only | 4 | 1 | 2 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| cowr/acqrel_cta | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| cowr/delay | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| cowr/drain_only | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| cowr/none | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| cowr/pf_all | 2 | 1 | 0 | F/clean | F/clean | F/clean | F/clean |  |
| cowr/pf_cta | 2 | 1 | 0 | F/clean | F/clean | F/clean | F/clean |  |
| cowr/post_delay | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| cowr/post_pf | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| cowr/readback_drain | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| cowr/spin | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| cowr/syncs_only | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| cowr/view_only | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/acqrel_i | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/acqrel_w | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/delay_i | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/delay_w | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/glob_b | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/glob_i | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/none | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/pf_b | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/pf_i | 2 | 1 | 0 | F/clean | A/unfenced | F/clean | A/unfenced |  |
| mpa/pf_ib | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/pf_w | 2 | 1 | 1 | F/clean | F/clean | A/unfenced | A/unfenced |  |
| mpa/pf_wi | 2 | 1 | 0 | F/clean | F/clean | F/clean | F/clean |  |
| mpa/readback_i | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/spin_i | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/spin_w | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa/view_only_i | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_relay/acqrel_l | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_relay/delay_l | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_relay/none | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_relay/pf_i | 2 | 1 | 0 | F/clean | A/unfenced | F/clean | A/unfenced |  |
| mpa_relay/pf_l | 2 | 1 | 0 | **F/unfenced** (allowlisted) | A/unfenced | A/unfenced | A/unfenced | relaxed: every-path vs some-path: the writer -> bar 2 -> issuer route bypasses the relay's fence; alt-route-fenced |
| mpa_relay/pf_w | 2 | 1 | 0 | F/clean | F/clean | A/unfenced | A/unfenced |  |
| mpa_relay/spin_l | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_relay/view_only_l | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpx/acqrel_l | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpx/none | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpx/pf_i | 2 | 1 | 0 | F/clean | A/unfenced | F/clean | A/unfenced |  |
| mpx/pf_l | 2 | 1 | 0 | F/clean | A/unfenced | A/unfenced | A/unfenced |  |
| mpx/pf_w | 2 | 1 | 0 | F/clean | F/clean | A/unfenced | A/unfenced |  |
| mpx/spin_l | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpx/view_only_l | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| war/acqrel_p | 4 | 1 | 18 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| war/acqrel_r | 4 | 1 | 18 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| war/bar_handoff | 4 | 1 | 18 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| war/delay_p | 4 | 1 | 18 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| war/delay_r | 4 | 1 | 18 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| war/none | 4 | 1 | 18 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| war/pf_p | 4 | 1 | 4 | F/clean | A/unfenced | F/clean | A/unfenced |  |
| war/pf_r | 4 | 1 | 11 | F/clean | F/clean | A/unfenced | A/unfenced |  |
| war/pf_rp | 4 | 1 | 4 | F/clean | F/clean | F/clean | F/clean |  |
| war/spin_p | 4 | 1 | 18 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| war/spin_r | 4 | 1 | 18 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| war/uni | 4 | 1 | 18 | **F/unfenced** (allowlisted) | **F/unfenced** (allowlisted) | **F/unfenced** (allowlisted) | **F/unfenced** (allowlisted) | relaxed, strict, issuer, defensive: one-way ::read release/acquire pair not credited in v1; conservative |
| war/view_only_p | 4 | 1 | 18 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| war/view_only_r | 4 | 1 | 18 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |

## p7, sm_90a (39 compared rows)

| reading vs column | agree | model A, chk A | model A, chk F | model F, chk A | model F, chk F |
|---|---|---|---|---|---|
| relaxed vs MC-blk (MC) | 39/39 | 29 | 0 | 0 | 10 |
| strict vs MT | 39/39 | 33 | 0 | 0 | 6 |
| issuer vs MI | 39/39 | 33 | 0 | 0 | 6 |
| defensive vs MT∨MI | 39/39 | 37 | 0 | 0 | 2 |

- relaxed: 29/29 on distinct event sequences; forbidden rows 10/10; unsound cells (model A, checker clean) 0; always-`unfenced` baseline 29/39.
- strict: 29/29 on distinct event sequences; forbidden rows 6/6; unsound cells (model A, checker clean) 0; always-`unfenced` baseline 33/39.
- issuer: 29/29 on distinct event sequences; forbidden rows 6/6; unsound cells (model A, checker clean) 0; always-`unfenced` baseline 33/39.
- defensive: 29/29 on distinct event sequences; forbidden rows 2/2; unsound cells (model A, checker clean) 0; always-`unfenced` baseline 37/39.

- Rows sharing an identical PTX text (modulo names, `.loc`) with another row of the same family: 0 beyond the first of 0 group(s).
- Rows sharing an identical event sequence (delay/spin loops vanish) with another row of the same family: 10 beyond the first of 7 group(s): mpa_ca/delay_w, mpa_ca/none, mpa_ca/spin_i; mpa_ca/nowait, mpa_ca/nowait_delay; mpa_ca_mbar/mbar_cut, mpa_ca_mbar/spin_i; mpa_ca_self/self, mpa_ca_self/spin_i; mpa_ca_wg1/delay_w, mpa_ca_wg1/wg1; mpa_t/delay_w, mpa_t/none, mpa_t/spin_i, mpa_t/spin_w; wga/none, wga/spin_i
- Relaxed compared with MC (the row has no MC-blk column): mpa_t/acqrel_i, mpa_t/delay_w, mpa_t/none, mpa_t/pf_i, mpa_t/pf_w, mpa_t/spin_i, mpa_t/spin_w, wga/acqrel_i, wga/none, wga/nosync, wga/pf_i, wga/pf_w, wga/pf_wi, wga/self, wga/spin_i.

| row | src | snk | noise | relaxed | strict | issuer | defensive | note |
|---|---|---|---|---|---|---|---|---|
| cld/cta_w | 2 | 1 | 0 | A/clean | A/clean | A/clean | A/clean | cluster row: cluster scope ok |
| cld/nobar | 2 | 1 | 0 | A/clean | A/clean | A/clean | A/clean | cluster row: cluster scope ok |
| cld/none | 2 | 1 | 0 | A/clean | A/clean | A/clean | A/clean | cluster row: cluster scope ok |
| cld/pf_i | 2 | 1 | 0 | F/clean | A/clean | F/clean | A/clean | cluster row: cluster scope ok |
| cld/pfc_w | 2 | 1 | 0 | A/clean | F/clean | A/clean | A/clean | cluster row: cluster scope ok |
| cld/relaxed | 2 | 1 | 0 | A/clean | A/clean | A/clean | A/clean | cluster row: cluster scope ok |
| cld/spin_i | 2 | 1 | 0 | A/clean | A/clean | A/clean | A/clean | cluster row: cluster scope ok |
| mpa_ca/acqrel_pre | 1 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced | 2 tagged cpasync-unobserved note(s) |
| mpa_ca/acqrel_w | 1 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca/ca_none | 1 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca/delay_w | 1 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca/none | 1 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca/nowait | 0 | 1 | 1 | A/race | A/race | A/race | A/race | 2 tagged cpasync-unobserved note(s) |
| mpa_ca/nowait_acqrel | 0 | 1 | 1 | A/race | A/race | A/race | A/race | 2 tagged cpasync-unobserved note(s) |
| mpa_ca/nowait_delay | 0 | 1 | 1 | A/race | A/race | A/race | A/race | 2 tagged cpasync-unobserved note(s) |
| mpa_ca/nowait_pf | 0 | 1 | 1 | A/race | A/race | A/race | A/race | 2 tagged cpasync-unobserved note(s) |
| mpa_ca/pf_i | 1 | 1 | 0 | F/clean | A/unfenced | F/clean | A/unfenced |  |
| mpa_ca/pf_pre | 1 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca/pf_w | 1 | 1 | 1 | F/clean | F/clean | A/unfenced | A/unfenced |  |
| mpa_ca/ref_st | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca/spin_i | 1 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca_mbar/mbar_cut | 1 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca_mbar/mbar_cut_pf_i | 1 | 1 | 0 | F/clean | A/unfenced | F/clean | A/unfenced |  |
| mpa_ca_mbar/mbar_ref_st | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca_mbar/spin_i | 1 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca_self/self | 1 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca_self/self_pf | 1 | 1 | 0 | F/clean | F/clean | F/clean | F/clean |  |
| mpa_ca_self/spin_i | 1 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca_wg1/delay_w | 1 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca_wg1/wg1 | 1 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca_wg1/wg1_pf_w | 1 | 1 | 1 | F/clean | F/clean | A/unfenced | A/unfenced |  |
| mpa_t/acqrel_i | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_t/delay_w | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_t/none | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_t/pf_i | 2 | 1 | 0 | F/clean | A/unfenced | F/clean | A/unfenced |  |
| mpa_t/pf_w | 2 | 1 | 1 | F/clean | F/clean | A/unfenced | A/unfenced |  |
| mpa_t/spin_i | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_t/spin_w | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| wga/acqrel_i | 2 | 2 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| wga/none | 2 | 2 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| wga/nosync | 2 | 2 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| wga/pf_i | 2 | 2 | 0 | F/clean | A/unfenced | F/clean | A/unfenced |  |
| wga/pf_w | 2 | 2 | 0 | F/clean | F/clean | A/unfenced | A/unfenced |  |
| wga/pf_wi | 2 | 2 | 0 | F/clean | F/clean | F/clean | F/clean |  |
| wga/self | 2 | 2 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| wga/spin_i | 2 | 2 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |

## p7, sm_100a (39 compared rows)

| reading vs column | agree | model A, chk A | model A, chk F | model F, chk A | model F, chk F |
|---|---|---|---|---|---|
| relaxed vs MC-blk (MC) | 39/39 | 29 | 0 | 0 | 10 |
| strict vs MT | 39/39 | 33 | 0 | 0 | 6 |
| issuer vs MI | 39/39 | 33 | 0 | 0 | 6 |
| defensive vs MT∨MI | 39/39 | 37 | 0 | 0 | 2 |

- relaxed: 29/29 on distinct event sequences; forbidden rows 10/10; unsound cells (model A, checker clean) 0; always-`unfenced` baseline 29/39.
- strict: 29/29 on distinct event sequences; forbidden rows 6/6; unsound cells (model A, checker clean) 0; always-`unfenced` baseline 33/39.
- issuer: 29/29 on distinct event sequences; forbidden rows 6/6; unsound cells (model A, checker clean) 0; always-`unfenced` baseline 33/39.
- defensive: 29/29 on distinct event sequences; forbidden rows 2/2; unsound cells (model A, checker clean) 0; always-`unfenced` baseline 37/39.

- Rows sharing an identical PTX text (modulo names, `.loc`) with another row of the same family: 0 beyond the first of 0 group(s).
- Rows sharing an identical event sequence (delay/spin loops vanish) with another row of the same family: 10 beyond the first of 7 group(s): mpa_ca/delay_w, mpa_ca/none, mpa_ca/spin_i; mpa_ca/nowait, mpa_ca/nowait_delay; mpa_ca_mbar/mbar_cut, mpa_ca_mbar/spin_i; mpa_ca_self/self, mpa_ca_self/spin_i; mpa_ca_wg1/delay_w, mpa_ca_wg1/wg1; mpa_t/delay_w, mpa_t/none, mpa_t/spin_i, mpa_t/spin_w; tca/none, tca/spin_i
- Relaxed compared with MC (the row has no MC-blk column): mpa_t/acqrel_i, mpa_t/delay_w, mpa_t/none, mpa_t/pf_i, mpa_t/pf_w, mpa_t/spin_i, mpa_t/spin_w, tca/acqrel_i, tca/none, tca/nosync, tca/pf_i, tca/pf_w, tca/pf_wi, tca/self, tca/spin_i.

| row | src | snk | noise | relaxed | strict | issuer | defensive | note |
|---|---|---|---|---|---|---|---|---|
| cld/cta_w | 2 | 1 | 0 | A/clean | A/clean | A/clean | A/clean | cluster row: cluster scope ok |
| cld/nobar | 2 | 1 | 0 | A/clean | A/clean | A/clean | A/clean | cluster row: cluster scope ok |
| cld/none | 2 | 1 | 0 | A/clean | A/clean | A/clean | A/clean | cluster row: cluster scope ok |
| cld/pf_i | 2 | 1 | 0 | F/clean | A/clean | F/clean | A/clean | cluster row: cluster scope ok |
| cld/pfc_w | 2 | 1 | 0 | A/clean | F/clean | A/clean | A/clean | cluster row: cluster scope ok |
| cld/relaxed | 2 | 1 | 0 | A/clean | A/clean | A/clean | A/clean | cluster row: cluster scope ok |
| cld/spin_i | 2 | 1 | 0 | A/clean | A/clean | A/clean | A/clean | cluster row: cluster scope ok |
| mpa_ca/acqrel_pre | 1 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced | 2 tagged cpasync-unobserved note(s) |
| mpa_ca/acqrel_w | 1 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca/ca_none | 1 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca/delay_w | 1 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca/none | 1 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca/nowait | 0 | 1 | 1 | A/race | A/race | A/race | A/race | 2 tagged cpasync-unobserved note(s) |
| mpa_ca/nowait_acqrel | 0 | 1 | 1 | A/race | A/race | A/race | A/race | 2 tagged cpasync-unobserved note(s) |
| mpa_ca/nowait_delay | 0 | 1 | 1 | A/race | A/race | A/race | A/race | 2 tagged cpasync-unobserved note(s) |
| mpa_ca/nowait_pf | 0 | 1 | 1 | A/race | A/race | A/race | A/race | 2 tagged cpasync-unobserved note(s) |
| mpa_ca/pf_i | 1 | 1 | 0 | F/clean | A/unfenced | F/clean | A/unfenced |  |
| mpa_ca/pf_pre | 1 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca/pf_w | 1 | 1 | 1 | F/clean | F/clean | A/unfenced | A/unfenced |  |
| mpa_ca/ref_st | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca/spin_i | 1 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca_mbar/mbar_cut | 1 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca_mbar/mbar_cut_pf_i | 1 | 1 | 0 | F/clean | A/unfenced | F/clean | A/unfenced |  |
| mpa_ca_mbar/mbar_ref_st | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca_mbar/spin_i | 1 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca_self/self | 1 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca_self/self_pf | 1 | 1 | 0 | F/clean | F/clean | F/clean | F/clean |  |
| mpa_ca_self/spin_i | 1 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca_wg1/delay_w | 1 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca_wg1/wg1 | 1 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_ca_wg1/wg1_pf_w | 1 | 1 | 1 | F/clean | F/clean | A/unfenced | A/unfenced |  |
| mpa_t/acqrel_i | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_t/delay_w | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_t/none | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_t/pf_i | 2 | 1 | 0 | F/clean | A/unfenced | F/clean | A/unfenced |  |
| mpa_t/pf_w | 2 | 1 | 1 | F/clean | F/clean | A/unfenced | A/unfenced |  |
| mpa_t/spin_i | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| mpa_t/spin_w | 2 | 1 | 1 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| tca/acqrel_i | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| tca/none | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| tca/nosync | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| tca/pf_i | 2 | 1 | 0 | F/clean | A/unfenced | F/clean | A/unfenced |  |
| tca/pf_w | 2 | 1 | 0 | F/clean | F/clean | A/unfenced | A/unfenced |  |
| tca/pf_wi | 2 | 1 | 0 | F/clean | F/clean | F/clean | F/clean |  |
| tca/self | 2 | 1 | 13 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |
| tca/spin_i | 2 | 1 | 0 | A/unfenced | A/unfenced | A/unfenced | A/unfenced |  |

## Allowlisted misses

- `predictions` `war/uni` × relaxed: one-way ::read release/acquire pair not credited in v1; conservative
- `predictions` `war/uni` × strict: one-way ::read release/acquire pair not credited in v1; conservative
- `predictions` `war/uni` × issuer: one-way ::read release/acquire pair not credited in v1; conservative
- `predictions` `war/uni` × defensive: one-way ::read release/acquire pair not credited in v1; conservative
- `predictions` `mpa_relay/pf_l` × relaxed: every-path vs some-path: the writer -> bar 2 -> issuer route bypasses the relay's fence; alt-route-fenced

## Fenced on some route (`alt-route-fenced`, D6: a hint, never a pass)

Relaxed rows whose every CTA-scope finding has a covering fence on some route:

- `predictions` `mpa_relay/pf_l` sm_100a
- `predictions` `mpa_relay/pf_l` sm_90a

## Skipped rows (not G->A)

predictions:mpc/v_bar (A->G), predictions:mpc/all_wait (A->G), predictions:mpc/no_wait (A->G), predictions:srcr/a (A->G), predictions:srcr/b (A->G), predictions:srcr/d (A->G), predictions:srcr/e (A->G), p7:mpa_ca/gen_rd (G->G), p7:mpa_ca_wg1/wg1_gen_rd (G->G), p7:mpa_ca_self/self_gen_rd (G->G), p7:mpa_ca_mbar/mbar_gen_rd (G->G)

Cells: model/checker verdict. `src`/`snk`: tagged sources and sinks; `noise`: unfenced pairs (graph.unfenced_pairs) whose source or sink is untagged. Cluster rows (cld) are not compared: their cells are informational, and the gate checks that no relaxed finding has CTA scope.
