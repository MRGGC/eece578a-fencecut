## Inherited and new outputs (step 1: dedupe)

Each fencecut output function against every row of its family in the input build: by PTX statements (labels renumbered; comments, `.loc` and `.reg` dropped) and by SASS (`cuobjdump -sass`, text and control bits, the function's own name masked). SASS identity is decisive. *changed*: the output differs from its input function. *inherited*: its SASS equals a CPSC 521 hand row (`fenced`).

| arch | op | mode | outputs | changed | = hand (PTX) | = hand (SASS) | both | SASS only | PTX only | new |
|---|---|---|---|---|---|---|---|---|---|---|
| sm_100a | repair | relaxed | 19 | 18 | 10 | 11 | 10 | 1 | 0 | 7 |
| sm_100a | repair | strict | 19 | 18 | 7 | 9 | 7 | 2 | 0 | 9 |
| sm_100a | repair | defensive | 19 | 19 | 1 | 1 | 1 | 0 | 0 | 18 |
| sm_100a | repair | strict-unweighted | 19 | 18 | 7 | 9 | 7 | 2 | 0 | 9 |
| sm_100a | optimize | relaxed | 44 | 24 | 6 | 7 | 6 | 1 | 0 | 17 |
| sm_100a | optimize | strict | 44 | 31 | 3 | 3 | 3 | 0 | 0 | 28 |
| sm_100a | optimize | defensive | 44 | 43 | 0 | 0 | 0 | 0 | 0 | 43 |
| sm_100a | optimize | strict-unweighted | 44 | 31 | 3 | 3 | 3 | 0 | 0 | 28 |
| sm_90a | repair | relaxed | 19 | 18 | 11 | 12 | 11 | 1 | 0 | 6 |
| sm_90a | repair | strict | 19 | 18 | 8 | 10 | 8 | 2 | 0 | 8 |
| sm_90a | repair | defensive | 19 | 19 | 1 | 1 | 1 | 0 | 0 | 18 |
| sm_90a | repair | strict-unweighted | 19 | 18 | 8 | 10 | 8 | 2 | 0 | 8 |
| sm_90a | optimize | relaxed | 44 | 24 | 6 | 7 | 6 | 1 | 0 | 17 |
| sm_90a | optimize | strict | 44 | 31 | 3 | 3 | 3 | 0 | 0 | 28 |
| sm_90a | optimize | defensive | 44 | 43 | 0 | 0 | 0 | 0 | 0 | 43 |
| sm_90a | optimize | strict-unweighted | 44 | 31 | 3 | 3 | 3 | 0 | 0 | 28 |

Changed outputs of the families that run (one line per output):

| arch | family | row | op | mode | kind | = hand (SASS) | = hand (PTX) | FENCE.VIEW.ASYNC.S | evidence |
|---|---|---|---|---|---|---|---|---|---|
| sm_90a | corw | none | repair | relaxed | new | — | — | 3 | — |
| sm_90a | corw | none | repair | strict | inherited | pf_cta | — | 3 | tma-litmus results/2026-11-27-p4-confirm-report.md (P4 confirm B2) |
| sm_90a | corw | pf_cta | optimize | defensive | new | — | — | 4 | — |
| sm_90a | corw | none | repair | defensive | new | — | — | 4 | — |
| sm_90a | corw | none | repair | strict-unweighted | inherited | pf_cta | — | 3 | tma-litmus results/2026-11-27-p4-confirm-report.md (P4 confirm B2) |
| sm_90a | cowr | none | repair | relaxed | inherited | pf_cta | pf_cta | 3 | tma-litmus results/2026-11-27-p4-confirm-report.md (P4 confirm A) |
| sm_90a | cowr | none | repair | strict | inherited | pf_cta | pf_cta | 3 | tma-litmus results/2026-11-27-p4-confirm-report.md (P4 confirm A) |
| sm_90a | cowr | pf_cta | optimize | defensive | new | — | — | 4 | — |
| sm_90a | cowr | pf_all | optimize | defensive | new | — | — | 4 | — |
| sm_90a | cowr | none | repair | defensive | new | — | — | 4 | — |
| sm_90a | cowr | none | repair | strict-unweighted | inherited | pf_cta | pf_cta | 3 | tma-litmus results/2026-11-27-p4-confirm-report.md (P4 confirm A) |
| sm_90a | mpa | pf_w | optimize | relaxed | inherited | pf_i | pf_i | 3 | tma-litmus results/2026-11-27-p4-confirm-report.md (P4 confirm C1/C2, E2 L/S; P5 results/2026-11-27-p5-analysis.md) |
| sm_90a | mpa | pf_wi | optimize | relaxed | inherited | pf_i | pf_i | 3 | tma-litmus results/2026-11-27-p4-confirm-report.md (P4 confirm C1/C2, E2 L/S; P5 results/2026-11-27-p5-analysis.md) |
| sm_90a | mpa_relay | pf_l | optimize | relaxed | inherited | pf_i | pf_i | 3 | tma-litmus results/2026-11-27-p4-confirm-report.md (P4 confirm D) |
| sm_90a | mpa | none | repair | relaxed | inherited | pf_i | pf_i | 3 | tma-litmus results/2026-11-27-p4-confirm-report.md (P4 confirm C1/C2, E2 L/S; P5 results/2026-11-27-p5-analysis.md) |
| sm_90a | mpa_relay | none | repair | relaxed | inherited | pf_i | pf_i | 3 | tma-litmus results/2026-11-27-p4-confirm-report.md (P4 confirm D) |
| sm_90a | mpa | pf_w | optimize | strict | new | — | — | 4 | — |
| sm_90a | mpa | pf_i | optimize | strict | new | — | — | 4 | — |
| sm_90a | mpa | pf_wi | optimize | strict | new | — | — | 4 | — |
| sm_90a | mpa_relay | pf_l | optimize | strict | inherited | pf_w | pf_w | 3 | tma-litmus results/2026-11-27-p4-confirm-report.md (P4 confirm D) |
| sm_90a | mpa_relay | pf_i | optimize | strict | new | — | — | 4 | — |
| sm_90a | mpa | none | repair | strict | new | — | — | 4 | — |
| sm_90a | mpa_relay | none | repair | strict | inherited | pf_w | pf_w | 3 | tma-litmus results/2026-11-27-p4-confirm-report.md (P4 confirm D) |
| sm_90a | mpa | pf_w | optimize | defensive | new | — | — | 6 | — |
| sm_90a | mpa | pf_i | optimize | defensive | new | — | — | 6 | — |
| sm_90a | mpa | pf_wi | optimize | defensive | new | — | — | 6 | — |
| sm_90a | mpa_relay | pf_l | optimize | defensive | new | — | — | 5 | — |
| sm_90a | mpa_relay | pf_w | optimize | defensive | new | — | — | 5 | — |
| sm_90a | mpa_relay | pf_i | optimize | defensive | new | — | — | 5 | — |
| sm_90a | mpa | none | repair | defensive | new | — | — | 6 | — |
| sm_90a | mpa_relay | none | repair | defensive | new | — | — | 5 | — |
| sm_90a | mpa | pf_w | optimize | strict-unweighted | new | — | — | 4 | — |
| sm_90a | mpa | pf_i | optimize | strict-unweighted | new | — | — | 4 | — |
| sm_90a | mpa | pf_wi | optimize | strict-unweighted | new | — | — | 4 | — |
| sm_90a | mpa_relay | pf_l | optimize | strict-unweighted | inherited | pf_w | pf_w | 3 | tma-litmus results/2026-11-27-p4-confirm-report.md (P4 confirm D) |
| sm_90a | mpa_relay | pf_i | optimize | strict-unweighted | new | — | — | 4 | — |
| sm_90a | mpa | none | repair | strict-unweighted | new | — | — | 4 | — |
| sm_90a | mpa_relay | none | repair | strict-unweighted | inherited | pf_w | pf_w | 3 | tma-litmus results/2026-11-27-p4-confirm-report.md (P4 confirm D) |
| sm_90a | mpa_t | pf_w | optimize | relaxed | inherited | pf_i | — | 3 | tma-litmus results/2026-11-30-p7-mpa-t-wga.md (P7 probe v2, calibration) |
| sm_90a | mpa_t | none | repair | relaxed | inherited | pf_i | — | 3 | tma-litmus results/2026-11-30-p7-mpa-t-wga.md (P7 probe v2, calibration) |
| sm_90a | mpa_t | pf_w | optimize | strict | new | — | — | 4 | — |
| sm_90a | mpa_t | pf_i | optimize | strict | new | — | — | 4 | — |
| sm_90a | mpa_t | none | repair | strict | new | — | — | 4 | — |
| sm_90a | mpa_t | pf_w | optimize | defensive | new | — | — | 6 | — |
| sm_90a | mpa_t | pf_i | optimize | defensive | new | — | — | 6 | — |
| sm_90a | mpa_t | none | repair | defensive | new | — | — | 6 | — |
| sm_90a | mpa_t | pf_w | optimize | strict-unweighted | new | — | — | 4 | — |
| sm_90a | mpa_t | pf_i | optimize | strict-unweighted | new | — | — | 4 | — |
| sm_90a | mpa_t | none | repair | strict-unweighted | new | — | — | 4 | — |
| sm_90a | mpx | none | repair | relaxed | inherited | pf_i | pf_i | 3 | tma-litmus results/2026-11-27-p4-mpx-probe.md (P4 E3 probe, calibration) |
| sm_90a | mpx | pf_l | optimize | strict | inherited | pf_w | pf_w | 3 | tma-litmus results/2026-11-27-p4-mpx-probe.md (P4 E3 probe, calibration) |
| sm_90a | mpx | pf_i | optimize | strict | new | — | — | 4 | — |
| sm_90a | mpx | none | repair | strict | inherited | pf_w | pf_w | 3 | tma-litmus results/2026-11-27-p4-mpx-probe.md (P4 E3 probe, calibration) |
| sm_90a | mpx | pf_l | optimize | defensive | new | — | — | 5 | — |
| sm_90a | mpx | pf_w | optimize | defensive | new | — | — | 5 | — |
| sm_90a | mpx | pf_i | optimize | defensive | new | — | — | 5 | — |
| sm_90a | mpx | none | repair | defensive | new | — | — | 5 | — |
| sm_90a | mpx | pf_l | optimize | strict-unweighted | inherited | pf_w | pf_w | 3 | tma-litmus results/2026-11-27-p4-mpx-probe.md (P4 E3 probe, calibration) |
| sm_90a | mpx | pf_i | optimize | strict-unweighted | new | — | — | 4 | — |
| sm_90a | mpx | none | repair | strict-unweighted | inherited | pf_w | pf_w | 3 | tma-litmus results/2026-11-27-p4-mpx-probe.md (P4 E3 probe, calibration) |
| sm_90a | war | pf_r | optimize | relaxed | new | — | — | 6 | — |
| sm_90a | war | pf_p | optimize | relaxed | new | — | — | 6 | — |
| sm_90a | war | pf_rp | optimize | relaxed | new | — | — | 6 | — |
| sm_90a | war | uni | optimize | relaxed | new | — | — | 6 | — |
| sm_90a | war | none | repair | relaxed | new | — | — | 6 | — |
| sm_90a | war | pf_r | optimize | strict | new | — | — | 7 | — |
| sm_90a | war | pf_p | optimize | strict | new | — | — | 7 | — |
| sm_90a | war | pf_rp | optimize | strict | new | — | — | 7 | — |
| sm_90a | war | uni | optimize | strict | new | — | — | 7 | — |
| sm_90a | war | none | repair | strict | new | — | — | 7 | — |
| sm_90a | war | pf_r | optimize | defensive | new | — | — | 8 | — |
| sm_90a | war | pf_p | optimize | defensive | new | — | — | 8 | — |
| sm_90a | war | pf_rp | optimize | defensive | new | — | — | 8 | — |
| sm_90a | war | uni | optimize | defensive | new | — | — | 8 | — |
| sm_90a | war | none | repair | defensive | new | — | — | 8 | — |
| sm_90a | war | pf_r | optimize | strict-unweighted | new | — | — | 7 | — |
| sm_90a | war | pf_p | optimize | strict-unweighted | new | — | — | 7 | — |
| sm_90a | war | pf_rp | optimize | strict-unweighted | new | — | — | 7 | — |
| sm_90a | war | uni | optimize | strict-unweighted | new | — | — | 7 | — |
| sm_90a | war | none | repair | strict-unweighted | new | — | — | 7 | — |
| sm_90a | wga | pf_w | optimize | relaxed | new | — | — | 3 | — |
| sm_90a | wga | pf_i | optimize | relaxed | new | — | — | 3 | — |
| sm_90a | wga | pf_wi | optimize | relaxed | new | — | — | 3 | — |
| sm_90a | wga | none | repair | relaxed | inherited | pf_i | pf_i | 4 | tma-litmus results/2026-11-30-p7-mpa-t-wga.md (P7 probe v2, calibration) |
| sm_90a | wga | pf_w | optimize | strict | new | — | — | 3 | — |
| sm_90a | wga | pf_i | optimize | strict | new | — | — | 3 | — |
| sm_90a | wga | pf_wi | optimize | strict | new | — | — | 3 | — |
| sm_90a | wga | none | repair | strict | inherited | pf_w | pf_w | 4 | tma-litmus results/2026-11-30-p7-mpa-t-wga.md (P7 probe v2, calibration) |
| sm_90a | wga | pf_w | optimize | defensive | new | — | — | 5 | — |
| sm_90a | wga | pf_i | optimize | defensive | new | — | — | 5 | — |
| sm_90a | wga | pf_wi | optimize | defensive | new | — | — | 5 | — |
| sm_90a | wga | none | repair | defensive | new | — | — | 6 | — |
| sm_90a | wga | pf_w | optimize | strict-unweighted | new | — | — | 3 | — |
| sm_90a | wga | pf_i | optimize | strict-unweighted | new | — | — | 3 | — |
| sm_90a | wga | pf_wi | optimize | strict-unweighted | new | — | — | 3 | — |
| sm_90a | wga | none | repair | strict-unweighted | inherited | pf_w | pf_w | 4 | tma-litmus results/2026-11-30-p7-mpa-t-wga.md (P7 probe v2, calibration) |
| sm_100a | mpa | pf_w | optimize | relaxed | inherited | pf_i | pf_i | 3 | tma-litmus results/2026-11-27-p4-confirm-report.md (P4 confirm C1/C2, E2 L/S; P5 results/2026-11-27-p5-analysis.md) |
| sm_100a | mpa | pf_wi | optimize | relaxed | inherited | pf_i | pf_i | 3 | tma-litmus results/2026-11-27-p4-confirm-report.md (P4 confirm C1/C2, E2 L/S; P5 results/2026-11-27-p5-analysis.md) |
| sm_100a | mpa | none | repair | relaxed | inherited | pf_i | pf_i | 3 | tma-litmus results/2026-11-27-p4-confirm-report.md (P4 confirm C1/C2, E2 L/S; P5 results/2026-11-27-p5-analysis.md) |
| sm_100a | mpa | pf_w | optimize | strict | new | — | — | 4 | — |
| sm_100a | mpa | pf_i | optimize | strict | new | — | — | 4 | — |
| sm_100a | mpa | pf_wi | optimize | strict | new | — | — | 4 | — |
| sm_100a | mpa | none | repair | strict | new | — | — | 4 | — |
| sm_100a | mpa | pf_w | optimize | defensive | new | — | — | 6 | — |
| sm_100a | mpa | pf_i | optimize | defensive | new | — | — | 6 | — |
| sm_100a | mpa | pf_wi | optimize | defensive | new | — | — | 6 | — |
| sm_100a | mpa | none | repair | defensive | new | — | — | 6 | — |
| sm_100a | mpa | pf_w | optimize | strict-unweighted | new | — | — | 4 | — |
| sm_100a | mpa | pf_i | optimize | strict-unweighted | new | — | — | 4 | — |
| sm_100a | mpa | pf_wi | optimize | strict-unweighted | new | — | — | 4 | — |
| sm_100a | mpa | none | repair | strict-unweighted | new | — | — | 4 | — |
| sm_100a | tca | pf_w | optimize | relaxed | new | — | — | 3 | — |
| sm_100a | tca | pf_i | optimize | relaxed | new | — | — | 3 | — |
| sm_100a | tca | pf_wi | optimize | relaxed | new | — | — | 3 | — |
| sm_100a | tca | none | repair | relaxed | new | — | — | 4 | — |
| sm_100a | tca | pf_w | optimize | strict | new | — | — | 4 | — |
| sm_100a | tca | pf_i | optimize | strict | new | — | — | 4 | — |
| sm_100a | tca | pf_wi | optimize | strict | new | — | — | 4 | — |
| sm_100a | tca | none | repair | strict | new | — | — | 5 | — |
| sm_100a | tca | pf_w | optimize | defensive | new | — | — | 6 | — |
| sm_100a | tca | pf_i | optimize | defensive | new | — | — | 6 | — |
| sm_100a | tca | pf_wi | optimize | defensive | new | — | — | 6 | — |
| sm_100a | tca | none | repair | defensive | new | — | — | 7 | — |
| sm_100a | tca | pf_w | optimize | strict-unweighted | new | — | — | 4 | — |
| sm_100a | tca | pf_i | optimize | strict-unweighted | new | — | — | 4 | — |
| sm_100a | tca | pf_wi | optimize | strict-unweighted | new | — | — | 4 | — |
| sm_100a | tca | none | repair | strict-unweighted | new | — | — | 5 | — |
