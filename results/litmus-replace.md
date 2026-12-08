# Litmus re-placement (the static half of the hardware litmus study)

Generated 2026-12-05 17:42:15 by `scripts/litmus_replace.py` (479.6 s). Archs: sm_90a, sm_100a. Modes: relaxed, strict, defensive, strict-unweighted. No GPU was used.

## How to read this

- A **test** is a tma-litmus family. Its `baseline` row is the unfenced variant. Its `fenced` rows with a shared-memory proxy fence are the **hand placements** (`build/registry.json`).
- The reading a hand placement is **meant for** comes from the model columns (`docs/predictions.json`, then `tests/data/p7_predictions.json`): relaxed if MC-blk (else MC) is F, strict if MT is F, defensive if MT and MI are both F. `strict-unweighted` (strict commodities, every static cost 1) is matched against the hand rows meant for strict.
- **optimize** re-places the hand variants. **repair** fixes the baseline. One output module per (file, arch, mode, operation): optimize leaves the baselines untouched and repair leaves the hand rows untouched, so each cubin keeps its own controls.
- **clean** = statement diff ok, checker rerun ok (the mode's reading has no open CTA-scope finding except residue and Strict's unfixable rows, and relaxed has none), async→generic after ⊆ before (optimize), and ptxas ok.
- **Costs** are static units (10^loop-depth × warps; a ranking proxy, not cycles). The litmus kernels have no `.reqntid`, so a guard that covers the whole CTA counts 32 warps. No `ntid` is passed: the runner's block size is not fixed per family (`runner/layouts/*.block` depends on the config's `writer_warps` and `stress_warps`).
- Unqualified hand fences are kept whole (`keep_unqualified=True`) in every output here; the F4 split is shown in its own section.
- **pair** = the same operation on the graph restricted to the litmus test pair (the oracle's tagged sources and sinks). The hand fences only target that pair, so the classification uses pair costs: fencecut's cut against the hand fences on the test routes. **whole** = what fencecut ships for the whole entry; the hand variants may leave untagged routes open there.
- Classes: *same placement* (fencecut keeps the hand fences, adds none); *equivalent* (other site, same cost); *cheaper*; *more expensive*; *not comparable* (cluster or global test, one-way or `.shared::cluster` hand fences); *hand not meant for this reading* (an optimize row whose hand fence targets another reading: fencecut adds what is missing).

## Headline

- sm_100a: tests × modes clean: 76/76 (252 rows, 252 clean)
- sm_100a: optimize rows where the safety loop kept a fence (whole entry): 7: mpa_ca/pf_pre relaxed, mpa_relay/pf_i strict, mpa_relay/pf_i strict-unweighted, mpa_relay_lat/pf_i strict, mpa_relay_lat/pf_i strict-unweighted, mpx/pf_i strict, mpx/pf_i strict-unweighted
- sm_100a: rows whose test pair is clean after: 252/252
- sm_100a: optimize classes: cheaper 10, equivalent 2, hand not meant for this reading 57, not comparable 40, same placement 67
- sm_100a: repair classes: equivalent 15, no hand reference 11, not comparable 8, same placement 42
- sm_90a: tests × modes clean: 76/76 (252 rows, 252 clean)
- sm_90a: optimize rows where the safety loop kept a fence (whole entry): 7: mpa_ca/pf_pre relaxed, mpa_relay/pf_i strict, mpa_relay/pf_i strict-unweighted, mpa_relay_lat/pf_i strict, mpa_relay_lat/pf_i strict-unweighted, mpx/pf_i strict, mpx/pf_i strict-unweighted
- sm_90a: rows whose test pair is clean after: 252/252
- sm_90a: optimize classes: cheaper 9, equivalent 2, hand not meant for this reading 57, not comparable 40, same placement 68
- sm_90a: repair classes: equivalent 13, no hand reference 11, not comparable 8, same placement 44
- outputs: 176 modules, 146 changed (an unchanged one is the input build), ptxas ok 146/146, SASS position ok 146/146, statement diff ok 176/176

## Summary, sm_90a

Per test and mode. *opt* = optimize of the reference hand variant (the cheapest one meant for this reading); *rep* = repair of the baseline. Costs: pair (whole).

| test | mode | clean | pair clean | ref hand | opt class | rep class | hand | fencecut opt | fencecut rep |
|---|---|---|---|---|---|---|---|---|---|
| cld | relaxed | yes (4) | yes | — | not comparable | not comparable | — (—) | — (—) | 0 (0) |
| cld | strict | yes (4) | yes | — | not comparable | not comparable | — (—) | — (—) | 0 (0) |
| cld | defensive | yes (4) | yes | — | not comparable | not comparable | — (—) | — (—) | 0 (320) |
| cld | strict-unweighted | yes (4) | yes | — | not comparable | not comparable | — (—) | — (—) | 0 (0) |
| corw | relaxed | yes (2) | yes | pf_cta | same placement | equivalent | 10 (10) | 10 (10) | 10 (10) |
| corw | strict | yes (2) | yes | pf_cta | same placement | equivalent | 10 (10) | 10 (10) | 10 (10) |
| corw | defensive | yes (2) | yes | pf_cta | same placement | equivalent | 10 (10) | 10 (42) | 10 (42) |
| corw | strict-unweighted | yes (2) | yes | pf_cta | same placement | equivalent | 10 (10) | 10 (10) | 10 (10) |
| corw_lat | relaxed | yes (2) | yes | pf_cta | same placement | equivalent | 10 (10) | 10 (10) | 10 (10) |
| corw_lat | strict | yes (2) | yes | pf_cta | same placement | equivalent | 10 (10) | 10 (10) | 10 (10) |
| corw_lat | defensive | yes (2) | yes | pf_cta | same placement | equivalent | 10 (10) | 10 (42) | 10 (42) |
| corw_lat | strict-unweighted | yes (2) | yes | pf_cta | same placement | equivalent | 10 (10) | 10 (10) | 10 (10) |
| cowr | relaxed | yes (3) | yes | pf_cta | same placement | same placement | 10 (10) | 10 (10) | 10 (10) |
| cowr | strict | yes (3) | yes | pf_cta | same placement | same placement | 10 (10) | 10 (10) | 10 (10) |
| cowr | defensive | yes (3) | yes | pf_cta | same placement | same placement | 10 (10) | 10 (42) | 10 (42) |
| cowr | strict-unweighted | yes (3) | yes | pf_cta | same placement | same placement | 10 (10) | 10 (10) | 10 (10) |
| cowr_lat | relaxed | yes (2) | yes | pf_cta | same placement | same placement | 10 (10) | 10 (10) | 10 (10) |
| cowr_lat | strict | yes (2) | yes | pf_cta | same placement | same placement | 10 (10) | 10 (10) | 10 (10) |
| cowr_lat | defensive | yes (2) | yes | pf_cta | same placement | same placement | 10 (10) | 10 (42) | 10 (42) |
| cowr_lat | strict-unweighted | yes (2) | yes | pf_cta | same placement | same placement | 10 (10) | 10 (10) | 10 (10) |
| gla | relaxed | yes (5) | yes | — | not comparable | not comparable | — (—) | — (—) | 0 (96) |
| gla | strict | yes (5) | yes | — | not comparable | not comparable | — (—) | — (—) | 0 (96) |
| gla | defensive | yes (5) | yes | — | not comparable | not comparable | — (—) | — (—) | 320 (448) |
| gla | strict-unweighted | yes (5) | yes | — | not comparable | not comparable | — (—) | — (—) | 0 (384) |
| mpa | relaxed | yes (4) | yes | pf_i | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa | strict | yes (4) | yes | pf_w | same placement | same placement | 320 (321) | 320 (641) | 320 (640) |
| mpa | defensive | yes (4) | yes | pf_wi | same placement | same placement | 640 (641) | 640 (993) | 640 (992) |
| mpa | strict-unweighted | yes (4) | yes | pf_w | same placement | same placement | 320 (321) | 320 (641) | 320 (640) |
| mpa_ca | relaxed | yes (4) | yes | pf_i | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa_ca | strict | yes (4) | yes | pf_w | same placement | same placement | 320 (321) | 320 (641) | 320 (640) |
| mpa_ca | defensive | yes (4) | yes | — | — | no hand reference | — (—) | — (—) | 640 (992) |
| mpa_ca | strict-unweighted | yes (4) | yes | pf_w | same placement | same placement | 320 (321) | 320 (641) | 320 (640) |
| mpa_ca_mbar | relaxed | yes (2) | yes | mbar_cut_pf_i | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa_ca_mbar | strict | yes (2) | yes | — | — | no hand reference | — (—) | — (—) | 320 (320) |
| mpa_ca_mbar | defensive | yes (2) | yes | — | — | no hand reference | — (—) | — (—) | 320 (352) |
| mpa_ca_mbar | strict-unweighted | yes (2) | yes | — | — | no hand reference | — (—) | — (—) | 320 (320) |
| mpa_ca_self | relaxed | yes (2) | yes | self_pf | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa_ca_self | strict | yes (2) | yes | self_pf | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa_ca_self | defensive | yes (2) | yes | self_pf | same placement | same placement | 320 (321) | 320 (353) | 320 (352) |
| mpa_ca_self | strict-unweighted | yes (2) | yes | self_pf | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa_ca_wg1 | relaxed | yes (2) | yes | wg1_pf_w | same placement | equivalent | 320 (321) | 320 (321) | 320 (320) |
| mpa_ca_wg1 | strict | yes (2) | yes | wg1_pf_w | same placement | same placement | 320 (321) | 320 (641) | 320 (640) |
| mpa_ca_wg1 | defensive | yes (2) | yes | — | — | no hand reference | — (—) | — (—) | 640 (992) |
| mpa_ca_wg1 | strict-unweighted | yes (2) | yes | wg1_pf_w | same placement | same placement | 320 (321) | 320 (641) | 320 (640) |
| mpa_lat | relaxed | yes (3) | yes | pf_i | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa_lat | strict | yes (3) | yes | pf_w | same placement | same placement | 320 (321) | 320 (641) | 320 (640) |
| mpa_lat | defensive | yes (3) | yes | — | — | no hand reference | — (—) | — (—) | 640 (992) |
| mpa_lat | strict-unweighted | yes (3) | yes | pf_w | same placement | same placement | 320 (321) | 320 (641) | 320 (640) |
| mpa_relay | relaxed | yes (4) | yes | pf_i | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa_relay | strict | yes (4) | yes | pf_w | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa_relay | defensive | yes (4) | yes | — | — | no hand reference | — (—) | — (—) | 640 (672) |
| mpa_relay | strict-unweighted | yes (4) | yes | pf_w | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa_relay_lat | relaxed | yes (4) | yes | pf_i | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa_relay_lat | strict | yes (4) | yes | pf_w | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa_relay_lat | defensive | yes (4) | yes | — | — | no hand reference | — (—) | — (—) | 640 (672) |
| mpa_relay_lat | strict-unweighted | yes (4) | yes | pf_w | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa_t | relaxed | yes (3) | yes | pf_i | same placement | equivalent | 320 (321) | 320 (321) | 320 (320) |
| mpa_t | strict | yes (3) | yes | pf_w | same placement | same placement | 320 (321) | 320 (641) | 320 (640) |
| mpa_t | defensive | yes (3) | yes | — | — | no hand reference | — (—) | — (—) | 640 (992) |
| mpa_t | strict-unweighted | yes (3) | yes | pf_w | same placement | same placement | 320 (321) | 320 (641) | 320 (640) |
| mpx | relaxed | yes (4) | yes | pf_i | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpx | strict | yes (4) | yes | pf_w | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpx | defensive | yes (4) | yes | — | — | no hand reference | — (—) | — (—) | 640 (672) |
| mpx | strict-unweighted | yes (4) | yes | pf_w | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| war | relaxed | yes (5) | yes | pf_p | same placement | equivalent | 320 (321) | 320 (641) | 320 (640) |
| war | strict | yes (5) | yes | pf_r | same placement | same placement | 320 (321) | 320 (961) | 320 (960) |
| war | defensive | yes (5) | yes | pf_rp | same placement | equivalent | 640 (641) | 640 (993) | 640 (992) |
| war | strict-unweighted | yes (5) | yes | pf_r | same placement | same placement | 320 (321) | 320 (961) | 320 (960) |
| war_lat | relaxed | yes (4) | yes | pf_p | same placement | equivalent | 320 (321) | 320 (641) | 320 (640) |
| war_lat | strict | yes (4) | yes | pf_r | same placement | same placement | 320 (321) | 320 (961) | 320 (960) |
| war_lat | defensive | yes (4) | yes | — | — | no hand reference | — (—) | — (—) | 640 (992) |
| war_lat | strict-unweighted | yes (4) | yes | pf_r | same placement | same placement | 320 (321) | 320 (961) | 320 (960) |
| wga | relaxed | yes (4) | yes | pf_i | same placement | same placement | 320 (353) | 320 (321) | 320 (320) |
| wga | strict | yes (4) | yes | pf_w | same placement | same placement | 320 (353) | 320 (321) | 320 (320) |
| wga | defensive | yes (4) | yes | pf_wi | same placement | same placement | 640 (673) | 640 (673) | 640 (672) |
| wga | strict-unweighted | yes (4) | yes | pf_w | same placement | same placement | 320 (353) | 320 (321) | 320 (320) |

## Summary, sm_100a

Per test and mode. *opt* = optimize of the reference hand variant (the cheapest one meant for this reading); *rep* = repair of the baseline. Costs: pair (whole).

| test | mode | clean | pair clean | ref hand | opt class | rep class | hand | fencecut opt | fencecut rep |
|---|---|---|---|---|---|---|---|---|---|
| cld | relaxed | yes (4) | yes | — | not comparable | not comparable | — (—) | — (—) | 0 (0) |
| cld | strict | yes (4) | yes | — | not comparable | not comparable | — (—) | — (—) | 0 (0) |
| cld | defensive | yes (4) | yes | — | not comparable | not comparable | — (—) | — (—) | 0 (320) |
| cld | strict-unweighted | yes (4) | yes | — | not comparable | not comparable | — (—) | — (—) | 0 (0) |
| corw | relaxed | yes (2) | yes | pf_cta | same placement | equivalent | 10 (10) | 10 (10) | 10 (10) |
| corw | strict | yes (2) | yes | pf_cta | same placement | equivalent | 10 (10) | 10 (10) | 10 (10) |
| corw | defensive | yes (2) | yes | pf_cta | same placement | equivalent | 10 (10) | 10 (42) | 10 (42) |
| corw | strict-unweighted | yes (2) | yes | pf_cta | same placement | equivalent | 10 (10) | 10 (10) | 10 (10) |
| corw_lat | relaxed | yes (2) | yes | pf_cta | same placement | equivalent | 10 (10) | 10 (10) | 10 (10) |
| corw_lat | strict | yes (2) | yes | pf_cta | same placement | equivalent | 10 (10) | 10 (10) | 10 (10) |
| corw_lat | defensive | yes (2) | yes | pf_cta | same placement | equivalent | 10 (10) | 10 (42) | 10 (42) |
| corw_lat | strict-unweighted | yes (2) | yes | pf_cta | same placement | equivalent | 10 (10) | 10 (10) | 10 (10) |
| cowr | relaxed | yes (3) | yes | pf_cta | same placement | same placement | 10 (10) | 10 (10) | 10 (10) |
| cowr | strict | yes (3) | yes | pf_cta | same placement | same placement | 10 (10) | 10 (10) | 10 (10) |
| cowr | defensive | yes (3) | yes | pf_cta | same placement | same placement | 10 (10) | 10 (42) | 10 (42) |
| cowr | strict-unweighted | yes (3) | yes | pf_cta | same placement | same placement | 10 (10) | 10 (10) | 10 (10) |
| cowr_lat | relaxed | yes (2) | yes | pf_cta | same placement | same placement | 10 (10) | 10 (10) | 10 (10) |
| cowr_lat | strict | yes (2) | yes | pf_cta | same placement | same placement | 10 (10) | 10 (10) | 10 (10) |
| cowr_lat | defensive | yes (2) | yes | pf_cta | same placement | same placement | 10 (10) | 10 (42) | 10 (42) |
| cowr_lat | strict-unweighted | yes (2) | yes | pf_cta | same placement | same placement | 10 (10) | 10 (10) | 10 (10) |
| gla | relaxed | yes (5) | yes | — | not comparable | not comparable | — (—) | — (—) | 0 (96) |
| gla | strict | yes (5) | yes | — | not comparable | not comparable | — (—) | — (—) | 0 (96) |
| gla | defensive | yes (5) | yes | — | not comparable | not comparable | — (—) | — (—) | 320 (448) |
| gla | strict-unweighted | yes (5) | yes | — | not comparable | not comparable | — (—) | — (—) | 0 (384) |
| mpa | relaxed | yes (4) | yes | pf_i | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa | strict | yes (4) | yes | pf_w | same placement | same placement | 320 (321) | 320 (641) | 320 (640) |
| mpa | defensive | yes (4) | yes | pf_wi | same placement | same placement | 640 (641) | 640 (993) | 640 (992) |
| mpa | strict-unweighted | yes (4) | yes | pf_w | same placement | same placement | 320 (321) | 320 (641) | 320 (640) |
| mpa_ca | relaxed | yes (4) | yes | pf_i | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa_ca | strict | yes (4) | yes | pf_w | same placement | same placement | 320 (321) | 320 (641) | 320 (640) |
| mpa_ca | defensive | yes (4) | yes | — | — | no hand reference | — (—) | — (—) | 640 (992) |
| mpa_ca | strict-unweighted | yes (4) | yes | pf_w | same placement | same placement | 320 (321) | 320 (641) | 320 (640) |
| mpa_ca_mbar | relaxed | yes (2) | yes | mbar_cut_pf_i | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa_ca_mbar | strict | yes (2) | yes | — | — | no hand reference | — (—) | — (—) | 320 (320) |
| mpa_ca_mbar | defensive | yes (2) | yes | — | — | no hand reference | — (—) | — (—) | 320 (352) |
| mpa_ca_mbar | strict-unweighted | yes (2) | yes | — | — | no hand reference | — (—) | — (—) | 320 (320) |
| mpa_ca_self | relaxed | yes (2) | yes | self_pf | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa_ca_self | strict | yes (2) | yes | self_pf | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa_ca_self | defensive | yes (2) | yes | self_pf | same placement | same placement | 320 (321) | 320 (353) | 320 (352) |
| mpa_ca_self | strict-unweighted | yes (2) | yes | self_pf | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa_ca_wg1 | relaxed | yes (2) | yes | wg1_pf_w | same placement | equivalent | 320 (321) | 320 (321) | 320 (320) |
| mpa_ca_wg1 | strict | yes (2) | yes | wg1_pf_w | same placement | same placement | 320 (321) | 320 (641) | 320 (640) |
| mpa_ca_wg1 | defensive | yes (2) | yes | — | — | no hand reference | — (—) | — (—) | 640 (992) |
| mpa_ca_wg1 | strict-unweighted | yes (2) | yes | wg1_pf_w | same placement | same placement | 320 (321) | 320 (641) | 320 (640) |
| mpa_lat | relaxed | yes (3) | yes | pf_i | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa_lat | strict | yes (3) | yes | pf_w | same placement | same placement | 320 (321) | 320 (641) | 320 (640) |
| mpa_lat | defensive | yes (3) | yes | — | — | no hand reference | — (—) | — (—) | 640 (992) |
| mpa_lat | strict-unweighted | yes (3) | yes | pf_w | same placement | same placement | 320 (321) | 320 (641) | 320 (640) |
| mpa_relay | relaxed | yes (4) | yes | pf_i | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa_relay | strict | yes (4) | yes | pf_w | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa_relay | defensive | yes (4) | yes | — | — | no hand reference | — (—) | — (—) | 640 (672) |
| mpa_relay | strict-unweighted | yes (4) | yes | pf_w | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa_relay_lat | relaxed | yes (4) | yes | pf_i | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa_relay_lat | strict | yes (4) | yes | pf_w | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa_relay_lat | defensive | yes (4) | yes | — | — | no hand reference | — (—) | — (—) | 640 (672) |
| mpa_relay_lat | strict-unweighted | yes (4) | yes | pf_w | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpa_t | relaxed | yes (3) | yes | pf_i | same placement | equivalent | 320 (321) | 320 (321) | 320 (320) |
| mpa_t | strict | yes (3) | yes | pf_w | same placement | same placement | 320 (321) | 320 (641) | 320 (640) |
| mpa_t | defensive | yes (3) | yes | — | — | no hand reference | — (—) | — (—) | 640 (992) |
| mpa_t | strict-unweighted | yes (3) | yes | pf_w | same placement | same placement | 320 (321) | 320 (641) | 320 (640) |
| mpx | relaxed | yes (4) | yes | pf_i | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpx | strict | yes (4) | yes | pf_w | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| mpx | defensive | yes (4) | yes | — | — | no hand reference | — (—) | — (—) | 640 (672) |
| mpx | strict-unweighted | yes (4) | yes | pf_w | same placement | same placement | 320 (321) | 320 (321) | 320 (320) |
| tca | relaxed | yes (4) | yes | pf_i | same placement | equivalent | 10 (43) | 10 (11) | 10 (10) |
| tca | strict | yes (4) | yes | pf_w | same placement | same placement | 320 (353) | 320 (322) | 320 (321) |
| tca | defensive | yes (4) | yes | pf_wi | same placement | equivalent | 330 (363) | 330 (364) | 330 (363) |
| tca | strict-unweighted | yes (4) | yes | pf_w | same placement | same placement | 320 (353) | 320 (322) | 320 (321) |
| war | relaxed | yes (5) | yes | pf_p | same placement | equivalent | 320 (321) | 320 (641) | 320 (640) |
| war | strict | yes (5) | yes | pf_r | same placement | same placement | 320 (321) | 320 (961) | 320 (960) |
| war | defensive | yes (5) | yes | pf_rp | same placement | equivalent | 640 (641) | 640 (993) | 640 (992) |
| war | strict-unweighted | yes (5) | yes | pf_r | same placement | same placement | 320 (321) | 320 (961) | 320 (960) |
| war_lat | relaxed | yes (4) | yes | pf_p | same placement | equivalent | 320 (321) | 320 (641) | 320 (640) |
| war_lat | strict | yes (4) | yes | pf_r | same placement | same placement | 320 (321) | 320 (961) | 320 (960) |
| war_lat | defensive | yes (4) | yes | — | — | no hand reference | — (—) | — (—) | 640 (992) |
| war_lat | strict-unweighted | yes (4) | yes | pf_r | same placement | same placement | 320 (321) | 320 (961) | 320 (960) |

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


## Every row (sm_90a; families only built for another arch from that arch)

| test | row | op | mode | meant for | class | clean | pair cost / hand | whole cost / shipped | fencecut fences (pair) | hand fences |
|---|---|---|---|---|---|---|---|---|---|---|
| cld | pfc_w | optimize | relaxed | strict | not comparable | yes | 0 / 0 | 1 / 1 | — | L1260 `fence.proxy.async.shared::cluster` [slot:w]: pair pinned: .shared::cluster, whole pinned: .shared::cluster |
| cld | cta_w | optimize | relaxed | — | not comparable | yes | 0 / 0 | 1 / 1 | — | L1981 `fence.proxy.async.shared::cta` [slot:w]: pair pinned: no CTA-scope route, whole pinned: cluster-scope route |
| cld | pf_i | optimize | relaxed | relaxed | not comparable | yes | 0 / 0 | 0 / 1 | — | L2830 `fence.proxy.async.shared::cta` [slot:i]: pair pinned: no CTA-scope route, whole pinned: cluster-scope route |
| cld | none | repair | relaxed | — | not comparable | yes | 0 / — | 0 / 0 | — | — |
| cld | pfc_w | optimize | strict | strict | not comparable | yes | 0 / 0 | 1 / 1 | — | L1260 `fence.proxy.async.shared::cluster` [slot:w]: pair pinned: .shared::cluster, whole pinned: .shared::cluster |
| cld | cta_w | optimize | strict | — | not comparable | yes | 0 / 0 | 1 / 1 | — | L1981 `fence.proxy.async.shared::cta` [slot:w]: pair pinned: no CTA-scope route, whole pinned: cluster-scope route |
| cld | pf_i | optimize | strict | relaxed | not comparable | yes | 0 / 0 | 1 / 1 | — | L2830 `fence.proxy.async.shared::cta` [slot:i]: pair pinned: no CTA-scope route, whole pinned: cluster-scope route |
| cld | none | repair | strict | — | not comparable | yes | 0 / — | 0 / 0 | — | — |
| cld | pfc_w | optimize | defensive | strict | not comparable | yes | 0 / 0 | 321 / 1 | — | L1260 `fence.proxy.async.shared::cluster` [slot:w]: pair pinned: .shared::cluster, whole pinned: .shared::cluster |
| cld | cta_w | optimize | defensive | — | not comparable | yes | 0 / 0 | 321 / 1 | — | L1981 `fence.proxy.async.shared::cta` [slot:w]: pair pinned: no CTA-scope route, whole pinned: cluster-scope route |
| cld | pf_i | optimize | defensive | relaxed | not comparable | yes | 0 / 0 | 1 / 1 | — | L2830 `fence.proxy.async.shared::cta` [slot:i]: pair pinned: no CTA-scope route, whole pinned: cluster-scope route |
| cld | none | repair | defensive | — | not comparable | yes | 0 / — | 320 / 0 | — | — |
| cld | pfc_w | optimize | strict-unweighted | strict | not comparable | yes | 0 / 0 | 1 / 1 | — | L1260 `fence.proxy.async.shared::cluster` [slot:w]: pair pinned: .shared::cluster, whole pinned: .shared::cluster |
| cld | cta_w | optimize | strict-unweighted | — | not comparable | yes | 0 / 0 | 1 / 1 | — | L1981 `fence.proxy.async.shared::cta` [slot:w]: pair pinned: no CTA-scope route, whole pinned: cluster-scope route |
| cld | pf_i | optimize | strict-unweighted | relaxed | not comparable | yes | 0 / 0 | 1 / 1 | — | L2830 `fence.proxy.async.shared::cta` [slot:i]: pair pinned: no CTA-scope route, whole pinned: cluster-scope route |
| cld | none | repair | strict-unweighted | — | not comparable | yes | 0 / — | 0 / 0 | — | — |
| corw | pf_cta | optimize | relaxed | relaxed, strict, defensive | same placement | yes | 10 / 10 | 10 / 10 | kept L1157 `fence.proxy.async.shared::cta` [slot:w] | L1157 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| corw_lat | pf_cta | optimize | relaxed | relaxed, strict, defensive | same placement | yes | 10 / 10 | 10 / 10 | kept L7707 `fence.proxy.async.shared::cta` [slot:w] | L7707 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| corw | none | repair | relaxed | — | equivalent | yes | 10 / 10 | 10 / 0 | before L446 `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes` [issue] | — |
| corw_lat | none | repair | relaxed | — | equivalent | yes | 10 / 10 | 10 / 0 | before L6962 `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes` [issue] | — |
| corw | pf_cta | optimize | strict | relaxed, strict, defensive | same placement | yes | 10 / 10 | 10 / 10 | kept L1157 `fence.proxy.async.shared::cta` [slot:w] | L1157 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| corw_lat | pf_cta | optimize | strict | relaxed, strict, defensive | same placement | yes | 10 / 10 | 10 / 10 | kept L7707 `fence.proxy.async.shared::cta` [slot:w] | L7707 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| corw | none | repair | strict | — | equivalent | yes | 10 / 10 | 10 / 0 | before L441 `mbarrier.arrive.expect_tx.shared::cta.b64` [arrive] | — |
| corw_lat | none | repair | strict | — | equivalent | yes | 10 / 10 | 10 / 0 | before L6957 `mbarrier.arrive.expect_tx.shared::cta.b64` [arrive] | — |
| corw | pf_cta | optimize | defensive | relaxed, strict, defensive | same placement | yes | 10 / 10 | 42 / 10 | kept L1157 `fence.proxy.async.shared::cta` [slot:w] | L1157 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| corw_lat | pf_cta | optimize | defensive | relaxed, strict, defensive | same placement | yes | 10 / 10 | 42 / 10 | kept L7707 `fence.proxy.async.shared::cta` [slot:w] | L7707 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| corw | none | repair | defensive | — | equivalent | yes | 10 / 10 | 42 / 0 | before L441 `mbarrier.arrive.expect_tx.shared::cta.b64` [arrive] | — |
| corw_lat | none | repair | defensive | — | equivalent | yes | 10 / 10 | 42 / 0 | before L6957 `mbarrier.arrive.expect_tx.shared::cta.b64` [arrive] | — |
| corw | pf_cta | optimize | strict-unweighted | relaxed, strict, defensive | same placement | yes | 10 / 10 | 10 / 10 | kept L1157 `fence.proxy.async.shared::cta` [slot:w] | L1157 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| corw_lat | pf_cta | optimize | strict-unweighted | relaxed, strict, defensive | same placement | yes | 10 / 10 | 10 / 10 | kept L7707 `fence.proxy.async.shared::cta` [slot:w] | L7707 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| corw | none | repair | strict-unweighted | — | equivalent | yes | 10 / 10 | 10 / 0 | before L441 `mbarrier.arrive.expect_tx.shared::cta.b64` [arrive] | — |
| corw_lat | none | repair | strict-unweighted | — | equivalent | yes | 10 / 10 | 10 / 0 | before L6957 `mbarrier.arrive.expect_tx.shared::cta.b64` [arrive] | — |
| cowr | pf_cta | optimize | relaxed | relaxed, strict, defensive | same placement | yes | 10 / 10 | 10 / 10 | kept L1058 `fence.proxy.async.shared::cta` [slot:w] | L1058 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| cowr | pf_all | optimize | relaxed | relaxed, strict, defensive | not comparable | yes | 0 / 0 | 0 / 0 | — | L1693 `fence.proxy.async` [slot:w]: pair pinned: unqualified (kept whole), whole pinned: unqualified (kept whole) |
| cowr_lat | pf_cta | optimize | relaxed | relaxed, strict, defensive | same placement | yes | 10 / 10 | 10 / 10 | kept L10624 `fence.proxy.async.shared::cta` [slot:w] | L10624 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| cowr | none | repair | relaxed | — | same placement | yes | 10 / 10 | 10 / 0 | before L429 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| cowr_lat | none | repair | relaxed | — | same placement | yes | 10 / 10 | 10 / 0 | before L9977 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| cowr | pf_cta | optimize | strict | relaxed, strict, defensive | same placement | yes | 10 / 10 | 10 / 10 | kept L1058 `fence.proxy.async.shared::cta` [slot:w] | L1058 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| cowr | pf_all | optimize | strict | relaxed, strict, defensive | not comparable | yes | 0 / 0 | 0 / 0 | — | L1693 `fence.proxy.async` [slot:w]: pair pinned: unqualified (kept whole), whole pinned: unqualified (kept whole) |
| cowr_lat | pf_cta | optimize | strict | relaxed, strict, defensive | same placement | yes | 10 / 10 | 10 / 10 | kept L10624 `fence.proxy.async.shared::cta` [slot:w] | L10624 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| cowr | none | repair | strict | — | same placement | yes | 10 / 10 | 10 / 0 | before L429 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| cowr_lat | none | repair | strict | — | same placement | yes | 10 / 10 | 10 / 0 | before L9977 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| cowr | pf_cta | optimize | defensive | relaxed, strict, defensive | same placement | yes | 10 / 10 | 42 / 10 | kept L1058 `fence.proxy.async.shared::cta` [slot:w] | L1058 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| cowr | pf_all | optimize | defensive | relaxed, strict, defensive | not comparable | yes | 0 / 0 | 32 / 0 | — | L1693 `fence.proxy.async` [slot:w]: pair pinned: unqualified (kept whole), whole pinned: unqualified (kept whole) |
| cowr_lat | pf_cta | optimize | defensive | relaxed, strict, defensive | same placement | yes | 10 / 10 | 42 / 10 | kept L10624 `fence.proxy.async.shared::cta` [slot:w] | L10624 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| cowr | none | repair | defensive | — | same placement | yes | 10 / 10 | 42 / 0 | before L429 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| cowr_lat | none | repair | defensive | — | same placement | yes | 10 / 10 | 42 / 0 | before L9977 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| cowr | pf_cta | optimize | strict-unweighted | relaxed, strict, defensive | same placement | yes | 10 / 10 | 10 / 10 | kept L1058 `fence.proxy.async.shared::cta` [slot:w] | L1058 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| cowr | pf_all | optimize | strict-unweighted | relaxed, strict, defensive | not comparable | yes | 0 / 0 | 0 / 0 | — | L1693 `fence.proxy.async` [slot:w]: pair pinned: unqualified (kept whole), whole pinned: unqualified (kept whole) |
| cowr_lat | pf_cta | optimize | strict-unweighted | relaxed, strict, defensive | same placement | yes | 10 / 10 | 10 / 10 | kept L10624 `fence.proxy.async.shared::cta` [slot:w] | L10624 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| cowr | none | repair | strict-unweighted | — | same placement | yes | 10 / 10 | 10 / 0 | before L429 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| cowr_lat | none | repair | strict-unweighted | — | same placement | yes | 10 / 10 | 10 / 0 | before L9977 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| gla | glob_w | optimize | relaxed | — | not comparable | yes | 320 / 320 | 320 / 320 | kept L1836 `fence.proxy.async.shared::cta` [slot:t] | L1511 `fence.proxy.async.global` [slot:w]: pair pinned: .global, whole pinned: .global; L1836 `fence.proxy.async.shared::cta` [slot:t]: pair kept, whole moved |
| gla | glob_i | optimize | relaxed | — | not comparable | yes | 320 / 320 | 320 / 320 | kept L2942 `fence.proxy.async.shared::cta` [slot:t] | L2746 `fence.proxy.async.global` [slot:i]: pair pinned: .global, whole pinned: .global; L2942 `fence.proxy.async.shared::cta` [slot:t]: pair kept, whole moved |
| gla | cta_i | optimize | relaxed | — | not comparable | yes | 320 / 640 | 320 / 640 | kept L3852 `fence.proxy.async.shared::cta` [slot:i] | L3852 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept; L4048 `fence.proxy.async.shared::cta` [slot:t]: pair removed, whole removed |
| gla | cta_w | optimize | relaxed | — | not comparable | yes | 320 / 640 | 320 / 640 | kept L5154 `fence.proxy.async.shared::cta` [slot:t] | L4829 `fence.proxy.async.shared::cta` [slot:w]: pair removed, whole moved; L5154 `fence.proxy.async.shared::cta` [slot:t]: pair kept, whole moved |
| gla | none | repair | relaxed | — | not comparable | yes | 0 / — | 96 / 0 | — | L730 `fence.proxy.async.shared::cta` [slot:t] |
| gla | glob_w | optimize | strict | — | not comparable | yes | 320 / 320 | 416 / 320 | kept L1836 `fence.proxy.async.shared::cta` [slot:t] | L1511 `fence.proxy.async.global` [slot:w]: pair pinned: .global, whole pinned: .global; L1836 `fence.proxy.async.shared::cta` [slot:t]: pair kept, whole kept |
| gla | glob_i | optimize | strict | — | not comparable | yes | 320 / 320 | 416 / 320 | kept L2942 `fence.proxy.async.shared::cta` [slot:t] | L2746 `fence.proxy.async.global` [slot:i]: pair pinned: .global, whole pinned: .global; L2942 `fence.proxy.async.shared::cta` [slot:t]: pair kept, whole kept |
| gla | cta_i | optimize | strict | — | not comparable | yes | 320 / 640 | 416 / 640 | kept L4048 `fence.proxy.async.shared::cta` [slot:t] | L3852 `fence.proxy.async.shared::cta` [slot:i]: pair removed, whole moved; L4048 `fence.proxy.async.shared::cta` [slot:t]: pair kept, whole kept |
| gla | cta_w | optimize | strict | — | not comparable | yes | 320 / 640 | 416 / 640 | kept L5154 `fence.proxy.async.shared::cta` [slot:t] | L4829 `fence.proxy.async.shared::cta` [slot:w]: pair removed, whole moved; L5154 `fence.proxy.async.shared::cta` [slot:t]: pair kept, whole kept |
| gla | none | repair | strict | — | not comparable | yes | 0 / — | 96 / 0 | — | L730 `fence.proxy.async.shared::cta` [slot:t] |
| gla | glob_w | optimize | defensive | — | not comparable | yes | 640 / 320 | 768 / 320 | kept L1836 `fence.proxy.async.shared::cta` [slot:t]; before L1645 `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes` [issue] | L1511 `fence.proxy.async.global` [slot:w]: pair pinned: .global, whole pinned: .global; L1836 `fence.proxy.async.shared::cta` [slot:t]: pair kept, whole kept |
| gla | glob_i | optimize | defensive | — | not comparable | yes | 640 / 320 | 768 / 320 | kept L2942 `fence.proxy.async.shared::cta` [slot:t]; before L2751 `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes` [issue] | L2746 `fence.proxy.async.global` [slot:i]: pair pinned: .global, whole pinned: .global; L2942 `fence.proxy.async.shared::cta` [slot:t]: pair kept, whole kept |
| gla | cta_i | optimize | defensive | — | not comparable | yes | 640 / 640 | 768 / 640 | kept L3852 `fence.proxy.async.shared::cta` [slot:i]; L4048 `fence.proxy.async.shared::cta` [slot:t] | L3852 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept; L4048 `fence.proxy.async.shared::cta` [slot:t]: pair kept, whole kept |
| gla | cta_w | optimize | defensive | — | not comparable | yes | 640 / 640 | 768 / 640 | kept L5154 `fence.proxy.async.shared::cta` [slot:t]; before L4963 `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes` [issue] | L4829 `fence.proxy.async.shared::cta` [slot:w]: pair moved, whole moved; L5154 `fence.proxy.async.shared::cta` [slot:t]: pair kept, whole kept |
| gla | none | repair | defensive | — | not comparable | yes | 320 / — | 448 / 0 | before L539 `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes` [issue] | L730 `fence.proxy.async.shared::cta` [slot:t] |
| gla | glob_w | optimize | strict-unweighted | — | not comparable | yes | 320 / 320 | 704 / 320 | kept L1836 `fence.proxy.async.shared::cta` [slot:t] | L1511 `fence.proxy.async.global` [slot:w]: pair pinned: .global, whole pinned: .global; L1836 `fence.proxy.async.shared::cta` [slot:t]: pair kept, whole kept |
| gla | glob_i | optimize | strict-unweighted | — | not comparable | yes | 320 / 320 | 704 / 320 | kept L2942 `fence.proxy.async.shared::cta` [slot:t] | L2746 `fence.proxy.async.global` [slot:i]: pair pinned: .global, whole pinned: .global; L2942 `fence.proxy.async.shared::cta` [slot:t]: pair kept, whole kept |
| gla | cta_i | optimize | strict-unweighted | — | not comparable | yes | 320 / 640 | 704 / 640 | kept L4048 `fence.proxy.async.shared::cta` [slot:t] | L3852 `fence.proxy.async.shared::cta` [slot:i]: pair removed, whole moved; L4048 `fence.proxy.async.shared::cta` [slot:t]: pair kept, whole kept |
| gla | cta_w | optimize | strict-unweighted | — | not comparable | yes | 320 / 640 | 704 / 640 | kept L5154 `fence.proxy.async.shared::cta` [slot:t] | L4829 `fence.proxy.async.shared::cta` [slot:w]: pair removed, whole kept; L5154 `fence.proxy.async.shared::cta` [slot:t]: pair kept, whole kept |
| gla | none | repair | strict-unweighted | — | not comparable | yes | 0 / — | 384 / 0 | — | L730 `fence.proxy.async.shared::cta` [slot:t] |
| mpa | pf_w | optimize | relaxed | relaxed, strict | same placement | yes | 320 / 320 | 321 / 321 | kept L1561 `fence.proxy.async.shared::cta` [slot:w] | L1561 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole moved |
| mpa | pf_i | optimize | relaxed | relaxed | same placement | yes | 320 / 320 | 321 / 321 | kept L2793 `fence.proxy.async.shared::cta` [slot:i] | L2793 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| mpa | pf_wi | optimize | relaxed | relaxed, strict, defensive | cheaper | yes | 320 / 640 | 321 / 641 | kept L3885 `fence.proxy.async.shared::cta` [slot:i] | L3733 `fence.proxy.async.shared::cta` [slot:w]: pair removed, whole removed; L3885 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| mpa_lat | pf_w | optimize | relaxed | relaxed, strict | same placement | yes | 320 / 320 | 321 / 321 | kept L21124 `fence.proxy.async.shared::cta` [slot:w] | L21124 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole moved |
| mpa_lat | pf_i | optimize | relaxed | relaxed | same placement | yes | 320 / 320 | 321 / 321 | kept L25637 `fence.proxy.async.shared::cta` [slot:i] | L25637 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| mpa_relay | pf_l | optimize | relaxed | relaxed | equivalent | yes | 320 / 320 | 321 / 321 | before L34379 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | L34257 `fence.proxy.async.shared::cta` [slot:l]: pair moved, whole moved |
| mpa_relay | pf_w | optimize | relaxed | relaxed, strict | same placement | yes | 320 / 320 | 321 / 321 | kept L39384 `fence.proxy.async.shared::cta` [slot:w] | L39384 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpa_relay | pf_i | optimize | relaxed | relaxed | same placement | yes | 320 / 320 | 321 / 321 | kept L40641 `fence.proxy.async.shared::cta` [slot:i] | L40641 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| mpa_relay_lat | pf_w | optimize | relaxed | relaxed, strict | same placement | yes | 320 / 320 | 321 / 321 | kept L44541 `fence.proxy.async.shared::cta` [slot:w] | L44541 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpa_relay_lat | pf_l | optimize | relaxed | relaxed | equivalent | yes | 320 / 320 | 321 / 321 | before L45804 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | L45682 `fence.proxy.async.shared::cta` [slot:l]: pair moved, whole moved |
| mpa_relay_lat | pf_i | optimize | relaxed | relaxed | same placement | yes | 320 / 320 | 321 / 321 | kept L51026 `fence.proxy.async.shared::cta` [slot:i] | L51026 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| mpa | none | repair | relaxed | — | same placement | yes | 320 / 320 | 320 / 0 | before L627 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| mpa_lat | none | repair | relaxed | — | same placement | yes | 320 / 320 | 320 / 0 | before L20190 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| mpa_relay | none | repair | relaxed | — | same placement | yes | 320 / 320 | 320 / 0 | before L33339 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| mpa_relay_lat | none | repair | relaxed | — | same placement | yes | 320 / 320 | 320 / 0 | before L43724 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| mpa | pf_w | optimize | strict | relaxed, strict | same placement | yes | 320 / 320 | 641 / 321 | kept L1561 `fence.proxy.async.shared::cta` [slot:w] | L1561 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpa | pf_i | optimize | strict | relaxed | hand not meant for this reading | yes | 320 / 320 | 641 / 321 | before L2646 `bar.sync` [bar:hw] | L2793 `fence.proxy.async.shared::cta` [slot:i]: pair moved, whole moved |
| mpa | pf_wi | optimize | strict | relaxed, strict, defensive | cheaper | yes | 320 / 640 | 641 / 641 | kept L3733 `fence.proxy.async.shared::cta` [slot:w] | L3733 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept; L3885 `fence.proxy.async.shared::cta` [slot:i]: pair removed, whole moved |
| mpa_lat | pf_w | optimize | strict | relaxed, strict | same placement | yes | 320 / 320 | 641 / 321 | kept L21124 `fence.proxy.async.shared::cta` [slot:w] | L21124 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpa_lat | pf_i | optimize | strict | relaxed | hand not meant for this reading | yes | 320 / 320 | 641 / 321 | before L25490 `bar.sync` [bar:hw] | L25637 `fence.proxy.async.shared::cta` [slot:i]: pair moved, whole moved |
| mpa_relay | pf_l | optimize | strict | relaxed | hand not meant for this reading | yes | 320 / 320 | 321 / 321 | before L34155 `bar.sync` [bar:hw] | L34257 `fence.proxy.async.shared::cta` [slot:l]: pair moved, whole moved |
| mpa_relay | pf_w | optimize | strict | relaxed, strict | same placement | yes | 320 / 320 | 321 / 321 | kept L39384 `fence.proxy.async.shared::cta` [slot:w] | L39384 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpa_relay | pf_i | optimize | strict | relaxed | hand not meant for this reading | yes | 320 / 320 | 641 / 321 | before L40423 `bar.sync` [bar:hw] | L40641 `fence.proxy.async.shared::cta` [slot:i]: pair moved, whole kept |
| mpa_relay_lat | pf_w | optimize | strict | relaxed, strict | same placement | yes | 320 / 320 | 321 / 321 | kept L44541 `fence.proxy.async.shared::cta` [slot:w] | L44541 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpa_relay_lat | pf_l | optimize | strict | relaxed | hand not meant for this reading | yes | 320 / 320 | 321 / 321 | before L45580 `bar.sync` [bar:hw] | L45682 `fence.proxy.async.shared::cta` [slot:l]: pair moved, whole moved |
| mpa_relay_lat | pf_i | optimize | strict | relaxed | hand not meant for this reading | yes | 320 / 320 | 641 / 321 | before L50808 `bar.sync` [bar:hw] | L51026 `fence.proxy.async.shared::cta` [slot:i]: pair moved, whole kept |
| mpa | none | repair | strict | — | same placement | yes | 320 / 320 | 640 / 0 | before L480 `bar.sync` [bar:hw] | — |
| mpa_lat | none | repair | strict | — | same placement | yes | 320 / 320 | 640 / 0 | before L20043 `bar.sync` [bar:hw] | — |
| mpa_relay | none | repair | strict | — | same placement | yes | 320 / 320 | 320 / 0 | before L33121 `bar.sync` [bar:hw] | — |
| mpa_relay_lat | none | repair | strict | — | same placement | yes | 320 / 320 | 320 / 0 | before L43506 `bar.sync` [bar:hw] | — |
| mpa | pf_w | optimize | defensive | relaxed, strict | hand not meant for this reading | yes | 640 / 320 | 993 / 321 | kept L1561 `fence.proxy.async.shared::cta` [slot:w]; before L1713 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | L1561 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpa | pf_i | optimize | defensive | relaxed | hand not meant for this reading | yes | 640 / 320 | 993 / 321 | kept L2793 `fence.proxy.async.shared::cta` [slot:i]; before L2646 `bar.sync` [bar:hw] | L2793 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| mpa | pf_wi | optimize | defensive | relaxed, strict, defensive | same placement | yes | 640 / 640 | 993 / 641 | kept L3733 `fence.proxy.async.shared::cta` [slot:w]; L3885 `fence.proxy.async.shared::cta` [slot:i] | L3733 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept; L3885 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| mpa_lat | pf_w | optimize | defensive | relaxed, strict | hand not meant for this reading | yes | 640 / 320 | 993 / 321 | kept L21124 `fence.proxy.async.shared::cta` [slot:w]; before L21276 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | L21124 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpa_lat | pf_i | optimize | defensive | relaxed | hand not meant for this reading | yes | 640 / 320 | 993 / 321 | kept L25637 `fence.proxy.async.shared::cta` [slot:i]; before L25490 `bar.sync` [bar:hw] | L25637 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| mpa_relay | pf_l | optimize | defensive | relaxed | hand not meant for this reading | yes | 640 / 320 | 673 / 321 | before L34155 `bar.sync` [bar:hw]; before L34379 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | L34257 `fence.proxy.async.shared::cta` [slot:l]: pair moved, whole moved |
| mpa_relay | pf_w | optimize | defensive | relaxed, strict | hand not meant for this reading | yes | 640 / 320 | 673 / 321 | kept L39384 `fence.proxy.async.shared::cta` [slot:w]; before L39607 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | L39384 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpa_relay | pf_i | optimize | defensive | relaxed | hand not meant for this reading | yes | 640 / 320 | 673 / 321 | kept L40641 `fence.proxy.async.shared::cta` [slot:i]; before L40423 `bar.sync` [bar:hw] | L40641 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| mpa_relay_lat | pf_w | optimize | defensive | relaxed, strict | hand not meant for this reading | yes | 640 / 320 | 673 / 321 | kept L44541 `fence.proxy.async.shared::cta` [slot:w]; before L44764 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | L44541 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpa_relay_lat | pf_l | optimize | defensive | relaxed | hand not meant for this reading | yes | 640 / 320 | 673 / 321 | before L45580 `bar.sync` [bar:hw]; before L45804 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | L45682 `fence.proxy.async.shared::cta` [slot:l]: pair moved, whole moved |
| mpa_relay_lat | pf_i | optimize | defensive | relaxed | hand not meant for this reading | yes | 640 / 320 | 673 / 321 | kept L51026 `fence.proxy.async.shared::cta` [slot:i]; before L50808 `bar.sync` [bar:hw] | L51026 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| mpa | none | repair | defensive | — | same placement | yes | 640 / 640 | 992 / 0 | before L480 `bar.sync` [bar:hw]; before L627 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| mpa_lat | none | repair | defensive | — | no hand reference | yes | 640 / — | 992 / 0 | before L20043 `bar.sync` [bar:hw]; before L20190 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| mpa_relay | none | repair | defensive | — | no hand reference | yes | 640 / — | 672 / 0 | before L33121 `bar.sync` [bar:hw]; before L33339 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| mpa_relay_lat | none | repair | defensive | — | no hand reference | yes | 640 / — | 672 / 0 | before L43506 `bar.sync` [bar:hw]; before L43724 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| mpa | pf_w | optimize | strict-unweighted | relaxed, strict | same placement | yes | 320 / 320 | 641 / 321 | kept L1561 `fence.proxy.async.shared::cta` [slot:w] | L1561 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpa | pf_i | optimize | strict-unweighted | relaxed | hand not meant for this reading | yes | 320 / 320 | 641 / 321 | before L2646 `bar.sync` [bar:hw] | L2793 `fence.proxy.async.shared::cta` [slot:i]: pair moved, whole moved |
| mpa | pf_wi | optimize | strict-unweighted | relaxed, strict, defensive | cheaper | yes | 320 / 640 | 641 / 641 | kept L3733 `fence.proxy.async.shared::cta` [slot:w] | L3733 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept; L3885 `fence.proxy.async.shared::cta` [slot:i]: pair removed, whole moved |
| mpa_lat | pf_w | optimize | strict-unweighted | relaxed, strict | same placement | yes | 320 / 320 | 641 / 321 | kept L21124 `fence.proxy.async.shared::cta` [slot:w] | L21124 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpa_lat | pf_i | optimize | strict-unweighted | relaxed | hand not meant for this reading | yes | 320 / 320 | 641 / 321 | before L25490 `bar.sync` [bar:hw] | L25637 `fence.proxy.async.shared::cta` [slot:i]: pair moved, whole moved |
| mpa_relay | pf_l | optimize | strict-unweighted | relaxed | hand not meant for this reading | yes | 320 / 320 | 321 / 321 | before L34155 `bar.sync` [bar:hw] | L34257 `fence.proxy.async.shared::cta` [slot:l]: pair moved, whole moved |
| mpa_relay | pf_w | optimize | strict-unweighted | relaxed, strict | same placement | yes | 320 / 320 | 321 / 321 | kept L39384 `fence.proxy.async.shared::cta` [slot:w] | L39384 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpa_relay | pf_i | optimize | strict-unweighted | relaxed | hand not meant for this reading | yes | 320 / 320 | 641 / 321 | before L40423 `bar.sync` [bar:hw] | L40641 `fence.proxy.async.shared::cta` [slot:i]: pair moved, whole kept |
| mpa_relay_lat | pf_w | optimize | strict-unweighted | relaxed, strict | same placement | yes | 320 / 320 | 321 / 321 | kept L44541 `fence.proxy.async.shared::cta` [slot:w] | L44541 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpa_relay_lat | pf_l | optimize | strict-unweighted | relaxed | hand not meant for this reading | yes | 320 / 320 | 321 / 321 | before L45580 `bar.sync` [bar:hw] | L45682 `fence.proxy.async.shared::cta` [slot:l]: pair moved, whole moved |
| mpa_relay_lat | pf_i | optimize | strict-unweighted | relaxed | hand not meant for this reading | yes | 320 / 320 | 641 / 321 | before L50808 `bar.sync` [bar:hw] | L51026 `fence.proxy.async.shared::cta` [slot:i]: pair moved, whole kept |
| mpa | none | repair | strict-unweighted | — | same placement | yes | 320 / 320 | 640 / 0 | before L480 `bar.sync` [bar:hw] | — |
| mpa_lat | none | repair | strict-unweighted | — | same placement | yes | 320 / 320 | 640 / 0 | before L20043 `bar.sync` [bar:hw] | — |
| mpa_relay | none | repair | strict-unweighted | — | same placement | yes | 320 / 320 | 320 / 0 | before L33121 `bar.sync` [bar:hw] | — |
| mpa_relay_lat | none | repair | strict-unweighted | — | same placement | yes | 320 / 320 | 320 / 0 | before L43506 `bar.sync` [bar:hw] | — |
| mpa_ca | pf_pre | optimize | relaxed | — | hand not meant for this reading | yes | 320 / 0 | 641 / 321 | before L1774 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | L1586 `fence.proxy.async.shared::cta` [slot:w0]: pair pinned: no CTA-scope route, whole kept |
| mpa_ca | pf_w | optimize | relaxed | relaxed, strict | same placement | yes | 320 / 320 | 321 / 321 | kept L2718 `fence.proxy.async.shared::cta` [slot:w] | L2718 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole moved |
| mpa_ca | pf_i | optimize | relaxed | relaxed | same placement | yes | 320 / 320 | 321 / 321 | kept L4002 `fence.proxy.async.shared::cta` [slot:i] | L4002 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| mpa_ca_wg1 | wg1_pf_w | optimize | relaxed | relaxed, strict | same placement | yes | 320 / 320 | 321 / 321 | kept L20619 `fence.proxy.async.shared::cta` [slot:w] | L20619 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole moved |
| mpa_ca_self | self_pf | optimize | relaxed | relaxed, strict, defensive | same placement | yes | 320 / 320 | 321 / 321 | kept L24999 `fence.proxy.async.shared::cta` [slot:i] | L24999 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| mpa_ca | none | repair | relaxed | — | same placement | yes | 320 / 320 | 320 / 0 | before L657 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| mpa_ca_wg1 | wg1 | repair | relaxed | — | equivalent | yes | 320 / 320 | 320 / 0 | before L19650 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| mpa_ca_self | self | repair | relaxed | — | same placement | yes | 320 / 320 | 320 / 0 | before L24038 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| mpa_ca | pf_pre | optimize | strict | — | hand not meant for this reading | yes | 320 / 0 | 641 / 321 | before L1606 `bar.sync` [bar:hw] | L1586 `fence.proxy.async.shared::cta` [slot:w0]: pair pinned: no CTA-scope route, whole moved |
| mpa_ca | pf_w | optimize | strict | relaxed, strict | same placement | yes | 320 / 320 | 641 / 321 | kept L2718 `fence.proxy.async.shared::cta` [slot:w] | L2718 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpa_ca | pf_i | optimize | strict | relaxed | hand not meant for this reading | yes | 320 / 320 | 641 / 321 | before L3834 `bar.sync` [bar:hw] | L4002 `fence.proxy.async.shared::cta` [slot:i]: pair moved, whole moved |
| mpa_ca_wg1 | wg1_pf_w | optimize | strict | relaxed, strict | same placement | yes | 320 / 320 | 641 / 321 | kept L20619 `fence.proxy.async.shared::cta` [slot:w] | L20619 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpa_ca_self | self_pf | optimize | strict | relaxed, strict, defensive | same placement | yes | 320 / 320 | 321 / 321 | kept L24999 `fence.proxy.async.shared::cta` [slot:i] | L24999 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| mpa_ca | none | repair | strict | — | same placement | yes | 320 / 320 | 640 / 0 | before L489 `bar.sync` [bar:hw] | — |
| mpa_ca_wg1 | wg1 | repair | strict | — | same placement | yes | 320 / 320 | 640 / 0 | before L19480 `bar.sync` [bar:hw] | — |
| mpa_ca_self | self | repair | strict | — | same placement | yes | 320 / 320 | 320 / 0 | before L24038 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| mpa_ca | pf_pre | optimize | defensive | — | hand not meant for this reading | yes | 640 / 0 | 993 / 321 | before L1606 `bar.sync` [bar:hw]; before L1774 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | L1586 `fence.proxy.async.shared::cta` [slot:w0]: pair pinned: no CTA-scope route, whole moved |
| mpa_ca | pf_w | optimize | defensive | relaxed, strict | hand not meant for this reading | yes | 640 / 320 | 993 / 321 | kept L2718 `fence.proxy.async.shared::cta` [slot:w]; before L2891 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | L2718 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpa_ca | pf_i | optimize | defensive | relaxed | hand not meant for this reading | yes | 640 / 320 | 993 / 321 | kept L4002 `fence.proxy.async.shared::cta` [slot:i]; before L3834 `bar.sync` [bar:hw] | L4002 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| mpa_ca_wg1 | wg1_pf_w | optimize | defensive | relaxed, strict | hand not meant for this reading | yes | 640 / 320 | 993 / 321 | kept L20619 `fence.proxy.async.shared::cta` [slot:w]; before L20794 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | L20619 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpa_ca_self | self_pf | optimize | defensive | relaxed, strict, defensive | same placement | yes | 320 / 320 | 353 / 321 | kept L24999 `fence.proxy.async.shared::cta` [slot:i] | L24999 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| mpa_ca | none | repair | defensive | — | no hand reference | yes | 640 / — | 992 / 0 | before L489 `bar.sync` [bar:hw]; before L657 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| mpa_ca_wg1 | wg1 | repair | defensive | — | no hand reference | yes | 640 / — | 992 / 0 | before L19480 `bar.sync` [bar:hw]; before L19650 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| mpa_ca_self | self | repair | defensive | — | same placement | yes | 320 / 320 | 352 / 0 | before L24038 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| mpa_ca | pf_pre | optimize | strict-unweighted | — | hand not meant for this reading | yes | 320 / 0 | 641 / 321 | before L1606 `bar.sync` [bar:hw] | L1586 `fence.proxy.async.shared::cta` [slot:w0]: pair pinned: no CTA-scope route, whole moved |
| mpa_ca | pf_w | optimize | strict-unweighted | relaxed, strict | same placement | yes | 320 / 320 | 641 / 321 | kept L2718 `fence.proxy.async.shared::cta` [slot:w] | L2718 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpa_ca | pf_i | optimize | strict-unweighted | relaxed | hand not meant for this reading | yes | 320 / 320 | 641 / 321 | before L3834 `bar.sync` [bar:hw] | L4002 `fence.proxy.async.shared::cta` [slot:i]: pair moved, whole moved |
| mpa_ca_wg1 | wg1_pf_w | optimize | strict-unweighted | relaxed, strict | same placement | yes | 320 / 320 | 641 / 321 | kept L20619 `fence.proxy.async.shared::cta` [slot:w] | L20619 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpa_ca_self | self_pf | optimize | strict-unweighted | relaxed, strict, defensive | same placement | yes | 320 / 320 | 321 / 321 | kept L24999 `fence.proxy.async.shared::cta` [slot:i] | L24999 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| mpa_ca | none | repair | strict-unweighted | — | same placement | yes | 320 / 320 | 640 / 0 | before L489 `bar.sync` [bar:hw] | — |
| mpa_ca_wg1 | wg1 | repair | strict-unweighted | — | same placement | yes | 320 / 320 | 640 / 0 | before L19480 `bar.sync` [bar:hw] | — |
| mpa_ca_self | self | repair | strict-unweighted | — | same placement | yes | 320 / 320 | 320 / 0 | before L24038 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| mpa_ca_mbar | mbar_cut_pf_i | optimize | relaxed | relaxed | same placement | yes | 320 / 320 | 321 / 321 | kept L1924 `fence.proxy.async.shared::cta` [slot:i] | L1924 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| mpa_ca_mbar | mbar_cut | repair | relaxed | — | same placement | yes | 320 / 320 | 320 / 0 | before L710 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| mpa_ca_mbar | mbar_cut_pf_i | optimize | strict | relaxed | hand not meant for this reading | yes | 320 / 320 | 321 / 321 | kept L1924 `fence.proxy.async.shared::cta` [slot:i] | L1924 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| mpa_ca_mbar | mbar_cut | repair | strict | — | no hand reference | yes | 320 / — | 320 / 0 | before L710 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| mpa_ca_mbar | mbar_cut_pf_i | optimize | defensive | relaxed | hand not meant for this reading | yes | 320 / 320 | 353 / 321 | kept L1924 `fence.proxy.async.shared::cta` [slot:i] | L1924 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| mpa_ca_mbar | mbar_cut | repair | defensive | — | no hand reference | yes | 320 / — | 352 / 0 | before L710 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| mpa_ca_mbar | mbar_cut_pf_i | optimize | strict-unweighted | relaxed | hand not meant for this reading | yes | 320 / 320 | 321 / 321 | kept L1924 `fence.proxy.async.shared::cta` [slot:i] | L1924 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| mpa_ca_mbar | mbar_cut | repair | strict-unweighted | — | no hand reference | yes | 320 / — | 320 / 0 | before L710 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| mpa_t | pf_w | optimize | relaxed | relaxed, strict | same placement | yes | 320 / 320 | 321 / 321 | kept L1581 `fence.proxy.async.shared::cta` [slot:w] | L1581 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole moved |
| mpa_t | pf_i | optimize | relaxed | relaxed | same placement | yes | 320 / 320 | 321 / 321 | kept L2849 `fence.proxy.async.shared::cta` [slot:i] | L2849 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| mpa_t | none | repair | relaxed | — | equivalent | yes | 320 / 320 | 320 / 0 | before L646 `cp.async.bulk.tensor.2d.global.shared::cta.bulk_group` [issue] | — |
| mpa_t | pf_w | optimize | strict | relaxed, strict | same placement | yes | 320 / 320 | 641 / 321 | kept L1581 `fence.proxy.async.shared::cta` [slot:w] | L1581 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpa_t | pf_i | optimize | strict | relaxed | hand not meant for this reading | yes | 320 / 320 | 641 / 321 | before L2685 `bar.sync` [bar:hw] | L2849 `fence.proxy.async.shared::cta` [slot:i]: pair moved, whole moved |
| mpa_t | none | repair | strict | — | same placement | yes | 320 / 320 | 640 / 0 | before L481 `bar.sync` [bar:hw] | — |
| mpa_t | pf_w | optimize | defensive | relaxed, strict | hand not meant for this reading | yes | 640 / 320 | 993 / 321 | kept L1581 `fence.proxy.async.shared::cta` [slot:w]; before L1751 `cp.async.bulk.tensor.2d.global.shared::cta.bulk_group` [issue] | L1581 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpa_t | pf_i | optimize | defensive | relaxed | hand not meant for this reading | yes | 640 / 320 | 993 / 321 | kept L2849 `fence.proxy.async.shared::cta` [slot:i]; before L2685 `bar.sync` [bar:hw] | L2849 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| mpa_t | none | repair | defensive | — | no hand reference | yes | 640 / — | 992 / 0 | before L481 `bar.sync` [bar:hw]; before L646 `cp.async.bulk.tensor.2d.global.shared::cta.bulk_group` [issue] | — |
| mpa_t | pf_w | optimize | strict-unweighted | relaxed, strict | same placement | yes | 320 / 320 | 641 / 321 | kept L1581 `fence.proxy.async.shared::cta` [slot:w] | L1581 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpa_t | pf_i | optimize | strict-unweighted | relaxed | hand not meant for this reading | yes | 320 / 320 | 641 / 321 | before L2685 `bar.sync` [bar:hw] | L2849 `fence.proxy.async.shared::cta` [slot:i]: pair moved, whole moved |
| mpa_t | none | repair | strict-unweighted | — | same placement | yes | 320 / 320 | 640 / 0 | before L481 `bar.sync` [bar:hw] | — |
| mpx | pf_l | optimize | relaxed | relaxed | same placement | yes | 320 / 320 | 321 / 321 | kept L1801 `fence.proxy.async.shared::cta` [slot:l] | L1801 `fence.proxy.async.shared::cta` [slot:l]: pair kept, whole kept |
| mpx | pf_w | optimize | relaxed | relaxed, strict | same placement | yes | 320 / 320 | 321 / 321 | kept L2874 `fence.proxy.async.shared::cta` [slot:w] | L2874 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpx | pf_i | optimize | relaxed | relaxed | same placement | yes | 320 / 320 | 321 / 321 | kept L4375 `fence.proxy.async.shared::cta` [slot:i] | L4375 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| mpx | none | repair | relaxed | — | same placement | yes | 320 / 320 | 320 / 0 | before L808 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| mpx | pf_l | optimize | strict | relaxed | hand not meant for this reading | yes | 320 / 320 | 321 / 321 | before L1682 `bar.sync` [bar:hw] | L1801 `fence.proxy.async.shared::cta` [slot:l]: pair moved, whole moved |
| mpx | pf_w | optimize | strict | relaxed, strict | same placement | yes | 320 / 320 | 321 / 321 | kept L2874 `fence.proxy.async.shared::cta` [slot:w] | L2874 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpx | pf_i | optimize | strict | relaxed | hand not meant for this reading | yes | 320 / 320 | 641 / 321 | before L4064 `bar.sync` [bar:hw] | L4375 `fence.proxy.async.shared::cta` [slot:i]: pair moved, whole kept |
| mpx | none | repair | strict | — | same placement | yes | 320 / 320 | 320 / 0 | before L497 `bar.sync` [bar:hw] | — |
| mpx | pf_l | optimize | defensive | relaxed | hand not meant for this reading | yes | 640 / 320 | 673 / 321 | before L1682 `bar.sync` [bar:hw]; before L1999 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | L1801 `fence.proxy.async.shared::cta` [slot:l]: pair moved, whole moved |
| mpx | pf_w | optimize | defensive | relaxed, strict | hand not meant for this reading | yes | 640 / 320 | 673 / 321 | kept L2874 `fence.proxy.async.shared::cta` [slot:w]; before L3190 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | L2874 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpx | pf_i | optimize | defensive | relaxed | hand not meant for this reading | yes | 640 / 320 | 673 / 321 | kept L4375 `fence.proxy.async.shared::cta` [slot:i]; before L4064 `bar.sync` [bar:hw] | L4375 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| mpx | none | repair | defensive | — | no hand reference | yes | 640 / — | 672 / 0 | before L497 `bar.sync` [bar:hw]; before L808 `cp.async.bulk.global.shared::cta.bulk_group` [issue] | — |
| mpx | pf_l | optimize | strict-unweighted | relaxed | hand not meant for this reading | yes | 320 / 320 | 321 / 321 | before L1682 `bar.sync` [bar:hw] | L1801 `fence.proxy.async.shared::cta` [slot:l]: pair moved, whole moved |
| mpx | pf_w | optimize | strict-unweighted | relaxed, strict | same placement | yes | 320 / 320 | 321 / 321 | kept L2874 `fence.proxy.async.shared::cta` [slot:w] | L2874 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| mpx | pf_i | optimize | strict-unweighted | relaxed | hand not meant for this reading | yes | 320 / 320 | 641 / 321 | before L4064 `bar.sync` [bar:hw] | L4375 `fence.proxy.async.shared::cta` [slot:i]: pair moved, whole kept |
| mpx | none | repair | strict-unweighted | — | same placement | yes | 320 / 320 | 320 / 0 | before L497 `bar.sync` [bar:hw] | — |
| war | pf_r | optimize | relaxed | relaxed, strict | same placement | yes | 320 / 320 | 641 / 321 | kept L1496 `fence.proxy.async.shared::cta` [slot:r] | L1496 `fence.proxy.async.shared::cta` [slot:r]: pair kept, whole moved |
| war | pf_p | optimize | relaxed | relaxed | same placement | yes | 320 / 320 | 641 / 321 | kept L2954 `fence.proxy.async.shared::cta` [slot:p] | L2954 `fence.proxy.async.shared::cta` [slot:p]: pair kept, whole kept |
| war | pf_rp | optimize | relaxed | relaxed, strict, defensive | cheaper | yes | 320 / 640 | 641 / 641 | kept L3972 `fence.proxy.async.shared::cta` [slot:r] | L3972 `fence.proxy.async.shared::cta` [slot:r]: pair kept, whole moved; L4198 `fence.proxy.async.shared::cta` [slot:p]: pair removed, whole kept |
| war | uni | optimize | relaxed | relaxed, strict, defensive | not comparable | yes | 320 / 0 | 641 / 1 | before L5458 `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes` [issue] | L5216 `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster` [slot:r]: pair pinned: one-way, whole pinned: one-way; L5442 `fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster` [slot:p]: pair pinned: one-way, whole pinned: one-way |
| war_lat | pf_p | optimize | relaxed | relaxed | same placement | yes | 320 / 320 | 641 / 321 | kept L19191 `fence.proxy.async.shared::cta` [slot:p] | L19191 `fence.proxy.async.shared::cta` [slot:p]: pair kept, whole kept |
| war_lat | pf_r | optimize | relaxed | relaxed, strict | same placement | yes | 320 / 320 | 641 / 321 | kept L25525 `fence.proxy.async.shared::cta` [slot:r] | L25525 `fence.proxy.async.shared::cta` [slot:r]: pair kept, whole moved |
| war_lat | uni | optimize | relaxed | relaxed, strict, defensive | not comparable | yes | 320 / 0 | 641 / 1 | before L31080 `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes` [issue] | L30800 `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster` [slot:r]: pair pinned: one-way, whole pinned: one-way; L31064 `fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster` [slot:p]: pair pinned: one-way, whole pinned: one-way |
| war | none | repair | relaxed | — | equivalent | yes | 320 / 320 | 640 / 0 | before L494 `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes` [issue] | — |
| war_lat | none | repair | relaxed | — | equivalent | yes | 320 / 320 | 640 / 0 | before L17895 `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes` [issue] | — |
| war | pf_r | optimize | strict | relaxed, strict | same placement | yes | 320 / 320 | 961 / 321 | kept L1496 `fence.proxy.async.shared::cta` [slot:r] | L1496 `fence.proxy.async.shared::cta` [slot:r]: pair kept, whole kept |
| war | pf_p | optimize | strict | relaxed | hand not meant for this reading | yes | 320 / 320 | 961 / 321 | before L2734 `mbarrier.arrive.shared::cta.b64` [arrive:r] | L2954 `fence.proxy.async.shared::cta` [slot:p]: pair moved, whole kept |
| war | pf_rp | optimize | strict | relaxed, strict, defensive | cheaper | yes | 320 / 640 | 961 / 641 | kept L3972 `fence.proxy.async.shared::cta` [slot:r] | L3972 `fence.proxy.async.shared::cta` [slot:r]: pair kept, whole kept; L4198 `fence.proxy.async.shared::cta` [slot:p]: pair removed, whole kept |
| war | uni | optimize | strict | relaxed, strict, defensive | not comparable | yes | 320 / 0 | 961 / 1 | before L5222 `mbarrier.arrive.relaxed.cluster.shared::cta.b64` [arrive:r] | L5216 `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster` [slot:r]: pair pinned: one-way, whole pinned: one-way; L5442 `fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster` [slot:p]: pair pinned: one-way, whole pinned: one-way |
| war_lat | pf_p | optimize | strict | relaxed | hand not meant for this reading | yes | 320 / 320 | 961 / 321 | before L18933 `mbarrier.arrive.shared::cta.b64` [arrive:r] | L19191 `fence.proxy.async.shared::cta` [slot:p]: pair moved, whole kept |
| war_lat | pf_r | optimize | strict | relaxed, strict | same placement | yes | 320 / 320 | 961 / 321 | kept L25525 `fence.proxy.async.shared::cta` [slot:r] | L25525 `fence.proxy.async.shared::cta` [slot:r]: pair kept, whole kept |
| war_lat | uni | optimize | strict | relaxed, strict, defensive | not comparable | yes | 320 / 0 | 961 / 1 | before L30806 `mbarrier.arrive.relaxed.cluster.shared::cta.b64` [arrive:r] | L30800 `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster` [slot:r]: pair pinned: one-way, whole pinned: one-way; L31064 `fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster` [slot:p]: pair pinned: one-way, whole pinned: one-way |
| war | none | repair | strict | — | same placement | yes | 320 / 320 | 960 / 0 | before L264 `mbarrier.arrive.shared::cta.b64` [arrive:r] | — |
| war_lat | none | repair | strict | — | same placement | yes | 320 / 320 | 960 / 0 | before L17627 `mbarrier.arrive.shared::cta.b64` [arrive:r] | — |
| war | pf_r | optimize | defensive | relaxed, strict | hand not meant for this reading | yes | 640 / 320 | 993 / 321 | kept L1496 `fence.proxy.async.shared::cta` [slot:r]; before L1732 `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes` [issue] | L1496 `fence.proxy.async.shared::cta` [slot:r]: pair kept, whole kept |
| war | pf_p | optimize | defensive | relaxed | hand not meant for this reading | yes | 640 / 320 | 993 / 321 | kept L2954 `fence.proxy.async.shared::cta` [slot:p]; before L2734 `mbarrier.arrive.shared::cta.b64` [arrive:r] | L2954 `fence.proxy.async.shared::cta` [slot:p]: pair kept, whole kept |
| war | pf_rp | optimize | defensive | relaxed, strict, defensive | same placement | yes | 640 / 640 | 993 / 641 | kept L3972 `fence.proxy.async.shared::cta` [slot:r]; L4198 `fence.proxy.async.shared::cta` [slot:p] | L3972 `fence.proxy.async.shared::cta` [slot:r]: pair kept, whole kept; L4198 `fence.proxy.async.shared::cta` [slot:p]: pair kept, whole kept |
| war | uni | optimize | defensive | relaxed, strict, defensive | not comparable | yes | 640 / 0 | 993 / 1 | before L5222 `mbarrier.arrive.relaxed.cluster.shared::cta.b64` [arrive:r]; before L5458 `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes` [issue] | L5216 `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster` [slot:r]: pair pinned: one-way, whole pinned: one-way; L5442 `fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster` [slot:p]: pair pinned: one-way, whole pinned: one-way |
| war_lat | pf_p | optimize | defensive | relaxed | hand not meant for this reading | yes | 640 / 320 | 993 / 321 | kept L19191 `fence.proxy.async.shared::cta` [slot:p]; before L18933 `mbarrier.arrive.shared::cta.b64` [arrive:r] | L19191 `fence.proxy.async.shared::cta` [slot:p]: pair kept, whole kept |
| war_lat | pf_r | optimize | defensive | relaxed, strict | hand not meant for this reading | yes | 640 / 320 | 993 / 321 | kept L25525 `fence.proxy.async.shared::cta` [slot:r]; before L25799 `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes` [issue] | L25525 `fence.proxy.async.shared::cta` [slot:r]: pair kept, whole kept |
| war_lat | uni | optimize | defensive | relaxed, strict, defensive | not comparable | yes | 640 / 0 | 993 / 1 | before L30806 `mbarrier.arrive.relaxed.cluster.shared::cta.b64` [arrive:r]; before L31080 `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes` [issue] | L30800 `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster` [slot:r]: pair pinned: one-way, whole pinned: one-way; L31064 `fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster` [slot:p]: pair pinned: one-way, whole pinned: one-way |
| war | none | repair | defensive | — | equivalent | yes | 640 / 640 | 992 / 0 | before L264 `mbarrier.arrive.shared::cta.b64` [arrive:r]; before L494 `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes` [issue] | — |
| war_lat | none | repair | defensive | — | no hand reference | yes | 640 / — | 992 / 0 | before L17627 `mbarrier.arrive.shared::cta.b64` [arrive:r]; before L17895 `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes` [issue] | — |
| war | pf_r | optimize | strict-unweighted | relaxed, strict | same placement | yes | 320 / 320 | 961 / 321 | kept L1496 `fence.proxy.async.shared::cta` [slot:r] | L1496 `fence.proxy.async.shared::cta` [slot:r]: pair kept, whole kept |
| war | pf_p | optimize | strict-unweighted | relaxed | hand not meant for this reading | yes | 320 / 320 | 961 / 321 | before L2734 `mbarrier.arrive.shared::cta.b64` [arrive:r] | L2954 `fence.proxy.async.shared::cta` [slot:p]: pair moved, whole kept |
| war | pf_rp | optimize | strict-unweighted | relaxed, strict, defensive | cheaper | yes | 320 / 640 | 961 / 641 | kept L3972 `fence.proxy.async.shared::cta` [slot:r] | L3972 `fence.proxy.async.shared::cta` [slot:r]: pair kept, whole kept; L4198 `fence.proxy.async.shared::cta` [slot:p]: pair removed, whole kept |
| war | uni | optimize | strict-unweighted | relaxed, strict, defensive | not comparable | yes | 320 / 0 | 961 / 1 | before L5222 `mbarrier.arrive.relaxed.cluster.shared::cta.b64` [arrive:r] | L5216 `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster` [slot:r]: pair pinned: one-way, whole pinned: one-way; L5442 `fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster` [slot:p]: pair pinned: one-way, whole pinned: one-way |
| war_lat | pf_p | optimize | strict-unweighted | relaxed | hand not meant for this reading | yes | 320 / 320 | 961 / 321 | before L18933 `mbarrier.arrive.shared::cta.b64` [arrive:r] | L19191 `fence.proxy.async.shared::cta` [slot:p]: pair moved, whole kept |
| war_lat | pf_r | optimize | strict-unweighted | relaxed, strict | same placement | yes | 320 / 320 | 961 / 321 | kept L25525 `fence.proxy.async.shared::cta` [slot:r] | L25525 `fence.proxy.async.shared::cta` [slot:r]: pair kept, whole kept |
| war_lat | uni | optimize | strict-unweighted | relaxed, strict, defensive | not comparable | yes | 320 / 0 | 961 / 1 | before L30806 `mbarrier.arrive.relaxed.cluster.shared::cta.b64` [arrive:r] | L30800 `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster` [slot:r]: pair pinned: one-way, whole pinned: one-way; L31064 `fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster` [slot:p]: pair pinned: one-way, whole pinned: one-way |
| war | none | repair | strict-unweighted | — | same placement | yes | 320 / 320 | 960 / 0 | before L264 `mbarrier.arrive.shared::cta.b64` [arrive:r] | — |
| war_lat | none | repair | strict-unweighted | — | same placement | yes | 320 / 320 | 960 / 0 | before L17627 `mbarrier.arrive.shared::cta.b64` [arrive:r] | — |
| wga | pf_w | optimize | relaxed | relaxed, strict | same placement | yes | 320 / 320 | 321 / 353 | kept L2387 `fence.proxy.async.shared::cta` [slot:w] | L2387 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| wga | pf_i | optimize | relaxed | relaxed | same placement | yes | 320 / 320 | 321 / 353 | kept L3107 `fence.proxy.async.shared::cta` [slot:i] | L3107 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| wga | pf_wi | optimize | relaxed | relaxed, strict, defensive | cheaper | yes | 320 / 640 | 321 / 673 | kept L4479 `fence.proxy.async.shared::cta` [slot:i] | L4479 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole removed; L5137 `fence.proxy.async.shared::cta` [slot:w]: pair removed, whole kept |
| wga | none | repair | relaxed | — | same placement | yes | 320 / 320 | 320 / 0 | before L368 `wgmma.fence.sync.aligned` [wgfence] | — |
| wga | pf_w | optimize | strict | relaxed, strict | same placement | yes | 320 / 320 | 321 / 353 | kept L2387 `fence.proxy.async.shared::cta` [slot:w] | L2387 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| wga | pf_i | optimize | strict | relaxed | hand not meant for this reading | yes | 320 / 320 | 321 / 353 | before L3764 `bar.sync` [bar:hw] | L3107 `fence.proxy.async.shared::cta` [slot:i]: pair moved, whole moved |
| wga | pf_wi | optimize | strict | relaxed, strict, defensive | cheaper | yes | 320 / 640 | 321 / 673 | kept L5137 `fence.proxy.async.shared::cta` [slot:w] | L4479 `fence.proxy.async.shared::cta` [slot:i]: pair removed, whole removed; L5137 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| wga | none | repair | strict | — | same placement | yes | 320 / 320 | 320 / 0 | before L1020 `bar.sync` [bar:hw] | — |
| wga | pf_w | optimize | defensive | relaxed, strict | hand not meant for this reading | yes | 640 / 320 | 673 / 353 | kept L2387 `fence.proxy.async.shared::cta` [slot:w]; before L1734 `wgmma.fence.sync.aligned` [wgfence] | L2387 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| wga | pf_i | optimize | defensive | relaxed | hand not meant for this reading | yes | 640 / 320 | 673 / 353 | kept L3107 `fence.proxy.async.shared::cta` [slot:i]; before L3764 `bar.sync` [bar:hw] | L3107 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| wga | pf_wi | optimize | defensive | relaxed, strict, defensive | same placement | yes | 640 / 640 | 673 / 673 | kept L4479 `fence.proxy.async.shared::cta` [slot:i]; L5137 `fence.proxy.async.shared::cta` [slot:w] | L4479 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept; L5137 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| wga | none | repair | defensive | — | same placement | yes | 640 / 640 | 672 / 0 | before L368 `wgmma.fence.sync.aligned` [wgfence]; before L1020 `bar.sync` [bar:hw] | — |
| wga | pf_w | optimize | strict-unweighted | relaxed, strict | same placement | yes | 320 / 320 | 321 / 353 | kept L2387 `fence.proxy.async.shared::cta` [slot:w] | L2387 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| wga | pf_i | optimize | strict-unweighted | relaxed | hand not meant for this reading | yes | 320 / 320 | 321 / 353 | before L3764 `bar.sync` [bar:hw] | L3107 `fence.proxy.async.shared::cta` [slot:i]: pair moved, whole moved |
| wga | pf_wi | optimize | strict-unweighted | relaxed, strict, defensive | cheaper | yes | 320 / 640 | 321 / 673 | kept L5137 `fence.proxy.async.shared::cta` [slot:w] | L4479 `fence.proxy.async.shared::cta` [slot:i]: pair removed, whole removed; L5137 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| wga | none | repair | strict-unweighted | — | same placement | yes | 320 / 320 | 320 / 0 | before L1020 `bar.sync` [bar:hw] | — |
| tca | pf_w | optimize | relaxed | relaxed, strict | cheaper | yes | 10 / 320 | 11 / 353 | before L2074 `tcgen05.mma.cta_group::1.kind::f16` [mma] | L2837 `fence.proxy.async.shared::cta` [slot:w]: pair moved, whole moved |
| tca | pf_i | optimize | relaxed | relaxed | same placement | yes | 10 / 10 | 11 / 43 | kept L3650 `fence.proxy.async.shared::cta` [slot:i] | L3650 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| tca | pf_wi | optimize | relaxed | relaxed, strict, defensive | cheaper | yes | 10 / 330 | 11 / 363 | kept L5253 `fence.proxy.async.shared::cta` [slot:i] | L5253 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept; L6051 `fence.proxy.async.shared::cta` [slot:w]: pair removed, whole removed |
| tca | none | repair | relaxed | — | equivalent | yes | 10 / 10 | 10 / 0 | before L479 `tcgen05.mma.cta_group::1.kind::f16` [mma] | — |
| tca | pf_w | optimize | strict | relaxed, strict | same placement | yes | 320 / 320 | 322 / 353 | kept L2837 `fence.proxy.async.shared::cta` [slot:w] | L2837 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| tca | pf_i | optimize | strict | relaxed | hand not meant for this reading | yes | 320 / 10 | 322 / 43 | before L4447 `bar.sync` [bar:hw] | L3650 `fence.proxy.async.shared::cta` [slot:i]: pair moved, whole moved |
| tca | pf_wi | optimize | strict | relaxed, strict, defensive | cheaper | yes | 320 / 330 | 322 / 363 | kept L6051 `fence.proxy.async.shared::cta` [slot:w] | L5253 `fence.proxy.async.shared::cta` [slot:i]: pair removed, whole moved; L6051 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| tca | none | repair | strict | — | same placement | yes | 320 / 320 | 321 / 0 | before L1241 `bar.sync` [bar:hw] | — |
| tca | pf_w | optimize | defensive | relaxed, strict | hand not meant for this reading | yes | 330 / 320 | 364 / 353 | kept L2837 `fence.proxy.async.shared::cta` [slot:w]; before L2074 `tcgen05.mma.cta_group::1.kind::f16` [mma] | L2837 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| tca | pf_i | optimize | defensive | relaxed | hand not meant for this reading | yes | 330 / 10 | 364 / 43 | kept L3650 `fence.proxy.async.shared::cta` [slot:i]; before L4447 `bar.sync` [bar:hw] | L3650 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept |
| tca | pf_wi | optimize | defensive | relaxed, strict, defensive | same placement | yes | 330 / 330 | 364 / 363 | kept L5253 `fence.proxy.async.shared::cta` [slot:i]; L6051 `fence.proxy.async.shared::cta` [slot:w] | L5253 `fence.proxy.async.shared::cta` [slot:i]: pair kept, whole kept; L6051 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| tca | none | repair | defensive | — | equivalent | yes | 330 / 330 | 363 / 0 | before L479 `tcgen05.mma.cta_group::1.kind::f16` [mma]; before L1241 `bar.sync` [bar:hw] | — |
| tca | pf_w | optimize | strict-unweighted | relaxed, strict | same placement | yes | 320 / 320 | 322 / 353 | kept L2837 `fence.proxy.async.shared::cta` [slot:w] | L2837 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| tca | pf_i | optimize | strict-unweighted | relaxed | hand not meant for this reading | yes | 320 / 10 | 322 / 43 | before L4447 `bar.sync` [bar:hw] | L3650 `fence.proxy.async.shared::cta` [slot:i]: pair moved, whole moved |
| tca | pf_wi | optimize | strict-unweighted | relaxed, strict, defensive | cheaper | yes | 320 / 330 | 322 / 363 | kept L6051 `fence.proxy.async.shared::cta` [slot:w] | L5253 `fence.proxy.async.shared::cta` [slot:i]: pair removed, whole moved; L6051 `fence.proxy.async.shared::cta` [slot:w]: pair kept, whole kept |
| tca | none | repair | strict-unweighted | — | same placement | yes | 320 / 320 | 321 / 0 | before L1241 `bar.sync` [bar:hw] | — |

## Pinned fences

Fences that optimize keeps whatever the cut, with the reason (whole-entry runs, one line per fence and reason; modes agree).

| arch | entry | fence | reason |
|---|---|---|---|
| sm_90a | tl_cld__pfc_w | L1260 `fence.proxy.async.shared::cluster` [slot:w] | .shared::cluster |
| sm_90a | tl_cld__cta_w | L1981 `fence.proxy.async.shared::cta` [slot:w] | cluster-scope route |
| sm_90a | tl_cld__pf_i | L2830 `fence.proxy.async.shared::cta` [slot:i] | cluster-scope route |
| sm_90a | tl_corw__pf_cta | L827 `fence.proxy.async.shared::cta` [init] | mbarrier.init neighbour |
| sm_90a | tl_corw_lat__pf_cta | L7367 `fence.proxy.async.shared::cta` [init] | mbarrier.init neighbour |
| sm_90a | tl_cowr__pf_cta | L746 `fence.proxy.async.shared::cta` [init] | mbarrier.init neighbour |
| sm_90a | tl_cowr__pf_all | L1381 `fence.proxy.async.shared::cta` [init] | mbarrier.init neighbour |
| sm_90a | tl_cowr__pf_all | L1693 `fence.proxy.async` [slot:w] | unqualified (kept whole) |
| sm_90a | tl_cowr_lat__pf_cta | L10303 `fence.proxy.async.shared::cta` [init] | mbarrier.init neighbour |
| sm_90a | tl_gla__glob_w | L1271 `fence.proxy.async.shared::cta` [init] | mbarrier.init neighbour |
| sm_90a | tl_gla__glob_w | L1511 `fence.proxy.async.global` [slot:w] | .global |
| sm_90a | tl_gla__glob_i | L2377 `fence.proxy.async.shared::cta` [init] | mbarrier.init neighbour |
| sm_90a | tl_gla__glob_i | L2746 `fence.proxy.async.global` [slot:i] | .global |
| sm_90a | tl_gla__cta_i | L3483 `fence.proxy.async.shared::cta` [init] | mbarrier.init neighbour |
| sm_90a | tl_gla__cta_w | L4589 `fence.proxy.async.shared::cta` [init] | mbarrier.init neighbour |
| sm_90a | tl_war__uni | L5216 `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster` [slot:r] | one-way |
| sm_90a | tl_war__uni | L5442 `fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster` [slot:p] | one-way |
| sm_90a | tl_war_lat__uni | L30800 `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster` [slot:r] | one-way |
| sm_90a | tl_war_lat__uni | L31064 `fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster` [slot:p] | one-way |
| sm_100a | tl_cld__pfc_w | L1315 `fence.proxy.async.shared::cluster` [slot:w] | .shared::cluster |
| sm_100a | tl_cld__cta_w | L2080 `fence.proxy.async.shared::cta` [slot:w] | cluster-scope route |
| sm_100a | tl_cld__pf_i | L2988 `fence.proxy.async.shared::cta` [slot:i] | cluster-scope route |
| sm_100a | tl_corw__pf_cta | L923 `fence.proxy.async.shared::cta` [init] | mbarrier.init neighbour |
| sm_100a | tl_corw_lat__pf_cta | L8271 `fence.proxy.async.shared::cta` [init] | mbarrier.init neighbour |
| sm_100a | tl_cowr__pf_cta | L906 `fence.proxy.async.shared::cta` [init] | mbarrier.init neighbour |
| sm_100a | tl_cowr__pf_all | L1635 `fence.proxy.async.shared::cta` [init] | mbarrier.init neighbour |
| sm_100a | tl_cowr__pf_all | L2117 `fence.proxy.async` [slot:w] | unqualified (kept whole) |
| sm_100a | tl_cowr_lat__pf_cta | L11903 `fence.proxy.async.shared::cta` [init] | mbarrier.init neighbour |
| sm_100a | tl_gla__glob_w | L1484 `fence.proxy.async.shared::cta` [init] | mbarrier.init neighbour |
| sm_100a | tl_gla__glob_w | L1708 `fence.proxy.async.global` [slot:w] | .global |
| sm_100a | tl_gla__glob_i | L2720 `fence.proxy.async.shared::cta` [init] | mbarrier.init neighbour |
| sm_100a | tl_gla__glob_i | L3080 `fence.proxy.async.global` [slot:i] | .global |
| sm_100a | tl_gla__cta_i | L3956 `fence.proxy.async.shared::cta` [init] | mbarrier.init neighbour |
| sm_100a | tl_gla__cta_w | L5192 `fence.proxy.async.shared::cta` [init] | mbarrier.init neighbour |
| sm_100a | tl_war__uni | L6424 `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster` [slot:r] | one-way |
| sm_100a | tl_war__uni | L6698 `fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster` [slot:p] | one-way |
| sm_100a | tl_war_lat__uni | L35999 `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster` [slot:r] | one-way |
| sm_100a | tl_war_lat__uni | L36317 `fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster` [slot:p] | one-way |

## The F4 split, documented only (not in the hardware set)

The hardware cubins keep unqualified fences whole (`keep_unqualified=True`), so `cowr/pf_all` is *not comparable* above. This row shows what the F4 split would ship. The SASS position check is report only here.

| arch | entry | mode | split | diff | rerun | ptxas | SASS position (report only) |
|---|---|---|---|---|---|---|---|
| sm_90a | tl_cowr__pf_all | relaxed | L1693 `fence.proxy.async` [slot:w] | ok | ok | ok | tl_cowr__pf_all: memory/sync order differs beyond fence pairs: from op 28, input has 0 ops [], output has 1 [FENCE.VIEW.ASYNC.G @0x13d0] (+1 more difference(s)); tl_cowr__pf_all: 1 pairs inserted, expected 0 |
| sm_100a | tl_cowr__pf_all | relaxed | L2117 `fence.proxy.async` [slot:w] | ok | ok | ok | tl_cowr__pf_all: memory/sync order differs beyond fence pairs: from op 32, input has 0 ops [], output has 1 [FENCE.VIEW.ASYNC.G @0x1910] (+1 more difference(s)); tl_cowr__pf_all: 1 pairs inserted, expected 0 |

## How the hardware litmus study uses these

**How the CPSC 521 runner takes kernels.** `runner/run.py` loads `build/<arch>/<stem>.cubin` with `cuModuleLoadData` and looks each arm's kernel up by name: a config entry lists `cubins` (`["util", "<stem>"]`) and `arms` (`{"row": "pf_w"}`), and the row's `kernel` (`tl_<family>__<row>`) comes from `build/registry.json` (`--build-root` moves the whole tree). It does not read PTX. `runpod/client.py` bundles `build/<arch>/*.cubin`, or with `--frozen` the archived cubins of `configs/frozen/cubins` (checked against `MANIFEST.json`). Before a submit it runs a SASS gate: every litmus cubin needs a passing entry, keyed by its SHA-256, in `build/sass_check.json` (made by `scripts/sass_check.py`). `--force` is allowed only for util/smoke/selftest configs.

**What is here.** One cubin per (file, arch, mode, operation), gzipped: `results/litmus-replace/<mode>.<operation>/<arch>/<stem>.cubin.gz`, with its PTX next to it. Entry names are unchanged, so a cubin drops in as `build/<arch>/<stem>.cubin` and the existing configs run it. An `optimize` cubin holds fencecut's re-placement of every hand row and the original baseline (the stale control). A `repair` cubin holds the repaired baseline and the original hand rows (the hand-fenced reference). `manifest.json` maps each cubin to its tests, rows, mode and operation, with the SHA-256 of the uncompressed file. `results/litmus-replace/input/<arch>/<stem>.cubin.gz` is the unmodified build; its SASS equals the tma-litmus build for every function (A/A table below), so the swap changes only the fences.

**Steps for the hardware runs** (not done by this script, which uses no GPU):
1. Make a bundle: a copy of the tma-litmus `runner/`, its `build/registry.json`, `build/<arch>/util.cubin`, and the chosen cubin unzipped to `build/<arch>/<stem>.cubin`.
2. Take the frozen stress config of the family (`configs/frozen/confirm_*` or `gate_*`) and keep its context and knobs. Replace the arms with `none` and the re-placed rows (optimize cubin), or the repaired `none` and the hand rows (repair cubin). Give fresh seeds (the frozen seed registry refuses reuse).
3. The SASS gate. `scripts/sass_check.py` checks each fenced row's fence in its slot (`expect_dep`). A fencecut fence that moved to another slot (see the notable rows) will fail that rule although it is correct. Two options:
   - (a) the 578A client with a bundle: `fencecut/runpod/client.py run --bundle ... -- python3 -m runner.run --config cfg.json --build-root build`. It has no SASS gate; the fence positions are checked with `fencecut.sasspos` instead (done here: the SASS position column);
   - (b) a fencecut exemption in the CPSC 521 `sass_check.py` (rows re-placed by fencecut checked by position, not by slot), then the CPSC 521 client as usual.
   The `cowr` cubins here keep `pf_all`'s unqualified fence whole; the F4-split cubin under `f4-split/` is documentation only and is not listed in the manifest's hardware set.
4. Required result: stale outcomes on the baseline arm, 0/N on every fencecut arm, with Clopper–Pearson intervals. Record the GPU UUID per job.

## Input builds (A/A)

The corpus PTX assembled with the producer's ptxas flags, against the tma-litmus build (`cuobjdump -sass`, per function).

| file | arch | functions | identical SASS | differ |
|---|---|---|---|---|
| cld | sm_100a | 9 | 9 | — |
| cld | sm_90a | 9 | 9 | — |
| corw | sm_100a | 16 | 16 | — |
| corw | sm_90a | 16 | 16 | — |
| cowr | sm_100a | 24 | 24 | — |
| cowr | sm_90a | 24 | 24 | — |
| gla | sm_100a | 8 | 8 | — |
| gla | sm_90a | 8 | 8 | — |
| mpa_ca_mbar | sm_100a | 5 | 5 | — |
| mpa_ca_mbar | sm_90a | 5 | 5 | — |
| mpa_ca | sm_100a | 25 | 25 | — |
| mpa_ca | sm_90a | 25 | 25 | — |
| mpa_t | sm_100a | 9 | 9 | — |
| mpa_t | sm_90a | 9 | 9 | — |
| mpa | sm_100a | 48 | 48 | — |
| mpa | sm_90a | 48 | 48 | — |
| mpx | sm_100a | 9 | 9 | — |
| mpx | sm_90a | 9 | 9 | — |
| tca | sm_100a | 9 | 9 | — |
| war | sm_100a | 25 | 25 | — |
| war | sm_90a | 25 | 25 | — |
| wga | sm_90a | 9 | 9 | — |

## Families left out

neg_hoist (negative fixture), neg_extra_store (negative fixture), neg_init_in_loop (negative fixture), neg_alu_item (negative fixture), mpc (async->generic test), mpc_lat (async->generic test), srcr (async->generic test), mpg (async->generic test), neg_ca_5x (negative fixture), neg_ca_16 (negative fixture), neg_ca_16s (negative fixture), neg_ca_17 (negative fixture), neg_ca_17_arrive (negative fixture), neg_ca_ptx (negative fixture)

