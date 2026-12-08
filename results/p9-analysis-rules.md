# P9 analysis rules (definitional resolutions)

*30 rules. They are the choices `eval/p9_timing.py` makes where `hw/p9/README.md` §6, `personal/p9-plan.md` and `results/p9-prereg.md` leave room. Each threshold is a key of `results/p9-prereg-config.json` (named in brackets, with its current value); the prereg freezes that file and this one by sha256. Written 2026-12-06 (wave 1, agent D); rewritten the same day after the Fable 5.2 prereg review (M1, M3–M6, S1–S3, S6, S7) and its confirmation pass (MF1–MF4, SF1, SF3).*

**Primary verdicts** are rules 22 (experiment R), 23 (experiment F) and 25 (dose). Everything in rules 24 and 26 is descriptive and never a verdict.

## Input

1. **Command line.** `eval/p9_timing.py RAW_DIR... [--manifest] [--config | --prereg-config] [--out PREFIX] [--plots-dir] [--plots]` writes `PREFIX.json`, `PREFIX.md` and the plot CSVs. If `--out` is given and `--plots-dir` is not, plots go to `<dirname(PREFIX)>/p9-plots/`; with neither, to `results/p9-plots/`. `--predictions` writes the pre-registered predictions (rule 29) from the manifest and config alone.

2. **Rounds and batches.** Primer batches (`primer: true` or `pos < 0`) and round 0 are dropped. A pair (i, j) uses only rounds that contain both. A pair with fewer than `min_rounds` (100) such rounds gets no median, interval or verdict.

3. **Interval.** For the median over rounds of a per-round quantity (a ratio t_i,r ÷ t_j,r, a Δt, or ρ_dose), the interval is CPSC 521 `p6_cost.py`'s binomial order-statistic interval: [x_(j), x_(n−j+1)] with P(Bin(n, ½) ≤ j−1) ≤ α/2. Here α = 1 − `ci_level` (0.99). It is distribution-free. Below n = 9 the interval is [min, max].

4. **env.json is read tolerantly**, because its key names are not frozen. The reader takes:
   - the first key containing "uuid";
   - a `name`/`gpu_name`/`gpu` value that contains NVIDIA, H100, B200 or GPU. This is the GPU product name, printed per job;
   - `sm_count` (or `multiprocessor_count`);
   - any key that contains "max", "sm" and "clock". A value above 100000 is read as kHz.

   The GPU model is H100 or B200, taken from the product name or else from the arch.

5. **Clock during a case.** The smi.csv mean SM clock is averaged over the case's window. The window comes from run_job's `window` record (`start_utc`, `end_utc`) if there is one; otherwise from an optional `start_utc` in the case record plus `elapsed_s`. If neither exists, the whole job's mean is used and the output says `smi_window: job`.

6. **Shape key.** The shape key is the middle part of the case name (`kernel/shape/seed`); if the name has no such part, the record's `shape` joined with `x`. A manifest `models` dict with a single shape is used for any shape.

7. **Units per launch.** The first source that gives a value is used:
   1. the manifest kernel's `units_per_launch[shape]`;
   2. the config's `units_per_launch[kernel][shape]`;
   3. for the GEMMs, ceil(M/tm)·ceil(N/tn) from `tile_mn` (128×128, which equals P7's `tiles`);
   4. `tiles` from the P7 profile named by the manifest's `models[shape].profile`, trying the baseline's entry first. This is P7's unit: CTAs for attention and TileLang, output tiles for Triton matmuls, CTA-iterations for Figure 2.

   Without any of these, Δt is reported per launch. Per-unit columns are labelled with the kernel's manifest `unit`.

8. **Cost columns.**
   - Δns per unit = (t_i − t_baseline) per launch (batch ms ÷ L), divided by units per launch: the median over rounds.
   - Cycles per fence round = Δns per unit × clock × `sm_count` ÷ Δrounds: the extra cycles each SM spends per unit, assuming the units are spread evenly over all SMs (`cycles_scale: per-sm`). It is reported at both the env.json maximum SM clock and the smi.csv mean clock, and only when Δrounds ≠ 0.

## Noise, resolution and replication

9. **δ.** dev(c) = max(|lo − 1|, |hi − 1|) of control c's ratio-to-baseline interval. δ(job, case) = max(`delta_floor` (0.003), dev(c) for each c in `delta_controls` present). The `delta_controls` are `aa`, `cold1`, `cold2` and `cold4`, which are copies or padding of the kernel's baseline.
   - A δ control that failed its output check (rule 17) leaves δ. This is flagged loudly: a bold flag on the case and a warning at the top of the report.
   - The case is flagged when no control is present.
   - `native` is flagged when its interval reaches outside [1 − δ, 1 + δ]. The flag has no other effect.
   - The case is "too noisy" when δ > `delta_ceiling` (0.02).

10. **δ that contains fences (M5).** For each (kernel, shape), N = the largest manifest `count` of a δ control minus the baseline's count, over the controls the manifest lists. If N > 0 the case is marked "δ contains fences (≤ N per unit)" (a † in the time table), and the report header lists those kernels. δ itself is unchanged for claims (conservative). On these cases:
    - a placement without a claim that no unit resolves is worded "not resolved against a δ that itself contains up to N fence executions per unit; no statement that placement does not matter" (rule 21 covers pairs some unit resolves);
    - cold1/2/4 against the baseline are reported as a descriptive dose line (added fences per unit, per-UUID ratio, Δns per unit).

11. **Resolved.** A pair is resolved with sign + (i slower) if lo > 1 + δ, and with sign − (i faster) if hi < 1 − δ. Both inequalities are strict.

12. **D5 replication.** Within one GPU model, a claim of sign s needs:
    - at least `h100_min_uuids` (2) H100 UUIDs, or `b200_min_uuids` (2) B200 UUIDs, whose verdict is s;
    - no UUID whose verdict is the opposite sign;
    - no UUID in conflict.

13. **Duplicated UUIDs** (`duplicate_uuid_rule: all-jobs-agree`). A UUID that ran several jobs counts once:
    - its verdict is a sign only if every one of its jobs resolves that sign;
    - jobs resolving opposite signs make it a "conflict", which blocks a claim either way;
    - anything else makes it unresolved.

    Duplicated UUIDs are listed, and "counted once" is noted, only when the jobs share a case; jobs on one GPU with disjoint cases (main-G and main-T) are listed as same-GPU jobs. The same all-jobs-agree rule combines a UUID's jobs in rules 22, 23 and 25.

14. **Too-noisy cases.** A too-noisy (job, case) gives no verdict to D5 or to rules 22, 23 and 25: it counts neither for nor against (`too_noisy_counts_in_d5: false`). It is also left out of the geomeans (`geomean_exclude_too_noisy: true`). It is listed in both places.

15. **Layout guard (S2).** A D5 claim of sign s is *marginal* unless at least the GPU model's min-UUIDs (rule 12) of the UUIDs resolving s have |median − 1| ≥ `marginal_factor` (2) × δ on every one of their jobs. A marginal claim stays a claim; its wording adds "marginal (may be layout)", and the ordinal table marks its D5 column "m".

16. **Host time (S6).** A batch's enqueue fraction is enqueue_ms ÷ ms.
    - A case is **host-bound** when the median enqueue fraction over its counted batches is ≥ `host_bound_frac` (0.8) (`host_bound_rule: median`; `any` is the alternative). If any unit of a (GPU model, case) is host-bound, every pair of that case gets no D5 claim, every variant is worded "host-bound (no claim)", and the case leaves the geomeans.
    - A case that is not host-bound but has a median enqueue fraction ≥ `host_influenced_frac` (0.5) is **host-influenced**: claims are allowed, and the wording adds "host-influenced".
    - The count of batches above `host_bound_frac` and the median fraction are always reported.

17. **Output checks (D8).** A failed check with `expect: exact` excludes that (kernel, variant) everywhere: every job, shape and phase. The variant is identified by its canonical manifest name, so a failure recorded under an alias excludes the merged variant. The record's own `expect` decides whether a failure counts; `stripped` (`any`) is kept as the anchor. If the baseline fails, the case has no usable baseline.

18. **Per-kernel baseline.** The kernel's manifest `baseline` field (Figure 2 sm_90a: `none`) replaces the config's `baseline` (`shipped`) everywhere for that kernel: ratios, pairs, δ, Δt, model differences, labels, geomeans, wording and plots. Controls missing from the manifest (`aa`, `native`) take the baseline's model costs.

## Classes and wording

19. **SASS classes.** A variant's class is its manifest `clean_sass.class`:
    - `clean`: the instruction stream equals the baseline's apart from the fences (scheduling-control fields may differ). It is printed "instruction stream equal", never "fence-only";
    - `local`: only the order changed, apart from the edit's own instructions;
    - `rename`: the same instruction multiset after canonicalising register and predicate names, with at most 16 renamed instructions;
    - `unclean`: anything else.

    Old manifests without `class` map `stream: true` to clean and `stream: false` to unclean. A placement, anchor or dose variant that a loaded manifest does not list is `unknown`: never scored or claimed, worded "not in the manifest (no claim)". Controls without an entry have no class.

20. **Scoring set.** The scoring set is the correct placements whose class is in `scoring_classes` (clean, local, rename), plus the anchor. It feeds rules 22–24 and the dose fits. Dose variants outside `scoring_classes` are left out of the fits and ρ_dose, and listed. Placements outside it go to the separate block of the time table. Rules 22 and 23 are also computed with only `sensitivity_scoring_classes` (clean) scored, and reported beside the main verdict as a sensitivity (S1).

21. **Wording (D7).** For a non-baseline variant, in this order:
    - in a host-bound case: "host-bound (no claim)";
    - the anchor: "anchor: faster (not a speedup)" or "anchor: slower"; controls and dose variants: only "faster" or "slower";
    - a placement that failed a check: "excluded (failed check)";
    - a D5 claim on a correct placement whose class is in `claim_classes` (clean, local, rename): "speedup (D5; <class>)" or "slowdown (D5; <class>)", e.g. "speedup (D5; local)";
    - a D5 claim of any other class: "faster/slower, codegen changed (<class>; not attributed to fences)";
    - no claim (MF2), for placements and the anchor (prefixed "anchor: "):
      - fewer distinct UUIDs than the GPU model's min-UUIDs (rule 12): "single-GPU, no D5 claims";
      - else, if some job resolves the pair: "resolved on k of n UUIDs, not replicated (no D5 claim)", with k the UUIDs having a resolving job and n the distinct UUIDs;
      - else (no unit resolves it): "no resolved difference", or rule 10's wording when δ contains fences.

    Rule 15 appends ", marginal (may be layout)" to a marginal claim, and rule 16 appends "; host-influenced".

## Verdicts

22. **Experiment R: the anchor-calibrated quantitative verdict (M1).** Per H100 UUID (`score_gpu_models`), for each kernel in `k64_shapes` (coop_c1, pingpong_c1) and its K = 64 shapes. Config `r_verdict`: anchor `stripped`, reference `shipped`, models count and rounds, `min_uuids` 2, `min_shapes` 2, `uninformative_shapes` 2.
    1. **f per job:** f = 1 − median over rounds of t_anchor,r ÷ t_reference,r, with interval [1 − hi, 1 − lo] from that median's interval.
    2. **Prediction:** ρ_m(i) = 1 + f · (c_i ÷ c_reference − 1), with c from the manifest `models[shape]`. ρ is linear in f, so f's interval is carried into ρ's by its endpoints: [1 + min(k·f_lo, k·f_hi), 1 + max(k·f_lo, k·f_hi)] with k = c_i ÷ c_reference − 1, and f's median gives ρ's point value. **f's interval is first widened by ±δ of that job (the anchor is a cubin with its own layout effect), then carried into ρ's through its endpoints** (MF1): with f_w = [f_lo − δ, f_hi + δ], ρ's interval is [1 + min(k·f_w,lo, k·f_w,hi), 1 + max(…)]. The table shows the raw f interval. The intervals are each 99 %; no joint correction is made.
    3. **Consistency:** placement i is every correct scoring-set placement other than the anchor and the reference. On a job, i is *consistent* with m if [lo − δ, hi + δ] of its measured ratio t_i ÷ t_reference meets ρ_m(i)'s interval, and *inconsistent* otherwise. An inconsistency that disappears when the measured interval is widened by ±`marginal_factor` (2) × δ is *marginally inconsistent* (SF1); it counts as inconsistent. A UUID is consistent (inconsistent) only if all its jobs are (rule 13); otherwise it is "mixed" and counts for neither.
    4. **Informative shapes:** a shape is *informative* only if the anchor is D5-resolved faster than the reference there (rule 12 on the pair anchor/reference). If ≥ `uninformative_shapes` (2) of the K = 64 shapes are uninformative (a shape without data counts as uninformative), R on that kernel is *uninformative* for every model.
    5. **Holds:** m *holds* on a kernel if every scored placement is consistent on ≥ `min_uuids` (2) UUIDs at ≥ `min_shapes` (2) informative K = 64 shapes, and inconsistent on ≥ 2 UUIDs at none of them. Otherwise m *fails*; if m would hold with every marginally inconsistent job counted as consistent, it is worded "fails, marginal (may be layout)" (SF1), which is still a failure. A placement with a null model value is left out of that model's verdict and listed. With no scored placement at any verdict shape (e.g. fig2 under the clean-only set), every model and the summary are "no data" (SF3).
    6. **Not discriminated:** if more than one main model (`r_verdict.models`) holds, each of them is reported "not discriminated", and so is the kernel.
    7. Per model the report gives holds / fails / not discriminated / uninformative, a kernel summary, and a per-shape, per-placement table (f per UUID, ρ_m, measured, consistent?). `rounds_producer1` (`sensitivity_models`) is reported beside, never part of rule 6.
    8. **Descriptive shapes:** at `r_verdict.descriptive_shapes` (2048×2048×2048 and 1024×2048×1024) the same table is computed and reported. It carries no verdict.

23. **Experiment F: the same verdict on Figure 2 (S7).** `f_scoring`: fig2.sm_90a at it64_rare0, it64_rare4 and it64_rare64, on H100, anchor `none` (fig2's baseline), reference `rr`. The rule is rule 22 with the ratios taken against the anchor:
    - f_rr = median(t_rr ÷ t_none) − 1, with interval [lo − 1, hi − 1], widened by ±δ of that job before it is carried into ρ (MF1; `rr` is a cubin with its own layout effect);
    - ρ_m(i) = 1 + f_rr · c_i ÷ c_rr, and the measured ratio is t_i ÷ t_none;
    - a shape is uninformative unless `rr` is D5-resolved slower than `none`.

    Both rules are the linear model t_i = t_anchor + β·c_i (the anchor's cost is 0), calibrated by the measured gap between anchor and reference. F's verdicts are reported in their own section and never mixed into R's.

24. **The ordinal pair table (descriptive).** For R and F, every pair of the scoring set, per shape and model (`models` + `sensitivity_models`), including `static`:
    - **Prediction:** the costs c_i, c_j give a direction when max/min ≥ `tie_band` (1.25; exactly 1.25 counts as a direction), otherwise a predicted tie. A zero against a non-zero cost is directional; 0 against 0 is a tie; a null cost gives no prediction. The predicted sign is + when c_i > c_j.
    - **Classes:** a directional prediction is *concordant* if the D5 claim has the predicted sign, *discordant* if it has the opposite sign, and *unresolved* otherwise. A predicted tie is **tie violated** if the pair has a D5 claim, *tie-inconsistent* if some unit resolves it without a claim, and *tie-consistent* otherwise.
    - **Null vs predicted effect:** a directional pair is marked when its interval lies inside [1 − δ, 1 + δ] on ≥ the GPU model's min-UUIDs (every job of each), while the calibrated model of rule 22/23 predicts |ρ_m(i) ÷ ρ_m(j) − 1| ≥ `r_verdict.null_effect_factor` (2) × δ on those jobs (ρ at f's median).
    - **The plan's ordinal "holds" rule** is kept as a descriptive summary: no discordant pair (`holds_discordant_scope: all` shapes; F: its own shapes) and ≥ `holds_min_concordant_frac` (½) of the directional pairs at the verdict shapes concordant; "vacuous" without a directional pair.

25. **The dose verdict, ρ_dose (M6).** On `dose.kernel` (coop_c1) at `dose.shapes` (4096×4096×64, 8192×4096×64), per job, `dose.rho`:
    - ρ_dose,r = [t_da2,r − t_da1,r] ÷ [t_dc8,r − t_dc1,r] for every round r that has all four (the baseline cancels). A round whose denominator is exactly 0 is dropped; the count of rounds with a denominator ≤ 0 is reported.
    - ρ_dose is the median over rounds, with the order-statistic interval of rule 3. This estimator is used, not a ratio of medians with a delta-method interval, because it needs no distributional assumption. On coop_c1 at K = 64 the denominator adds 28 fence rounds per tile (tens of percent of the tile's time) against a per-batch noise of about 0.3 %, so each round's ratio is well defined. ρ_dose is *defined* only if the per-round denominator's own interval lies above 0. A job is *measured* when it has all four variants with ≥ `min_rounds` rounds.
    - A job's band is the first band of `dose.rho.bands` that contains ρ_dose's whole interval: "per warp-execution" ⊂ [0.57, 2.3], "per round" ⊂ [0.07, 0.29]. Otherwise the band is "neither". count predicts 32/28 = 1.14 and rounds predicts 4/28 = 0.14.
    - A band is replicated at a shape when ≥ 2 of 3 UUIDs (the GPU model's min-UUIDs) agree on it and none gives the other band. The jobs of a UUID must agree: a UUID with one too-noisy job and one banded job is "mixed" and does not vote; a UUID whose jobs are all too noisy is "noisy" and does not vote.
    - The verdict is a band replicated at every dose shape; otherwise it is "neither", with the reason: the interval lies in neither band at every shape; or ρ_dose is undefined ("ρ_dose undefined: Δt(dc8) − Δt(dc1) not above 0", with each such job's denominator interval in ns per unit); or no band is replicated at every shape.
    - The verdict is "no data" only when no job of the GPU model is measured (MF3).

## Descriptive outputs

26. **Dose fits and comparisons (descriptive).**
    - y_v,r = Δt of dose variant v over the baseline in round r (ns per unit). x = the variant's model value minus the baseline's, for count or rounds.
    - Per arm and round, the slope is Σxy ÷ Σx² (through the origin). Within one arm count and rounds are proportional, so their slopes differ only by scale. The combined fit is per-round least squares of y on (Δrounds, Δcount) over all arms. Each slope is reported as its median over rounds with the `ci_level` interval. Cycles = slope × clock × `sm_count`.
    - Each scored placement's Δt is predicted per round from arm `dose.predict.count` (b)'s count slope, from arm `dose.predict.rounds` (a)'s rounds slope, and from the combined fit, on the same rounds. "Agrees" means the interval of measured − predicted contains 0.
    - The `dose.comparisons` report the time ratio i/j and the per-round Δt difference. `da1`/`db8`, `da2`/`db16` and `da4`/`db32` are named "count-matched, side differs" (warps and side both change). Also listed: `da1`/`dc8` (same side, count 64 = 64), `da2`/`da1`, `dc8`/`dc1` and `db8`/`db1`.
    - The side comparison `dose.rho_side` = [Δt(db8) − Δt(db1)] ÷ [Δt(dc8) − Δt(dc1)] is computed like ρ_dose, without bands.

27. **Geomeans (D12, M4).**
    - Each kernel uses one shape, `geomean_shape[kernel]`; kernels without one are left out and listed. Too-noisy (job, case)s are left out and listed. A (GPU model, case) with any host-bound job leaves the geomeans entirely: every job of it, in both the changed and the identical counts, with one note per case (MF4).
    - A kernel's value is the geometric mean over the GPU model's distinct UUIDs of the per-UUID median ratio to the baseline. Jobs on one UUID are geometric-meaned first. There is no bootstrap.
    - **Groups** are operation + mode, plus "(profiled)" for `por`/`pos` or a non-null `train`. A variant counts in its own group and in each of its aliases' groups (P6 codes). A `por`/`pos` alias takes its entry's operation (repair stays repair). On an entry without an operation (shipped), it takes the operation of the kernel's first entry that is named `por`/`pos` or carries one as an alias and has an operation; failing that, P6's optimize.
    - **Headline** groups, per GPU model, are `geomean_headline` ("optimize relaxed", "repair relaxed"). Every other group is secondary.
    - Every group's geomean is over the kernels whose SASS differs from the baseline, shown as "n changed / n identical". Kernels where the group's placement is the baseline (one of the baseline's aliases) are listed, not averaged in at 1.0.
    - The primary set (placements of `geomean_classes`: clean, local, rename) and "incl. codegen-changed" (every correct placement) are shown side by side. The min–max over kernels is given.

28. **A/A by position.** A/A by position is the aa ÷ baseline ratio split by whether aa ran before or after the baseline in the round. It comes with a position effect: for each position, the median of t ÷ (that variant's median t in the case).

29. **Pre-registered predictions (`--predictions`).** From the manifest and config alone:
    - For R (all 5 shapes: the K = 64 verdict shapes and the descriptive shapes) and F, per model in `r_verdict.models` + `sensitivity_models`: each scored placement's k_m(i) (rule 22/23). At R's verdict shapes, ρ_m(i) is also shown at `r_verdict.prior_f` (0.06, the P6 prior; illustrative only, since f comes from the data).
    - The ordinal table of rule 24: values per scored variant, order cheapest first, and every pair's cost ratio and prediction. A pair is *discriminating* when at least two of the main `models` make different predictions; models with no prediction are ignored.
    - The dose comparisons: each model's Δmodel_i ÷ Δmodel_j (Δ against the baseline); ρ_dose's prediction per model and its band.
    - Null model values are listed as "no prediction".

30. **Plots.**
    - Plot A shows the 6 main placements of `results/p7-plots/p7-plot-a.csv`, with zeros drawn at 0.1.
    - Plot B uses each kernel's `geomean_shape` (else its first timed shape) and shows only correct placements of a scoring class. A D5 claim is labelled with its class and "marginal" when rule 15 applies; host-bound cases carry no claim label.
    - Plot C pools UUIDs: the median of the per-job medians, with bars from the lowest to the highest interval bound.
