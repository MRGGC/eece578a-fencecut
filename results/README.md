# results/

Every table, figure and note behind fencecut's evaluation. `reproduce.sh` regenerates the generated files
(see `./reproduce.sh --list`). The files marked *hand* are notes written by hand and are not regenerated.
Files marked † are large and not tracked; they appear once their stage has run.

## Where to start

| Question | Read first | Then |
|---|---|---|
| What was found, in short? | the five `summary-*.md` files below | |
| Is fencecut's output correct? | `summary-hw-correctness.md` *(hand)* | `place-table.md`, `litmus-hw.md`, `production-hw.md` |
| Does the checker find real missing fences? | `summary-known-bugs.md` *(hand)* | `known-bugs-*`, `bughunt.md`, `checker-triage.md` |
| Does the minimum cut save fences? | `count-study.md` | `worked-examples.md` *(hand)*, `place-table.md` |
| Do profiled weights work as predicted? | `summary-profiled.md` *(hand)* | `profiled-*` |
| Does it save time on H100 and B200? | `summary-timing.md` *(hand)* | `timing.md`, `timing-plots/` |
| Are the new bug candidates real? | `summary-candidates.md` *(hand)* | `candidates-*`, `candidate-reports/` |

## The studies and their files

**Static evaluation (no GPU), stage `static`.**
- `corpus-inventory.{txt,json}`: the corpus, 872 kernels in 84 PTX files.
- `graph-stats.json`†, `sites-check.json`: the graph and site gates.
- `checker.jsonl`†, `checker-signatures.json`†, `checker-summary.json`: the checker on the whole corpus. `async-generic.json`†: the async->generic warnings.
- `litmus-oracle.{md,json}`: the checker against the memory model's predictions on the litmus tests.
- `litmus-replace.{md,json}`, `litmus-replace/`: every litmus test re-placed by fencecut, with the cubins that ran on hardware (`litmus-replace/notable.md` *(hand)*: the notable rows).
- `place-summary.json`, `place.jsonl`†, `place-files.jsonl`†, `place-strict-unweighted*`†: the placer gate (every kernel x repair/optimize x mode, with ptxas and the SASS check).
- `place-table.md`: fences per kernel and mode. `count-study.{md,json}`: what each fence rule places on real code.
- `fig2_none.{dot,png}`, `worked/`, `worked-examples.md` *(hand)*: the worked examples. `place-demo/`: the placements of the demo.
- `check_ptxas.json`: the A/A check (re-assembled PTX gives the producer's SASS); stage `corpus`.

**Hardware litmus study, stage `hw`.** Do fencecut's fences suffice on hardware?
- `litmus-hw.{md,json}`, `litmus-hw-dedupe.md`, `litmus-hw-pair-twins.json`. Pre-registration: `p6a-prereg.md`.

**Production-kernel study, stage `hw`.** Do the outputs of real kernels stay correct, and are the fences needed?
- `production-hw.{md,json}`; summary `summary-hw-correctness.md` *(hand)*. Pre-registration: `p6-prereg.md`.

**Profiled-weights study, stage `profiled`.** Placement weighted by measured profiles: dynamic fence counts, and measured = predicted on hardware. Round 1 measured the profiles; round 2 ran the profiled outputs.
- `summary-profiled.md` *(hand)*; `profiled-dynamic.{md,json}`, `profiled-plots/`, `profiled-counters.md` (`profiled-counters.json`†), `profiled-hw.{md,json}` (round 2), `profiled-hw-followup.{md,json}` (the follow-up), `profiled-candidates.json`, `profiled-place.jsonl`†.
- Inputs kept under their original names: `p7-profiles/` (the profiles), `p7-kept/`, `p7-atf/`, `p7-fu/`. Pre-registration: `p7-prereg.md`.

**Known-bugs study, stage `bugs`.** The checker on 13 known bugs, before and after their fixes, and on current releases.
- `summary-known-bugs.md` *(hand)*; `known-bugs-recall.{md,json}`†, `known-bugs-recall-causes.md` *(hand)*, `known-bugs-changes-seen.md`, `known-bugs-precision.md`, `known-bugs-triage.json` and `known-bugs-triage-after.json` (hand verdicts, built by `scripts/p8_build_triage*.py`), `known-bugs-checker*`†, `known-bugs-checker-after-sites.json`, `known-bugs-torchao-hw.md` *(hand)*.
- The bug-hunt notes: `bughunt.md`, `bughunt-fa3.md`, `checker-triage.md`, `stress-*.md` *(hand)*.
- Pre-registration: `p8-prereg.md`.

**Timing study, stage `hw`.** Does the cut save time on H100 and B200?
- `summary-timing.md` *(hand)*; `timing.md` (`timing.json`†), `timing-plots/`. Pre-registration: `p9-prereg.md`, with `p9-analysis-rules.md`, `p9-predictions.{md,json}`, `p9-prereg-config.json`, `p9-variants.json` and the profiles in `p9-profiles/`.

**Bug-candidates study, stage `hw`.** Confirming the new candidates the checker found.
- `summary-candidates.md`, `candidates-static.md`, `candidates-upstream.md` *(hand)*; `candidates-score-hopper-war.md` (job J1), `candidates-score-flashinfer-pilot.md` (J2), `candidates-score-flashinfer.md` (J2 and J3); the reports `candidate-reports/` and patches `candidate-patches/` *(hand)*. Pre-registration: `p11-prereg.md`.

**GPU records.** `raw/runpod/` (unpacked from `data/raw-runpod.tar.xz`): the raw output of every job. `ledger.jsonl`: every job submitted, with its cost. `rerun/`: what `./reproduce.sh gpu` writes.

## Pre-registrations

The `*-prereg.md` files hold the predictions and analysis rules, written before the GPU runs and the held-out bugs, with the SHA-256 of every input they depend on. `eval/prereg.py verify results/p8-prereg.md` (and `p9-prereg.md`) checks those hashes; the `bugs` and `hw` stages run it. A change after the freeze is listed in the file's "Deviations" section. Apart from their Deviations sections and the path substitution described in the top-level README, they are as frozen, so they use the project's internal study numbers and the files' original names (glossary below).

## Glossary: internal study numbers

The project was built in numbered steps. The pre-registrations, the code's module names (`eval/p9_timing.py`, `scripts/p7_place.py`, `hw/p9/`, `stress/p11/`), the GPU job names (`p6a-h100-s710`, `p9-main-b200-1`) and a few frozen table headings (`# P9 timing`, `# P11 C4 ...`) still use them.

| Number | Study | Files now |
|---|---|---|
| P0–P2 | setup; PTX front end; CFG, instruction classes, synchronization | `fencecut/` |
| P3 | the checker | `checker*`, `litmus-oracle.*`, `bughunt*.md` |
| P4 | the placer and rewriter | `place*`, `litmus-replace*` |
| P5 | static evaluation | `count-study.*`, `place-table.md` |
| P6a | hardware litmus study | `litmus-hw*` |
| P6 | production-kernel study | `production-hw.*`, `summary-hw-correctness.md` |
| P7 | profiled-weights study | `profiled-*`, `summary-profiled.md` |
| P8 | known-bugs study | `known-bugs-*`, `summary-known-bugs.md` |
| P9 | timing study | `timing*`, `summary-timing.md` |
| P11 | bug-candidates study | `candidates-*`, `candidate-*/`, `summary-candidates.md` |

Inside the bug-candidates study, C3 is the Hopper WAR twin and C4 the FlashInfer candidate; J1, J2 and J3 are its three GPU jobs.

The numbers also appear in two kinds of record that are kept as written: the `source` and `checked_by` fields of
`known-bugs-triage*.json` (and the `source` column of `known-bugs-precision.md` built from them), and the job notes
in `ledger.jsonl`. In `litmus-hw-dedupe.md`, "P4 confirm" and "P7 probe" name report files of the separate
tma-litmus project (not in the snapshot under `third_party/tma-litmus/`), whose own steps were numbered the same way.

## Old file names

The pre-registrations and the raw records cite these names. Each file is the same; only its name changed.

| Original name | Name now |
|---|---|
| `p6a-litmus-hw.{md,json}` | `litmus-hw.{md,json}` |
| `p6a-dedupe.md` | `litmus-hw-dedupe.md` |
| `p6a-pair-twins.json` | `litmus-hw-pair-twins.json` |
| `p6-production-hw.{md,json}` | `production-hw.{md,json}` |
| `p6-summary.md` | `summary-hw-correctness.md` |
| `p7-summary.md` | `summary-profiled.md` |
| `p7-dynamic.{md,json}` | `profiled-dynamic.{md,json}` |
| `p7-counters.{md,json}` | `profiled-counters.{md,json}` |
| `p7-hw.{md,json}` | `profiled-hw.{md,json}` |
| `p7-fu.{md,json}` | `profiled-hw-followup.{md,json}` (the folder `p7-fu/` keeps its name) |
| `p7-plots/p7-plot-a.*`, `p7-plots/p7-fig2-crossover.*` | `profiled-plots/profiled-plot-a.*`, `profiled-plots/profiled-fig2-crossover.*` |
| `p7-r2-candidates.json` | `profiled-candidates.json` |
| `p7-place.jsonl`, `p7-place-summary.json` | `profiled-place.jsonl`, `profiled-place-summary.json` |
| `p8-summary.md` | `summary-known-bugs.md` |
| `p8-recall.{md,json}`, `p8-recall-causes.md` | `known-bugs-recall.{md,json}`, `known-bugs-recall-causes.md` |
| `p8-precision.md`, `p8-changes-seen.md`, `p8-torchao-hw.md` | `known-bugs-precision.md`, `known-bugs-changes-seen.md`, `known-bugs-torchao-hw.md` |
| `p8-triage.json`, `p8-triage-after.json`, `p8-triage-after-todo.json` | `known-bugs-triage.json`, `known-bugs-triage-after.json`, `known-bugs-triage-after-todo.json` |
| `p8-checker*.{jsonl,json}`, `p8-checker-after*.{jsonl,json}` | `known-bugs-checker*`, `known-bugs-checker-after*` |
| `p9-summary.md` | `summary-timing.md` |
| `p9-timing.{md,json}` | `timing.{md,json}` |
| `p9-plots/` | `timing-plots/` (the files inside keep their names) |
| `p11-summary.md`, `p11-static.md`, `p11-upstream.md` | `summary-candidates.md`, `candidates-static.md`, `candidates-upstream.md` |
| `p11-score-J1.md`, `p11-score-J2.md`, `p11-score-J2J3.md` | `candidates-score-hopper-war.md`, `candidates-score-flashinfer-pilot.md`, `candidates-score-flashinfer.md` |
| `p11-reports/`, `p11-patches/` | `candidate-reports/`, `candidate-patches/` |

Two consequences of the renaming:
- The frozen timing scripts default plot A's input to `p7-plots/p7-plot-a.csv`, so `eval/p9_timing.py --plots`
  would skip plot A. `reproduce.sh` draws the plots with
  `eval/p9_plots.py --p7-plot-a results/profiled-plots/profiled-plot-a.csv` instead.
- `stress/p11/flashinfer/bundle.py` reads the patch from `candidate-patches/` and records that path in the
  bundle's manifest. The shipped bundle (`data/bundles.tar.xz`), the one that ran, records
  `results/p11-patches/flashinfer_general.diff`, so a rebuilt manifest differs from it in those lines.
