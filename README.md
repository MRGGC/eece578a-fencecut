# fencecut

fencecut checks and places `fence.proxy.async` fences in PTX for NVIDIA Hopper (`sm_90a`) and Blackwell (`sm_100a`).

On these GPUs, ordinary loads and stores to shared memory (the *generic proxy*) and the asynchronous units that read and write it (TMA copies, `wgmma`, `tcgen05`: the *async proxy*) see memory through different paths. A proxy fence must order every generic access before the asynchronous operation that touches the same data. A missing fence gives stale data, rarely and silently.

fencecut reads a kernel's PTX and builds a graph of its control flow plus its synchronization (barriers, mbarriers). On that graph it does three things:
- **check:** it reports every path from a generic shared-memory access to an async operation that crosses no proxy fence;
- **repair:** it adds the cheapest set of fences that closes all such paths: a minimum cut, weighted by how often each edge runs (statically estimated, or measured with a profile);
- **optimize:** it removes the fences it owns and places them again on the minimum cut, which measures what the fence placement costs.

Each placement is checked before it is returned:
- a statement diff, to show that only fences changed;
- the checker, run again;
- ptxas;
- the fences' position in the final SASS.

There are three rules for where a fence counts:
- `strict` (the accessor rule): the fence must be in the thread that made the access;
- `issuer`: it must be in the thread that issues the async operation;
- `relaxed` (the path rule): one fence anywhere on a synchronization path from the access to the issue, in any thread of the CTA, is enough.

Every command takes the rule as `--mode` (or `--reading` for `check`).

## Quick start

Linux with a systemd user session, CUDA 13.5 (`nvcc`, `ptxas`, `cuobjdump`, `nvdisasm` on `PATH`), [uv](https://docs.astral.sh/uv/) and graphviz. No GPU is needed.

```bash
./setup.sh              # checks the tools, creates .venv, unpacks data/  (~5 min)
./reproduce.sh profiled hw   # the profiled-weight results, and every hardware table from the raw GPU data (~3 min)
./reproduce.sh          # all results, on the CPU (~2 h, at most 6 GB per step)
```

`./reproduce.sh --list` describes the stages. Each stage logs to `build/reproduce/<stage>.log` and ends with `== <stage>: done`; a failed check stops the script with a non-zero exit. `git status results/` then shows what changed: the tables come out the same, apart from generation dates, run times (and the "slowest file" lines that follow from them), absolute paths (and the hashes of the litmus cubins, which embed their source paths), and graph fingerprints, which depend on Python's hash seed. Files marked † below are large and not tracked; they appear once their stage has run.

Using the tool on one kernel:

```bash
.venv/bin/fencecut check corpus/out/tilelang/issue2634_sparse.sm_90a.ptx --reading all       # finds TileLang bug #2634
.venv/bin/fencecut repair corpus/out/tilelang/issue2634_sparse.sm_90a.ptx -o fixed.ptx --mode relaxed --verify --ptxas --sass
.venv/bin/fencecut optimize corpus/out/cutlass/gemm_sm90_coop_c1.sm_90a.ptx -o moved.ptx --mode relaxed --verify
eval/demo.sh            # the live demo: check, repair and optimize on two real kernels, with every check
```

## Results

All results are in `results/`; `results/README.md` indexes them file by file.
- `summary-*.md`: each study's claims, with the numbers behind them.
- `*-prereg.md`: the predictions and analysis rules, written before the GPU runs and the held-out bugs. Later changes are listed in their Deviations sections; otherwise they are as frozen, apart from the path substitution described below. They use the project's internal study numbers (P6a, P7, ...) and the files' original names; `results/README.md` maps both.

| Question (report section) | Tables | Stage |
|---|---|---|
| The corpus: 872 kernels in 84 PTX files | `corpus-inventory.txt`, `place-table.md` | `static` |
| Is the output correct? Static checks on every placement | `place-table.md` (gates), `sites-check.json`, `graph-stats.json`† | `static` |
| Does the checker agree with the memory model on the litmus tests? | `litmus-oracle.md` | `static` |
| Are the placed fences enough on hardware? (litmus tests) | `litmus-replace.md`, `litmus-hw.md` | `static`, `hw` |
| Are they needed, and do the outputs stay correct? (production kernels) | `production-hw.md`, `summary-hw-correctness.md` | `hw` |
| Does the graph find missing fences? (13 known bugs; current releases) | `summary-known-bugs.md`, `known-bugs-recall.md`†, `known-bugs-precision.md`, `known-bugs-changes-seen.md` | `bugs` |
| New bug candidates | `bughunt.md`, `summary-candidates.md`, `candidates-score-*.md`, drafts in `candidate-reports/` | `hw` |
| Does the cut save fences? | `count-study.md`, `worked-examples.md` | `static` |
| Profiled weights: dynamic fence counts, measured = predicted | `summary-profiled.md`, `profiled-dynamic.md`, `profiled-counters.md`, `profiled-hw.md`, `profiled-hw-followup.md` | `profiled` |
| Does it save time? (H100, B200) | `summary-timing.md`, `timing.md`, `timing-plots/` | `hw` |

Some files are notes written by hand and are not regenerated: the summaries, `bughunt*.md`, `checker-triage.md`, `worked-examples.md`, `stress-*.md`, `known-bugs-recall-causes.md`, `known-bugs-torchao-hw.md`, `candidates-static.md`, `candidates-upstream.md`, `candidate-reports/`, `candidate-patches/` and `litmus-replace/notable.md`.

## What `reproduce.sh` runs

| Stage | What it does | Time |
|---|---|---|
| `static` | graph and site gates; the checker on the corpus; the litmus oracle and re-placement; the placer gate (every kernel × repair/optimize × 6 modes, with ptxas and the SASS check); the static tables | 75 min |
| `profiled` | placements weighted by the measured profiles; dynamic counts; counter checks; the hardware reports (round 2 and the follow-up) | 2 min |
| `bugs` | the 13 bugs scored before and after their fixes; the checker on current releases and on merged fixes; precision (needs `static` first) | 40 min |
| `hw` | the litmus, production-kernel, timing and bug-candidate tables from the raw GPU data; checks of the frozen pre-registrations | 1 min |
| `tests` | `pytest` (about 2,350 tests; tests whose inputs are absent skip; 8 are deselected: 2 compare paths recorded on the author's machine, 1 compares a Triton cubin byte for byte with the shipped one, whose embedded source path was rewritten for release (its SASS is identical), 5 check the timing-bundle builder on intermediates that are not shipped) | 4 min |
| `corpus` *(opt-in)* | rebuilds the PTX corpus from source and compares it with the shipped one; needs `./setup.sh --full` and 16 GB of RAM | 40 min |
| `gpu` *(opt-in)* | resubmits the GPU jobs on Runpod; see below | ~1 h |

The analysis runs on the PTX that the results were computed from (`data/corpus.tar.xz`), because PTX records absolute source paths, and the profiles are tied to the exact bytes. `./reproduce.sh corpus` checks that the sources still give the same PTX, apart from those paths.

### Shipped data (`data/`, unpacked by `setup.sh`)

| Archive | Unpacks to | Contents |
|---|---|---|
| `corpus.tar.xz` | `corpus/out/` | the PTX corpus: CPSC 521 litmus tests, CUTLASS 4.9.0, Triton 3.9.0, TileLang 0.1.16, bug-hunt kernels, constructed kernels, and the before/after builds of the 13 bugs |
| `tma-litmus.tar.xz` | `third_party/tma-litmus/` | the CPSC 521 litmus sources the corpus was built from, the memory model's predictions, and the hand placements (read through `$TMA_LITMUS`) |
| `raw-runpod.tar.xz` | `results/raw/runpod/` | the raw output of every GPU job (`<job id>.json` and `<job id>/`); `results/ledger.jsonl` lists them |
| `bundles.tar.xz` | `build/jobs/`, `build/stress/`, `build/p9/bin/`, `build/p6a/` | every job bundle as submitted (the pre-registrations record their hashes), with their manifests and the litmus study's plan |

## GPU runs (opt-in)

The hardware results come from H100 and B200 GPUs on Runpod's serverless service. `./reproduce.sh gpu` submits the shipped bundles again: the litmus, production-kernel, profiled-weights (round 2 and the follow-up), timing and bug-candidate studies, 23 jobs in all. It writes the new tables to `results/rerun/`, next to the tracked ones.

What it needs:
- `RUNPOD_API_KEY` in the environment.
- Two serverless endpoints of your own, one on H100 and one on B200, on the public worker image `docker.io/mrggc/tma-litmus-worker:v1` (source in `runpod/worker/`), with an execution timeout of 600 s. Allow at least 4 H100 workers and 2 B200 workers, so that replicates run on different GPUs. In `runpod/endpoints.json`, set each endpoint's `endpoint_id` and its price, `usd_per_s`.
- About $9 of GPU time; the worst case, if every job runs to its timeout, is $23.
  - The stage keeps its own ledger, `results/rerun/ledger.jsonl`, which starts at $0; `results/ledger.jsonl` stays as the record of the original runs ($14.92). `runpod/client.py` refuses any job that would take the ledger past `cap_usd` ($30) in `runpod/budget.json`. To use `client.py` by hand with a fresh ledger, set `RUNPOD_LEDGER` to a new file.
  - `--studies litmus,timing` runs only some studies (`litmus`, `production`, `profiled`, `timing`, `candidates`). `--dry-run` prints the commands. Rerunning the stage after an interruption skips the jobs already listed in `results/rerun/jobs.tsv`.
  - As its pre-registration requires, the bug-candidate study's main FlashInfer job (J3) is submitted only if the pilot (J2) is valid and reproduced the positive control.

Rebuilding the bundles from source is listed study by study in `docs/commands.md` (with `hw/p9/README.md` for the timing study). It needs docker with `nvidia/cuda:13.5.0-devel-ubuntu24.04`.

## Layout

| Path | Contents |
|---|---|
| `fencecut/` | the tool. The main modules: `ptx.py`, a lossless PTX parser and editor (with `edit.py`); `classify.py`, `cfg.py` and `sync.py`, the instruction classes, control flow and synchronization; `graph.py`, the fence graph; `check.py` and `readings.py`, the checker; `mincut.py`, `weights.py` and `place.py`, the placer; `placecheck.py`, `verify.py` and `sasspos.py`, the output checks; `profile.py`, profiling; `cli.py`, the command line |
| `corpus/` | the corpus generators (`build.py`: nvcc; `triton_gen.py`, `tilelang_gen.py`, `build_bugs.py`), our kernel sources (`src/`) and the 13 bug records (`bugs/`) |
| `scripts/` | corpus-wide gates and builds (`check_*.py`, `litmus_*.py`, and `p<N>_*.py`, named by the internal study numbers of `results/README.md`); `capped.sh` (memory cap) and `heavy.sh` (at most two heavy jobs at once) |
| `eval/` | the scripts that write the tables in `results/` |
| `hw/`, `runner/`, `stress/` | GPU-side code: PTX-swap builds, launchers, timing harnesses, stress tests (stdlib Python over the CUDA driver API) |
| `runpod/` | the Runpod client, with a budget and a ledger, and the worker image's source |
| `tests/` | unit tests and the bug models |
| `docs/commands.md` | every command of the project, study by study, including the GPU builds and submissions |
| `data/` | the shipped corpus, raw GPU data and job bundles (see above) |

## Paths and hashes in the shipped files

The results were produced in a private checkout. Before release, every absolute path to that checkout was replaced with `/home/user/fencecut`, and every path to the litmus sources with `/home/user/fencecut/third_party/tma-litmus`. The substitution covers the tracked files and the contents of `data/*.tar.xz`, including compressed layers, the raw GPU records and the binaries in the job bundles, where the path is padded with `/` to keep its length. Every hash that covers a changed file was recomputed, so the checks pass: the pre-registrations' tables, the bundle manifests and `data/SHA256SUMS`. Hashes and short hash prefixes in the notes therefore differ from those recorded at the time only through this substitution. Nothing else changed. The costs in `results/ledger.jsonl` are as billed. A rerun records the paths of its own checkout.

## Versions

| Tool | Version |
|---|---|
| CUDA (nvcc, ptxas) | 13.5 (V13.5.37); GPU builds in `nvidia/cuda:13.5.0-devel-ubuntu24.04` |
| CUTLASS | v4.9.0 (`0383f97`) |
| Triton | 3.9.0 (its bundled `ptxas-blackwell` is 13.4) |
| TileLang | 0.1.16; 0.1.14 for the #2634 reproducer |
| Python | 3.12 (uv; `uv.lock`) |
