# Bug-candidate stress code: the bundle contract

This directory holds the hardware harnesses of the bug-candidates study (pre-registration `results/p11-prereg.md`):

| dir | what |
|---|---|
| `flashinfer/` | C4: FlashInfer general MSA-decode kernel against #6138's pre-fix pinned kernel (B200) |
| `hopper_war/` | C3: the `war_ldsm` twin, the TileLang #3529 existence control, the co-residency pilot (H100) |

Build outputs go to `build/stress/p11/<dir>/`, which is not tracked. Raw GPU results go to `results/raw/runpod/`, through `runpod/client.py`.

## A bundle

A bundle is a directory that `runpod/client.py run --bundle DIR -- python3 run.py --out out` ships to the worker. The worker has Python 3 (stdlib only), libcuda and `nvidia-smi`. It has no toolkit, numpy or torch.

**Files:**
- `run.py`: the entry point. Stdlib only. Run as `python3 run.py --out out [--dry]`.
- `manifest.json`: the sha256 of every cubin and binary, the arms and their roles (`none`, `patched`, `pos`, `pos_fixed`, `fenced`, controls), shapes, N, seeds, and the wall-clock budget per component.
- `bundle.sha256`: the sha256 of every file in the bundle except itself. `run.py` checks it first and refuses to run on any mismatch (exit 2).
- The SASS-check record the bundle was built against (`sass_check.json`). The packer refuses to build a bundle unless that check passes on the exact cubins shipped.

**Output** `out/result.json`. It is written incrementally: rewrite the whole file atomically, through a temporary file and a rename, after each component and each round. A hang or timeout then still returns everything finished so far.
- `gpu`: name and UUID (from `nvidia-smi --query-gpu=name,uuid,driver_version`) and clocks at the start;
- `bundle_sha256`, `manifest_sha256`;
- per component: `status` (ok / timeout / error / skipped), `elapsed_s`, and per arm × shape × condition: launches or calls, wrong / disagreeing count, the signature class of each bad item, control results (injected control caught k/k; golden, reference and modal checks);
- `phase`: `smoke` or `main`;
- `status` and `elapsed_s` for the whole job.

**Safety.** These are the first executions on sm_90a/sm_100a; a rotary smoke run in the bug hunt's stress tests and a B200 case in the timing study hung.
- Each component (one kernel family, one condition) runs as its own **subprocess with a wall-clock cap** (`subprocess.run(timeout=…)`). A timeout is recorded, and the job goes on to the next component.
- Every device spin loop (mbarrier waits, co-residency gates) has an iteration or `%globaltimer` timeout that sets an error flag instead of hanging.
- A **smoke phase of at most 20 s** runs first: one launch of every arm, gates included. It is recorded as `phase: smoke`. The main phase starts only if the smoke phase passes.
- The sum of the component caps is below the job's `--timeout`. The client's worst case (timeout + 65 s) is what counts against the $6 cap.

**Scoring.** Never by hand. A script frozen in `results/p11-prereg.md` (its sha256 is recorded there) reads `result.json` and applies the confirmation rule (≥ 3 bad launches on each of ≥ 2 GPU UUIDs; `patched` 0 at ≥ the same N, one-sided Fisher p < 0.01; controls 100 %).

## Rules for working here

- Every heavy command (nvcc, ptxas on large files, docker builds, fencecut on large PTX) goes through `scripts/capped.sh`. At most two heavy jobs run at once machine-wide (`scripts/heavy.sh`); check `free -m` first. The laptop crashed once (2026-12-03).
- Never print `RUNPOD_API_KEY`.
- **Nothing on GitHub** except reading public pages: no issues, PRs, comments or forks.
- The CPSC 521 tree (`../../CPSC_521/project/tma-litmus`) is read-only: include its headers by path, or copy what you need with a line naming the source.
