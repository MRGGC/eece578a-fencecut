# C4: the FlashInfer general MSA decode stress harness (B200, sm_100a)

The question: does FlashInfer main's **general** NVFP4 MSA decode family show run-to-run disagreement? That family still has no `fence.proxy.async` between generic `st.shared` and `tcgen05.mma` (STATIC.md). If it does, does the 4-site patch remove it?

Positive control: #6138's pre-fix **pinned** kernel (pos) against its fix (pos_fixed).

The static record is in `STATIC.md`: the sources, the fencecut check, the hand-off route, the SASS window, the routing and the upstream test inputs.

## Pipeline (laptop; every heavy step is capped)

```
python3 stress/p11/flashinfer/prep_src.py         # src/{before,main,patched}; applies results/candidate-patches/flashinfer_general.diff
stress/p11/flashinfer/build.sh                    # heavy.sh + docker --memory=6g, CUDA 13.5, ~15 s and ~300 MB per version
scripts/heavy.sh scripts/capped.sh -m 6G .venv/bin/python stress/p11/flashinfer/bundle.py
                                                  # re-runs sass_check.py; refuses unless it passes; packs bundle/
cd build/stress/p11/flashinfer/bundle && python3 run.py --out ../dry/pilot --dry --profile pilot   # laptop dry run
```

- **Outputs:**
  - `build/stress/p11/flashinfer/bin/<version>/`: `msa_stress`, `msa.cubin`, `msa.sass`, `msa.nvdisasm`, `build.json`;
  - `sass_check.json`;
  - `bundle/`: `run.py`, `manifest.json`, `sass_check.json`, `bin/{before,main,patched}/msa_stress`, `bundle.sha256`.
- **Size:** about 24 MB raw; `client.py`'s tar.gz is 5.5 MB, which is 7.3 MB as base64.
- **Executables:** static cudart, static libstdc++/libgcc. The sm_100a code is the FlashInfer translation unit, untouched. The harness translation unit also carries sm_89 code, for `--dry`.
- **Rebuilds:** a rebuilt bundle is not byte-identical to the shipped one, because its manifest records the patch's current path (`results/candidate-patches/`, formerly `results/p11-patches/`); the shipped bundle in `data/bundles.tar.xz` is what ran.

## How a call is made

- `harness.cu` calls the **real host entry** of the translation unit.
- `shim/tvm_ffi_utils.h` supplies the TVM-FFI surface:
  - TensorViews with real bodies (shape, strides, dtype, device);
  - `TVM_FFI_ICHECK*` and the `CHECK_*` macros, which **abort** on failure;
  - hooks that record each launch (function, nargs, grid, block, cluster, smem) before issuing it.
- So every call goes through FlashInfer's own argument and envelope checks and its own routing. `pinned_path` is passed as the expected family; the binding cross-checks it and aborts on a mismatch.
- After the first call, the exe asserts the family (20 vs 26 kernel parameters, and the name), the split (`cluster_x`) and the grid.

## Arms and shapes (`bundle.py`)

| arm | binary | role |
|---|---|---|
| pos | before (`f77a20b`) | pinned family without #6138's fence |
| pos_fixed | main (`5013c18` == `84eb132`) | pinned family with the fence |
| none | main | general family as shipped |
| patched | main + `flashinfer_general.diff` | general family + 4 × `fence_proxy_async_smem()` |

| shape | batch | max_blocks | family / split | arms | seed |
|---|---|---|---|---|---|
| b33 | 33 | 128 | pinned 1 | pos, pos_fixed | 1033 |
| b64 | 64 | 128 | pinned 1 | pos, pos_fixed | 42 (the test's b64 row) |
| b128 | 128 | 128 | pinned 1 | pos, pos_fixed | 1128 |
| b32 | 32 | 128 | general 2 (cluster 2) | none, patched | 40 (the test's b32 row) |
| b16 | 16 | 128 | general 4 (cluster 4) | none, patched | 1016 |
| g64 | 64 | **64** | general 1 | none, patched | 2064 |
| g128 | 128 | **64** | general 1 | none, patched | 2128 |

- Common to every shape: seq 8192, 64 query heads and 4 KV heads, head_dim 128, page 128, topk 16, causal, seqlen_q 1.
- `max_blocks = 64` takes the shape off the pinned envelope into general split 1, which upstream never measured. STATIC.md §5 gives the reasons.
- b32 and b16 also carry the clustered family's documented non-determinism, which is not a proxy issue (:232-246). Split 1 (g64/g128) is therefore the clean comparison.

## Oracle (per process: one arm, one shape, seeded)

- **Inputs:** built on the device, following upstream `_build_inputs`: NVFP4 K/V with swizzled V scales, a random page permutation, sorted top-16 selections. A digest of the inputs goes into the JSON; within a pair the inputs must be equal.
- **Reference:**
  - 3 reference calls; the reference is two that agree.
  - Golden: the reference output against an fp32 host reference on 8 sampled blocks (cosine ≥ 0.99, rel_fro ≤ 0.06, upstream `_assert_peer`). It also requires no sentinel and no non-finite values.
- **Every call:**
  - the output is prefilled with the sentinel `0xFFFF`;
  - after the entry, a device hash per 4 KiB output block (one q row × kv head, which is one CTA's output) is compared with the reference;
  - the whole-output hash goes into a histogram. **A non-modal hash is a disagreement.**
  - Records: differing blocks (the `first_diffs` list is bounded), sentinel survivals, and up to N captured differing blocks (bf16 hex plus per-head counts).
- **Controls:** `--inject k` flips one bit in one block of k calls. Each must be caught, in exactly that block.
- **Across arms:** `run.py` compares modal(none) with modal(patched), and pos with pos_fixed. It also checks that the reference outputs and the inputs are equal.
- **Timing:** every 64th call is timed with events (`entry_event_us`), and the loop's wall time per call is recorded.

## run.py (worker; stdlib only)

- **Integrity:** `bundle.sha256` is verified first; any mismatch exits 2 (tested).
- **Smoke** (≤ 20 s): one process per arm, 200 calls per shape, 1 injected control. Gates: status, routing, golden, reference agreement, controls, sentinel. The main phase runs only if the smoke passes.
- **Main:** seeded rounds. The shapes are shuffled, and the two arms of a pair run back to back in seeded order.
  - Each component is a subprocess with a wall cap: the exe's `--wall-s`, plus `subprocess.run(timeout=wall + grace)`.
  - Call targets are scaled down to fit `budget_s × 0.9`, using the smoke phase's measured µs per call.
- **Output:** `out/result.json` is rewritten atomically after every component. Raw per-process JSON goes to `out/c/`.
- **Profiles:**

  | profile | budget | rounds | calls per shape per arm |
  |---|---|---|---|
  | pilot | 75 s | 2 | 2×10⁴ |
  | main | 300 s | 4 | general 3×10⁵, pinned 5×10⁴ |

- **Deviation from the spin-loop timeout rule** (`../README.md`, Safety). The upstream kernel's mbarrier spin loops have no timeout, and the kernel may not be modified. A hang therefore cannot be detected inside the kernel. Mitigation: the subprocess wall cap. A timed-out component is recorded and its incremental JSON is kept; the dry test kept 599,003 calls. The job then continues. A hung CUDA context dies with its process.

## Laptop dry run (RTX 4050, sm_89; `--dry`: launches recorded, not issued; a stand-in output with simulated flips)

- **Pilot profile on the built bundle:** status `ok`, all 14 smoke gates pass, 32 components ok.
- Routing through the real binding:

  | shapes | family / split | grid |
  |---|---|---|
  | g64 / g128 | general 1 | [4, 64] / [4, 128] |
  | b16 | general 4 | [16, 16] |
  | b32 | general 2 | [8, 32] |
  | b33 / b64 / b128 | pinned 1 | [132 / 256 / 512, 1] |

- Controls caught 4/4, exactly, per arm × shape. The simulated flips were all detected and captured. Each pair's cross-check holds: modal, reference and inputs equal.
- **Failure tests:**
  - a tampered `run.py` → exit 2, status `refused`;
  - an artificially low timeout → `timeout` recorded, the job continues, partial calls kept.
- Golden passes trivially in dry mode, because the stand-in output is the reference. **The real kernel's golden is first exercised in the pilot.**

## Cost (B200, $0.0033861/s; cold start about 45 s)

- **Per-call guesses** (µs; the pilot measures them):

  | b16 | b32 | g64 | g128 | b33 | b64 | b128 |
  |---|---|---|---|---|---|---|
  | 25 | 30 | 60 | 110 | 45 | 50 | 100 |

  Basis: upstream GR100 pinned b64 33.5 µs, b128 48.9 µs; on B200, b128 runs 2 waves. Add about 3 µs of hash per call and about 0.5-1 s of per-process setup.
- **Estimates:**

  | job | contents | work | wall with cold start | cost | `--timeout` | worst case `(timeout + 65) × rate` |
  |---|---|---|---|---|---|---|
  | J2 pilot | 2×10⁴ per shape per arm, 2 rounds | ≈ 50-70 s (incl. 20 s smoke) | ≈ 110 s | ≈ $0.37 | 155 s | $0.75 |
  | J3 main | general 3×10⁵ × 4 shapes × 2 arms, pinned 5×10⁴ × 3 × 2, 4 rounds | ≈ 200-240 s incl. smoke and 56 process setups (the 300 s budget caps it) | ≈ 250-290 s | ≈ $0.9 | 380 s | $1.51 |
  | J4 repeat (optional) | J3 on a second worker/GPU | as J3 | as J3 | ≈ $0.9 | 380 s | $1.51 |

- Every job stays under the $2 confirmation limit. If the pilot measures slower calls, `run.py` scales the targets down to the budget rather than overrunning.
