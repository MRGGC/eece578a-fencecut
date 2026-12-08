# results/p9-profiles: P9 profiling-copy profiles (personal/p9-plan.md D9)

P7's GEMM profiling copies (`-DFENCECUT_PROF` builds of `build/hw_p7prof/`, the same binaries as P7
round 1) run at the shapes P7 never profiled. The bundle was `build/jobs/p9/p9-prof-h100`, built by
`hw/p9/prof_extra.py` with P7's unchanged part builder, worker and assembler. Read by
`scripts/p9_variants.py` (`load_p9_profiles`, `count_source: "p9-measured"`, `--refresh`).

- Runpod job `5c80b319-ac4f-4f16-a523-e996fc9c99a6-u1` (H100 endpoint, about $0.03), raw output in
  `results/raw/runpod/5c80b319-ac4f-4f16-a523-e996fc9c99a6-u1/`.
- GPU: NVIDIA H100 80GB HBM3, UUID `GPU-1fa99820-b659-b141-4b42-dc04b0aaca11`.
- Protocol (P7's, `hw/ptxswap/worker.py` run_profiles): per point, the uninstrumented original,
  then the profiling copy, each `BIN M N K 2 1 1` (seed 1, 3 launches read).

| Point | Tiles | d_hash (original = prof) | Exact | Original counters zero | Varying slots |
|---|---|---|---|---|---|
| coop_c1 8192x8192x64 | 4096 | `cba090f5a59a3e3f` | yes, both | yes | 112, 113, 114 (= P7's known barrier-wait probe keys edge 78/0, block 79, edge 80/0) |
| pingpong_c1 8192x4096x64 | 2048 | `7aa9334b00646e31` | yes, both | yes | none |
| pingpong_c1 8192x8192x64 | 4096 | `cba090f5a59a3e3f` | yes, both | yes | none |

Further checks: each part exited 0 with sha256_ok; every profile's `map_sha256` equals the MAP.json
beside it, which is byte-identical to `results/p7-profiles/cutlass/<stem>/MAP.json`; the binary
sha256s in `harness` are round 1's (coop_c1 prof `243b3ff6f46d…`, pingpong_c1 prof `6b743816aa08…`);
the profiles here are byte-identical to the raw job output. No fence site of any manifest variant
sits on a varying slot. The d_hash values equal across configs at equal shapes (and pingpong's
8192x4096x64 equals coop_c1's in the P7 follow-up), as expected for bit-exact GEMMs on the same data.

## Files (sha256)

```
db914d99a5d4626c473a3fadfb87cc651f32c33505f029422ed00459e60e9e5f  cutlass/gemm_sm90_coop_c1.sm_90a/h100.8192x8192x64.json
8cd1591924e096b70977cf2f8a3bcd3d17c67f34838594a2dce33239edfde652  cutlass/gemm_sm90_coop_c1.sm_90a/MAP.json
cd687c4ebcc058b9ebbfd9da998349cd100bfac364d1be4d8bdd4bb46553910a  cutlass/gemm_sm90_pingpong_c1.sm_90a/h100.8192x4096x64.json
34423c231e0c036a691c187aacebfcbd8c62f2ab07029bb68b161fdefe9f3288  cutlass/gemm_sm90_pingpong_c1.sm_90a/h100.8192x8192x64.json
848c70ce614b337ef06b100bf220c138319f3c79f847c67b069b9550e65d65dc  cutlass/gemm_sm90_pingpong_c1.sm_90a/MAP.json
```

Raw part results: `gemm_p9prof_coop_h100.json` `56b97c8984cfee19785c997a2665d09d95f47aaf6045e7fca41cf37fe35b46b2`,
`gemm_p9prof_pp_h100.json` `16547f3b1fa24839982ee0b493bc1a84542ef32fab9024bc12a8ae9b4a6cccaf`,
`run_all.json` `327b66ede0e5535a48449074ea6546e3fbe9287c43df8828e11c55d87885982c`.

## Effect on results/p9-variants.json (`--refresh`, 2026-12-06)

34 models changed, in coop_c1 and pingpong_c1 only; no other field of the manifest changed. coop_c1
8192x8192x64: every closed-form count (shipped 32, or 11, por 11.742188, cold/dose) equals the
measured one exactly, an out-of-sample check of P7's closed forms; rd 45 and oa 18 are new.
pingpong_c1: all variants now have counts at 8192x4096x64 and 8192x8192x64.
