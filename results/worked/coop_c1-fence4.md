# coop_c1: why the 4th relaxed fence runs in all 8 consumer warps

Kernel: `corpus/out/cutlass/gemm_sm90_coop_c1.sm_90a.ptx`. This is the CUTLASS Hopper cooperative GEMM with a TMA-store epilogue on a 1×1 cluster.

The output of `fencecut optimize --mode relaxed` is `results/place-demo/gemm_sm90_coop_c1.optimize.relaxed.ptx`, with its log in `results/place-demo/coop_c1.optimize.relaxed.log`. It removes the 4 shipped epilogue fences and adds 4 new ones:
- 3 fences inside the warp-0 issuer branch, before input lines 3264, 3402 and 3522, at 10 each;
- 1 fence after the last epilogue `bar.sync` and before `@%p45 bra $L__BB1_54` (input 3573), run by all 8 consumer warps, at 80.

The total is 110, against 320 for the shipped placement.

## Line numbers

All lines below are lines of the saved **output** file, because the checker reports those. The output has one extra line after each inserted fence, so input = output − k, where k is the number of fences inserted earlier in the file. For example:

| Output line | Input line | What it is |
|---|---|---|
| 3573 | 3570 | the last epilogue `bar.sync` |
| 3576 | — | fence 4 |
| 3577 | 3573 | `@%p45 bra $L__BB1_54` |
| 3607, 3621 | 3603, 3617 | the last subtile's two TMA stores |
| 3763 | 3759 | the tile-loop back edge `@%p55 bra $L__BB1_27` |

Lines below 3264 are the same in both files.

Epilogue `stmatrix` sources (output lines), by subtile:
- subtile 1: 3152, 3159
- subtile 2: 3302, 3309
- subtile 3: 3433, 3437
- subtile 4: 3552, 3556

## Commands

The scratch copies `exp1_drop.ptx` and `exp2_move.ptx` are made from the saved output and keep its line count. The commands were run from `fencecut/`:

```
scripts/capped.sh -m 3G .venv/bin/fencecut check results/place-demo/gemm_sm90_coop_c1.optimize.relaxed.ptx --entry device_kernel --reading all --findings 50
scripts/capped.sh -m 3G .venv/bin/fencecut check <scratch>/exp1_drop.ptx --entry device_kernel --reading relaxed --findings 200
scripts/capped.sh -m 3G .venv/bin/fencecut check <scratch>/exp2_move.ptx --entry device_kernel --reading relaxed --findings 200
```

What the copies change:
- **exp1:** fence 4 (output 3576) is commented out.
- **exp2:** exp1, plus a fence on output line 3606, just before the TMA store at 3607. That line is inside the issuer branch, past the `@%p45 bra $L__BB1_54` fall-through, so it costs 10.

A small scratch script printed each finding's full witness and the address regions of each source and sink. It called `graph.build_graph`, `check.check` and `address.regions`.

## Results

**Experiment 0: the saved output, unchanged.**
- Relaxed: 0 findings.
- Strict: 4 findings, one `handoff w->async-r sync` per subtile, at the epilogue `bar.sync` on lines 3240, 3384, 3512 and 3573. Each has the two `stmatrix` lines of its subtile as sources and the tags `-`. These are the expected by-design strict findings: the fence now comes after the barrier, not before it.
- Issuer reading: 26 findings.

**Experiment 1: fence 4 dropped.** Relaxed has 14 findings.

| Sink (output line) | Kind | Sources | Tags | Class |
|---|---|---|---|---|
| 3607, 3621 | TMA store, last subtile | 3302, 3309, 3552, 3556 | `alt-route-fenced, may-alias` | (a) |
| 3607, 3621 | TMA store, last subtile | 3152, 3159, 3433, 3437 | `alt-route-fenced, one-location-only` | (a) |
| 1934, 1953, 1970, 1987, 2499, 2522, 2539, 2556 (8 findings) | `wgmma`, next tile's mainloop | all 8 | `W1-marked, alt-route-fenced, may-alias` | (b) |
| 1188 (A), 1205 (B) | producer TMA loads | all 8 | `alt-route-fenced, may-alias, via-remote-capable` | (c) |

The (a) rows are 4 findings: 2 sinks × 2 tag groups.

The witnesses:
- **wgmma:** `... 3552 -> 3556 -> 3573 -> 1847 -> 1881 -> 1934` (layer `po`). Line 1847 is the consumer's `mbarrier.try_wait` on the next tile's full barrier, and 1881 is `wgmma.fence`. The only route from 3573 back to 1847 that avoids the stores is `@%p45 bra $L__BB1_54` (3577), then the back edge 3763 to `$L__BB1_27` (1597).
- **TMA loads:** the same route, continuing `... 1994 -> 2913 -> [mbar] -> 1147 -> 1188`. The consumer releases the next tile's empty barrier at 2913 (`mbarrier.arrive.shared::cluster`). The producer waits at 1147 and then loads.

**Experiment 2: fence moved to just before the last store, cost 10.** Relaxed has 10 findings: all the (b) and (c) rows above, with the same tags. All 4 (a) findings are closed.

To close (b) and (c), a fence must cut the route 3573 → 3577 → `$L__BB1_54`. All 8 consumer warps run that route, so the fence costs 80. The total is then 10 + 80 = 90, more than fence 4's 80. That is why the solver picks the all-warp fence.

## Are the (b) and (c) pairs really disjoint? (hand check)

**What the checker sees.** It cannot prove disjointness for any (b) or (c) pair:
- The `wgmma` operands are 64-bit descriptors, so their region is ⊤ (`base=None`).
- The TMA load destinations have a known base, `<dynamic>` (`_ZN7cutlass4smemE`), but an unknown offset, because the stage index is carried around the loop through `selp`.

The epilogue side, by contrast, is precise:

| Lines | Offsets |
|---|---|
| 3152, 3433 | 1024…7152 (step 16, 16 bytes each) |
| 3159, 3437 | 3072…9200 |
| 3302, 3552 | 9216…15344 |
| 3309, 3556 | 11264…17392 |

So the epilogue writes go to smem + [1024, 17408).

**The PTX offsets:**
- A load (output 1184): `%r582 = smem + (%r702 << 14) + 18432`, where `%r702` is the stage, wrapping 0…5 at lines 1209–1212. The A buffers are therefore [18432, 116736).
- B load (1202): `smem + (stage << 14) + 116736`, so [116736, 215040).
- The wgmma descriptors are built from the same bases: `+18432` at line 1627 and `+116736` at line 1903.
- Mbarriers are below 1024: the full barriers at smem + 8·stage, the empty barriers at +48.

**The source.** This matches `SharedStorage::TensorStorage` in `third_party/cutlass/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_cooperative.hpp:175-181`, a struct with `epilogue` first and then `mainloop`.

The epilogue buffer [1024, 17408) does not overlap the mainloop buffers [18432, 215040). Every (b) and (c) pair is therefore a one-location artefact.

## Conclusion

- **Fence 4 runs in all warps only because of the one-location abstraction.** With fence 4 dropped, the pairs left open (other than the last stores) are the next tile's 8 `wgmma` and the producer's 2 TMA loads. They are reached through `$L__BB1_54` and the tile-loop back edge, and they read buffers the epilogue never writes.
- **The address-aware optimum is 4 × 10 = 40.** This is exactly the exp2 placement: a fence before each subtile's TMA stores, inside the warp-0 issuer branch. Its only remaining relaxed findings are the hand-disjoint (b) and (c) pairs.
- **Tags:** every (b) and (c) pair is `may-alias`, so the 40 rests on the hand check above, not on the tool. fencecut does not prove it.

## Where the hypothesis was imprecise or wrong

1. **The addresses are not all ⊤.**
   - The address analysis resolves the epilogue `stmatrix` ranges and the TMA-store source addresses (9216 and 13312) exactly.
   - It even tags half of the last-store pairs `one-location-only`: the sources that write the other D buffer (1024…9200).
   - Only the mainloop side is ⊤: the wgmma descriptors and the stage-indexed TMA destinations.
   - The TMA-load lower bound (18432 > 17408) would be enough to prove disjointness if the analysis kept a lower bound on the offset. It does not.
2. **The last subtile has 2 TMA stores, not 1:** 3607 and 3621 (input 3603 and 3617). Like the other subtiles, it stores two boxes. The moved fence goes before the first one.
3. **The (a) witnesses for the sources of subtiles 1–3 are not real paths.**
   - They are same-thread (`po`) paths: for example, 3302 skips the issuer block of subtile 2 or 3 but then enters the last one.
   - All five issuer branches (3113, 3243, 3387, 3515, 3577) test the same `%p45`, which is set once at 3111. A thread cannot both skip and enter.
   - This is a second imprecision: fencecut does not track that branches on the same predicate go the same way.
   - It does not change the cost, because the fence before 3607 closes these pairs anyway.
4. **(b) and (c) are both real routes, as predicted.** The (c) route to the TMA loads runs through the next tile's mainloop release at 2913, not straight from the epilogue.
