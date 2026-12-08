# B3 `b3_trtllm_17621`: TensorRT-LLM #17621, fused MoE all-to-all S2G (held-out)

**Links**
- PR: https://github.com/NVIDIA/TensorRT-LLM/pull/17621 ("[None][fix] Fence MoE shared writes before async bulk copy")
- Merged as `e5323835d8ae4748f85c2eea65f2241d73e9fec7`. Parent (before): `2562a0a3d8f4729847552fbc6d1b7a35189228a9`, from the commit page.
- File: `cpp/tensorrt_llm/kernels/fusedMoeCommKernels.cu`.
- Sibling with the same shape, listed for the population only: PR #20221 (`e440723f9f2d…`), the Helix all-to-all.

**The bug.**
- In `moeAllToAllKernel`, every warp is one channel. The receiver warp (`SingleChannelCommunicator::doReceive`) TMA-loads a FIFO entry into its shared buffer, then removes the LL128 flags (`protoUnpack`): each lane writes back, with generic `st.shared`, the payload words the flags displaced.
- `unpackAllFields` then memmoves each field to its uncompacted offset in shared memory (`ld.shared` → `__syncwarp` → `st.shared` → `__syncwarp`). For the low-precision instantiation, NVFP4 dequantization also writes shared memory (sm_100 only).
- `s2gAllFields`: lane 0 issues `cp.async.bulk.global.shared::cta` (S2G) of each field from that buffer. No proxy fence anywhere.
- The fix adds `tensorrt_llm::common::fence_view_async_shared()` (`fence.proxy.async.shared::cta`), then `__syncwarp()`, in every lane at the top of `s2gAllFields`. These go after `s2gBasicFields` and replace the `__syncwarp` that was inside `if (HAS_BASIC_FIELDS)`.
- Upstream reported no hardware failure: the PR is a code fix with a comment, with no failure report.

## Site `unpack_s2g`

All lines are in `fusedMoeCommKernels.cu`. Lines ≤ 686 are the same in both versions; a before line n > 688 is n + 5 in the after.

| part | before | after | what |
|---|---|---|---|
| source | 553, 924 | 553, 929 | `unpackAllFields`' `memmoveFieldOnSharedMemory<false>` call (553), an outer frame of the memmove's `st.shared`. doReceive's `FusedMoeProto::protoUnpack` call (924/929), the outer frame of `ll128Proto.cuh`'s `st.shared` |
| release | 553, 555, 687, 924 | 553, 555, 693, 929 | every `__syncwarp` (`bar.warp.sync`) between those writes and the S2G: memmove's own (486/491, frames through 553), `unpackAllFields`' (555), protoUnpack's, and the one before the S2G loop (687 before, 693 = the fix's) |
| sink | 692 | 697 | `s2gAllFields`' `startFieldS2G` call: outer frame of `cp_async_bulk_s2g` (`cudaAsyncOps.cuh:166`, `startFieldS2G` 459) |

- Entry `moeAllToAllKernel` covers 9 instantiations: `<1..8, false>` and `<1, true>`. Each contains the sender and receiver paths with `HAS_BASIC_FIELD` true and false.
- The test kernels `s2gKernel`, `loopbackKernel` and `localFifoSendRecvKernel` call `s2gAllFields` too and are left out of the site.

**Why the release has four lines.** The memmove's internal `__syncwarp` is the writer's *first* hand-off to lane 0. The checker's Strict reading stops there. Matching only the last `__syncwarp` would make the before Strict-clean, which is wrong.

## Every other shared-memory access and hand-off in the kernel

One warp hub joins every `bar.warp.sync`, and both paths are in the same entry.

**Ctor:** lane 0 `mbarrier.init` (`initSmemBar`, 732/737), then `__syncwarp`.

**Receiver path (`doReceive`, `blockIdx.z != 0`):**
- `newReceiveEntry` `__syncwarp`;
- G2S: lane 0 `cp.async.bulk.shared::cta.global…mbarrier` (`startWorkspaceG2S` 911/916) and `mbarrier.arrive.expect_tx`. This is the WAR sink for every generic access of the previous token;
- `updateReadEntry` global stores;
- `smemBarWait` (`try_wait` loop);
- `checkDataReceivedInShm`: `ld.shared` of the flags, `__syncwarp`, `__ballot_sync`, and a loop back to the G2S;
- protoUnpack: `ld.shared` / `st.shared`, `__syncwarp`;
- unpack memmove: `ld.shared`, `__syncwarp`, `st.shared`, `__syncwarp`; then `__syncwarp` 555;
- `s2gBasicFields`: lanes < topK `ld.shared` of the slots and scales (669, 673), stored to global;
- [before: `__syncwarp` 687] / [after: fence 692, `__syncwarp` 693];
- per field: lane 0 S2G; head/tail `ld.shared` of one byte → global (464); `__syncwarp` 466;
- `cp.async.bulk.commit_group`;
- `waitS2GBulkRead` (`cp.async.bulk.wait_group.read 0` + `__syncwarp`);
- `rearmFifoBuffer` `__syncwarp`; the next token.

**Sender path (`doSend`, `blockIdx.z == 0`):**
- `g2sAllFields`: `cp.async.ca` of the basic fields (`ldgsts`) + commit, lane 0 TMA G2S per field, `mbarrier.arrive.expect_tx`;
- `updateWriteEntry` / `newSendEntry` `__syncwarp`;
- `waitG2SAllFields` (`cp.async.wait_group 0` + `__syncwarp` + `try_wait`);
- `packAllFields` memmove (`ld/st.shared` + `__syncwarps`, 541/543);
- protoPack `ld/st.shared` + `__syncwarp`;
- `startWorkspaceS2GReg`: `ld.shared` → `st.global` (registers, no bulk copy) + `__syncwarp`.

**Sinks in this kernel:**
- the S2G (reads shared): the site;
- the two TMA G2S loads (write shared): WAR sinks for every generic read and write of the previous token, in both versions;
- no `wgmma` / `tcgen05`;
- nothing cluster-scope: no `mapa`, multicast or `cta_group::2`.

## Fix placement and readings

- **Real semantics.** The fence is writer-side, in every lane, before a `__syncwarp` that hands the buffer to lane 0. But it comes *after* the memmove's and protoUnpack's own `__syncwarp`s, which already reach lane 0.
  - Under M★ the after is correct: every real path from a write to the S2G passes the writer's fence or lane 0's own fence.
  - Under MT it is correct too, through the later hand-off: write → fence → `__syncwarp`(693) → lane 0.
  - Under MI it is not: lane 0 has no fence after its acquire.
- `fix_satisfies = {after: (relaxed, strict)}` states the placement's intent.
- **The checker is predicted to reject it** in both readings:
  - **Relaxed:** the unpack `st.shared` → `in(bar.warp.sync` of the memmove or protoUnpack) → **warp hub** → `out(bar.warp.sync 693)` → S2G. This route skips every fence. It is infeasible, because a `__syncwarp` instance matches only itself. It is the warp-hub analogue of the `bar 0` hub imprecision (plan D4).
  - **Strict:** the BFS from the unpack store stops at its first qualifying release, the memmove's own `__syncwarp`. There is no fence before it, so the hand-off finding stays. The later fenced hand-off is not credited.

## Predicted cells (from the model, which agrees with the reasoning above)

| version | relaxed | strict | issuer | defensive |
|---|---|---|---|---|
| before | U | U | U | U |
| after | U | U | U | U |

So detection is predicted in all four readings, and **fix acceptance is predicted to fail** for Relaxed and Strict. Both failures are checker imprecision (warp hub; first-release rule), not a wrong fix.

Model: `tests/bugmodels/b3_trtllm_17621.{before,after}.ptx`, `moeAllToAllKernel<1,false>` with both paths and `HAS_BASIC_FIELD` = true, at sm_90a. `fixdiff.score`: 8/8 cells, method ordinal.

## Expected changed set (model)

Everything at the S2G is in the site (same key or in_site).

**Predicted extras (`Change`):**
- Relaxed, disappears: the WAR pairs from `s2gBasicFields`' `ld.shared` (669, 673) to the TMA G2S loads (823 sender, 911 receiver). The new fence follows those reads.
- Strict, disappears: their hand-off at `__syncwarp` 687. The line is gone, and the reads' new hand-off (693) is fenced.
- Issuer, disappears: the findings at the receiver G2S (911) via acquires before the new fence. The backward reach from the load now stops at the fence.

**Background (model):**
- Relaxed 1 key: the S2G finding itself, the same key before and after;
- Strict 10: every memmove, proto and S2GReg hand-off;
- Issuer 20.

**Not changed by the fix:** the head/tail `ld.shared` (464) after the S2G → next token's G2S (WAR, unfenced), and every sender-path WAR.

## Risks

- **Matcher frames:**
  - The site lines are outer frames. 553 is the call inside `unpackAllFields`, which is `__forceinline__`; 924/929 is the `protoUnpack` call in doReceive (the `Ll128ProtoWrapper` frame at 406 sits between).
  - If nvcc drops inlined frames from `-lineinfo`, the matchers miss. They work on the model, which has flat `.loc`s at these lines.
- **Fields loop:** with `FIELD_COUNT > 1`, field i+1's S2G follows field i's `__syncwarp` 466 with no fence between. Through the warp hub this is also a route; it does not change the cells.
- **Instantiation variants:**
  - `HAS_BASIC_FIELD = false` (also inlined in each entry) has no `__syncwarp` between `unpackAllFields`' 555 and the S2G before the fix, and the same fence + `__syncwarp` after.
  - The low-precision `<1, true>` adds the NVFP4 dequantize writes (sm_100 only, `__CUDA_ARCH__ >= 1000`). They are not site sources and do not change the cells.
- **Build:**
  - The include closure is 22 repo files, all fetched; the rest is the CUDA toolkit (cuBLASLt, cuRAND headers present). No shim.
  - Flags: `-DENABLE_BF16 -DENABLE_FP8 -DENABLE_FP4`, C++17, `--expt-relaxed-constexpr`, `-Icpp/include -Icpp`.
  - Not compiled (held-out). The likeliest failure is a missing toolkit or third-party header pulled in by `cudaUtils.h` / `envUtils.h`.
- **Archs:** sm_90a and sm_100a. `cp.async.bulk` needs sm_90+, and `quantize_nvfp4_sharedmem` is sm_100-only code.

Time: about 1 h 10 min.
