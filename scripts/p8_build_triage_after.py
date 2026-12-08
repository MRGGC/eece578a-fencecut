"""Builder of results/known-bugs-triage-after.json: the after-builds block of P8 Part 6 (wave 3, agent F,
2026-12-06). Sibling of scripts/p8_build_triage.py (the main block, unchanged); this file holds the
block's hand verdicts, so the JSON is rebuilt byte-identically:

    .venv/bin/python scripts/p8_build_triage_after.py

Inputs: results/known-bugs-checker-after.jsonl (eval/precision.py --block after-builds) and
results/known-bugs-checker-after-sites.json (the findings fencecut.fixdiff places in a site of the bug's own
record; scored by eval/bugcorpus.py, the recall scorer, and left out of this block).

Label: **fix-commit versions, not current releases.** Every file is the merged after of one bug
(A1, B1-B6, H1-H3), built from the fix commit; the background is what the checker still reports in
that version outside the bug's own site."""
import json
import sys
from collections import Counter

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT + "/eval")
import precision as P  # noqa: E402

LABEL = "fix-commit versions, not current releases"
BY = "P8 agent F (wave 3, 2026-12-06), from source and PTX"
ORDER = ["key_str", "key", "block", "label", "category", "model_only_reason", "cause", "cause_detail", "reason",
         "evidence", "hw_window", "hw_note", "source", "checked_by", "files", "entries", "pairs", "findings",
         "file_list", "layers", "source_sites"]


def base_record(k, g):
    return {"key": P.key_dict(k), "key_str": P.key_str(k), "block": "after-builds", "label": LABEL,
            "files": len(g["files"]), "entries": len(g["entries"]), "pairs": g["pairs"],
            "findings": g["findings"], "file_list": sorted(g["files"]),
            "layers": dict(sorted(g["layers"].items())), "source_sites": sorted(g["source_sites"])}


def select(records, bug, reading=None, src=None, tgt=None, cls=None, fam=None, tfam=None, onelo=None):
    """The group keys of `bug` matching every given part (frames by suffix)."""
    return [k for k in records if k[0] == "bug:" + bug and (reading is None or k[1] == reading)
            and (src is None or k[5].endswith(src)) and (tgt is None or k[7].endswith(tgt))
            and (cls is None or k[3] == cls) and (fam is None or k[4] == fam) and (tfam is None or k[6] == tfam)
            and (onelo is None or k[8] == onelo)]


def setv(records, keys, cat, reason, evidence, hw="unknown", hw_note="", mor=None, cause=None, detail=None,
         allow_empty=False):
    assert keys or allow_empty, (cat, reason[:60])
    for k in keys:
        rec = records[k]
        assert rec.get("category") is None, ("verdict set twice", P.key_str(k))
        rec["category"] = cat
        if mor:
            rec["model_only_reason"] = mor
        if cause:
            rec["cause"] = cause
        if detail:
            rec["cause_detail"] = detail
        rec["reason"] = reason
        rec["evidence"] = list(evidence)
        rec["hw_window"], rec["hw_note"] = hw, hw_note
        rec["source"] = "new, P8 after-builds"
        rec["checked_by"] = BY


H1 = "third_party/bugs/h1_torchao_4278/after/torchao/csrc/cuda/mx_kernels/mx_block_rearrange_2d_M_groups.cu"
H1P = "corpus/out/bugs/h1_torchao_4278/after.sm_100a.ptx"
B2 = "third_party/bugs/b2_flashinfer_6138/after/csrc/msa_decode_nvfp4_specialized.cu"
B4 = "build/bugs/stage/b4_tilelang_1850/gemm.sm_90a.cu"
B4P = "corpus/out/bugs/b4_tilelang_1850/after.sm_90a.ptx"
B6 = "build/bugs/stage/b6_triton_6405/03_matrix_multiplication_kernels.py"
B6N = "corpus/bugs/notes/b6_triton_6405.md"
A1 = "build/bugs/stage/a1_tilelang_2634/issue2634_sparse.sm_90a.cu"
B1 = "build/bugs/stage/b1_triton_7262/triton_issue7262_kernels.py"
B1P = "corpus/out/bugs/b1_triton_7262/after.sm_100a.ptx"
H3 = "third_party/bugs/h3_deepep_642/after/csrc/kernels/legacy/"
B3 = "third_party/bugs/b3_trtllm_17621/after/cpp/tensorrt_llm/kernels/"
B5 = "third_party/bugs/b5_flashinfer_7428/after/flashinfer/experimental/cake_stepfun_moe/csrc/"
ONE_LOC = "one-location-only: the address analysis proves the source and sink regions disjoint"
FP_NOTE = "n/a: false positive"
TMEM_ALLOC = ("tmem_alloc: tcgen05.alloc writes the TMEM address to its own shared slot, read back after the "
              "barrier; the MMA never reads that slot (as main-block A43/A5: the alloc protocol)")


def one_location(records, keys, reason, evidence):
    setv(records, keys, "one-location", "one-location-only: " + reason, evidence, "no", FP_NOTE,
         cause="one-location", detail=ONE_LOC)


def hand(records):
    """The hand verdicts, in the order of work (H1, B2, H2, B4, B6, A1, B1, H3, B3, B5)."""
    # ------------------------------------------------------------------ H1 torchao #4278 (after de873d1)
    # Prediction (record Change, note): the after's Relaxed findings through the bar 0 hub are false
    # positives. Confirmed: every group is a hub route or one-location-only.
    k = select(records, "h1_torchao_4278", "relaxed", src="mx_block_rearrange_2d_M_groups.cu:302", tgt="ptx.cuh:82")
    setv(records, k, "fenced-on-route",
         "WAR on the same buffer (the pipelined kernel scatters in place into the TMA-loaded smem_buffers[buf]): "
         "the row read `:302` -> `__syncthreads :304` -> scatter -> fence `:320` (every thread) -> `bar :321` -> "
         "... -> `bar :255` (load_chunk) -> next TMA load. Every executed route passes the fence; the witness "
         "pairs in(bar :304) with out(bar :255) through the bar 0 hub (PTX 1038 -> [bar 0] -> 881 -> 914), "
         "skipping it (tag alt-route-fenced).",
         [f"{H1}:302", f"{H1}:304", f"{H1}:320", f"{H1}:321", f"{H1}:255", f"{H1P}:1063"],
         "no", FP_NOTE, cause="bar0-hub",
         detail="the bar 0 hub pairs the read's barrier (:304) with load_chunk's (:255) and skips the fence :320")
    k = select(records, "h1_torchao_4278", "relaxed", src="mx_block_rearrange_2d_M_groups.cu:95", tgt="ptx.cuh:115",
               onelo=False)
    setv(records, k, "fenced-on-route",
         "The predicted bar 0 hub extra (record Change 'relaxed appears'): thread 0's bookkeeping stores "
         "(find_group's smem_data `:95/:97`, the s_input/s_output scalars `:210-212`) -> `__syncthreads` -> ... -> "
         "the fence `:320` that thread 0 itself executes -> `bar :321` -> thread 0's TMA store. The witness "
         "jumps in(bar :214) -> hub -> out(bar :321) over the fence (PTX 530 -> [bar 0] -> 1064 -> 1122). "
         "The scalars are also separate __shared__ variables, never read by the TMA store.",
         [f"{H1}:95", f"{H1}:97", f"{H1}:210", f"{H1}:214", f"{H1}:320", f"{H1}:321", f"{H1P}:1064"],
         "no", FP_NOTE, cause="bar0-hub",
         detail="the bar 0 hub pairs the bookkeeping barrier with the TMA-store barrier and skips the fence :320/:787")
    one_location(records, select(records, "h1_torchao_4278", "relaxed", onelo=True),
                 "find_group's smem_data reads/writes (`:95/:97/:106/:110`), the s_* scalars (`:210-218`) and the "
                 "simple kernel's (`:694-696`) are separate __shared__ variables from the TMA buffers; the routes "
                 "also go through the bar 0 hub (alt-route-fenced).",
                 [f"{H1}:95", f"{H1}:106", f"{H1}:210", f"{H1}:694"])

    # ------------------------------------------------------------------ B2 FlashInfer #6138 (after 84eb132)
    gen = "the general family kernel_msa_decode_nvfp4_kv_paged<...> (`:753-1230`), which the fix does not touch"
    for src in ("msa_decode_nvfp4_specialized.cu:836", "msa_decode_nvfp4_specialized.cu:876"):
        setv(records, select(records, "b2_flashinfer_6138", "relaxed", src=src), "candidate",
             "Same shape as the fixed bug, in " + gen + ": every thread writes MMA operands with generic "
             "st.shared (store_batch's dequant stores into sK/sV `:746-747`, the Q staging `:931`, the P tile "
             "`:1059`) -> `bar.sync 1, 512` / `__syncthreads` -> elected `tcgen05.mma` (`mma_f8 :387`), and the "
             "kernel has no fence.proxy.async anywhere (only tcgen05.fence::after_thread_sync, `:939/:976/:1090`). "
             "The group's first source is bookkeeping (`:836` sPT / `:876` sTokenBase), which is disjoint; the "
             "candidate comes from the operand stores in the same group. Fix-commit version.",
             [f"{B2}:746", f"{B2}:917", f"{B2}:931", f"{B2}:935", f"{B2}:951", f"{B2}:1059", f"{B2}:387"],
             "unknown", "SASS not checked; upstream PR #6138 measured the general family at 0/3000 wrong outputs "
             "(record note, corpus/bugs/notes/b2_flashinfer_6138.md:112), against 3-96/3000 for the pinned kernel before the fix")
    for src in ("msa_decode_nvfp4_specialized.cu:1143", "msa_decode_nvfp4_specialized.cu:1179"):
        setv(records, select(records, "b2_flashinfer_6138", "relaxed", src=src), "fp-infeasible",
             "Epilogue stores of the general kernel (sInv `:1143`; split path sO `:1179`, sStat `:1193`, "
             "sRemoteO `:1196`, sScale `:1214`, sInv `:1217`) after the last MMA: the witness pairs an epilogue "
             "`__syncthreads` with a loop barrier through the bar 0 hub. Every thread runs the same CTA barrier "
             "sequence and nothing after the epilogue branches back, so no MMA follows these stores.",
             [f"{B2}:1131", f"{B2}:1143", f"{B2}:1144", f"{B2}:1179", f"{B2}:1217"], "no", FP_NOTE,
             cause="bar0-hub", detail="the bar 0 hub pairs an epilogue barrier with a loop barrier (as main-block A34)")
    setv(records, select(records, "b2_flashinfer_6138", "relaxed", src="msa_decode_nvfp4_specialized.cu:1768"),
         "fenced-on-route",
         "The predicted bar 0 hub extra of the pinned kernel (record Change 'relaxed appears', note "
         "b2_flashinfer_6138.md:84-87): Q staging `:1786`, bookkeeping `:1666-1849`, sS `:1939` and the epilogue "
         "`:2105` reach the four MMAs only through in(bar) -> hub -> out(bar); in the kernel each writer passes "
         "its fence `:1877`/`:1899`/`:2012`/`:2066` before the MMA's barrier, or the store follows the last MMA "
         "(tag alt-route-fenced).",
         [f"{B2}:1786", f"{B2}:1877", f"{B2}:1878", f"{B2}:2012", f"{B2}:2013"], "no", FP_NOTE, cause="bar0-hub",
         detail="the bar 0 hub joins the pinned kernel's barriers and skips the writers' fences")
    setv(records, select(records, "b2_flashinfer_6138", "relaxed", src="msa_decode_nvfp4_specialized.cu:1746"),
         "fenced-on-route",
         "tcgen05.alloc's TMEM-address slot (pinned kernel) reaches the MMA only through the bar 0 hub; every "
         "thread passes the fence `:1877` before the first MMA's barrier (tag alt-route-fenced). " + TMEM_ALLOC + ".",
         [f"{B2}:1746", f"{B2}:1877", f"{B2}:1878"], "no", FP_NOTE, cause="bar0-hub",
         detail="the bar 0 hub skips the fence :1877 after the alloc-slot hand-off")
    setv(records, select(records, "b2_flashinfer_6138", "relaxed", src="msa_decode_nvfp4_specialized.cu:802"),
         "model-only", TMEM_ALLOC + "; the general kernel has no proxy fence on any route (program-order layer).",
         [f"{B2}:802", f"{B2}:881"], "unknown", "tcgen05.alloc protocol; SASS not checked", mor="other")

    # ------------------------------------------------------------------ H2 FBGEMM HSTU #5637: no background
    # (the after has only Issuer findings outside the sites; the model's predicted Relaxed sO -> TMA
    # load background via the [mbar] hub does not occur in the real PTX)

    # ------------------------------------------------------------------ B4 TileLang #1850 (0.1.9)
    for tgt in ("gemm.sm_90a.cu:86", "gemm.sm_90a.cu:106"):
        setv(records, select(records, "b4_tilelang_1850", "relaxed", src="gemm.sm_90a.cu:73", tgt=tgt), "candidate",
             "The pipelined epilogue that the fix leaves unfenced (note b4_tilelang_1850.md:125-139): the last two "
             "stages' cp.async writes complete at `cp_async_wait<2>` `:73` / `<0>` `:93` -> `__syncthreads :74/:94` "
             "-> `wgmma_ss` `:86/:106`, with no fence.proxy.async (0.1.9 fences only inside the loop, `:60`). "
             "Same shape as #1850 itself. Fix-commit version under the bug's non-default flags (gemm v1, TMA "
             "lowering and warp specialization off). Seen while triaging, outside the proxy model and not verified: "
             "0.1.9's epilogue waits `cp_async_wait<2>` (`:73`, PTX `cp.async.wait_group 2` at 1194) where 0.1.8 "
             "waits `cp.async.wait_group 1` (before.sm_90a.ptx:1209); with 32 groups committed, the first epilogue "
             "wgmma's stage (k-tile 30, committed at k=28) is then not covered by the wait, a possible cp.async "
             "completion race.",
             [f"{B4}:73", f"{B4}:74", f"{B4}:81", f"{B4}:86", f"{B4}:93", f"{B4}:106", f"{B4P}:1194"],
             "unknown", "SASS not checked")
    for tgt in ("gemm.sm_90a.cu:86", "gemm.sm_90a.cu:106"):
        setv(records, select(records, "b4_tilelang_1850", "relaxed", src="gemm.sm_90a.cu:51", tgt=tgt),
             "fenced-on-route",
             "The loop's cp.async completion (`cp_async_wait<2>` `:51`) reaches the epilogue wgmma only through "
             "in(bar :52) -> hub -> out(bar :74/:94); every thread executes the loop fence `:60` after `:52` in the "
             "same iteration (tag alt-route-fenced). The epilogue's own unfenced stages are the candidate groups.",
             [f"{B4}:51", f"{B4}:52", f"{B4}:60", f"{B4}:74", f"{B4P}:815"], "no", FP_NOTE, cause="bar0-hub",
             detail="the bar 0 hub pairs the loop barrier with an epilogue barrier and skips the loop fence")

    # ------------------------------------------------------------------ B6 Triton #6405 (3.4.0)
    setv(records, select(records, "b6_triton_6405", "relaxed", src="03_matrix_multiplication_kernels.py:81"),
         "fp-infeasible",
         "Epilogue convert-layout stores through shared (`:81`) after the last tcgen05.mma: the witness goes "
         "epilogue bar -> bar 0 hub -> the MMA's barrier. Tutorial 03 is not persistent (one tile per program) "
         "and every thread runs the same barrier sequence, so no MMA follows (predicted in the note).",
         [f"{B6}:81", f"{B6}:65", f"{B6N}:84"], "no", FP_NOTE, cause="bar0-hub",
         detail="the bar 0 hub pairs the epilogue barrier with the mainloop's (as main-block A34)")
    setv(records, select(records, "b6_triton_6405", "relaxed", src="03_matrix_multiplication_kernels.py:7", onelo=False),
         "fenced-on-route",
         "tcgen05.alloc slot -> bar.sync -> ... -> the MMA: the 3.4.0 fix fences in every thread before the MMA's "
         "bar.sync, so the executed route is fenced; the witness (PTX 46 -> 48 -> [bar 0] -> 1556 -> 1571) skips "
         "it through the hub (tag alt-route-fenced). " + TMEM_ALLOC + ".",
         [f"{B6}:7", f"{B6}:65", f"{B6N}:72", "corpus/out/bugs/b6_triton_6405/after.sm_100a.ptx:1554"], "no", FP_NOTE, cause="bar0-hub",
         detail="the bar 0 hub skips the fix's fence after the alloc-slot hand-off")
    one_location(records, select(records, "b6_triton_6405", "relaxed", onelo=True),
                 "the tcgen05.alloc slot vs the MMA operands, through the bar 0 hub.", [f"{B6}:7", f"{B6}:65"])

    # ------------------------------------------------------------------ A1 TileLang #2634 (0.1.15), Strict-only
    setv(records, select(records, "a1_tilelang_2634", "strict", src="issue2634_sparse.sm_90a.cu:79"), "model-only",
         "Strict-only: the in-place B_s read `:79` is consumed (added and stored back at `:85`) before the next "
         "named barrier `:76`/`:92`, which Strict takes as the first release; the hand-off to the TMA producer is "
         "the empty-barrier arrive `:120-121`, after every thread's fence `:108` (as main-block issue2634_dense).",
         [f"{A1}:79", f"{A1}:85", f"{A1}:76", f"{A1}:92", f"{A1}:108", f"{A1}:121"], "unknown",
         "PTX-level reg-consumed; SASS not checked", mor="reg-consumed")
    setv(records, select(records, "a1_tilelang_2634", "strict", src="issue2634_sparse.sm_90a.cu:72"), "fp-disjoint",
         "E_s (`buf_dyn_shmem + 49152`, 2 KB) is written generically `:72` and read generically into E_local "
         "`:102`; no async op touches it (wgmma_sp reads A_s/B_s, the TMA loads write A_s `[32768, 49152)` and "
         "B_s `[0, 32768)`), as main-block A30.",
         [f"{A1}:24", f"{A1}:25", f"{A1}:26", f"{A1}:72", f"{A1}:102"], "no", FP_NOTE, cause="other",
         detail="address: disjoint fixed shared-memory offsets the analysis cannot separate (E_s vs A_s/B_s in buf_dyn_shmem)")

    # ------------------------------------------------------------------ H3 DeepEP #642 (merged d4f41e4)
    I3, U3 = H3 + "internode_ll.cu", H3 + "utils.cuh"
    for src, tgt in (("internode_ll.cu:1059", "utils.cuh:402"), ("internode_ll.cu:660", "utils.cuh:402"),
                     ("internode_ll.cu:660", "utils.cuh:414")):
        setv(records, select(records, "h3_deepep_642", "relaxed", src=src, tgt=tgt, onelo=False), "fp-infeasible",
             "Receive-phase shared accesses (the producer's cast_info read `:1059`; logfmt_check_amaxmin's "
             "log_amax/log_amin/cast_info stores `:660-668`) reach the **send-phase** TMA load (`:827` via `:857/:869`) "
             "or TMA store (`:885`/`:900`), which run earlier in the same launch (send phase, then "
             "`cg::this_grid().sync()` `:976`, then the receive phase; no loop around both). The witness goes back "
             "through the wildcard [mbar] hub (a receive-phase mbarrier joined with the send loop's full_barriers "
             "wait `:872`), as the H3 note predicts (corpus/bugs/notes/h3_deepep_642.md:154-157).",
             [f"{I3}:1059", f"{I3}:660", f"{I3}:872", f"{I3}:976", f"{I3}:857", f"{I3}:885"], "no", FP_NOTE,
             cause="mbar-hub", detail="the wildcard [mbar] hub routes the receive phase back into the earlier send phase")
    setv(records, select(records, "h3_deepep_642", "relaxed", src="internode_ll.cu:580"), "model-only",
         "WAR on the send stage: logfmt_encode reads tma_buffers[stage] (`ld_buffer[k]` `:580`), and the stage is "
         "reloaded by the elected lane's TMA load kNumStages iterations later (`:857/:869`, after "
         "`tma_store_wait`), or overwritten by the receive phase's TMA load (`:1063`) after the grid sync. The fence "
         "`tma_store_fence()` `:629` runs only when the lane group casts; otherwise no proxy fence follows the "
         "read. The read's registers are consumed (amax/amin, warp reductions `:580-595`) before any hand-off "
         "(tag reg-consumed).",
         [f"{I3}:580", f"{I3}:584", f"{I3}:629", f"{I3}:857", f"{I3}:869", f"{I3}:1063"], "unknown",
         "PTX-level reg-consumed; SASS not checked", mor="reg-consumed")
    for tgt in ("utils.cuh:402", "utils.cuh:414"):
        setv(records, select(records, "h3_deepep_642", "relaxed", src="internode_ll.cu:976", tgt=tgt), "fp-disjoint",
             "The source is cooperative groups' grid barrier (`cg::this_grid().sync()` `:976`, "
             "`atom.add.release.gpu` / acquire polling on the `arrived` word, `cooperative_groups/details/sync.h:126`): "
             "a global-memory word reached through a generic pointer (tags generic, maybe), which the analysis cannot "
             "place outside shared memory. No shared location is involved.",
             [f"{I3}:976", "/opt/cuda/targets/x86_64-linux/include/cooperative_groups/details/sync.h:126"], "no",
             FP_NOTE, cause="other",
             detail="address: a generic pointer to global memory (the grid barrier word) that the analysis cannot place")
    setv(records, select(records, "h3_deepep_642", "relaxed", src="internode_ll.cu:599", tgt="utils.cuh:414"),
         "candidate",
         "Send phase, LogFMT: the division leader stores amax/amin into meta_buffers (`*shared_amaxmin = ...` "
         "`:599`), `__syncwarp` `:600`; the only proxy fence is `tma_store_fence()` `:629`, inside `if (enable_cast)`. "
         "After the hidden loop the elected lane TMA-stores meta_buffers (`tma_store_1d(meta_buffers, ...)` "
         "`:899-900`). If the writer's remaining divisions do not cast (data-dependent: amax above the threshold), "
         "no fence.proxy.async separates the generic store from the async read. The group also holds the "
         ":599 -> data TMA store `:885` pairs (tma_buffers, disjoint). Listed by agent C1 as a follow-up "
         "(H3 note); untouched by #642. Fix-commit version.",
         [f"{I3}:599", f"{I3}:600", f"{I3}:629", f"{I3}:899", f"{I3}:900", f"{I3}:815"], "unknown", "SASS not checked")
    setv(records, select(records, "h3_deepep_642", "relaxed", src="internode_ll.cu:599", tgt="utils.cuh:402"),
         "model-only",
         "Shared memory reused across the grid sync with no proxy fence: the send phase's meta_buffers store "
         "(`:599`, at `smem_buffer + warp_id * stride + kNumStages * (kNumTMABufferBytes + 16)`, `:810/:815`) and "
         "the receive phase's TMA load into tma_ld_buffers (`:1063`, re-carved from the same `smem_buffer` at "
         "`:997-1003`) are ordered only by `cg::this_grid().sync()` `:976` and the group `bar.sync` `:1027` (WAW, "
         "generic -> async). The other pairs are false: :599 -> the send loop's own TMA loads (tma_buffers, a "
         "disjoint offset) and the receive producer's log_amax/cast_info stores `:660-668` -> its TMA load "
         "(disjoint offsets; or back into the send phase through the [mbar] hub). Text-level only: the stores "
         "complete long before the grid sync. Listed by agent C1 as a follow-up (H3 note).",
         [f"{I3}:599", f"{I3}:810", f"{I3}:815", f"{I3}:976", f"{I3}:997", f"{I3}:1003", f"{I3}:1063"], "no",
         "WAW whose generic stores are complete (a grid barrier older than the TMA write); text-level only",
         mor="other")

    # ------------------------------------------------------------------ B3 TensorRT-LLM #17621 (merged)
    # Roles: the sender loop (doSend :820-875: g2sAllFields TMA load :442 via :628, packAllFields memmove
    # :484/:489, protoPack ll128 :108-111, generic startWorkspaceS2GReg :581) has no proxy fence; the
    # receiver (doReceive: startWorkspaceG2S :592 via :916, protoUnpack ll128 :135/:140, unpack memmove,
    # s2gAllFields with the fix's fence :692, startFieldS2G :459 via :697) fences before every S2G.
    T3, L3, Q3 = B3 + "fusedMoeCommKernels.cu", B3 + "ll128Proto.cuh", B3 + "cudaAsyncOps.cuh"
    WH = "one warp hub joins every bar.warp.sync (__syncwarp), so a route can leave any __syncwarp and enter any other"
    for src in ("cudaAsyncOps.cuh:145", "fusedMoeCommKernels.cu:1328", "fusedMoeCommKernels.cu:489", "ll128Proto.cuh:140"):
        setv(records, select(records, "b3_trtllm_17621", "relaxed", src=src, tgt="cudaAsyncOps.cuh:166"),
             "fenced-on-route",
             "Generic shared writes -> the receiver's per-field S2G (`startFieldS2G` `:459`, called at `:697`). Every "
             "lane runs the fix's `fence_view_async_shared()` `:692` and `__syncwarp` `:693` in s2gAllFields before "
             "any S2G, after all of its own writes (unpack memmove `:489`, protoUnpack ll128 `:140`, the basic-field "
             "ldgsts `cudaAsyncOps.cuh:145`, s2gKernel's preload `:1328`). The witnesses use the warp hub "
             "(layer warp): " + WH + ", skipping :692 (the B3 note's predicted imprecision, b3_trtllm_17621.md:74).",
             [f"{T3}:692", f"{T3}:693", f"{T3}:697", f"{T3}:459", f"{L3}:140", f"{T3}:489"], "no", FP_NOTE,
             cause="warp-hub", detail=WH)
    for src in ("fusedMoeCommKernels.cu:484", "ll128Proto.cuh:135", "ll128Proto.cuh:50"):
        setv(records, select(records, "b3_trtllm_17621", "relaxed", src=src, tgt="cudaAsyncOps.cuh:156"),
             "model-only",
             "WAR generic read -> the next token's TMA load into the same per-warp shared buffer (`:442` via "
             "`:628`, or `:592` via `:916`). Sender reads (pack memmove `:484`, protoPack `ll128:108`, "
             "startWorkspaceS2GReg `:581`) are never followed by a proxy fence; the receiver's head/tail read `:464` "
             "comes after the fence `:692` (the note's 'not changed by the fix'). Every read's value is consumed "
             "before the next __syncwarp (stored back to shared, to global, or compared). Receiver reads before "
             ":692 (protoUnpack `ll128:135`, the flag check `ll128:50`) are fenced; their witnesses use the warp hub.",
             [f"{T3}:484", f"{T3}:489", f"{T3}:464", f"{T3}:581", f"{L3}:50", f"{L3}:135", f"{T3}:628", f"{T3}:916"],
             "unknown", "PTX-level reg-consumed; SASS not checked", mor="reg-consumed")
    setv(records, select(records, "b3_trtllm_17621", "relaxed", src="cudaAsyncOps.cuh:145", tgt="cudaAsyncOps.cuh:156"),
         "model-only",
         "The basic fields' ldgsts (cp.async `:613-614`) complete at `cp_async_wait_group<0>` (`cudaAsyncOps.cuh:145`, "
         "waitG2SBasicFields `:645`) and are read (pack / s2gBasicFields) before the next token's TMA load can "
         "overwrite the buffer; no proxy fence on the sender path (WAW, completed cp.async). Routes into the "
         "receiver's G2S (`:592`) are another warp role.",
         [f"{Q3}:145", f"{T3}:613", f"{T3}:645", f"{T3}:628"], "unknown", "cp.async completed at wait_group 0; SASS not checked",
         mor="cpasync-completed")
    setv(records, select(records, "b3_trtllm_17621", "relaxed", src="fusedMoeCommKernels.cu:489", tgt="cudaAsyncOps.cuh:156"),
         "model-only",
         "WAW on the sender: packAllFields' memmove writes (`:489`), protoPack's flag/tail writes (`ll128:109/:111`) "
         "and the NVFP4 quantize writes (`:183-196`) -> `__syncwarp` -> the next token's TMA load into the same "
         "buffer (`:442` via `:628`), with no proxy fence anywhere in doSend. Text-level missing fence; in practice "
         "the warp reads every written byte back (startWorkspaceS2GReg `:581`, then `__syncwarp` `:583`) before the "
         "next load is issued, so the stores are complete.",
         [f"{T3}:489", f"{L3}:109", f"{L3}:111", f"{T3}:183", f"{T3}:581", f"{T3}:583", f"{T3}:628"], "unknown",
         "WAW, stores read back before the hand-off; SASS not checked", mor="other")
    setv(records, select(records, "b3_trtllm_17621", "relaxed", src="ll128Proto.cuh:140", tgt="cudaAsyncOps.cuh:156"),
         "fenced-on-route",
         "Receiver writes (protoUnpack `ll128:140`, unpack memmove `:489`) -> the next token's FIFO load "
         "(`:592` via `:916`): s2gAllFields' fence `:692` lies between them on every executed receiver route; the "
         "witnesses use the warp hub (layer warp). Caveat: the `:489` instances were not separated by inlining "
         "frame (packAllFields vs unpackAllFields); a packAllFields instance here would be the sender WAW of the "
         "`:489 -> :156` group (model-only), which changes the text-level count by at most one and the bug level "
         "not at all.",
         [f"{L3}:140", f"{T3}:489", f"{T3}:692", f"{T3}:916", f"{T3}:592"], "no", FP_NOTE, cause="warp-hub", detail=WH)

    # ------------------------------------------------------------------ B5 FlashInfer #7428 (merged)
    K5 = B5 + "cake_stepfun_moe/cake_stepfun_moe_c16c727913eac39c7f25_kernel.cu"
    B7 = ("the named barrier 7 hub (one hub per barrier id, the same imprecision as the bar 0 hub) pairs an earlier "
          "`barrier.sync 7` with the one after the epilogue fence")
    setv(records, select(records, "b5_flashinfer_7428", "relaxed", src="kernel.cu:377"), "fenced-on-route",
         "Epilogue amax scratch (`amax_smem[...] = bm0/bm1` `:376-377`, at `smem_raw + 214016`) -> the C TMA store "
         "(`tma_store_4d`, reading epi_pairs at `smem_raw + 197632`, 16 KB, disjoint). Every executed route passes "
         "the epilogue fence `:443` before `barrier.sync 7` `:444`; the witness (PTX 1019 -> 3047 -> [bar 7] -> 4558 "
         "-> 4589) skips it through the barrier-7 hub (tag alt-route-fenced).",
         [f"{K5}:118", f"{K5}:120", f"{K5}:377", f"{K5}:380", f"{K5}:443", f"{K5}:444", f"{K5}:448"], "no", FP_NOTE,
         cause="bar0-hub", detail=B7)
    setv(records, select(records, "b5_flashinfer_7428", "relaxed", src="kernel.cu:195"), "fenced-on-route",
         "tcgen05.alloc's TMEM-address slot (`smem_raw + 240`, `:192-195`) -> the C TMA store through the barrier-7 "
         "hub; the epilogue fence `:443` precedes `barrier.sync 7` `:444` on every executed route. " + TMEM_ALLOC + ".",
         [f"{K5}:192", f"{K5}:195", f"{K5}:443", f"{K5}:444"], "no", FP_NOTE, cause="bar0-hub", detail=B7)
    setv(records, select(records, "b5_flashinfer_7428", "strict", src="kernel.cu:203"), "fp-disjoint",
         "Strict-only hand-offs of every thread's read of the TMEM-address slot (`taddr = tmem_addr_storage[0]` "
         "`:203`, at `smem_raw + 240`) at each later release (barrier 7, the mbarrier arrives, tcgen05.commit, the "
         "final bar.sync). No async op ever writes that slot: TMA loads write A/B at `+1024`/`+99328`, the SF "
         "copies go to TMEM, CLC writes work_response at `+224256`; the mbarriers sit in `[0, 240)`.",
         [f"{K5}:112", f"{K5}:114", f"{K5}:126", f"{K5}:134", f"{K5}:192", f"{K5}:203"], "no", FP_NOTE, cause="other",
         detail="address: disjoint fixed shared-memory offsets the analysis cannot separate (the TMEM-address slot)")

    # ------------------------------------------------------------------ B1 Triton #7262 (3.5.0; our kernel)
    setv(records, select(records, "b1_triton_7262", "relaxed"), "fenced-on-route",
         "tl.sum's reduction scratch stores (`standard.py:291`, Triton 3.5.0) -> the next tile's TMA load "
         "(`:14`): the executed route crosses the loop back edge, `bar.sync`, the fix's unpredicated "
         "fence.proxy.async and `bar.sync` before the load; the witness (PTX 1904 -> [bar 0] -> 206 -> 217) "
         "skips that fence through the hub (tag alt-route-fenced).",
         [f"{B1}:13", f"{B1}:14", f"{B1}:15", f"{B1P}:204"], "no", FP_NOTE, cause="bar0-hub",
         detail="the bar 0 hub pairs the reduction barrier with the barrier after the fix's fence")


def finish(records):
    out = []
    for k in sorted(records, key=P.key_str):
        rec = records[k]
        if rec.get("category") is None:
            rec["category"] = "untriaged"
            rec["reason"] = "not triaged in the wave-3 time box"
            rec["source"] = "new, P8 after-builds"
            rec["checked_by"] = "nobody (untriaged)"
        rec.setdefault("hw_window", "unknown")
        rec.setdefault("hw_note", "")
        if rec["category"] in P.FP_CATEGORIES and not rec.get("cause"):
            raise SystemExit(f"no cause: {rec['key_str']}")
        r = {f: rec[f] for f in ORDER if f in rec}
        r.update({f: v for f, v in rec.items() if f not in r})
        out.append(r)
    return out


if __name__ == "__main__":
    marks = P.load_marks(P.AFTER_SITES)
    groups = P.site_groups(P.AFTER_JSONL, marks, "drop")
    records = {k: base_record(k, g) for k, g in groups.items()}
    hand(records)
    out = finish(records)
    path = sys.argv[1] if len(sys.argv) > 1 else P.TRIAGE_AFTER
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    print(len(out), "records", Counter(r["category"] for r in out))
