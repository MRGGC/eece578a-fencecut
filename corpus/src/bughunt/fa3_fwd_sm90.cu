// Bug-hunt stub: FlashAttention-3 forward, sm90, hdim 128, fp16.
//   upstream: Dao-AILab/flash-attention @ a135446e42dc6af8c8e9047d55ec7632dc09dfe9, hopper/
//             (flash_fwd_launch_template.h, mainloop_fwd_sm90_tma_gmma_ws.hpp, ...)
//   cutlass:  the csrc/cutlass submodule pin at that commit, NVIDIA/cutlass @ 7127592069c2
//             (2026-01-05; third_party/cutlass-fa3, not v4.9.0)
//   build:    corpus/build.py fa3_fwd_sm90_packgqa_varlen fa3_fwd_sm90_pagedkv_varlen
//             (flags as hopper/setup.py nvcc_flags + torch's CUDAExtension defaults, -ptx, sm_90a)
//
// No copy and no patch: flash_fwd_launch_template.h is included unchanged. It needs no torch
// (only flash.h, cutlass and the hopper/ headers), so there is no shim. The upstream
// instantiation files (hopper/instantiations/flash_fwd_hdim128_fp16_*_sm90.cu) instantiate
// run_mha_fwd_<...>, which switches over causal/local/varlen/appendkv/Qv/cluster and would emit
// about 16 kernels per file; this stub instantiates run_flash_fwd directly with one point of that
// switch, so each target has one kernel entry (cutlass::device_kernel<FlashAttnFwdSm90<...>>).
//
// Target fa3_fwd_sm90_packgqa_varlen (default): the plan's FA3 target (fencecut-plan §C P3, bug-hunt
// item 2). PackGQA = true, Varlen = true: flash_api.cpp get_pack_gqa -> heuristics.h
// should_pack_gqa returns true for every varlen-q call, so this is the default kernel for varlen
// hdim-128 fp16 (non-causal, no softcap, no paged KV, no split; Varlen disables the cluster).
// Under test: Q is loaded with cp.async (PackGQA, Use_TMA_Q = false):
//   PackGQAManager::load_Q -> cpasync_barrier_arrive(barrier_Q) + barrier_Q.arrive()
//   (mainloop :839-843) -> [MMA] barrier_Q.wait (:1124/:1153) -> wgmma Q*K^T, no fence.proxy.async.
//
// Target fa3_fwd_sm90_pagedkv_varlen (-DFA3_PAGEDKV_NONTMA): PagedKVNonTMA = true (page table,
// pagedkv_tma = false; flash_api.cpp forces PackGQA for it), Varlen = true. K and V are loaded
// with cp.async by the producer warp group: PagedKVManager::load_K/load_V ->
// producer_commit(cpasync_barrier_arrive) (mainloop :751-772) -> consumer_wait -> wgmma.
#include "flash_fwd_launch_template.h"

#ifndef FA3_PAGEDKV_NONTMA
// run_flash_fwd<Arch, kHeadDim, kHeadDimV, ClusterM, Element, ElementOut, Is_causal, Is_local,
//               Has_softcap, Varlen, PagedKVNonTMA, AppendKV, HasQv, PackGQA, Split, V_colmajor>
template void run_flash_fwd<90, 128, 128, 1, cutlass::half_t, cutlass::half_t, false, false,
                            false, true, false, false, false, true, false, false>(
    Flash_fwd_params &params, cudaStream_t stream);
#else
template void run_flash_fwd<90, 128, 128, 1, cutlass::half_t, cutlass::half_t, false, false,
                            false, true, true, false, false, true, false, false>(
    Flash_fwd_params &params, cudaStream_t stream);
#endif
