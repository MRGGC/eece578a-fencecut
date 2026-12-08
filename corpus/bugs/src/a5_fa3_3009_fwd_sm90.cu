// P8 bug corpus, a5_fa3_3009 (corpus/bugs/a5_fa3_3009.py): FlashAttention-3 forward, sm90, hdim 128,
// fp16, the two cp.async variants of corpus/src/bughunt/fa3_fwd_sm90.cu in one translation unit, so
// one PTX file (one build per version and arch) holds both kernels:
//   PackGQA + Varlen               (Q by cp.async: the path PR Dao-AILab/flash-attention#3009 fixes)
//   PagedKVNonTMA + PackGQA + Varlen (Q by cp.async, fixed by the PR; K/V by cp.async, not changed)
// Upstream: flash-attention a135446e42dc6af8c8e9047d55ec7632dc09dfe9 (hopper/), staged with the
// csrc/cutlass submodule pin NVIDIA/cutlass 7127592069c2fe01b041e174ba4345ef9b279671 (include/).
// No copy and no patch of upstream code here: flash_fwd_launch_template.h is included unchanged.
#include "flash_fwd_launch_template.h"

// run_flash_fwd<Arch, kHeadDim, kHeadDimV, ClusterM, Element, ElementOut, Is_causal, Is_local,
//               Has_softcap, Varlen, PagedKVNonTMA, AppendKV, HasQv, PackGQA, Split, V_colmajor>
template void run_flash_fwd<90, 128, 128, 1, cutlass::half_t, cutlass::half_t, false, false,
                            false, true, false, false, false, true, false, false>(
    Flash_fwd_params &params, cudaStream_t stream);
template void run_flash_fwd<90, 128, 128, 1, cutlass::half_t, cutlass::half_t, false, false,
                            false, true, true, false, false, true, false, false>(
    Flash_fwd_params &params, cudaStream_t stream);
