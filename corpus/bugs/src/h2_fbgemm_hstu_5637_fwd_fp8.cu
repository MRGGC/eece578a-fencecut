// P8 bug corpus, h2_fbgemm_hstu_5637 (corpus/bugs/h2_fbgemm_hstu_5637.py): FBGEMM HSTU forward, sm90,
// FP8 (e4m3), hdim 128, no rab, no mask. This is the file generate_kernels.py writes as
// hstu_hopper/instantiations/hstu_fwd_hdim128_e4m3_sm90.cu (template arguments: Arch, T, Headdim,
// Has_rab, Is_local, Is_causal, Is_context, Is_target, Is_delta_q).
// Upstream: pytorch/FBGEMM 3c4ae35dab80e99a3d24d0a91e58fca7da15d1db (fbgemm_gpu/experimental/hstu/src/
// hstu_hopper/), staged with the external/cutlass pin jwfromm/cutlass 2f83c10b861c1215c029709bd1d1f9214f997adf.
// No copy and no patch of upstream code here: hstu_fwd_launch_template.h is included unchanged.
#include "hstu_fwd_launch_template.h"

template void run_hstu_fwd_<90, cutlass::float_e4m3_t, 128, false, false, false, false, false, false>
                           (Hstu_fwd_params& params, cudaStream_t stream);
