// Bug-hunt stub: ThunderKittens rotary embedding on the lcsf (load-compute-store-finish) template.
//   upstream: HazyResearch/ThunderKittens @ 67845f5fa48d05343dbbc1ba1403f11061f08d2d
//             kernels/rotary/rotary.cu, prototype/lcsf/lcsf.cuh
//   build:    corpus/build.py tk_rotary (flags as kernels/common.mk for ARCH=SM90, minus host/link flags)
//
// No copy and no patch: rotary.cu is included unchanged. Without TORCH_COMPILE it includes its own
// standalone harness (kernels/rotary/harness.impl: plain host code, no torch), which launches
// kittens::prototype::lcsf::kernel<rotary_template<64>> (harness ATTN_D = 64). The torch binding
// also dispatches head dim 128, so that instantiation is added explicitly below. The PTX entries are
// therefore the two lcsf::kernel<rotary_template<D>> instantiations, D = 64 and 128.
//
// Under test (fencecut-plan §C P3, target 1): consumer::compute does warp::load (ldmatrix from the
// input slot) -> arrive(inputs_finished) -> [producer] wait -> tma::load_async into the same slot,
// with no fence.proxy.async; and warp::store into the output slot -> arrive(outputs_arrived) ->
// [producer] tma::store_async.
// Shim: harness.impl uses std::chrono without including <chrono> (upstream builds only in torch mode
// get it transitively); host-only, no effect on the device code.
#include <chrono>
#include "../../../third_party/thunderkittens/kernels/rotary/rotary.cu"

template __global__ void kittens::prototype::lcsf::kernel<rotary_template<128>>(
    const __grid_constant__ typename rotary_template<128>::layout::globals);
