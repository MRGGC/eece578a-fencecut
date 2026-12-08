// Bug-hunt stub: ThunderKittens Mamba-2 forward on the lcsf template, the fenced sibling of
// tk_rotary.cu (same pipeline skeleton, prototype/lcsf/lcsf.cuh).
//   upstream: HazyResearch/ThunderKittens @ 67845f5fa48d05343dbbc1ba1403f11061f08d2d
//             kernels/mamba2/mamba2.cu, prototype/lcsf/lcsf.cuh
//   build:    corpus/build.py tk_mamba2 (flags as kernels/common.mk for ARCH=SM90, minus host/link flags)
//
// No copy and no patch: mamba2.cu is included unchanged. Without TORCH_COMPILE it includes its
// standalone harness (kernels/mamba2/harness.impl: plain host code, no torch), which launches
// kittens::prototype::lcsf::kernel<mamba2_fwd_template>, the PTX entry.
// Shim: harness.impl uses std::chrono without including <chrono>; host-only, no effect on device code.
#include <chrono>
#include "../../../third_party/thunderkittens/kernels/mamba2/mamba2.cu"
