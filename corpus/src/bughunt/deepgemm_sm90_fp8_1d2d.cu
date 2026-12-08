// Bug-hunt stub: DeepGEMM SM90 FP8 GEMM with 1D2D scaling (per-128-channel A scales, 128x128-block
// B scales), D = A * B^T in bf16.
//   upstream: deepseek-ai/DeepGEMM @ 09e7d8e7edfb12b84042526bff814844b2c1dbbf
//             deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh (a JIT header)
//   build:    corpus/build.py deepgemm_sm90_fp8_1d2d, against third_party/cutlass (v4.9.0,
//             0383f97); DeepGEMM pins its cutlass submodule at f3fde58 (2025-09-24).
//
// DeepGEMM compiles this header at run time: csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp
// generates a TU that takes the address of one instantiation. This stub is that TU with one
// configuration filled in, the one SM90ArchSpec (csrc/jit_kernels/heuristics/sm90.hpp) yields for
// fp8_gemm_nt with the default compiled_dims "nk" on a DeepSeek-V3 shape from tests/generators.py
// (N = 4096, K = 7168, bf16 output), BLOCK_M = BLOCK_N = 128, no multicast:
//   kMajorSFB          K                 (sfb is [N/128, K/128], K contiguous)
//   SHAPE_M/N/K        0, 4096, 7168     ("nk": M is a run-time argument)
//   kNumGroups         1                 (GemmType::Normal)
//   BLOCK_M/N/K        128, 128, 128     (BLOCK_K = 128 * 8 / 8 bits for fp8)
//   swizzle A/B/D      128, 128, 128     (get_swizzle_mode: 128 B of fp8, 256 B of bf16 -> 128)
//   kNumStages         5                 ((232448 - 32768 - 256 - 224) / (16384 + 16384 + 512))
//   TMA/math threads   128, 256          (get_launch_config: block_m > 64 -> 2 math warpgroups)
//   multicast          1, false          (cluster 1x1; the heuristic may also pick 2)
//   kNumSMs            132               (H100 SXM / H800)
//   cd_dtype_t         cutlass::bfloat16_t
//
// Shim: deep_gemm/common/math.cuh:77 (fast_exp_ftz, unused by this kernel) calls __fmul2_rn,
// which CUDA 13.5 declares only for __CUDA_ARCH__ >= 1000 (crt/sm_100_rt.h:71), so the sm_90a
// device pass fails on an undeclared identifier. The shim gives it the same rounding
// (two __fmul_rn) for the sm_90 device pass only; it emits no code unless fast_exp_ftz is used.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000
__device__ __forceinline__ float2 __fmul2_rn(float2 a, float2 b) {
    return make_float2(__fmul_rn(a.x, b.x), __fmul_rn(a.y, b.y));
}
#endif

#include <deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh>

using namespace deep_gemm;

// Same form as the JIT-generated TU (csrc/jit_kernels/impls/sm90_fp8_gemm_1d2d.hpp:31-48).
static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm90_fp8_gemm_1d2d_impl<
        cute::UMMA::Major::K,
        0, 4096, 7168,
        1,
        128, 128, 128,
        128, 128, 128,
        5,
        128, 256,
        1, false,
        132, GemmType::Normal,
        cutlass::bfloat16_t
    >);
    (void)ptr;
}
