// Figure 2 of the proposal as a runnable kernel. SYNTHETIC: built for this project, not taken
// from any library.
//
//   prologue   every thread copies part of Q into shared memory with non-bulk cp.async
//              (generic proxy) and waits for it
//   loop       N iterations:
//                thread 0 starts a bulk TMA load of the next K tile, everyone waits on the mbarrier
//                rare branch (rare[it] != 0, k times): threads mask K with st.shared
//                join: bar.sync, then thread 0 bulk-stores Q and K to global (async proxy reads)
//
// The proposal draws wgmma as the async reader; here it is a bulk TMA store, so that the output
// can be checked exactly. The control flow and the generic -> async hand-offs are the same.
//
// The fence placement is chosen at compile time:
//   PLACEMENT_NONE     no fence (missing: Q after the prologue, K after the rare branch)
//   PLACEMENT_GUIDE    every thread, after the prologue wait and before every join barrier
//                      (the Programming Guide's pattern): N + 1 fences per thread
//   PLACEMENT_ISSUER   thread 0, right before the stores (at-use, issuer only): N fences, one thread
//   PLACEMENT_MINCUT   every thread, after the prologue wait and inside the rare branch: 1 + k per thread

#include <cstdint>

#define THREADS 128
#define Q_WORDS 1024   // 4 KB
#define K_WORDS 1024   // 4 KB

#if !defined(PLACEMENT_NONE) && !defined(PLACEMENT_GUIDE) && !defined(PLACEMENT_ISSUER) && !defined(PLACEMENT_MINCUT)
#error "define one PLACEMENT_*"
#endif

__device__ __forceinline__ uint32_t smem(const void *p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void fence_proxy_async()
{
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

extern "C" __global__ void __launch_bounds__(THREADS)
fig2(const int *q_in, const int *k_in, int *out, const int *rare, int iterations)
{
    __shared__ alignas(128) int q[Q_WORDS];
    __shared__ alignas(128) int k[K_WORDS];
    __shared__ alignas(8) uint64_t k_full;
    const int tid = threadIdx.x;

    // prologue: Q through the generic proxy
    const int *q_src = q_in + blockIdx.x * Q_WORDS;
    for (int i = tid * 4; i < Q_WORDS; i += THREADS * 4)
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(smem(q + i)), "l"(q_src + i) : "memory");
    asm volatile("cp.async.wait_all;" ::: "memory");
#if defined(PLACEMENT_GUIDE) || defined(PLACEMENT_MINCUT)
    fence_proxy_async();
#endif
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smem(&k_full)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    for (int it = 0; it < iterations; it++) {
        if (tid == 0) {
            const int *k_src = k_in + (size_t(blockIdx.x) * iterations + it) * K_WORDS;
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                         ::"r"(smem(&k_full)), "r"(K_WORDS * 4) : "memory");
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         ::"r"(smem(k)), "l"(k_src), "r"(K_WORDS * 4), "r"(smem(&k_full)) : "memory");
        }
        asm volatile("{\n"
                     "\t.reg .pred done;\n"
                     "WAIT_K:\n"
                     "\tmbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
                     "\t@!done bra WAIT_K;\n"
                     "}" ::"r"(smem(&k_full)), "r"(it & 1) : "memory");

        if (rare[it]) {
            for (int i = tid * 8; i < K_WORDS; i += THREADS * 8)
                k[i] = -1;
#if defined(PLACEMENT_MINCUT)
            fence_proxy_async();
#endif
        }
#if defined(PLACEMENT_GUIDE)
        fence_proxy_async();
#endif
        __syncthreads();

        if (tid == 0) {
#if defined(PLACEMENT_ISSUER)
            fence_proxy_async();
#endif
            int *dst = out + (size_t(blockIdx.x) * iterations + it) * (Q_WORDS + K_WORDS);
            asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                         ::"l"(dst), "r"(smem(q)), "r"(Q_WORDS * 4) : "memory");
            asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                         ::"l"(dst + Q_WORDS), "r"(smem(k)), "r"(K_WORDS * 4) : "memory");
            asm volatile("cp.async.bulk.commit_group;" ::: "memory");
            asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        }
        __syncthreads();   // the next TMA load may overwrite K only after the store has read it
    }
}
