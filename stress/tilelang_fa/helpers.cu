// Helper kernels for the TileLang FlashAttention stress test (stress/tilelang_fa). None of them
// touches the FA kernel: they run before/after it on its stream, or beside it on another stream.
//
//   stress     bystander CTAs co-resident with FA: each warp hammers its own 512-B shared region
//              with 4-way bank-conflicted LDS.128/STS.128 (mode 1, as the CPSC 521 litmus Context W:
//              lane stride 128 B) or streams STG.128 to a private global buffer (mode 2, as T4),
//              until *stop != 0 or timeout_ns of %globaltimer. Each CTA first checks in.
//   stamp      writes %globaltimer (brackets a batch of FA launches).
//   gate       one thread spins until every stress CTA has checked in (or a timeout), so the FA
//              launches that follow on its stream start only once the bystanders are resident.
#include <cstdint>

__device__ __forceinline__ uint64_t globaltimer_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ uint32_t smid() {
  uint32_t s;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
  return s;
}

__device__ __forceinline__ uint32_t ld_volatile_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

constexpr uint32_t kStressBytesPerWarp = 512;
constexpr uint32_t kRoundsPerCheck = 16;

// The 16-byte slot of `lane` in a 32-slot row when lanes are stride_bytes apart, folded back into the
// row (tma-litmus include/tl/stress.cuh lane_slot): stride 128 puts 4 lanes of an 8-lane phase on the
// same banks.
__device__ __forceinline__ uint32_t lane_slot(uint32_t lane, uint32_t stride_bytes) {
  const uint32_t k = stride_bytes > 16 ? stride_bytes / 16 : 1;
  return (lane * k + lane * k / 32) % 32;
}

// 24 registers (ptxas lower bound): FA holds 240 x 256 = 61,440 of the SM's 65,536 registers, so at most
// 5 bystander warps (5 x 32 x 24 = 3,840) fit beside it.
extern "C" __global__ void __maxnreg__(24) stress(uint32_t mode, uint32_t stride_bytes, const uint32_t* stop, uint32_t* checkin,
                                  uint4* gbuf, uint64_t timeout_ns, unsigned long long* rounds_out,
                                  uint32_t* smid_out, unsigned long long* times_out, uint32_t* timeouts) {
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  if (threadIdx.x == 0) {
    atomicAdd(checkin, 1u);
    smid_out[blockIdx.x] = smid();
  }
  const uint32_t base = static_cast<uint32_t>(__cvta_generic_to_shared(smem)) + warp * kStressBytesPerWarp;
  const uint32_t addr = base + lane_slot(lane, stride_bytes) * 16;
  if (mode == 1) {  // zero this warp's region first
    asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" ::"r"(base + lane * 16), "r"(0u) : "memory");
    __syncwarp();
  }
  uint4* g = gbuf + (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x);
  const uint64_t start = globaltimer_ns();
  unsigned long long n = 0;
  while (ld_volatile_u32(stop) == 0 && globaltimer_ns() - start < timeout_ns) {
    if (mode == 1) {
#pragma unroll 1
      for (uint32_t i = 0; i < kRoundsPerCheck; ++i) {
        uint32_t a, b, c, d;
        asm volatile("ld.volatile.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                     : "r"(addr) : "memory");
        asm volatile("st.volatile.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(a + 1), "r"(b), "r"(c),
                     "r"(d) : "memory");
      }
    } else if (mode == 2) {
#pragma unroll 1
      for (uint32_t i = 0; i < kRoundsPerCheck; ++i) {
        asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(g), "r"(uint32_t(n) + i), "r"(lane),
                     "r"(blockIdx.x), "r"(0u) : "memory");
      }
    }
    n += kRoundsPerCheck;
  }
  const uint64_t end = globaltimer_ns();
  if (lane == 0) rounds_out[uint64_t(blockIdx.x) * (blockDim.x / 32) + warp] = n;
  if (threadIdx.x == 0) {  // per CTA: [start, end] of warp 0's loop, and whether it ended on the timeout
    times_out[2 * blockIdx.x] = start;
    times_out[2 * blockIdx.x + 1] = end;
    if (ld_volatile_u32(stop) == 0) atomicAdd(timeouts, 1u);
  }
}

extern "C" __global__ void gate(const uint32_t* checkin, uint32_t expected, uint64_t timeout_ns, uint32_t* status) {
  if (threadIdx.x != 0) return;
  const uint64_t start = globaltimer_ns();
  while (ld_volatile_u32(checkin) < expected) {
    if (globaltimer_ns() - start > timeout_ns) {
      atomicAdd(status, 1u);
      return;
    }
  }
}

// One thread writes %globaltimer: bracketing a batch of FA launches on their stream, it gives the
// interval the stress CTAs' [start, end] must cover (overlap proof).
extern "C" __global__ void stamp(unsigned long long* out) {
  if (threadIdx.x == 0) *out = globaltimer_ns();
}
