// Condition X traffic kernel (P11 C3), shared by pilot_rotary.cu (with TK rotary) and traffic.cu (a cubin
// for comp_twin.py). Must stay at <= 8 registers per thread: rotary leaves 256 registers per SM
// sub-partition (16,384 - 3 warps x 32 x 168), i.e. one warp of 8 (STATIC.md, co-residency).
#pragma once
// Shared-memory traffic: each lane loads and stores one shared word at a 32-byte lane stride (lanes l and l + 4
// share a bank: 8-way conflicts), for dur_ns. Thread 0 of each CTA sets started[blockIdx.x] (mapped host memory)
// once it runs. Written to stay at <= 8 registers (checked at run time): no end stamps, which cost registers
// (a stamped version compiled to 12-18). Overlap is shown instead by (1) every traffic CTA has started before
// rotary is launched, (2) the traffic stream is still busy when rotary's stream completes, and (3) rotary's
// kernel time stays near its quiet time instead of the traffic duration; with one traffic CTA per SM and
// rotary's 132 CTAs at one per SM all resident together, every rotary CTA then shared its SM with traffic.
extern "C" __global__ void __launch_bounds__(128) traffic_s(unsigned dur_ns, unsigned char *started) {
  __shared__ unsigned s[256];
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(s)) + ((threadIdx.x * 32) & 1023);
  unsigned t0, t;
  asm volatile("mov.u32 %0, %%globaltimer_lo;" : "=r"(t0));
  if (threadIdx.x == 0) asm volatile("st.volatile.global.u8 [%0], 1;" ::"l"(started + blockIdx.x) : "memory");
  do {
    unsigned v;
    asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
    asm volatile("st.volatile.shared.u32 [%0], %1;" ::"r"(a), "r"(v + 1) : "memory");
    asm volatile("mov.u32 %0, %%globaltimer_lo;" : "=r"(t));
  } while (t - t0 < dur_ns);
}
