// war_ldsm: a twin of ThunderKittens rotary's input-ring hand-off (P11 C3, personal/p11-plan.md Part 2).
//
// Consumer warp w, iteration i, slot s = i % S:
//   wait full[s] -> NLD x `ldmatrix.x4` (LDSM) of its 16 x D bf16 tile (D = 16 * NLD; 128B-swizzled, as TK's
//   st_bf<16, D>) -> [fenced: every lane fence.proxy.async.shared::cta; __syncwarp()] -> lane 0
//   mbarrier.arrive.release.cta on empty[s] -> __syncwarp() -> the loaded registers are checked (their uses
//   come after the arrive, as in rotary.cu:80-81).
// Producer: waits on empty[s], then one `cp.async.bulk.tensor.3d` (UTMALDG) per consumer warp tile reloads
// the slot with iteration i + S's tiles.
// A stale read is an LDSM that is still pending at the arrive and reads the reload: the register then holds
// iteration i + S's pattern ("future", class s+S) instead of iteration i's.
//
// Timing variants (compile time):
//   TIGHT      one producer lane spins on mbarrier.try_wait (already waiting), then reloads at once:
//              arrive.expect_tx + one tensor load per consumer warp (cw = 1 in the shipped runs);
//              empty[s] counts cw lanes, full[s] counts 1.
//   AS_ROTARY  mirrors lcsf.cuh's producer (prototype/lcsf/lcsf.cuh:164-177, rotary.cu:41-55): 4 producer
//              warps, every one polling empty[s] for every iteration, warp i % 4 issuing iteration i; lanes poll with
//              mbarrier.test_wait.parity, a test_wait of a second (output-ring) barrier, and __nanosleep(10)
//              per round; lane 0 then runs expect_bytes (mbarrier.arrive.expect_tx), one tensor load per
//              consumer warp (8), and arrive(full[s], 3); full[s] counts 4, empty[s] counts 8 (one lane-0
//              arrive per consumer warp), as TK's semaphores. `prod_delay` (cycles, runtime) pads the
//              producer path after a successful poll to rotary's measured length.
// Arms (compile time): none, fenced (rotary_fenced, stress/tk_rotary/rotary_stress.cu:11).
// Conditions (runtime, same cubin): quiet (sw = 0) and W (sw stress warps of CPSC 521 stress mode 1,
// shared-memory bank-conflict traffic, copied from tma-litmus/include/tl/stress.cuh).
//
// Every wait has a %globaltimer timeout that counts in counters[kTimeouts] and ends the loop.
#include <cstdint>

namespace twin {

struct alignas(64) TensorMap { unsigned long long opaque[16]; };

constexpr uint32_t kMaxStages = 4;
constexpr uint32_t kMaxAnomalies = 32;
constexpr uint32_t kAnomalyWords = 8;
constexpr uint32_t kStressBytesPerWarp = 512;  // tl::stress::kBytesPerWarp
constexpr uint32_t kVecBytes = 16;

enum Counter : uint32_t {
  kBadRegs = 0,      // 32-bit registers (2 bf16) that differ from iteration i's pattern
  kStaleRegs = 1,    // ... and equal iteration i + S's (the reload): stale
  kOtherRegs = 2,    // ... and equal neither
  kBadTiles = 3,     // warp-iterations with any bad register
  kTimeouts = 4,
  kAnomalyCount = 5,
  kDoneWarps = 6,    // consumer warps that finished all iterations
  kCounters = 8
};

struct Params {
  unsigned* counters;          // [kCounters]
  unsigned* anomalies;         // [kMaxAnomalies][kAnomalyWords]
  unsigned long long* stamps;  // [ctas][4]: start, end (globaltimer), smid, 0
  unsigned iters;              // iterations per consumer warp
  unsigned stages;             // S <= kMaxStages
  unsigned period;             // source tiles per CTA (i % period); period == iters: every tile unique (HBM)
  unsigned cw;                 // consumer warps (1 or 8)
  unsigned sw;                 // stress warps (0 = quiet)
  unsigned stress_mode;        // 1 = shared traffic (CPSC 521 mode 1)
  unsigned stress_arg;         // lane stride in bytes (bank conflicts)
  unsigned prod_delay;         // AS_ROTARY: cycles spun after a successful poll (0 = none)
  unsigned long long timeout_ns;
};

// ---------------------------------------------------------------------------------------- PTX helpers
__device__ __forceinline__ uint32_t lane_id() { return threadIdx.x & 31; }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
// TK wait(): mbarrier.try_wait.parity loop (include/ops/thread/util/sync.cuh:106), with a timeout.
__device__ __forceinline__ bool mbar_wait(uint32_t bar, uint32_t parity, unsigned long long timeout_ns) {
  const unsigned long long t0 = gtimer();
  while (true) {
    uint32_t ok;
    asm volatile("{\n .reg .pred P1;\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\n selp.b32 %0, 1, 0, P1;\n}"
                 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
    if (ok) return true;
    if (gtimer() - t0 > timeout_ns) return false;
  }
}
// TK test_wait() (sync.cuh:212)
__device__ __forceinline__ uint32_t mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred P1;\n mbarrier.test_wait.parity.shared::cta.b64 P1, [%1], %2;\n selp.u32 %0, 1, 0, P1;\n}"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok;
}
// TK arrive(sem) / arrive(sem, count) (sync.cuh:67, :89)
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_n(uint32_t bar, uint32_t n) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(n) : "memory");
}
// TK expect_bytes (include/ops/thread/util/tma.cuh:30)
__device__ __forceinline__ void expect_bytes(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes));
}
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const TensorMap* map, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
               ::"r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // TK include/ops/thread/util/tma.cuh:101 idiom
}
__device__ __forceinline__ uint32_t ld_volatile_shared(uint32_t a) {
  uint32_t v;
  asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}

// ------------------------------------------------- stress mode 1 (copied from tma-litmus include/tl/stress.cuh)
__device__ __forceinline__ uint32_t lane_slot(uint32_t lane, uint32_t stride_bytes) {
  const uint32_t k = stride_bytes > kVecBytes ? stride_bytes / kVecBytes : 1;
  return (lane * k + lane * k / 32) % 32;
}
__device__ __forceinline__ void shared_round(uint32_t addr) {
  uint32_t a, b, c, d;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr) : "memory");
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "r"(a + 1), "r"(b), "r"(c), "r"(d) : "memory");
}

// ------------------------------------------------------------------------------------------ the pattern
// Element (r, c) of source tile g is the integer 1 + ((37 g + 5 r + 3 c) & 127), exact in bf16. Tiles of
// iterations i and i + S (and i + 2S) differ in every element for the shipped (S, cw, period).
__device__ __forceinline__ uint32_t bf16_int(uint32_t v) { return __float_as_uint(static_cast<float>(v)) >> 16; }
__device__ __forceinline__ uint32_t pattern_pair(uint32_t g37, uint32_t rc) {
  return bf16_int(1 + ((g37 + rc) & 127)) | (bf16_int(1 + ((g37 + rc + 3) & 127)) << 16);
}
__device__ __forceinline__ uint32_t src_tile(const Params& p, uint32_t i, uint32_t w) {
  return (blockIdx.x * p.period + i % p.period) * p.cw + w;
}

// ldmatrix.x4 of the 16 x 16 block k: lane l addresses row (q & 1) * 8 + (l & 7), column 16 k + (q >> 1) * 8 of
// matrix q = l / 8; register q of lane l holds row (q & 1) * 8 + l / 4, columns 16 k + (q >> 1) * 8 + 2 (l & 3) + {0, 1}.
// Shared layout (TMA SWIZZLE_128B, box {64, 16, D / 64}): [half][row][64], 16-byte chunk j of row r at
// (j ^ (r & 7)) * 16.
__device__ __forceinline__ uint32_t ldsm_offset(uint32_t lane, uint32_t k) {
  const uint32_t q = lane >> 3, row = (q & 1) * 8 + (lane & 7), col = 16 * k + (q >> 1) * 8;
  const uint32_t half = col >> 6, chunk = (col & 63) >> 3;
  return half * 16 * 128 + row * 128 + ((chunk ^ (row & 7)) << 4);
}
__device__ __forceinline__ uint32_t reg_rc(uint32_t lane, uint32_t k, uint32_t q) {
  const uint32_t row = (q & 1) * 8 + (lane >> 2), col = 16 * k + (q >> 1) * 8 + 2 * (lane & 3);
  return 5 * row + 3 * col;
}

struct Shared {
  uint64_t full[kMaxStages];
  uint64_t empty[kMaxStages];
  uint64_t outputs;  // AS_ROTARY: the output-ring barrier the producer also polls (never completes here)
  uint32_t done;     // consumer warps finished (stress warps stop at cw)
  uint32_t zero;     // always 0 (see consumer)
};

template <int NLD>
__device__ __forceinline__ void note_anomaly(const Params& p, uint32_t i, uint32_t w, uint32_t k, uint32_t q,
                                             uint32_t got, uint32_t want, uint32_t next) {
  const uint32_t slot = atomicAdd(&p.counters[kAnomalyCount], 1u);
  if (slot < kMaxAnomalies) {
    unsigned* a = p.anomalies + slot * kAnomalyWords;
    a[0] = blockIdx.x; a[1] = i; a[2] = w; a[3] = lane_id(); a[4] = k * 4 + q; a[5] = got; a[6] = want; a[7] = next;
  }
}

// ---------------------------------------------------------------------------------------------- roles
template <int NLD, bool FENCED>
__device__ void consumer(const TensorMap& map, const Params& p, Shared& sh, uint32_t base, uint32_t w) {
  constexpr uint32_t kTile = 16 * 16 * NLD * 2;
  const uint32_t lane = lane_id(), S = p.stages;
  uint32_t off[NLD], rc[NLD][4];
#pragma unroll
  for (int k = 0; k < NLD; ++k) {
    off[k] = ldsm_offset(lane, k);
#pragma unroll
    for (int q = 0; q < 4; ++q) rc[k][q] = reg_rc(lane, k, q);
  }
  uint32_t bad = 0, stale = 0, other = 0, bad_tiles = 0;
#pragma unroll 1
  for (uint32_t i = 0; i < p.iters; ++i) {
    const uint32_t s = i % S;
    if (!mbar_wait(smem_u32(&sh.full[s]), (i / S) & 1, p.timeout_ns)) {
      if (lane == 0) atomicAdd(&p.counters[kTimeouts], 1u);
      break;
    }
    const uint32_t tile = base + (s * p.cw + w) * kTile;
    uint32_t r[NLD][4];
#pragma unroll
    for (int k = 0; k < NLD; ++k) ldsm_x4(r[k], tile + off[k]);
    if constexpr (FENCED) {
      fence_proxy_async();
      __syncwarp();
    }
    if (lane == 0) mbar_arrive(smem_u32(&sh.empty[s]));
    __syncwarp();
    // Uses of the loaded registers, after the arrive (rotary.cu:82-107). `z` (always 0) is read with a
    // volatile shared load after the arrive, and every comparison depends on it, so that ptxas cannot hoist
    // a comparison (and the scoreboard wait it needs) above the arrive: without it ptxas waited on the
    // first LDSM before the arrive in the NLD = 4 kernels (3/4 pending instead of rotary's 4/4).
    const uint32_t z = ld_volatile_shared(smem_u32(&sh.zero));
    const uint32_t g37 = src_tile(p, i, w) * 37 + z, n37 = src_tile(p, i + S, w) * 37 + z;
    uint32_t tile_bad = 0;
#pragma unroll
    for (int k = 0; k < NLD; ++k) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t want = pattern_pair(g37, rc[k][q]);
        if (r[k][q] != want) {
          const uint32_t next = pattern_pair(n37, rc[k][q]);
          ++tile_bad;
          if (r[k][q] == next) ++stale; else ++other;
          note_anomaly<NLD>(p, i, w, k, q, r[k][q], want, next);
        }
      }
    }
    bad += tile_bad;
    bad_tiles += __any_sync(0xffffffffu, tile_bad != 0) ? 1 : 0;
  }
  bad = __reduce_add_sync(0xffffffffu, bad);
  stale = __reduce_add_sync(0xffffffffu, stale);
  other = __reduce_add_sync(0xffffffffu, other);
  if (lane == 0) {
    if (bad) atomicAdd(&p.counters[kBadRegs], bad);
    if (stale) atomicAdd(&p.counters[kStaleRegs], stale);
    if (other) atomicAdd(&p.counters[kOtherRegs], other);
    if (bad_tiles) atomicAdd(&p.counters[kBadTiles], bad_tiles);
    atomicAdd(&p.counters[kDoneWarps], 1u);
    const uint32_t before = atomicAdd(&sh.done, 1u);
    if (before + 1 == p.cw) {
      unsigned sm;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
      p.stamps[4 * blockIdx.x + 1] = gtimer();
      p.stamps[4 * blockIdx.x + 2] = sm;
    }
  }
}

template <int NLD>
__device__ __forceinline__ void issue(const TensorMap& map, const Params& p, Shared& sh, uint32_t base, uint32_t i) {
  constexpr uint32_t kTile = 16 * 16 * NLD * 2;
  const uint32_t s = i % p.stages;
  const uint32_t full = smem_u32(&sh.full[s]);
  expect_bytes(full, p.cw * kTile);
#pragma unroll 1
  for (uint32_t w = 0; w < p.cw; ++w)
    tma_load_3d(base + (s * p.cw + w) * kTile, &map, full, 0, static_cast<int>(src_tile(p, i, w) * 16), 0);
}

// TIGHT: lane 0 of the producer warp, already spinning on empty[s] when the consumer releases it.
template <int NLD>
__device__ void producer_tight(const TensorMap& map, const Params& p, Shared& sh, uint32_t base) {
  if (lane_id() != 0) return;
  const uint32_t S = p.stages;
#pragma unroll 1
  for (uint32_t i = 0; i < p.iters; ++i) {
    const uint32_t s = i % S;
    if (i >= S && !mbar_wait(smem_u32(&sh.empty[s]), ((i / S) & 1) ^ 1, p.timeout_ns)) {
      atomicAdd(&p.counters[kTimeouts], 1u);
      break;
    }
    issue<NLD>(map, p, sh, base, i);
  }
}

// AS_ROTARY: as lcsf.cuh:164-177, EVERY producer warp walks EVERY iteration i and polls empty[i % S] for it
// (so each warp sees every phase of every slot in order), and only warp i % 4 issues (rotary.cu:42,
// warpid() == iter % 4).
// Fixed 2026-12-07 after J1's H100 smoke (job c13ae741, CUresult 719 on the first rotary-timing launch): the
// first version let warp pw walk only i = pw (mod 4). A warp then met each slot only every 12 iterations, and
// a parity test_wait cannot tell phase k-2 from phase k (it reports "the phase of parity P completed" whenever
// the barrier's current phase has the other parity). So a warp could pass its wait two phases early, refill
// a slot the consumers had not released, and add its expect_tx and arrivals to the wrong phase of full[s].
// Consumers could then finish while a later tensor load was still in flight into the exiting CTA's shared
// memory.
template <int NLD>
__device__ void producer_rotary(const TensorMap& map, const Params& p, Shared& sh, uint32_t base, uint32_t pw) {
  const uint32_t S = p.stages, lane = lane_id();
#pragma unroll 1
  for (uint32_t i = 0; i < p.iters; ++i) {
    const uint32_t s = i % S;
    if (i >= S) {
      const uint32_t empty = smem_u32(&sh.empty[s]), parity = ((i / S) & 1) ^ 1;
      const unsigned long long t0 = gtimer();
      bool ok = false;
#pragma unroll 1
      while (true) {
        (void)mbar_test(smem_u32(&sh.outputs), 0);  // lcsf.cuh:164, the output-ring poll (never succeeds here)
        if (mbar_test(empty, parity)) { ok = true; break; }  // lcsf.cuh:171
        __nanosleep(10);  // lcsf.cuh:177
        if (gtimer() - t0 > p.timeout_ns) break;
      }
      if (!ok) {
        if (lane == 0) atomicAdd(&p.counters[kTimeouts], 1u);
        break;
      }
    }
    if (i % 4 == pw) {  // rotary.cu:42
      if (lane == 0) {
        if (p.prod_delay) {
          const long long c0 = clock64();
          while (clock64() - c0 < static_cast<long long>(p.prod_delay)) {
          }
        }
        issue<NLD>(map, p, sh, base, i);
        mbar_arrive_n(smem_u32(&sh.full[s]), 3);  // rotary.cu:52
      }
      __syncwarp();
    }
  }
}

__device__ void stress(const Params& p, Shared& sh, uint32_t region, uint32_t sw) {
  if (p.stress_mode != 1) return;
  const uint32_t addr = region + sw * kStressBytesPerWarp + lane_slot(lane_id(), p.stress_arg) * kVecBytes;
  const uint32_t done = smem_u32(&sh.done);
  const unsigned long long t0 = gtimer();
#pragma unroll 1
  while (ld_volatile_shared(done) < p.cw) {
#pragma unroll 1
    for (int k = 0; k < 16; ++k) shared_round(addr);  // tl::stress::kRoundsPerTimerRead
    if (gtimer() - t0 > p.timeout_ns) {
      if (lane_id() == 0) atomicAdd(&p.counters[kTimeouts], 1u);
      return;
    }
  }
}

// Warps: consumers 0..cw-1, producers cw..cw+pw-1 (TIGHT: 1, AS_ROTARY: 4), stress after them.
template <int NLD, bool AS_ROTARY, bool FENCED>
__device__ void body(const TensorMap& map, const Params& p) {
  extern __shared__ __align__(1024) unsigned char dyn[];
  __shared__ Shared sh;
  constexpr uint32_t kTile = 16 * 16 * NLD * 2;
  const uint32_t base = (smem_u32(dyn) + 1023u) & ~1023u;  // SWIZZLE_128B needs 1024-byte alignment
  const uint32_t warp = threadIdx.x / 32, pwarps = AS_ROTARY ? 4 : 1;
  if (threadIdx.x == 0) {
    p.stamps[4 * blockIdx.x] = gtimer();
    for (uint32_t s = 0; s < p.stages; ++s) {
      mbar_init(smem_u32(&sh.full[s]), AS_ROTARY ? 4 : 1);
      mbar_init(smem_u32(&sh.empty[s]), p.cw);
    }
    mbar_init(smem_u32(&sh.outputs), 1);
    sh.done = 0;
    sh.zero = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp < p.cw) {
    consumer<NLD, FENCED>(map, p, sh, base, warp);
  } else if (warp < p.cw + pwarps) {
    if constexpr (AS_ROTARY) producer_rotary<NLD>(map, p, sh, base, warp - p.cw);
    else producer_tight<NLD>(map, p, sh, base);
  } else {
    stress(p, sh, base + p.stages * p.cw * kTile, warp - p.cw - pwarps);
  }
}

}  // namespace twin

#define TWIN(NAME, NLD, ROT, FEN)                                                                          \
  extern "C" __global__ void NAME(const __grid_constant__ twin::TensorMap map, const twin::Params p) {     \
    twin::body<NLD, ROT, FEN>(map, p);                                                                     \
  }
TWIN(war_ldsm_tight_none_4, 4, false, false)
TWIN(war_ldsm_tight_fenced_4, 4, false, true)
TWIN(war_ldsm_tight_none_8, 8, false, false)
TWIN(war_ldsm_tight_fenced_8, 8, false, true)
TWIN(war_ldsm_rotary_none_4, 4, true, false)
TWIN(war_ldsm_rotary_fenced_4, 4, true, true)
TWIN(war_ldsm_rotary_none_8, 8, true, false)
TWIN(war_ldsm_rotary_fenced_8, 8, true, true)

// Source fill: tile g (16 x D bf16, row-major, rows g*16 .. g*16+15 of a [tiles*16][D] tensor).
extern "C" __global__ void war_ldsm_fill(unsigned short* x, unsigned tiles, unsigned d) {
  const unsigned long long n = static_cast<unsigned long long>(tiles) * 16 * d;
  for (unsigned long long e = blockIdx.x * 256ull + threadIdx.x; e < n; e += gridDim.x * 256ull) {
    const unsigned c = e % d, r = (e / d) % 16, g = static_cast<unsigned>(e / (16ull * d));
    x[e] = static_cast<unsigned short>(twin::bf16_int(1 + ((g * 37 + 5 * r + 3 * c) & 127)));
  }
}
