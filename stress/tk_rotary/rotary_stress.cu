// S2 hardware stress test: ThunderKittens rotary (67845f5), cross-proxy WAR on the input ring.
// Spec: results/bughunt.md "ThunderKittens rotary"; write-up and pre-registration: results/stress-tk-rotary.md.
//
// Candidate: consumer::compute does warp::load (LDSM) of input slot r, then lane 0 arrives on
// inputs_finished[r] with no fence.proxy.async; the producer waits on inputs_finished[r] and TMA-loads the
// tile of iteration it+3 into the same slot. If that reload lands before an LDSM has read the slot, the
// consumer rotates the input of iteration it+3 (stale-at-+3; +6 is also classified).
//
// Kernels (each for D = 64 and 128):
//   none        upstream lcsf::kernel<rotary_template<D>>, rotary.cu included unchanged
//   fenced      lcsf::kernel<rotary_fenced<D>>: consumer::compute copied; every lane runs
//               fence.proxy.async.shared::cta; __syncwarp(); before lane 0's arrive (the reference arm)
//   pf_p        lcsf::kernel<rotary_pfp<D>>: producer::load copied; the issuing lane fences
//               (fence.proxy.async.shared::cta) after the producer's wait, before expect_bytes and the TMA loads
//   amp         lcsf_amp::kernel<rotary_template<D>> (lcsf_amp.cuh: producer poll-loop stress); valid only
//   amp_fenced  lcsf_amp::kernel<rotary_fenced<D>>   if sass_check.py shows its windows identical to none
//
// Oracles: `identity` (primary): cos = 1, sin = 0, x = non-zero integers |v| <= 256 (exact in bf16), so the
// kernel is an exact identity (rotary.cu:91-97): out == x bitwise, a stale element equals x of tile it+3.
// `rope` (secondary): real RoPE tables, CPU reference within |ref|/64 + 1/256, bitwise against fenced.
// Every launch: sentinel prefill (0xFFFF), CUDA status + watchdog, on-device per-tile comparison
// (bitwise vs the fenced golden, vs the oracle, unwritten) and an order-independent output hash.
// Before the stress loop: a sensitivity control (fenced output with one 16-byte row of tile t replaced by
// tile it+3's data, `--sensitivity` times; each must be detected and classified stale-at-+3).
// Optional condition `--cotraffic-us U`: a global-store traffic kernel on a second stream, started before
// every rotary launch; overlap is proven per launch from globaltimer stamps. One 32-thread block per SM:
// with <= 32 registers it fits beside a rotary CTA (168 x 384 + 32 x 32 = 65,536 registers), so the stores
// come from the same SMs (the blocks' %smid is recorded).
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <set>
#include <string>
#include <vector>
#include <algorithm>
#include <sys/stat.h>
#include <unistd.h>

// rotary.cu without TORCH_COMPILE includes its own harness (harness.impl), which defines main() and
// #define macros. Rename its main and drop the macros; the harness itself is never called.
#define main tk_rotary_upstream_harness_main
#include "kernels/rotary/rotary.cu"
#undef main
#undef ATTN_B
#undef ATTN_N
#undef ATTN_H
#undef ATTN_D

#include "lcsf_amp.cuh"

using namespace kittens;
using namespace kittens::prototype;

// ---------------------------------------------------------------- the fenced arm (reference)
// rotary_template<D> with consumer::compute copied from rotary.cu:76-107; the only change is marked.
template<int _headdim> struct rotary_fenced : rotary_template<_headdim> {
    using base = rotary_template<_headdim>;
    using layout = typename base::layout;
    static constexpr int headdim = _headdim;
    struct consumer : base::consumer {
        __device__ static void compute(lcsf::consumer_compute_args<layout> args) {
            rt_fl<16, headdim> x;
            rt_fl<16, headdim/2> x1, x2, temp1, temp2;
            warp::load(x, args.input.x[warpid()]);
            // [fenced] upstream: if(laneid() == 0) arrive(args.inputs_finished);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if(laneid() == 0) arrive(args.inputs_finished);
            // [fenced] end
            __syncwarp();
            for(int i = 0; i < headdim/32; i++) {
                #pragma unroll
                for(int j = 0; j < 4; j++) {
                    x1.tiles[0][i].data[j] = x.tiles[0][i].data[j];
                    x2.tiles[0][i].data[j] = x.tiles[0][i+headdim/32].data[j];
                }
            }
            warp::mul(temp1, x1, args.state.cos);
            warp::mul(temp2, x2, args.state.cos);
            warp::mul(x2, x2, -1.f);
            warp::mul(x1, x1, args.state.sin);
            warp::mul(x2, x2, args.state.sin);
            warp::add(temp1, temp1, x2);
            warp::add(temp2, temp2, x1);
            for(int i = 0; i < headdim/32; i++) {
                #pragma unroll
                for(int j = 0; j < 4; j++) {
                    x.tiles[0][i].data[j]            = temp1.tiles[0][i].data[j];
                    x.tiles[0][i+headdim/32].data[j] = temp2.tiles[0][i].data[j];
                }
            }
            warp::store(args.output.o[warpid()], x);
            __syncwarp();
            if(laneid() == 0) arrive(args.outputs_arrived);
        }
    };
};

// ---------------------------------------------------------------- the pf_p arm
// rotary_template<D> with producer::load copied from rotary.cu:41-54; the only change is marked.
template<int _headdim> struct rotary_pfp : rotary_template<_headdim> {
    using base = rotary_template<_headdim>;
    using layout = typename base::layout;
    static constexpr int NUM_CONSUMER_WARPS = base::NUM_CONSUMER_WARPS;
    struct producer : base::producer {
        __device__ static void load(lcsf::producer_load_args<layout> args) {
            if(warpgroup::warpid() == args.iter%4) {
                // [pf_p] the issuing lane (lane 0 issues the TMA loads) fences after the producer's wait
                if(laneid() == 0) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                // [pf_p] end
                kittens::coord idx = { blockIdx.y*args.globals.batches+args.iter/args.globals.x.depth(),
                                       args.iter%args.globals.x.depth(),
                                       blockIdx.x*NUM_CONSUMER_WARPS,
                                       0 };
                warp::tma::expect_bytes(args.inputs_arrived, sizeof(typename layout::seq_tile)*args.state.active_warps);
                for(int i = 0; i < args.state.active_warps; i++) {
                    warp::tma::load_async(args.input.x[i], args.globals.x, {idx.b,idx.d,idx.r+i,idx.c}, args.inputs_arrived);
                }
                if(laneid() == 0) arrive(args.inputs_arrived, 3);
                __syncwarp();
            }
        }
    };
};

// ---------------------------------------------------------------- device helpers
__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ unsigned long long mix64(unsigned long long z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// One block per output tile (16 rows x D = 16*D contiguous elements of one (b, h)).
__global__ void compare_tiles(const uint16_t *out, const uint16_t *golden, const float *ref, int tile_elems,
                              float tol_rel, float tol_abs, int *bitdiff, int *oraclediff, int *unwritten,
                              unsigned long long *hash) {
    __shared__ int nb, nt, nu;
    if (threadIdx.x == 0) nb = nt = nu = 0;
    __syncthreads();
    const size_t base = (size_t)blockIdx.x * tile_elems;
    int b = 0, t = 0, u = 0;
    unsigned long long h = 0;
    for (int i = threadIdx.x; i < tile_elems; i += blockDim.x) {
        const uint16_t o = out[base + i];
        h += mix64((base + i) * 0x10001ull + o + 0x9E3779B97F4A7C15ull);
        b += o != golden[base + i];
        if (o == 0xFFFF) { u++; t++; continue; }
        const float v = __uint_as_float((uint32_t)o << 16), r = ref[base + i];
        t += !(fabsf(v - r) <= fabsf(r) * tol_rel + tol_abs);
    }
    if (b) atomicAdd(&nb, b);
    if (t) atomicAdd(&nt, t);
    if (u) atomicAdd(&nu, u);
    atomicAdd(hash, h);
    __syncthreads();
    if (threadIdx.x == 0) { bitdiff[blockIdx.x] = nb; oraclediff[blockIdx.x] = nt; unwritten[blockIdx.x] = nu; }
}

// Global-store traffic on a second stream: every lane stores 16 B per round to a private 64 KiB window
// for dur_ns; block 0 signals its start through mapped host memory; every block records start/end.
__global__ void __launch_bounds__(32) cotraffic(uint4 *buf, unsigned long long dur_ns, unsigned long long *stamps,
                                                volatile int *started) {
    const unsigned long long t0 = gtimer();
    if (blockIdx.x == 0 && threadIdx.x == 0) { *started = 1; __threadfence_system(); }
    uint4 *w = buf + (size_t)blockIdx.x * 4096;
    unsigned i = 0;
    while (gtimer() - t0 < dur_ns) {
#pragma unroll 1
        for (int k = 0; k < 64; k++, i++)
            asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(w + ((i * 32 + threadIdx.x) & 4095)),
                         "r"(i), "r"(threadIdx.x), "r"(blockIdx.x), "r"(0u) : "memory");
    }
    unsigned sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    if (threadIdx.x == 0) { stamps[3 * blockIdx.x] = t0; stamps[3 * blockIdx.x + 1] = gtimer(); stamps[3 * blockIdx.x + 2] = sm; }
}
__global__ void stamp(unsigned long long *p) { *p = gtimer(); }

// ---------------------------------------------------------------- host helpers
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(e_), __FILE__, __LINE__, cudaGetErrorString(e_)); \
    exit(2); } } while (0)

static uint16_t f2bf(float f) {  // round to nearest even (no NaN inputs here)
    uint32_t u; memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}
static float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }

static uint64_t splitmix(uint64_t &s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

struct Args {
    int d = 128, B = 16, H = 32, N = 4224, launches = 100, max_detail = 4, sensitivity = 32;
    std::string variants = "none,fenced", amp_mode = "sleep", oracle = "identity", out = "out/result.json";
    unsigned amp_rounds = 16, amp_max_cycles = 400;
    uint64_t seed = 1;
    double time_budget_s = 60, launch_timeout_s = 5, cotraffic_us = 0;
    int smem_slack = 2048;  // dynamic smem = MAX_SHARED_MEMORY - smem_slack (upstream: 2048)
    int rotary_carveout_max = 0;  // 1: PreferredSharedMemoryCarveout = MaxShared on the rotary arms too
};

static void usage() {
    fprintf(stderr,
            "rotary_stress [--d 64|128] [--b B] [--h H] [--n N] [--launches L]\n"
            "              [--variants none,fenced,pf_p,amp,amp_fenced] [--oracle identity|rope]\n"
            "              [--amp-mode sleep|shared|global] [--amp-rounds K] [--amp-max-cycles C]\n"
            "              [--cotraffic-us U] [--smem-slack B] [--rotary-carveout-max 0|1] [--sensitivity S] [--seed S] [--time-budget-s T]\n"
            "              [--max-detail M] [--launch-timeout-s T] [--out out/result.json]\n");
    exit(1);
}

static Args parse(int argc, char **argv) {
    Args a;
    for (int i = 1; i < argc; i++) {
        std::string k = argv[i];
        if (i + 1 >= argc) usage();
        std::string v = argv[++i];
        if (k == "--d") a.d = atoi(v.c_str());
        else if (k == "--b") a.B = atoi(v.c_str());
        else if (k == "--h") a.H = atoi(v.c_str());
        else if (k == "--n") a.N = atoi(v.c_str());
        else if (k == "--launches") a.launches = atoi(v.c_str());
        else if (k == "--variants") a.variants = v;
        else if (k == "--oracle") a.oracle = v;
        else if (k == "--amp-mode") a.amp_mode = v;
        else if (k == "--amp-rounds") a.amp_rounds = (unsigned)atoi(v.c_str());
        else if (k == "--amp-max-cycles") a.amp_max_cycles = (unsigned)atoi(v.c_str());
        else if (k == "--cotraffic-us") a.cotraffic_us = atof(v.c_str());
        else if (k == "--smem-slack") a.smem_slack = atoi(v.c_str());
        else if (k == "--rotary-carveout-max") a.rotary_carveout_max = atoi(v.c_str());
        else if (k == "--sensitivity") a.sensitivity = atoi(v.c_str());
        else if (k == "--seed") a.seed = strtoull(v.c_str(), nullptr, 10);
        else if (k == "--time-budget-s") a.time_budget_s = atof(v.c_str());
        else if (k == "--max-detail") a.max_detail = atoi(v.c_str());
        else if (k == "--launch-timeout-s") a.launch_timeout_s = atof(v.c_str());
        else if (k == "--out") a.out = v;
        else usage();
    }
    if ((a.d != 64 && a.d != 128) || a.B % 4 || a.N % 128 || a.B <= 0 || a.H <= 0 || a.N <= 0) usage();
    if (a.amp_mode != "shared" && a.amp_mode != "global" && a.amp_mode != "sleep") usage();
    if (a.oracle != "identity" && a.oracle != "rope") usage();
    return a;
}

// The sin/cos row the kernel uses for sequence row `row`. consumer::setup (rotary.cu:73-75) loads them with
// warp::load(rt, gl, kittens::coord{blockIdx.x*8 + warpid(), 0}): a default-type coord is in ELEMENT
// units (types/global/util.cuh:176 accepts it; unit_coord returns it unchanged), so warp w of CTA bx
// reads sin/cos rows rb .. rb+15 with rb = bx*8 + w = row/16, not rows 16*rb .. 16*rb+15. The reference
// models the kernel as built (an upstream position bug, independent of the WAR under test; confirmed on
// H100 in smoke job 4b79b8cf). Irrelevant for the identity oracle (all rows are cos = 1, sin = 0).
static int g_sincos_model = 0;  // 0: as above (kernel as built); 1: row (the intended RoPE position)
static inline int sincos_row(int row) { return g_sincos_model == 0 ? row / 16 + row % 16 : row; }

// Rotary of one row (D columns of x, D/2 of sin and cos) in float, the kernel's operation order.
static void rotary_row(const uint16_t *x, const uint16_t *sn, const uint16_t *cs, int D, float *out) {
    const int h = D / 2;
    for (int j = 0; j < h; j++) {
        const float x1 = bf2f(x[j]), x2 = bf2f(x[j + h]), c = bf2f(cs[j]), s = bf2f(sn[j]);
        out[j] = x1 * c + (-x2) * s;
        out[j + h] = x2 * c + x1 * s;
    }
}

static float g_tol_rel = 0, g_tol_abs = 0;  // 0/0 = exact (identity oracle)
static bool close_to(float v, float r) { return std::fabs(v - r) <= std::fabs(r) * g_tol_rel + g_tol_abs; }

struct Stats { double mean = 0, p10 = 0, p50 = 0, p90 = 0, max = 0; };
static Stats stats(std::vector<float> v) {
    Stats s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    double sum = 0;
    for (float x : v) sum += x;
    s.mean = sum / v.size();
    auto q = [&](double p) { return (double)v[std::min(v.size() - 1, (size_t)(p * (v.size() - 1) + 0.5))]; };
    s.p10 = q(0.1); s.p50 = q(0.5); s.p90 = q(0.9); s.max = v.back();
    return s;
}

struct Problem {
    int D, B, H, N, tiles, tile_elems, row_blocks, num_iters, grid_x, grid_y;
    size_t elems;
    std::vector<uint16_t> x, sn, cs;
    std::vector<float> ref;
    // tile index -> (b, h, row block); CTA (bx, by) = (rb / 8, b / 4), iteration it, consumer warp rb % 8
    void decode(int t, int &b, int &h, int &rb) const { rb = t % row_blocks; h = (t / row_blocks) % H; b = t / row_blocks / H; }
    int iter_of(int b, int h) const { return (b % 4) * H + h; }  // rotary.cu:30, :42-45
    bool tile_of_iter(int by, int it, int &b, int &h) const {
        const int iters = std::min(4, B - by * 4) * H;
        if (it < 0 || it >= iters) return false;
        b = by * 4 + it / H; h = it % H;
        return true;
    }
    size_t tile_base(int b, int h, int rb) const { return (((size_t)b * H + h) * N + (size_t)rb * 16) * D; }
    // The tile `delta` iterations away in the same CTA and rows (same input/output slot for delta % 3 == 0).
    bool shifted(int t, int delta, size_t &base) const {
        int b, h, rb; decode(t, b, h, rb);
        int b2, h2;
        if (!tile_of_iter(b / 4, iter_of(b, h) + delta, b2, h2)) return false;
        base = tile_base(b2, h2, rb);
        return true;
    }
    // The oracle output of one row of x (the tile at `xbase`) with the sin/cos of sequence row `row`.
    void oracle_row(size_t xrow, int row, float *out) const {
        rotary_row(&x[xrow], &sn[(size_t)sincos_row(row) * D / 2], &cs[(size_t)sincos_row(row) * D / 2], D, out);
    }
};

// What an element of a differing tile equals: its own oracle value, the oracle value of the tile reloaded
// into the same input slot at it+3 (the WAR) or it+6, the previous occupant of the output slot (it-3: a
// stale output store), the sentinel, or none of these.
struct Classes { long own = 0, s3 = 0, s6 = 0, p3 = 0, unwritten = 0, other = 0; };

static Classes classify_tile(const Problem &P, int t, const uint16_t *o) {
    int b, h, rb; P.decode(t, b, h, rb);
    const int D = P.D;
    size_t b3, b6, bp;
    const bool h3 = P.shifted(t, 3, b3), h6 = P.shifted(t, 6, b6), hp = P.shifted(t, -3, bp);
    const size_t base = P.tile_base(b, h, rb);
    std::vector<float> r3(D), r6(D), rp(D);
    Classes c;
    for (int r = 0; r < 16; r++) {
        const int row = rb * 16 + r;
        if (h3) P.oracle_row(b3 + (size_t)r * D, row, r3.data());
        if (h6) P.oracle_row(b6 + (size_t)r * D, row, r6.data());
        if (hp) P.oracle_row(bp + (size_t)r * D, row, rp.data());
        for (int j = 0; j < D; j++) {
            const uint16_t v16 = o[r * D + j];
            const float v = bf2f(v16);
            if (v16 == 0xFFFF) c.unwritten++;
            else if (close_to(v, P.ref[base + (size_t)r * D + j])) c.own++;
            else if (h3 && close_to(v, r3[j])) c.s3++;
            else if (h6 && close_to(v, r6[j])) c.s6++;
            else if (hp && close_to(v, rp[j])) c.p3++;
            else c.other++;
        }
    }
    return c;
}

static void add(Classes &a, const Classes &c) {
    a.own += c.own; a.s3 += c.s3; a.s6 += c.s6; a.p3 += c.p3; a.unwritten += c.unwritten; a.other += c.other;
}

struct VariantResult {
    std::string name;
    long unclassified_tiles = 0, warm_tiles_bit = 0, warm_tiles_oracle = 0;
    int launches = 0, weak_launches_bit = 0, weak_launches_oracle = 0, unwritten_launches = 0, detailed = 0;
    int cot_overlapped = 0;
    long tiles_bit = 0, tiles_oracle = 0, elems_bit = 0, elems_oracle = 0;
    std::vector<float> ms;
    std::set<unsigned long long> hashes;
    Classes cls;
    std::vector<std::string> diff_tiles;  // first ones, as JSON objects
    std::vector<int> per_launch_tiles_bit;
};

template<int D> struct Kernels {
    using none_t = rotary_template<D>;
    using fenced_t = rotary_fenced<D>;
    using pfp_t = rotary_pfp<D>;
    using globals = typename none_t::layout::globals;
    static void *fn(const std::string &v) {
        if (v == "none") return (void *)lcsf::kernel<none_t>;
        if (v == "fenced") return (void *)lcsf::kernel<fenced_t>;
        if (v == "pf_p") return (void *)lcsf::kernel<pfp_t>;
        if (v == "amp") return (void *)lcsf_amp::kernel<none_t>;
        if (v == "amp_fenced") return (void *)lcsf_amp::kernel<fenced_t>;
        return nullptr;
    }
    static constexpr int threads = kittens::prototype::detail::NUM_THREADS_v<none_t>;
};

template<int D> static int run(const Args &a) {
    using K = Kernels<D>;
    Problem P;
    P.D = D; P.B = a.B; P.H = a.H; P.N = a.N;
    P.elems = (size_t)P.B * P.H * P.N * D;
    P.tile_elems = 16 * D;
    P.row_blocks = P.N / 16;
    P.tiles = P.B * P.H * P.row_blocks;
    P.grid_x = P.N / 128; P.grid_y = P.B / 4; P.num_iters = 4 * P.H;
    const bool identity = a.oracle == "identity";
    if (!identity) { g_tol_rel = 1.f / 64; g_tol_abs = 1.f / 256; }

    const auto t_start = std::chrono::steady_clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count(); };

    // inputs
    uint64_t s = a.seed;
    P.x.resize(P.elems);
    P.sn.resize((size_t)P.N * D / 2); P.cs.resize((size_t)P.N * D / 2);
    if (identity) {  // non-zero integers in [-256, 256], exact in bf16; cos = 1, sin = 0
        for (size_t i = 0; i < P.elems; i++) {
            const int v = (int)(splitmix(s) % 512) - 256;
            P.x[i] = f2bf((float)(v >= 0 ? v + 1 : v));
        }
        std::fill(P.sn.begin(), P.sn.end(), f2bf(0.f));
        std::fill(P.cs.begin(), P.cs.end(), f2bf(1.f));
    } else {  // x uniform in [-2, 2); RoPE tables
        for (size_t i = 0; i < P.elems; i++) P.x[i] = f2bf((float)((splitmix(s) >> 11) * (1.0 / 9007199254740992.0) * 4.0 - 2.0));
        for (int r = 0; r < P.N; r++)
            for (int j = 0; j < D / 2; j++) {
                const double th = r * std::pow(10000.0, -2.0 * j / D);
                P.sn[(size_t)r * D / 2 + j] = f2bf((float)std::sin(th));
                P.cs[(size_t)r * D / 2 + j] = f2bf((float)std::cos(th));
            }
    }
    // distinctness at distance 3 and 6 (same slot, same rows)
    long pairs[2] = {0, 0}, same[2] = {0, 0};
    for (int t = 0; t < P.tiles; t++) {
        int b, h, rb; P.decode(t, b, h, rb);
        for (int k = 0; k < 2; k++) {
            size_t sb;
            if (!P.shifted(t, 3 * (k + 1), sb)) continue;
            pairs[k]++;
            same[k] += !memcmp(&P.x[P.tile_base(b, h, rb)], &P.x[sb], P.tile_elems * 2);
        }
    }
    P.ref.resize(P.elems);
    auto build_ref = [&] {
        for (size_t row = 0; row < P.elems / D; row++) P.oracle_row(row * D, (int)(row % P.N), &P.ref[row * D]);
    };
    build_ref();
    if (identity)  // the oracle is exact: ref == x
        for (size_t i = 0; i < P.elems; i++)
            if (P.ref[i] != bf2f(P.x[i])) { fprintf(stderr, "identity oracle is not exact at %zu\n", i); return 3; }
    // elements where a stale-at-+3 read would be invisible to the oracle (sampled: every 16th tile)
    long sens_elems = 0, sens_same = 0;
    {
        std::vector<float> rn(D);
        for (int t = 0; t < P.tiles; t += 16) {
            int b, h, rb; P.decode(t, b, h, rb);
            size_t b3;
            if (!P.shifted(t, 3, b3)) continue;
            for (int r = 0; r < 16; r++) {
                P.oracle_row(b3 + (size_t)r * D, rb * 16 + r, rn.data());
                for (int j = 0; j < D; j++, sens_elems++)
                    sens_same += close_to(rn[j], P.ref[P.tile_base(b, h, rb) + (size_t)r * D + j]);
            }
        }
    }
    const double t_setup = elapsed();
    fprintf(stderr, "[setup] D=%d B=%d H=%d N=%d oracle=%s elems=%zu tiles=%d same+3=%ld/%ld same+6=%ld/%ld (%.1f s)\n", D,
            P.B, P.H, P.N, a.oracle.c_str(), P.elems, P.tiles, same[0], pairs[0], same[1], pairs[1], t_setup);
    if (same[0] || same[1]) { fprintf(stderr, "input tiles not distinct\n"); return 3; }

    uint16_t *d_x, *d_o, *d_gold, *d_sin, *d_cos;
    float *d_ref;
    int *d_cnt;
    unsigned long long *d_hash;
    CK(cudaMalloc(&d_x, P.elems * 2)); CK(cudaMalloc(&d_o, P.elems * 2)); CK(cudaMalloc(&d_gold, P.elems * 2));
    CK(cudaMalloc(&d_ref, P.elems * 4));
    CK(cudaMalloc(&d_sin, P.sn.size() * 2)); CK(cudaMalloc(&d_cos, P.cs.size() * 2));
    CK(cudaMalloc(&d_cnt, (size_t)P.tiles * 3 * sizeof(int)));
    CK(cudaMalloc(&d_hash, sizeof(unsigned long long)));
    CK(cudaMemcpy(d_x, P.x.data(), P.elems * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ref, P.ref.data(), P.elems * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sin, P.sn.data(), P.sn.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cos, P.cs.data(), P.cs.size() * 2, cudaMemcpyHostToDevice));

    // amp knobs
    const unsigned mode = a.amp_mode == "shared" ? 1u : a.amp_mode == "global" ? 2u : 0u;
    uint4 *d_gbuf;
    CK(cudaMalloc(&d_gbuf, (size_t)P.grid_x * P.grid_y * 4 * 512));
    CK(cudaMemcpyToSymbol(lcsf_amp::amp_mode, &mode, sizeof mode));
    CK(cudaMemcpyToSymbol(lcsf_amp::amp_rounds, &a.amp_rounds, sizeof a.amp_rounds));
    CK(cudaMemcpyToSymbol(lcsf_amp::amp_max_cycles, &a.amp_max_cycles, sizeof a.amp_max_cycles));
    CK(cudaMemcpyToSymbol(lcsf_amp::amp_gbuf, &d_gbuf, sizeof d_gbuf));

    using bf = kittens::bf16;
    typename rotary_template<D>::layout::seq_global Og{(bf *)d_o, (size_t)P.B, (size_t)P.H, (size_t)P.N, nullptr};
    typename rotary_template<D>::layout::seq_global Xg{(bf *)d_x, (size_t)P.B, (size_t)P.H, (size_t)P.N, nullptr};
    typename rotary_template<D>::layout::rope_global SINg{(bf *)d_sin, nullptr, nullptr, (size_t)P.N, nullptr};
    typename rotary_template<D>::layout::rope_global COSg{(bf *)d_cos, nullptr, nullptr, (size_t)P.N, nullptr};
    typename K::globals g{Og, Xg, SINg, COSg, 4};  // BATCHES_PER_BLOCK = 4, as dispatch_fused_rotary
    // Upstream (dispatch_fused_rotary, harness.impl) launches with MAX_SHARED_MEMORY - 2048. The cotraffic
    // condition needs --smem-slack 4096: with 2048, rotary (230,400 + 1,136 static + 1 KiB reserved) and a
    // cotraffic block (1 KiB reserved) exceed the 233,472 B of an SM by 112 B and serialise (step 0).
    // The kernel needs about 193 KiB and its code does not read the launch size.
    const size_t smem = MAX_SHARED_MEMORY - a.smem_slack;
    const dim3 grid(P.grid_x, P.grid_y), block(K::threads);

    // variants
    std::vector<std::string> names;
    for (size_t p = 0; p <= a.variants.size();) {
        size_t q = a.variants.find(',', p);
        if (q == std::string::npos) q = a.variants.size();
        if (q > p) names.push_back(a.variants.substr(p, q - p));
        p = q + 1;
    }
    std::vector<VariantResult> res(names.size());
    int occupancy_min = 99;
    for (size_t i = 0; i < names.size(); i++) {
        res[i].name = names[i];
        void *fn = K::fn(names[i]);
        if (!fn) { fprintf(stderr, "unknown variant %s\n", names[i].c_str()); return 1; }
        CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        int occ = 0;
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, K::threads, smem));
        occupancy_min = std::min(occupancy_min, occ);
    }
    void *fenced_fn = K::fn("fenced");
    CK(cudaFuncSetAttribute(fenced_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));

    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    cudaStream_t st, st2; CK(cudaStreamCreate(&st)); CK(cudaStreamCreate(&st2));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    // cotraffic resources (cot_sms_min: fewest distinct SMs that hosted a cotraffic block in one launch)
    int cot_sms_min = 1 << 30;
    const bool cot = a.cotraffic_us > 0;
    const int cot_blocks = prop.multiProcessorCount;
    uint4 *d_cotbuf = nullptr;
    unsigned long long *d_cotst = nullptr, *d_stamps = nullptr;
    int *h_started = nullptr, *d_started = nullptr;
    if (cot) {
        CK(cudaMalloc(&d_cotbuf, (size_t)cot_blocks * 4096 * 16));
        CK(cudaMalloc(&d_cotst, (size_t)cot_blocks * 3 * 8));
        CK(cudaMalloc(&d_stamps, 2 * 8));
        CK(cudaHostAlloc(&h_started, sizeof(int), cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer(&d_started, h_started, 0));
        // Step 0c: an SM changes its L1/shared carveout only when idle; cotraffic (no shared memory) would
        // otherwise leave its SMs with a small carveout, and rotary (about 225 KiB) waits for them to drain.
        CK(cudaFuncSetAttribute((const void *)cotraffic, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        if (a.rotary_carveout_max) {
            for (auto &n : names) CK(cudaFuncSetAttribute(K::fn(n), cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
            CK(cudaFuncSetAttribute(fenced_fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        }
    }

    // Watchdog: a launch that has not finished after launch_timeout_s is reported (<out>.hang.json) and the
    // process exits 5 without touching the hung context.
    const char *current = "fenced(golden)";
    int current_round = -1;
    auto hang = [&](const char *what) {
        const std::string hp = a.out + ".hang.json";
        FILE *h = fopen(hp.c_str(), "w");
        if (h) {
            fprintf(h, "{\"hung_variant\": \"%s\", \"what\": \"%s\", \"round\": %d, \"d\": %d, \"launch_timeout_s\": %g, "
                       "\"amp_mode\": \"%s\", \"amp_rounds\": %u, \"amp_max_cycles\": %u, \"cotraffic_us\": %g}\n",
                    current, what, current_round, D, a.launch_timeout_s, a.amp_mode.c_str(), a.amp_rounds,
                    a.amp_max_cycles, a.cotraffic_us);
            fclose(h);
        }
        fprintf(stderr, "[watchdog] %s (%s) round %d did not finish in %g s\n", current, what, current_round, a.launch_timeout_s);
        fflush(stderr);
        _exit(5);
    };
    auto wait_stream = [&](cudaStream_t s_, const char *what) {
        const auto t0 = std::chrono::steady_clock::now();
        cudaError_t q;
        while ((q = cudaStreamQuery(s_)) == cudaErrorNotReady)
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > a.launch_timeout_s) hang(what);
        CK(q);
    };
    // returns true if cotraffic was off or proven to overlap the whole rotary launch
    auto launch = [&](void *fn, float *ms) -> bool {
        CK(cudaMemsetAsync(d_o, 0xFF, P.elems * 2, st));
        CK(cudaStreamSynchronize(st));
        if (cot) {
            *(volatile int *)h_started = 0;
            cotraffic<<<cot_blocks, 32, 0, st2>>>(d_cotbuf, (unsigned long long)(a.cotraffic_us * 1000), d_cotst, d_started);
            CK(cudaGetLastError());
            const auto t0 = std::chrono::steady_clock::now();
            while (*(volatile int *)h_started == 0)
                if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > a.launch_timeout_s) hang("cotraffic start");
            stamp<<<1, 1, 0, st>>>(d_stamps);
        }
        void *params[] = {(void *)&g};
        CK(cudaEventRecord(e0, st));
        CK(cudaLaunchKernel(fn, grid, block, params, smem, st));
        CK(cudaEventRecord(e1, st));
        if (cot) stamp<<<1, 1, 0, st>>>(d_stamps + 1);
        CK(cudaGetLastError());
        wait_stream(st, "rotary");
        if (ms) CK(cudaEventElapsedTime(ms, e0, e1));
        if (!cot) return true;
        wait_stream(st2, "cotraffic");
        std::vector<unsigned long long> cs((size_t)cot_blocks * 3), ps(2);
        CK(cudaMemcpy(cs.data(), d_cotst, cs.size() * 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ps.data(), d_stamps, 16, cudaMemcpyDeviceToHost));
        unsigned long long cmin = ~0ull, cmax = 0;
        std::set<unsigned long long> sms;
        for (int i = 0; i < cot_blocks; i++) { cmin = std::min(cmin, cs[3 * i]); cmax = std::max(cmax, cs[3 * i + 1]); sms.insert(cs[3 * i + 2]); }
        cot_sms_min = std::min(cot_sms_min, (int)sms.size());
        return cmin <= ps[0] && cmax >= ps[1];
    };
    std::vector<int> cnt((size_t)P.tiles * 3);
    unsigned long long last_hash = 0;
    auto compare = [&]() {
        CK(cudaMemsetAsync(d_hash, 0, 8, st));
        compare_tiles<<<P.tiles, 256, 0, st>>>(d_o, d_gold, d_ref, P.tile_elems, g_tol_rel, g_tol_abs, d_cnt,
                                               d_cnt + P.tiles, d_cnt + 2 * P.tiles, d_hash);
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(cnt.data(), d_cnt, cnt.size() * sizeof(int), cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(&last_hash, d_hash, 8, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    };
    std::vector<uint16_t> tile_buf(P.tile_elems);
    auto fetch_tile = [&](int t) {
        CK(cudaMemcpy(tile_buf.data(), d_o + (size_t)t * P.tile_elems, P.tile_elems * 2, cudaMemcpyDeviceToHost));
        return tile_buf.data();
    };

    // golden: fenced launch 0, checked against the oracle
    launch(fenced_fn, nullptr);
    CK(cudaMemcpy(d_gold, d_o, P.elems * 2, cudaMemcpyDeviceToDevice));
    compare();
    long gold_bad = 0, gold_unwritten = 0;
    for (int t = 0; t < P.tiles; t++) { gold_bad += cnt[P.tiles + t]; gold_unwritten += cnt[2 * P.tiles + t]; }
    fprintf(stderr, "[golden] fenced launch 0: %ld elements off the oracle, %ld unwritten\n", gold_bad, gold_unwritten);
    // rope oracle: which sin/cos row model the kernel follows (every 16th tile, host)
    long model_fail[2] = {0, 0}, model_elems = 0;
    if (!identity) {
        std::vector<uint16_t> go(P.elems);
        CK(cudaMemcpy(go.data(), d_gold, P.elems * 2, cudaMemcpyDeviceToHost));
        std::vector<float> rr(D);
        const int saved = g_sincos_model;
        for (int t = 0; t < P.tiles; t += 16) {
            int b, h, rb; P.decode(t, b, h, rb);
            for (int r = 0; r < 16; r++, model_elems += D) {
                const size_t e0 = P.tile_base(b, h, rb) + (size_t)r * D;
                for (int m = 0; m < 2; m++) {
                    g_sincos_model = m;
                    P.oracle_row(e0, rb * 16 + r, rr.data());
                    for (int j = 0; j < D; j++) model_fail[m] += !close_to(bf2f(go[e0 + j]), rr[j]);
                }
            }
        }
        g_sincos_model = saved;
        fprintf(stderr, "[golden] sampled %ld elements: model0 (row/16+row%%16) fails %ld, model1 (row) fails %ld\n",
                model_elems, model_fail[0], model_fail[1]);
        if (model_fail[0] && !model_fail[1]) {
            g_sincos_model = 1;
            build_ref();
            CK(cudaMemcpy(d_ref, P.ref.data(), P.elems * 4, cudaMemcpyHostToDevice));
            compare();
            gold_bad = 0;
            for (int t = 0; t < P.tiles; t++) gold_bad += cnt[P.tiles + t];
            fprintf(stderr, "[golden] switched to model1: %ld elements off the oracle\n", gold_bad);
        }
    }
    const unsigned long long gold_hash = last_hash;
    const bool golden_ok = gold_bad == 0 && gold_unwritten == 0;

    // sensitivity control: fenced output with one 16-byte row of tile t replaced by tile it+3's oracle data
    int sens_done = 0, sens_detected = 0, sens_classified = 0;
    for (int k = 0; k < a.sensitivity && golden_ok; k++) {
        current = "fenced(sensitivity)";
        launch(fenced_fn, nullptr);
        int t; size_t b3;
        do { t = (int)(splitmix(s) % P.tiles); } while (!P.shifted(t, 3, b3));
        const int r = (int)(splitmix(s) % 16), c = (int)(splitmix(s) % (D / 8));
        int b, h, rb; P.decode(t, b, h, rb);
        uint16_t chunk[8];
        std::vector<float> rn(D);
        P.oracle_row(b3 + (size_t)r * D, rb * 16 + r, rn.data());
        for (int j = 0; j < 8; j++) chunk[j] = identity ? P.x[b3 + (size_t)r * D + c * 8 + j] : f2bf(rn[c * 8 + j]);
        CK(cudaMemcpy(d_o + P.tile_base(b, h, rb) + (size_t)r * D + c * 8, chunk, 16, cudaMemcpyHostToDevice));
        compare();
        long flagged = 0;
        for (int u = 0; u < P.tiles; u++) flagged += cnt[u] > 0 || cnt[P.tiles + u] > 0;
        const bool det = flagged == 1 && cnt[t] > 0 && cnt[P.tiles + t] > 0;
        const Classes cl = classify_tile(P, t, fetch_tile(t));
        sens_done++;
        sens_detected += det;
        sens_classified += det && cl.s3 > 0 && cl.other == 0 && cl.unwritten == 0 && cl.s3 + cl.own == P.tile_elems;
    }
    if (golden_ok) fprintf(stderr, "[sensitivity] %d/%d detected, %d/%d classified stale-at-+3\n", sens_detected, sens_done,
                           sens_classified, sens_done);

    auto detail_launch = [&](VariantResult &R, int l) {
        int classified = 0;
        for (int t = 0; t < P.tiles; t++) {
            if (!cnt[t] && !cnt[P.tiles + t]) continue;
            if (classified++ >= 256) { R.unclassified_tiles++; continue; }  // bound the host work per launch
            int b, h, rb; P.decode(t, b, h, rb);
            const Classes c = classify_tile(P, t, fetch_tile(t));
            add(R.cls, c);
            if (R.diff_tiles.size() < 64) {
                char buf[400];
                snprintf(buf, sizeof buf,
                         "{\"launch\": %d, \"b\": %d, \"h\": %d, \"rows\": [%d, %d], \"cta\": [%d, %d], \"iter\": %d, \"warp\": %d, "
                         "\"bit_elems\": %d, \"oracle_elems\": %d, \"own\": %ld, \"s3\": %ld, \"s6\": %ld, \"p3\": %ld, "
                         "\"unwritten\": %ld, \"other\": %ld}",
                         l, b, h, rb * 16, rb * 16 + 16, rb / 8, b / 4, P.iter_of(b, h), rb % 8, cnt[t], cnt[P.tiles + t],
                         c.own, c.s3, c.s6, c.p3, c.unwritten, c.other);
                R.diff_tiles.push_back(buf);
            }
        }
        R.detailed++;
    };
    auto record = [&](VariantResult &R, int l, float ms, bool overlapped, bool counted) {
        long tb = 0, tt = 0, eb = 0, et = 0, un = 0;
        for (int t = 0; t < P.tiles; t++) {
            tb += cnt[t] > 0; tt += cnt[P.tiles + t] > 0;
            eb += cnt[t]; et += cnt[P.tiles + t]; un += cnt[2 * P.tiles + t];
        }
        if (!counted) { R.warm_tiles_bit = tb; R.warm_tiles_oracle = tt; return; }
        R.launches++; R.ms.push_back(ms);
        if (R.hashes.size() < 64) R.hashes.insert(last_hash);
        R.cot_overlapped += overlapped;
        R.tiles_bit += tb; R.tiles_oracle += tt; R.elems_bit += eb; R.elems_oracle += et;
        R.weak_launches_bit += tb > 0; R.weak_launches_oracle += tt > 0; R.unwritten_launches += un > 0;
        R.per_launch_tiles_bit.push_back((int)tb);
        if ((tb || tt) && R.detailed < a.max_detail) detail_launch(R, l);
    };

    // warm-up: one launch per variant, compared but not counted (first launch discarded)
    for (size_t i = 0; i < res.size() && golden_ok; i++) {
        current = res[i].name.c_str();
        fprintf(stderr, "[warmup] %s\n", current); fflush(stderr);
        const bool ov = launch(K::fn(res[i].name), nullptr);
        compare();
        record(res[i], -1, 0, ov, false);
    }
    int rounds_done = 0;
    const int launches_to_run = golden_ok ? a.launches : 0;  // an invalid harness runs no stress launches
    for (int l = 0; l < launches_to_run && elapsed() < a.time_budget_s; l++, rounds_done++) {
        if (l % 50 == 0) { fprintf(stderr, "[round] %d at %.1f s\n", l, elapsed()); fflush(stderr); }
        for (auto &R : res) {
            float ms = 0;
            current = R.name.c_str(); current_round = l;
            const bool ov = launch(K::fn(R.name), &ms);
            compare();
            record(R, l, ms, ov, true);
        }
    }
    unsigned amp_err = 0;
    CK(cudaMemcpyFromSymbol(&amp_err, lcsf_amp::amp_error, sizeof amp_err));
    const double t_total = elapsed();

    // ---------------------------------------------------------------- JSON
    int drv = 0, rt = 0; CK(cudaDriverGetVersion(&drv)); CK(cudaRuntimeGetVersion(&rt));
    char uuid[64]; char *u = uuid;
    u += sprintf(u, "GPU-");
    for (int i = 0; i < 16; i++) { u += sprintf(u, "%02x", (unsigned char)prop.uuid.bytes[i]); if (i == 3 || i == 5 || i == 7 || i == 9) *u++ = '-'; }
    *u = 0;
    const size_t slash = a.out.rfind('/');
    if (slash != std::string::npos) mkdir(a.out.substr(0, slash).c_str(), 0755);
    FILE *f = fopen(a.out.c_str(), "w");
    if (!f) { perror(a.out.c_str()); return 1; }
    const long ctas = (long)P.grid_x * P.grid_y;
    fprintf(f, "{\n \"test\": \"tk_rotary input-ring WAR (S2)\",\n \"gpu\": \"%s\", \"gpu_uuid\": \"%s\", \"sms\": %d, "
               "\"driver\": %d, \"runtime\": %d,\n", prop.name, uuid, prop.multiProcessorCount, drv, rt);
    fprintf(f, " \"config\": {\"d\": %d, \"B\": %d, \"H\": %d, \"N\": %d, \"seed\": %llu, \"oracle\": \"%s\", "
               "\"tol_rel\": %g, \"tol_abs\": %g, \"launches_requested\": %d, \"amp_mode\": \"%s\", \"amp_rounds\": %u, "
               "\"amp_max_cycles\": %u, \"cotraffic_us\": %g, \"time_budget_s\": %g, \"grid\": [%d, %d], \"block\": %d, "
               "\"smem\": %zu, \"occupancy_min\": %d, \"carveout_cotraffic\": \"%s\", \"carveout_rotary\": \"%s\"},\n",
            D, P.B, P.H, P.N, (unsigned long long)a.seed, a.oracle.c_str(), g_tol_rel, g_tol_abs, a.launches,
            a.amp_mode.c_str(), a.amp_rounds, a.amp_max_cycles, a.cotraffic_us, a.time_budget_s, P.grid_x, P.grid_y,
            K::threads, smem, occupancy_min, cot ? "max_shared" : "n/a", cot && a.rotary_carveout_max ? "max_shared" : "default");
    fprintf(f, " \"handoffs_per_launch\": {\"ctas\": %ld, \"iters_per_cta\": %d, \"slot_reloads\": %ld, \"warp_tile_reloads\": %ld},\n",
            ctas, P.num_iters, ctas * (P.num_iters - 3), ctas * (P.num_iters - 3) * 8);
    fprintf(f, " \"inputs\": {\"pairs_plus3\": %ld, \"identical_plus3\": %ld, \"pairs_plus6\": %ld, \"identical_plus6\": %ld, "
               "\"sampled_elems\": %ld, \"stale3_indistinguishable_elems\": %ld},\n",
            pairs[0], same[0], pairs[1], same[1], sens_elems, sens_same);
    fprintf(f, " \"golden\": {\"from\": \"fenced launch 0\", \"ok\": %s, \"oracle_fail_elems\": %ld, \"unwritten_elems\": %ld, "
               "\"hash\": \"%016llx\", \"sincos_model\": %d, \"sampled_elems\": %ld, \"model0_fail\": %ld, \"model1_fail\": %ld},\n",
            golden_ok ? "true" : "false", gold_bad, gold_unwritten, gold_hash, g_sincos_model, model_elems, model_fail[0], model_fail[1]);
    fprintf(f, " \"sensitivity\": {\"substitutions\": %d, \"detected\": %d, \"classified_stale3\": %d},\n",
            sens_done, sens_detected, sens_classified);
    fprintf(f, " \"cotraffic_sms_min\": %d,\n", cot ? cot_sms_min : 0);
    fprintf(f, " \"amp_error\": %u, \"rounds_done\": %d, \"setup_s\": %.2f, \"total_s\": %.2f,\n", amp_err, rounds_done, t_setup, t_total);
    fprintf(f, " \"variants\": {\n");
    for (size_t i = 0; i < res.size(); i++) {
        auto &R = res[i];
        const Stats S = stats(R.ms);
        fprintf(f, "  \"%s\": {\"warmup_tiles_bit\": %ld, \"warmup_tiles_oracle\": %ld, \"launches\": %d, "
                   "\"weak_launches_bit\": %d, \"weak_launches_oracle\": %d, \"unwritten_launches\": %d, \"cotraffic_overlapped\": %s,\n",
                R.name.c_str(), R.warm_tiles_bit, R.warm_tiles_oracle, R.launches, R.weak_launches_bit,
                R.weak_launches_oracle, R.unwritten_launches, cot ? std::to_string(R.cot_overlapped).c_str() : "null");
        fprintf(f, "   \"tiles_bit\": %ld, \"tiles_oracle\": %ld, \"elems_bit\": %ld, \"elems_oracle\": %ld, "
                   "\"distinct_hashes\": %zu, \"hash_equals_golden\": %s,\n",
                R.tiles_bit, R.tiles_oracle, R.elems_bit, R.elems_oracle, R.hashes.size(),
                R.hashes.size() == 1 && *R.hashes.begin() == gold_hash ? "true" : "false");
        fprintf(f, "   \"ms\": {\"mean\": %.4f, \"p10\": %.4f, \"p50\": %.4f, \"p90\": %.4f, \"max\": %.4f},\n", S.mean, S.p10, S.p50, S.p90, S.max);
        fprintf(f, "   \"detailed_launches\": %d, \"unclassified_tiles\": %ld, \"classes\": {\"own\": %ld, \"s3\": %ld, \"s6\": %ld, "
                   "\"p3\": %ld, \"unwritten\": %ld, \"other\": %ld},\n",
                R.detailed, R.unclassified_tiles, R.cls.own, R.cls.s3, R.cls.s6, R.cls.p3, R.cls.unwritten, R.cls.other);
        fprintf(f, "   \"per_launch_tiles_bit\": [");
        for (size_t k = 0; k < R.per_launch_tiles_bit.size(); k++) fprintf(f, "%s%d", k ? ", " : "", R.per_launch_tiles_bit[k]);
        fprintf(f, "],\n   \"diff_tiles\": [");
        for (size_t k = 0; k < R.diff_tiles.size(); k++) fprintf(f, "%s\n    %s", k ? "," : "", R.diff_tiles[k].c_str());
        fprintf(f, "]}%s\n", i + 1 < res.size() ? "," : "");
    }
    fprintf(f, " }\n}\n");
    fclose(f);
    for (auto &R : res)
        fprintf(stderr, "[%s] launches %d, weak (bit) %d, weak (oracle) %d, hashes %zu, ms p50 %.4f, cot overlap %d, "
                        "classes own %ld s3 %ld s6 %ld p3 %ld other %ld\n",
                R.name.c_str(), R.launches, R.weak_launches_bit, R.weak_launches_oracle, R.hashes.size(), stats(R.ms).p50,
                R.cot_overlapped, R.cls.own, R.cls.s3, R.cls.s6, R.cls.p3, R.cls.other);
    const bool sens_ok = !golden_ok || sens_detected == sens_done && sens_classified == sens_done;
    return !golden_ok || !sens_ok || amp_err ? 4 : 0;
}

int main(int argc, char **argv) {
    const Args a = parse(argc, argv);
    return a.d == 64 ? run<64>(a) : run<128>(a);
}
