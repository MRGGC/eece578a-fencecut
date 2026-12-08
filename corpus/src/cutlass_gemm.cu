// One CUTLASS warp-specialized, persistent fp16 GEMM with a TMA-store epilogue, D = A * B^T,
// configured with -D flags so that the corpus can hold the same kernel with and without a
// cluster:
//
//   -DGEMM_SM90 -DSCHEDULE_PINGPONG? -DCLUSTER_M=1|2     Hopper, wgmma, Cooperative (or Pingpong)
//   -DGEMM_SM100 -DCLUSTER_M=1|2                         Blackwell, tcgen05, 1-SM (or 2-SM when CLUSTER_M=2)
//
// main() runs the GEMM on A, B with entries in {-1, 0, 1}, so every output is an exact small
// integer, and compares D bit for bit with a naive reference kernel. It prints one JSON line.
//   ./gemm [M N K [iterations [seed [check_every]]]]   (main() below documents the arguments)

#include <cstdio>
#include <cstdlib>
#include <vector>

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

using namespace cute;

#ifndef CLUSTER_M
#define CLUSTER_M 1
#endif

using ElementA = cutlass::half_t;   // row-major M x K
using ElementB = cutlass::half_t;   // column-major K x N, i.e. B^T is row-major N x K
using ElementD = cutlass::half_t;   // column-major M x N
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutD = cutlass::layout::ColumnMajor;
constexpr int Alignment = 8;        // 16 bytes of half_t, needed for TMA
using ClusterShape = Shape<Int<CLUSTER_M>, _1, _1>;

#if defined(GEMM_SM90)
using Arch = cutlass::arch::Sm90;
using TileShape = Shape<_128, _128, _64>;
#if defined(SCHEDULE_PINGPONG)
using MainloopSchedule = cutlass::gemm::KernelTmaWarpSpecializedPingpong;
using EpilogueSchedule = cutlass::epilogue::TmaWarpSpecialized;
#else
using MainloopSchedule = cutlass::gemm::KernelTmaWarpSpecializedCooperative;
using EpilogueSchedule = cutlass::epilogue::TmaWarpSpecializedCooperative;
#endif
#elif defined(GEMM_SM100)
using Arch = cutlass::arch::Sm100;
#if CLUSTER_M == 2
using TileShape = Shape<_256, _128, _64>;
using MainloopSchedule = cutlass::gemm::KernelTmaWarpSpecialized2SmSm100;
using EpilogueSchedule = cutlass::epilogue::TmaWarpSpecialized2Sm;
#else
using TileShape = Shape<_128, _128, _64>;
using MainloopSchedule = cutlass::gemm::KernelTmaWarpSpecialized1SmSm100;
using EpilogueSchedule = cutlass::epilogue::TmaWarpSpecialized1Sm;
#endif
#else
#error "define GEMM_SM90 or GEMM_SM100"
#endif

using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    Arch, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto, float, float,
    void, LayoutD, Alignment,          // no C operand
    ElementD, LayoutD, Alignment,
    EpilogueSchedule>::CollectiveOp;

using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    Arch, cutlass::arch::OpClassTensorOp,
    ElementA, LayoutA, Alignment, ElementB, LayoutB, Alignment, float,
    TileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    MainloopSchedule>::CollectiveOp;

using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

__global__ void reference_gemm(const ElementA *a, const ElementB *b, ElementD *d, int m, int n, int k)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m || col >= n)
        return;
    float sum = 0;
    for (int i = 0; i < k; i++)
        sum += float(a[row * k + i]) * float(b[col * k + i]);
    d[col * m + row] = ElementD(sum);
}

#define CHECK(call)                                                                  \
    do {                                                                             \
        cudaError_t err = (call);                                                    \
        if (err != cudaSuccess) {                                                    \
            printf("{\"ok\": false, \"error\": \"%s at line %d\"}\n", cudaGetErrorString(err), __LINE__); \
            return 1;                                                                \
        }                                                                            \
    } while (0)

// FNV-1a over the raw bits of D: equal hashes mean bitwise-equal outputs (across variants and seeds).
static unsigned long long hash_d(const std::vector<ElementD> &v)
{
    unsigned long long h = 1469598103934665603ull;
    for (auto &x : v) {
        unsigned r = x.raw();
        h = (h ^ (r & 0xffu)) * 1099511628211ull;
        h = (h ^ (r >> 8)) * 1099511628211ull;
    }
    return h;
}

// Where D is wrong (host only; P6 follow-up). Each compare of D with the reference is one "check":
// check 0 is the first, untimed GEMM, check i + 1 timed iteration i. Up to kMaxWrongSamples wrong
// elements (check, row, col, got, want) are kept over all checks, and the 128 x 128 output tiles
// (row / 128, col / 128) that hold a wrong element are counted per check and over all checks.
constexpr int kWrongTile = 128;
constexpr int kMaxWrongSamples = 64;

struct WrongElement {
    int check, row, col;
    unsigned short got, want;
};

struct WrongLog {
    int m, n, tiles_m, tiles_n;
    std::vector<char> any_tile;            // over all checks
    std::vector<long> check_tiles;         // per check: distinct tiles with a wrong element
    std::vector<WrongElement> samples;

    WrongLog(int m_, int n_)
        : m(m_), n(n_), tiles_m((m_ + kWrongTile - 1) / kWrongTile), tiles_n((n_ + kWrongTile - 1) / kWrongTile),
          any_tile(size_t(tiles_m) * tiles_n, 0) {}

    long tiles() const { return long(tiles_m) * tiles_n; }

    long wrong_tiles() const
    {
        long c = 0;
        for (char x : any_tile)
            c += x != 0;
        return c;
    }

    // D is column-major M x N: element (row, col) is at col * m + row. Returns the number of wrong elements.
    long compare(const std::vector<ElementD> &got, const std::vector<ElementD> &want)
    {
        int check = int(check_tiles.size());
        std::vector<char> here(any_tile.size(), 0);
        long bad = 0;
        for (size_t j = 0; j < got.size(); j++) {
            if (got[j].raw() == want[j].raw())
                continue;
            bad++;
            int row = int(j % size_t(m)), col = int(j / size_t(m));
            size_t t = size_t(row / kWrongTile) + size_t(col / kWrongTile) * size_t(tiles_m);
            here[t] = 1;
            any_tile[t] = 1;
            if (samples.size() < size_t(kMaxWrongSamples))
                samples.push_back({check, row, col, got[j].raw(), want[j].raw()});
        }
        long c = 0;
        for (char x : here)
            c += x != 0;
        check_tiles.push_back(c);
        return bad;
    }
};

#ifdef FENCECUT_PROF
// P7 profiling build (personal/p7-plan.md, Part 3). fencecut's instrumenter (`fencecut instrument
// --symbol __fencecut_prof --reuse`) adds warp-execution counters to the device PTX; each adds 1 to
// one u64 slot of this array. Unreferenced by device code, the array reaches the PTX as one line,
// `.global .align 8 .b8 __fencecut_prof[32768];` (the only PTX difference: hw/ptxswap/gemm_ptx_gate.py
// --prof). Kept after reference_gemm so that no device line number moves. Without FENCECUT_PROF the
// device PTX is byte-identical to the corpus PTX.
__device__ unsigned long long __fencecut_prof[4096];
constexpr int kProfSlots = 4096;

// Zeroed before and read after every launch of the GEMM kernel (the first, untimed one and, with
// check_every, each timed iteration). Keeps the first launch's counts and marks the slots that
// differ in a later launch. write() puts them, with the run's own check, in $FENCECUT_PROF_OUT as a
// profile JSON (fencecut/profkeys.py) without the fields only the worker knows (map_sha256, file,
// arch, gpu, gpu_uuid: hw/ptxswap/worker.py fills them in).
struct ProfLog {
    std::vector<unsigned long long> first, cur;
    std::vector<char> varying;
    int launches = 0;

    ProfLog() : first(kProfSlots, 0), cur(kProfSlots, 0), varying(kProfSlots, 0) {}

    cudaError_t zero()
    {
        void *p = nullptr;
        cudaError_t e = cudaGetSymbolAddress(&p, __fencecut_prof);
        return e != cudaSuccess ? e : cudaMemset(p, 0, kProfSlots * sizeof(unsigned long long));
    }

    cudaError_t read()
    {
        cudaError_t e = cudaMemcpyFromSymbol(cur.data(), __fencecut_prof, kProfSlots * sizeof(unsigned long long));
        if (e != cudaSuccess)
            return e;
        if (launches == 0)
            first = cur;
        for (int i = 0; launches > 0 && i < kProfSlots; i++)
            varying[i] |= cur[i] != first[i];
        launches++;
        return cudaSuccess;
    }

    bool write(const char *path, int m, int n, int k, int iterations, unsigned seed, int check_every, long tiles,
               bool ok, long mismatches, long iter_bad, int iter_hash_differs, unsigned long long d_hash) const
    {
        FILE *f = fopen(path, "w");
        if (!f)
            return false;
        fprintf(f, "{\"version\": 1, \"shape\": {\"name\": \"%dx%dx%d\", \"args\": {\"m\": %d, \"n\": %d, \"k\": %d, "
                   "\"iterations\": %d, \"seed\": %u, \"check_every\": %d, \"cluster_m\": %d}}, \"tiles\": %ld, "
                   "\"launches\": %d, \"counts\": [",
                m, n, k, m, n, k, iterations, seed, check_every, CLUSTER_M, tiles, launches);
        for (int i = 0; i < kProfSlots; i++)
            fprintf(f, "%s%llu", i ? ", " : "", first[i]);
        fprintf(f, "], \"varying\": [");
        for (int i = 0, c = 0; i < kProfSlots; i++)
            if (varying[i])
                fprintf(f, "%s%d", c++ ? ", " : "", i);
        fprintf(f, "], \"check\": {\"ok\": %s, \"kind\": \"D == the exact reference, bit for bit, every launch\", "
                   "\"mismatches\": %ld, \"iter_mismatches_total\": %ld, \"iter_hash_differs\": %d, "
                   "\"d_hash\": \"%016llx\"}}\n",
                ok ? "true" : "false", mismatches, iter_bad, iter_hash_differs, d_hash);
        return fclose(f) == 0;
    }
};
#endif

// A half value as a JSON number, or null when it is not finite (JSON has no NaN or Inf).
static void print_half(unsigned short raw)
{
    if ((raw & 0x7c00u) == 0x7c00u)        // exponent all ones: Inf or NaN
        printf("null");
    else
        printf("%.9g", float(cutlass::half_t::bitcast(raw)));
}

// ./gemm [M N K [iterations [seed [check_every]]]]
//   seed         srand() seed of the {-1, 0, 1} inputs (default 1, the inputs of the corpus runs)
//   check_every  1: D is reset to 0xffff (NaN) before, and compared with the reference after,
//                every timed iteration; 0: only the first GEMM is compared. Default: 1 when
//                M * N <= 2^22, else 0.
// Prints one JSON line. Exit 0: every compared D equals the reference bit for bit; 2: a mismatch;
// 1: an error. Besides the counts it records where D is wrong (WrongLog): "tiles" (128 x 128 output
// tiles of D), "wrong_tiles" (tiles with a wrong element in any check), "check_wrong_tiles" (per
// check) and "wrong_samples" (the first 64 wrong elements; got/want as numbers, null if not finite).
int main(int argc, char **argv)
{
    int m = argc > 3 ? atoi(argv[1]) : 4096;
    int n = argc > 3 ? atoi(argv[2]) : 4096;
    int k = argc > 3 ? atoi(argv[3]) : 2048;
    int iterations = argc > 4 ? atoi(argv[4]) : 20;
    unsigned seed = argc > 5 ? unsigned(strtoul(argv[5], nullptr, 10)) : 1u;
    int check_every = argc > 6 ? atoi(argv[6]) : (long(m) * n <= (1L << 22));

    std::vector<ElementA> host_a(size_t(m) * k);
    std::vector<ElementB> host_b(size_t(n) * k);
    srand(seed);
    for (auto &x : host_a) x = ElementA(rand() % 3 - 1);
    for (auto &x : host_b) x = ElementB(rand() % 3 - 1);

    ElementA *a;
    ElementB *b;
    ElementD *d, *d_ref;
    size_t d_bytes = size_t(m) * n * sizeof(ElementD);
    CHECK(cudaMalloc(&a, host_a.size() * sizeof(ElementA)));
    CHECK(cudaMalloc(&b, host_b.size() * sizeof(ElementB)));
    CHECK(cudaMalloc(&d, d_bytes));
    CHECK(cudaMalloc(&d_ref, d_bytes));
    CHECK(cudaMemcpy(a, host_a.data(), host_a.size() * sizeof(ElementA), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(b, host_b.data(), host_b.size() * sizeof(ElementB), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(d, 0xff, d_bytes));   // NaN: an element the GEMM does not write cannot pass

    auto stride_a = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideA{}, make_shape(m, k, 1));
    auto stride_b = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideB{}, make_shape(n, k, 1));
    auto stride_d = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideD{}, make_shape(m, n, 1));
    cutlass::KernelHardwareInfo hw_info;
    hw_info.device_id = 0;
    hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);
    typename Gemm::Arguments args{
        cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k, 1},
        {a, stride_a, b, stride_b},
        {{1.0f, 0.0f}, nullptr, stride_d, d, stride_d},
        hw_info};

    Gemm gemm;
    if (gemm.can_implement(args) != cutlass::Status::kSuccess) {
        printf("{\"ok\": false, \"error\": \"cannot implement\"}\n");
        return 1;
    }
    void *workspace = nullptr;
    CHECK(cudaMalloc(&workspace, Gemm::get_workspace_size(args) + 1));
#ifdef FENCECUT_PROF
    ProfLog prof;
    CHECK(prof.zero());
#endif
    if (gemm.initialize(args, workspace) != cutlass::Status::kSuccess || gemm.run() != cutlass::Status::kSuccess) {
        printf("{\"ok\": false, \"error\": \"gemm failed\"}\n");
        return 1;
    }
    CHECK(cudaDeviceSynchronize());
#ifdef FENCECUT_PROF
    CHECK(prof.read());
#endif

    dim3 block(16, 16), grid((n + 15) / 16, (m + 15) / 16);
    reference_gemm<<<grid, block>>>(a, b, d_ref, m, n, k);
    CHECK(cudaDeviceSynchronize());
    std::vector<ElementD> got(size_t(m) * n), want(size_t(m) * n);
    CHECK(cudaMemcpy(got.data(), d, d_bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(want.data(), d_ref, d_bytes, cudaMemcpyDeviceToHost));
    WrongLog wrong(m, n);
    long mismatches = wrong.compare(got, want);
    unsigned long long d_hash = hash_d(got), ref_hash = hash_d(want);

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    float ms = 0;
    std::vector<long> iter_mismatches;
    int iter_hash_differs = 0;
    if (!check_every) {
        CHECK(cudaEventRecord(start));
        for (int i = 0; i < iterations; i++)
            gemm.run();
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        CHECK(cudaEventElapsedTime(&ms, start, stop));
    } else {
        // timed: each GEMM alone between two events; untimed: the reset and the compare
        for (int i = 0; i < iterations; i++) {
            CHECK(cudaMemset(d, 0xff, d_bytes));
#ifdef FENCECUT_PROF
            CHECK(prof.zero());
#endif
            CHECK(cudaEventRecord(start));
            cutlass::Status st = gemm.run();
            CHECK(cudaEventRecord(stop));
            CHECK(cudaEventSynchronize(stop));
#ifdef FENCECUT_PROF
            CHECK(prof.read());
#endif
            if (st != cutlass::Status::kSuccess) {
                printf("{\"ok\": false, \"error\": \"gemm failed in iteration %d\"}\n", i);
                return 1;
            }
            float t = 0;
            CHECK(cudaEventElapsedTime(&t, start, stop));
            ms += t;
            CHECK(cudaMemcpy(got.data(), d, d_bytes, cudaMemcpyDeviceToHost));
            long bad = wrong.compare(got, want);
            iter_mismatches.push_back(bad);
            iter_hash_differs += hash_d(got) != d_hash;
        }
    }
    long iter_bad = 0;
    for (long x : iter_mismatches)
        iter_bad += x;
    bool ok = mismatches == 0 && iter_bad == 0;
#ifdef FENCECUT_PROF
    const char *prof_path = getenv("FENCECUT_PROF_OUT");
    bool prof_written = prof_path && prof.write(prof_path, m, n, k, iterations, seed, check_every, wrong.tiles(), ok,
                                                mismatches, iter_bad, iter_hash_differs, d_hash);
#endif

    printf("{\"ok\": %s, \"mismatches\": %ld, \"m\": %d, \"n\": %d, \"k\": %d, \"cluster_m\": %d, "
           "\"seed\": %u, \"d_hash\": \"%016llx\", \"ref_hash\": \"%016llx\", \"checked_iterations\": %d, "
           "\"iter_mismatches_total\": %ld, \"iter_hash_differs\": %d, \"iter_mismatches\": [",
           ok ? "true" : "false", mismatches, m, n, k, CLUSTER_M, seed, d_hash, ref_hash,
           int(iter_mismatches.size()), iter_bad, iter_hash_differs);
    for (size_t i = 0; i < iter_mismatches.size(); i++)
        printf("%s%ld", i ? ", " : "", iter_mismatches[i]);
    printf("], \"iterations\": %d, \"ms_per_gemm\": %.5f", iterations, ms / iterations);
    printf(", \"tile_m\": %d, \"tile_n\": %d, \"tiles\": %ld, \"wrong_tiles\": %ld, \"check_wrong_tiles\": [",
           kWrongTile, kWrongTile, wrong.tiles(), wrong.wrong_tiles());
    for (size_t i = 0; i < wrong.check_tiles.size(); i++)
        printf("%s%ld", i ? ", " : "", wrong.check_tiles[i]);
    printf("], \"wrong_samples\": [");
    for (size_t i = 0; i < wrong.samples.size(); i++) {
        const WrongElement &w = wrong.samples[i];
        printf("%s{\"check\": %d, \"row\": %d, \"col\": %d, \"got\": ", i ? ", " : "", w.check, w.row, w.col);
        print_half(w.got);
        printf(", \"want\": ");
        print_half(w.want);
        printf(", \"got_raw\": %u, \"want_raw\": %u}", unsigned(w.got), unsigned(w.want));
    }
    printf("]");
#ifdef FENCECUT_PROF
    printf(", \"prof_launches\": %d, \"prof_written\": %s", prof.launches, prof_written ? "true" : "false");
#endif
    printf("}\n");
    return ok ? 0 : 2;
}
