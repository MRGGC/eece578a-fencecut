// P9 multi-cubin GEMM timer (hw/p9/README.md sections 1, 3, 4; personal/p9-plan.md Part 2 row #1).
//
// One process times several cubin variants of one GEMM config of corpus/src/cutlass_gemm.cu (the
// CUTLASS persistent warp-specialized fp16 GEMM) on one set of buffers:
//
//   gemm_time_<config> --spec SPEC_FILE --records OUT_JSONL
//   gemm_time_<config> --describe       (no GPU: sizeof(Params), smem, block, cluster as JSON)
//
// The driver is included as it is, with its main() renamed, so its types (Gemm, GemmKernel,
// ElementA/B/D), its reference_gemm kernel, hash_d and WrongLog are the corpus ones and its device
// code is the corpus device code (hw/p9/build_gemm.py checks that the embedded GEMM kernel's SASS
// equals the P6 original binary's). It is built with exactly the corpus nvcc flags of the config
// (-DGEMM_SM90 / -DGEMM_SM100, -DSCHEDULE_PINGPONG, -DCLUSTER_M), which also name the config here.
//
// Setup: Params from CUTLASS (gemm.initialize(args, workspace), gemm.params()). Each variant cubin
// is loaded as its own module (cuModuleLoadData; `aa` loads the shipped cubin a second time), its
// entry (the spec's `entry`, which must be the name of the binary's own kernel) must take exactly
// one parameter of sizeof(Params) bytes (cuFuncGetParamInfo), and gets CUTLASS's function
// attributes (max dynamic shared memory; non-portable cluster size for a cluster launch). Launch:
// cuLaunchKernelEx with kernelParams {&params}, grid / block / shared memory as GemmUniversalAdapter
// computes them (GemmKernel::get_grid_shape(params), get_block_shape(), SharedStorageSize), and the
// cluster-dimension attribute only when the cluster is larger than 1 (coop_c2, sm100_2sm_c2), as
// ClusterLauncher does. `native` (path "-") is the binary's own kernel launched by gemm.run().
// Checks: D reset to 0xff bytes (NaN), one launch, D compared bit for bit with the driver's
// reference GEMM; detail = {d_hash (the driver's hash_d), mismatches, ref_hash, wrong_tiles}.
// The round loop and the records are hw/p9/p9_rounds.cuh's. Exit 0 ok, 2 an `exact` check failed,
// 1 an error (the `case` record says which).

#define main fencecut_gemm_driver_main
#include "../../corpus/src/cutlass_gemm.cu"   // the corpus driver, unedited
#undef main

#include <cuda.h>

#include <memory>

#include "p9_rounds.cuh"

#if defined(GEMM_SM90)
#define P9_ARCH "sm_90a"
#if defined(SCHEDULE_PINGPONG)
#define P9_SCHEDULE "pingpong"
#else
#define P9_SCHEDULE "coop"
#endif
#elif defined(GEMM_SM100)
#define P9_ARCH "sm_100a"
#if CLUSTER_M == 2
#define P9_SCHEDULE "sm100_2sm"
#else
#define P9_SCHEDULE "sm100_1sm"
#endif
#endif
#define P9_STR2(x) #x
#define P9_STR(x) P9_STR2(x)
static const char *const kConfig = P9_SCHEDULE "_c" P9_STR(CLUSTER_M);

using Params = typename Gemm::Params;
using ClusterShapeP = typename GemmKernel::DispatchPolicy::ClusterShape;
static_assert(cute::is_static_v<ClusterShapeP>, "the timer assumes a static cluster shape (as our configs have)");

static void rt_check(cudaError_t e, const char *what)
{
    if (e != cudaSuccess)
        throw p9::Error(std::string(what) + ": " + cudaGetErrorString(e));
}

// The launch configuration GemmUniversalAdapter::run(params) uses.
static p9::Launch cutlass_launch(const Params &params)
{
    dim3 grid = Gemm::get_grid_shape(params);
    dim3 block = GemmKernel::get_block_shape();
    p9::Launch l;
    l.grid[0] = grid.x, l.grid[1] = grid.y, l.grid[2] = grid.z;
    l.block[0] = block.x, l.block[1] = block.y, l.block[2] = block.z;
    l.cluster[0] = unsigned(cute::size<0>(ClusterShapeP{}));
    l.cluster[1] = unsigned(cute::size<1>(ClusterShapeP{}));
    l.cluster[2] = unsigned(cute::size<2>(ClusterShapeP{}));
    l.smem = unsigned(GemmKernel::SharedStorageSize);
    return l;
}

// `--describe`: the compile-time facts of this config as one JSON line, with no CUDA call (no GPU
// needed). build_gemm.py checks them against the shipped cubin's ELF (parameter size, threads).
static int describe()
{
    dim3 block = GemmKernel::get_block_shape();
    printf("%s\n", p9::Obj()
                       .add("config", p9::jstr(kConfig))
                       .add("arch", p9::jstr(P9_ARCH))
                       .add("params_bytes", p9::jint((long long)sizeof(Params)))
                       .add("smem", p9::jint((long long)GemmKernel::SharedStorageSize))
                       .add("block", p9::jints({(long long)block.x, (long long)block.y, (long long)block.z}))
                       .add("cluster", p9::jints({(long long)cute::size<0>(ClusterShapeP{}),
                                                  (long long)cute::size<1>(ClusterShapeP{}),
                                                  (long long)cute::size<2>(ClusterShapeP{})}))
                       .add("max_threads_per_block", p9::jint((long long)GemmKernel::MaxThreadsPerBlock))
                       .str()
                       .c_str());
    return 0;
}

int main(int argc, char **argv)
{
    if (argc == 2 && std::string(argv[1]) == "--describe")
        return describe();
    auto t0 = p9::Clock::now();
    p9::Cli cli;
    try {
        cli = p9::parse_cli(argc, argv);
    } catch (const std::exception &e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    p9::CaseInfo info;
    info.harness = "gemm";
    info.kernel = kConfig;
    info.arch = P9_ARCH;
    std::unique_ptr<p9::Case> kase;
    std::vector<std::string> names;
    try {
        p9::Spec spec = p9::read_spec(cli.spec);
        for (auto &v : spec.variants)
            names.push_back(v.name);
        info.job = spec.has("job") ? spec.get("job") : "";
        info.case_name = spec.has("case") ? spec.get("case") : "";
        p9::info_from_spec(info, spec);
        p9::require_baseline(spec);
        int m = int(spec.get_int("m")), n = int(spec.get_int("n")), k = int(spec.get_int("k"));
        if (m <= 0 || n <= 0 || k <= 0)
            throw p9::Error("spec: m, n, k must be positive");
        unsigned seed = unsigned(info.data_seed);
        if ((long long)seed != info.data_seed)
            throw p9::Error("spec: data_seed must fit an unsigned int");
        info.shape = p9::jints({(long long)m, (long long)n, (long long)k});
        const std::string entry = spec.get("entry");

        rt_check(cudaSetDevice(0), "cudaSetDevice");
        rt_check(cudaFree(nullptr), "cudaFree(0)");   // the runtime's primary context, current from here on
        CUdevice dev;
        P9_CU(cuCtxGetDevice(&dev));
        info.gpu_uuid = p9::gpu_uuid(dev);
        kase.reset(new p9::Case(info, cli.records, t0));
        p9::Case &c = *kase;

        // The binary's own kernel must be the spec's entry (the cubins are variants of it).
        const char *own = nullptr;
        rt_check(cudaFuncGetName(&own, (const void *)cutlass::device_kernel<GemmKernel>), "cudaFuncGetName");
        if (!own || entry != own)
            throw p9::Error(std::string("spec entry ") + entry + " is not this binary's kernel " + (own ? own : "?"));

        // Inputs and buffers exactly as the driver's main() makes them.
        std::vector<ElementA> host_a(size_t(m) * k);
        std::vector<ElementB> host_b(size_t(n) * k);
        srand(seed);
        for (auto &x : host_a) x = ElementA(rand() % 3 - 1);
        for (auto &x : host_b) x = ElementB(rand() % 3 - 1);
        ElementA *a;
        ElementB *b;
        ElementD *d, *d_ref;
        size_t d_bytes = size_t(m) * n * sizeof(ElementD);
        rt_check(cudaMalloc(&a, host_a.size() * sizeof(ElementA)), "cudaMalloc(a)");
        rt_check(cudaMalloc(&b, host_b.size() * sizeof(ElementB)), "cudaMalloc(b)");
        rt_check(cudaMalloc(&d, d_bytes), "cudaMalloc(d)");
        rt_check(cudaMalloc(&d_ref, d_bytes), "cudaMalloc(d_ref)");
        rt_check(cudaMemcpy(a, host_a.data(), host_a.size() * sizeof(ElementA), cudaMemcpyHostToDevice), "cudaMemcpy(a)");
        rt_check(cudaMemcpy(b, host_b.data(), host_b.size() * sizeof(ElementB), cudaMemcpyHostToDevice), "cudaMemcpy(b)");
        rt_check(cudaMemset(d, 0xff, d_bytes), "cudaMemset(d)");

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
        static Gemm gemm;   // static: the native launcher outlives this block's exceptions
        if (gemm.can_implement(args) != cutlass::Status::kSuccess)
            throw p9::Error("cannot implement");
        void *workspace = nullptr;
        rt_check(cudaMalloc(&workspace, Gemm::get_workspace_size(args) + 1), "cudaMalloc(workspace)");
        if (gemm.initialize(args, workspace) != cutlass::Status::kSuccess)
            throw p9::Error("gemm.initialize failed");
        Params params = gemm.params();   // one copy, read by every cubin launch
        p9::Launch launch = cutlass_launch(params);
        c.info().launch = launch.json();

        // The reference D, once.
        dim3 rblock(16, 16), rgrid((n + 15) / 16, (m + 15) / 16);
        reference_gemm<<<rgrid, rblock>>>(a, b, d_ref, m, n, k);
        rt_check(cudaGetLastError(), "reference_gemm launch");
        rt_check(cudaDeviceSynchronize(), "reference_gemm");
        std::vector<ElementD> got(size_t(m) * n), want(size_t(m) * n);
        rt_check(cudaMemcpy(want.data(), d_ref, d_bytes, cudaMemcpyDeviceToHost), "cudaMemcpy(d_ref)");
        unsigned long long ref_hash = hash_d(want);

        CUstream s;
        P9_CU(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING));
        std::vector<p9::Variant> variants;
        for (auto &vs : spec.variants) {
            p9::Variant v{vs.name, vs.expect, {}};
            if (vs.builtin()) {
                if (vs.name != "native")
                    throw p9::Error("variant " + vs.name + ": only 'native' may be built in (path -)");
                v.launch = [](CUstream st) {
                    cutlass::Status r = gemm.run((cudaStream_t)st);
                    if (r != cutlass::Status::kSuccess)
                        throw p9::Error(std::string("native gemm.run: ") + cutlassGetStatusString(r));
                };
            } else {
                p9::ModuleKernel mk = p9::load_kernel(vs.path, entry, sizeof(Params), launch, "variant " + vs.name);
                v.launch = [mk, launch, &params](CUstream st) { p9::launch_ex(mk.func, launch, st, &params); };
            }
            variants.push_back(std::move(v));
        }

        auto check = [&](p9::Variant &v, CUstream st) {
            rt_check(cudaMemsetAsync(d, 0xff, d_bytes, (cudaStream_t)st), "cudaMemsetAsync(d)");
            v.launch(st);
            P9_CU(cuStreamSynchronize(st));
            rt_check(cudaMemcpy(got.data(), d, d_bytes, cudaMemcpyDeviceToHost), "cudaMemcpy(d)");
            WrongLog wrong(m, n);
            long bad = wrong.compare(got, want);
            char dh[24], rh[24];
            snprintf(dh, sizeof dh, "%016llx", hash_d(got));
            snprintf(rh, sizeof rh, "%016llx", ref_hash);
            return p9::CheckResult{bad == 0, p9::Obj()
                                                 .add("d_hash", p9::jstr(dh))
                                                 .add("mismatches", p9::jint(bad))
                                                 .add("ref_hash", p9::jstr(rh))
                                                 .add("wrong_tiles", p9::jint(wrong.wrong_tiles()))
                                                 .str()};
        };
        return c.run(variants, check, s);
    } catch (const std::exception &e) {
        fprintf(stderr, "gemm_time_%s: %s\n", kConfig, e.what());
        try {
            if (kase)
                return kase->fail(e.what(), names);
            p9::Case c(info, cli.records, t0);
            return c.fail(e.what(), names);
        } catch (const std::exception &e2) {
            fprintf(stderr, "gemm_time_%s: %s\n", kConfig, e2.what());
            return 1;
        }
    }
}
