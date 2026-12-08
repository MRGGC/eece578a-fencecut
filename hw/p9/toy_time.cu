// P9 laptop spike (hw/p9/README.md; personal/p9-plan.md Part 2 row #1): the GEMM timer's launch path
// and record format end to end, on any GPU (the laptop's RTX 4050 is sm_89, no TMA), with a toy
// kernel instead of CUTLASS.
//
// The kernel takes one large by-value __grid_constant__ struct (ToyParams, 264 bytes) as CUTLASS's
// kernels take Params. Each variant is a cubin of this same file compiled with -cubin
// -DTOY_VARIANT=v, loaded with cuModuleLoadData (each variant its own module) and launched with
// cuLaunchKernelEx {&params} through hw/p9/p9_rounds.cuh, after checking that the entry's only
// parameter is sizeof(ToyParams) bytes; `native` (path "-") is the kernel embedded in this binary,
// launched through the runtime as gemm.run() launches CUTLASS's. Variants:
//   TOY_VARIANT 0  the reference kernel (the binary embeds this one)
//   TOY_VARIANT 1  slower, same output (extra rounds of work into a dead value)
//   TOY_VARIANT 2  wrong output (every element + 1)
//   TOY_VARIANT 3  a different parameter struct size (the parameter-size check must reject it)
//
//   nvcc -arch=sm_89 -O3 -std=c++17 -o toy_time hw/p9/toy_time.cu -lcuda
//   nvcc -arch=sm_89 -O3 -std=c++17 -cubin -DTOY_VARIANT=1 -o slow.cubin hw/p9/toy_time.cu
//   ./toy_time --spec SPEC --records OUT.jsonl
// Spec keys (README section 4): job case m (elements) data_seed L rounds warmup_s time_budget_s
// order_seed baseline entry, and variant lines. tests/test_p9_gemm.py builds and runs it.

#include <cuda_runtime.h>

#include <cstdint>

#ifndef TOY_VARIANT
#define TOY_VARIANT 0
#endif

constexpr int kCoef = 60;

struct ToyParams {
    unsigned *out;
    const unsigned *in;
    int n;
    int iters;
    unsigned coef[kCoef];
#if TOY_VARIANT == 3
    unsigned extra[4];
#endif
};
static_assert(sizeof(ToyParams) >= 256, "the spike needs a large by-value struct");

__host__ __device__ inline unsigned toy_step(unsigned v, unsigned c, int j)
{
    return (v * c + unsigned(j)) ^ (v >> 7);
}

extern "C" __global__ void toy_kernel(const __grid_constant__ ToyParams p)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n)
        return;
    unsigned v = p.in[i];
    for (int it = 0; it < p.iters; it++)
        for (int j = 0; j < kCoef; j++)
            v = toy_step(v, p.coef[j], j);
#if TOY_VARIANT == 1
    unsigned w = v;
    for (int it = 0; it < 3 * p.iters; it++)
        for (int j = 0; j < kCoef; j++)
            w = toy_step(w, p.coef[j], j + 1);
    if (w == 0x9e3779b9u && v == 0x7f4a7c15u)   // never both: keeps the extra work alive
        v ^= 1;
#endif
#if TOY_VARIANT == 2
    v += 1;
#endif
    p.out[i] = v;
}

#if !defined(__CUDA_ARCH__)
#include <memory>

#include "p9_rounds.cuh"

constexpr int kIters = 32;

static unsigned toy_ref(unsigned v, const ToyParams &p)
{
    for (int it = 0; it < p.iters; it++)
        for (int j = 0; j < kCoef; j++)
            v = toy_step(v, p.coef[j], j);
    return v;
}

static void rt_check(cudaError_t e, const char *what)
{
    if (e != cudaSuccess)
        throw p9::Error(std::string(what) + ": " + cudaGetErrorString(e));
}

int main(int argc, char **argv)
{
    auto t0 = p9::Clock::now();
    p9::Cli cli;
    try {
        cli = p9::parse_cli(argc, argv);
    } catch (const std::exception &e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    p9::CaseInfo info;
    info.harness = "toy";
    info.kernel = "toy";
    info.arch = "sm_89";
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
        int n = int(spec.get_int("m"));
        info.shape = p9::jints({n});

        rt_check(cudaSetDevice(0), "cudaSetDevice");
        rt_check(cudaFree(nullptr), "cudaFree(0)");   // the runtime's primary context, current from here on
        CUdevice dev;
        P9_CU(cuCtxGetDevice(&dev));
        info.gpu_uuid = p9::gpu_uuid(dev);
        kase.reset(new p9::Case(info, cli.records, t0));
        p9::Case &c = *kase;

        // inputs: deterministic from data_seed
        std::vector<unsigned> host_in(n), want(n), got(n);
        uint64_t st = uint64_t(info.data_seed);
        for (auto &x : host_in)
            x = unsigned(p9::splitmix64(st));
        ToyParams params;
        memset(&params, 0, sizeof params);
        for (int j = 0; j < kCoef; j++)
            params.coef[j] = unsigned(p9::splitmix64(st)) | 1u;
        params.n = n;
        params.iters = kIters;
        for (int i = 0; i < n; i++)
            want[i] = toy_ref(host_in[i], params);
        unsigned *d_in, *d_out;
        rt_check(cudaMalloc(&d_in, n * sizeof(unsigned)), "cudaMalloc");
        rt_check(cudaMalloc(&d_out, n * sizeof(unsigned)), "cudaMalloc");
        rt_check(cudaMemcpy(d_in, host_in.data(), n * sizeof(unsigned), cudaMemcpyHostToDevice), "cudaMemcpy");
        params.in = d_in;
        params.out = d_out;

        p9::Launch launch;
        launch.block[0] = 256;
        launch.grid[0] = unsigned((n + 255) / 256);
        c.info().launch = launch.json();

        CUstream s;
        P9_CU(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING));
        const std::string entry = spec.get("entry");
        std::vector<p9::Variant> variants;
        for (auto &vs : spec.variants) {
            p9::Variant v{vs.name, vs.expect, {}};
            if (vs.builtin()) {
                if (vs.name != "native")
                    throw p9::Error("variant " + vs.name + ": only 'native' may be built in");
                v.launch = [launch, params](CUstream st_) {
                    toy_kernel<<<dim3(launch.grid[0]), dim3(launch.block[0]), 0, (cudaStream_t)st_>>>(params);
                    rt_check(cudaGetLastError(), "native launch");
                };
            } else {
                p9::ModuleKernel k = p9::load_kernel(vs.path, entry, sizeof(ToyParams), launch, "variant " + vs.name);
                v.launch = [k, launch, &params](CUstream st_) { p9::launch_ex(k.func, launch, st_, &params); };
            }
            variants.push_back(std::move(v));
        }
        auto check = [&](p9::Variant &v, CUstream st_) {
            P9_CU(cuMemsetD8Async(CUdeviceptr(d_out), 0xff, n * sizeof(unsigned), st_));
            v.launch(st_);
            P9_CU(cuStreamSynchronize(st_));
            P9_CU(cuMemcpyDtoH(got.data(), CUdeviceptr(d_out), n * sizeof(unsigned)));
            long bad = 0;
            uint64_t h = 1469598103934665603ull;
            for (int i = 0; i < n; i++) {
                bad += got[i] != want[i];
                h = (h ^ got[i]) * 1099511628211ull;
            }
            char hx[24];
            snprintf(hx, sizeof hx, "%016llx", (unsigned long long)h);
            return p9::CheckResult{bad == 0, p9::Obj().add("d_hash", p9::jstr(hx)).add("mismatches", p9::jint(bad)).str()};
        };
        return c.run(variants, check, s);
    } catch (const std::exception &e) {
        fprintf(stderr, "toy_time: %s\n", e.what());
        if (kase)
            return kase->fail(e.what(), names);
        try {
            p9::Case c(info, cli.records, t0);
            return c.fail(e.what(), names);
        } catch (const std::exception &e2) {
            fprintf(stderr, "toy_time: %s\n", e2.what());
            return 1;
        }
    }
}
#endif
