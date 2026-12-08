// Co-residency pilot (P11 C3, condition X): can a traffic CTA run on the same SM as a ThunderKittens rotary CTA?
//
// Rotary (lcsf::kernel<rotary_template<D>>, rotary.cu included unchanged, as stress/tk_rotary/rotary_stress.cu)
// uses 168 registers x 384 threads = 64,512 per CTA, 3 warps x 5,376 = 16,128 per SM sub-partition (16,384 each),
// leaving 256 = one warp at <= 8 registers per thread. P3's 16-register cotraffic never overlapped rotary
// (results/stress-tk-rotary.md, steps 0-0c). This pilot launches an 8-register traffic kernel first (one CTA per
// SM, `--warps` warps of 32 threads), waits until every traffic CTA has started, then launches rotary on a
// second stream; the overlap test is described at traffic_s. Serialised launches take about the traffic
// duration (P3: 2.19 ms against 2 ms of traffic).
//
// Traffic: `s` (each lane loads and stores a shared word at a 32-byte lane stride, 8-way bank conflicts, 1 KiB
// static shared), or `none` (rotary alone: its quiet kernel time). The pilot checks at run time that the traffic
// kernel uses <= 8 registers (cudaFuncGetAttributes) and records it. Rotary's dynamic shared memory is MAX_SHARED_MEMORY - slack (upstream: slack 2048, which
// leaves 912 B, less than the 1 KiB the driver reserves per CTA; P3 step 0b used 4096).
//
//   pilot_rotary --d 64 --traffic s|none --warps 1|4 --slack 2048|4096 --dur-us 2000 --launches 8 --out F.json
//
// Exit codes: 0 ok, 2 CUDA error, 3 traffic kernel above 8 registers, 5 watchdog (launch did not finish).
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>
#include <algorithm>
#include <unistd.h>

#define main tk_rotary_upstream_harness_main
#include "kernels/rotary/rotary.cu"
#undef main
#undef ATTN_B
#undef ATTN_N
#undef ATTN_H
#undef ATTN_D

#include "traffic.cuh"

extern "C" __global__ void pilot_stamp(unsigned *p) {  // rotary's stream, before and after it
  unsigned t;
  asm volatile("mov.u32 %0, %%globaltimer_lo;" : "=r"(t));
  *p = t;
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(e_), __FILE__, __LINE__, cudaGetErrorString(e_)); \
    exit(2); } } while (0)

struct Args {
  int d = 64, B = 16, H = 16, N = 4224, warps = 4, slack = 4096, launches = 8;
  double dur_us = 2000, timeout_s = 5;
  std::string traffic = "s", out = "pilot.json";
};

template <int D> int run(const Args &a) {
  using K = rotary_template<D>;
  using lay = typename K::layout;
  void *fn = (void *)kittens::prototype::lcsf::kernel<K>;
  const int threads = kittens::prototype::detail::NUM_THREADS_v<K>;
  const size_t elems = (size_t)a.B * a.H * a.N * D;
  kittens::bf16 *x, *o, *sn, *cs;
  CK(cudaMalloc(&x, elems * 2)); CK(cudaMalloc(&o, elems * 2));
  CK(cudaMalloc(&sn, (size_t)a.N * D)); CK(cudaMalloc(&cs, (size_t)a.N * D));
  CK(cudaMemset(x, 0, elems * 2)); CK(cudaMemset(sn, 0, (size_t)a.N * D)); CK(cudaMemset(cs, 0, (size_t)a.N * D));
  typename lay::seq_global Og{o, (size_t)a.B, (size_t)a.H, (size_t)a.N, nullptr};
  typename lay::seq_global Xg{x, (size_t)a.B, (size_t)a.H, (size_t)a.N, nullptr};
  typename lay::rope_global SINg{sn, nullptr, nullptr, (size_t)a.N, nullptr};
  typename lay::rope_global COSg{cs, nullptr, nullptr, (size_t)a.N, nullptr};
  typename lay::globals g{Og, Xg, SINg, COSg, 4};  // BATCHES_PER_BLOCK = 4, as dispatch_fused_rotary
  const size_t smem = MAX_SHARED_MEMORY - a.slack;
  CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  const dim3 grid(a.N / 128, a.B / 4), block(threads);

  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  const int sms = prop.multiProcessorCount;
  cudaFuncAttributes fr, fs;
  CK(cudaFuncGetAttributes(&fr, fn));
  CK(cudaFuncGetAttributes(&fs, (const void *)traffic_s));
  const bool use_t = a.traffic != "none";
  const void *tfn = (const void *)traffic_s;
  const int tregs = fs.numRegs;
  // An SM changes its L1/shared carveout only when idle (P3 step 0c): give the traffic kernel the same one.
  CK(cudaFuncSetAttribute(tfn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
  CK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));

  unsigned char *h_started, *d_started;
  CK(cudaHostAlloc(&h_started, sms, cudaHostAllocMapped));
  CK(cudaHostGetDevicePointer(&d_started, h_started, 0));
  cudaStream_t st, st2; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

  auto hang = [&](const char *what) {
    FILE *h = fopen((a.out + ".hang.json").c_str(), "w");
    if (h) { fprintf(h, "{\"what\": \"%s\", \"traffic\": \"%s\"}\n", what, a.traffic.c_str()); fclose(h); }
    fprintf(stderr, "[watchdog] %s\n", what);
    _exit(5);
  };
  auto wait_stream = [&](cudaStream_t s_, const char *what) {
    const auto t0 = std::chrono::steady_clock::now();
    cudaError_t q;
    while ((q = cudaStreamQuery(s_)) == cudaErrorNotReady)
      if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > a.timeout_s) hang(what);
    CK(q);
  };
  FILE *f = fopen(a.out.c_str(), "w");
  if (!f) { perror("out"); return 2; }
  fprintf(f, "{\"gpu\": \"%s\", \"sms\": %d, \"d\": %d, \"grid\": [%d, %d], \"block\": %d, \"rotary_regs\": %d, "
             "\"rotary_dyn_smem\": %zu, \"rotary_static_smem\": %zu, \"slack\": %d, \"traffic\": \"%s\", \"warps\": %d, "
             "\"traffic_regs\": %d, \"traffic_static_smem\": %zu, \"dur_us\": %g, \"reserved_smem_per_block\": %zu, "
             "\"smem_per_sm\": %zu, \"regs_per_sm\": %d,\n \"launches\": [",
          prop.name, sms, D, grid.x, grid.y, threads, fr.numRegs, smem, fr.sharedSizeBytes, a.slack, a.traffic.c_str(),
          a.warps, fs.numRegs, fs.sharedSizeBytes, a.dur_us, prop.reservedSharedMemPerBlock,
          prop.sharedMemPerMultiprocessor, prop.regsPerMultiprocessor);
  if (use_t && tregs > 8) {
    fprintf(f, "], \"error\": \"traffic kernel uses %d registers (> 8)\"}\n", tregs);
    fclose(f);
    return 3;
  }
  unsigned *d_st;
  CK(cudaMalloc(&d_st, 8));
  int overlapped = 0;
  for (int L = 0; L < a.launches; ++L) {
    int started = 0;
    if (use_t) {
      memset(h_started, 0, sms);
      const unsigned dur = (unsigned)(a.dur_us * 1000);
      traffic_s<<<sms, 32 * a.warps, 0, st2>>>(dur, d_started);
      CK(cudaGetLastError());
      const auto t0 = std::chrono::steady_clock::now();
      while (true) {
        started = 0;
        for (int c = 0; c < sms; ++c) started += ((volatile unsigned char *)h_started)[c] != 0;
        if (started == sms) break;
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > a.timeout_s) hang("traffic start");
      }
    }
    pilot_stamp<<<1, 1, 0, st>>>(d_st);
    void *params[] = {(void *)&g};
    CK(cudaEventRecord(e0, st));
    CK(cudaLaunchKernel(fn, grid, block, params, smem, st));
    CK(cudaEventRecord(e1, st));
    pilot_stamp<<<1, 1, 0, st>>>(d_st + 1);
    CK(cudaGetLastError());
    wait_stream(st, "rotary");
    // (2): is the traffic still running now that rotary has finished?
    const cudaError_t q = use_t ? cudaStreamQuery(st2) : cudaSuccess;
    const bool traffic_busy = q == cudaErrorNotReady;
    if (q != cudaErrorNotReady && q != cudaSuccess) CK(q);
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    unsigned ps[2];
    CK(cudaMemcpy(ps, d_st, 8, cudaMemcpyDeviceToHost));
    if (use_t) wait_stream(st2, "traffic");
    // (3): rotary took less than half the traffic duration
    const bool ok = use_t && started == sms && traffic_busy && ms < 0.5 * a.dur_us / 1000.0;
    overlapped += ok;
    fprintf(f, "%s\n  {\"launch\": %d, \"rotary_ms\": %.4f, \"rotary_ns_stamps\": %u, \"traffic_started\": %d, "
               "\"traffic_busy_after_rotary\": %s, \"overlapped\": %s}",
            L ? "," : "", L, ms, ps[1] - ps[0], started, traffic_busy ? "true" : "false",
            use_t ? (ok ? "true" : "false") : "null");
    fflush(f);
  }
  fprintf(f, "],\n \"overlapped\": %d, \"n\": %d}\n", overlapped, a.launches);
  fclose(f);
  return 0;
}

int main(int argc, char **argv) {
  Args a;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i], v = argv[i + 1];
    if (k == "--d") a.d = atoi(v.c_str());
    else if (k == "--traffic") a.traffic = v;
    else if (k == "--warps") a.warps = atoi(v.c_str());
    else if (k == "--slack") a.slack = atoi(v.c_str());
    else if (k == "--dur-us") a.dur_us = atof(v.c_str());
    else if (k == "--launches") a.launches = atoi(v.c_str());
    else if (k == "--timeout-s") a.timeout_s = atof(v.c_str());
    else if (k == "--out") a.out = v;
    else { fprintf(stderr, "unknown option %s\n", k.c_str()); return 1; }
  }
  return a.d == 128 ? run<128>(a) : run<64>(a);
}
