// S3 stress test for the CUTLASS ex77 FMHA `correction_empty` candidate (results/bughunt.md).
//
// A minimal stub of examples/77_blackwell_fmha/77_blackwell_fmha.cu (CUTLASS v4.9.0): one forward
// configuration (fp16 in, fp16 out, fp32 accumulate, head dim 128, 256x128 tile, varlen with the
// residual mask the example uses for --varlen; the individual tile scheduler, or the persistent one
// when built with -DEX77_PERSISTENT=1: one FMHA kernel per binary, to keep cicc/ptxas memory down).
// It reuses the example's Options, FwdRunner (initialize, get_arguments,
// verify) and reference verbatim (ex77_runner_upstream.inc) and adds only a stress loop:
//
//   per launch: fill O and LSE with a sentinel byte, run the kernel, then check every row of every
//   sequence whose KV length is 0. correction_empty must leave those O rows all-zero (clear(tOrO))
//   and those LSE entries -inf. A row of O that is neither zero nor the sentinel is "stale": the TMA
//   store read shared memory that did not yet hold the zeros (the weak outcome). Rows are binned by
//   the epilogue stage they come from: stage 0 (rows 0-127 of a 256-row Q tile; zeroed with NO fence
//   before its producer_commit) and stage 1 (rows 128-255; fenced upstream, an internal control).
//
// Variants (same source, different include path): `none` = upstream; `fenced` = -I overlay_fenced
// first, which adds one fence_view_async_shared() before the stage-0 commit.

#include <iostream>
#include <fstream>
#include <random>
#include <regex>
#include <sstream>
#include <chrono>
#include <algorithm>
#include <cstdint>
#include <map>
#include <cstdio>

#include "cute/tensor.hpp"

#include "cutlass/cutlass.h"
#include "cutlass/kernel_hardware_info.h"

#include "cutlass/util/command_line.h"
#include "cutlass/util/distribution.h"
#include "cutlass/util/reference/device/tensor_fill.h"
#include "reference/fmha_fwd_reference.hpp"
#include "reference/reference_abs_error.hpp"

#include "device/fmha.hpp"
#include "collective/fmha_fusion.hpp"
#include "collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp"   // overlay_fenced/ first in `fenced`
#include "collective/sm100_fmha_fwd_epilogue_tma_warpspecialized.hpp"
#include "kernel/fmha_options.hpp"
#include "kernel/fmha_tile_scheduler.hpp"
#include "kernel/sm100_fmha_fwd_kernel_tma_warpspecialized.hpp"

#if !defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
#error "needs CUDA >= 12.8"
#endif

using namespace cute;
using namespace cutlass::fmha::kernel;
using namespace cutlass::fmha::collective;
using namespace cutlass::fmha;

#include "ex77_runner_upstream.inc"

#ifndef EX77_VARIANT
#define EX77_VARIANT "none"
#endif
#ifndef EX77_PERSISTENT
#define EX77_PERSISTENT 0
#endif

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  std::cerr << "CUDA error " << cudaGetErrorString(e_) << " at " << __LINE__ << ": " #x << std::endl; std::exit(2); } } while (0)

///////////////////////////////////////////////////////////////////////////////////////////////////
// Checker for the empty-KV rows

constexpr int kMaxExamples = 16;

struct Counters {
  unsigned long long stale_rows[2];      // rows with a word that is neither 0 nor the sentinel, by stage
  unsigned long long unwritten_rows[2];  // rows still all-sentinel (the TMA store did not write them)
  unsigned long long mixed_rows[2];      // rows of only zero and sentinel words, both present
  unsigned long long lse_bad_rows;       // LSE != -inf
  unsigned long long hash;               // order-independent 64-bit hash of all of O and LSE
  unsigned int n_examples;
  unsigned int ex_seq[kMaxExamples], ex_head[kMaxExamples], ex_row[kMaxExamples], ex_nz[kMaxExamples];
  unsigned int ex_w[kMaxExamples][4];
};

// grid: x = row blocks, y = empty sequence, z = head. One thread per row of D halves.
__global__ void check_empty_rows(const uint32_t* __restrict__ O, const uint32_t* __restrict__ LSE,
                                 const int* __restrict__ e_start, const int* __restrict__ e_len,
                                 const int* __restrict__ e_seq, int H, int D, int SQ, int check_lse,
                                 uint32_t sentinel_word, uint8_t* tile_bad, int max_tiles, Counters* c) {
  int i = blockIdx.y, h = blockIdx.z;
  int len = e_len[i];
  int words = D / 2;
  for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < len; r += gridDim.x * blockDim.x) {
    long long row = e_start[i] + r;
    const uint4* p = reinterpret_cast<const uint4*>(O + (row * H + h) * words);
    uint32_t w0[4] = {0, 0, 0, 0};
    int nz = 0, sent = 0;
    bool have = false;
    for (int k = 0; k < words / 4; k++) {
      uint4 v = p[k];
      uint32_t a[4] = {v.x, v.y, v.z, v.w};
      bool this_nz = false;
      for (int j = 0; j < 4; j++) {
        nz += a[j] != 0u;
        sent += a[j] == sentinel_word;
        this_nz |= a[j] != 0u;
      }
      if (this_nz && !have) { have = true; w0[0] = v.x; w0[1] = v.y; w0[2] = v.z; w0[3] = v.w; }  // first non-zero 16 B
    }
    int stage = (r % 256) / 128;
    int tile = r / 256;
    if (nz != 0) {
      if (sent == words) atomicAdd(&c->unwritten_rows[stage], 1ull);
      else if (sent == nz) atomicAdd(&c->mixed_rows[stage], 1ull);
      else atomicAdd(&c->stale_rows[stage], 1ull);
      if (tile < max_tiles) tile_bad[((size_t)(i * H + h) * max_tiles + tile) * 2 + stage] = 1;
      unsigned slot = atomicAdd(&c->n_examples, 1u);
      if (slot < kMaxExamples) {
        c->ex_seq[slot] = e_seq[i]; c->ex_head[slot] = h; c->ex_row[slot] = r; c->ex_nz[slot] = nz;
        for (int j = 0; j < 4; j++) c->ex_w[slot][j] = w0[j];
      }
    }
    if (check_lse && LSE[row + (long long)h * SQ] != 0xff800000u) atomicAdd(&c->lse_bad_rows, 1ull);
  }
}

__device__ __forceinline__ unsigned long long splitmix64(unsigned long long x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

// sum over i of splitmix64(i << 32 ^ word): equal outputs give equal hashes, in any thread order
__global__ void hash_words(const uint32_t* __restrict__ w, size_t n, unsigned long long salt, Counters* c) {
  unsigned long long acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    acc += splitmix64(((i + salt) << 32) ^ w[i]);
  for (int o = 16; o > 0; o /= 2) acc += __shfl_down_sync(0xffffffffu, acc, o);
  if ((threadIdx.x & 31) == 0) atomicAdd(&c->hash, acc);
}

///////////////////////////////////////////////////////////////////////////////////////////////////

struct StressOptions {
  long launches = 1000;
  double seconds = 30;      // wall-clock budget for the launch loop; whichever ends first
  bool lse = true;          // pass ptr_LSE (the example does); 0 = nullptr, which skips the LSE store
  bool verify = true;       // the example's verify (reference kernel) after the first and last launch
  int sentinel = 0x55;      // byte written over O and LSE before every launch
  int inject = 0;           // sensitivity control: 1 = after every launch, overwrite one 16-byte chunk of a
                            // random stage-0 row of an empty sequence with 16 bytes of a non-empty row's output
  int warmup = 1;           // launches run and checked first, reported apart and not counted
  std::string json;

  void parse(int argc, char const** args) {
    cutlass::CommandLine cmd(argc, args);
    cmd.get_cmd_line_argument("launches", launches, launches);
    cmd.get_cmd_line_argument("seconds", seconds, seconds);
    int v = lse; cmd.get_cmd_line_argument("lse", v, v); lse = v;
    v = verify; cmd.get_cmd_line_argument("do-verify", v, v); verify = v;
    cmd.get_cmd_line_argument("sentinel", sentinel, sentinel);
    cmd.get_cmd_line_argument("inject", inject, inject);
    cmd.get_cmd_line_argument("warmup", warmup, warmup);
    cmd.get_cmd_line_argument("json", json, json);
  }
};

static std::string join(std::vector<int> const& v) {
  std::ostringstream s;
  for (size_t i = 0; i < v.size(); i++) s << (i ? "," : "") << v[i];
  return s.str();
}

template <class Base>
struct StressRunner : Base {
  using typename Base::Operation;
  using typename Base::ProblemShapeType;

  // The example's verify() compares LSE too; with --lse=0 the kernel writes no LSE, so this mirrors
  // its O half (same reference, same thresholds) and skips LSE.
  bool verify_O_only(ProblemShapeType const& problem_shape, typename Base::DeviceBuffer& buffer) {
    Tensor mQ = make_tensor(make_gmem_ptr(buffer.block_Q.get()), select<0,2,3>(problem_shape), this->stride_Q);
    Tensor mK = make_tensor(make_gmem_ptr(buffer.block_K.get()), select<1,2,3>(problem_shape), this->stride_K);
    Tensor mV = make_tensor(make_gmem_ptr(buffer.block_V.get()), select<1,2,3>(problem_shape), this->stride_V);
    Tensor mO = make_tensor(make_gmem_ptr(buffer.block_ref_O.get()), select<0,2,3>(problem_shape), this->stride_O);
    Tensor mLSE = make_tensor(make_gmem_ptr(buffer.block_ref_LSE.get()), select<0,3>(problem_shape), this->stride_LSE);
    auto [Q, K, D, HB] = problem_shape;
    fmha_reference(cute::make_tuple(Q, K, D, D, HB), mQ, mK, mV, mO, mLSE, ResidualMask{});
    CK(cudaDeviceSynchronize());
    double max_diff = 0, mean_diff = 0;
    reference_abs_diff(buffer.block_O, buffer.block_ref_O, max_diff, mean_diff);
    bool ok = max_diff < 1e-2 && mean_diff < 1e-3;
    if (!ok) std::cerr << "failed O: max diff " << max_diff << " mean " << mean_diff << std::endl;
    return ok;
  }

  int run_stress(Options const& options, StressOptions const& so, cutlass::KernelHardwareInfo const& hw_info,
                 const char* sched_name) {
    ProblemShapeType problem_shape = this->initialize(options);
    auto& buf = *this->buffers[0];
    auto arguments = this->get_arguments(problem_shape, hw_info, 0);
    if (!so.lse) arguments.epilogue.ptr_LSE = nullptr;

    Operation op;
    size_t workspace_size = Operation::get_workspace_size(arguments);
    DeviceAllocation<uint8_t> workspace(workspace_size);
    if (op.can_implement(arguments) != cutlass::Status::kSuccess) { std::cerr << "can_implement failed\n"; return 3; }
    if (op.initialize(arguments, workspace.get()) != cutlass::Status::kSuccess) { std::cerr << "initialize failed\n"; return 3; }

    int B = options.b, H = options.h, D = options.d;
    int SQ = this->cumulative_seqlen_q.back();
    dim3 grid = Operation::get_grid_shape(op.params());

    // empty-KV sequences
    std::vector<int> e_start, e_len, e_seq;
    long empty_ctas = 0, empty_stage0 = 0, empty_stage1 = 0, max_tiles = 1;
    for (int s = 0; s < B; s++) {
      int lq = this->cumulative_seqlen_q[s + 1] - this->cumulative_seqlen_q[s];
      int lk = this->cumulative_seqlen_kv[s + 1] - this->cumulative_seqlen_kv[s];
      if (lk != 0 || lq == 0) continue;
      e_start.push_back(this->cumulative_seqlen_q[s]); e_len.push_back(lq); e_seq.push_back(s);
      int tiles = (lq + 255) / 256;
      max_tiles = std::max<long>(max_tiles, tiles);
      empty_ctas += (long)tiles * H;
      for (int t = 0; t < tiles; t++) {
        empty_stage0 += H;                         // every tile has rows in stage 0
        if (lq - t * 256 > 128) empty_stage1 += H;
      }
    }
    int NE = (int)e_start.size();
    if (NE == 0) { std::cerr << "no sequence has KV length 0\n"; return 3; }
    int max_len = *std::max_element(e_len.begin(), e_len.end());

    DeviceAllocation<int> d_start(NE), d_len(NE), d_seq(NE);
    d_start.copy_from_host(e_start.data(), NE); d_len.copy_from_host(e_len.data(), NE); d_seq.copy_from_host(e_seq.data(), NE);
    size_t tb_size = (size_t)NE * H * max_tiles * 2;
    DeviceAllocation<uint8_t> tile_bad(tb_size);
    DeviceAllocation<Counters> d_counters(1);
    uint32_t sw = 0x01010101u * (uint32_t)(so.sentinel & 0xff);

    size_t o_bytes = buf.block_O.size() * sizeof(typename Base::ElementOut);
    size_t lse_bytes = buf.block_LSE.size() * sizeof(float);

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

    // the sensitivity control's source of realistic stale bytes: row 0 of the first non-empty sequence
    long src_row = -1;
    for (int s = 0; s < B && src_row < 0; s++)
      if (this->cumulative_seqlen_kv[s + 1] > this->cumulative_seqlen_kv[s] &&
          this->cumulative_seqlen_q[s + 1] > this->cumulative_seqlen_q[s]) src_row = this->cumulative_seqlen_q[s];
    if (so.inject && src_row < 0) { std::cerr << "--inject needs a non-empty sequence\n"; return 3; }
    std::mt19937 rng(20261203);
    using ElementOut = typename Base::ElementOut;

    struct Tot {
      long launches = 0, bad_launches = 0;
      unsigned long long stale[2] = {0, 0}, unw[2] = {0, 0}, mixed[2] = {0, 0}, lse = 0, tiles[2] = {0, 0};
    } warm, tot;
    long injected = 0, inject_detected = 0;
    double ms_sum = 0, ms_min = 1e30, ms_max = 0;
    std::vector<std::string> examples;
    std::vector<long> bad_launch_ids;
    std::map<unsigned long long, long> hashes;
    std::vector<uint8_t> h_tb(tb_size);
    int verify_first = -1, verify_last = -1;
    size_t o_words = o_bytes / 4, lse_words = lse_bytes / 4;

    auto t_start = std::chrono::steady_clock::now();
    for (long it = 0; ; it++) {
      bool is_warm = it < so.warmup;
      long main_it = it - so.warmup;
      CK(cudaMemset(buf.block_O.get(), so.sentinel, o_bytes));
      CK(cudaMemset(buf.block_LSE.get(), so.sentinel, lse_bytes));
      CK(cudaMemset(tile_bad.get(), 0, tb_size));
      CK(cudaMemset(d_counters.get(), 0, sizeof(Counters)));
      CK(cudaEventRecord(e0));
      if (op.run() != cutlass::Status::kSuccess) { std::cerr << "run failed: " << cudaGetErrorString(cudaGetLastError()) << "\n"; return 4; }
      CK(cudaGetLastError());
      CK(cudaEventRecord(e1));
      size_t inj_flag = 0;
      if (so.inject) {
        int i = rng() % NE, h = rng() % H;
        int tiles = (e_len[i] + 255) / 256, t = rng() % tiles;
        int r = t * 256 + rng() % std::min(128, e_len[i] - t * 256);
        int chunk = rng() % (D * (int)sizeof(ElementOut) / 16);
        ElementOut* dst = buf.block_O.get() + ((long)(e_start[i] + r) * H + h) * D + chunk * 8;
        ElementOut* src = buf.block_O.get() + ((long)src_row * H + h) * D + chunk * 8;
        CK(cudaMemcpyAsync(dst, src, 16, cudaMemcpyDeviceToDevice));
        inj_flag = ((size_t)(i * H + h) * max_tiles + t) * 2 + 0;
        injected++;
      }
      dim3 cgrid((max_len + 255) / 256, NE, H);
      check_empty_rows<<<cgrid, 256>>>(reinterpret_cast<const uint32_t*>(buf.block_O.get()),
                                        reinterpret_cast<const uint32_t*>(buf.block_LSE.get()),
                                        d_start.get(), d_len.get(), d_seq.get(), H, D, SQ, so.lse ? 1 : 0,
                                        sw, tile_bad.get(), max_tiles, d_counters.get());
      hash_words<<<1024, 256>>>(reinterpret_cast<const uint32_t*>(buf.block_O.get()), o_words, 0, d_counters.get());
      if (so.lse)
        hash_words<<<256, 256>>>(reinterpret_cast<const uint32_t*>(buf.block_LSE.get()), lse_words, 1ull << 40, d_counters.get());
      CK(cudaGetLastError());
      CK(cudaDeviceSynchronize());
      float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
      Counters c;
      CK(cudaMemcpy(&c, d_counters.get(), sizeof(Counters), cudaMemcpyDeviceToHost));
      unsigned long long bad = c.lse_bad_rows;
      for (int s = 0; s < 2; s++) bad += c.stale_rows[s] + c.unwritten_rows[s] + c.mixed_rows[s];
      Tot& T = is_warm ? warm : tot;
      T.launches++;
      for (int s = 0; s < 2; s++) { T.stale[s] += c.stale_rows[s]; T.unw[s] += c.unwritten_rows[s]; T.mixed[s] += c.mixed_rows[s]; }
      T.lse += c.lse_bad_rows;
      if (bad) {
        T.bad_launches++;
        CK(cudaMemcpy(h_tb.data(), tile_bad.get(), tb_size, cudaMemcpyDeviceToHost));
        for (size_t k = 0; k < tb_size; k++) T.tiles[k % 2] += h_tb[k];
        if (so.inject && h_tb[inj_flag]) inject_detected++;
        if (!is_warm && bad_launch_ids.size() < 200) bad_launch_ids.push_back(main_it);
        unsigned n = std::min<unsigned>(c.n_examples, kMaxExamples);
        for (unsigned k = 0; k < n && k < 4 && examples.size() < 64; k++) {
          std::ostringstream s;
          s << "{\"launch\":" << main_it << ",\"seq\":" << c.ex_seq[k] << ",\"head\":" << c.ex_head[k] << ",\"row\":" << c.ex_row[k]
            << ",\"nonzero_words\":" << c.ex_nz[k] << ",\"first_nonzero_16B\":[" << c.ex_w[k][0] << "," << c.ex_w[k][1] << ","
            << c.ex_w[k][2] << "," << c.ex_w[k][3] << "]}";
          examples.push_back(s.str());
        }
      }
      if (is_warm) continue;
      ms_sum += ms; ms_min = std::min<double>(ms_min, ms); ms_max = std::max<double>(ms_max, ms);
      hashes[c.hash]++;
      bool last = main_it + 1 >= so.launches ||
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() > so.seconds;
      if (so.verify && !so.inject && (main_it == 0 || last)) {
        bool ok = so.lse ? this->verify(problem_shape, buf)   // the example's own check, whole batch
                         : verify_O_only(problem_shape, buf);
        (main_it == 0 ? verify_first : verify_last) = ok ? 1 : 0;
      }
      if (last) break;
    }
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    long launches = tot.launches;

    auto tot_json = [](Tot const& t) {
      std::ostringstream o;
      o << "{\"launches\": " << t.launches << ", \"bad_launches\": " << t.bad_launches
        << ", \"stale_rows\": [" << t.stale[0] << ", " << t.stale[1] << "], \"unwritten_rows\": [" << t.unw[0] << ", " << t.unw[1]
        << "], \"mixed_rows\": [" << t.mixed[0] << ", " << t.mixed[1] << "], \"bad_tiles\": [" << t.tiles[0] << ", " << t.tiles[1]
        << "], \"lse_bad_rows\": " << t.lse << "}";
      return o.str();
    };
    std::vector<std::pair<long, unsigned long long>> hv;
    for (auto& [hsh, n] : hashes) hv.push_back({n, hsh});
    std::sort(hv.rbegin(), hv.rend());

    std::ostringstream j;
    j << "{\n \"variant\": \"" EX77_VARIANT "\", \"scheduler\": \"" << sched_name << "\",\n"
      << " \"config\": {\"h\": " << H << ", \"d\": " << D << ", \"b\": " << B << ", \"lse\": " << so.lse
      << ", \"sentinel\": " << so.sentinel << ", \"inject\": " << so.inject << ", \"warmup\": " << so.warmup
      << ", \"varlen_q\": [" << join(options.varlen_q) << "], \"varlen_k\": [" << join(options.varlen_k) << "]},\n"
      << " \"sm_count\": " << hw_info.sm_count << ", \"grid\": [" << grid.x << "," << grid.y << "," << grid.z
      << "], \"smem_bytes\": " << Operation::Kernel::SharedStorageSize << ",\n"
      << " \"empty_seqs\": " << NE << ", \"empty_ctas_per_launch\": " << empty_ctas
      << ", \"empty_stage0_regions_per_launch\": " << empty_stage0 << ", \"empty_stage1_regions_per_launch\": " << empty_stage1 << ",\n"
      << " \"launches\": " << launches << ", \"wall_s\": " << wall << ", \"ms_per_launch\": {\"mean\": " << ms_sum / std::max(1L, launches)
      << ", \"min\": " << ms_min << ", \"max\": " << ms_max << "},\n"
      << " \"main\": " << tot_json(tot) << ",\n"
      << " \"warmup_result\": " << tot_json(warm) << ",\n"
      << " \"inject\": {\"injected\": " << injected << ", \"detected\": " << inject_detected << "},\n"
      << " \"distinct_hashes\": " << hashes.size() << ", \"top_hashes\": [";
    for (size_t k = 0; k < hv.size() && k < 8; k++) {
      char hb[32]; snprintf(hb, sizeof hb, "%016llx", hv[k].second);
      j << (k ? ", " : "") << "[\"" << hb << "\", " << hv[k].first << "]";
    }
    j << "],\n \"verify_first\": " << verify_first << ", \"verify_last\": " << verify_last << ",\n"
      << " \"bad_launch_ids\": [" ;
    for (size_t k = 0; k < bad_launch_ids.size(); k++) j << (k ? "," : "") << bad_launch_ids[k];
    j << "],\n \"examples\": [";
    for (size_t k = 0; k < examples.size(); k++) j << (k ? ",\n  " : "\n  ") << examples[k];
    j << "]\n}\n";
    std::cout << j.str();
    if (!so.json.empty()) {
      std::ofstream f(so.json);
      f << j.str();
    }
    return 0;
  }
};

using TileShape = Shape<_256, _128, _128>;
#if EX77_PERSISTENT
using Runner = FwdRunner<true, TileShape, void, ResidualMask, Option<Tag::kIsPersistent, true_type>>;
static const char* kSched = "persistent";
#else
using Runner = FwdRunner<true, TileShape, void, ResidualMask, Option<Tag::kIsPersistent, false_type>>;
static const char* kSched = "individual";
#endif

int main(int argc, char const** args) {
  cudaDeviceProp props;
  CK(cudaGetDeviceProperties(&props, 0));
  // EX77_ALLOW_ANY_CC=1: local plumbing test of option parsing and setup on a non-Blackwell GPU
  // (the first kernel launch then fails with "no kernel image").
  if (props.major != 10 && !getenv("EX77_ALLOW_ANY_CC")) { std::cerr << "needs compute capability 10.x\n"; return 5; }

  Options options;
  options.parse(argc, args);
  StressOptions so;
  so.parse(argc, args);
  if (!options.varlen || options.varlen_k.empty() || options.d != 128 || options.causal) {
    std::cerr << "usage: ex77_empty --varlen --d=128 --h=H --varlen-q=a:b:.. --varlen-k=a:0:.. [--persistent] "
                 "[--launches=N] [--seconds=S] [--lse=0|1] [--do-verify=0|1] [--sentinel=85] [--json=out/x.json]\n";
    return 1;
  }

  cutlass::KernelHardwareInfo hw_info;
  hw_info.device_id = 0;
  hw_info.sm_count = options.sm_count ? options.sm_count
                                      : cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);

  if (options.persistent != bool(EX77_PERSISTENT)) {
    std::cerr << "this binary has the " << kSched << " tile scheduler only\n";
    return 1;
  }
  StressRunner<Runner> r;
  return r.run_stress(options, so, hw_info, kSched);
}
