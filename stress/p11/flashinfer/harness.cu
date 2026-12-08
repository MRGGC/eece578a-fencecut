// P11 C4 stress harness: repeated calls of FlashInfer's NVFP4 MSA decode through its public host
// entry `msa_decode_nvfp4_specialized` (csrc/msa_decode_nvfp4_specialized.cu, linked in from one of
// three source versions: before = f77a20b, main = 5013c18 (== 84eb132), patched = main + the
// general-family fence diff). Agent C, 2026-12-06. See README.md.
//
//   msa_stress --arm none --json out.json [--dry] [--wall-s 60] [--chunk 1000] [--inject 1]
//              [--maxcap 16] [--golden 8] [--dry-flip-ppm 0]
//              --shape name=g64,batch=64,seq=8192,topk=16,max_blocks=64,family=general,split=1,calls=20000,seed=42
//              [--shape ...]
//
// Per shape: build the inputs (upstream's test construction: seq 8192 per request, a permuted page
// pool sized to the requests, NVFP4 K (unit-RMS randn) and V (randn) with global scales 0.75/0.85,
// V scales (4,4)-swizzled, top-k = sorted random distinct blocks per (kv head, request), bf16
// unit-RMS q, causal, seqlen_q 1, softmax scale 128^-0.5; our own seeded RNG, not torch's), then:
//   * 3 reference calls, each copied back; the reference = the block hashes two of them agree on;
//   * the remaining calls: [output already sentinel-filled] -> entry -> (injected control flip) ->
//     hash kernel: per CTA output block (one (q row, kv head) = 16 heads x 128 bf16 = 4 KiB) a
//     position-keyed 64-bit hash, compared with the reference; per call: whole-output hash,
//     differing-block count and bitmask, sentinel halfwords left; a differing block is copied to a
//     bounded capture area; then the block is refilled with the sentinel for the next call.
// The routing (family, split) the real host code chose is asserted from the recorded launch, and
// the binding's own pinned_path cross-check is used (pinned_path = the expected family).
#define FENCECUT_SHIM_NO_HOOKS
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "tvm_ffi_utils.h"

void msa_decode_nvfp4_specialized(TensorView q, TensorView k_data, TensorView v_data,
                                  TensorView k_scale, TensorView v_scale, TensorView q2k_indices,
                                  TensorView page_table, TensorView seqused_k, TensorView output,
                                  int64_t seqlen_q, int64_t causal, double softmax_scale,
                                  double k_global_scale, double v_global_scale,
                                  int64_t pinned_path);

#ifndef FENCECUT_SOURCE_VERSION
#define FENCECUT_SOURCE_VERSION "unknown"
#endif

namespace {

constexpr int kHeadDim = 128;
constexpr int kPage = 128;
constexpr int kDataDim = 64;
constexpr int kScaleDim = 8;
constexpr int kDataHeadStride = kPage * kDataDim;    // 8192
constexpr int kScaleHeadStride = kPage * kScaleDim;  // 1024
constexpr float kKGlobal = 0.75f;
constexpr float kVGlobal = 0.85f;
constexpr int kHashThreads = 256;
constexpr int kRefCalls = 3;

#define CK(x)                                                                                 \
  do {                                                                                        \
    cudaError_t e_ = (x);                                                                     \
    if (e_ != cudaSuccess) fatal(std::string(#x) + ": " + cudaGetErrorString(e_), __LINE__); \
  } while (0)

std::string g_json_path;
std::string g_fatal;
void flush_json();
[[noreturn]] void fatal(const std::string& m, int line) {
  std::fprintf(stderr, "[msa_stress] FATAL (line %d): %s\n", line, m.c_str());
  g_fatal = m;
  flush_json();
  std::exit(3);
}

// ---------------------------------------------------------------- RNG (host and device)
__host__ __device__ inline uint64_t mix64(uint64_t z) {
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
__host__ __device__ inline uint64_t rng(uint64_t seed, uint64_t stream, uint64_t idx) {
  return mix64(mix64(seed * 0x100000001b3ULL ^ (stream << 56)) ^ mix64(idx));
}
__device__ inline float unit(uint64_t r) {  // (0, 1]
  return (static_cast<float>(r >> 40) + 1.0f) * (1.0f / 16777216.0f);
}
__device__ inline float normal(uint64_t seed, uint64_t stream, uint64_t idx) {
  const float u1 = unit(rng(seed, stream, 2 * idx));
  const float u2 = unit(rng(seed, stream, 2 * idx + 1));
  return sqrtf(-2.0f * logf(u1)) * cospif(2.0f * u2);
}
__device__ inline float bf16_round(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

// ---------------------------------------------------------------- NVFP4 quantization (device)
// The test's _quantize_nvfp4: sf = e4m3((1/gs) * amax16 / 6); q = e2m1-bucket(x * (1/gs) / sf),
// torch.bucketize(|y|, [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]) (right=False: count of bounds < |y|).
__device__ inline uint8_t e4m3_byte(float v) {
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}
__device__ inline float e4m3_value(uint8_t b) {
  __half_raw h = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
  return __half2float(__half(h));
}
__device__ inline uint32_t e2m1_code(float y) {
  const float a = fabsf(y);
  uint32_t m = (a > 0.25f) + (a > 0.75f) + (a > 1.25f) + (a > 1.75f) + (a > 2.5f) + (a > 3.5f) +
               (a > 5.0f);
  return m | ((y < 0.0f ? 1u : 0u) << 3);
}

// One thread per (page, kv head, token, K|V): 128 values -> 64 packed bytes + 8 scale bytes.
__global__ void k_gen_kv(uint8_t* pool, int num_pages, int nkv, int64_t page_bytes,
                         int64_t k_scale_off, int64_t v_data_off, int64_t v_scale_off,
                         uint64_t seed) {
  const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t rows = static_cast<int64_t>(num_pages) * nkv * kPage;
  if (t >= 2 * rows) return;
  const int isv = t >= rows;
  const int64_t row = isv ? t - rows : t;  // (page * nkv + head) * 128 + token
  const int token = static_cast<int>(row % kPage);
  const int64_t ph = row / kPage;
  const int head = static_cast<int>(ph % nkv);
  const int64_t page = ph / nkv;
  const uint64_t stream = isv ? 2 : 1;
  const uint64_t base_idx = static_cast<uint64_t>(row) * kHeadDim;
  float rms = 1.0f;
  if (!isv) {  // keys = _unit_rms(randn) in fp32, then .to(bf16)
    float ss = 0.0f;
    for (int d = 0; d < kHeadDim; ++d) {
      const float x = normal(seed, stream, base_idx + d);
      ss += x * x;
    }
    rms = rsqrtf(ss / kHeadDim + 1e-6f);
  }
  const float gs = isv ? kVGlobal : kKGlobal;
  const float sf_scale = 1.0f / gs;
  uint8_t* pg = pool + page * page_bytes;
  uint8_t* data = pg + (isv ? v_data_off : 0) + head * kDataHeadStride + token * kDataDim;
  for (int s = 0; s < kScaleDim; ++s) {
    float x[16];
    float amax = 0.0f;
    for (int e = 0; e < 16; ++e) {
      x[e] = bf16_round(normal(seed, stream, base_idx + s * 16 + e) * rms);
      amax = fmaxf(amax, fabsf(x[e]));
    }
    const uint8_t sfb = e4m3_byte(sf_scale * amax / 6.0f);
    const float sf = e4m3_value(sfb);
    const float out_scale = sf > 0.0f ? sf_scale / fmaxf(sf, 1e-30f) : 0.0f;
    for (int e = 0; e < 16; e += 2) {
      const uint32_t lo = e2m1_code(x[e] * out_scale);
      const uint32_t hi = e2m1_code(x[e + 1] * out_scale);
      data[s * 8 + e / 2] = static_cast<uint8_t>((lo & 0xF) | ((hi & 0xF) << 4));
    }
    if (!isv) {
      pg[k_scale_off + head * kScaleHeadStride + token * kScaleDim + s] = sfb;
    } else {  // logical (t, s) lives at ((t/4)*4 + s/2, (s%2)*4 + t%4)
      const int r = (token / 4) * 4 + s / 2;
      const int c = (s % 2) * 4 + token % 4;
      pg[v_scale_off + head * kScaleHeadStride + r * kScaleDim + c] = sfb;
    }
  }
}

// q = _unit_rms(randn).to(bf16), one thread per (q row, q head).
__global__ void k_gen_q(__nv_bfloat16* q, int64_t rows, uint64_t seed) {
  const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  float ss = 0.0f;
  for (int d = 0; d < kHeadDim; ++d) {
    const float x = normal(seed, 3, r * kHeadDim + d);
    ss += x * x;
  }
  const float rms = rsqrtf(ss / kHeadDim + 1e-6f);
  for (int d = 0; d < kHeadDim; ++d)
    q[r * kHeadDim + d] = __float2bfloat16_rn(normal(seed, 3, r * kHeadDim + d) * rms);
}

// Order-free 64-bit digest of a buffer (input fingerprints).
__global__ void k_digest(const uint32_t* w, int64_t n, unsigned long long* out) {
  unsigned long long s = 0;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    s += mix64((static_cast<uint64_t>(i) << 32) ^ w[i] ^ (static_cast<uint64_t>(i) >> 32 << 61));
  atomicAdd(out, s);
}

// ---------------------------------------------------------------- the oracle kernels
struct Rec {
  unsigned long long hash;
  unsigned ndiff;     // CTA output blocks whose hash differs from the reference
  unsigned sentinel;  // bf16 halfwords still equal to the sentinel 0xFFFF
};
struct CapMeta {
  unsigned call;
  unsigned block;
};

__device__ inline unsigned long long block_mix(unsigned long long bh, unsigned b) {
  return mix64(bh ^ (static_cast<uint64_t>(b) * 0xd6e8feb86659fd93ULL));
}

// One CTA per output block. ref_bh == nullptr: reference call (no comparison); bh_out != nullptr:
// store the block hashes. refill: overwrite the block with the sentinel after hashing.
__global__ void __launch_bounds__(kHashThreads) k_hash(uint32_t* out, int words,
                                                       const unsigned long long* ref_bh,
                                                       unsigned long long* bh_out, Rec* rec,
                                                       uint32_t* mask, unsigned call, unsigned* ncap,
                                                       unsigned maxcap, CapMeta* capmeta,
                                                       uint32_t* capdata, int refill) {
  const unsigned b = blockIdx.x;
  uint32_t* blk = out + static_cast<size_t>(b) * words;
  unsigned long long s = 0;
  unsigned sent = 0;
  for (int w = threadIdx.x; w < words; w += kHashThreads) {
    const uint32_t v = blk[w];
    s += mix64((static_cast<uint64_t>(w) << 32) | v);
    sent += ((v & 0xFFFFu) == 0xFFFFu) + ((v >> 16) == 0xFFFFu);
  }
  for (int o = 16; o > 0; o >>= 1) {
    s += __shfl_xor_sync(0xffffffffu, s, o);
    sent += __shfl_xor_sync(0xffffffffu, sent, o);
  }
  __shared__ unsigned long long ws[kHashThreads / 32];
  __shared__ unsigned wsent[kHashThreads / 32];
  __shared__ int slot;
  const int warp = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) {
    ws[warp] = s;
    wsent[warp] = sent;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned long long bh = 0;
    unsigned st = 0;
    for (int i = 0; i < kHashThreads / 32; ++i) {
      bh += ws[i];
      st += wsent[i];
    }
    if (bh_out) bh_out[b] = bh;
    atomicAdd(&rec->hash, block_mix(bh, b));
    if (st) atomicAdd(&rec->sentinel, st);
    int sl = -1;
    if (ref_bh && ref_bh[b] != bh) {
      atomicAdd(&rec->ndiff, 1u);
      atomicOr(&mask[b >> 5], 1u << (b & 31));
      const unsigned k = atomicAdd(ncap, 1u);
      if (k < maxcap) {
        capmeta[k].call = call;
        capmeta[k].block = b;
        sl = static_cast<int>(k);
      }
    }
    slot = sl;
  }
  __syncthreads();
  if (slot >= 0)
    for (int w = threadIdx.x; w < words; w += kHashThreads)
      capdata[static_cast<size_t>(slot) * words + w] = blk[w];
  if (refill) {
    __syncthreads();
    for (int w = threadIdx.x; w < words; w += kHashThreads) blk[w] = 0xFFFFFFFFu;
  }
}

// Injected control: flip one bit of one word of one output block.
__global__ void k_flip(uint32_t* out, size_t word, uint32_t bit) { out[word] ^= bit; }

// Dry run only (the laptop GPU cannot load the sm_100a kernels): stand-in for the kernel's output.
__global__ void k_fake(uint32_t* out, const uint32_t* src, size_t n, long long flip_word) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x)
    out[i] = src[i] ^ (static_cast<long long>(i) == flip_word ? 0x00010000u : 0u);
}

// ---------------------------------------------------------------- host helpers
double now_s() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}
std::string hex64(uint64_t v) {
  char b[24];
  std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(v));
  return b;
}
std::string jstr(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\', o += c;
    else if (static_cast<unsigned char>(c) < 0x20) {
      char b[8];
      std::snprintf(b, sizeof b, "\\u%04x", c);
      o += b;
    } else o += c;
  }
  return o + "\"";
}
uint64_t fnv1a(const void* p, size_t n) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  uint64_t h = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ULL;
  return h;
}
float e2m1_host(uint8_t code) {
  static const float lut[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return lut[code & 0xF];
}
float e4m3_host(uint8_t b) {  // OCP e4m3fn
  const int s = b >> 7, e = (b >> 3) & 0xF, m = b & 7;
  float v;
  if (e == 15 && m == 7) v = NAN;
  else if (e == 0) v = std::ldexp(static_cast<float>(m), -9);
  else v = std::ldexp(1.0f + m / 8.0f, e - 7);
  return s ? -v : v;
}
float bf16_host(uint16_t h) {
  uint32_t u = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
uint16_t bf16_from_float_host(float f) {  // round to nearest even (finite inputs)
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

// ---------------------------------------------------------------- shape and results
struct Shape {
  std::string name;
  int batch = 64, seq = 8192, topk = 16, max_blocks = 128, qo_heads = 64, kv_heads = 4;
  std::string family = "pinned";
  int split = 1;
  long long calls = 100;
  uint64_t seed = 42;   // inputs
  uint64_t cseed = 0;   // control positions and dry flips (0: = seed)
};

struct Result {
  Shape sh;
  std::string status = "pending";
  std::string error;
  int num_pages = 0, nblocks = 0, mask_words = 0;
  long long calls_done = 0;
  // routing
  int launch_nargs = 0, launch_cluster = 0;
  unsigned grid_x = 0, grid_y = 0, block_x = 0;
  size_t launch_smem = 0;
  std::string kernel_name, launch_family;
  bool routing_ok = false;
  // inputs
  uint64_t pool_digest = 0, q_digest = 0, host_inputs_fnv = 0;
  int selected_valid_min = 0, selected_valid_max = 0;
  // reference
  uint64_t ref_hash = 0, ref_out_fnv = 0;
  std::vector<uint64_t> cand_hash;
  int ref_index = -1;
  bool ref_agreed = false;
  long long ref_sentinel_hw = 0, ref_nonfinite = 0, ref_zero = 0;
  // golden
  std::vector<int> golden_blocks;
  double golden_cos = 0, golden_rel = 0, golden_cos_min_block = 1, golden_rel_max_block = 0;
  bool golden_pass = false;
  // per call
  std::map<uint64_t, long long> hist;
  long long diff_calls = 0, sentinel_calls = 0;
  std::vector<std::string> first_diffs;  // JSON objects
  std::map<int, long long> diff_block_counts;
  // controls
  long long ctrl_injected = 0, ctrl_caught = 0, ctrl_exact = 0;
  std::vector<std::string> ctrl_detail;
  // captures
  std::vector<std::string> captures;
  long long cap_requested = 0;
  // timing
  double t_setup = 0, t_loop = 0;
  std::vector<float> kernel_ms;
};

std::vector<Result> g_results;
std::string g_arm, g_device_json = "{}";
bool g_dry = false;
double g_t0 = 0;

std::string result_json(const Result& r) {
  std::ostringstream o;
  const Shape& s = r.sh;
  o << "{\"shape\": {\"name\": " << jstr(s.name) << ", \"batch\": " << s.batch << ", \"seq\": " << s.seq
    << ", \"topk\": " << s.topk << ", \"max_blocks\": " << s.max_blocks << ", \"qo_heads\": " << s.qo_heads
    << ", \"kv_heads\": " << s.kv_heads << ", \"family\": " << jstr(s.family) << ", \"split\": " << s.split
    << ", \"calls\": " << s.calls << ", \"seed\": " << s.seed << ", \"cseed\": " << s.cseed << ", \"num_pages\": " << r.num_pages
    << ", \"cta_blocks\": " << r.nblocks << "}";
  o << ", \"status\": " << jstr(r.status) << ", \"error\": " << jstr(r.error)
    << ", \"calls_done\": " << r.calls_done;
  o << ", \"routing\": {\"ok\": " << (r.routing_ok ? "true" : "false") << ", \"family\": "
    << jstr(r.launch_family) << ", \"nargs\": " << r.launch_nargs << ", \"cluster_x\": " << r.launch_cluster
    << ", \"grid\": [" << r.grid_x << ", " << r.grid_y << "], \"block\": " << r.block_x
    << ", \"smem\": " << r.launch_smem << ", \"kernel\": " << jstr(r.kernel_name) << "}";
  o << ", \"inputs\": {\"pool_digest\": " << jstr(hex64(r.pool_digest)) << ", \"q_digest\": "
    << jstr(hex64(r.q_digest)) << ", \"index_fnv\": " << jstr(hex64(r.host_inputs_fnv))
    << ", \"valid_pages_per_cta_min\": " << r.selected_valid_min
    << ", \"valid_pages_per_cta_max\": " << r.selected_valid_max << "}";
  o << ", \"reference\": {\"hash\": " << jstr(hex64(r.ref_hash)) << ", \"out_fnv\": "
    << jstr(hex64(r.ref_out_fnv)) << ", \"index\": " << r.ref_index << ", \"two_agree\": "
    << (r.ref_agreed ? "true" : "false") << ", \"candidates\": [";
  for (size_t i = 0; i < r.cand_hash.size(); ++i) o << (i ? ", " : "") << jstr(hex64(r.cand_hash[i]));
  o << "], \"sentinel_halfwords\": " << r.ref_sentinel_hw << ", \"nonfinite\": " << r.ref_nonfinite
    << ", \"zero_halfwords\": " << r.ref_zero << "}";
  o << ", \"golden\": {\"pass\": " << (r.golden_pass ? "true" : "false") << ", \"blocks\": [";
  for (size_t i = 0; i < r.golden_blocks.size(); ++i) o << (i ? ", " : "") << r.golden_blocks[i];
  o << "], \"cosine\": " << r.golden_cos << ", \"rel_fro\": " << r.golden_rel
    << ", \"cosine_min_block\": " << r.golden_cos_min_block << ", \"rel_fro_max_block\": "
    << r.golden_rel_max_block << ", \"rule\": \"cosine >= 0.99 and rel_fro <= 0.06 over the sampled blocks (upstream _assert_peer)\"}";
  // histogram, most frequent first
  std::vector<std::pair<long long, uint64_t>> h;
  for (auto& kv : r.hist) h.push_back({kv.second, kv.first});
  std::sort(h.rbegin(), h.rend());
  o << ", \"hashes\": {";
  for (size_t i = 0; i < h.size() && i < 64; ++i)
    o << (i ? ", " : "") << jstr(hex64(h[i].second)) << ": " << h[i].first;
  o << "}, \"distinct_hashes\": " << h.size();
  o << ", \"modal_hash\": " << jstr(h.empty() ? "" : hex64(h[0].second))
    << ", \"modal_is_reference\": " << ((!h.empty() && h[0].second == r.ref_hash) ? "true" : "false");
  long long nonmodal = 0;
  for (size_t i = 1; i < h.size(); ++i) nonmodal += h[i].first;
  o << ", \"nonmodal_calls\": " << nonmodal << ", \"diff_calls_vs_reference\": " << r.diff_calls
    << ", \"sentinel_calls\": " << r.sentinel_calls << ", \"diff_blocks\": {";
  {
    bool first = true;
    for (auto& kv : r.diff_block_counts) {
      o << (first ? "" : ", ") << "\"" << kv.first << "\": " << kv.second;
      first = false;
    }
  }
  o << "}, \"first_diffs\": [";
  for (size_t i = 0; i < r.first_diffs.size(); ++i) o << (i ? ", " : "") << r.first_diffs[i];
  o << "], \"control\": {\"injected\": " << r.ctrl_injected << ", \"caught\": " << r.ctrl_caught
    << ", \"exact\": " << r.ctrl_exact << ", \"detail\": [";
  for (size_t i = 0; i < r.ctrl_detail.size(); ++i) o << (i ? ", " : "") << r.ctrl_detail[i];
  o << "]}, \"captured_blocks\": " << r.captures.size() << ", \"capture_requests\": " << r.cap_requested
    << ", \"captures\": [";
  for (size_t i = 0; i < r.captures.size(); ++i) o << (i ? ", " : "") << r.captures[i];
  o << "]";
  // timing
  std::vector<float> k = r.kernel_ms;
  std::sort(k.begin(), k.end());
  const double med = k.empty() ? 0 : k[k.size() / 2];
  double mean = 0;
  for (float x : k) mean += x;
  if (!k.empty()) mean /= k.size();
  const long long loop_calls = r.calls_done > kRefCalls ? r.calls_done - kRefCalls : 0;
  o << ", \"timing\": {\"setup_s\": " << r.t_setup << ", \"loop_s\": " << r.t_loop
    << ", \"us_per_call\": " << (loop_calls ? 1e6 * r.t_loop / loop_calls : 0)
    << ", \"entry_event_us\": {\"n\": " << k.size() << ", \"median\": " << med * 1000
    << ", \"mean\": " << mean * 1000 << ", \"min\": " << (k.empty() ? 0 : k.front() * 1000)
    << ", \"max\": " << (k.empty() ? 0 : k.back() * 1000) << "}}";
  o << "}";
  return o.str();
}

void flush_json() {
  if (g_json_path.empty()) return;
  std::ostringstream o;
  o << "{\"tool\": \"msa_stress\", \"source_version\": " << jstr(FENCECUT_SOURCE_VERSION)
    << ", \"arm\": " << jstr(g_arm) << ", \"dry\": " << (g_dry ? "true" : "false")
    << ", \"device\": " << g_device_json << ", \"elapsed_s\": " << (now_s() - g_t0)
    << ", \"fatal\": " << jstr(g_fatal) << ", \"shapes\": [";
  for (size_t i = 0; i < g_results.size(); ++i) o << (i ? ", " : "") << result_json(g_results[i]);
  o << "]}\n";
  const std::string tmp = g_json_path + ".tmp";
  FILE* f = std::fopen(tmp.c_str(), "w");
  if (!f) return;
  const std::string s = o.str();
  std::fwrite(s.data(), 1, s.size(), f);
  std::fclose(f);
  std::rename(tmp.c_str(), g_json_path.c_str());
}

// ---------------------------------------------------------------- host reference (golden)
struct Inputs {
  int B, H, K, topk, max_blocks, num_pages, seq;
  int64_t page_bytes, k_scale_off, v_data_off, v_scale_off;
  std::vector<int> page_table, q2k, seqused;
  std::vector<uint16_t> q_host;
  uint8_t* pool = nullptr;
};

// fp32 reference of one CTA output block (q row qi, kv head hkv): upstream's reference() semantics.
std::vector<float> reference_block(const Inputs& in, int qi, int hkv, int* valid_pages) {
  const int group = in.H / in.K;
  const int request = qi;  // seqlen_q == 1
  const int seq = in.seqused[request];
  std::vector<float> keys, vals;
  std::vector<int> cols;
  std::vector<uint8_t> page(in.page_bytes);
  int nvalid = 0;
  for (int i = 0; i < in.topk; ++i) {
    const int blk = in.q2k[(static_cast<size_t>(hkv) * in.B + qi) * in.topk + i];
    if (blk < 0 || blk >= in.max_blocks) continue;
    const int pg = in.page_table[static_cast<size_t>(request) * in.max_blocks + blk];
    if (pg < 0 || static_cast<int64_t>(blk) * kPage >= seq) continue;
    ++nvalid;
    CK(cudaMemcpy(page.data(), in.pool + static_cast<int64_t>(pg) * in.page_bytes, in.page_bytes,
                  cudaMemcpyDeviceToHost));
    for (int t = 0; t < kPage; ++t) {
      const int col = blk * kPage + t;
      if (col >= seq) continue;
      cols.push_back(col);
      for (int d = 0; d < kHeadDim; ++d) {
        const int s = d / 16;
        const uint8_t kb = page[hkv * kDataHeadStride + t * kDataDim + d / 2];
        const uint8_t vb = page[in.v_data_off + hkv * kDataHeadStride + t * kDataDim + d / 2];
        const uint8_t kc = (d & 1) ? (kb >> 4) : (kb & 0xF);
        const uint8_t vc = (d & 1) ? (vb >> 4) : (vb & 0xF);
        const float ksf = e4m3_host(page[in.k_scale_off + hkv * kScaleHeadStride + t * kScaleDim + s]);
        const int r = (t / 4) * 4 + s / 2, c = (s % 2) * 4 + t % 4;
        const float vsf = e4m3_host(page[in.v_scale_off + hkv * kScaleHeadStride + r * kScaleDim + c]);
        keys.push_back(e2m1_host(kc) * ksf * kKGlobal);
        vals.push_back(e2m1_host(vc) * vsf * kVGlobal);
      }
    }
  }
  if (valid_pages) *valid_pages = nvalid;
  const size_t n = cols.size();
  std::vector<float> out(static_cast<size_t>(group) * kHeadDim, 0.0f);
  const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
  for (int g = 0; g < group; ++g) {
    const int h = hkv * group + g;
    const uint16_t* qr = &in.q_host[(static_cast<size_t>(qi) * in.H + h) * kHeadDim];
    float qf[kHeadDim];
    for (int d = 0; d < kHeadDim; ++d) qf[d] = bf16_host(qr[d]);
    std::vector<double> sc(n);
    double mx = -1e300;
    for (size_t j = 0; j < n; ++j) {
      double acc = 0;
      for (int d = 0; d < kHeadDim; ++d) acc += static_cast<double>(qf[d]) * keys[j * kHeadDim + d];
      sc[j] = acc * scale;
      mx = std::max(mx, sc[j]);
    }
    double den = 0;
    for (size_t j = 0; j < n; ++j) den += (sc[j] = std::exp(sc[j] - mx));
    for (int d = 0; d < kHeadDim; ++d) {
      double acc = 0;
      for (size_t j = 0; j < n; ++j) acc += sc[j] * vals[j * kHeadDim + d];
      out[static_cast<size_t>(g) * kHeadDim + d] = n ? static_cast<float>(acc / den) : 0.0f;
    }
  }
  return out;
}

// ---------------------------------------------------------------- one shape
struct Opts {
  double wall_s = 60;
  long long chunk = 1000;
  int inject = 1;
  unsigned maxcap = 16;
  int golden = 8;
  long long dry_flip_ppm = 0;
  int sample_every = 64;
};

void run_shape(Result& R, const Opts& opt, cudaStream_t st) {
  const Shape& s = R.sh;
  const double t_start = now_s();
  Inputs in;
  in.B = s.batch;
  in.H = s.qo_heads;
  in.K = s.kv_heads;
  in.topk = s.topk;
  in.max_blocks = s.max_blocks;
  in.seq = s.seq;
  const int blocks_per_req = (s.seq + kPage - 1) / kPage;
  in.num_pages = std::max(1, s.batch * blocks_per_req);  // upstream _page_count
  R.num_pages = in.num_pages;
  in.k_scale_off = static_cast<int64_t>(in.K) * kDataHeadStride;
  in.v_data_off = in.k_scale_off + static_cast<int64_t>(in.K) * kScaleHeadStride;
  in.v_scale_off = in.v_data_off + in.k_scale_off;
  in.page_bytes = in.v_scale_off + static_cast<int64_t>(in.K) * kScaleHeadStride;
  const int group = in.H / in.K;
  R.nblocks = s.batch * in.K;  // one CTA output block per (q row, kv head)
  R.mask_words = (R.nblocks + 31) / 32;
  const int words = group * kHeadDim * 2 / 4;  // bf16 -> u32 words per block
  const size_t out_elems = static_cast<size_t>(s.batch) * in.H * kHeadDim;
  const size_t out_words = out_elems / 2;

  // -- host-side index tensors (upstream _build_inputs; our RNG)
  in.seqused.assign(s.batch, s.seq);
  in.page_table.assign(static_cast<size_t>(s.batch) * s.max_blocks, -1);
  {
    std::vector<int> perm(in.num_pages);
    for (int i = 0; i < in.num_pages; ++i) perm[i] = i;
    for (int i = in.num_pages - 1; i > 0; --i) {
      const int j = static_cast<int>(rng(s.seed, 4, i) % static_cast<uint64_t>(i + 1));
      std::swap(perm[i], perm[j]);
    }
    int cursor = 0;
    for (int r = 0; r < s.batch; ++r)
      for (int b = 0; b < blocks_per_req; ++b, ++cursor)
        if (b < s.max_blocks) in.page_table[static_cast<size_t>(r) * s.max_blocks + b] = perm[cursor];
  }
  in.q2k.assign(static_cast<size_t>(in.K) * s.batch * s.topk, -1);
  {
    const int bound = blocks_per_req;
    const int keep = std::min(s.topk, bound);
    std::vector<int> p(bound);
    uint64_t ctr = 0;
    for (int r = 0; r < s.batch; ++r)
      for (int h = 0; h < in.K; ++h) {
        for (int i = 0; i < bound; ++i) p[i] = i;
        for (int i = 0; i < keep; ++i) {  // partial Fisher-Yates = randperm(bound)[:keep]
          const int j = i + static_cast<int>(rng(s.seed, 5, ctr++) % static_cast<uint64_t>(bound - i));
          std::swap(p[i], p[j]);
        }
        std::vector<int> sel(p.begin(), p.begin() + keep);
        std::sort(sel.begin(), sel.end());
        for (int i = 0; i < keep; ++i) in.q2k[(static_cast<size_t>(h) * s.batch + r) * s.topk + i] = sel[i];
      }
  }
  R.host_inputs_fnv = fnv1a(in.page_table.data(), in.page_table.size() * 4) ^
                      mix64(fnv1a(in.q2k.data(), in.q2k.size() * 4));

  // -- device tensors
  uint8_t* pool = nullptr;
  __nv_bfloat16 *q = nullptr, *out = nullptr;
  int *d_q2k = nullptr, *d_pt = nullptr, *d_seq = nullptr;
  const size_t pool_bytes = static_cast<size_t>(in.num_pages) * in.page_bytes;
  CK(cudaMalloc(&pool, pool_bytes));
  CK(cudaMemsetAsync(pool, 0, pool_bytes, st));
  in.pool = pool;
  CK(cudaMalloc(&q, out_elems * 2));
  CK(cudaMalloc(&out, out_elems * 2));
  CK(cudaMalloc(&d_q2k, in.q2k.size() * 4));
  CK(cudaMalloc(&d_pt, in.page_table.size() * 4));
  CK(cudaMalloc(&d_seq, in.seqused.size() * 4));
  CK(cudaMemcpyAsync(d_q2k, in.q2k.data(), in.q2k.size() * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_pt, in.page_table.data(), in.page_table.size() * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_seq, in.seqused.data(), in.seqused.size() * 4, cudaMemcpyHostToDevice, st));
  {
    const int64_t rows = 2LL * in.num_pages * in.K * kPage;
    k_gen_kv<<<static_cast<unsigned>((rows + 255) / 256), 256, 0, st>>>(
        pool, in.num_pages, in.K, in.page_bytes, in.k_scale_off, in.v_data_off, in.v_scale_off, s.seed);
    const int64_t qrows = static_cast<int64_t>(s.batch) * in.H;
    k_gen_q<<<static_cast<unsigned>((qrows + 127) / 128), 128, 0, st>>>(q, qrows, s.seed);
    CK(cudaGetLastError());
  }
  {
    unsigned long long* dg = nullptr;
    CK(cudaMalloc(&dg, 16));
    CK(cudaMemsetAsync(dg, 0, 16, st));
    k_digest<<<256, 256, 0, st>>>(reinterpret_cast<const uint32_t*>(pool), pool_bytes / 4, dg);
    k_digest<<<64, 256, 0, st>>>(reinterpret_cast<const uint32_t*>(q), out_words, dg + 1);
    unsigned long long h[2];
    CK(cudaMemcpyAsync(h, dg, 16, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    R.pool_digest = h[0];
    R.q_digest = h[1];
    CK(cudaFree(dg));
  }
  in.q_host.resize(out_elems);
  CK(cudaMemcpy(in.q_host.data(), q, out_elems * 2, cudaMemcpyDeviceToHost));

  // -- TensorViews (the views the test hands the route: four strided views of one pool)
  auto view = [](void* p, std::initializer_list<int64_t> shape, std::initializer_list<int64_t> strides,
                 DLDataType dt) {
    TensorView t;
    t.data = p;
    t.nd = static_cast<int>(shape.size());
    int i = 0;
    for (int64_t x : shape) t.shape[i++] = x;
    i = 0;
    for (int64_t x : strides) t.strides[i++] = x;
    t.dt = dt;
    t.dev = DLDevice{kDLCUDA, 0};
    return t;
  };
  const int64_t P = in.num_pages, K = in.K, pb = in.page_bytes;
  TensorView tq = view(q, {s.batch, in.H, kHeadDim}, {int64_t(in.H) * kHeadDim, kHeadDim, 1}, dl_bfloat16);
  TensorView tout = view(out, {s.batch, in.H, kHeadDim}, {int64_t(in.H) * kHeadDim, kHeadDim, 1}, dl_bfloat16);
  TensorView tkd = view(pool, {P, K, kPage, kDataDim}, {pb, kDataHeadStride, kDataDim, 1}, dl_uint8);
  TensorView tks = view(pool + in.k_scale_off, {P, K, kPage, kScaleDim}, {pb, kScaleHeadStride, kScaleDim, 1}, dl_uint8);
  TensorView tvd = view(pool + in.v_data_off, {P, K, kPage, kDataDim}, {pb, kDataHeadStride, kDataDim, 1}, dl_uint8);
  TensorView tvs = view(pool + in.v_scale_off, {P, K, kPage, kScaleDim}, {pb, kScaleHeadStride, kScaleDim, 1}, dl_uint8);
  TensorView tsel = view(d_q2k, {K, s.batch, s.topk}, {int64_t(s.batch) * s.topk, s.topk, 1}, dl_int32);
  TensorView tpt = view(d_pt, {s.batch, s.max_blocks}, {s.max_blocks, 1}, dl_int32);
  TensorView tseq = view(d_seq, {s.batch}, {1}, dl_int32);
  const int64_t pinned_path = s.family == "pinned" ? 1 : 0;  // the binding cross-checks this
  auto call_entry = [&]() {
    msa_decode_nvfp4_specialized(tq, tkd, tvd, tks, tvs, tsel, tpt, tseq, tout, /*seqlen_q=*/1,
                                 /*causal=*/1, 1.0 / std::sqrt(128.0), kKGlobal, kVGlobal, pinned_path);
  };

  // -- oracle buffers
  Rec* d_rec = nullptr;
  uint32_t* d_mask = nullptr;
  unsigned long long *d_ref = nullptr, *d_cand = nullptr;
  unsigned* d_ncap = nullptr;
  CapMeta* d_capmeta = nullptr;
  uint32_t* d_capdata = nullptr;
  const long long chunk = std::max(1LL, opt.chunk);
  CK(cudaMalloc(&d_rec, chunk * sizeof(Rec)));
  CK(cudaMalloc(&d_mask, chunk * R.mask_words * 4));
  CK(cudaMalloc(&d_ref, R.nblocks * 8));
  CK(cudaMalloc(&d_cand, kRefCalls * R.nblocks * 8));
  CK(cudaMalloc(&d_ncap, 4));
  CK(cudaMemset(d_ncap, 0, 4));
  CK(cudaMalloc(&d_capmeta, std::max(1u, opt.maxcap) * sizeof(CapMeta)));
  CK(cudaMalloc(&d_capdata, std::max(1u, opt.maxcap) * static_cast<size_t>(words) * 4));
  uint32_t* out_w = reinterpret_cast<uint32_t*>(out);

  // dry: the stand-in output (host reference on the golden blocks, a seeded pattern elsewhere)
  uint32_t* d_fake = nullptr;
  std::vector<int> gblocks;
  {
    const int G = std::min(opt.golden, R.nblocks);
    for (int i = 0; i < G; ++i) {
      int b = i == 0 ? 0 : (i == 1 ? R.nblocks - 1 : static_cast<int>(rng(s.seed, 6, i) % R.nblocks));
      if (std::find(gblocks.begin(), gblocks.end(), b) == gblocks.end()) gblocks.push_back(b);
    }
  }
  std::map<int, std::vector<float>> gref;
  {
    int vmin = 1 << 30, vmax = 0;
    for (int b : gblocks) {
      int nv = 0;
      gref[b] = reference_block(in, b / in.K, b % in.K, &nv);
      vmin = std::min(vmin, nv);
      vmax = std::max(vmax, nv);
    }
    R.selected_valid_min = gblocks.empty() ? 0 : vmin;
    R.selected_valid_max = vmax;
  }
  if (g_dry) {
    std::vector<uint16_t> fake(out_elems);
    for (size_t i = 0; i < out_elems; ++i)
      fake[i] = bf16_from_float_host(0.001f * static_cast<float>(static_cast<int>(rng(s.seed, 7, i) % 2001) - 1000));
    for (auto& kv : gref) {
      const size_t off = static_cast<size_t>(kv.first) * group * kHeadDim;
      for (size_t j = 0; j < kv.second.size(); ++j) fake[off + j] = bf16_from_float_host(kv.second[j]);
    }
    CK(cudaMalloc(&d_fake, out_elems * 2));
    CK(cudaMemcpy(d_fake, fake.data(), out_elems * 2, cudaMemcpyHostToDevice));
  }
  auto issue_call = [&](long long i) {
    call_entry();
    if (g_dry) {
      long long flip = -1;
      if (opt.dry_flip_ppm > 0 &&
          static_cast<long long>(rng(s.cseed, 8, i) % 1000000ULL) < opt.dry_flip_ppm)
        flip = static_cast<long long>(rng(s.cseed, 9, i) % out_words);
      k_fake<<<256, 256, 0, st>>>(out_w, d_fake, out_words, flip);
    }
  };

  // -- routing: the first call through the real host code; assert what it launched
  CK(cudaMemsetAsync(out, 0xFF, out_elems * 2, st));
  const long long launches_before = fencecut_shim::g_launches;
  issue_call(0);
  {
    const auto& L = fencecut_shim::g_last_launch;
    if (fencecut_shim::g_launches != launches_before + 1) fatal("the entry did not launch exactly one kernel", __LINE__);
    R.launch_nargs = L.nargs;
    R.launch_cluster = static_cast<int>(L.cluster_x);
    R.grid_x = L.grid.x;
    R.grid_y = L.grid.y;
    R.block_x = L.block.x;
    R.launch_smem = L.smem;
    R.launch_family = L.nargs == 20 ? "pinned" : (L.nargs == 26 ? "general" : "unknown");
    const char* nm = nullptr;
    if (cudaFuncGetName(&nm, L.func) == cudaSuccess && nm) R.kernel_name = nm;
    else {
      R.kernel_name = "?";
      cudaGetLastError();
    }
    const bool name_ok = R.kernel_name == "?" ||
                         ((R.kernel_name.find("_pinned") != std::string::npos) == (s.family == "pinned"));
    R.routing_ok = R.launch_family == s.family && R.launch_cluster == s.split && name_ok;
    if (!R.routing_ok) {
      R.status = "error";
      R.error = "routing: launched " + R.launch_family + " split " + std::to_string(R.launch_cluster) +
                " (" + R.kernel_name + "), expected " + s.family + " split " + std::to_string(s.split);
      flush_json();
      return;
    }
  }

  // -- reference calls (0..2): hash without comparison, copy each output back
  std::vector<std::vector<uint16_t>> cand_out(kRefCalls, std::vector<uint16_t>(out_elems));
  CK(cudaMemset(d_rec, 0, chunk * sizeof(Rec)));
  for (int k = 0; k < kRefCalls; ++k) {
    if (k > 0) {
      CK(cudaMemsetAsync(out, 0xFF, out_elems * 2, st));
      issue_call(k);
    }
    k_hash<<<R.nblocks, kHashThreads, 0, st>>>(out_w, words, nullptr, d_cand + k * R.nblocks, d_rec + k,
                                               d_mask, k, d_ncap, 0, d_capmeta, d_capdata, 0);
    CK(cudaMemcpyAsync(cand_out[k].data(), out, out_elems * 2, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
  }
  CK(cudaGetLastError());
  std::vector<Rec> rec(chunk);
  std::vector<unsigned long long> cand(kRefCalls * R.nblocks);
  CK(cudaMemcpy(rec.data(), d_rec, kRefCalls * sizeof(Rec), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(cand.data(), d_cand, cand.size() * 8, cudaMemcpyDeviceToHost));
  for (int k = 0; k < kRefCalls; ++k) R.cand_hash.push_back(rec[k].hash);
  R.ref_index = 0;
  for (int a = 0; a < kRefCalls && !R.ref_agreed; ++a)
    for (int b = a + 1; b < kRefCalls; ++b)
      if (rec[a].hash == rec[b].hash) {
        R.ref_index = a;
        R.ref_agreed = true;
        break;
      }
  R.ref_hash = rec[R.ref_index].hash;
  const std::vector<uint16_t>& ref_out = cand_out[R.ref_index];
  R.ref_out_fnv = fnv1a(ref_out.data(), out_elems * 2);
  for (uint16_t h : ref_out) {
    R.ref_sentinel_hw += h == 0xFFFF;
    R.ref_nonfinite += ((h >> 7) & 0xFF) == 0xFF;
    R.ref_zero += (h & 0x7FFF) == 0;
  }
  CK(cudaMemcpy(d_ref, cand.data() + R.ref_index * R.nblocks, R.nblocks * 8, cudaMemcpyHostToDevice));
  auto note_call = [&](long long i, const Rec& r, const uint32_t* m, bool control) {
    if (!control) {
      R.hist[r.hash]++;
      if (r.sentinel) R.sentinel_calls++;
    }
    if (control || r.ndiff == 0) return;
    R.diff_calls++;
    std::ostringstream o;
    o << "{\"call\": " << i << ", \"hash\": " << jstr(hex64(r.hash)) << ", \"ndiff\": " << r.ndiff
      << ", \"sentinel\": " << r.sentinel << ", \"blocks\": [";
    int listed = 0;
    for (int b = 0; b < R.nblocks; ++b)
      if (m[b >> 5] >> (b & 31) & 1) {
        R.diff_block_counts[b]++;
        if (listed < 64) o << (listed ? ", " : "") << b;
        ++listed;
      }
    o << "]}";
    if (R.first_diffs.size() < 200) R.first_diffs.push_back(o.str());
  };
  {
    std::vector<uint32_t> m(R.mask_words);
    for (int k = 0; k < kRefCalls; ++k) {
      Rec r = rec[k];
      std::fill(m.begin(), m.end(), 0);
      r.ndiff = 0;
      for (int b = 0; b < R.nblocks; ++b)
        if (cand[k * R.nblocks + b] != cand[R.ref_index * R.nblocks + b]) {
          r.ndiff++;
          m[b >> 5] |= 1u << (b & 31);
        }
      note_call(k, r, m.data(), false);
    }
  }
  // golden: the reference output against the fp32 host reference on the sampled blocks
  {
    double dot = 0, na = 0, nb = 0, dd = 0;
    for (auto& kv : gref) {
      double bd = 0, ba = 0, bb = 0, bdd = 0;
      const size_t off = static_cast<size_t>(kv.first) * group * kHeadDim;
      for (size_t j = 0; j < kv.second.size(); ++j) {
        const double a = bf16_host(ref_out[off + j]), e = kv.second[j];
        bd += a * e;
        ba += a * a;
        bb += e * e;
        bdd += (a - e) * (a - e);
      }
      dot += bd, na += ba, nb += bb, dd += bdd;
      const double c = bd / std::sqrt(std::max(ba * bb, 1e-300));
      const double rl = std::sqrt(bdd) / std::max(std::sqrt(bb), 1e-30);
      R.golden_cos_min_block = std::min(R.golden_cos_min_block, c);
      R.golden_rel_max_block = std::max(R.golden_rel_max_block, rl);
    }
    R.golden_blocks = gblocks;
    R.golden_cos = dot / std::sqrt(std::max(na * nb, 1e-300));
    R.golden_rel = std::sqrt(dd) / std::max(std::sqrt(nb), 1e-30);
    R.golden_pass = R.golden_cos >= 0.99 && R.golden_rel <= 0.06 && R.ref_sentinel_hw == 0 &&
                    R.ref_nonfinite == 0 && R.selected_valid_min > 0;
  }
  R.calls_done = kRefCalls;
  R.t_setup = now_s() - t_start;
  flush_json();

  // -- the main loop
  std::vector<long long> inj_calls;
  for (int k = 0; k < opt.inject && s.calls > kRefCalls; ++k)
    inj_calls.push_back(kRefCalls + static_cast<long long>(rng(s.cseed, 10, k) % (s.calls - kRefCalls)));
  std::sort(inj_calls.begin(), inj_calls.end());
  inj_calls.erase(std::unique(inj_calls.begin(), inj_calls.end()), inj_calls.end());
  std::map<long long, std::pair<int, size_t>> inj;  // call -> (block, word index in output)
  for (size_t k = 0; k < inj_calls.size(); ++k) {
    const int b = static_cast<int>(rng(s.cseed, 11, k) % R.nblocks);
    const size_t w = static_cast<size_t>(b) * words + rng(s.cseed, 12, k) % words;
    inj[inj_calls[k]] = {b, w};
  }
  CK(cudaMemsetAsync(out, 0xFF, out_elems * 2, st));  // sentinel; afterwards k_hash refills it
  std::vector<cudaEvent_t> ev;
  const int max_samples = 2048;
  std::vector<uint32_t> mask(chunk * R.mask_words);
  const double t_loop0 = now_s();
  long long i = kRefCalls;
  while (i < s.calls) {
    const long long n = std::min(chunk, s.calls - i);
    CK(cudaMemsetAsync(d_rec, 0, n * sizeof(Rec), st));
    CK(cudaMemsetAsync(d_mask, 0, n * R.mask_words * 4, st));
    std::vector<std::pair<cudaEvent_t, cudaEvent_t>> evs;
    for (long long j = 0; j < n; ++j) {
      const long long c = i + j;
      const bool sample = (c % opt.sample_every) == 0 &&
                          static_cast<int>(R.kernel_ms.size() + evs.size()) < max_samples;
      cudaEvent_t e0 = nullptr, e1 = nullptr;
      if (sample) {
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        CK(cudaEventRecord(e0, st));
      }
      issue_call(c);
      if (sample) {
        CK(cudaEventRecord(e1, st));
        evs.push_back({e0, e1});
      }
      auto it = inj.find(c);
      if (it != inj.end()) k_flip<<<1, 1, 0, st>>>(out_w, it->second.second, 1u << (rng(s.cseed, 13, c) % 32));
      k_hash<<<R.nblocks, kHashThreads, 0, st>>>(out_w, words, d_ref, nullptr, d_rec + j,
                                                 d_mask + j * R.mask_words, static_cast<unsigned>(c),
                                                 d_ncap, opt.maxcap, d_capmeta, d_capdata, 1);
    }
    const cudaError_t e = cudaStreamSynchronize(st);
    if (e != cudaSuccess) {
      R.status = "error";
      R.error = std::string("device error: ") + cudaGetErrorString(e);
      R.t_loop = now_s() - t_loop0;
      flush_json();
      fatal(R.error, __LINE__);
    }
    CK(cudaGetLastError());
    for (auto& p : evs) {
      float ms = 0;
      if (cudaEventElapsedTime(&ms, p.first, p.second) == cudaSuccess) R.kernel_ms.push_back(ms);
      cudaEventDestroy(p.first);
      cudaEventDestroy(p.second);
    }
    CK(cudaMemcpy(rec.data(), d_rec, n * sizeof(Rec), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(mask.data(), d_mask, n * R.mask_words * 4, cudaMemcpyDeviceToHost));
    for (long long j = 0; j < n; ++j) {
      const long long c = i + j;
      const uint32_t* m = mask.data() + j * R.mask_words;
      auto it = inj.find(c);
      if (it != inj.end()) {
        const int b = it->second.first;
        const bool hit = (m[b >> 5] >> (b & 31)) & 1;
        const bool exact = hit && rec[j].ndiff == 1;
        R.ctrl_injected++;
        R.ctrl_caught += hit && rec[j].hash != R.ref_hash;
        R.ctrl_exact += exact;
        std::ostringstream o;
        o << "{\"call\": " << c << ", \"block\": " << b << ", \"caught\": " << (hit ? "true" : "false")
          << ", \"ndiff\": " << rec[j].ndiff << "}";
        R.ctrl_detail.push_back(o.str());
        if (rec[j].ndiff > 1) note_call(c, rec[j], m, false);  // a real disagreement in the same call
        continue;
      }
      note_call(c, rec[j], m, false);
    }
    i += n;
    R.calls_done = i;
    R.t_loop = now_s() - t_loop0;
    R.status = "running";
    flush_json();
    if (now_s() - g_t0 > opt.wall_s) {
      R.status = "wall_cap";
      break;
    }
  }
  if (R.status == "running") R.status = "ok";

  // -- captures: differing blocks against the reference (bounded)
  unsigned ncap = 0;
  CK(cudaMemcpy(&ncap, d_ncap, 4, cudaMemcpyDeviceToHost));
  R.cap_requested = ncap;
  const unsigned got = std::min(ncap, opt.maxcap);
  if (got) {
    std::vector<CapMeta> meta(got);
    std::vector<uint32_t> data(static_cast<size_t>(got) * words);
    CK(cudaMemcpy(meta.data(), d_capmeta, got * sizeof(CapMeta), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(data.data(), d_capdata, data.size() * 4, cudaMemcpyDeviceToHost));
    for (unsigned k = 0; k < got; ++k) {
      const uint16_t* cap = reinterpret_cast<const uint16_t*>(data.data() + static_cast<size_t>(k) * words);
      const uint16_t* ref = ref_out.data() + static_cast<size_t>(meta[k].block) * group * kHeadDim;
      int nd = 0, heads = 0, sentinel = 0;
      double maxabs = 0;
      std::ostringstream per_head, hexs;
      for (int g = 0; g < group; ++g) {
        int hd = 0;
        for (int d = 0; d < kHeadDim; ++d) {
          const int j = g * kHeadDim + d;
          if (cap[j] != ref[j]) {
            ++hd;
            sentinel += cap[j] == 0xFFFF;
            maxabs = std::max(maxabs, std::fabs(static_cast<double>(bf16_host(cap[j])) - bf16_host(ref[j])));
          }
        }
        nd += hd;
        heads += hd > 0;
        per_head << (g ? ", " : "") << hd;
      }
      for (int j = 0; j < group * kHeadDim; ++j) {
        char b[6];
        std::snprintf(b, sizeof b, "%04x", cap[j]);
        hexs << b;
      }
      const bool control = inj.count(meta[k].call) != 0;
      std::ostringstream o;
      o << "{\"call\": " << meta[k].call << ", \"block\": " << meta[k].block << ", \"q_row\": "
        << meta[k].block / in.K << ", \"kv_head\": " << meta[k].block % in.K << ", \"control\": "
        << (control ? "true" : "false") << ", \"elems_differing\": " << nd << ", \"of\": " << group * kHeadDim
        << ", \"heads_differing\": " << heads << ", \"per_head\": [" << per_head.str()
        << "], \"sentinel_left\": " << sentinel << ", \"max_abs_diff\": " << maxabs;
      if (!control) o << ", \"bf16_hex\": " << jstr(hexs.str());
      o << "}";
      R.captures.push_back(o.str());
    }
  }
  flush_json();
  cudaFree(pool);
  cudaFree(q);
  cudaFree(out);
  cudaFree(d_q2k);
  cudaFree(d_pt);
  cudaFree(d_seq);
  cudaFree(d_rec);
  cudaFree(d_mask);
  cudaFree(d_ref);
  cudaFree(d_cand);
  cudaFree(d_ncap);
  cudaFree(d_capmeta);
  cudaFree(d_capdata);
  if (d_fake) cudaFree(d_fake);
}

Shape parse_shape(const std::string& spec) {
  Shape s;
  std::stringstream ss(spec);
  std::string kv;
  while (std::getline(ss, kv, ',')) {
    const size_t eq = kv.find('=');
    if (eq == std::string::npos) fatal("bad --shape item " + kv, __LINE__);
    const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
    if (k == "name") s.name = v;
    else if (k == "batch") s.batch = std::stoi(v);
    else if (k == "seq") s.seq = std::stoi(v);
    else if (k == "topk") s.topk = std::stoi(v);
    else if (k == "max_blocks") s.max_blocks = std::stoi(v);
    else if (k == "qo_heads") s.qo_heads = std::stoi(v);
    else if (k == "kv_heads") s.kv_heads = std::stoi(v);
    else if (k == "family") s.family = v;
    else if (k == "split") s.split = std::stoi(v);
    else if (k == "calls") s.calls = std::stoll(v);
    else if (k == "seed") s.seed = std::stoull(v);
    else if (k == "cseed") s.cseed = std::stoull(v);
    else fatal("unknown --shape key " + k, __LINE__);
  }
  if (s.family != "pinned" && s.family != "general") fatal("family must be pinned or general", __LINE__);
  if (s.calls < kRefCalls) s.calls = kRefCalls;
  if (s.cseed == 0) s.cseed = s.seed;
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  g_t0 = now_s();
  Opts opt;
  std::vector<Shape> shapes;
  for (int a = 1; a < argc; ++a) {
    const std::string k = argv[a];
    auto val = [&]() -> std::string {
      if (a + 1 >= argc) fatal("missing value for " + k, __LINE__);
      return argv[++a];
    };
    if (k == "--arm") g_arm = val();
    else if (k == "--json") g_json_path = val();
    else if (k == "--dry") g_dry = true;
    else if (k == "--wall-s") opt.wall_s = std::stod(val());
    else if (k == "--chunk") opt.chunk = std::stoll(val());
    else if (k == "--inject") opt.inject = std::stoi(val());
    else if (k == "--maxcap") opt.maxcap = static_cast<unsigned>(std::stoul(val()));
    else if (k == "--golden") opt.golden = std::stoi(val());
    else if (k == "--dry-flip-ppm") opt.dry_flip_ppm = std::stoll(val());
    else if (k == "--sample-every") opt.sample_every = std::max(1, std::stoi(val()));
    else if (k == "--shape") shapes.push_back(parse_shape(val()));
    else fatal("unknown argument " + k, __LINE__);
  }
  if (shapes.empty()) fatal("no --shape given", __LINE__);
  fencecut_shim::g_dry = g_dry;
  CK(cudaSetDevice(0));
  {
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, 0));
    char uuid[64];
    const unsigned char* u = reinterpret_cast<const unsigned char*>(p.uuid.bytes);
    std::snprintf(uuid, sizeof uuid,
                  "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", u[0], u[1],
                  u[2], u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
    int rt = 0, drv = 0, clk = 0;
    cudaRuntimeGetVersion(&rt);
    cudaDriverGetVersion(&drv);
    cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0);
    std::ostringstream o;
    o << "{\"name\": " << jstr(p.name) << ", \"uuid\": " << jstr(uuid) << ", \"cc\": \"" << p.major << "."
      << p.minor << "\", \"sms\": " << p.multiProcessorCount << ", \"clock_khz\": " << clk
      << ", \"runtime\": " << rt << ", \"driver\": " << drv << "}";
    g_device_json = o.str();
    if (!g_dry && !(p.major == 10 && (p.minor == 0 || p.minor == 3)))
      fatal("this harness needs an sm_100a GPU (cc 10.0/10.3); use --dry elsewhere", __LINE__);
  }
  cudaStream_t st;
  // A blocking stream: the few synchronous cudaMemcpy/cudaMemset calls (legacy default stream)
  // are then ordered with the work on it.
  CK(cudaStreamCreate(&st));
  fencecut_shim::g_stream = st;
  for (const Shape& s : shapes) {
    g_results.emplace_back();
    g_results.back().sh = s;
  }
  flush_json();
  int rc = 0;
  for (auto& R : g_results) {
    if (now_s() - g_t0 > opt.wall_s) {
      R.status = "skipped";
      continue;
    }
    R.status = "running";
    run_shape(R, opt, st);
    if (R.status == "error") rc = 4;
  }
  flush_json();
  return rc;
}
