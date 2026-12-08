// P11 stress shim of FlashInfer's csrc/tvm_ffi_utils.h (agent C, 2026-12-06).
//
// Derived from fencecut's P8 corpus shim (corpus/src/bugs/b2_flashinfer_6138/tvm_ffi_utils.h), which
// only declared names so that `nvcc -ptx` could parse the host binding. Here the binding RUNS, so:
//   * TensorView has real bodies: a data pointer, shape, strides (in elements), dtype and device,
//     filled by the harness (stress/p11/flashinfer/harness.cu).
//   * Every check aborts with a message, with the semantics of the real header at 84eb132 / main
//     5013c18 (csrc/tvm_ffi_utils.h:282-298, 355-401): CHECK_CUDA, CHECK_CONTIGUOUS, CHECK_INPUT,
//     CHECK_INPUT_TYPE, CHECK_DIM, CHECK_SHAPE, CHECK_DEVICE and the TVM_FFI_ICHECK* family. The
//     binding's envelope check (selects_pinned_path + the pinned_path cross-check) is upstream
//     code and runs unchanged; nothing here bypasses it.
//   * get_stream() returns the harness's stream.
//   * Three CUDA runtime calls of the binding/launchers are routed through thin wrappers
//     (cudaDeviceGetAttribute, cudaFuncSetAttribute, cudaLaunchKernelEx). On the GPU
//     (g_dry == false) they forward unchanged; each launch is also recorded (kernel pointer,
//     parameter count, grid, block, cluster, dynamic smem) so the harness can assert which family
//     and split the real host code chose. With g_dry == true (the laptop dry run: an sm_89 GPU
//     that cannot load the sm_100a kernels) the compute-capability query reports 10.0, the
//     attribute calls are skipped and the launch is recorded but not issued. Device code is not
//     touched: the kernels' PTX/SASS are those of the upstream source.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <utility>

enum : int { kDLCPU = 1, kDLCUDA = 2 };
enum : uint8_t { kDLInt = 0, kDLUInt = 1, kDLFloat = 2, kDLBfloat = 4 };

struct DLDevice {
  int device_type;
  int device_id;
};
struct DLDataType {
  uint8_t code;
  uint8_t bits;
  uint16_t lanes;
};
inline bool operator==(DLDataType a, DLDataType b) {
  return a.code == b.code && a.bits == b.bits && a.lanes == b.lanes;
}
inline bool operator!=(DLDataType a, DLDataType b) { return !(a == b); }
inline std::ostream& operator<<(std::ostream& os, DLDataType d) {
  return os << "DLDataType(code=" << int(d.code) << ", bits=" << int(d.bits)
            << ", lanes=" << int(d.lanes) << ")";
}
constexpr DLDataType dl_uint8 = DLDataType{kDLUInt, 8, 1};
constexpr DLDataType dl_int32 = DLDataType{kDLInt, 32, 1};
constexpr DLDataType dl_bfloat16 = DLDataType{kDLBfloat, 16, 1};

namespace fencecut_shim {

[[noreturn]] inline void die(const std::string& msg) {
  std::fprintf(stderr, "[fencecut shim] check failed: %s\n", msg.c_str());
  std::fflush(stderr);
  std::abort();
}

// glog-style failure stream: the message is collected by operator<< and the process aborts at the
// end of the full expression (the temporary's destructor).
struct Fail {
  std::ostringstream os;
  Fail(const char* file, int line, const char* expr) { os << file << ":" << line << ": " << expr << ": "; }
  template <class T>
  Fail& operator<<(const T& v) {
    os << v;
    return *this;
  }
  ~Fail() { die(os.str()); }
};
struct Voidify {
  void operator&(const Fail&) {}
};

}  // namespace fencecut_shim

namespace tvm {
namespace ffi {
struct TensorView {
  void* data = nullptr;
  int nd = 0;
  int64_t shape[4] = {0, 0, 0, 0};
  int64_t strides[4] = {0, 0, 0, 0};  // in elements, as DLPack
  DLDevice dev{kDLCUDA, 0};
  DLDataType dt{0, 0, 0};

  void* data_ptr() const { return data; }
  int ndim() const { return nd; }
  int64_t size(int i) const { return shape[axis(i)]; }
  int64_t stride(int i) const { return strides[axis(i)]; }
  DLDevice device() const { return dev; }
  DLDataType dtype() const { return dt; }
  // Row-major contiguity, ignoring extent-1 axes (DLPack / torch semantics).
  bool IsContiguous() const {
    int64_t expect = 1;
    for (int i = nd - 1; i >= 0; --i) {
      if (shape[i] != 1 && strides[i] != expect) return false;
      expect *= shape[i];
    }
    return true;
  }

 private:
  int axis(int i) const {
    const int a = i < 0 ? i + nd : i;
    if (a < 0 || a >= nd) die_axis(i);
    return a;
  }
  [[noreturn]] void die_axis(int i) const {
    std::ostringstream os;
    os << "TensorView axis " << i << " out of range for ndim " << nd;
    fencecut_shim::die(os.str());
  }
};
struct CUDADeviceGuard {
  int prev = -1;
  explicit CUDADeviceGuard(int device) {
    cudaGetDevice(&prev);
    if (device != prev) cudaSetDevice(device);
  }
  ~CUDADeviceGuard() {
    int now = -1;
    cudaGetDevice(&now);
    if (prev >= 0 && now != prev) cudaSetDevice(prev);
  }
};
}  // namespace ffi
}  // namespace tvm
using tvm::ffi::TensorView;
namespace ffi = tvm::ffi;

#define TVM_FFI_ICHECK(c) \
  (c) ? (void)0 : ::fencecut_shim::Voidify() & ::fencecut_shim::Fail(__FILE__, __LINE__, #c)
#define FENCECUT_SHIM_ICHECK_OP(a, b, op)                                                          \
  ((a)op(b)) ? (void)0                                                                             \
             : ::fencecut_shim::Voidify() &                                                        \
                   ::fencecut_shim::Fail(__FILE__, __LINE__, #a " " #op " " #b)                    \
                       << "(" << (a) << " vs " << (b) << ") "
#define TVM_FFI_ICHECK_EQ(a, b) FENCECUT_SHIM_ICHECK_OP(a, b, ==)
#define TVM_FFI_ICHECK_NE(a, b) FENCECUT_SHIM_ICHECK_OP(a, b, !=)
#define TVM_FFI_ICHECK_GT(a, b) FENCECUT_SHIM_ICHECK_OP(a, b, >)
#define TVM_FFI_ICHECK_GE(a, b) FENCECUT_SHIM_ICHECK_OP(a, b, >=)
#define TVM_FFI_ICHECK_LT(a, b) FENCECUT_SHIM_ICHECK_OP(a, b, <)
#define TVM_FFI_ICHECK_LE(a, b) FENCECUT_SHIM_ICHECK_OP(a, b, <=)

// The real header's macros (csrc/tvm_ffi_utils.h:361-401 at main 5013c18), verbatim in meaning.
#define CHECK_CUDA(x) \
  TVM_FFI_ICHECK_EQ(x.device().device_type, kDLCUDA) << #x " must be a CUDA tensor";
#define CHECK_CONTIGUOUS(x) TVM_FFI_ICHECK(x.IsContiguous()) << #x " must be contiguous";
#define CHECK_INPUT(x) \
  CHECK_CUDA(x);       \
  CHECK_CONTIGUOUS(x)
#define CHECK_INPUT_TYPE(x, st) \
  TVM_FFI_ICHECK_EQ(x.dtype(), st) << "Inconsistency of Tensor type: " #x;
#define CHECK_DIM(d, x) TVM_FFI_ICHECK_EQ(x.ndim(), d) << #x " must be a " #d "D tensor";
#define CHECK_SHAPE(a, b) ::fencecut_shim::check_shape(a, b, #a, #b)
#define CHECK_DEVICE(a, b)                                           \
  TVM_FFI_ICHECK_EQ(a.device().device_type, b.device().device_type); \
  TVM_FFI_ICHECK_EQ(a.device().device_id, b.device().device_id);

namespace fencecut_shim {
inline void check_shape(const TensorView& a, const TensorView& b, const char* a_name,
                        const char* b_name) {
  TVM_FFI_ICHECK_EQ(a.ndim(), b.ndim()) << a_name << ".ndim() and " << b_name << ".ndim() mismatch";
  for (int i = 0; i < a.ndim(); ++i) {
    TVM_FFI_ICHECK_EQ(a.size(i), b.size(i))
        << a_name << ".size(" << i << ") and " << b_name << ".size(" << i << ") mismatch";
  }
}

// ---- harness state (C++17 inline variables: one definition across both translation units) ----
inline bool g_dry = false;
inline cudaStream_t g_stream = nullptr;

struct LaunchRecord {
  const void* func = nullptr;
  int nargs = 0;
  dim3 grid{0, 0, 0};
  dim3 block{0, 0, 0};
  unsigned cluster_x = 1;
  size_t smem = 0;
};
inline LaunchRecord g_last_launch;
inline long long g_launches = 0;

inline cudaError_t device_get_attribute(int* value, cudaDeviceAttr attr, int device) {
  if (g_dry && attr == cudaDevAttrComputeCapabilityMajor) {
    *value = 10;
    return cudaSuccess;
  }
  if (g_dry && attr == cudaDevAttrComputeCapabilityMinor) {
    *value = 0;
    return cudaSuccess;
  }
  return ::cudaDeviceGetAttribute(value, attr, device);
}

template <class T>
inline cudaError_t func_set_attribute(T* entry, cudaFuncAttribute attr, int value) {
  if (g_dry) return cudaSuccess;
  return ::cudaFuncSetAttribute(entry, attr, value);
}

template <typename... ExpTypes, typename... ActTypes>
inline cudaError_t launch_kernel_ex(const cudaLaunchConfig_t* config, void (*kernel)(ExpTypes...),
                                   ActTypes&&... args) {
  LaunchRecord r;
  r.func = reinterpret_cast<const void*>(kernel);
  r.nargs = static_cast<int>(sizeof...(ExpTypes));
  r.grid = config->gridDim;
  r.block = config->blockDim;
  r.smem = config->dynamicSmemBytes;
  for (unsigned i = 0; i < config->numAttrs; ++i)
    if (config->attrs[i].id == cudaLaunchAttributeClusterDimension)
      r.cluster_x = config->attrs[i].val.clusterDim.x;
  g_last_launch = r;
  ++g_launches;
  if (g_dry) return cudaSuccess;
  return ::cudaLaunchKernelEx(config, kernel, std::forward<ActTypes>(args)...);
}
}  // namespace fencecut_shim

inline cudaStream_t get_stream(DLDevice) { return ::fencecut_shim::g_stream; }

#ifndef FENCECUT_SHIM_NO_HOOKS
#define cudaDeviceGetAttribute ::fencecut_shim::device_get_attribute
#define cudaFuncSetAttribute ::fencecut_shim::func_set_attribute
#define cudaLaunchKernelEx ::fencecut_shim::launch_kernel_ex
#endif

#define TVM_FFI_DLL_EXPORT_TYPED_FUNC(name, fn) \
  extern "C" void* fencecut_shim_export_##name() { return reinterpret_cast<void*>(&fn); }
