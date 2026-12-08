// Shim of FlashInfer's csrc/tvm_ffi_utils.h for fencecut's P8 bug corpus (b2_flashinfer_6138).
//
// The real header pulls in tvm-ffi, dlpack and flashinfer/layout.cuh; only the host binding of
// csrc/msa_decode_nvfp4_specialized.cu uses it. An `nvcc -ptx` build needs that host code to parse,
// not to work: this file declares exactly what the binding names (TensorView, the TVM_FFI_ICHECK*
// streams, the CHECK_* macros, dl_* dtypes, get_stream, ffi::CUDADeviceGuard, the export macro).
// Nothing here is device code, so the PTX of the kernels is unaffected.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

struct DLDevice {
  int device_type;
  int device_id;
};
struct DLDataType {
  uint8_t code;
  uint8_t bits;
  uint16_t lanes;
};
constexpr DLDataType dl_uint8 = DLDataType{1, 8, 1};
constexpr DLDataType dl_int32 = DLDataType{0, 32, 1};
constexpr DLDataType dl_bfloat16 = DLDataType{4, 16, 1};

namespace tvm {
namespace ffi {
struct TensorView {
  void* data_ptr() const;
  int64_t size(int) const;
  int64_t stride(int) const;
  int ndim() const;
  DLDevice device() const;
  DLDataType dtype() const;
  bool IsContiguous() const;
};
struct CUDADeviceGuard {
  explicit CUDADeviceGuard(int) {}
};
}  // namespace ffi
}  // namespace tvm
using tvm::ffi::TensorView;
namespace ffi = tvm::ffi;

namespace fencecut_shim {
struct Check {
  template <class T>
  Check& operator<<(const T&) { return *this; }
};
}  // namespace fencecut_shim

#define TVM_FFI_ICHECK(c) (void)(c), ::fencecut_shim::Check()
#define TVM_FFI_ICHECK_EQ(a, b) (void)((a) == (b)), ::fencecut_shim::Check()
#define TVM_FFI_ICHECK_NE(a, b) (void)((a) != (b)), ::fencecut_shim::Check()
#define TVM_FFI_ICHECK_GT(a, b) (void)((a) > (b)), ::fencecut_shim::Check()
#define TVM_FFI_ICHECK_GE(a, b) (void)((a) >= (b)), ::fencecut_shim::Check()
#define TVM_FFI_ICHECK_LT(a, b) (void)((a) < (b)), ::fencecut_shim::Check()
#define TVM_FFI_ICHECK_LE(a, b) (void)((a) <= (b)), ::fencecut_shim::Check()

#define CHECK_CUDA(x) (void)(x)
#define CHECK_CONTIGUOUS(x) (void)(x)
#define CHECK_INPUT(x) (void)(x)
#define CHECK_INPUT_TYPE(x, st) (void)(x), (void)(st)
#define CHECK_DIM(d, x) (void)(x), (void)(d)
#define CHECK_SHAPE(a, b) (void)(a), (void)(b)
#define CHECK_DEVICE(a, b) (void)(a), (void)(b)

inline cudaStream_t get_stream(DLDevice) { return nullptr; }

#define TVM_FFI_DLL_EXPORT_TYPED_FUNC(name, fn) \
  extern "C" void* fencecut_shim_export_##name() { return reinterpret_cast<void*>(&fn); }
