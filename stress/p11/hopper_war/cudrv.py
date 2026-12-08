"""Minimal CUDA driver-API binding over ctypes (stdlib only; needs just libcuda.so).

Copied from stress/tilelang_fa/cudrv.py (2026-12-06) for P11 hopper_war, with bf16 tensor maps and mapped
host memory added. Adapted from tma-litmus/runner/cuda.py (CPSC 521), with streams, async memset/copy, events, a
polled stream wait (a hung kernel must not block the runner forever) and a full
cuTensorMapEncodeTiled (rank, swizzle, L2 promotion).
"""
from __future__ import annotations

import ctypes
import time
from ctypes import POINTER, byref, c_char, c_char_p, c_float, c_int, c_size_t, c_uint, c_uint64, c_void_p

CUdeviceptr = c_uint64
ATTR_CLOCK_RATE_KHZ = 13
ATTR_MULTIPROCESSOR_COUNT = 16
ATTR_MEMORY_CLOCK_RATE_KHZ = 36
ATTR_CC_MAJOR = 75
ATTR_CC_MINOR = 76
ATTR_MAX_SMEM_PER_SM = 81
ATTR_MAX_REGS_PER_SM = 82
ATTR_MAX_SMEM_PER_BLOCK_OPTIN = 97
ATTR_RESERVED_SMEM_PER_BLOCK = 111
FUNC_ATTR_SHARED_SIZE_BYTES = 1
FUNC_ATTR_NUM_REGS = 4
FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
FUNC_ATTR_PREFERRED_SHARED_MEMORY_CARVEOUT = 9
STREAM_NON_BLOCKING = 1
NOT_READY = 600

TENSOR_MAP_FLOAT16 = 6
TENSOR_MAP_BFLOAT16 = 9
SWIZZLE_NONE = 0
L2_PROMOTION_NONE = 0
HOST_ALLOC_DEVICEMAP = 2
SWIZZLE_128B = 3
L2_PROMOTION_256B = 2


class CudaError(RuntimeError):
    def __init__(self, msg: str, code: int = -1):
        super().__init__(msg)
        self.code = code


class Hang(RuntimeError):
    pass


class _CUuuid(ctypes.Structure):
    _fields_ = [("bytes", c_char * 16)]


class TensorMap(ctypes.Structure):
    _fields_ = [("opaque", c_uint64 * 16)]


_lib = None


def lib() -> ctypes.CDLL:
    global _lib
    if _lib is None:
        for name in ("libcuda.so.1", "libcuda.so"):
            try:
                _lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        else:
            raise CudaError("libcuda.so not found (no NVIDIA driver visible)")
    return _lib


_fns: dict = {}


def fn(*names: str):
    key = names
    if key not in _fns:
        for n in names:
            f = getattr(lib(), n, None)
            if f is not None:
                f.restype = c_int
                _fns[key] = f
                break
        else:
            raise CudaError(f"none of {names} found in libcuda")
    return _fns[key]


def check(res: int, what: str) -> None:
    if res != 0:
        s = c_char_p()
        try:
            fn("cuGetErrorString")(res, byref(s))
            msg = s.value.decode() if s.value else ""
        except CudaError:
            msg = ""
        raise CudaError(f"{what} failed: CUresult {res} {msg}", res)


def aligned(struct_type, align: int):
    raw = ctypes.create_string_buffer(ctypes.sizeof(struct_type) + align)
    obj = struct_type.from_buffer(raw, -ctypes.addressof(raw) % align)
    obj._keepalive = raw
    return obj


class Device:
    def __init__(self, ordinal: int = 0):
        check(fn("cuInit")(0), "cuInit")
        self.dev = c_int()
        check(fn("cuDeviceGet")(byref(self.dev), ordinal), "cuDeviceGet")
        self.ctx = c_void_p()
        check(fn("cuDevicePrimaryCtxRetain")(byref(self.ctx), self.dev), "cuDevicePrimaryCtxRetain")
        check(fn("cuCtxSetCurrent")(self.ctx), "cuCtxSetCurrent")

    def attr(self, a: int) -> int:
        v = c_int()
        check(fn("cuDeviceGetAttribute")(byref(v), a, self.dev), f"cuDeviceGetAttribute({a})")
        return v.value

    def info(self) -> dict:
        name = ctypes.create_string_buffer(256)
        check(fn("cuDeviceGetName")(name, 256, self.dev), "cuDeviceGetName")
        uuid = _CUuuid()
        check(fn("cuDeviceGetUuid_v2", "cuDeviceGetUuid")(byref(uuid), self.dev), "cuDeviceGetUuid")
        u = ctypes.string_at(ctypes.addressof(uuid), 16).hex()
        drv = c_int()
        check(fn("cuDriverGetVersion")(byref(drv)), "cuDriverGetVersion")
        return {"name": name.value.decode(), "uuid": f"GPU-{u[0:8]}-{u[8:12]}-{u[12:16]}-{u[16:20]}-{u[20:32]}",
                "cc": [self.attr(ATTR_CC_MAJOR), self.attr(ATTR_CC_MINOR)], "sm_count": self.attr(ATTR_MULTIPROCESSOR_COUNT),
                "clock_khz": self.attr(ATTR_CLOCK_RATE_KHZ), "mem_clock_khz": self.attr(ATTR_MEMORY_CLOCK_RATE_KHZ),
                "smem_per_sm": self.attr(ATTR_MAX_SMEM_PER_SM), "regs_per_sm": self.attr(ATTR_MAX_REGS_PER_SM),
                "smem_per_block_optin": self.attr(ATTR_MAX_SMEM_PER_BLOCK_OPTIN),
                "reserved_smem_per_block": self.attr(ATTR_RESERVED_SMEM_PER_BLOCK), "cuda_driver_version": drv.value}

    # memory
    def alloc(self, nbytes: int) -> int:
        p = CUdeviceptr()
        check(fn("cuMemAlloc_v2", "cuMemAlloc")(byref(p), c_size_t(nbytes)), "cuMemAlloc")
        return p.value

    def memset8(self, ptr: int, byte: int, nbytes: int, stream=None) -> None:
        if stream is None:
            check(fn("cuMemsetD8_v2")(CUdeviceptr(ptr), ctypes.c_ubyte(byte), c_size_t(nbytes)), "cuMemsetD8")
        else:
            check(fn("cuMemsetD8Async")(CUdeviceptr(ptr), ctypes.c_ubyte(byte), c_size_t(nbytes), stream), "cuMemsetD8Async")

    def memset32(self, ptr: int, value: int, count: int, stream=None) -> None:
        if stream is None:
            check(fn("cuMemsetD32_v2")(CUdeviceptr(ptr), c_uint(value), c_size_t(count)), "cuMemsetD32")
        else:
            check(fn("cuMemsetD32Async")(CUdeviceptr(ptr), c_uint(value), c_size_t(count), stream), "cuMemsetD32Async")

    def h2d(self, ptr: int, data: bytes) -> None:
        buf = ctypes.create_string_buffer(bytes(data), len(data))
        check(fn("cuMemcpyHtoD_v2")(CUdeviceptr(ptr), buf, c_size_t(len(data))), "cuMemcpyHtoD")

    def d2h(self, ptr: int, nbytes: int, stream=None) -> bytes:
        buf = ctypes.create_string_buffer(nbytes)
        if stream is None:
            check(fn("cuMemcpyDtoH_v2")(buf, CUdeviceptr(ptr), c_size_t(nbytes)), "cuMemcpyDtoH")
        else:
            check(fn("cuMemcpyDtoHAsync_v2")(buf, CUdeviceptr(ptr), c_size_t(nbytes), stream), "cuMemcpyDtoHAsync")
            self.wait(stream, 30.0, "d2h")
        return buf.raw

    def d2d(self, dst: int, src: int, nbytes: int) -> None:
        check(fn("cuMemcpyDtoD_v2")(CUdeviceptr(dst), CUdeviceptr(src), c_size_t(nbytes)), "cuMemcpyDtoD")

    def sync(self) -> None:
        """cuCtxSynchronize: after synchronous-API copies/memsets (NULL stream), before work on a non-blocking stream."""
        check(fn("cuCtxSynchronize")(), "cuCtxSynchronize")

    def host_mapped(self, nbytes: int) -> tuple[int, int]:
        """(host address, device address) of zeroed page-locked host memory mapped into the device."""
        h = c_void_p()
        check(fn("cuMemHostAlloc")(byref(h), c_size_t(nbytes), c_uint(HOST_ALLOC_DEVICEMAP)), "cuMemHostAlloc")
        ctypes.memset(h, 0, nbytes)
        d = CUdeviceptr()
        check(fn("cuMemHostGetDevicePointer_v2", "cuMemHostGetDevicePointer")(byref(d), h, c_uint(0)),
              "cuMemHostGetDevicePointer")
        return h.value, d.value

    # modules
    def load_module(self, cubin: bytes) -> c_void_p:
        mod = c_void_p()
        image = ctypes.create_string_buffer(cubin, len(cubin))
        check(fn("cuModuleLoadData")(byref(mod), image), "cuModuleLoadData")
        return mod

    def function(self, module, name: str) -> c_void_p:
        f = c_void_p()
        check(fn("cuModuleGetFunction")(byref(f), module, name.encode()), f"cuModuleGetFunction({name})")
        return f

    def func_attr(self, func, a: int) -> int:
        v = c_int()
        check(fn("cuFuncGetAttribute")(byref(v), a, func), f"cuFuncGetAttribute({a})")
        return v.value

    def set_max_dynamic_smem(self, func, nbytes: int) -> None:
        check(fn("cuFuncSetAttribute")(func, FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES, c_int(nbytes)), "cuFuncSetAttribute")

    def set_func_attr(self, func, attr: int, value: int) -> None:
        check(fn("cuFuncSetAttribute")(func, attr, c_int(value)), f"cuFuncSetAttribute({attr})")

    def occupancy(self, func, block: int, dyn_smem: int) -> int:
        n = c_int()
        check(fn("cuOccupancyMaxActiveBlocksPerMultiprocessor")(byref(n), func, c_int(block), c_size_t(dyn_smem)),
              "cuOccupancyMaxActiveBlocksPerMultiprocessor")
        return n.value

    # streams, events, launches
    def stream(self) -> c_void_p:
        s = c_void_p()
        check(fn("cuStreamCreate")(byref(s), c_uint(STREAM_NON_BLOCKING)), "cuStreamCreate")
        return s

    def event(self) -> c_void_p:
        e = c_void_p()
        check(fn("cuEventCreate")(byref(e), c_uint(0)), "cuEventCreate")
        return e

    def record(self, event, stream) -> None:
        check(fn("cuEventRecord")(event, stream), "cuEventRecord")

    def elapsed_ms(self, start, end) -> float:
        ms = c_float()
        check(fn("cuEventElapsedTime_v2", "cuEventElapsedTime")(byref(ms), start, end), "cuEventElapsedTime")
        return ms.value

    def launch(self, func, grid, block, params, dyn_smem: int, stream) -> None:
        """params: a ctypes array of void* (see Params)."""
        g = tuple(grid) + (1,) * (3 - len(grid))
        check(fn("cuLaunchKernel")(func, c_uint(g[0]), c_uint(g[1]), c_uint(g[2]), c_uint(block), c_uint(1), c_uint(1),
                                   c_uint(dyn_smem), stream, params, None), "cuLaunchKernel")

    def wait(self, stream, timeout_s: float, what: str) -> None:
        """Poll the stream until it is idle; raise Hang after timeout_s, CudaError on a kernel fault."""
        query = fn("cuStreamQuery")
        deadline = time.monotonic() + timeout_s
        spins = 0
        while True:
            r = query(stream)
            if r == 0:
                return
            if r != NOT_READY:
                check(r, f"cuStreamQuery ({what})")
            if time.monotonic() > deadline:
                raise Hang(f"{what}: stream still busy after {timeout_s:.1f} s")
            spins += 1
            if spins > 200:
                time.sleep(0.0002)


class Params:
    """Kernel parameters: keeps the ctypes objects alive and the void* array the launch takes."""

    def __init__(self, *values):
        self.values = values
        self.array = (c_void_p * len(values))(*[ctypes.addressof(v) for v in values])


def check_tiled(dtype_bytes: int, address: int, dims, strides, box, swizzle: int) -> list[str]:
    """cuTensorMapEncodeTiled's documented argument rules (CUDA driver API, tensor map section), for a host-side
    dry run where the driver refuses to encode (no sm_90 device: CUDA_ERROR_NOT_SUPPORTED). Empty: all hold."""
    span = {0: None, 1: 32, 2: 64, 3: 128}[swizzle]
    errs = []
    if address % 16:
        errs.append("global address not 16-byte aligned")
    if not 1 <= len(dims) <= 5 or len(strides) != len(dims) - 1 or len(box) != len(dims):
        errs.append("rank")
    if any(not 0 < d <= 2 ** 32 for d in dims):
        errs.append("dims out of range")
    if any(st % 16 or st >= 2 ** 40 for st in strides):
        errs.append("strides must be multiples of 16 below 2^40")
    if any(not 0 < b <= 256 for b in box) or any(b > d for b, d in zip(box, dims)):
        errs.append("box dims must be 1..256 and <= dims")
    if (box[0] * dtype_bytes) % 16:
        errs.append("box inner extent must be a multiple of 16 bytes")
    if span and box[0] * dtype_bytes > span:
        errs.append(f"box inner extent above the swizzle span {span} B")
    return errs


def encode_tiled(dtype: int, address: int, dims, strides, box, swizzle: int, l2_promotion: int) -> TensorMap:
    """cuTensorMapEncodeTiled; `strides` are the byte strides of dimensions 1..rank-1, element strides 1,
    no interleave, no OOB fill (TileLang's arguments for this kernel)."""
    rank = len(dims)
    tmap = aligned(TensorMap, 128)
    encode = fn("cuTensorMapEncodeTiled")
    encode.argtypes = (POINTER(TensorMap), c_int, c_uint, c_void_p, POINTER(c_uint64), POINTER(c_uint64),
                       POINTER(c_uint), POINTER(c_uint), c_int, c_int, c_int, c_int)
    check(encode(byref(tmap), dtype, rank, c_void_p(address), (c_uint64 * rank)(*dims), (c_uint64 * (rank - 1))(*strides),
                 (c_uint * rank)(*box), (c_uint * rank)(*[1] * rank), 0, swizzle, l2_promotion, 0),
          "cuTensorMapEncodeTiled")
    return tmap
