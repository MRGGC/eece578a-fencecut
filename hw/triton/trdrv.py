"""Minimal CUDA driver-API binding over ctypes (stdlib only; needs just libcuda.so).

P7 Triton part: a copy of hw/tilelang/cudrv.py (2026-12-05; owned by another part, so copied, not
imported: the two parts never share a module), with additions: PTX JIT load with the JIT error log
(load_ptx), cuMemFree, and a general cuTensorMapEncodeTiled (element strides, interleave, OOB fill;
encode_tiled takes trspec.encode_args). module_global / unload_module were already in the copy.

Adapted from tma-litmus/runner/cuda.py (CPSC 521), with streams, async memset/copy, events, a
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
FUNC_ATTR_MAX_THREADS_PER_BLOCK = 0
FUNC_ATTR_LOCAL_SIZE_BYTES = 3
JIT_ERROR_LOG_BUFFER = 5
JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6

TENSOR_MAP_FLOAT16 = 6
SWIZZLE_128B = 3
L2_PROMOTION_128B = 2     # CU_TENSOR_MAP_L2_PROMOTION_L2_128B (hw/tilelang names the same value 256B)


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

    # modules
    def load_module(self, cubin: bytes) -> c_void_p:
        mod = c_void_p()
        image = ctypes.create_string_buffer(cubin, len(cubin))
        check(fn("cuModuleLoadData")(byref(mod), image), "cuModuleLoadData")
        return mod

    def module_global(self, module, name: str) -> tuple[int, int]:
        """(device pointer, bytes) of a module-scope .global variable (P7: the counter array)."""
        p, size = CUdeviceptr(), c_size_t()
        check(fn("cuModuleGetGlobal_v2", "cuModuleGetGlobal")(byref(p), byref(size), module, name.encode()),
              f"cuModuleGetGlobal({name})")
        return p.value, size.value

    def unload_module(self, module) -> None:
        check(fn("cuModuleUnload")(module), "cuModuleUnload")

    def load_ptx(self, ptx: str) -> c_void_p:
        """JIT-load PTX text; on failure the CudaError message carries the JIT error log."""
        mod = c_void_p()
        image = ctypes.create_string_buffer(ptx.encode())
        log = ctypes.create_string_buffer(8192)
        opts = (c_int * 2)(JIT_ERROR_LOG_BUFFER, JIT_ERROR_LOG_BUFFER_SIZE_BYTES)
        vals = (c_void_p * 2)(ctypes.cast(log, c_void_p), c_void_p(8192))
        res = fn("cuModuleLoadDataEx")(byref(mod), image, c_uint(2), opts, vals)
        if res != 0:
            check(res, f"cuModuleLoadDataEx (JIT log: {log.value.decode(errors='replace')[:2000]})")
        return mod

    def free(self, ptr: int) -> None:
        check(fn("cuMemFree_v2", "cuMemFree")(CUdeviceptr(ptr)), "cuMemFree")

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


def encode_tiled(address: int, a: dict) -> TensorMap:
    """cuTensorMapEncodeTiled with the arguments of trspec.encode_args: {"dtype", "rank", "dims",
    "strides" (bytes, dims 1..rank-1), "box", "element_strides", "interleave", "swizzle",
    "l2_promotion", "fill"}. Returns a 64-byte-aligned 128-byte CUtensorMap."""
    rank = a["rank"]
    tmap = aligned(TensorMap, 128)
    encode = fn("cuTensorMapEncodeTiled")
    encode.argtypes = (POINTER(TensorMap), c_int, c_uint, c_void_p, POINTER(c_uint64), POINTER(c_uint64),
                       POINTER(c_uint), POINTER(c_uint), c_int, c_int, c_int, c_int)
    strides = list(a["strides"]) or [0]
    check(encode(byref(tmap), a["dtype"], rank, c_void_p(address), (c_uint64 * rank)(*a["dims"]),
                 (c_uint64 * len(strides))(*strides), (c_uint * rank)(*a["box"]),
                 (c_uint * rank)(*a["element_strides"]), a["interleave"], a["swizzle"], a["l2_promotion"],
                 a["fill"]),
          "cuTensorMapEncodeTiled")
    return tmap
