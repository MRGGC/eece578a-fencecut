"""A small ctypes wrapper over the CUDA driver API: load a cubin or PTX, copy data, launch.

It needs only libcuda (no toolkit, no cuda-python), so the same code runs in the tests on the
laptop and on the Runpod workers.
"""
from __future__ import annotations

import ctypes
from ctypes import byref, c_char_p, c_int, c_size_t, c_uint, c_uint64, c_void_p

CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76


class CudaError(RuntimeError):
    pass


class Cuda:
    def __init__(self, device: int = 0):
        self.lib = ctypes.CDLL("libcuda.so.1")
        self.check(self.lib.cuInit(0))
        self.device, self.context = c_int(), c_void_p()
        self.check(self.lib.cuDeviceGet(byref(self.device), device))
        self.check(self.lib.cuDevicePrimaryCtxRetain(byref(self.context), self.device))
        self.check(self.lib.cuCtxSetCurrent(self.context))

    def check(self, result: int) -> None:
        if result != 0:
            name = c_char_p()
            self.lib.cuGetErrorName(result, byref(name))
            raise CudaError(f"CUDA error {result} ({(name.value or b'?').decode()})")

    def name(self) -> str:
        buf = ctypes.create_string_buffer(256)
        self.check(self.lib.cuDeviceGetName(buf, 256, self.device))
        return buf.value.decode()

    def compute_capability(self) -> tuple[int, int]:
        major, minor = c_int(), c_int()
        self.check(self.lib.cuDeviceGetAttribute(byref(major), CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, self.device))
        self.check(self.lib.cuDeviceGetAttribute(byref(minor), CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, self.device))
        return major.value, minor.value

    def load(self, image: bytes) -> c_void_p:
        """Load a cubin, or PTX text (as bytes), and return the module handle."""
        if not image.startswith(b"\x7fELF"):
            image = image.rstrip(b"\0") + b"\0"
        module = c_void_p()
        self.check(self.lib.cuModuleLoadData(byref(module), image))
        return module

    def kernel(self, module: c_void_p, name: str) -> c_void_p:
        func = c_void_p()
        self.check(self.lib.cuModuleGetFunction(byref(func), module, name.encode()))
        return func

    def unload(self, module: c_void_p) -> None:
        self.check(self.lib.cuModuleUnload(module))

    def alloc(self, nbytes: int) -> c_uint64:
        ptr = c_uint64()
        self.check(self.lib.cuMemAlloc_v2(byref(ptr), c_size_t(nbytes)))
        return ptr

    def free(self, ptr: c_uint64) -> None:
        self.check(self.lib.cuMemFree_v2(ptr))

    def to_device(self, ptr: c_uint64, host) -> None:
        self.check(self.lib.cuMemcpyHtoD_v2(ptr, host, c_size_t(ctypes.sizeof(host))))

    def from_device(self, host, ptr: c_uint64) -> None:
        self.check(self.lib.cuMemcpyDtoH_v2(host, ptr, c_size_t(ctypes.sizeof(host))))

    def launch(self, func: c_void_p, grid: int, block: int, args: list, shared_bytes: int = 0) -> None:
        """Launch and wait. `args` are ctypes values (c_uint64 for pointers, c_uint, ...)."""
        params = (c_void_p * len(args))(*[ctypes.cast(byref(a), c_void_p) for a in args])
        self.check(self.lib.cuLaunchKernel(func, grid, 1, 1, block, 1, 1, shared_bytes, None, params, None))
        self.check(self.lib.cuCtxSynchronize())

    def run_int_kernel(self, image: bytes, kernel: str, inputs: list[int], scalars: list[int],
                       block: int) -> list[int]:
        """Run `kernel(const int *in, int *out, unsigned scalars...)` with one thread per input
        and return `out`."""
        n = len(inputs)
        host_in, host_out = (ctypes.c_int32 * n)(*inputs), (ctypes.c_int32 * n)()
        module = self.load(image)
        d_in, d_out = self.alloc(4 * n), self.alloc(4 * n)
        try:
            self.to_device(d_in, host_in)
            args = [d_in, d_out] + [c_uint(v) for v in scalars]
            self.launch(self.kernel(module, kernel), (n + block - 1) // block, block, args)
            self.from_device(host_out, d_out)
        finally:
            self.free(d_in)
            self.free(d_out)
            self.unload(module)
        return list(host_out)


def available() -> bool:
    try:
        Cuda()
        return True
    except (OSError, CudaError):
        return False
