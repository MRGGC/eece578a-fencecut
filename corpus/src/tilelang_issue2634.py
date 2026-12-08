# The reproducer of TileLang issue #2634 ("Hopper T.gemm_sp emits code that omits the ISA-required
# fence.proxy.async before the sparse WGMMA"), https://github.com/tile-ai/tilelang/issues/2634,
# fixed by PR #3139 (first in 0.1.15). Adapted for corpus/tilelang_gen.py: each function takes its
# sizes as defaults so that it can be copied out on its own, and get_e_factor is imported from where
# TileLang 0.1.14 keeps it.
#
# Both kernels write the B operand tile with generic stores (B_s += 3) right before the GEMM. In
# 0.1.14 the dense T.gemm gets a fence.proxy.async before its wgmma and the sparse T.gemm_sp gets none.
import tilelang
import tilelang.language as T
from tilelang.cuda.intrinsics.sparse_layout import get_e_factor


def dense(M=256, N=256, K=256, bM=128, bN=128, bK=64):
    @T.prim_func
    def main(A: T.Tensor((M, K), T.float16), B: T.Tensor((K, N), T.float16),
             C: T.Tensor((M, N), "float32")):
        with T.Kernel(T.ceildiv(N, bN), T.ceildiv(M, bM), threads=128) as (bx, by):
            A_s = T.alloc_shared((bM, bK), T.float16)
            B_s = T.alloc_shared((bK, bN), T.float16)
            C_l = T.alloc_fragment((bM, bN), "float32")
            T.clear(C_l)
            for k in T.Pipelined(T.ceildiv(K, bK), num_stages=2):
                T.copy(A[by * bM, k * bK], A_s)
                T.copy(B[k * bK, bx * bN], B_s)
                for i, j in T.Parallel(bK, bN):
                    B_s[i, j] = B_s[i, j] + T.float16(3)   # generic-proxy write to the operand tile
                T.gemm(A_s, B_s, C_l)
            T.copy(C_l, C[by * bM, bx * bN])
    return main


def sparse(M=256, N=256, K=256, bM=128, bN=128, bK=64, e_dtype="uint8"):
    e_factor = get_e_factor(T.float16, e_dtype)

    @T.prim_func
    def main(A_sp: T.Tensor((M, K // 2), T.float16), E: T.Tensor((M, K // e_factor), e_dtype),
             B: T.Tensor((K, N), T.float16), C: T.Tensor((M, N), "float32")):
        with T.Kernel(T.ceildiv(N, bN), T.ceildiv(M, bM), threads=128) as (bx, by):
            A_s = T.alloc_shared((bM, bK // 2), T.float16)
            E_s = T.alloc_shared((bM, bK // e_factor), e_dtype)
            B_s = T.alloc_shared((bK, bN), T.float16)
            C_l = T.alloc_fragment((bM, bN), "float32")
            T.clear(C_l)
            for k in T.Pipelined(T.ceildiv(K, bK), num_stages=2):
                T.copy(A_sp[by * bM, k * bK // 2], A_s)
                T.copy(E[by * bM, k * bK // e_factor], E_s)
                T.copy(B[k * bK, bx * bN], B_s)
                for i, j in T.Parallel(bK, bN):
                    B_s[i, j] = B_s[i, j] + T.float16(3)   # the same generic write
                T.gemm_sp(A_s, E_s, B_s, C_l, transpose_A=False, transpose_E=False, transpose_B=False)
            T.copy(C_l, C[by * bM, bx * bN])
    return main
