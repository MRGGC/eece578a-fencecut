# The reproducer kernel of TileLang issue #3529 (https://github.com/tile-ai/tilelang/issues/3529, read
# 2026-12-06), copied verbatim: the `exp_sum` prim_func and its constants. The torch part of the issue's
# script (inputs, reference, launches) is replaced by run3529.py (stdlib only). TileLang re-reads this
# file's source when it parses the prim_func, so it must stay a real file.
import tilelang.language as T

N, C, BK = 16384, 32, 64  # N rows, C columns; each CTA sums exp over 256 rows in 4 tiles of 64


@T.prim_func
def exp_sum(X: T.Tensor((N, C), "float32"), R: T.Tensor((N, C), "bfloat16"), M: T.Tensor((C,), "float32"),
            P: T.Tensor((N // 256, C), "float32")):
    with T.Kernel(1, N // 256, threads=128) as (by, bz):
        X_s = T.alloc_shared((BK, C), "float32")
        R_s = T.alloc_shared((BK, C), "bfloat16")
        M_s = T.alloc_shared((C,), "float32")
        e = T.alloc_fragment((C, BK), "float32")
        acc = T.alloc_fragment((C,), "float32")
        part = T.alloc_fragment((C,), "float32")
        T.copy(M[0:C], M_s)
        T.clear(acc)
        for kk in T.Pipelined(4, num_stages=3):
            T.copy(X[kk * BK + 256 * bz:kk * BK + 256 * bz + BK, 0:C], X_s)
            T.copy(R[kk * BK + 256 * bz:kk * BK + 256 * bz + BK, 0:C], R_s)
            for i, j in T.Parallel(C, BK):  # elementwise reads of the TMA-filled stage
                e[i, j] = T.exp(X_s[j, i] * T.Cast("float32", R_s[j, i]) / 11.313708498984761 - M_s[i])
            T.reduce_sum(e, part, dim=1)
            for i in T.Parallel(C):
                acc[i] = acc[i] + part[i]
        T.copy(acc, P[bz, 0:C])
