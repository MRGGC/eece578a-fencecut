# A persistent TMA kernel of the shape Triton PR #7262 (https://github.com/triton-lang/triton/pull/7262,
# merged d4432f6b, first in Triton 3.5.0) fixes: each program loops over row tiles; the tile is
# TMA-loaded into shared memory, read by every thread (generic proxy: local_load and the reduction
# scratch), and the next iteration's TMA load writes the same buffer. Triton 3.4.0 orders the reads
# before the reload with a CTA barrier only; 3.5.0's ProxyFenceInsertion pass adds
# fence.proxy.async before that TMA load (write-after-read across proxies). The shape is the one of
# the dev-discuss forum post's persistent kernels (read a TMA tile, __syncthreads(), TMA-load the
# next tile into it). Compiled by corpus/triton_bugs_gen.py (bug b1_triton_7262).
import triton
import triton.language as tl


@triton.jit
def persistent_rmsnorm_tma(x_desc, w_ptr, y_ptr, M, eps,
                           BLOCK_M: tl.constexpr, N: tl.constexpr, NUM_SMS: tl.constexpr):
    pid = tl.program_id(0)
    num_tiles = tl.cdiv(M, BLOCK_M)
    cols = tl.arange(0, N)
    w = tl.load(w_ptr + cols).to(tl.float32)
    for tile in tl.range(pid, num_tiles, NUM_SMS):
        x = x_desc.load([tile * BLOCK_M, 0]).to(tl.float32)      # TMA load, then every thread reads it
        rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / N + eps)
        y = x * rstd[:, None] * w[None, :]
        rows = tile * BLOCK_M + tl.arange(0, BLOCK_M)
        tl.store(y_ptr + rows[:, None] * N + cols[None, :], y.to(tl.float16), mask=rows[:, None] < M)
