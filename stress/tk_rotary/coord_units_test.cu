// Which global rows does warp::load(rt_fl<16,32>, gl, kittens::coord{r, 0}) read? (rotary.cu:73 pattern)
#include "kittens.cuh"
#include <cstdio>
using namespace kittens;
using rope_global = gl<bf16, 1, 1, -1, 32>;
using out_global = gl<float, 1, 1, -1, 32>;
__global__ void k(const __grid_constant__ rope_global g, const __grid_constant__ out_global o) {
    rt_fl<16, 32> t;
    kittens::coord idx = {5, 0};
    warp::load(t, g, idx);
    rt_fl<16, 32> u = t;
    // store back the tile as float rows via a gl of floats
    warp::store(o, u, {0, 0});
}
int main() {
    const int N = 256;
    bf16 *h = new bf16[N * 32];
    for (int r = 0; r < N; r++) for (int c = 0; c < 32; c++) h[r * 32 + c] = __float2bfloat16((float)r);
    bf16 *d; float *o; cudaMalloc(&d, N * 32 * 2); cudaMalloc(&o, 16 * 32 * 4);
    cudaMemcpy(d, h, N * 32 * 2, cudaMemcpyHostToDevice);
    rope_global g{d, nullptr, nullptr, N, nullptr};
    out_global og{o, nullptr, nullptr, 16, nullptr};
    k<<<1, 32>>>(g, og);
    float ho[16 * 32]; cudaMemcpy(ho, o, sizeof ho, cudaMemcpyDeviceToHost);
    printf("err=%s rows read by coord{5,0}:", cudaGetErrorString(cudaGetLastError()));
    for (int r = 0; r < 16; r++) printf(" %g", ho[r * 32]);
    printf("\n");
}
