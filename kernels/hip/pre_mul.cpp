// [tightfit-engine] Prompt: multiplications of attention and dense matrices by tiles of 16 tokens in FP16.
#include "pre_gemm.h"
static constexpr int KA = 2;                                // tiles per wave; the input has spare up to a multiple of KA
static constexpr int NB = 8 / KA;

// Group order: a block of 8 tiles (their inputs fit in L2), inside it a part of the rows, inside that the tiles (weights are shared).
// x: [tile][n_in + n_in / 32][16], y: [token][rows] FP16 * LIFT
template <int T> __global__ void __launch_bounds__(256) GEMM_REGS k_pmul(const uint* __restrict__ m, const h1* __restrict__ x, h1* __restrict__ y, uint blocks, uint rows, uint nt) {
    __shared__ __align__(16) uint lut[pwords<T> ? pwords<T> : 1]; pbook_init<T>(lut);
    const uint nk = (nt + KA - 1) / KA, part = (rows + 255) / 256, bl = blockIdx.x / (NB * part), j = blockIdx.x % (NB * part), in = min((uint)NB, nk - bl * NB), r = j / in * 256 + threadIdx.x, u = (bl * NB + j % in) * KA; if (r >= rows) return;
    const uint N = blocks * Ty<T>::weights; const size_t step = (size_t)(N + N / 32) * HT; const h2* xb = (const h2*)x + u * step; h2 a[KA * HT] = {};
    row_tiles<T, KA, TW>(m + (r >> 6) * group_words<T>(blocks), r & 63, blocks, lut, xb, (const h1*)xb + (size_t)N * TW, step, a);
    for (int k = 0; k < KA; k++) if (u + k < nt) for (int w = 0; w < TW; w++) y[rx(rows, r, (u + k) * TW + w)] = a[k * HT + w / 2][w & 1];
}
// Dense BF16 (layout as in k_dense); xs is the input tile step. output: float [token][rows], FP16 tiles (TILED) or FP16 [token][rows]
template <class O, bool TILED> __global__ void __launch_bounds__(256) FEW k_pdense(const uint* __restrict__ m, const uint* __restrict__ m2, const h1* __restrict__ x, O* __restrict__ y, O* __restrict__ y2, uint n_in, uint xs, uint rows, uint rows2, uint nt) {
    const uint n1 = (rows + 63) / 64, n2 = (rows2 + 63) / 64, u = blockIdx.x % nt; uint g = blockIdx.x / nt * 4 + (threadIdx.x >> 6); if (g >= n1 + n2) return; if (g >= n1) { g -= n1; m = m2; y = y2; rows = rows2; }
    const uint lane = threadIdx.x & 63; const uint* b = m + (size_t)g * n_in * 32 + lane; const h2* xb = (const h2*)(x + (size_t)u * xs * TW); float a[TW] = {};
    for (uint i = 0; i < n_in / 2; i += 16) {
        h2 s[HT] = {};
        #pragma unroll
        for (int k = 0; k < 16; k++) {
            const uint v = b[(i + k) * 64]; const h1 lo = (h1)__uint_as_float(v << 16), hi = (h1)__uint_as_float(v & 0xffff0000u);
            for (int w = 0; w < HT; w++) s[w] = F16M::mac(hi, xb[((i + k) * 2 + 1) * HT + w], F16M::mac(lo, xb[(i + k) * 2 * HT + w], s[w]));
        }
        for (int w = 0; w < TW; w++) a[w] += F16M::get(s, w);
    }
    const uint r = g * 64 + lane; if (r < rows) for (int w = 0; w < TW; w++) y[TILED ? tx(rows, r, u * TW + w) : rx(rows, r, u * TW + w)] = (O)a[w];
}
// Loop controller input: x [token][4608] FP16 as one contiguous piece, 64 rows. A pair of weights is multiplied by a pair of inputs of one token, the halves are added at the end.
// The input is read a whole cache line at a time (16 words); the next token loads while this one is computed, the address is bound by an empty asm as in tile32
typedef uint u16v __attribute__((ext_vector_type(16), aligned(4)));
// The input is cut into 4 waves of the group: with one wave per tile there are only 64 on the whole GPU and it waits for memory
__global__ void __launch_bounds__(256) FEW k_pdown(const uint* __restrict__ m, const h1* __restrict__ x, h1* __restrict__ y) {
    constexpr int N = D, PART = N / 4; __shared__ float red[4 * TW * 64]; const uint u = blockIdx.x, r = threadIdx.x & 63, q = threadIdx.x >> 6; const uint* b = m + r; float a[TW] = {}; const uint* xu = (const uint*)x + (size_t)u * TW * N;
    #pragma nounroll
    for (int i = q * PART, e = i + PART; i < e; i += 16) {
        h2 w[16];
        #pragma unroll
        for (int k = 0; k < 16; k++) { const uint v = b[(i + k) * 64]; w[k] = (h2){(h1)__uint_as_float(v << 16), (h1)__uint_as_float(v & 0xffff0000u)}; }
        cuint* xs = (cuint*)(xu + __builtin_amdgcn_readfirstlane(i)); auto load = [&](int t) { return *(const __attribute__((address_space(4))) u16v*)(xs + t * N); };
        u16v next = load(0);
        #pragma unroll
        for (int t = 0; t < TW; t++) {
            const u16v now = next; if (t + 1 < TW) next = load(t + 1); h2 s = {};
            #pragma unroll
            for (int k = 0; k < 16; k++) s = __builtin_elementwise_fma(w[k], __builtin_bit_cast(h2, (uint)now[k]), s);
            a[t] += (float)s[0] + (float)s[1]; asm("" : "+s"(xs) : "v"(a[t]));
        }
    }
    for (int t = 0; t < TW; t++) red[(q * TW + t) * 64 + r] = a[t];
    __syncthreads(); if (q == 0) for (int t = 0; t < TW; t++) y[tx(64, r, u * TW + t)] = (h1)(red[t * 64 + r] + red[(TW + t) * 64 + r] + red[(2 * TW + t) * 64 + r] + red[(3 * TW + t) * 64 + r]);
}
extern "C" {
int tf_pdown(const void* m, const void* x, void* y, int n) { RUN(256, k_pdown, tiles(n), m, x, y); LAUNCHED(); }
int tf_pmul(int ty, const void* m, const void* x, void* y, uint n_in, uint rows, int n) {
    switch (ty) {
#define X(t) case t: RUN(256, k_pmul<t>, (tiles(n) + KA - 1) / KA * ((rows + 255) / 256), m, x, y, n_in / Ty<t>::weights, rows, tiles(n)); break;
    X(Q4_K) X(Q5_K) X(Q6_K) X(Q8_0) X(IQ4_XS)
#undef X
    default: snprintf(g_err, sizeof g_err, "tf_pmul: type %d is not supported", ty); return 1; }
    LAUNCHED_AS(ty);
}
// out: 0 is float, 1 is FP16 tiles, 2 is FP16 [token][rows]
int tf_pdense(int out, const void* m, int rows, const void* m2, int rows2, const void* x, void* y, void* y2, int n_in, int xs, int n) {
    const int g = tiles(n) * (((rows + 63) / 64 + (rows2 + 63) / 64 + 3) / 4);
    
#define GO(...) RUN(256, (k_pdense<__VA_ARGS__>), g, m, m2, x, y, y2, n_in, xs, rows, rows2, tiles(n))
    if (out == 1) GO(h1, true); else if (out == 2) GO(h1, false); else GO(float, false);
#undef GO
    LAUNCHED_AS(rows * 10 + out);
}
}
