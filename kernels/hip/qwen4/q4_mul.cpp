// [tightfit-engine] Qwen4: matrix multiplications. The weight layout is crates/tightfit-gguf/src/pack.rs, unpacking is pre_gemm.h.
#include "q4.h"
namespace q4 {
// Short batch: S waves of a group share the dense input, otherwise there are too few waves to load the memory
// nt > 1 (only W = 16) is a batch of several tiles: input [tile][n + n / 32][16]. Neighbouring groups take the same weights for different tiles, the weights come from L2
template <int T, int W, int S> __global__ void __launch_bounds__(64 * S) GEMM_REGS k_qshort(const uint* __restrict__ m, const h1* __restrict__ x, h1* __restrict__ y, uint blocks, uint rows, uint nt) {
    const uint u = nt > 1 ? blockIdx.x % nt : 0, rg = nt > 1 ? blockIdx.x / nt : blockIdx.x, N = blocks * Ty<T>::weights; x += (size_t)u * (N + N / 32) * W;
    __shared__ __align__(16) uint lut[pwords<T> ? pwords<T> : 1]; __shared__ float red[S * W * 64]; pbook_init<T>(lut);
    const uint r = threadIdx.x & 63, q = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), part = (blocks + S - 1) / S; h2 a[W / 2] = {};
    row_short<T, W>(m + rg * group_words<T>(blocks), r, blocks, lut, x, a, q * part, min(q * part + part, blocks));
    for (int w = 0; w < W; w++) red[(q * W + w) * 64 + r] = (float)a[w / 2][w & 1];
    __syncthreads(); const uint row = rg * 64 + r; if (q == 0 && row < rows) for (int w = 0; w < W; w++) { float v = 0; for (int i = 0; i < S; i++) v += red[(i * W + w) * 64 + r]; y[rx(rows, row, u * W + w)] = (h1)v; }
}
// Sums over 32 neighbouring threads (Q4_K and Q5_K expect them): input [256][H] is already in LDS, the first 8 threads of the group write them
template <int H> TIGHTFIT_FN void sums32(const h2* red, h2* o) { const int t = threadIdx.x; __syncthreads(); if (t >= 8) return; for (int w = 0; w < H; w++) { h2 s = {}; for (int i = 0; i < 32; i++) s += red[(t * 32 + i) * H + w]; o[t * H + w] = s; } }
// Tile -> dense input for W tokens. A thread walks one input: neighbouring threads read neighbouring cache lines
template <int W, bool SUM> __global__ void __launch_bounds__(256) k_qpack(const h2* x, h2* o, int n) {
    constexpr int H = W / 2; __shared__ h2 red[256 * H]; const int t = threadIdx.x, i = blockIdx.x * 256 + t; struct Row { uint v[H]; }; Row r = {}; if (i < n) { r = *(const Row*)(x + i * HT); *(Row*)(o + i * H) = r; }
    if constexpr (SUM) { for (int w = 0; w < H; w++) red[t * H + w] = __builtin_bit_cast(h2, r.v[w]); sums32<H>(red, o + (n + blockIdx.x * 8) * H); }
}
// Sums right in the tiles; the input is always a multiple of 256
__global__ void __launch_bounds__(256) k_qsum(h2* x, int n) {
    __shared__ h2 red[256 * HT]; const int part = n / 256, t = threadIdx.x, c = blockIdx.x % part; x += (size_t)(blockIdx.x / part) * (n + n / 32) * HT; for (int w = 0; w < HT; w++) red[t * HT + w] = x[(c * 256 + t) * HT + w];
    sums32<HT>(red, x + (n + c * 8) * HT);
}
// The output matrix in two steps. Coarse: of the Q6_K weights only the high 2 bits are taken (after regrouping they are separate words of the block), 40 % of the matrix is read.
// The error of such a weight is about 0.46 sigma, of a logit about 1, so the true best ones certainly get into the k_tlist list
template <int W> __global__ void __launch_bounds__(256) GEMM_REGS k_qcoarse(const uint* __restrict__ m, const h1* __restrict__ x, h1* __restrict__ y, uint blocks, uint rows) {
    constexpr int S = 4; __shared__ float red[S * W * 64]; const uint r = threadIdx.x & 63, q = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), part = (blocks + S - 1) / S, b0 = q * part, b1 = min(b0 + part, blocks); h2 a[W / 2] = {};
    const uint* base = m + blockIdx.x * group_words<Q6_K>(blocks); const ushort* sc = (const ushort*)base + r + (size_t)b0 * 64; const uint* body = base + blocks * 32 + r + (size_t)b0 * 52 * 64;
    for (uint b = b0; b < b1; b++, body += 52 * 64, sc += 64) {
        const float d = half2f(*sc);
        #pragma nounroll
        for (int g = 0; g < 8; g++) {
            h2 w[16]; const uint z = body[(48 + (g >> 1)) * 64] >> 16 * (g & 1), v[2] = {body[(32 + g * 2) * 64], body[(33 + g * 2) * 64]};
            for (int k = 0; k < 8; k++) { const uint u = v[k >> 2] >> 2 * (k & 3); const h2 o = (h2){-1025.5f, -1025.5f}; w[k * 2] = as_h2((u & 0x00030003u) | 0x64006400u) + o; w[k * 2 + 1] = as_h2((u >> 8 & 0x00030003u) | 0x64006400u) + o; }
            const h1 sh[2] = {(h1)(d * (float)((int)(z << 24) >> 24) * (16 * LIFT)), (h1)(d * (float)((int)(z << 16) >> 24) * (16 * LIFT))}; tile_short<Q6_K, W>(w, sh, 0, (cuint*)(x + (size_t)(b * 8 + g) * 32 * W), nullptr, a);
        }
    }
    for (int w = 0; w < W; w++) red[(q * W + w) * 64 + r] = (float)a[w / 2][w & 1];
    __syncthreads(); const uint row = blockIdx.x * 64 + r; if (q == 0 && row < rows) for (int w = 0; w < W; w++) { float v = 0; for (int i = 0; i < S; i++) v += red[(i * W + w) * 64 + r]; y[rx(rows, row, w)] = (h1)v; }
}
// Exact logit of the rows from the list: a wave walks one token and up to 64 of its candidates
template <int W> __global__ void __launch_bounds__(64) GEMM_REGS k_qexact(const uint* __restrict__ m, const h1* __restrict__ x, int2* __restrict__ o, uint blocks) {
    const int w = blockIdx.x / 8, i = blockIdx.x % 8 * 64 + threadIdx.x + 1, cnt = min(o[w * 1024].x, 512); if (i > cnt) return; int2& c = o[w * 1024 + i]; const uint r = c.x; h2 a[W / 2] = {};
    row_short<Q6_K, W>(m + (r >> 6) * group_words<Q6_K>(blocks), r & 63, blocks, nullptr, x, a, 0, blocks); c.y = __float_as_int(DROP * (float)a[w / 2][w & 1]);
}
// Collecting the second moment matrix H += X^T X for calibration (input in the wide layout [nw][n_in][128] FP16).
// Grid: 32x32 blocks of the upper triangle (bj >= bi), 256 threads (16x16), each thread computes 2x2 elements.
__global__ void __launch_bounds__(256) k_calib_h(const h1* __restrict__ x, float* __restrict__ h_out, uint n_in, int n) {
    const uint tiles_in = n_in / 32;
    uint bi = 0, rem = blockIdx.x;
    while (rem >= tiles_in - bi) { rem -= tiles_in - bi; bi++; }
    const uint bj = bi + rem, i0 = bi * 32, j0 = bj * 32;
    const uint t = threadIdx.x, ty = t >> 4, tx = t & 15;
    __shared__ float sa[32][16], sb[32][16];
    float c00 = 0, c01 = 0, c10 = 0, c11 = 0;
    const uint nw = (n + 127) / 128;
    for (uint wv = 0; wv < nw; wv++) {
        for (int k0 = 0; k0 < 128; k0 += 16) {
            const int tok = (int)(wv * 128 + k0 + tx);
            const bool valid = tok < n;
            for (int d = 0; d < 2; d++) {
                const uint r = ty + d * 16;
                sa[r][tx] = valid ? (float)x[((size_t)wv * n_in + i0 + r) * 128 + k0 + tx] : 0.0f;
                sb[r][tx] = (bj == bi) ? sa[r][tx] : (valid ? (float)x[((size_t)wv * n_in + j0 + r) * 128 + k0 + tx] : 0.0f);
            }
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < 16; k++) {
                const float a0 = sa[ty * 2][k], a1 = sa[ty * 2 + 1][k], b0 = sb[tx * 2][k], b1 = sb[tx * 2 + 1][k];
                c00 = __builtin_fmaf(a0, b0, c00); c01 = __builtin_fmaf(a0, b1, c01);
                c10 = __builtin_fmaf(a1, b0, c10); c11 = __builtin_fmaf(a1, b1, c11);
            }
            __syncthreads();
        }
    }
    const uint r0 = i0 + ty * 2, c0 = j0 + tx * 2;
    h_out[(size_t)r0 * n_in + c0] += c00; h_out[(size_t)r0 * n_in + c0 + 1] += c01;
    h_out[(size_t)(r0 + 1) * n_in + c0] += c10; h_out[(size_t)(r0 + 1) * n_in + c0 + 1] += c11;
    if (bi != bj) {
        h_out[(size_t)c0 * n_in + r0] += c00; h_out[(size_t)(c0 + 1) * n_in + r0] += c01;
        h_out[(size_t)c0 * n_in + r0 + 1] += c10; h_out[(size_t)(c0 + 1) * n_in + r0 + 1] += c11;
    }
}
static h1* g_dense = nullptr;                                          // dense input of a short batch: q4_prep writes it, multiplications read it until the next q4_prep
template <int T, int W> int one(const void* m, const void* x, void* y, uint blocks, uint rows, bool ready, uint nt = 1) {
    if (W < 16 && !ready) x = g_dense;
    const uint g = (rows + 63) / 64 * nt;
    if (blocks <= 2) RUN(128, (k_qshort<T, W, 2>), g, m, x, y, blocks, rows, nt);
    else if (rows <= 640 && blocks >= 16) RUN((W == 16 ? 512 : 1024), (k_qshort<T, W, W == 16 ? 8 : 16>), g, m, x, y, blocks, rows, nt);
    else RUN(256, (k_qshort<T, W, 4>), g, m, x, y, blocks, rows, nt);
    return 0;
}
template <int T> int mul(const void* m, const void* x, void* y, uint n_in, uint rows, int n, bool ready) {
    const uint b = n_in / Ty<T>::weights;
    if (n <= 2) return one<T, 2>(m, x, y, b, rows, ready); if (n <= 4) return one<T, 4>(m, x, y, b, rows, ready); if (n <= 8) return one<T, 8>(m, x, y, b, rows, ready); return one<T, 16>(m, x, y, b, rows, ready, tiles(n));
}
// Before multiplications by input x: a short batch is rewritten densely, a long one (if sum) gets sums over 32 in its tiles
int prep(const void* x, uint n_in, int n, int sum) {
    if (!g_dense) CK(hipMalloc(&g_dense, 10560 * 32));
    if (n <= 2) RUN(256, (k_qpack<2, true>), (n_in + 255) / 256, x, g_dense, n_in); else if (n <= 4) RUN(256, (k_qpack<4, true>), (n_in + 255) / 256, x, g_dense, n_in); else if (n <= 8) RUN(256, (k_qpack<8, true>), (n_in + 255) / 256, x, g_dense, n_in); else if (sum) RUN(256, k_qsum, tiles(n) * (n_in / 256), x, n_in); return 0;
}
}
static int q4_mul_impl(int ty, const void* m, const void* x, void* y, uint n_in, uint rows, int n, bool ready) {
    int e = 0;
    switch (ty) {
#define X(t) case t: e = q4::mul<t>(m, x, y, n_in, rows, n, ready); break;
    X(Q4_K) X(Q5_K) X(Q6_K) X(Q8_0) X(IQ4_XS) X(F16) X(BF16)
#undef X
    default: snprintf(g_err, sizeof g_err, "q4_mul: type %d is not supported", ty); return 1; }
    if (e) return e; LAUNCHED_AS(ty * 1000000 + (int)rows);
}
extern "C" int q4_mul(int ty, const void* m, const void* x, void* y, uint n_in, uint rows, int n) { return q4_mul_impl(ty, m, x, y, n_in, rows, n, false); }
// The same, but the dense input [n_in (+ sums)][W] is already in x: without reading g_dense and without q4_prep
extern "C" int q4_mul_dense(int ty, const void* m, const void* x, void* y, uint n_in, uint rows, int n) { return q4_mul_impl(ty, m, x, y, n_in, rows, n, true); }
extern "C" int q4_prep(const void* x, uint n_in, int n, int sum) { if (q4::prep(x, n_in, n, sum)) return 1; LAUNCHED(); }
extern "C" int q4_coarse(const void* m, const void* x, void* y, uint n_in, uint rows, int n) { using namespace q4; const uint b = n_in / 256; const h1* xp = x ? (const h1*)x : g_dense; if (n <= 2) RUN(256, k_qcoarse<2>, (rows + 63) / 64, m, xp, y, b, rows); else if (n <= 4) RUN(256, k_qcoarse<4>, (rows + 63) / 64, m, xp, y, b, rows); else if (n <= 8) RUN(256, k_qcoarse<8>, (rows + 63) / 64, m, xp, y, b, rows); else RUN(256, k_qcoarse<16>, (rows + 63) / 64, m, xp, y, b, rows); LAUNCHED(); }
extern "C" int q4_exact(const void* m, const void* x, void* o, uint n_in, int n) { using namespace q4; const h1* xp = x ? (const h1*)x : g_dense; if (n <= 2) RUN(64, k_qexact<2>, 8 * n, m, xp, o, n_in / 256); else if (n <= 4) RUN(64, k_qexact<4>, 8 * n, m, xp, o, n_in / 256); else if (n <= 8) RUN(64, k_qexact<8>, 8 * n, m, xp, o, n_in / 256); else RUN(64, k_qexact<16>, 8 * n, m, xp, o, n_in / 256); LAUNCHED(); }
extern "C" int q4_calib_h(const void* x, void* h_out, uint n_in, int n) { using namespace q4; const uint t = n_in / 32; RUN(256, k_calib_h, t * (t + 1) / 2, x, h_out, n_in, n); LAUNCHED(); }
namespace q4 { int g_wmax = 16; }
extern "C" int q4_wmax(int n) { q4::g_wmax = n; return 0; }
