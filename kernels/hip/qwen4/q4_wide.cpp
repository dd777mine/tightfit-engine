// [tightfit-engine] Qwen4: dense prompt matrices "inside out". Weights lie as ready FP16 (already raised LIFT times) [group of R rows][input][R] and are read by scalar,
// a thread walks a pair of tokens, a wave 128. There is no unpacking, one scalar load feeds 32 FMAs.
// The input is wide tiles [128 tokens][input][64 pairs], see q4.h. The weight layout is made by store.rs.
#include "q4.h"
namespace q4 {
typedef const __attribute__((address_space(4))) u16v cu16v; typedef const __attribute__((address_space(4))) u8v cu8v;
typedef uint u2v __attribute__((ext_vector_type(2), aligned(4))); typedef const __attribute__((address_space(4))) u2v cu2v;
// A row of weights: R / 2 words with the largest possible loads
template <int R> struct Wrow { uint v[R / 2]; };
template <int R> TIGHTFIT_FN Wrow<R> wload(cuint* p) {
    Wrow<R> w; int i = 0;
    #pragma unroll
    for (; i + 16 <= R / 2; i += 16) { const u16v q = *(cu16v*)(p + i); for (int k = 0; k < 16; k++) w.v[i + k] = q[k]; }
    if (i + 8 <= R / 2) { const u8v q = *(cu8v*)(p + i); for (int k = 0; k < 8; k++) w.v[i + k] = q[k]; i += 8; }
    #pragma unroll
    for (; i + 2 <= R / 2; i += 2) { const u2v q = *(cu2v*)(p + i); w.v[i] = q.x; w.v[i + 1] = q.y; }
    return w;
}
static constexpr int WC = 2, WF = 4;                                      // WC: waves in a row on the same weights, WF: how many inputs ahead the vector load goes
// Accumulation of a group: r is its number, wv the wave number (128 tokens), pt the input part
struct Place { uint r, wv, pt; };
template <int R> TIGHTFIT_FN Place wsum(const h1* __restrict__ m, const h1* __restrict__ x, uint N, uint rows, int n, uint P, h2* a) {
    const uint part = (rows + R - 1) / R, nw = (n + 127) / 128, pt = blockIdx.x / (part * nw), bi = blockIdx.x % (part * nw), ch = bi / (part * WC), j = bi % (part * WC), in = min((uint)WC, nw - ch * WC), r = j / in, wv = ch * WC + j % in, t = threadIdx.x;
    const uint np = N / P; cuint* w = (cuint*)(m + ((size_t)r * N + pt * np) * R); const uint* xp = (const uint*)x + ((size_t)wv * N + pt * np) * 64 + t; for (int i = 0; i < R; i++) a[i] = (h2){0, 0}; uint xn[WF]; for (int i = 0; i < WF; i++) xn[i] = xp[i * 64];
    Wrow<R> f = wload<R>(w);
    #pragma nounroll
    for (uint c = 0; c < np; c += 4) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const h2 v = as_h2(xn[0]); for (int k = 0; k + 1 < WF; k++) xn[k] = xn[k + 1]; xn[WF - 1] = xp[(i + WF) * 64];
            const Wrow<R> q = f; f = wload<R>(w + (i + 1) * (R / 2));
            #pragma unroll
            for (int z = 0; z < R; z++) { const h2 p = as_h2(q.v[z / 2]); a[z] = F16M::mac(p[z & 1], v, a[z]); }
            asm("" : "+s"(w) : "v"(__builtin_bit_cast(uint, a[R - 1])));
        }
        w = same(w) + 4 * (R / 2); xp += 4 * 64;
    }
    return {r, wv, pt};
}
template <int R> TIGHTFIT_FN void wide(const h1* __restrict__ m, const h1* __restrict__ x, h1* __restrict__ y, uint N, uint rows, int n, uint P) {
    h2 a[R]; const Place pl = wsum<R>(m, x, N, rows, n, P, a); const uint r = pl.r, wv = pl.wv, pt = pl.pt, t = threadIdx.x;
    if ((int)(wv * 128 + t * 2) >= n) return;                              // extra threads compute idly
    // Writes of 16 bytes: each instruction touches 64 different cache lines. The tail (the router has 257 rows) one by one
    h1* o = y + ((size_t)pt * part_n(n) + wv * 128 + t * 2) * rows + r * R; const int left = (int)rows - (int)(r * R);
    if (left >= R) {
        #pragma unroll
        for (int i = 0; i + 8 <= R; i += 8) { uint4 p, q; uint *pp = &p.x, *qq = &q.x; for (int k = 0; k < 4; k++) { pp[k] = __builtin_bit_cast(uint, (h2){a[i + 2 * k].x, a[i + 2 * k + 1].x}); qq[k] = __builtin_bit_cast(uint, (h2){a[i + 2 * k].y, a[i + 2 * k + 1].y}); } *(uint4*)(o + i) = p; *(uint4*)(o + rows + i) = q; }
        for (int i = R / 8 * 8; i < R; i += 2) { *(h2*)(o + i) = (h2){a[i].x, a[i + 1].x}; *(h2*)(o + rows + i) = (h2){a[i].y, a[i + 1].y}; }
    } else
        #pragma unroll
        for (int i = 0; i < R; i++) if (i < left) { o[i] = a[i].x; o[rows + i] = a[i].y; }
}
// The mixer up matrix and the block input at once: mean of residual streams R with gates (q4_hcw.cpp). Rows are permuted at load: a group is 16 coordinates of all four streams.
// Gates live only in registers; nf are stream norms, g the norm weights, flat: also as [token][QX] for gathering by experts
__global__ void __launch_bounds__(64) __attribute__((amdgpu_num_vgpr(84))) k_upmix(const h1* __restrict__ m, const h1* __restrict__ lo, const h2* __restrict__ R, const float* __restrict__ nf, const float* __restrict__ g, h2* __restrict__ x, h1* __restrict__ flat, int n) {
    h2 y[64]; const Place pl = wsum<64>(m, lo, LR, HW, n, 1, y); const uint e = pl.r * 16, t = threadIdx.x, w = pl.wv * 128 + t * 2; if ((int)w >= n) return;
    float f[HC][2]; f16v gs[HC]; for (int s = 0; s < HC; s++) { gs[s] = row16(g + s * QD + e); for (int j = 0; j < 2; j++) f[s][j] = 0.25f * nf[(w + j) * HC + s]; }
    const h2* r = R + ((size_t)pl.wv * HW + e) * 64 + t; h2 *d = x + ((size_t)pl.wv * QD + e) * 64 + t, *o = (h2*)(flat + (size_t)w * QX + e), p = {};
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        float a = 0, b = 0; h2 v[HC]; for (int s = 0; s < HC; s++) v[s] = r[(s * QD + j) * 64];
        #pragma unroll
        for (int s = 0; s < HC; s++) { const h2 u = y[s * 16 + j]; const float c = gs[s][j]; a += (float)v[s].x * (c * f[s][0]) * gate(DROP * (float)u.x); b += (float)v[s].y * (c * f[s][1]) * gate(DROP * (float)u.y); }
        const h2 q = pack2(a, b); d[j * 64] = q;
        if (flat) { if (j & 1) { o[j >> 1] = (h2){p.x, q.x}; o[(j >> 1) + QX / 2] = (h2){p.y, q.y}; } else p = q; }
    }
}
__global__ void __launch_bounds__(64) __attribute__((amdgpu_num_vgpr(84))) k_wide64(const h1* m, const h1* x, h1* y, uint N, uint rows, int n, uint P) { wide<64>(m, x, y, N, rows, n, P); }
__global__ void __launch_bounds__(64) __attribute__((amdgpu_num_vgpr(84))) k_wide52(const h1* m, const h1* x, h1* y, uint N, uint rows, int n, uint P) { wide<52>(m, x, y, N, rows, n, P); }
}
// Rows per group: 64, and where there are slightly more than 256 rows (mixers, router) 52
extern "C" int q4_wide(const void* m, const void* x, void* y, uint n_in, uint rows, int n) {
    using namespace q4; const int nw = (n + 127) / 128, parts = rows % 64 ? parts_of(n_in, true) : 1;
    if (rows % 64) RUN(64, k_wide52, (rows + 51) / 52 * nw * parts, m, x, y, n_in, rows, n, parts); else RUN(64, k_wide64, rows / 64 * nw * parts, m, x, y, n_in, rows, n, parts); LAUNCHED_AS((int)rows);
}
extern "C" int q4_upmix(const void* m, const void* lo, const void* R, const void* nf, const void* g, void* x, void* flat, int n) { using namespace q4; RUN(64, k_upmix, HW / 64 * ((n + 127) / 128), m, lo, R, nf, g, x, flat, n); LAUNCHED(); }
