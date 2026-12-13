// [tightfit-engine] Qwen4: experts. Tokens are gathered by expert into tiles of up to 16 (as in pre_ffn.cpp), the address of expert weights comes from a table: experts lie in two memory zones.
// Expert matrix: gate (512 rows) and up (512) in a row, input 2048; down has 2048 rows, input 512.
#include "q4.h"
namespace q4 {
struct Tile { int expert, users, first, pairs, tok[TW]; };                  // first, pairs: number of the first pair of the expert and how many there are
// Tile input width: for a pair with an empty second tile the input is dense, for 2, 4 or 8 tokens; otherwise the usual 16
TIGHTFIT_FN int width(const Tile* tl, int u) { const int a = tl[u & ~1].users, b = tl[u | 1].users; return b || a > 8 ? TW : a > 4 ? 8 : a > 2 ? 4 : 2; }
// logits: multiplication output [token][257], the last column is the shared expert gate; ids, wt: [token][8]; sg: [token]
__global__ void __launch_bounds__(256) k_froute(const h1* logits, int* ids, float* wt, float* sg, int n, int parts) {
    __shared__ float s[256]; const int t = threadIdx.x, w = blockIdx.x; auto lg = [&](int r) { float v = 0; for (int p = 0; p < parts; p++) v += (float)logits[rx(NX + 1, r, p * part_n(n) + w)]; return DROP * v; }; const float l = lg(t); s[t] = l; __syncthreads(); int rank = 0; float m = -1e30f; for (int i = 0; i < NX; i++) { const float o = s[i]; rank += o > l || (o == l && i < t); m = fmaxf(m, o); }
    __syncthreads(); const float p = rank < TOPK ? __expf(l - m) : 0.0f, sum = reduce1<256>(s, p); if (rank < TOPK) { ids[w * TOPK + rank] = t; wt[w * TOPK + rank] = p / sum; } if (t == 0) sg[w] = gate(lg(NX));
}
__global__ void __launch_bounds__(256) k_ftiles(const int* ids, Tile* tl, int* cnt, int* loc, int n) {
    __shared__ int c[NX], u0[NX], at[NX]; const int t = threadIdx.x, N = n * TOPK; c[t] = at[t] = 0; __syncthreads();
    for (int i = t; i < N; i += 256) atomicAdd(&c[ids[i]], 1);
    __syncthreads();
    { int u = 0, all = 0; for (int i = 0; i < NX; i++) { const int k = (c[i] + 2 * TW - 1) / (2 * TW) * 2; all += k; u += i < t ? k : 0; } const int m = (c[t] + 2 * TW - 1) / (2 * TW) * 2; u0[t] = u; if (t == 0) *cnt = all;
      for (int j = 0; j < m; j++) { tl[u + j].expert = t; tl[u + j].users = max(0, min(c[t] - j * TW, TW)); tl[u + j].first = u / 2; tl[u + j].pairs = m / 2; } }
    __syncthreads();
    for (int i = t; i < N; i += 256) { const int e = ids[i], k = atomicAdd(&at[e], 1), u = u0[e] + (k >> 4); tl[u].tok[k & 15] = i / TOPK; loc[i] = u << 8 | (k & 15); }
}
__global__ void __launch_bounds__(256) k_fgather(const h1* __restrict__ x, const Tile* __restrict__ tl, const int* __restrict__ cnt, h1* __restrict__ o) {
    const int u = blockIdx.x / 8, i = blockIdx.x % 8 * 256 + threadIdx.x; if (u >= *cnt) return;
    const Tile& tl_u = tl[u]; const int users = tl_u.users; if (!users) return;
    const int W = width(tl, u); h1 v[TW];
    const h1 v0 = x[rx(QX, i, tl_u.tok[0])]; v[0] = v0;
    #pragma unroll
    for (int s = 1; s < TW; s++) if (s < W) v[s] = s < users ? x[rx(QX, i, tl_u.tok[s])] : v0;
    h2* d = (h2*)(o + (size_t)u * QX * TW) + i * (W / 2);
    if (W == 16) {
        uint4 a, b; uint *ap = &a.x, *bp = &b.x;
        for (int s = 0; s < 4; s++) { ap[s] = __builtin_bit_cast(uint, (h2){v[2 * s], v[2 * s + 1]}); bp[s] = __builtin_bit_cast(uint, (h2){v[8 + 2 * s], v[8 + 2 * s + 1]}); }
        ((uint4*)d)[0] = a; ((uint4*)d)[1] = b;
    } else if (W == 8) {
        uint4 a; uint *ap = &a.x;
        for (int s = 0; s < 4; s++) ap[s] = __builtin_bit_cast(uint, (h2){v[2 * s], v[2 * s + 1]});
        ((uint4*)d)[0] = a;
    } else {
        for (int s = 0; s < W / 2; s++) d[s] = (h2){v[2 * s], v[2 * s + 1]};
    }
}
// tab: [expert][2] addresses of gate+up and down. R: groups of 256 rows
template <int T, int R> __global__ void __launch_bounds__(256) GEMM_REGS k_fexpert(const uint64_t* __restrict__ tab, const h1* __restrict__ x, const Tile* __restrict__ tl, const int* __restrict__ cnt, h1* __restrict__ y, uint blocks) {
    __shared__ __align__(16) uint lut[pwords<T> ? pwords<T> : 1]; const int near = blockIdx.x / R * 2; if (near >= *cnt) return; const int s = tl[near].first, np = tl[near].pairs, j = blockIdx.x - s * R, u = (s + j % np) * 2, r = j / np * 256 + threadIdx.x; pbook_init<T>(lut);
    const int N = blocks * Ty<T>::weights, n0 = tl[u].users, n1 = tl[u + 1].users; const uint* b = (const uint*)(const __attribute__((address_space(1))) uint*)tab[tl[u].expert * 2 + (R == 8)] +   /* through the global space: otherwise weight reads are flat_load, which wait for both LDS and scalar ones */
        (r >> 6) * group_words<T>(blocks);
    const size_t step = (size_t)(N + N / 32) * HT; const h2* xb = (const h2*)x + u * step; const h1* zb = (const h1*)xb + (size_t)N * TW; h2 a[2 * HT] = {};
    if (n1 > 8) row_tiles<T, 2, 16>(b, r & 63, blocks, lut, xb, zb, step, a); else if (n1) row_tiles<T, 2, 8>(b, r & 63, blocks, lut, xb, zb, step, a);
    else if (n0 > 8) row_tiles<T, 1, 16>(b, r & 63, blocks, lut, xb, zb, step, a); else if (n0 > 4) row_short<T, 8>(b, r & 63, blocks, lut, (const h1*)xb, a, 0, blocks); else if (n0 > 2) row_short<T, 4>(b, r & 63, blocks, lut, (const h1*)xb, a, 0, blocks); else row_short<T, 2>(b, r & 63, blocks, lut, (const h1*)xb, a, 0, blocks);
    #pragma unroll
    for (int w = 0; w < 2 * TW; w++) if (w < n0 + n1) y[rx(R * 256, r, u * TW + w)] = a[w / 2][w & 1];
}
// h = silu(gate) * up; y: [tile][16][1024], h: [tile][512 + 16][16] with sums over 32 (Q4_K needs them). tl = 0 is the shared expert, tiles in a row.
// For the first token of a text h can be hundreds of times larger than usual: a token with |h| > HMAX is divided by hs, k_fsum multiplies it back
static constexpr float HMAX = 64.0f, OMAX = 60000.0f;
// W tokens, L is the input layout step; red is 4 * N floats in LDS (without s[512*N]: sums over 32 through __shfl_xor inside a half wave)
template <int W, int L = W, bool H1SUM = false> TIGHTFIT_FN void fact(float* red, const h1* g, h1* o, float* hs, int st = L) {
    const int t = threadIdx.x, q = t >> 6, ln = t & 63; float v[2 * W], m[W];
    #pragma unroll
    for (int w = 0; w < W; w++) { for (int i = 0; i < 2; i++) { const int e = t + i * 256; v[i * W + w] = silu(DROP * (float)g[w * 2 * FF + e]) * DROP * (float)g[w * 2 * FF + FF + e]; } m[w] = fmaxf(fabsf(v[w]), fabsf(v[W + w])); }
    for (int w = 0; w < W; w++) {
        for (int d = 32; d > 0; d >>= 1) m[w] = fmaxf(m[w], __shfl_xor(m[w], d));
        if (ln == 0) red[q * W + w] = m[w];
    }
    __syncthreads();
    #pragma unroll
    for (int w = 0; w < W; w++) {
        float mw = fmaxf(fmaxf(red[w], red[W + w]), fmaxf(red[2 * W + w], red[3 * W + w]));
        mw = fmaxf(mw * (1.0f / HMAX), 1.0f); if (t == w) hs[w] = mw;
        const float c = 1.0f / mw; v[w] *= c; v[W + w] *= c;
    }
    for (int i = 0; i < 2; i++) { h2* d = (h2*)o + (t + i * 256) * (st / 2);
        #pragma unroll
        for (int w = 0; w < W / 2; w++) d[w] = pack2(v[i * W + 2 * w], v[i * W + 2 * w + 1]); }
    if (st != L) return;
    for (int i = 0; i < 2; i++) {
        const int k = i * 8 + (t >> 5);
        float z0 = 0;
        for (int w = 0; w < W; w++) {
            float z = v[i * W + w];
            for (int d = 16; d > 0; d >>= 1) z += __shfl_xor(z, d);
            if constexpr (H1SUM) {
                if ((w & 1) == 0) z0 = z; else if ((t & 31) == 0) ((h2*)o)[(FF + k) * (L / 2) + (w >> 1)] = pack2(z0, z);
            } else {
                if ((t & 31) == 0) o[(FF + k) * L + w] = (h1)z;
            }
        }
    }
}
// N is the largest tile width: a batch of up to 8 tokens does not need 16. LDS is only 4 * N floats (256 B instead of 48 KB)
template <int N> __global__ void __launch_bounds__(256) k_fact(const h1* y, const Tile* tl, const int* cnt, h1* h, float* hs, bool wide, int n) {
    __shared__ float red[4 * N]; const int u = blockIdx.x; if (tl && (u >= *cnt || !tl[u].users)) return; const h1* g = y + (size_t)u * 2 * FF * TW; h1* o = h + (size_t)u * FX * TW; hs += u * TW;
    if (wide) { fact<N, TW>(red, g, h + inx(true, FF, 0, u), hs, 128); return; }
    if (!tl) { if (n <= 2) fact<2, 2, true>(red, g, o, hs); else if (n <= 4) fact<4, 4, true>(red, g, o, hs); else if (n <= 8) fact<8, 8, true>(red, g, o, hs); else fact<N, TW>(red, g, o, hs); return; }
    const int W = width(tl, u);
    if (W == 2) fact<2>(red, g, o, hs); else if (W == 4) fact<4>(red, g, o, hs); else if (W == 8) fact<8>(red, g, o, hs); else fact<N, TW>(red, g, o, hs);
}
// Sum of experts and the shared expert: vectorized by h2 (4 pairs instead of 8 singles per thread)
__global__ void __launch_bounds__(256) k_fsum(const h1* y, const int* loc, const float* wt, const h1* sh, const float* sg, h1* out, const float* hs, const float* hs1, float* inj) {
    __shared__ float red[256]; const int w = blockIdx.x, t = threadIdx.x; float v0[QD / 512], v1[QD / 512], m = 0, c[TOPK]; int l[TOPK];
    for (int r = 0; r < TOPK; r++) { l[r] = loc[w * TOPK + r]; l[r] = (l[r] >> 8) * TW + (l[r] & 255); c[r] = wt[w * TOPK + r] * hs[l[r]]; }
    const float cs = sg[w] * hs1[w]; const h2* sh2 = (const h2*)(sh + (size_t)w * QD); const h2* y2 = (const h2*)y;
    for (int j = 0; j < QD / 512; j++) {
        const int i = t + j * 256; const h2 sv = sh2[i]; float z0 = cs * (float)sv.x, z1 = cs * (float)sv.y;
        #pragma unroll
        for (int r = 0; r < TOPK; r++) { const h2 yv = y2[(size_t)l[r] * (QD / 2) + i]; z0 += c[r] * (float)yv.x; z1 += c[r] * (float)yv.y; }
        v0[j] = z0; v1[j] = z1; m = fmaxf(m, fmaxf(fabsf(z0), fabsf(z1)));
    }
    reduce<256, 1, true>(red, &m); const float k = m > OMAX ? m / OMAX : 1.0f; h2* out2 = (h2*)(out + (size_t)w * QD);
    for (int j = 0; j < QD / 512; j++) out2[t + j * 256] = pack2(v0[j] / k, v1[j] / k);
    if (t < HC && k > 1.0f) inj[w * HC + t] *= k;
}
}
using namespace q4;
extern "C" {
int q4_froute(const void* l, void* ids, void* wt, void* sg, int n) { RUN(256, k_froute, n, l, ids, wt, sg, n, parts_of(QD, host_wide(n))); LAUNCHED(); }
int q4_ftiles(const void* ids, void* tl, void* cnt, void* loc, int n) { RUN(256, k_ftiles, 1, ids, tl, cnt, loc, n); LAUNCHED(); }
int q4_fgather(const void* x, const void* tl, const void* cnt, void* o, int max) { RUN(256, k_fgather, 8 * max, x, tl, cnt, o); LAUNCHED(); }
int q4_fexpert(int ty, int down, const void* tab, const void* x, const void* tl, const void* cnt, void* y, int max) {
    const uint b = (down ? FF : QD);
    switch (ty) {
#define X(t) case t: if (down) RUN(256, (k_fexpert<t, 8>), 8 * (max / 2), tab, x, tl, cnt, y, b / Ty<t>::weights); else RUN(256, (k_fexpert<t, 4>), 4 * (max / 2), tab, x, tl, cnt, y, b / Ty<t>::weights); break;
    X(IQ1_S) X(IQ1_M) X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) X(IQ3_XXS) X(IQ3_S) X(Q4_K) X(IQ4_XS)
#undef X
    default: snprintf(g_err, sizeof g_err, "q4_fexpert: type %d is not supported", ty); return 1; }
    LAUNCHED_AS(ty * 10 + down);
}
int q4_fact(const void* y, const void* tl, const void* cnt, void* h, void* hs, int max, int n) { if (n <= 8) RUN(256, k_fact<8>, max, y, tl, cnt, h, hs, false, n); else RUN(256, k_fact<16>, max, y, tl, cnt, h, hs, !tl && host_wide(n), n); LAUNCHED_AS(tl ? 1 : 2); }
int q4_fsum(const void* y, const void* loc, const void* wt, const void* sh, const void* sg, void* out, const void* hs, const void* hs1, void* inj, int n) { RUN(256, k_fsum, n, y, loc, wt, sh, sg, out, hs, hs1, inj); LAUNCHED(); }
}
