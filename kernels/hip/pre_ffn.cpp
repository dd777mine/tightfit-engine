// [tightfit-engine] Prompt: experts. Tokens are gathered by expert into tiles of up to 16, each tile is one multiplication with on-the-fly unpacking.
#include "pre_gemm.h"

struct Tile { int expert, users, first, pairs, tok[TW]; };  // first, pairs: number of the first pair of the expert and how many there are
// logits: [token][128]; ids, wt: [token][8]
__global__ void __launch_bounds__(128) k_proute(const float* logits, const float* bias, int* ids, float* wt) {
    __shared__ float s[128]; const int t = threadIdx.x, w = blockIdx.x; const float p = sigm(logits[rx(NEXP, t, w)]), b = p + bias[t];
    s[t] = b; __syncthreads(); int rank = 0; for (int i = 0; i < NEXP; i++) { const float o = s[i]; rank += o > b || (o == b && i < t); }
    __syncthreads(); const float sum = reduce1<128>(s, rank < TOPK ? p : 0.0f);
    if (rank < TOPK) { ids[w * TOPK + rank] = t; wt[w * TOPK + rank] = p / (sum + 1e-20f) * 8.0f; }
}
// Tiles go in pairs (32 places), the second may have no tokens. cnt is the number of tiles; loc[token][8] = tile << 8 | place. Places are handed out atomically: token order inside an expert does not affect the result
__global__ void __launch_bounds__(256) k_ptiles(const int* ids, Tile* tl, int* cnt, int* loc, int n) {
    __shared__ int c[128], u0[128], at[128]; const int t = threadIdx.x, N = n * TOPK; if (t < NEXP) c[t] = at[t] = 0; __syncthreads();
    for (int i = t; i < N; i += 256) atomicAdd(&c[ids[i]], 1);
    __syncthreads();
    if (t < NEXP) {
        int u = 0, all = 0; for (int i = 0; i < NEXP; i++) { const int k = (c[i] + 2 * TW - 1) / (2 * TW) * 2; all += k; u += i < t ? k : 0; }
        const int m = (c[t] + 2 * TW - 1) / (2 * TW) * 2; u0[t] = u; if (t == 0) *cnt = all;
        for (int j = 0; j < m; j++) { tl[u + j].expert = t; tl[u + j].users = max(0, min(c[t] - j * TW, TW)); tl[u + j].first = u / 2; tl[u + j].pairs = m / 2; }
    }
    __syncthreads();
    for (int i = t; i < N; i += 256) { const int e = ids[i], k = atomicAdd(&at[e], 1), u = u0[e] + (k >> 4); tl[u].tok[k & 15] = i / TOPK; loc[i] = u << 8 | (k & 15); }
}
// Tile inputs in a row: [tile][2304 + 72][16]
__global__ void __launch_bounds__(256) k_pgather(const h1* x, const Tile* tl, const int* cnt, h1* o) {
    const int u = blockIdx.x / 10, i = blockIdx.x % 10 * 256 + threadIdx.x; if (u >= *cnt || i >= XN) return; const Tile& t = tl[u]; const int users = t.users; if (!users) return; h1 v[TW];
    #pragma unroll
    for (int s = 0; s < TW; s++) v[s] = x[rx(XN, i, t.tok[s < users ? s : 0])];
    h2* d = (h2*)(o + ((size_t)u * XN + i) * TW); for (int s = 0; s < HT; s++) d[s] = (h2){v[2 * s], v[2 * s + 1]};
}
// Group order: expert, inside it a part of the rows, inside that the tile pairs. Expert inputs and the weights of a row part fit in L2 together
template <int T> __global__ void __launch_bounds__(256) GEMM_REGS k_pexpert(const uint* __restrict__ m, const h1* __restrict__ x, const Tile* __restrict__ tl, const int* __restrict__ cnt, h1* __restrict__ y, uint blocks) {
    __shared__ __align__(16) uint lut[pwords<T> ? pwords<T> : 1]; const int near = blockIdx.x / 9 * 2; if (near >= *cnt) return; const int s = tl[near].first, np = tl[near].pairs, j = blockIdx.x - s * 9, u = (s + j % np) * 2, r = j / np * 256 + threadIdx.x; pbook_init<T>(lut);
    const int N = blocks * Ty<T>::weights, n0 = tl[u].users, n1 = tl[u + 1].users; const uint* b = m + ((size_t)tl[u].expert * 36 + (r >> 6)) * group_words<T>(blocks);
    const size_t step = (size_t)(N + N / 32) * HT; const h2* xb = (const h2*)x + u * step; const h1* zb = (const h1*)xb + (size_t)N * TW; h2 a[2 * HT] = {};
    if (n1 > 8) row_tiles<T, 2, 16>(b, r & 63, blocks, lut, xb, zb, step, a); else if (n1) row_tiles<T, 2, 8>(b, r & 63, blocks, lut, xb, zb, step, a);
    else if (n0 > 8) row_tiles<T, 1, 16>(b, r & 63, blocks, lut, xb, zb, step, a); else if (n0 > 4) row_tiles<T, 1, 8>(b, r & 63, blocks, lut, xb, zb, step, a); else row_tiles<T, 1, 4>(b, r & 63, blocks, lut, xb, zb, step, a);
    // Indices are constants: otherwise array a moves from registers to memory
    #pragma unroll
    for (int w = 0; w < 2 * TW; w++) if (w < n0 + n1) y[rx(D, r, u * TW + w)] = a[w / 2][w & 1];
}
// Through one exponential per input: tanh(a / 4) = (t - 1) / (t + 1), sigmoid(a) = t2 / (t2 + 1), where t = exp(a / 2)
TIGHTFIT_FN float act(float a, float b) {
    const float t = __expf(fminf(fmaxf(a, -60.0f), 60.0f) * 0.5f), t2 = t * t, u = __expf(fminf(fmaxf(b, -500.0f), 500.0f) * 0.08f);
    return 100.0f * (t - 1.0f) * t2 * (u - 1.0f) * __builtin_amdgcn_rcpf((t + 1.0f) * (t2 + 1.0f)) * __builtin_amdgcn_rcpf(u + 1.0f);
}
// h = 4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25): rows 0..1151 are g, then u. h: [tile][1152 + 36][16] FP16
__global__ void __launch_bounds__(128) k_pact(const h1* y, const Tile* tl, const int* cnt, h1* h) {
    __shared__ float s[128 * TW]; const int u = blockIdx.x / 9, part = blockIdx.x % 9, t = threadIdx.x, e = part * 128 + t; if (u >= *cnt || !tl[u].users) return;
    const h1* g = y + (size_t)u * D * TW; h1* o = h + (size_t)u * (1152 + 36) * TW;
    for (int w = 0; w < TW; w++) { const float v = act(DROP * (float)g[w * D + e], DROP * (float)g[w * D + 1152 + e]); o[e * TW + w] = (h1)v; s[t * TW + w] = v; }
    __syncthreads(); if (t < 4 * TW) { const int w = t & 15, k = t >> 4; float z = 0; for (int i = 0; i < 32; i++) z += s[(k * 32 + i) * TW + w]; o[(1152 + part * 4 + k) * TW + w] = (h1)z; }
}
// Output convolution of attention (loc = 0) or experts, and the residual. Group = 256 channels x 64 tokens in a row; the new state goes to tmp
__global__ void __launch_bounds__(256) k_pconv(const h1* x, const int* loc, const float* wt, const float* cw, const float* hist, float* tmp, const float* res, float* out, int n) {
    const int c = blockIdx.x % 9 * 256 + threadIdx.x, w0 = blockIdx.x / 9 * 64, w1 = min(w0 + 64, n); const float c0 = cw[c * 4 + 3], c1 = cw[c * 4 + 2], c2 = cw[c * 4 + 1], c3 = cw[c * 4];
    auto val = [&](int w) {
        if (w < 0) return hist[c * 3 - 1 - w]; if (!loc) return DROP * (float)x[rx(D, c, w)]; float y[TOPK], v = 0;
        #pragma unroll
        for (int r = 0; r < TOPK; r++) { const int l = loc[w * TOPK + r]; y[r] = (float)x[rx(D, c, (l >> 8) * TW + (l & 255))]; }
        for (int r = 0; r < TOPK; r++) v += wt[w * TOPK + r] * y[r];
        return v * DROP;
    };
    float p1 = val(w0 - 1), p2 = val(w0 - 2), p3 = val(w0 - 3);
    for (int w = w0; w < w1; w++) { const float v = val(w), y = (v + c0 * v + c1 * p1 + c2 * p2 + c3 * p3) * 0.4472135955f; p3 = p2; p2 = p1; p1 = v; out[rx(D, c, w)] = y + (res ? res[rx(D, c, w)] : 0.0f); }
    if (w1 == n) { tmp[c * 3] = p1; tmp[c * 3 + 1] = p2; tmp[c * 3 + 2] = p3; }
}
extern "C" {
int tf_proute(const void* logits, const void* bias, void* ids, void* wt, int n) { RUN(128, k_proute, n, logits, bias, ids, wt); LAUNCHED(); }
int tf_ptiles(const void* ids, void* tl, void* cnt, void* loc, int n) { RUN(256, k_ptiles, 1, ids, tl, cnt, loc, n); LAUNCHED(); }
// max is the upper bound of the number of tiles; extra groups exit at once
int tf_pgather(const void* x, const void* tl, const void* cnt, void* o, int max) { RUN(256, k_pgather, 10 * max, x, tl, cnt, o); LAUNCHED(); }
int tf_pexpert(int ty, const void* m, const void* x, const void* tl, const void* cnt, void* y, int n_in, int max) {
    switch (ty) {
#define X(t) case t: RUN(256, k_pexpert<t>, 9 * (max / 2), m, x, tl, cnt, y, n_in / Ty<t>::weights); break;
    X(IQ1_S) X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) X(IQ3_XXS) X(IQ3_S) X(Q2_0) X(IQ4_NL)
#undef X
    default: snprintf(g_err, sizeof g_err, "tf_pexpert: type %d is not supported", ty); return 1; }
    LAUNCHED_AS(ty);
}
int tf_pact(const void* y, const void* tl, const void* cnt, void* h, int max) { RUN(128, k_pact, 9 * max, y, tl, cnt, h); LAUNCHED(); }
int tf_pconv(const void* x, const void* loc, const void* wt, const void* cw, void* hist, void* tmp, const void* res, void* out, int n) {
    RUN(256, k_pconv, 9 * ((n + 63) / 64), x, loc, wt, cw, hist, tmp, res, out, n); if (aql_label(__func__, 0)) return 1;
    return tf_copy_dev(tmp, hist, D * 3);
}
}
