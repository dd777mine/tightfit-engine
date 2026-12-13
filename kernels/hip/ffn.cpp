// [tightfit-engine] Experts: top-8 choice, grouping tokens by expert, multiplications, gathering. All on the GPU, without returning to the CPU.
#include "rows.h"

struct Unit { int expert; uint mask; };                        // mask: which tokens of the batch chose this expert
// A group per token: the rank of each expert is found by comparing with all. ids, wt: [W][8]
__global__ void __launch_bounds__(128) k_route(const float* logits, const float* bias, int* ids, float* wt, int W) {
    __shared__ float s[128]; const int t = threadIdx.x, w = blockIdx.x; const float p = sigm(logits[t * W + w]), b = p + bias[t];
    s[t] = b; __syncthreads();
    int rank = 0; for (int i = 0; i < NEXP; i++) { const float o = s[i]; rank += o > b || (o == b && i < t); }
    __syncthreads(); const float sum = reduce1<128>(s, rank < TOPK ? p : 0.0f);
    if (rank < TOPK) { ids[w * TOPK + rank] = t; wt[w * TOPK + rank] = p / (sum + 1e-20f) * 8.0f; }
}
// units[0..n) are the unique experts of the batch, n; loc[w][r] = number << 8 | token place inside
__global__ void __launch_bounds__(128) k_units(const int* ids, Unit* units, int* n, int* loc, int W) {
    __shared__ uint m[128]; const int t = threadIdx.x; uint mask = 0;
    for (int i = 0; i < W * TOPK; i++) if (ids[i] == t) mask |= 1u << i / TOPK;
    m[t] = mask; __syncthreads();
    int u = 0, all = 0; for (int i = 0; i < NEXP; i++) { const int k = m[i] != 0; all += k; u += k && i < t; }
    if (mask) { units[u] = {t, mask}; for (int i = 0; i < W * TOPK; i++) if (ids[i] == t) loc[i] = u << 8 | __popc(mask & ((1u << i / TOPK) - 1)); }
    if (t == 0) *n = all;
}
// Expert matrix [2304 rows][n_in]. gate_up takes x [n_in][W] by the columns of its tokens, down takes its own h [number][n_in + sums][W] in a row
template <int T, int W, bool DOWN> __global__ void __launch_bounds__(256) k_expert(const uint* __restrict__ m, const float* __restrict__ x, const Unit* __restrict__ units, const int* __restrict__ n, float* __restrict__ y, uint blocks) {
    __shared__ uint lut[Book<T>::words ? Book<T>::words : 1]; const int u = blockIdx.x / 9, r = (blockIdx.x % 9) * 256 + threadIdx.x; if (u >= *n) return;
    book_init<T>(lut); const Unit un = units[u]; const int N = blocks * Ty<T>::weights, users = __popc(un.mask);
    const uint* base = m + ((size_t)un.expert * 36 + (r >> 6)) * group_words<T>(blocks); const float* xb = DOWN ? x + (size_t)u * (N + N / 32) * W : x; const float* zb = xb + (size_t)N * W;
    int col[W]; { uint b = un.mask; for (int i = 0; i < W; i++) { col[i] = DOWN ? (i < users ? i : 0) : (b ? __ffs(b) - 1 : col[0]); b &= b - 1; } }
    float a[W] = {}; auto at = [&](int w) { return W == 1 ? 0 : col[w]; };
    if (users == 1) row_mul<T, 1, false, F32M, W>(base, r & 63, blocks, lut, xb, zb, a, 0, ~0u, at);
    if constexpr (W >= 2) if (users == 2) row_mul<T, 2, false, F32M, W>(base, r & 63, blocks, lut, xb, zb, a, 0, ~0u, at);
    if constexpr (W >= 4) if (users == 3 || users == 4) row_mul<T, 4, false, F32M, W>(base, r & 63, blocks, lut, xb, zb, a, 0, ~0u, at);
    float* o = y + ((size_t)u * D + r) * W; for (int w = 0; w < users; w++) o[w] = a[w];
}
// h = 4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25): rows 0..1151 are g, then u
__global__ void __launch_bounds__(128) k_act(const float* y, const int* n, float* h, int W) {
    __shared__ float s[128]; const int u = blockIdx.x / 9, part = blockIdx.x % 9, t = threadIdx.x; if (u >= *n) return;
    const float* g = y + (size_t)u * D * W; float* o = h + (size_t)u * (1152 + 36) * W; const int e = part * 128 + t;
    for (int w = 0; w < W; w++) {
        const float a = g[e * W + w], b = g[(1152 + e) * W + w], v = 4.0f * tanhf(a * 0.25f) * sigm(a) * (25.0f * tanhf(b * 0.04f)); o[e * W + w] = v; s[t] = v; __syncthreads();
        if (t < 4) { float z = 0; for (int i = 0; i < 32; i++) z += s[t * 32 + i]; o[(1152 + part * 4 + t) * W + w] = z; } __syncthreads();
    }
}
// Output convolution of attention (loc = 0) or experts, then the residual. A thread per channel, tokens in order. conv is the convolution output before the residual
__global__ void __launch_bounds__(256) k_conv(const float* x, const int* loc, const float* wt, const float* cw, float* hist, const float* res, float* out, int W) {
    const int c = blockIdx.x * 256 + threadIdx.x; float p1 = hist[c * 3], p2 = hist[c * 3 + 1], p3 = hist[c * 3 + 2]; const float w0 = cw[c * 4 + 3], w1 = cw[c * 4 + 2], w2 = cw[c * 4 + 1], w3 = cw[c * 4];
    for (int w = 0; w < W; w++) {
        float v = 0; if (loc) for (int r = 0; r < TOPK; r++) { const int l = loc[w * TOPK + r]; v += wt[w * TOPK + r] * x[((size_t)(l >> 8) * D + c) * W + (l & 255)]; } else v = x[c * W + w];
        const float y = (v + w0 * v + w1 * p1 + w2 * p2 + w3 * p3) * 0.4472135955f; p3 = p2; p2 = p1; p1 = v;
        out[c * W + w] = y + (res ? res[c * W + w] : 0.0f);
    }
    hist[c * 3] = p1; hist[c * 3 + 1] = p2; hist[c * 3 + 2] = p3;
}
template <int T, bool DOWN> static int launch(int W, const void* m, const void* x, const void* units, const void* n, void* y) {
    const uint blocks = (DOWN ? 1152 : D) / Ty<T>::weights;
    switch (W) {
#define X(w) case w: RUN(256, (k_expert<T, w, DOWN>), 9 * TOPK * w, (const uint*)m, (const float*)x, (const Unit*)units, (const int*)n, (float*)y, blocks); return 0;
    X(1) X(2) X(4)
#undef X
    default: snprintf(g_err, sizeof g_err, "tf_expert: width %d", W); return 1; }
}
extern "C" {
int tf_route(const void* logits, const void* bias, void* ids, void* wt, int W) { RUN(128, k_route, W, (const float*)logits, (const float*)bias, (int*)ids, (float*)wt, W); LAUNCHED(); }
int tf_units(const void* ids, void* units, void* n, void* loc, int W) { RUN(128, k_units, 1, (const int*)ids, (Unit*)units, (int*)n, (int*)loc, W); LAUNCHED(); }
int tf_expert(int ty, int W, const void* m, const void* x, const void* units, const void* n, void* y) {
    int e = 0;
    switch (ty) {
#define X(t) case t: e = launch<t, false>(W, m, x, units, n, y); break;
    X(IQ1_S) X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) X(IQ3_XXS) X(IQ3_S)
#undef X
    case Q2_0: e = launch<Q2_0, true>(W, m, x, units, n, y); break;
    case IQ4_NL: e = launch<IQ4_NL, true>(W, m, x, units, n, y); break;
    default: snprintf(g_err, sizeof g_err, "tf_expert: type %d is not supported", ty); return 1; }
    if (e) return 1;
    LAUNCHED_AS(ty);
}
int tf_act(const void* y, const void* n, void* h, int W) { RUN(128, k_act, 9 * TOPK * W, (const float*)y, (const int*)n, (float*)h, W); LAUNCHED(); }
int tf_conv(const void* x, const void* loc, const void* wt, const void* cw, void* hist, const void* res, void* out, int W) { RUN(256, k_conv, 9, (const float*)x, (const int*)loc, (const float*)wt, (const float*)cw, (float*)hist, (const float*)res, (float*)out, W); LAUNCHED(); }
}
