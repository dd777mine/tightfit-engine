// [tightfit-engine] Layer input: block mixing by depth, loop controller, norm. Vectors lie as [n][W].
#include "tf.h"

struct PrepJ { const float *query, *mq; const ushort *down, *gain, *forget; const float* nw; float* out; };
struct Prep { const float* st[4]; const float* bank[2]; const float* cur; float* ctl; PrepJ j[3]; int ns, nb, W, nj; };
static constexpr int CTL = 2 * D + 2 + 64;                     // controller scratch per input: m, g, two norms, h

// Norm, per-element scale, sums over 32
TIGHTFIT_FN void finish(const Prep& a, const PrepJ& p, float* m, float* red, float* all) {
    const int t = threadIdx.x, W = a.W, w = blockIdx.x % W; float v = 0; for (int i = 0; i < 9; i++) v += m[i] * m[i];
    v = 1.0f / sqrtf(reduce1<256>(red, v) / D + EPS);
    for (int i = 0; i < 9; i++) { const int e = t + i * 256; const float o = m[i] * v * p.nw[e]; p.out[e * W + w] = o; all[e] = o; }
    __syncthreads();
    if (t < D / 32) { float s = 0; for (int i = 0; i < 32; i++) s += all[t * 32 + i]; p.out[(D + t) * W + w] = s; }
}

// A group of 256 threads per pair (input j, token w); a thread walks elements t, t + 256, ...: 9 of them
__global__ void __launch_bounds__(256) k_prep(Prep a) {
    __shared__ float red[5 * 256]; __shared__ float all[D];
    const int t = threadIdx.x, w = blockIdx.x % a.W, W = a.W; const PrepJ& p = a.j[blockIdx.x / a.W];
    float m[9]; for (int i = 0; i < 9; i++) m[i] = a.cur[(t + i * 256) * W + w];
    if (p.query) {
        float s[5][9], e[5], z = 0, mx = -1e30f, v = 0; const int n = a.ns + 1;
        for (int k = 0; k < a.ns; k++) for (int i = 0; i < 9; i++) s[k][i] = a.st[k][(t + i * 256) * W + w];
        for (int i = 0; i < 9; i++) v += m[i] * m[i];
        v = 1.0f / sqrtf(reduce1<256>(red, v) / D + EPS); for (int i = 0; i < 9; i++) s[a.ns][i] = m[i] * v;
        for (int k = 0; k < n; k++) { e[k] = 0; for (int i = 0; i < 9; i++) e[k] += s[k][i] * p.query[t + i * 256]; }
        reduce<256, 5>(red, e, n);
        for (int k = 0; k < n; k++) { e[k] *= 1.0f / 48.0f; mx = fmaxf(mx, e[k]); }
        for (int k = 0; k < n; k++) { e[k] = expf(e[k] - mx); z += e[k]; }
        for (int i = 0; i < 9; i++) { m[i] = 0; for (int k = 0; k < n; k++) m[i] += e[k] / z * s[k][i]; }
    }
    if (a.nb) {                                                // message of the previous pass; the controller itself is in the next kernels
        float s[2][9], e[2] = {}, g[9], n[2] = {}; float* c = a.ctl + (size_t)(blockIdx.x / W) * CTL * W + w;
        for (int k = 0; k < 2; k++) for (int i = 0; i < 9; i++) { s[k][i] = a.bank[k][(t + i * 256) * W + w]; e[k] += s[k][i] * p.mq[t + i * 256]; }
        reduce<256, 2>(red, e); const float p1 = 1.0f / (1.0f + expf((e[0] - e[1]) / 48.0f));
        for (int i = 0; i < 9; i++) { g[i] = (1.0f - p1) * s[0][i] + p1 * s[1][i]; n[0] += m[i] * m[i]; n[1] += g[i] * g[i]; }
        reduce<256, 2>(red, n);
        for (int i = 0; i < 9; i++) { c[(t + i * 256) * W] = m[i]; c[(D + t + i * 256) * W] = g[i]; }
        if (t < 2) c[(2 * D + t) * W] = 1.0f / sqrtf(n[t] / D + EPS);
        return;
    }
    finish(a, p, m, red, all);
}
// Controller: h = down * [norm(m); norm(g)], 8 rows per group
__global__ void __launch_bounds__(256) k_down(Prep a) {
    __shared__ float red[8 * 256]; const int t = threadIdx.x, W = a.W, r = blockIdx.x % 8 * 8, w = blockIdx.x / 8 % W, j = blockIdx.x / 8 / W;
    float* c = a.ctl + (size_t)j * CTL * W + w; const float n0 = c[2 * D * W], n1 = c[(2 * D + 1) * W]; float m[9], g[9], h[8];
    for (int i = 0; i < 9; i++) { m[i] = c[(t + i * 256) * W] * n0; g[i] = c[(D + t + i * 256) * W] * n1; }
    for (int k = 0; k < 8; k++) { const ushort* d = a.j[j].down + (r + k) * 2 * D + t; float v = 0; for (int i = 0; i < 9; i++) v += bf(d[i * 256]) * m[i] + bf(d[D + i * 256]) * g[i]; h[k] = v; }
    reduce<256, 8>(red, h); if (t < 8) c[(2 * D + 2 + r + t) * W] = h[t];
}
// m += tanh(gain h) * g - tanh(forget h) * m; gain and forget lie transposed: [64][2304]
__global__ void __launch_bounds__(256) k_gain(Prep a) {
    const int W = a.W, e = blockIdx.x % 9 * 256 + threadIdx.x, w = blockIdx.x / 9 % W, j = blockIdx.x / 9 / W; const PrepJ& p = a.j[j];
    float* c = a.ctl + (size_t)j * CTL * W + w; const float* h = c + (2 * D + 2) * W; float x = 0, f = 0;
    for (int k = 0; k < 64; k++) { const float v = h[k * W]; x += bf(p.gain[k * D + e]) * v; f += bf(p.forget[k * D + e]) * v; }
    const float m = c[e * W]; c[e * W] = m + tanhf(x) * c[(D + e) * W] - tanhf(f) * m;
}
__global__ void __launch_bounds__(256) k_finish(Prep a) {
    __shared__ float red[256]; __shared__ float all[D]; const int W = a.W, w = blockIdx.x % W, j = blockIdx.x / W; const float* c = a.ctl + (size_t)j * CTL * W + w;
    float m[9]; for (int i = 0; i < 9; i++) m[i] = c[(threadIdx.x + i * 256) * W];
    finish(a, a.j[j], m, red, all);
}
// Normalized copy of the block
__global__ void __launch_bounds__(256) k_push(const float* x, float* y, int W) {
    __shared__ float red[256]; const int t = threadIdx.x, w = blockIdx.x; float m[9], v = 0;
    for (int i = 0; i < 9; i++) { m[i] = x[(t + i * 256) * W + w]; v += m[i] * m[i]; }
    v = 1.0f / sqrtf(reduce1<256>(red, v) / D + EPS); for (int i = 0; i < 9; i++) y[(t + i * 256) * W + w] = m[i] * v;
}
__global__ void k_copy(const uint* x, uint* y, uint n) { const uint i = blockIdx.x * 256 + threadIdx.x; if (i < n) y[i] = x[i]; }
// Index of the maximum over rows; logits 30 * tanh(x / 30) are monotonic, so argmax is taken before the soft cap
__global__ void __launch_bounds__(256) k_argmax(const float* y, int* out, int rows, int W) {
    __shared__ float red[256]; __shared__ int idx[256]; const int w = blockIdx.x, t = threadIdx.x; float b = -1e30f; int bi = 0;
    for (int i = t; i < rows; i += 256) { float v = y[(size_t)i * W + w]; if (v > b) { b = v; bi = i; } }
    red[t] = b; idx[t] = bi; __syncthreads();
    if (t == 0) { for (int i = 1; i < 256; i++) if (red[i] > b || (red[i] == b && idx[i] < bi)) { b = red[i]; bi = idx[i]; } out[w] = bi; }
}
extern "C" {
int tf_prep(const Prep* a) {
    const int n = a->W * a->nj; RUN(256, k_prep, n, *a);
    if (a->nb) { RUN(256, k_down, 8 * n, *a); RUN(256, k_gain, 9 * n, *a); RUN(256, k_finish, n, *a); }
    LAUNCHED();
}
int tf_push(const void* x, void* y, int W) { RUN(256, k_push, W, (const float*)x, (float*)y, W); LAUNCHED(); }
int tf_copy_dev(const void* x, void* y, int n) { RUN(256, k_copy, (n + 255) / 256, x, y, n); LAUNCHED(); }
int tf_argmax(const void* y, void* out, int rows, int W) { RUN(256, k_argmax, W, (const float*)y, (int*)out, rows, W); LAUNCHED(); }
}
