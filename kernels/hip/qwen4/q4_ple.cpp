// [tightfit-engine] Qwen4: n-gram insert before layer 1 and candidate choice at the end.
#include "q4.h"
namespace q4 {
// key [token][8192], value [token][2048] are FP16 raised LIFT times; res += value * gate; cin is the convolution input, normalized by streams
__global__ void __launch_bounds__(256) k_ple(float* __restrict__ res, const h1* key, const h1* val, const float* gk, const float* gq, const float* gc, h1* cin) {
    __shared__ float red[2 * HC * 256]; const int w = blockIdx.x, t = threadIdx.x; float n[2 * HC], g[HC], v[QD / 256], m = 0; for (int i = 0; i < QD / 256; i++) { v[i] = DROP * (float)val[rx(QD, t + i * 256, w)]; m += v[i] * v[i]; }
    for (int s = 0; s < HC; s++) { float a = 0, b = 0; for (int i = 0; i < QD / 256; i++) { const int e = s * QD + t + i * 256; const float k = DROP * (float)key[rx(HW, e, w)], q = res[rx(HW, e, w)]; a += k * k; b += q * q; } n[s] = a; n[HC + s] = b; } reduce<256, 2 * HC>(red, n);
    for (int s = 0; s < HC; s++) { float a = 0; for (int i = 0; i < QD / 256; i++) { const int e = s * QD + t + i * 256; a += DROP * (float)key[rx(HW, e, w)] * gk[e] * res[rx(HW, e, w)] * gq[e]; } g[s] = a; } reduce<256, HC>(red, g); m = reduce1<256>(red, m) / QD;
    for (int s = 0; s < HC; s++) {
        const float d = g[s] / sqrtf(n[s] / QD + QEPS) / sqrtf(n[HC + s] / QD + QEPS) / sqrtf((float)QD), a = sqrtf(fmaxf(fabsf(d), 1e-6f)), f = gate(d > 0 ? a : d < 0 ? -a : 0.0f), z = f / sqrtf(m * f * f + QEPS);
        for (int i = 0; i < QD / 256; i++) { const int e = s * QD + t + i * 256; res[rx(HW, e, w)] += v[i] * f; cin[rx(HW, e, w)] = (h1)(v[i] * z * gc[e]); }
    }
}
// Convolution over tokens t, t-3, t-6, t-9 and silu (or over tree ancestors tree_p)
TIGHTFIT_FN void pleconv(float* __restrict__ res, const h1* cin, const h1* ring, const h1* cw, int pos, uint64_t tree_p, int w) {
    for (int i = threadIdx.x; i < HW; i += 256) {
        float a = 0;
        if (!tree_p) {
            for (int k = 0; k < 4; k++) { const int v = w - (3 - k) * 3; a += (float)cw[i * 4 + k] * (float)(v < 0 ? ring[rx(HW, i, (pos + v) & (RG - 1))] : cin[rx(HW, i, v)]); }
        } else {
            for (int k = 0; k < 4; k++) {
                int node = w, step = (3 - k) * 3, left = 0;
                while (step > 0 && node >= 0) { node = (int)(tree_p >> (node * 4) & 15) - 1; step--; if (node < 0) left = step + 1; }
                a += (float)cw[i * 4 + k] * (float)(node < 0 ? ring[rx(HW, i, (pos - left) & (RG - 1))] : cin[rx(HW, i, node)]);
            }
        }
        res[rx(HW, i, w)] += silu(a);
    }
}
__global__ void __launch_bounds__(256) k_pleconv(float* __restrict__ res, const h1* cin, const h1* ring, const h1* cw, int pos, uint64_t tree_p) { pleconv(res, cin, ring, cw, pos, tree_p, blockIdx.x); }
// [tightfit-engine] Multi-agent batch: n-gram convolution of tiles, history from the ring of its agent (rings[slot]); then the ring is refilled
__global__ void __launch_bounds__(256) k_mpleconv(const MTile* tt, h1* const* rings, float* __restrict__ res, const h1* cin, const h1* cw) {
    const MTile& t = tt[blockIdx.x / TW]; const int w = blockIdx.x % TW; if (w >= t.n) return;
    pleconv(res + (size_t)t.off * HW, cin + (size_t)t.off * HW, rings[t.slot], cw, t.pos, t.tree_p, w);
}
__global__ void __launch_bounds__(256) k_mring_ple(const MTile* tt, h1* const* rings, const h1* cin) {
    const MTile& t = tt[blockIdx.x / TW]; const int w = blockIdx.x % TW; if (w >= t.n) return; h1* ring = rings[t.slot]; const h1* y = cin + (size_t)t.off * HW;
    for (int i = threadIdx.x; i < HW; i += 256) ring[rx(HW, i, (t.pos + w) & (RG - 1))] = y[rx(HW, i, w)];
}
// [tightfit-engine] The usual input [token][n_in] -> matrix tiles: narrow [tile][n_in + n_in / 32][16] (q4_prep adds the sums) or wide [128 tokens][n_in][128]
__global__ void __launch_bounds__(256) k_tpack(const h1* x, h1* o, int n_in, int wide) {
    const int per = (n_in + 255) / 256, w = blockIdx.x / per, e = blockIdx.x % per * 256 + threadIdx.x; if (e >= n_in) return;
    o[wide ? ((size_t)(w >> 7) * n_in + e) * 128 + (w & 127) : ((size_t)(w >> 4) * (n_in + n_in / 32) + e) * 16 + (w & 15)] = x[rx(n_in, e, w)];
}
__global__ void __launch_bounds__(256) k_compact_ring(h1* ring, int cols, int pos, int ok, uint64_t map) {
    for (int j = 1; j < ok; j++) {
        const int src = (int)(map >> (j * 4) & 15), r_s = (pos + src) & (RG - 1), r_d = (pos + j) & (RG - 1);
        for (int i = threadIdx.x; i < cols; i += 256) ring[rx(cols, i, r_d)] = ring[rx(cols, i, r_s)];
    }
}
__global__ void __launch_bounds__(256) k_compact_taps(h1* taps, int cols, int ok, uint64_t map) {
    for (int j = 1; j < ok; j++) {
        const int src = (int)(map >> (j * 4) & 15);
        for (int i = threadIdx.x; i < cols; i += 256) taps[(size_t)j * cols + i] = taps[(size_t)src * cols + i];
    }
}
// Best logits. The k-th largest maximum of a chunk of 1024 logits is the threshold: at least k numbers are above it, and all k best are among them.
// Output: [token][1024] pairs, the zeroth is how many were found, then (number, logit) unordered; the CPU orders them
static constexpr int TLIST = 1024;
__global__ void __launch_bounds__(256) k_tmax(const h1* y, float* mx, int rows, int vocab, int nc) {
    __shared__ float red[256]; const int w = blockIdx.x / nc, c = blockIdx.x % nc; float m = -1e30f; for (int i = 0; i < 4; i++) { const int r = c * 1024 + i * 256 + threadIdx.x; if (r < vocab) m = fmaxf(m, (float)y[rx(rows, r, w)]); }
    reduce<256, 1, true>(red, &m); if (!threadIdx.x) mx[w * 256 + c] = m;
}
__global__ void __launch_bounds__(256) k_tthr(const float* mx, float* thr, int2* o, int nc, int k) {
    __shared__ float v[256]; const int t = threadIdx.x, w = blockIdx.x; const float x = t < nc ? mx[w * 256 + t] : -1e30f; v[t] = x; __syncthreads(); if (t >= nc) return;
    int r = 0; for (int i = 0; i < nc; i++) r += v[i] > x || (v[i] == x && i < t); if (r == k - 1) thr[w] = x; if (!t) o[w * TLIST] = make_int2(0, 0);
}
__global__ void __launch_bounds__(256) k_tlist(const h1* y, const float* thr, int2* o, int rows, int vocab, int nc) {
    const int w = blockIdx.x / nc, c = blockIdx.x % nc; const float m = thr[w]; int2* d = o + w * TLIST;
    for (int i = 0; i < 4; i++) { const int r = c * 1024 + i * 256 + threadIdx.x; if (r >= vocab) return; const float v = (float)y[rx(rows, r, w)]; if (v >= m) { const int at = atomicAdd(&d->x, 1) + 1; if (at < TLIST) d[at] = make_int2(r, __float_as_int(DROP * v)); } }
}
}
using namespace q4;
extern "C" {
int q4_ple(void* res, const void* key, const void* val, const void* gk, const void* gq, const void* gc, void* cin, int n) { RUN(256, k_ple, n, res, key, val, gk, gq, gc, cin); LAUNCHED(); }
int q4_pleconv(void* res, const void* cin, const void* ring, const void* cw, int pos, int n, uint64_t tree_p) { RUN(256, k_pleconv, n, res, cin, ring, cw, pos, tree_p); LAUNCHED(); }
int q4_mpleconv(const void* tt, const void* rings, void* res, const void* cin, const void* cw, int nt) { RUN(256, k_mpleconv, nt * TW, (const MTile*)tt, (h1* const*)rings, (float*)res, (const h1*)cin, (const h1*)cw); LAUNCHED(); }
int q4_mring_ple(const void* tt, const void* rings, const void* cin, int nt) { RUN(256, k_mring_ple, nt * TW, (const MTile*)tt, (h1* const*)rings, (const h1*)cin); LAUNCHED(); }
int q4_tpack(const void* x, void* o, int n_in, int n, int wide) { RUN(256, k_tpack, n * ((n_in + 255) / 256), (const h1*)x, (h1*)o, n_in, wide); LAUNCHED(); }
int q4_compact_ring(void* ring, int cols, int pos, int ok, uint64_t map) { RUN(256, k_compact_ring, 1, ring, cols, pos, ok, map); LAUNCHED(); }
int q4_compact_taps(void* taps, int cols, int ok, uint64_t map) { RUN(256, k_compact_taps, 1, taps, cols, ok, map); LAUNCHED(); }
int q4_topk(const void* y, void* o, int rows, int vocab, int k, int n) { const int nc = (vocab + 1023) / 1024; float *mx = (float*)((int2*)o + n * TLIST), *thr = mx + n * 256; RUN(256, k_tmax, nc * n, y, mx, rows, vocab, nc); RUN(256, k_tthr, n, mx, thr, o, nc, k); RUN(256, k_tlist, nc * n, y, thr, o, rows, vocab, nc); LAUNCHED(); }
}
