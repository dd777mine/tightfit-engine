// [tightfit-engine] DFlash2 drafter: 5 layers, a batch of the anchor and masks (up to 8 tokens), window 2048. The reference is llama.cpp src/models/dflash.cpp and dflash2.cpp.
// The multiplication input is one tile [n + n / 32][16] FP16. KV cells: the first 64 are the tokens of the batch itself, then a ring of 2048 positions.
// K: [kv][128 coordinates][CELLS], V: [kv][CELLS][128], both FP16; V is raised LIFT times.
#include "q4.h"
namespace q4 {
static constexpr int DW = 2048, CELLS = DW + 64, DN = 8, DF = 6144, DG = 128, DH = 16;
static constexpr float GAIN = 16.0f;                                         // inputs of the o and down matrices are divided by GAIN: the output of the last layers exceeds the FP16 / LIFT limit
struct Draft {
    float* res; h1* nt; float* nf;                                          // residual [token][2048]; normalized input as a tile and float [token][2048]
    h1* dy; const float* base; h1* x;                                       // dynamic convolution weights [token][512], constant ones [side][shift][2048]; input of the next multiplication
    const h1 *q, *kv;                                                       // [token][2048], [token][512 = 2 k, 2 v]
    const float *qg, *kg, *rope;                                            // head norms; rope [position][cos 64, sin 64]
    h1 *K, *V; float *qt, *sc;                                              // queries [head][128][8], scores [head][cell][8]
    int n, pos, cells;                                                      // pos is the anchor place, cells the occupied cells including the first 64
};
// Convolution over two neighbouring tokens of the batch; side: 0 before the block, 1 after
TIGHTFIT_FN float dconv(const Draft& a, int side, int c, int w, float now, float prev) {
    const h1* d = a.dy + (size_t)w * 512 + side * 2 * DG + c / 16; const float* b = a.base + (size_t)side * 2 * QD + c; return (DROP * (float)d[0] + b[0]) * now + ((w & 7) ? (DROP * (float)d[DG] + b[QD]) * prev : 0.0f);
}
// Residual += convolution of the previous block output (there may be no out), then RMS norm
__global__ void __launch_bounds__(256) k_dstep(Draft a, const h1* out, const float* g) {
    __shared__ float red[256]; const int w = blockIdx.x, t = threadIdx.x; float v[QD / 256], z = 0;
    for (int i = 0; i < QD / 256; i++) { const int c = t + i * 256; float r = a.res[rx(QD, c, w)]; if (out) { r += dconv(a, 1, c, w, GAIN * DROP * (float)out[rx(QD, c, w)], (w & 7) ? GAIN * DROP * (float)out[rx(QD, c, w - 1)] : 0.0f); a.res[rx(QD, c, w)] = r; } v[i] = r; z += r * r; }
    z = 1.0f / sqrtf(reduce1<256>(red, z) / QD + QEPS); for (int i = 0; i < QD / 256; i++) { const int c = t + i * 256; const float y = v[i] * z * g[c]; a.nf[rx(QD, c, w)] = y; a.nt[tx(QX, c, w)] = (h1)y; }
}
// Convolution before the block: multiplication input as a tile
__global__ void __launch_bounds__(256) k_dpre(Draft a) { for (int c = threadIdx.x; c < QD; c += 256) { const int w = blockIdx.x; a.x[tx(QX, c, w)] = (h1)dconv(a, 0, c, w, a.nf[rx(QD, c, w)], (w & 7) ? a.nf[rx(QD, c, w - 1)] : 0.0f); } }
// Head norm and RoPE over all 128 coordinates
TIGHTFIT_FN float head(float* red, float v, const float* g, const float* rope) { const int t = threadIdx.x & 127; v *= g[t] / sqrtf(reduce1<128>(red, v * v) / 128.0f + QEPS); red[t] = v; __syncthreads(); const float o = red[t ^ 64], c = rope[t & 63], s = rope[64 + (t & 63)]; return t < 64 ? v * c - o * s : v * c + o * s; }
// Groups: 16 query heads, then 2 K and V heads of the batch
// Agent batch: each has its own block of 8 tokens with its own K, V, qt, sc; base is the block place in the shared buffers
struct DraftM { Draft a; int base, pad; };
struct DraftK { Draft a; int n, row[16], pad; };                        // which rows of the main model batch to write into the drafter KV
TIGHTFIT_FN void dqk(const Draft& a, float* red, int w, int base, int h) {
    const int t = threadIdx.x; const float* r = a.rope + (size_t)(a.pos + w) * 128;
    if (h < DH) { a.qt[((size_t)h * 128 + t) * DN + w] = head(red, DROP * (float)a.q[rx(QD, h * 128 + t, base + w)], a.qg, r) * 0.08838834764831845f; return; }
    const int k = h - DH; a.K[((size_t)k * 128 + t) * CELLS + w] = (h1)head(red, DROP * (float)a.kv[rx(512, k * 128 + t, base + w)], a.kg, r); a.V[((size_t)k * CELLS + w) * 128 + t] = a.kv[rx(512, 256 + k * 128 + t, base + w)];
}
__global__ void __launch_bounds__(128) k_dqk(Draft a) { __shared__ float red[128]; dqk(a, red, blockIdx.x / (DH + 2), 0, blockIdx.x % (DH + 2)); }
__global__ void __launch_bounds__(128) k_mdqk(const DraftM* tab) { __shared__ float red[128]; const int b = blockIdx.x / (DH + 2); const DraftM& m = tab[b / 8]; dqk(m.a, red, b % 8, m.base, blockIdx.x % (DH + 2)); }
// Group: a head and 256 cells
TIGHTFIT_FN void dscore(const Draft& a, int h, int c) {
    if (c >= a.cells) return; const h1* k = a.K + (size_t)(h >> 3) * 128 * CELLS + c; cfl* q = (cfl*)(a.qt + (size_t)h * 128 * DN); float s[DN] = {};
    #pragma nounroll
    for (int i = 0; i < 128; i += 4) { h1 v[4]; for (int j = 0; j < 4; j++) v[j] = k[(i + j) * CELLS]; for (int j = 0; j < 4; j++) for (int w = 0; w < DN; w++) s[w] += (float)v[j] * q[(i + j) * DN + w]; }
    const int r = c - 64; for (int w = 0; w < DN; w++) {
        bool ok; if (c < 64) ok = c < a.n && c <= w; else { const int p = r < a.pos ? r + (a.pos - 1 - r) / DW * DW : -1; ok = p >= 0 && p > a.pos + w - DW; }
        a.sc[((size_t)h * CELLS + c) * DN + w] = ok ? s[w] : -1e30f;
    }
}
__global__ void __launch_bounds__(256) FEW k_dscore(Draft a) { const int part = (a.cells + 255) / 256; dscore(a, blockIdx.x / part, blockIdx.x % part * 256 + threadIdx.x); }
__global__ void __launch_bounds__(256) FEW k_mdscore(const DraftM* tab, int part) { const DraftM& m = tab[blockIdx.x / (DH * part)]; dscore(m.a, blockIdx.x % (DH * part) / part, blockIdx.x % part * 256 + threadIdx.x); }
TIGHTFIT_FN void dsoft(const Draft& a, float* red, int h) {
    float m[DN], z[DN]; float* s = a.sc + (size_t)h * CELLS * DN; for (int w = 0; w < DN; w++) { m[w] = -1e30f; z[w] = 0; }
    for (int c = threadIdx.x; c < a.cells; c += 256) for (int w = 0; w < DN; w++) m[w] = fmaxf(m[w], s[c * DN + w]);
    reduce<256, DN, true>(red, m); for (int c = threadIdx.x; c < a.cells; c += 256) for (int w = 0; w < DN; w++) z[w] += __expf(s[c * DN + w] - m[w]);
    reduce<256, DN>(red, z); for (int c = threadIdx.x; c < a.cells; c += 256) for (int w = 0; w < DN; w++) s[c * DN + w] = __expf(s[c * DN + w] - m[w]) / z[w];
}
__global__ void __launch_bounds__(256) k_dsoft(Draft a) { __shared__ float red[DN * 256]; dsoft(a, red, blockIdx.x); }
__global__ void __launch_bounds__(256) k_mdsoft(const DraftM* tab) { __shared__ float red[DN * 256]; dsoft(tab[blockIdx.x / DH].a, red, blockIdx.x % DH); }
// Group: a head; the wave walks 64 coordinates and half of the cells
TIGHTFIT_FN void dvalue(const Draft& a, float* red, int h, int base) {
    const int t = threadIdx.x & 127, half = __builtin_amdgcn_readfirstlane(threadIdx.x >> 7), mid = a.cells / 128 * 64; const h1* v = a.V + (size_t)(h >> 3) * CELLS * 128 + t; cfl* s = (cfl*)(a.sc + (size_t)h * CELLS * DN); float o[DN] = {};
    #pragma nounroll
    for (int c = half ? mid : 0, e = half ? a.cells : mid; c < e; c += 4) { h1 x[4]; for (int j = 0; j < 4; j++) x[j] = v[(c + j) * 128]; for (int j = 0; j < 4; j++) for (int w = 0; w < DN; w++) o[w] += (float)x[j] * s[(c + j) * DN + w]; }
    if (half) for (int w = 0; w < DN; w++) red[w * 128 + t] = o[w];
    __syncthreads(); if (!half) for (int w = 0; w < a.n; w++) a.x[tx(QX, h * 128 + t, base + w)] = (h1)(DROP / GAIN * (o[w] + red[w * 128 + t]));
}
__global__ void __launch_bounds__(256) k_dvalue(Draft a) { __shared__ float red[DN * 128]; dvalue(a, red, blockIdx.x, 0); }
__global__ void __launch_bounds__(256) k_mdvalue(const DraftM* tab) { __shared__ float red[DN * 128]; const DraftM& m = tab[blockIdx.x / DH]; dvalue(m.a, red, blockIdx.x % DH, m.base); }
// SwiGLU: gate and up in a row, [token][12288]
__global__ void __launch_bounds__(256) k_dact(const h1* y, h1* o) { for (int i = threadIdx.x; i < DF; i += 256) { const int w = blockIdx.x; o[tx(DF + DF / 32, i, w)] = (h1)(silu(DROP * (float)y[rx(2 * DF, i, w)]) * (DROP / GAIN) * (float)y[rx(2 * DF, DF + i, w)]); } }
// Main model features -> tiles; [token][10240]. Divided by 16: otherwise the fc output overflows FP16, and the norm after it does not notice the scale.
__global__ void __launch_bounds__(256) k_dtap(const h1* x, h1* o, int cols, bool wide) { const int u = blockIdx.x / (cols / 256), e = blockIdx.x % (cols / 256) * 256 + threadIdx.x; h1 v[TW]; for (int w = 0; w < TW; w++) v[w] = (h1)0.0625f * x[rx(cols, e, u * TW + w)]; h2* d = (h2*)(o + inx(wide, cols, e, u)); for (int w = 0; w < HT; w++) d[w] = (h2){v[2 * w], v[2 * w + 1]}; }
__global__ void __launch_bounds__(256) k_dfnorm(const h1* y, const float* g, h1* o, bool wide) {
    __shared__ float red[256]; const int w = blockIdx.x, t = threadIdx.x; float v[QD / 256], z = 0; for (int i = 0; i < QD / 256; i++) { v[i] = DROP * (float)y[rx(QD, t + i * 256, w)]; z += v[i] * v[i]; }
    z = 1.0f / sqrtf(reduce1<256>(red, z) / QD + QEPS); for (int i = 0; i < QD / 256; i++) o[inx(wide, QD, t + i * 256, w >> 4) + (w & 15)] = (h1)(v[i] * z * g[t + i * 256]);
}
// K and V of accepted tokens into the ring; pos is the place of the first
__global__ void __launch_bounds__(128) k_dkeep(Draft a) {
    __shared__ float red[128]; const int w = blockIdx.x >> 1, k = blockIdx.x & 1, t = threadIdx.x, p = a.pos + w, c = 64 + (p & (DW - 1));
    a.K[((size_t)k * 128 + t) * CELLS + c] = (h1)head(red, DROP * (float)a.kv[rx(512, k * 128 + t, w)], a.kg, a.rope + (size_t)p * 128); a.V[((size_t)k * CELLS + c) * 128 + t] = a.kv[rx(512, 256 + k * 128 + t, w)];
}
// The needed columns of the tiled input in a row: the drafter output matrix is computed only for places the tree will reach
__global__ void __launch_bounds__(256) k_dgather(const h1* x, h1* o, const int* map) { const int w = blockIdx.x, src = map[w]; for (int c = threadIdx.x; c < QD; c += 256) o[tx(QX, c, w)] = x[tx(QX, c, src)]; }
__global__ void __launch_bounds__(128) k_mdkeep(const DraftK* tab) {
    __shared__ float red[128]; const int b = blockIdx.x >> 1, k = blockIdx.x & 1, t = threadIdx.x, w = b % 16; const DraftK& m = tab[b / 16]; if (w >= m.n) return; const Draft& a = m.a; const int row = m.row[w], p = a.pos + w, c = 64 + (p & (DW - 1));
    a.K[((size_t)k * 128 + t) * CELLS + c] = (h1)head(red, DROP * (float)a.kv[rx(512, k * 128 + t, row)], a.kg, a.rope + (size_t)p * 128); a.V[((size_t)k * CELLS + c) * 128 + t] = a.kv[rx(512, 256 + k * 128 + t, row)];
}
}
using namespace q4;
extern "C" {
int q4_dstep(const Draft* a, const void* out, const void* g) { RUN(256, k_dstep, a->n, *a, out, g); LAUNCHED(); }
int q4_dpre(const Draft* a) { RUN(256, k_dpre, a->n, *a); LAUNCHED(); }
int q4_dqk(const Draft* a) { RUN(128, k_dqk, a->n * (DH + 2), *a); LAUNCHED(); }
int q4_dscore(const Draft* a) { RUN(256, k_dscore, DH * ((a->cells + 255) / 256), *a); LAUNCHED(); }
int q4_dsoft(const Draft* a) { RUN(256, k_dsoft, DH, *a); LAUNCHED(); }
int q4_dvalue(const Draft* a) { RUN(256, k_dvalue, DH, *a); LAUNCHED(); }
int q4_dact(const void* y, void* o, int n) { RUN(256, k_dact, n, y, o); LAUNCHED(); }
int q4_dtap(const void* x, void* o, int cols, int n) { RUN(256, k_dtap, tiles(n) * (cols / 256), x, o, cols, host_wide(n)); LAUNCHED(); }
int q4_dfnorm(const void* y, const void* g, void* o, int n) { RUN(256, k_dfnorm, n, y, g, o, host_wide(n)); LAUNCHED(); }
int q4_dkeep(const Draft* a) { RUN(128, k_dkeep, a->n * 2, *a); LAUNCHED(); }
// Batch of na agents: tab is in GPU memory
int q4_mdqk(const void* tab, int na) { RUN(128, k_mdqk, na * 8 * (DH + 2), (const DraftM*)tab); LAUNCHED(); }
int q4_mdscore(const void* tab, int na, int cells) { const int part = (cells + 255) / 256; RUN(256, k_mdscore, na * DH * part, (const DraftM*)tab, part); LAUNCHED(); }
int q4_mdsoft(const void* tab, int na) { RUN(256, k_mdsoft, na * DH, (const DraftM*)tab); LAUNCHED(); }
int q4_mdvalue(const void* tab, int na) { RUN(256, k_mdvalue, na * DH, (const DraftM*)tab); LAUNCHED(); }
int q4_dgather(const void* x, void* o, const void* map, int n) { RUN(256, k_dgather, n, (const h1*)x, (h1*)o, (const int*)map); LAUNCHED(); }
int q4_mdkeep(const void* tab, int na) { RUN(128, k_mdkeep, na * 32, (const DraftK*)tab); LAUNCHED(); }
}
