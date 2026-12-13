// [tightfit-engine] Prompt: layer input (block mixing, loop controller, norm). A group of 256 threads per pair (input j, token w).
#include "pre.h"

// States, raw, gx, fx are FP16: everything here is limited by transfers through memory.
// nrm: [j][token][2 * 2304] is m and g after the norm, scl: [j][token][2] their norms; flat is the first input also as [token][2304 + 72] for gathering by experts; pad is tokens in the batch including padding to 16
struct PPrep { const h1* st[4]; const h1* bank[2]; const float* cur; float* scl; h1* nrm; h1 *gx, *fx; const float *query[3], *mq[3], *nw[3]; h1* out[3]; h1* flat; int ns, nb, pad, nj; };

TIGHTFIT_FN void pfinish(const PPrep& a, int j, int w, float* m, float* red, float* all) {
    const int t = threadIdx.x; float v = 0; for (int i = 0; i < 9; i++) v += m[i] * m[i];
    v = 1.0f / sqrtf(reduce1<256>(red, v) / D + EPS);
    for (int i = 0; i < 9; i++) { const int e = t + i * 256; const float o = m[i] * v * a.nw[j][e]; a.out[j][tx(XN, e, w)] = (h1)o; if (a.flat) a.flat[rx(XN, e, w)] = (h1)o; all[e] = o; }
    __syncthreads();
    if (t < D / 32) { float s = 0; for (int i = 0; i < 32; i++) s += all[t * 32 + i]; a.out[j][tx(XN, D + t, w)] = (h1)s; if (a.flat) a.flat[rx(XN, D + t, w)] = (h1)s; }
}
__global__ void __launch_bounds__(256) k_pprep(PPrep a) {
    __shared__ float red[5 * 256]; __shared__ float all[D];
    const int t = threadIdx.x, w = blockIdx.x % a.pad, j = blockIdx.x / a.pad; const float *qr = a.query[j], *mq = a.mq[j];
    float m[9]; for (int i = 0; i < 9; i++) m[i] = a.cur[rx(D, t + i * 256, w)];
    if (qr) {
        // States are read once and lie as FP16 pairs in registers
        float e[5] = {}, z = 0, mx = -1e30f, v = 0; h2 st[2][9];
        for (int k = 0; k < 4; k += 2) for (int i = 0; i < 9; i++) { const size_t p = rx(D, t + i * 256, w); st[k / 2][i] = (h2){k < a.ns ? a.st[k][p] : (h1)0, k + 1 < a.ns ? a.st[k + 1][p] : (h1)0}; }
        for (int i = 0; i < 9; i++) v += m[i] * m[i];
        v = 1.0f / sqrtf(reduce1<256>(red, v) / D + EPS);
        for (int i = 0; i < 9; i++) { const float q = qr[t + i * 256]; m[i] *= v; e[4] += m[i] * q; for (int k = 0; k < 4; k++) e[k] += (float)st[k / 2][i][k & 1] * q; }
        reduce<256, 5>(red, e);
        for (int k = 0; k < 5; k++) { e[k] = k == 4 || k < a.ns ? e[k] * (1.0f / 48.0f) : -1e30f; mx = fmaxf(mx, e[k]); }
        for (int k = 0; k < 5; k++) { e[k] = k == 4 || k < a.ns ? expf(e[k] - mx) : 0.0f; z += e[k]; }
        for (int i = 0; i < 9; i++) { m[i] *= e[4]; for (int k = 0; k < 4; k++) m[i] += e[k] * (float)st[k / 2][i][k & 1]; m[i] /= z; }
    }
    if (!a.nb) { pfinish(a, j, w, m, red, all); return; }
    float s[2][9], e[2] = {}, n[2] = {}; h1* nrm = a.nrm + ((size_t)j * a.pad + w) * 2 * D; float* scl = a.scl + ((size_t)j * a.pad + w) * 2;
    for (int k = 0; k < 2; k++) for (int i = 0; i < 9; i++) { s[k][i] = (float)a.bank[k][rx(D, t + i * 256, w)]; e[k] += s[k][i] * mq[t + i * 256]; }
    reduce<256, 2>(red, e); const float p1 = 1.0f / (1.0f + expf((e[0] - e[1]) / 48.0f));
    for (int i = 0; i < 9; i++) { s[0][i] = (1.0f - p1) * s[0][i] + p1 * s[1][i]; n[0] += m[i] * m[i]; n[1] += s[0][i] * s[0][i]; }
    reduce<256, 2>(red, n); for (int k = 0; k < 2; k++) { n[k] = sqrtf(n[k] / D + EPS); if (t == k) scl[k] = n[k]; n[k] = 1.0f / n[k]; }
    for (int i = 0; i < 9; i++) { const int e = t + i * 256; nrm[e] = (h1)(m[i] * n[0]); nrm[D + e] = (h1)(s[0][i] * n[1]); }
}
// After the controller: m += tanh(gx) * g - tanh(fx) * m
__global__ void __launch_bounds__(256) k_pfin(PPrep a) {
    __shared__ float red[256]; __shared__ float all[D]; const int t = threadIdx.x, w = blockIdx.x % a.pad, j = blockIdx.x / a.pad; const h1* nrm = a.nrm + ((size_t)j * a.pad + w) * 2 * D; const float *scl = a.scl + ((size_t)j * a.pad + w) * 2, s0 = scl[0], s1 = scl[1]; float m[9];
    for (int i = 0; i < 9; i++) { const int e = t + i * 256; const size_t p = rx(D, e, w) + (size_t)j * D * a.pad; const float v = s0 * (float)nrm[e]; m[i] = v + tanhf((float)a.gx[p]) * (s1 * (float)nrm[D + e]) - tanhf((float)a.fx[p]) * v; }
    pfinish(a, j, w, m, red, all);
}
__global__ void __launch_bounds__(256) k_ppush(const float* x, h1* y) {
    __shared__ float red[256]; const int t = threadIdx.x, w = blockIdx.x; float m[9], v = 0;
    for (int i = 0; i < 9; i++) { m[i] = x[rx(D, t + i * 256, w)]; v += m[i] * m[i]; }
    v = 1.0f / sqrtf(reduce1<256>(red, v) / D + EPS); for (int i = 0; i < 9; i++) y[rx(D, t + i * 256, w)] = (h1)(m[i] * v);
}
// Token w from tiles into a contiguous vector, for the logits after the last token
template <class T> __global__ void __launch_bounds__(256) k_pick(const T* x, float* y, int w) { for (int i = 0; i < 9; i++) y[threadIdx.x + i * 256] = (float)x[rx(D, threadIdx.x + i * 256, w)]; }
extern "C" {
int tf_pprep(const PPrep* a) { RUN(256, k_pprep, a->pad * a->nj, *a); LAUNCHED(); }
int tf_pfin(const PPrep* a) { RUN(256, k_pfin, a->pad * a->nj, *a); LAUNCHED(); }
int tf_ppush(const void* x, void* y, int n) { RUN(256, k_ppush, tiles(n) * TW, x, y); LAUNCHED(); }
int tf_pick(int half, const void* x, void* y, int w) { if (half) RUN(256, k_pick<h1>, 1, x, y, w); else RUN(256, k_pick<float>, 1, x, y, w); LAUNCHED(); }
}
