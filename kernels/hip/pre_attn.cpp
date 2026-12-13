// [tightfit-engine] Prompt: attention in tiles of 16 tokens (48 queries). The KV is the same as in decode: INT4 after a Hadamard, see attn.cpp.
#include "pre.h"
#include <climits>
typedef const __attribute__((address_space(4))) uint cuint;
static constexpr int Q = 3 * TW, Q2 = Q / 2, SEG = 4;

// A group per (KV head, token): the convolution looks at 3 past inputs, so tokens are independent. x: [token][1024]
__global__ void __launch_bounds__(128) k_pkv(const h1* x, const float* cw, const float* dyn, const float* hist, uint* store, float* scale, int pos, int cap, int n, int is_k) {
    __shared__ float buf[128]; __shared__ uint code[128]; const int t = threadIdx.x, h = blockIdx.x % KVH, w = blockIdx.x / KVH, c = h * HD + t;
    auto val = [&](int i) { return i < 0 ? hist[c * 3 - 1 - i] : DROP * (float)x[rx(1024, c, i)]; }; float d[4] = {}; if (dyn) for (int i = 0; i < 4; i++) d[i] = dyn[rx(32, h * 4 + i, w)];
    const float v = val(w); float y = (v + (cw[c * 4 + 3] + d[0]) * v + (cw[c * 4 + 2] + d[1]) * val(w - 1) + (cw[c * 4 + 1] + d[2]) * val(w - 2) + (cw[c * 4] + d[3]) * val(w - 3)) * (dyn ? 1.0f / 3.0f : 0.4472135955f);
    const float n2 = reduce1<128>(buf, y * y); float s = KV_STEP;
    if (is_k) { const float l = sqrtf(n2), f = QK_CLIP / fmaxf(l, QK_CLIP); y *= f; s = KV_STEP * l * f * 0.08838834764831845f; } else y /= sqrtf(n2 / HD + EPS);
    y = hadamard128(buf, y); code[t] = s > 0 ? (uint)min(max((int)floorf(y / s) + 8, 0), 15) : 8; __syncthreads();
    const int cell = (pos + w) % cap;
    if (t < 16) { uint o = 0; for (int i = 0; i < 8; i++) o |= code[t * 8 + i] << 4 * i; if (is_k) store[(size_t)(h * (cap >> 6) + (cell >> 6)) * 1024 + t * 64 + (cell & 63)] = o; else store[((size_t)cell * KVH + h) * 16 + t] = o; }
    if (is_k && t == 0) scale[h * cap + cell] = s;
}
// The last 3 convolution inputs for the next batch
__global__ void __launch_bounds__(256) k_phist(const h1* x, float* hist, int n) {
    const int c = blockIdx.x * 256 + threadIdx.x; float v[3]; for (int i = 0; i < 3; i++) v[i] = n > i ? DROP * (float)x[rx(1024, c, n - 1 - i)] : hist[c * 3 + i - n];
    for (int i = 0; i < 3; i++) hist[c * 3 + i] = v[i];
}
// A group per (query head, token). qh: [tile][KV head][128][48] FP16, rh: [tile][KV head][16][48]
__global__ void __launch_bounds__(128) k_pquery(const h1* q, const float* qc, const float* r, const float* rc, const float* tau, h1* qh, float* rh) {
    __shared__ float buf[128]; const int t = threadIdx.x, h = blockIdx.x % QH, w = blockIdx.x / QH, k = h / 3, col = (h % 3) * TW + (w & 15); const size_t u = w >> 4;
    float v = DROP * (float)q[rx(QH * HD, h * HD + t, w)] * qc[h * HD + t]; const float n = sqrtf(reduce1<128>(buf, v * v));
    qh[((u * KVH + k) * HD + t) * Q + col] = (h1)hadamard128(buf, v * (QK_CLIP / fmaxf(n, QK_CLIP)) * tau[w]);
    if (t < 16) {
        float m = 0, me = 0; for (int i = 0; i < 16; i++) { const float e = r[rx(QH * 16, h * 16 + i, w)] * rc[h * 16 + i]; m += e * e; if (i == t) me = e; }
        rh[((u * KVH + k) * 16 + t) * Q + col] = me * (8.0f / fmaxf(sqrtf(m), 8.0f)) * tau[w];
    }
}
// From here up to PAR tiles run at once, each with its own working buffers: [tile][...]. first is the position of the first token of the tile,
// the tile window starts at lo, o is the place in the window, p = lo + o the position, c = p % cap the ring cell
static constexpr int PAR = 4;
// A row of 48 FP16 numbers in scalar registers. The next one loads while this one is computed; tie binds its address to the finished sums, otherwise the compiler
// hoists all loads to the top and moves them through vector registers
struct Row48 { uint v[Q2]; };
TIGHTFIT_FN Row48 row48(cuint* x, int i) { Row48 r; for (int k = 0; k < Q2; k++) r.v[k] = x[i * Q2 + k]; return r; }
TIGHTFIT_FN void tie(cuint*& x, const h2* a) { for (int k = 0; k < Q2; k++) asm("" : "+s"(x) : "v"(__builtin_bit_cast(uint, a[k]))); }
struct Win { int first, end, lo, cells; };
TIGHTFIT_FN Win win(int pos, int n, int tile, int window) { Win w; w.first = pos + tile * TW; w.end = min(w.first + TW, pos + n); w.lo = max(0, w.first - window + 1); w.cells = w.end - w.lo; return w; }

// Distance bias in advance: [tile][KV head][tile token][BW words]: 1024 words with the pair of the first queries, followed by 1024 numbers of the third. Neighbouring threads read in a row
static constexpr int BW = 1536;
__global__ void __launch_bounds__(256) k_pbias(const float* rb, const float* rh, h1* o, int tile0, int nt) {
    const int u = blockIdx.x % nt, h = blockIdx.x / nt % KVH, d = blockIdx.x / nt / KVH * 256 + threadIdx.x; const float* r = rh + ((size_t)(tile0 + u) * KVH + h) * 16 * Q; float a[Q] = {}, e[16];
    for (int i = 0; i < 16; i++) e[i] = rb[i * 1024 + d];
    for (int i = 0; i < 16; i++) for (int k = 0; k < Q; k++) a[k] = __builtin_fmaf(e[i], r[i * Q + k], a[k]);
    h2* y = (h2*)o + ((size_t)u * KVH + h) * BW * TW; for (int w = 0; w < TW; w++) { y[w * BW + d] = (h2){(h1)a[w], (h1)a[TW + w]}; ((h1*)(y + w * BW + 1024))[d] = (h1)a[2 * TW + w]; }
}
// Logits and softmax at once: a group per (tile, KV head, part of 256 places), a thread per place. Logits are not written to memory: weights P are computed relative to the maximum of their part,
// and the part multipliers exp(part maximum - overall maximum) come from k_ptop and are applied by k_pvalue.
// P: [tile][head][place][48] FP16, maximum = 1 in each part, places are padded with zeros to a multiple of 16. top, zs: [tile][head][part][48] are the maximum and sum of a part.
// The logit sum is accumulated in FP16: its error is far below the INT4 noise of the key. Maximum and sum are reduced as integers in LDS, 32 cells per query: wave threads do not collide on one
TIGHTFIT_FN int order(float v) { const int i = __float_as_int(v); return i ^ (i >> 31 & 0x7fffffff); }  // float order as integer order; the inverse transform is the same
TIGHTFIT_FN float unorder(int i) { return __int_as_float(i ^ (i >> 31 & 0x7fffffff)); }
static constexpr float NEVER = -65504.0f, ZFIX = 1048576.0f;
__global__ void __launch_bounds__(256) FEW k_pscore(const uint* K, const float* ks, const h2* qh, const h1* bias, const float* sink, h2* P, float* top, float* zs, int pos, int n, int tile0, int nt, int cap, int window) {
    __shared__ int mx[Q * 32]; __shared__ uint sum[Q * 32]; const int t = threadIdx.x, u = blockIdx.x % nt, h = blockIdx.x / nt % KVH, part = blockIdx.x / nt / KVH, o = part * 256 + t, lane = t & 31; const Win z = win(pos, n, tile0 + u, window);
    if (part * 256 >= z.cells) return; for (int i = t; i < Q * 32; i += 256) { mx[i] = order(NEVER); sum[i] = 0; } __syncthreads();
    const size_t head = (size_t)u * KVH + h; h2 a[Q2] = {};
    if (o < z.cells) {
        const h2* q = qh + ((size_t)(tile0 + u) * KVH + h) * HD * Q2; const float* sk = sink + (size_t)(tile0 + u) * TW * QH + h * 3; const int p = z.lo + o, c = p % cap;
        const uint* b = K + (size_t)(h * (cap >> 6) + (c >> 6)) * 1024 + (c & 63); const float s = ks[h * cap + c] * 0.08838834764831845f;
        #pragma nounroll
        for (int g = 0; g < 4; g++) {
            uint v[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) v[i] = b[(g * 4 + i) * 64];
            #pragma unroll
            for (int i = 0; i < 32; i++) { const h1 x = (h1)(short)(v[i >> 3] >> 4 * (i & 7) & 15) - (h1)7.5f; for (int k = 0; k < Q2; k++) a[k] = F16M::mac(x, q[(g * 32 + i) * Q2 + k], a[k]); }
        }
        const h2* bb = (const h2*)bias + head * BW * TW;
        #pragma unroll
        for (int w = 0; w < TW; w++) {
            const int d = z.first + w - p, dd = min(max(d, 0), 1023); const bool ok = d >= 0 && d < window; const h2 e = bb[w * BW + dd]; const h1 b3[3] = {e[0], e[1], ((const h1*)(bb + w * BW + 1024))[dd]};
            for (int g = 0; g < 3; g++) { const int k = g * TW + w; const h1 y = ok ? (h1)(s * F16M::get(a, k) + (d < 1024 ? (float)b3[g] : 0.0f) - sk[w * QH + g]) : (h1)NEVER; a[k / 2][k & 1] = y; atomicMax(&mx[k * 32 + lane], order((float)y)); }
        }
    }
    __syncthreads(); if (t < Q) { int v = mx[t * 32]; for (int i = 1; i < 32; i++) v = max(v, mx[t * 32 + i]); mx[t * 32] = v; top[(head * ((cap + 255) >> 8) + part) * Q + t] = unorder(v); } __syncthreads();
    #pragma unroll
    for (int k = 0; k < Q; k++) {
        const float y = (float)a[k / 2][k & 1], x = o < z.cells && y > NEVER ? __expf(y - unorder(mx[k * 32])) : 0.0f; a[k / 2][k & 1] = (h1)x; atomicAdd(&sum[k * 32 + lane], (uint)(x * ZFIX + 0.5f));
    }
    if (o < (z.cells + 15) / 16 * 16) { h2* pp = P + (head * cap + o) * Q2; for (int k = 0; k < Q2; k++) pp[k] = a[k]; }
    __syncthreads(); if (t < Q) { uint v = 0; for (int i = 0; i < 32; i++) v += sum[t * 32 + i]; zs[(head * ((cap + 255) >> 8) + part) * Q + t] = (float)v / ZFIX; }
}
// Reducing the parts: sc are FP16 part multipliers, iz the inverse sum together with the sink (logit 0). A group per (tile, head), a thread per query
__global__ void __launch_bounds__(64) k_ptop(const float* top, const float* zs, h1* sc, float* iz, int pos, int n, int tile0, int nt, int cap, int window) {
    const int t = threadIdx.x, u = blockIdx.x % nt, h = blockIdx.x / nt; if (t >= Q) return; const int np = (win(pos, n, tile0 + u, window).cells + 255) / 256; const size_t head = (size_t)u * KVH + h, at = head * ((cap + 255) >> 8) * Q + t; float m = 0, z = 0;
    for (int i = 0; i < np; i++) m = fmaxf(m, top[at + i * Q]);
    for (int i = 0; i < np; i++) { const float e = __expf(top[at + i * Q] - m); sc[at + i * Q] = (h1)e; z += e * zs[at + i * Q]; }
    iz[head * Q + t] = 1.0f / (z + __expf(-m));
}
// Values with weights: a group per (tile, KV head, window segment), a thread per coordinate. part: [tile][segment][head][48][128] FP16, two queries per word.
// Everything is accumulated in FP16: first over 16 cells, then over a segment with the part multiplier. A segment of up to 8192 cells does not overflow (7.5 * 8192 < 65504)
__global__ void __launch_bounds__(128) FEW k_pvalue(const uint* V, const h2* P, const h1* sc, h2* part, int pos, int n, int tile0, int nt, int cap, int window, int segs) {
    const int t = threadIdx.x, u = blockIdx.x % nt, h = blockIdx.x / nt % KVH, sg = blockIdx.x / nt / KVH; const Win w = win(pos, n, tile0 + u, window); const int n16 = (w.cells + 15) / 16; h2 a[Q2] = {};
    #pragma nounroll
    for (int b = n16 * sg / segs, b1 = n16 * (sg + 1) / segs; b < b1; b++) {
        const int c0 = (w.lo + b * 16) % cap; uint v[16]; h2 m[Q2] = {};
        #pragma unroll
        for (int i = 0; i < 16; i++) { const int c = c0 + i; v[i] = V[((size_t)(c >= cap ? c - cap : c) * KVH + h) * 16 + (t >> 3)]; }
        cuint* xs = (cuint*)(P + (((size_t)u * KVH + h) * cap + b * 16) * Q2); Row48 next = row48(xs, 0);
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            const Row48 now = next; if (i < 15) next = row48(xs, i + 1); const h1 x = (h1)(short)(v[i] >> 4 * (t & 7) & 15) - (h1)7.5f;
            for (int k = 0; k < Q2; k++) m[k] = F16M::mac(x, __builtin_bit_cast(h2, now.v[k]), m[k]);
            tie(xs, m);
        }
        const h2* f = (const h2*)sc + (((size_t)u * KVH + h) * ((cap + 255) >> 8) + (b >> 4)) * Q2; for (int k = 0; k < Q2; k++) a[k] = __builtin_elementwise_fma(m[k], f[k], a[k]);
    }
    h2* o = part + (((size_t)u * SEG + sg) * KVH + h) * Q2 * 128 + t; for (int k = 0; k < Q2; k++) o[k * 128] = a[k];
}
// Gathering segments, inverse Hadamard, gate. A group per (query head, token). out: [tile][3072 + 96][16] FP16
__global__ void __launch_bounds__(128) k_pheads(const h2* part, const float* iz, const h1* gate, h1* out, int tile0, int segs) {
    __shared__ float buf[128]; const int t = threadIdx.x, q = blockIdx.x % QH, w = blockIdx.x / QH, u = w / TW, h = q / 3, k = (q % 3) * TW + w % TW; float v = 0;
    for (int sg = 0; sg < segs; sg++) v += (float)part[((((size_t)u * SEG + sg) * KVH + h) * Q2 + k / 2) * 128 + t][k & 1];
    v = hadamard128(buf, v) * (KV_STEP * iz[((size_t)u * KVH + h) * Q + k]) * sigm(DROP * (float)gate[rx(QH * HD, q * HD + t, tile0 * TW + w)]); out[tx(AO, q * HD + t, tile0 * TW + w)] = (h1)v; buf[t] = v; __syncthreads();
    if (t < 4) { float s = 0; for (int i = 0; i < 32; i++) s += buf[t * 32 + i]; out[tx(AO, QH * HD + q * 4 + t, tile0 * TW + w)] = (h1)s; }
}
struct PAttn { const uint* K; const float* ks; const uint* V; const h1* qh; const float *rh, *rb, *sink; const h1* gate; h1* bias; float *top, *zs; h1 *sc, *P; float* iz; h2* part; h1* out; int pos, n, cap, window; };
extern "C" {
int tf_pkv(const void* x, const void* cw, const void* dyn, const void* hist, void* store, void* scale, int pos, int cap, int n, int is_k) { RUN(128, k_pkv, KVH * n, x, cw, dyn, hist, store, scale, pos, cap, n, is_k); LAUNCHED(); }
int tf_phist(const void* x, void* hist, int n) { RUN(256, k_phist, 4, x, hist, n); LAUNCHED(); }
int tf_pquery(const void* q, const void* qc, const void* r, const void* rc, const void* tau, void* qh, void* rh, int n) { RUN(128, k_pquery, QH * tiles(n) * TW, q, qc, r, rc, tau, qh, rh); LAUNCHED(); }
// The whole batch is already written to KV, the future is closed off by position
int tf_pattn(const PAttn* a) {
    const int all = tiles(a->n);
    for (int u = 0; u < all; u += PAR) {
        const int nt = min(PAR, all - u), end = min(a->pos + (u + nt) * TW, a->pos + a->n), cells = min(end, a->window == INT_MAX ? end : a->window + TW - 1), segs = min(SEG, (cells + 31) / 32), far = min(1024, end);
        RUN(256, k_pbias, nt * KVH * ((far + 255) / 256), a->rb, a->rh, a->bias, u, nt); if (aql_label("tf_pbias", 0)) return 1;
        RUN(256, k_pscore, nt * KVH * ((cells + 255) / 256), a->K, a->ks, (const h2*)a->qh, a->bias, a->sink, (h2*)a->P, a->top, a->zs, a->pos, a->n, u, nt, a->cap, a->window); if (aql_label("tf_pscore", 0)) return 1;
        RUN(64, k_ptop, nt * KVH, a->top, a->zs, a->sc, a->iz, a->pos, a->n, u, nt, a->cap, a->window); if (aql_label("tf_ptop", 0)) return 1;
        RUN(128, k_pvalue, nt * KVH * segs, a->V, (const h2*)a->P, a->sc, a->part, a->pos, a->n, u, nt, a->cap, a->window, segs); if (aql_label("tf_pvalue", 0)) return 1;
        RUN(128, k_pheads, QH * TW * nt, a->part, a->iz, a->gate, a->out, u, segs); if (aql_label("tf_pheads", 0)) return 1;
    }
    return 0;
}
}
