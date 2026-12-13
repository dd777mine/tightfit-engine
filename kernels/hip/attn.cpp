// [tightfit-engine] Attention: K and V convolutions, KV in INT4 after a Hadamard, distance bias, zero sink.
// The dot product does not change if the Hadamard is applied to both query and key, so only the output needs the inverse rotation.
// K: [head][cell / 64][16 words][cell % 64], scale [head][cell]; V: [cell][head][16 words], constant scale.
#include "tf.h"

// A group per KV head, a thread per coordinate. x: [1024][W] before the convolution
__global__ void __launch_bounds__(128) k_kv(const float* x, const float* cw, const float* dyn, float* hist, uint* store, float* scale, int pos, int cap, int W, int is_k) {
    __shared__ float buf[128]; __shared__ uint code[128];
    const int t = threadIdx.x, h = blockIdx.x, c = h * HD + t; float p1 = hist[c * 3], p2 = hist[c * 3 + 1], p3 = hist[c * 3 + 2];
    const float w0 = cw[c * 4 + 3], w1 = cw[c * 4 + 2], w2 = cw[c * 4 + 1], w3 = cw[c * 4];
    for (int w = 0; w < W; w++) {
        const float v = x[c * W + w]; float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        if (dyn) { const float* d = dyn + h * 4 * W + w; d0 = d[0]; d1 = d[W]; d2 = d[2 * W]; d3 = d[3 * W]; }
        float y = (v + (w0 + d0) * v + (w1 + d1) * p1 + (w2 + d2) * p2 + (w3 + d3) * p3) * (dyn ? 1.0f / 3.0f : 0.4472135955f);
        p3 = p2; p2 = p1; p1 = v;
        const float n2 = reduce1<128>(buf, y * y); float s = KV_STEP;
        if (is_k) { const float n = sqrtf(n2), f = QK_CLIP / fmaxf(n, QK_CLIP); y *= f; s = KV_STEP * n * f * 0.08838834764831845f; } else y /= sqrtf(n2 / HD + EPS);
        y = hadamard128(buf, y);
        code[t] = s > 0 ? (uint)min(max((int)floorf(y / s) + 8, 0), 15) : 8; __syncthreads();
        const int cell = (pos + w) % cap;
        if (t < 16) {
            uint v32 = 0; for (int i = 0; i < 8; i++) v32 |= code[t * 8 + i] << 4 * i;
            if (is_k) store[(size_t)(h * (cap >> 6) + (cell >> 6)) * 1024 + t * 64 + (cell & 63)] = v32; else store[((size_t)cell * KVH + h) * 16 + t] = v32;
            if (is_k && t == 0) scale[h * cap + cell] = s;
        }
        __syncthreads();
    }
    hist[c * 3] = p1; hist[c * 3 + 1] = p2; hist[c * 3 + 2] = p3;
}
// A group per (query head, token). Output: qh [KV head][128][3W], qs are sums, rh [KV head][16][3W]
__global__ void __launch_bounds__(128) k_query(const float* q, const float* qc, const float* r, const float* rc, const float* tau, float* qh, float* qs, float* rh, int W) {
    __shared__ float buf[128]; const int t = threadIdx.x, h = blockIdx.x / W, w = blockIdx.x % W, k = h / 3, col = (h % 3) * W + w, Q = 3 * W;
    float v = q[(h * HD + t) * W + w] * qc[h * HD + t]; const float n = sqrtf(reduce1<128>(buf, v * v));
    v = hadamard128(buf, v * (QK_CLIP / fmaxf(n, QK_CLIP)) * tau[w]); qh[(k * HD + t) * Q + col] = v;
    const float s = reduce1<128>(buf, v); if (t == 0) qs[k * Q + col] = s;
    if (t < 16) {
        float m = 0, me = 0; for (int i = 0; i < 16; i++) { const float e = r[(h * 16 + i) * W + w] * rc[h * 16 + i]; m += e * e; if (i == t) me = e; }
        rh[(k * 16 + t) * Q + col] = me * (8.0f / fmaxf(sqrtf(m), 8.0f)) * tau[w];
    }
}
// Attention weights: a group per KV head, a thread walks cells t, t + 256, ... P: [head][cell][Q], iz is the inverse sum
template <int Q> __global__ void __launch_bounds__(256) k_score(const uint* K, const float* ks, const float* qh, const float* qs, const float* rh, const float* rb, const float* sink, float* P, float* iz, int pos, int cap, int window) {
    __shared__ float red[Q * 256]; constexpr int W = Q / 3;
    const int t = threadIdx.x, h = blockIdx.x, lo = max(0, pos - window + 1), cells = pos + W - lo; const float* q = qh + h * HD * Q; const float* r = rh + h * 16 * Q; float mx[Q], z[Q] = {}, sk[Q], zq[Q];
    for (int i = 0; i < Q; i++) { mx[i] = 0; sk[i] = sink[(h * 3 + i / W) * W + i % W]; zq[i] = 7.5f * qs[h * Q + i]; }   // 0 is the sink logit
    for (int i = t; i < cells; i += 256) {                    // i is the place in the window, p the position, c the ring cell
        const int p = lo + i, c = p % cap; const uint* b = K + (size_t)(h * (cap >> 6) + (c >> 6)) * 1024 + (c & 63); float a[Q] = {};
        for (int g = 0; g < 16; g++) {
            const uint v = b[g * 64], lo = v & 0x0f0f0f0fu, hi = v >> 4 & 0x0f0f0f0fu;
            for (int j = 0; j < 4; j++) { const float x = (float)(lo >> 8 * j & 255), y = (float)(hi >> 8 * j & 255); for (int k = 0; k < Q; k++) a[k] += x * q[(g * 8 + 2 * j) * Q + k] + y * q[(g * 8 + 2 * j + 1) * Q + k]; }
        }
        const float s = ks[h * cap + c] * 0.08838834764831845f;
        for (int w = 0; w < W; w++) {
            const int d = pos + w - p; const bool ok = d >= 0 && d < window; float bias[3] = {};
            if (ok && d < 1024) for (int i = 0; i < 16; i++) { const float e = rb[i * 1024 + d]; for (int g = 0; g < 3; g++) bias[g] += e * r[i * Q + g * W + w]; }
            for (int g = 0; g < 3; g++) { const int k = g * W + w; const float e = ok ? s * (a[k] - zq[k]) + bias[g] - sk[k] : -1e30f; P[((size_t)h * cap + i) * Q + k] = e; mx[k] = fmaxf(mx[k], e); }
        }
    }
    reduce<256, Q, true>(red, mx);
    for (int c = t; c < cells; c += 256) for (int k = 0; k < Q; k++) { float& e = P[((size_t)h * cap + c) * Q + k]; const float v = expf(e - mx[k]); e = v; z[k] += v; }
    reduce<256, Q>(red, z);
    if (t < Q) iz[h * Q + t] = 1.0f / (z[t] + expf(-mx[t]));
}
// Weighted sum of values over a segment of cells: a group per (segment, token), a thread is (KV head, word of 8 coordinates).
// part: [segment][token][3][9][128], the ninth is the sum of weights
static constexpr int SEG = 16;
__global__ void __launch_bounds__(128) k_value(const uint* V, const float* P, float* part, int lo, int cells, int cap, int W, int segs) {
    const int t = threadIdx.x, w = blockIdx.x % W, sg = blockIdx.x / W, Q = 3 * W, h = t >> 4, c1 = (int)((long)cells * (sg + 1) / segs); float a[3][8] = {}, sp[3] = {};
    for (int c = (int)((long)cells * sg / segs); c < c1; c++) {
        const uint v = V[(size_t)((lo + c) % cap) * 128 + t], lo = v & 0x0f0f0f0fu, hi = v >> 4 & 0x0f0f0f0fu; const float* p = P + ((size_t)h * cap + c) * Q + w;
        for (int g = 0; g < 3; g++) { const float e = p[g * W]; sp[g] += e; for (int j = 0; j < 4; j++) { a[g][2 * j] += e * (float)(lo >> 8 * j & 255); a[g][2 * j + 1] += e * (float)(hi >> 8 * j & 255); } }
    }
    float* o = part + (size_t)(sg * W + w) * 27 * 128 + t; for (int g = 0; g < 3; g++) { for (int i = 0; i < 8; i++) o[(g * 9 + i) * 128] = a[g][i]; o[(g * 9 + 8) * 128] = sp[g]; }
}
// Attention output with the gate: gathering segments, inverse Hadamard. out: [3072][W] and sums over 32
__global__ void __launch_bounds__(128) k_heads(const float* part, const float* iz, const float* gate, float* out, int W, int segs) {
    __shared__ float buf[3 * 128 * 8]; const int t = threadIdx.x, w = blockIdx.x, Q = 3 * W, h = t >> 4, dw = t & 15; float a[3][8] = {}, sp[3] = {};
    for (int sg = 0; sg < segs; sg++) { const float* o = part + (size_t)(sg * W + w) * 27 * 128 + t; for (int g = 0; g < 3; g++) { for (int i = 0; i < 8; i++) a[g][i] += o[(g * 9 + i) * 128]; sp[g] += o[(g * 9 + 8) * 128]; } }
    for (int g = 0; g < 3; g++) {
        const float s = KV_STEP * iz[h * Q + g * W + w] * 0.08838834764831845f; for (int i = 0; i < 8; i++) a[g][i] = s * (a[g][i] - 7.5f * sp[g]);
        for (int b = 1; b < 8; b <<= 1) for (int i = 0; i < 8; i++) if (!(i & b)) { const float x = a[g][i], y = a[g][i | b]; a[g][i] = x + y; a[g][i | b] = x - y; }
    }
    for (int b = 1; b < 16; b <<= 1) {
        for (int g = 0; g < 3; g++) for (int i = 0; i < 8; i++) buf[(g * 128 + t) * 8 + i] = a[g][i];
        __syncthreads();
        for (int g = 0; g < 3; g++) for (int i = 0; i < 8; i++) { const float p = buf[(g * 128 + (t ^ b)) * 8 + i]; a[g][i] = dw & b ? p - a[g][i] : a[g][i] + p; }
        __syncthreads();
    }
    for (int g = 0; g < 3; g++) { float s = 0; for (int i = 0; i < 8; i++) { const int e = ((h * 3 + g) * HD + dw * 8 + i) * W + w; const float v = a[g][i] * sigm(gate[e]); out[e] = v; s += v; } buf[g * 128 + t] = s; }
    __syncthreads();
    if ((t & 3) == 0) for (int g = 0; g < 3; g++) out[(QH * HD + (h * 3 + g) * 4 + dw / 4) * W + w] = buf[g * 128 + t] + buf[g * 128 + t + 1] + buf[g * 128 + t + 2] + buf[g * 128 + t + 3];
}
extern "C" {
int tf_kv(const void* x, const void* cw, const void* dyn, void* hist, void* store, void* scale, int pos, int cap, int W, int is_k) { RUN(128, k_kv, KVH, (const float*)x, (const float*)cw, (const float*)dyn, (float*)hist, (uint*)store, (float*)scale, pos, cap, W, is_k); LAUNCHED(); }
int tf_query(const void* q, const void* qc, const void* r, const void* rc, const void* tau, void* qh, void* qs, void* rh, int W) { RUN(128, k_query, QH * W, (const float*)q, (const float*)qc, (const float*)r, (const float*)rc, (const float*)tau, (float*)qh, (float*)qs, (float*)rh, W); LAUNCHED(); }
int tf_score(const void* K, const void* ks, const void* qh, const void* qs, const void* rh, const void* rb, const void* sink, void* P, void* iz, int pos, int cap, int window, int W) {
    switch (W) {
#define X(w) case w: RUN(256, k_score<3 * w>, KVH, (const uint*)K, (const float*)ks, (const float*)qh, (const float*)qs, (const float*)rh, (const float*)rb, (const float*)sink, (float*)P, (float*)iz, pos, cap, window); break;
    X(1) X(2) X(4)
#undef X
    default: snprintf(g_err, sizeof g_err, "tf_score: width %d", W); return 1; }
    LAUNCHED();
}
int tf_value(const void* V, const void* P, const void* iz, const void* gate, void* part, void* out, int pos, int cap, int window, int W) {
    const int lo = max(0, pos - window + 1), cells = pos + W - lo, segs = min(SEG, (cells + 31) / 32);
    RUN(128, k_value, segs * W, (const uint*)V, (const float*)P, (float*)part, lo, cells, cap, W, segs);
    RUN(128, k_heads, W, (const float*)part, (const float*)iz, (const float*)gate, (float*)out, W, segs); LAUNCHED();
}
}
