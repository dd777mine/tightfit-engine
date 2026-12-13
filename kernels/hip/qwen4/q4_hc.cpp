// [tightfit-engine] Qwen4: mixer of the four residual streams (hyper-connections). Order: k_hcadd, k_hcnorm, multiply down, k_hclo, multiply up, k_hcmix.
#include "q4.h"
namespace q4 {
// Model input: all 4 streams are copies of the embedding
__global__ void __launch_bounds__(256) k_hcinit(const float* e, float* res) { for (int s = 0; s < HC; s++) for (int i = threadIdx.x; i < QD; i += 256) res[rx(HW, s * QD + i, blockIdx.x)] = e[rx(QD, i, blockIdx.x)]; }
// Residual += inject * previous block output; nrm are inverse stream norms
__global__ void __launch_bounds__(256) k_hcadd(float* __restrict__ res, const h1* __restrict__ out, const float* __restrict__ inj, float* __restrict__ nrm) {
    __shared__ float red[HC * 256]; const int w = blockIdx.x, t = threadIdx.x; float v[HC], o[QD / 256] = {}; float* r = res + (size_t)w * HW + t;
    if (out) for (int i = 0; i < QD / 256; i++) o[i] = DROP * (float)out[rx(QD, t + i * 256, w)];
    for (int s = 0; s < HC; s++) { float z = 0; const float c = out ? inj[w * HC + s] : 0.0f; for (int i = 0; i < QD / 256; i++) { float& p = r[s * QD + i * 256]; float x = p; if (out) { x += c * o[i]; p = x; } z += x * x; } v[s] = z; }
    reduce<256, HC>(red, v); if (t < HC) nrm[w * HC + t] = 1.0f / sqrtf(v[t] / QD + QEPS);
}
// A thread walks a coordinate over the 16 tokens of a tile
template <int W> __global__ void __launch_bounds__(256) k_hcnorm_dense(const float* __restrict__ res, const float* __restrict__ nrm, const float* __restrict__ g, h1* __restrict__ o) {
    constexpr int H = W / 2; const int e = blockIdx.x * 256 + threadIdx.x, s = e / QD; const float c = g[e]; float v[W];
    #pragma unroll
    for (int w = 0; w < W; w++) v[w] = res[rx(HW, e, w)];
    h2* d = (h2*)o + e * H;
    #pragma unroll
    for (int w = 0; w < H; w++) d[w] = pack2(v[2 * w] * c * nrm[2 * w * HC + s], v[2 * w + 1] * c * nrm[(2 * w + 1) * HC + s]);
}
// silu of the narrow layer and block output weights: 2 sigmoid(inject). A short batch (W = 2/4/8) writes a dense input [LR][W] without q4_prep
template <int W> __global__ void __launch_bounds__(256) k_hclo_dense(const h1* __restrict__ lo, h1* __restrict__ o, float* __restrict__ inj, int rows) {
    constexpr int H = W / 2; const int t = threadIdx.x; h2* d = (h2*)o + t * H; float v[W];
    for (int w = 0; w < W; w++) v[w] = silu(0.25f * DROP * (float)lo[rx(rows, t, w)]);
    for (int w = 0; w < H; w++) d[w] = pack2(v[2 * w], v[2 * w + 1]);
    if (inj && t < HC) for (int w = 0; w < W; w++) inj[w * HC + t] = 2.0f * gate(0.25f * DROP * (float)lo[rx(rows, LR + t, w)]);
}
template <int W> __global__ void __launch_bounds__(256) k_hcnorm(const float* __restrict__ res, const float* __restrict__ nrm, const float* __restrict__ g, h1* __restrict__ o) {
    const int u = blockIdx.x / (HW / 256), e = blockIdx.x % (HW / 256) * 256 + threadIdx.x, s = e / QD; const float c = g[e]; float v[W];
    #pragma unroll
    for (int w = 0; w < W; w++) v[w] = res[rx(HW, e, u * TW + w)];
    h2* d = (h2*)(o + ((size_t)u * HX + e) * TW);
    #pragma unroll
    for (int w = 0; w < W / 2; w++) d[w] = pack2(v[2 * w] * c * nrm[(u * TW + 2 * w) * HC + s], v[2 * w + 1] * c * nrm[(u * TW + 2 * w + 1) * HC + s]);
}
// silu of the narrow layer and block output weights: 2 sigmoid(inject). For a long batch the input is partial sums of unnormalized streams: nf are their norms (q4_hcw.cpp)
__global__ void __launch_bounds__(256) k_hclo(const h1* __restrict__ lo, h1* __restrict__ o, float* __restrict__ inj, int rows, int n, const float* nf) {
    const bool wide = nf != nullptr;
    const int parts = parts_of(HW, wide); auto low = [&](int r, int w) { float v = 0; for (int p = 0; p < parts; p++) v += (wide ? nf[w * HC + p * HC / parts] : 1.0f) * (float)lo[rx(rows, r, p * part_n(n) + w)]; return v; };
    const int u = blockIdx.x, t = threadIdx.x; h2* d = (h2*)(o + inx(wide, LR, t, u)); float v[TW];
    for (int w = 0; w < TW; w++) v[w] = silu(0.25f * DROP * low(t, u * TW + w));
    for (int w = 0; w < HT; w++) d[w] = pack2(v[2 * w], v[2 * w + 1]);
    if (inj && t < HC) for (int w = 0; w < TW; w++) inj[(u * TW + w) * HC + t] = 2.0f * gate(0.25f * DROP * low(LR + t, u * TW + w));
}
// A short batch (W = 2/4/8): reads the dense xn and writes the dense x with sums over 32 for Q4_K/Q5_K without q4_prep
template <int W> __global__ void __launch_bounds__(256) k_hcmix_dense(const h1* __restrict__ xn, const h1* __restrict__ up, h1* __restrict__ x, h1* __restrict__ flat) {
    constexpr int H = W / 2; __shared__ h2 red[256 * H];
    const int e = blockIdx.x * 256 + threadIdx.x, t = threadIdx.x; float a[W] = {};
    for (int s = 0; s < HC; s++) {
        const h2* p = (const h2*)xn + (s * QD + e) * H; h2 v[H];
        #pragma unroll
        for (int w = 0; w < H; w++) v[w] = p[w];
        #pragma unroll
        for (int w = 0; w < W; w++) a[w] += (float)v[w / 2][w & 1] * gate(DROP * (float)up[rx(HW, s * QD + e, w)]);
    }
    h2 out[H]; for (int w = 0; w < H; w++) { out[w] = pack2(0.25f * a[2 * w], 0.25f * a[2 * w + 1]); red[t * H + w] = out[w]; }
    h2* d = (h2*)x + e * H; for (int w = 0; w < H; w++) d[w] = out[w];
    if (flat) for (int w = 0; w < W; w++) flat[rx(QX, e, w)] = out[w / 2][w & 1];
    __syncthreads();
    if (t < 8) for (int w = 0; w < H; w++) { h2 s = {}; for (int i = 0; i < 32; i++) s += red[(t * 32 + i) * H + w]; ((h2*)x)[(QD + blockIdx.x * 8 + t) * H + w] = s; }
}
// Mixed block input: mean of streams with gates. flat: also as [token][QX] for gathering by experts
template <int W> __global__ void __launch_bounds__(256) k_hcmix(const h1* __restrict__ xn, const h1* __restrict__ up, h1* __restrict__ x, h1* __restrict__ flat) {
    const int u = blockIdx.x / (QD / 256), e = blockIdx.x % (QD / 256) * 256 + threadIdx.x; float a[W] = {};
    for (int s = 0; s < HC; s++) {
        const h2* p = (const h2*)(xn + ((size_t)u * HX + s * QD + e) * TW); h2 v[W / 2];
        #pragma unroll
        for (int w = 0; w < W / 2; w++) v[w] = p[w];
        #pragma unroll
        for (int w = 0; w < W; w++) a[w] += (float)v[w / 2][w & 1] * gate(DROP * (float)up[rx(HW, s * QD + e, u * TW + w)]);
    }
    h2* d = (h2*)(x + ((size_t)u * QX + e) * TW); for (int w = 0; w < W / 2; w++) d[w] = pack2(0.25f * a[2 * w], 0.25f * a[2 * w + 1]);
    if (flat) for (int w = 0; w < W; w++) flat[rx(QX, e, u * TW + w)] = (h1)(0.25f * a[w]);
}
// Residuals of the chosen tokens in a row, for the output matrix. Tokens first..first + n are computed
__global__ void __launch_bounds__(256) k_hcpick(const float* res, float* o, int first) { for (int i = threadIdx.x; i < HW; i += 256) o[rx(HW, i, blockIdx.x)] = res[rx(HW, i, first + blockIdx.x)]; }
// Feature for the drafter: the attention input of a layer (after the mixer and stream norm) from flat [token][QX] into [token][stride].
// This is how DFlash2 was trained (SGLang/vLLM take exactly it); the mean of the residual before the layer is twice worse in acceptance.
__global__ void __launch_bounds__(256) k_hctap(const h1* flat, h1* o, int stride) { for (int i = threadIdx.x; i < QD; i += 256) o[rx(stride, i, blockIdx.x)] = flat[rx(QX, i, blockIdx.x)]; }
}
using namespace q4;
extern "C" {
int q4_hcinit(const void* e, void* res, int n) { RUN(256, k_hcinit, n, e, res); LAUNCHED(); }
int q4_hcadd(void* res, const void* out, const void* inj, void* nrm, int n) { RUN(256, k_hcadd, n, res, out, inj, nrm); LAUNCHED(); }
int q4_hcnorm(const void* res, const void* nrm, const void* g, void* o, int n) { if (n <= 2) RUN(256, k_hcnorm_dense<2>, HW / 256, res, nrm, g, o); else if (n <= 4) RUN(256, k_hcnorm_dense<4>, HW / 256, res, nrm, g, o); else if (n <= 8) RUN(256, k_hcnorm_dense<8>, HW / 256, res, nrm, g, o); else RUN(256, k_hcnorm<16>, tiles(n) * (HW / 256), res, nrm, g, o); LAUNCHED(); }
int q4_hclo(const void* lo, void* o, void* inj, int rows, int n, const void* nf) { if (!nf && n <= 2) RUN(256, k_hclo_dense<2>, 1, lo, o, inj, rows); else if (!nf && n <= 4) RUN(256, k_hclo_dense<4>, 1, lo, o, inj, rows); else if (!nf && n <= 8) RUN(256, k_hclo_dense<8>, 1, lo, o, inj, rows); else RUN(256, k_hclo, tiles(n), lo, o, inj, rows, n, nf); LAUNCHED(); }
int q4_hcmix(const void* xn, const void* up, void* x, void* flat, int n) { if (n <= 2) RUN(256, k_hcmix_dense<2>, QD / 256, xn, up, x, flat); else if (n <= 4) RUN(256, k_hcmix_dense<4>, QD / 256, xn, up, x, flat); else if (n <= 8) RUN(256, k_hcmix_dense<8>, QD / 256, xn, up, x, flat); else RUN(256, k_hcmix<16>, tiles(n) * (QD / 256), xn, up, x, flat); LAUNCHED(); }
int q4_hcpick(const void* res, void* o, int first, int n) { RUN(256, k_hcpick, n, res, o, first); LAUNCHED(); }
int q4_hctap(const void* flat, void* o, int stride, int n) { RUN(256, k_hctap, n, flat, o, stride); LAUNCHED(); }
}
