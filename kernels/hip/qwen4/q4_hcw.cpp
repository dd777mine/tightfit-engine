// [tightfit-engine] Qwen4: prompt mixer (a batch longer than 16 tokens). The residual lives in FP16 wide tiles [128 tokens][8192][64 pairs], normalized by streams:
// true value = R / ks. A thread walks a pair of tokens. Order: k_wadd, multiply down straight onto R (norm weights are folded into the matrix, store.rs), k_hclo, multiply up together with the stream mean (k_upmix in q4_wide.cpp).
// nf is what to multiply R by so that the stream RMS becomes 1; the next k_wadd folds nf into R itself, so FP16 is enough for any residual range.
#include "q4.h"
namespace q4 {
static constexpr float K0 = 128.0f;                                          // embeddings have an RMS of about 0.006
// a * a of a half of an FP16 pair + z in one instruction
template <int HI> TIGHTFIT_FN float sqmix(h2 a, float z) { const uint p = __builtin_bit_cast(uint, a); if constexpr (HI) asm("v_mad_mix_f32 %0, %1, %1, %0 op_sel:[1,1,0] op_sel_hi:[1,1,0]" : "+v"(z) : "v"(p)); else asm("v_mad_mix_f32 %0, %1, %1, %0 op_sel_hi:[1,1,0]" : "+v"(z) : "v"(p)); return z; }
// Four words of two tokens (8 coordinates each) -> pairs of tokens of one coordinate
TIGHTFIT_FN void pairs8(uint4 a, uint4 b, h2* o) { const uint x[4] = {a.x, a.y, a.z, a.w}, y[4] = {b.x, b.y, b.z, b.w}; for (int i = 0; i < 4; i++) { o[2 * i] = as_h2((x[i] & 0xffffu) | y[i] << 16); o[2 * i + 1] = as_h2(x[i] >> 16 | (y[i] & 0xffff0000u)); } }
__global__ void __launch_bounds__(256) k_winit(const float* e, h2* R, float* ks, float* nf) {
    const int wv = blockIdx.x / (QD / 256), i = blockIdx.x % (QD / 256) * 4, t = threadIdx.x & 63, q = threadIdx.x >> 6, w = wv * 128 + t * 2; h2* r = R + (size_t)wv * HW * 64 + t;
    for (int c = (i + q) * 64; c < (i + q + 1) * 64; c++) { const h2 v = pack2(K0 * e[rx(QD, c, w)], K0 * e[rx(QD, c, w + 1)]); for (int s = 0; s < HC; s++) r[(size_t)(s * QD + c) * 64] = v; }
    if (i + q == 0) for (int s = 0; s < 2 * HC; s++) { ks[w * HC + s] = K0; nf[w * HC + s] = 1.0f; }
}
// R = R * nf + inject * previous block output. Streams s=0..3 go as separate blocks (4 * wides(n)) of 8 waves: sequential RMW and fewer registers
__global__ void __launch_bounds__(512) k_wadd(h2* __restrict__ R, const h1* __restrict__ out, const float* __restrict__ inj, float* __restrict__ ks, float* __restrict__ nf) {
    constexpr int NW = 8, STEP = QD / NW;
    __shared__ float red[NW * 2 * 64]; const int wv = blockIdx.x >> 2, s = blockIdx.x & 3, t = threadIdx.x & 63, q = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), w = wv * 128 + t * 2; float z[2] = {}, k[2], g[2];
    for (int j = 0; j < 2; j++) { const float f = nf[(w + j) * HC + s]; k[j] = ks[(w + j) * HC + s] * f; g[j] = f; }
    const h2 rt = pack2(g[0], g[1]), c = out ? pack2(DROP * k[0] * inj[w * HC + s], DROP * k[1] * inj[(w + 1) * HC + s]) : (h2){0, 0};
    const h1* o = out + (size_t)w * QD + q * STEP; h2* r = R + ((size_t)wv * HW + s * QD + q * STEP) * 64 + t;
    #pragma nounroll
    for (int i = 0; i < STEP; i += 8, r += 8 * 64, o += 8) {
        h2 v[8] = {}; if (out) pairs8(*(const uint4*)o, *(const uint4*)(o + QD), v); h2 x[8];
        #pragma unroll
        for (int j = 0; j < 8; j++) x[j] = r[j * 64];
        #pragma unroll
        for (int j = 0; j < 8; j++) { const h2 y = __builtin_elementwise_fma(c, v[j], x[j] * rt); r[j * 64] = y; z[0] = sqmix<0>(y, z[0]); z[1] = sqmix<1>(y, z[1]); }
    }
    for (int j = 0; j < 2; j++) red[(q * 2 + j) * 64 + t] = z[j];
    __syncthreads(); if (q == 0) for (int j = 0; j < 2; j++) { float a = 0; for (int i = 0; i < NW; i++) a += red[(i * 2 + j) * 64 + t]; const float eps = (QEPS * k[j]) * k[j]; nf[(w + j) * HC + s] = 1.0f / sqrtf(__fmaf_rn(a, 1.0f / QD, eps)); ks[(w + j) * HC + s] = k[j]; }
}
// Residuals of the chosen tokens in the usual form float [token][8192]; dir = 1 goes back, the scale stays
__global__ void __launch_bounds__(256) k_wconv(h1* R, const float* ks, float* res, int first, int dir) {
    const int w = first + blockIdx.x; for (int i = threadIdx.x; i < HW; i += 256) { h1& r = R[(((size_t)(w >> 7) * HW + i) * 64 + ((w & 127) >> 1)) * 2 + (w & 1)]; float& f = res[rx(HW, i, blockIdx.x)]; const float k = ks[w * HC + i / QD]; if (dir) r = (h1)(f * k); else f = (float)r / k; }
}
}
using namespace q4;
static int wides(int n) { return (n + 127) / 128; }
extern "C" {
int q4_winit(const void* e, void* R, void* ks, void* nf, int n) { RUN(256, k_winit, wides(n) * (QD / 256), e, R, ks, nf); LAUNCHED(); }
int q4_wadd(void* R, const void* out, const void* inj, void* ks, void* nf, int n) { RUN(512, k_wadd, wides(n) * HC, R, out, inj, ks, nf); LAUNCHED(); }
int q4_wconv(void* R, const void* ks, void* res, int first, int n, int dir) { RUN(256, k_wconv, n, R, ks, res, first, dir); LAUNCHED(); }
}
