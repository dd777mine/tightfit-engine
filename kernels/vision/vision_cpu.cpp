// [tightfit-engine] CPU AVX2+FMA operations for ViT (Q8_0xQ8_0 int8, BF16, F16, F32 GEMM, attention) and image decoding (stb_image).
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#include "stb_image.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <thread>
#include <vector>

namespace {

static int num_threads() {
    static int n = []() {
        int hc = (int)std::thread::hardware_concurrency();
        return hc > 0 ? std::min(hc, 16) : 4;
    }();
    return n;
}

template <typename Fn>
static void parallel_for(int total, Fn&& fn) {
    if (total <= 0) return;
    int nt = std::min(num_threads(), total);
    if (nt <= 1) {
        fn(0, total);
        return;
    }
    std::vector<std::thread> ts;
    ts.reserve(nt - 1);
    int chunk = (total + nt - 1) / nt;
    for (int t = 0; t < nt - 1; t++) {
        int s = t * chunk;
        int e = std::min(total, s + chunk);
        if (s < e) {
            ts.emplace_back(fn, s, e);
        }
    }
    int last_s = (nt - 1) * chunk;
    if (last_s < total) {
        fn(last_s, total);
    }
    for (auto& th : ts) th.join();
}

static inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(lo, lo);
    lo = _mm_add_ss(lo, shuf);
    return _mm_cvtss_f32(lo);
}

static inline float f16_to_f32(uint16_t h) {
    return _cvtsh_ss(h);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline __m256 load_bf16_8(const uint16_t* p) {
    __m128i v16 = _mm_loadu_si128((const __m128i*)p);
    __m256i v32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(v16), 16);
    return _mm256_castsi256_ps(v32);
}

struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block size");

struct XBlockQ8 {
    float d;
    int8_t qs[32];
};

// Quantization of activations X [M, k] to symmetric Q8 [-127..127] (no -128 for _mm256_maddubs_epi16), with a zero tail up to k_pad
static void quantize_x_q8(const float* x, int m, int k, int k_pad, std::vector<XBlockQ8>& out) {
    const int nb = k_pad / 32;
    const int full_b = k / 32;
    const int rem = k - full_b * 32;
    out.resize((size_t)m * nb);
    parallel_for(m, [&](int m0, int m1) {
        const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
        for (int i = m0; i < m1; i++) {
            const float* row = x + (size_t)i * k;
            XBlockQ8* dst = out.data() + (size_t)i * nb;
            auto qblock = [&](const float* xb, XBlockQ8& out_b) {
                __m256 mx = _mm256_setzero_ps();
                for (int j = 0; j < 32; j += 8) {
                    mx = _mm256_max_ps(mx, _mm256_and_ps(_mm256_loadu_ps(xb + j), abs_mask));
                }
                __m128 lo = _mm256_castps256_ps128(mx);
                __m128 hi = _mm256_extractf128_ps(mx, 1);
                lo = _mm_max_ps(lo, hi);
                lo = _mm_max_ps(lo, _mm_shuffle_ps(lo, lo, 0b10110001));
                lo = _mm_max_ps(lo, _mm_shuffle_ps(lo, lo, 0b01001110));
                float amax = _mm_cvtss_f32(lo);
                float d = amax / 127.0f;
                float inv = d > 0.0f ? 127.0f / amax : 0.0f;
                out_b.d = d;
                for (int j = 0; j < 32; j++) {
                    int q = (int)std::lrintf(xb[j] * inv);
                    if (q > 127) q = 127;
                    if (q < -127) q = -127;
                    out_b.qs[j] = (int8_t)q;
                }
            };
            for (int b = 0; b < full_b; b++) {
                qblock(row + b * 32, dst[b]);
            }
            if (rem > 0) {
                float tail[32] = {};
                std::memcpy(tail, row + full_b * 32, (size_t)rem * sizeof(float));
                qblock(tail, dst[full_b]);
            }
            for (int b = full_b + (rem > 0 ? 1 : 0); b < nb; b++) {
                dst[b].d = 0.0f;
                std::memset(dst[b].qs, 0, 32);
            }
        }
    });
}

// Integer Q8_0(W) x Q8(X): accumulation right in YMM registers without hadd inside the K loop
static inline void dot_q8q8_2x4(
    const BlockQ8_0* w0, const BlockQ8_0* w1,
    const XBlockQ8* x0, const XBlockQ8* x1, const XBlockQ8* x2, const XBlockQ8* x3,
    int nb, float out0[4], float out1[4]
) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const float dw0 = f16_to_f32(w0[b].d);
        const float dw1 = f16_to_f32(w1[b].d);
        const __m256i qw0 = _mm256_loadu_si256((const __m256i*)w0[b].qs);
        const __m256i qw1 = _mm256_loadu_si256((const __m256i*)w1[b].qs);

        const __m256i q0 = _mm256_loadu_si256((const __m256i*)x0[b].qs);
        const __m256i ax0 = _mm256_abs_epi8(q0);
        const float dx0 = x0[b].d;
        a00 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(qw0, q0)), ones16)), _mm256_set1_ps(dw0 * dx0), a00);
        a10 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ax0, _mm256_sign_epi8(qw1, q0)), ones16)), _mm256_set1_ps(dw1 * dx0), a10);

        const __m256i q1 = _mm256_loadu_si256((const __m256i*)x1[b].qs);
        const __m256i ax1 = _mm256_abs_epi8(q1);
        const float dx1 = x1[b].d;
        a01 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(qw0, q1)), ones16)), _mm256_set1_ps(dw0 * dx1), a01);
        a11 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ax1, _mm256_sign_epi8(qw1, q1)), ones16)), _mm256_set1_ps(dw1 * dx1), a11);

        const __m256i q2 = _mm256_loadu_si256((const __m256i*)x2[b].qs);
        const __m256i ax2 = _mm256_abs_epi8(q2);
        const float dx2 = x2[b].d;
        a02 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ax2, _mm256_sign_epi8(qw0, q2)), ones16)), _mm256_set1_ps(dw0 * dx2), a02);
        a12 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ax2, _mm256_sign_epi8(qw1, q2)), ones16)), _mm256_set1_ps(dw1 * dx2), a12);

        const __m256i q3 = _mm256_loadu_si256((const __m256i*)x3[b].qs);
        const __m256i ax3 = _mm256_abs_epi8(q3);
        const float dx3 = x3[b].d;
        a03 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ax3, _mm256_sign_epi8(qw0, q3)), ones16)), _mm256_set1_ps(dw0 * dx3), a03);
        a13 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ax3, _mm256_sign_epi8(qw1, q3)), ones16)), _mm256_set1_ps(dw1 * dx3), a13);
    }
    out0[0] = hsum256(a00); out0[1] = hsum256(a01); out0[2] = hsum256(a02); out0[3] = hsum256(a03);
    out1[0] = hsum256(a10); out1[1] = hsum256(a11); out1[2] = hsum256(a12); out1[3] = hsum256(a13);
}

static inline void dot_q8q8_2x1(const BlockQ8_0* w0, const BlockQ8_0* w1, const XBlockQ8* x, int nb, float out[2]) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const __m256i qx = _mm256_loadu_si256((const __m256i*)x[b].qs);
        const __m256i ax = _mm256_abs_epi8(qx);
        const float dx = x[b].d;
        const __m256i qw0 = _mm256_loadu_si256((const __m256i*)w0[b].qs);
        const __m256i qw1 = _mm256_loadu_si256((const __m256i*)w1[b].qs);
        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(qw0, qx)), ones16)), _mm256_set1_ps(f16_to_f32(w0[b].d) * dx), a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(qw1, qx)), ones16)), _mm256_set1_ps(f16_to_f32(w1[b].d) * dx), a1);
    }
    out[0] = hsum256(a0);
    out[1] = hsum256(a1);
}

static inline void dot_q8q8_1x4(const BlockQ8_0* w, const XBlockQ8* x0, const XBlockQ8* x1, const XBlockQ8* x2, const XBlockQ8* x3, int nb, float out[4]) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const float dw = f16_to_f32(w[b].d);
        const __m256i qw = _mm256_loadu_si256((const __m256i*)w[b].qs);
        const __m256i q0 = _mm256_loadu_si256((const __m256i*)x0[b].qs);
        const __m256i q1 = _mm256_loadu_si256((const __m256i*)x1[b].qs);
        const __m256i q2 = _mm256_loadu_si256((const __m256i*)x2[b].qs);
        const __m256i q3 = _mm256_loadu_si256((const __m256i*)x3[b].qs);
        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(q0), _mm256_sign_epi8(qw, q0)), ones16)), _mm256_set1_ps(dw * x0[b].d), a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(q1), _mm256_sign_epi8(qw, q1)), ones16)), _mm256_set1_ps(dw * x1[b].d), a1);
        a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(q2), _mm256_sign_epi8(qw, q2)), ones16)), _mm256_set1_ps(dw * x2[b].d), a2);
        a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(q3), _mm256_sign_epi8(qw, q3)), ones16)), _mm256_set1_ps(dw * x3[b].d), a3);
    }
    out[0] = hsum256(a0); out[1] = hsum256(a1); out[2] = hsum256(a2); out[3] = hsum256(a3);
}

static inline float dot_q8q8_1x1(const BlockQ8_0* w, const XBlockQ8* x, int nb) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const __m256i qw = _mm256_loadu_si256((const __m256i*)w[b].qs);
        const __m256i qx = _mm256_loadu_si256((const __m256i*)x[b].qs);
        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(qx), _mm256_sign_epi8(qw, qx)), ones16);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(f16_to_f32(w[b].d) * x[b].d), acc);
    }
    return hsum256(acc);
}

static inline void dot_bf16_4x1(const uint16_t* w, const float* x0, const float* x1, const float* x2, const float* x3, int K, float out[4]) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        __m256 wf = load_bf16_8(w + k);
        a0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x0 + k), a0);
        a1 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x1 + k), a1);
        a2 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x2 + k), a2);
        a3 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x3 + k), a3);
    }
    out[0] = hsum256(a0); out[1] = hsum256(a1); out[2] = hsum256(a2); out[3] = hsum256(a3);
    for (; k < K; k++) {
        float wf = bf16_to_f32(w[k]);
        out[0] += wf * x0[k]; out[1] += wf * x1[k]; out[2] += wf * x2[k]; out[3] += wf * x3[k];
    }
}

static inline float dot_bf16_1x1(const uint16_t* w, const float* x, int K) {
    __m256 acc = _mm256_setzero_ps();
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        acc = _mm256_fmadd_ps(load_bf16_8(w + k), _mm256_loadu_ps(x + k), acc);
    }
    float s = hsum256(acc);
    for (; k < K; k++) s += bf16_to_f32(w[k]) * x[k];
    return s;
}

static inline void dot_f16_4x1(const uint16_t* w, const float* x0, const float* x1, const float* x2, const float* x3, int K, float out[4]) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        __m256 wf = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w + k)));
        a0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x0 + k), a0);
        a1 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x1 + k), a1);
        a2 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x2 + k), a2);
        a3 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x3 + k), a3);
    }
    out[0] = hsum256(a0); out[1] = hsum256(a1); out[2] = hsum256(a2); out[3] = hsum256(a3);
    for (; k < K; k++) {
        float wf = f16_to_f32(w[k]);
        out[0] += wf * x0[k]; out[1] += wf * x1[k]; out[2] += wf * x2[k]; out[3] += wf * x3[k];
    }
}

static inline float dot_f16_1x1(const uint16_t* w, const float* x, int K) {
    __m256 acc = _mm256_setzero_ps();
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        acc = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(w + k))), _mm256_loadu_ps(x + k), acc);
    }
    float s = hsum256(acc);
    for (; k < K; k++) s += f16_to_f32(w[k]) * x[k];
    return s;
}

static inline void dot_f32_4x1(const float* w, const float* x0, const float* x1, const float* x2, const float* x3, int K, float out[4]) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        __m256 wf = _mm256_loadu_ps(w + k);
        a0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x0 + k), a0);
        a1 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x1 + k), a1);
        a2 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x2 + k), a2);
        a3 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x3 + k), a3);
    }
    out[0] = hsum256(a0); out[1] = hsum256(a1); out[2] = hsum256(a2); out[3] = hsum256(a3);
    for (; k < K; k++) {
        float wf = w[k];
        out[0] += wf * x0[k]; out[1] += wf * x1[k]; out[2] += wf * x2[k]; out[3] += wf * x3[k];
    }
}

static inline float dot_f32_1x1(const float* w, const float* x, int K) {
    __m256 acc = _mm256_setzero_ps();
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(w + k), _mm256_loadu_ps(x + k), acc);
    }
    float s = hsum256(acc);
    for (; k < K; k++) s += w[k] * x[k];
    return s;
}

} // namespace

extern "C" {

uint8_t* tf_vis_decode(const uint8_t* buf, int len, int* out_w, int* out_h) {
    int nc = 0;
    return stbi_load_from_memory(buf, len, out_w, out_h, &nc, 3);
}

void tf_vis_free(void* p) {
    stbi_image_free(p);
}

void tf_vis_mm_q8_0(const void* w_raw, const float* x, float* y, int m, int n, int k, int k_pad, const float* bias) {
    const int nb = k_pad / 32;
    const BlockQ8_0* w = (const BlockQ8_0*)w_raw;
    std::vector<XBlockQ8> xq;
    quantize_x_q8(x, m, k, k_pad, xq);
    constexpr int MC = 64;
    parallel_for(n, [&](int n0, int n1) {
        for (int m0 = 0; m0 < m; m0 += MC) {
            const int m1 = std::min(m, m0 + MC);
            int row = n0;
            for (; row + 1 < n1; row += 2) {
                const BlockQ8_0* w0 = w + (size_t)row * nb;
                const BlockQ8_0* w1 = w0 + nb;
                const float b0 = bias ? bias[row] : 0.0f;
                const float b1 = bias ? bias[row + 1] : 0.0f;
                int i = m0;
                for (; i + 3 < m1; i += 4) {
                    float o0[4], o1[4];
                    dot_q8q8_2x4(w0, w1,
                        xq.data() + (size_t)i * nb,
                        xq.data() + (size_t)(i + 1) * nb,
                        xq.data() + (size_t)(i + 2) * nb,
                        xq.data() + (size_t)(i + 3) * nb,
                        nb, o0, o1);
                    y[(size_t)i * n + row] = o0[0] + b0;
                    y[(size_t)(i + 1) * n + row] = o0[1] + b0;
                    y[(size_t)(i + 2) * n + row] = o0[2] + b0;
                    y[(size_t)(i + 3) * n + row] = o0[3] + b0;
                    y[(size_t)i * n + row + 1] = o1[0] + b1;
                    y[(size_t)(i + 1) * n + row + 1] = o1[1] + b1;
                    y[(size_t)(i + 2) * n + row + 1] = o1[2] + b1;
                    y[(size_t)(i + 3) * n + row + 1] = o1[3] + b1;
                }
                for (; i < m1; i++) {
                    float o[2];
                    dot_q8q8_2x1(w0, w1, xq.data() + (size_t)i * nb, nb, o);
                    y[(size_t)i * n + row] = o[0] + b0;
                    y[(size_t)i * n + row + 1] = o[1] + b1;
                }
            }
            if (row < n1) {
                const BlockQ8_0* wr = w + (size_t)row * nb;
                const float b = bias ? bias[row] : 0.0f;
                int i = m0;
                for (; i + 3 < m1; i += 4) {
                    float out[4];
                    dot_q8q8_1x4(wr,
                        xq.data() + (size_t)i * nb,
                        xq.data() + (size_t)(i + 1) * nb,
                        xq.data() + (size_t)(i + 2) * nb,
                        xq.data() + (size_t)(i + 3) * nb,
                        nb, out);
                    y[(size_t)i * n + row] = out[0] + b;
                    y[(size_t)(i + 1) * n + row] = out[1] + b;
                    y[(size_t)(i + 2) * n + row] = out[2] + b;
                    y[(size_t)(i + 3) * n + row] = out[3] + b;
                }
                for (; i < m1; i++) {
                    y[(size_t)i * n + row] = dot_q8q8_1x1(wr, xq.data() + (size_t)i * nb, nb) + b;
                }
            }
        }
    });
}

void tf_vis_mm_bf16(const uint16_t* w, const float* x, float* y, int m, int n, int k, const float* bias) {
    const int blocks_m = (m + 3) / 4;
    parallel_for(n, [&](int n0, int n1) {
        for (int row = n0; row < n1; row++) {
            const uint16_t* wr = w + (size_t)row * k;
            const float b = bias ? bias[row] : 0.0f;
            for (int bm = 0; bm < blocks_m; bm++) {
                int i = bm * 4;
                if (i + 3 < m) {
                    float out[4];
                    dot_bf16_4x1(wr, x + (size_t)i * k, x + (size_t)(i + 1) * k, x + (size_t)(i + 2) * k, x + (size_t)(i + 3) * k, k, out);
                    y[(size_t)i * n + row] = out[0] + b;
                    y[(size_t)(i + 1) * n + row] = out[1] + b;
                    y[(size_t)(i + 2) * n + row] = out[2] + b;
                    y[(size_t)(i + 3) * n + row] = out[3] + b;
                } else {
                    for (int t = i; t < m; t++) {
                        y[(size_t)t * n + row] = dot_bf16_1x1(wr, x + (size_t)t * k, k) + b;
                    }
                }
            }
        }
    });
}

void tf_vis_mm_f16(const uint16_t* w, const float* x, float* y, int m, int n, int k, const float* bias) {
    const int blocks_m = (m + 3) / 4;
    parallel_for(n, [&](int n0, int n1) {
        for (int row = n0; row < n1; row++) {
            const uint16_t* wr = w + (size_t)row * k;
            const float b = bias ? bias[row] : 0.0f;
            for (int bm = 0; bm < blocks_m; bm++) {
                int i = bm * 4;
                if (i + 3 < m) {
                    float out[4];
                    dot_f16_4x1(wr, x + (size_t)i * k, x + (size_t)(i + 1) * k, x + (size_t)(i + 2) * k, x + (size_t)(i + 3) * k, k, out);
                    y[(size_t)i * n + row] = out[0] + b;
                    y[(size_t)(i + 1) * n + row] = out[1] + b;
                    y[(size_t)(i + 2) * n + row] = out[2] + b;
                    y[(size_t)(i + 3) * n + row] = out[3] + b;
                } else {
                    for (int t = i; t < m; t++) {
                        y[(size_t)t * n + row] = dot_f16_1x1(wr, x + (size_t)t * k, k) + b;
                    }
                }
            }
        }
    });
}

void tf_vis_mm_f32(const float* w, const float* x, float* y, int m, int n, int k, const float* bias) {
    const int blocks_m = (m + 3) / 4;
    parallel_for(n, [&](int n0, int n1) {
        for (int row = n0; row < n1; row++) {
            const float* wr = w + (size_t)row * k;
            const float b = bias ? bias[row] : 0.0f;
            for (int bm = 0; bm < blocks_m; bm++) {
                int i = bm * 4;
                if (i + 3 < m) {
                    float out[4];
                    dot_f32_4x1(wr, x + (size_t)i * k, x + (size_t)(i + 1) * k, x + (size_t)(i + 2) * k, x + (size_t)(i + 3) * k, k, out);
                    y[(size_t)i * n + row] = out[0] + b;
                    y[(size_t)(i + 1) * n + row] = out[1] + b;
                    y[(size_t)(i + 2) * n + row] = out[2] + b;
                    y[(size_t)(i + 3) * n + row] = out[3] + b;
                } else {
                    for (int t = i; t < m; t++) {
                        y[(size_t)t * n + row] = dot_f32_1x1(wr, x + (size_t)t * k, k) + b;
                    }
                }
            }
        }
    });
}

// Vector exp(x) on AVX2+FMA (accuracy < 2e-7 on [-87..88])
static inline __m256 exp256(__m256 x) {
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.33654475f));
    x = _mm256_min_ps(x, _mm256_set1_ps(88.72283905f));
    __m256 fx = _mm256_fmadd_ps(x, _mm256_set1_ps(1.44269504088896341f), _mm256_set1_ps(0.5f));
    __m256 tmp = _mm256_floor_ps(fx);
    __m256 z = _mm256_fnmadd_ps(tmp, _mm256_set1_ps(0.693359375f), x);
    z = _mm256_fnmadd_ps(tmp, _mm256_set1_ps(-2.12194440e-4f), z);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(5.0000001201e-1f));
    __m256 z2 = _mm256_mul_ps(z, z);
    y = _mm256_fmadd_ps(y, z2, z);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
    __m256i emm0 = _mm256_cvttps_epi32(_mm256_add_ps(tmp, _mm256_set1_ps(127.0f)));
    emm0 = _mm256_slli_epi32(emm0, 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(emm0));
}

void tf_vis_gelu_tanh(float* data, int n) {
    constexpr float K = 0.7978845608028654f; // sqrt(2 / pi)
    const int chunks = (n + 4095) / 4096;
    parallel_for(chunks, [&](int c0, int c1) {
        const __m256 half = _mm256_set1_ps(0.5f);
        const __m256 one = _mm256_set1_ps(1.0f);
        const __m256 kc = _mm256_set1_ps(K);
        const __m256 c3 = _mm256_set1_ps(0.044715f);
        const __m256 neg2 = _mm256_set1_ps(-2.0f);
        const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
        const __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x80000000));
        int s = c0 * 4096;
        int e = std::min(n, c1 * 4096);
        int i = s;
        for (; i + 8 <= e; i += 8) {
            __m256 z = _mm256_loadu_ps(data + i);
            __m256 z2 = _mm256_mul_ps(z, z);
            __m256 u = _mm256_mul_ps(kc, _mm256_fmadd_ps(c3, _mm256_mul_ps(z2, z), z));
            __m256 em = exp256(_mm256_mul_ps(neg2, _mm256_and_ps(u, abs_mask)));
            __m256 th = _mm256_div_ps(_mm256_sub_ps(one, em), _mm256_add_ps(one, em));
            th = _mm256_or_ps(th, _mm256_and_ps(u, sign_mask));
            __m256 res = _mm256_mul_ps(_mm256_mul_ps(half, z), _mm256_add_ps(one, th));
            _mm256_storeu_ps(data + i, res);
        }
        for (; i < e; i++) {
            float z = data[i];
            data[i] = 0.5f * z * (1.0f + std::tanh(K * (z + 0.044715f * z * z * z)));
        }
    });
}

// Bidirectional ViT attention: packing K, V per head into L2 (677 KB) + 4 queries at once + AVX2 exp256
void tf_vis_attn(const float* qkv, float* out, int n_pos, int n_head, int d_head) {
    const int embd = n_head * d_head;
    const int stride = 3 * embd;
    const float scale = 1.0f / std::sqrt((float)d_head);
    parallel_for(n_head, [&](int h0, int h1) {
        std::vector<float> kh((size_t)n_pos * d_head);
        std::vector<float> vh((size_t)n_pos * d_head);
        std::vector<float> s0(n_pos), s1(n_pos), s2(n_pos), s3(n_pos);
        std::vector<float> acc0(d_head), acc1(d_head), acc2(d_head), acc3(d_head);
        for (int h = h0; h < h1; h++) {
            for (int i = 0; i < n_pos; i++) {
                const float* src = qkv + (size_t)i * stride + h * d_head;
                std::memcpy(kh.data() + (size_t)i * d_head, src + embd, (size_t)d_head * sizeof(float));
                std::memcpy(vh.data() + (size_t)i * d_head, src + 2 * embd, (size_t)d_head * sizeof(float));
            }
            int iq = 0;
            for (; iq + 3 < n_pos; iq += 4) {
                const float* q0 = qkv + (size_t)iq * stride + h * d_head;
                const float* q1 = qkv + (size_t)(iq + 1) * stride + h * d_head;
                const float* q2 = qkv + (size_t)(iq + 2) * stride + h * d_head;
                const float* q3 = qkv + (size_t)(iq + 3) * stride + h * d_head;
                float mx0 = -1e30f, mx1 = -1e30f, mx2 = -1e30f, mx3 = -1e30f;
                for (int ik = 0; ik < n_pos; ik++) {
                    const float* k = kh.data() + (size_t)ik * d_head;
                    float d[4];
                    dot_f32_4x1(k, q0, q1, q2, q3, d_head, d);
                    d[0] *= scale; d[1] *= scale; d[2] *= scale; d[3] *= scale;
                    s0[ik] = d[0]; s1[ik] = d[1]; s2[ik] = d[2]; s3[ik] = d[3];
                    if (d[0] > mx0) mx0 = d[0];
                    if (d[1] > mx1) mx1 = d[1];
                    if (d[2] > mx2) mx2 = d[2];
                    if (d[3] > mx3) mx3 = d[3];
                }
                auto softmax_row = [&](std::vector<float>& sc, float mx) -> float {
                    __m256 vmx = _mm256_set1_ps(mx), vsum = _mm256_setzero_ps();
                    int ik = 0;
                    for (; ik + 8 <= n_pos; ik += 8) {
                        __m256 p = exp256(_mm256_sub_ps(_mm256_loadu_ps(sc.data() + ik), vmx));
                        _mm256_storeu_ps(sc.data() + ik, p);
                        vsum = _mm256_add_ps(vsum, p);
                    }
                    float sum = hsum256(vsum);
                    for (; ik < n_pos; ik++) {
                        float p = std::exp(sc[ik] - mx);
                        sc[ik] = p;
                        sum += p;
                    }
                    return 1.0f / (sum > 0.0f ? sum : 1.0f);
                };
                const float inv0 = softmax_row(s0, mx0);
                const float inv1 = softmax_row(s1, mx1);
                const float inv2 = softmax_row(s2, mx2);
                const float inv3 = softmax_row(s3, mx3);
                std::fill(acc0.begin(), acc0.end(), 0.0f);
                std::fill(acc1.begin(), acc1.end(), 0.0f);
                std::fill(acc2.begin(), acc2.end(), 0.0f);
                std::fill(acc3.begin(), acc3.end(), 0.0f);
                for (int ik = 0; ik < n_pos; ik++) {
                    const float w0 = s0[ik] * inv0, w1 = s1[ik] * inv1, w2 = s2[ik] * inv2, w3 = s3[ik] * inv3;
                    const float* v = vh.data() + (size_t)ik * d_head;
                    const __m256 vw0 = _mm256_set1_ps(w0), vw1 = _mm256_set1_ps(w1), vw2 = _mm256_set1_ps(w2), vw3 = _mm256_set1_ps(w3);
                    int j = 0;
                    for (; j + 8 <= d_head; j += 8) {
                        __m256 vv = _mm256_loadu_ps(v + j);
                        _mm256_storeu_ps(acc0.data() + j, _mm256_fmadd_ps(vw0, vv, _mm256_loadu_ps(acc0.data() + j)));
                        _mm256_storeu_ps(acc1.data() + j, _mm256_fmadd_ps(vw1, vv, _mm256_loadu_ps(acc1.data() + j)));
                        _mm256_storeu_ps(acc2.data() + j, _mm256_fmadd_ps(vw2, vv, _mm256_loadu_ps(acc2.data() + j)));
                        _mm256_storeu_ps(acc3.data() + j, _mm256_fmadd_ps(vw3, vv, _mm256_loadu_ps(acc3.data() + j)));
                    }
                    for (; j < d_head; j++) {
                        float vv = v[j];
                        acc0[j] += w0 * vv; acc1[j] += w1 * vv; acc2[j] += w2 * vv; acc3[j] += w3 * vv;
                    }
                }
                std::memcpy(out + (size_t)iq * embd + h * d_head, acc0.data(), (size_t)d_head * sizeof(float));
                std::memcpy(out + (size_t)(iq + 1) * embd + h * d_head, acc1.data(), (size_t)d_head * sizeof(float));
                std::memcpy(out + (size_t)(iq + 2) * embd + h * d_head, acc2.data(), (size_t)d_head * sizeof(float));
                std::memcpy(out + (size_t)(iq + 3) * embd + h * d_head, acc3.data(), (size_t)d_head * sizeof(float));
            }
            for (; iq < n_pos; iq++) {
                const float* q = qkv + (size_t)iq * stride + h * d_head;
                float mx = -1e30f;
                for (int ik = 0; ik < n_pos; ik++) {
                    float d = dot_f32_1x1(q, kh.data() + (size_t)ik * d_head, d_head) * scale;
                    s0[ik] = d;
                    if (d > mx) mx = d;
                }
                __m256 vmx = _mm256_set1_ps(mx), vsum = _mm256_setzero_ps();
                int ik = 0;
                for (; ik + 8 <= n_pos; ik += 8) {
                    __m256 p = exp256(_mm256_sub_ps(_mm256_loadu_ps(s0.data() + ik), vmx));
                    _mm256_storeu_ps(s0.data() + ik, p);
                    vsum = _mm256_add_ps(vsum, p);
                }
                float sum = hsum256(vsum);
                for (; ik < n_pos; ik++) {
                    float p = std::exp(s0[ik] - mx);
                    s0[ik] = p;
                    sum += p;
                }
                const float inv = 1.0f / (sum > 0.0f ? sum : 1.0f);
                std::fill(acc0.begin(), acc0.end(), 0.0f);
                for (int ik = 0; ik < n_pos; ik++) {
                    const float w = s0[ik] * inv;
                    const float* v = vh.data() + (size_t)ik * d_head;
                    const __m256 vw = _mm256_set1_ps(w);
                    int j = 0;
                    for (; j + 8 <= d_head; j += 8) {
                        _mm256_storeu_ps(acc0.data() + j, _mm256_fmadd_ps(vw, _mm256_loadu_ps(v + j), _mm256_loadu_ps(acc0.data() + j)));
                    }
                    for (; j < d_head; j++) acc0[j] += w * v[j];
                }
                std::memcpy(out + (size_t)iq * embd + h * d_head, acc0.data(), (size_t)d_head * sizeof(float));
            }
        }
    });
}

} // extern "C"
