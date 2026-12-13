// [tightfit-engine] Unpacking quantized weights on the GPU. The unit of work is 8 weights: for all IQ types that is one codebook row.
// The arithmetic repeats crates/tightfit-gguf/src/decode.rs, the result matches bit for bit (checked by verify-gpu-codec).
#pragma once
#include <hip/hip_runtime.h>
#include "tables.h"
#define TIGHTFIT_FN __device__ __forceinline__

// Type numbers as in GGUF
enum { F16 = 1, Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23, IQ1_M = 29, BF16 = 30, Q2_0 = 42 };
template <int T> struct Ty;
#define TIGHTFIT_TY(t, w, b) template <> struct Ty<t> { static constexpr int weights = w, bytes = b; };
TIGHTFIT_TY(Q8_0, 32, 34) TIGHTFIT_TY(Q4_K, 256, 144) TIGHTFIT_TY(Q5_K, 256, 176) TIGHTFIT_TY(Q6_K, 256, 210) TIGHTFIT_TY(IQ2_XXS, 256, 66) TIGHTFIT_TY(IQ2_XS, 256, 74) TIGHTFIT_TY(IQ3_XXS, 256, 98)
TIGHTFIT_TY(IQ1_S, 256, 50) TIGHTFIT_TY(IQ4_NL, 32, 18) TIGHTFIT_TY(IQ3_S, 256, 110) TIGHTFIT_TY(IQ2_S, 256, 82) TIGHTFIT_TY(IQ4_XS, 256, 136) TIGHTFIT_TY(IQ1_M, 256, 56) TIGHTFIT_TY(F16, 32, 64) TIGHTFIT_TY(BF16, 32, 64) TIGHTFIT_TY(Q2_0, 64, 18)
#define TIGHTFIT_EACH_TYPE(X) X(Q8_0) X(Q4_K) X(Q5_K) X(Q6_K) X(IQ2_XXS) X(IQ2_XS) X(IQ3_XXS) X(IQ1_S) X(IQ4_NL) X(IQ3_S) X(IQ2_S) X(IQ4_XS) X(IQ1_M) X(Q2_0)

TIGHTFIT_FN uint u16(const uint8_t* b) { return b[0] | (uint)b[1] << 8; }
TIGHTFIT_FN uint u32(const uint8_t* b) { return u16(b) | u16(b + 2) << 16; }
TIGHTFIT_FN float half2f(uint bits16) { _Float16 h; uint16_t v = (uint16_t)bits16; __builtin_memcpy(&h, &v, 2); return (float)h; }
TIGHTFIT_FN float f16(const uint8_t* b) { return half2f(u16(b)); }
TIGHTFIT_FN void signed8(float* y, float s, uint64_t grid, uint signs) {
    for (int j = 0; j < 8; j++) { float v = s * (float)(uint)(grid >> 8 * j & 255); y[j] = signs >> j & 1 ? -v : v; }
}
TIGHTFIT_FN uint64_t pair(uint a, uint b) { return a | (uint64_t)b << 32; }

// b is the block start, g8 the number of the group of eight inside the block
template <int T> TIGHTFIT_FN void decode8(const uint8_t* b, int g8, float* y) {
#pragma clang fp contract(off)
    const float d = f16(T == Q6_K ? b + 208 : b);
    const int g = g8 >> 2, l = g8 & 3;                        // group of 32 weights and the eight inside it
    if constexpr (T == Q2_0) { uint q = u16(b + 2 + 2 * g8); for (int j = 0; j < 8; j++) y[j] = (float)((int)(q >> 2 * j & 3) - 1) * d; }
    else if constexpr (T == Q8_0) { for (int j = 0; j < 8; j++) y[j] = (float)(int8_t)b[2 + g8 * 8 + j] * d; }
    else if constexpr (T == Q4_K || T == Q5_K) {
        const uint8_t* s = b + 4; uint sc, m;
        if (g < 4) { sc = s[g] & 63; m = s[g + 4] & 63; } else { sc = (s[g + 4] & 15) | (s[g - 4] >> 6) << 4; m = (s[g + 4] >> 4) | (s[g] >> 6) << 4; }
        const float d1 = d * (float)sc, m1 = f16(b + 2) * (float)m; const uint8_t* lo = b + (T == Q4_K ? 16 : 48) + (g >> 1) * 32 + l * 8;
        for (int j = 0; j < 8; j++) { uint q = lo[j] >> 4 * (g & 1) & 15; if (T == Q5_K) q |= (b[16 + l * 8 + j] >> g & 1) << 4; y[j] = d1 * (float)q - m1; }
    } else if constexpr (T == Q6_K) {
        const int n = g >> 2, k = g & 3; const float s = d * (float)(int8_t)b[192 + n * 8 + k * 2 + (l >> 1)];
        for (int j = 0; j < 8; j++) { uint q = (b[n * 64 + (k & 1) * 32 + l * 8 + j] >> 4 * (k >> 1) & 15) | (b[128 + n * 32 + l * 8 + j] >> 2 * k & 3) << 4; y[j] = s * (float)((int)q - 32); }
    } else if constexpr (T == IQ2_XXS) { uint s = u32(b + 6 + g * 8); signed8(y, d * (0.5f + (float)(s >> 28)) * 0.25f, IQ2XXS_GRID[b[2 + g * 8 + l]], KSIGNS_IQ2XS[s >> 7 * l & 127]); }
    else if constexpr (T == IQ2_XS) { uint q = u16(b + 2 + g8 * 2); signed8(y, d * (0.5f + (float)(b[66 + g] >> (l >> 1) * 4 & 15)) * 0.25f, IQ2XS_GRID[q & 511], KSIGNS_IQ2XS[q >> 9]); }
    else if constexpr (T == IQ2_S) { uint i = b[2 + g8] | ((uint)b[66 + g] << (8 - 2 * l) & 0x300); signed8(y, d * (0.5f + (float)(b[74 + g] >> (l >> 1) * 4 & 15)) * 0.25f, IQ2S_GRID[i], b[34 + g8]); }
    else if constexpr (T == IQ3_XXS) { uint s = u32(b + 66 + g * 4); const uint8_t* q = b + 2 + g8 * 2; signed8(y, d * (0.5f + (float)(s >> 28)) * 0.5f, pair(IQ3XXS_GRID[q[0]], IQ3XXS_GRID[q[1]]), KSIGNS_IQ2XS[s >> 7 * l & 127]); }
    else if constexpr (T == IQ3_S) {
        uint h = b[66 + g], sc = b[106 + (g >> 1)] >> (g & 1) * 4 & 15; const uint8_t* q = b + 2 + g8 * 2;
        signed8(y, d * (float)(1 + 2 * sc), pair(IQ3S_GRID[q[0] | (h << (8 - 2 * l) & 256)], IQ3S_GRID[q[1] | (h << (7 - 2 * l) & 256)]), b[74 + g8]);
    } else if constexpr (T == IQ1_S) {
        uint h = u16(b + 34 + g * 2); const float dl = d * (float)(2 * (h >> 12 & 7) + 1), e = h & 0x8000 ? -0.125f : 0.125f; const uint64_t v = IQ1S_GRID[b[2 + g8] | (h >> 3 * l & 7) << 8];
        for (int j = 0; j < 8; j++) y[j] = dl * ((float)(int8_t)(v >> 8 * j) + e);
    } else if constexpr (T == IQ1_M) {
        const uint s0 = u16(b + 48), s1 = u16(b + 50), s2 = u16(b + 52), s3 = u16(b + 54);
        const float dm = half2f((s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000));
        const uint sg = u16(b + 48 + (g >> 1) * 2) >> (6 * (g & 1) + (l >= 2 ? 3 : 0));
        const float dl = dm * (float)(2 * (sg & 7) + 1);
        const uint qh = b[32 + g * 2 + (l >> 1)]; const float e = (qh & (0x08 << 4 * (l & 1))) ? -0.125f : 0.125f;
        const uint64_t v = IQ1S_GRID[b[g8] | ((qh << (8 - 4 * (l & 1))) & 0x700)];
        for (int j = 0; j < 8; j++) y[j] = dl * ((float)(int8_t)(v >> 8 * j) + e);
    } else {
        float s = d; const uint8_t* q = b + 2 + (g8 & 1) * 8;
        if constexpr (T == IQ4_XS) { uint ls = (b[4 + (g >> 1)] >> 4 * (g & 1) & 15) | (u16(b + 2) >> 2 * g & 3) << 4; s = d * (float)((int)ls - 32); q = b + 8 + g * 16 + (l & 1) * 8; }
        for (int j = 0; j < 8; j++) y[j] = s * (float)KVALUES_IQ4NL[q[j] >> 4 * (l >> 1) & 15];
    }
}
