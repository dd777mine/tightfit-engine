// [tightfit-engine] Core of prompt multiplications: a group of 32 weights is unpacked once and multiplied by K tiles of 16 tokens.
// The sum of 32 products and the row accumulator are FP16, the group scale enters with one v_pk_fma_f16 for two tokens.
#pragma once
#include "pre.h"
#define GEMM_REGS __attribute__((amdgpu_num_vgpr(64)))           // 4 waves per SIMD

// Group weights lie as FP16 pairs in one register: v_pk_fma_f16 takes the needed half itself (op_sel). This makes unpacking cheaper and keeps 16 registers instead of 32.
// Which input rows are in a pair is decided by the type layout: pr(i) is the pair number of row i, hf(i) the half
template <int T> inline constexpr bool two_scales = T == IQ2_XS || T == IQ2_S || T == Q6_K || T == IQ1_M;
template <int T> inline constexpr bool uses_sum = T == Q4_K || T == Q5_K || T == IQ1_S;
template <int T> inline constexpr bool is_nl = T == IQ4_NL || T == IQ4_XS;
template <int T> inline constexpr bool is_grid = T == IQ2_XXS || T == IQ2_XS || T == IQ2_S || T == IQ3_XXS || T == IQ3_S;
template <int T> inline constexpr bool is_raw16 = T == F16 || T == BF16;
template <int T> TIGHTFIT_FN constexpr int pr(int i) { return is_nl<T> ? i & 15 : T == Q2_0 ? (i >> 4) * 8 + (i & 7) : (is_grid<T> || is_raw16<T>) ? i >> 1 : (i >> 2) * 2 + (i & 1); }
template <int T> TIGHTFIT_FN constexpr int hf(int i) { return is_nl<T> ? i >> 4 : T == Q2_0 ? i >> 3 & 1 : (is_grid<T> || is_raw16<T>) ? i & 1 : i >> 1 & 1; }
TIGHTFIT_FN h2 as_h2(uint v) { return __builtin_bit_cast(h2, v); }
TIGHTFIT_FN uint two(float a, float b) { return __builtin_bit_cast(uint, (h2){(h1)a, (h1)b}); }
// Prompt codebook in LDS as ready FP16 pairs: grids are 4 weights in two words, IQ4 a pair per byte (low and high nibble), IQ1 bytes as in decode
template <int T> inline constexpr int pwords = is_nl<T> ? 256 : is_grid<T> ? Book<T>::words * 2 : Book<T>::words;
template <int T> TIGHTFIT_FN void pbook_init(uint* lut) {
    if constexpr (pwords<T> > 0) {
        for (int i = threadIdx.x; i < pwords<T>; i += 256)
            if constexpr (is_nl<T>) lut[i] = two((float)KVALUES_IQ4NL[i & 15], (float)KVALUES_IQ4NL[i >> 4]);
            else if constexpr (is_grid<T>) { const uint v = Book<T>::at(i >> 1) >> 16 * (i & 1); lut[i] = two((float)(v & 255), (float)(v >> 8 & 255)); }
            else lut[i] = Book<T>::at(i);
        __syncthreads();
    }
}
// A pair of magnitudes with signs n[b], n[b + 1]: two shifts in one instruction, sign bits are inserted by v_bfi_b32
typedef ushort us2 __attribute__((ext_vector_type(2)));
TIGHTFIT_FN h2 sign2(uint mag, uint n, int b) { const us2 k = (us2){(ushort)n, (ushort)n} << (us2){(ushort)(15 - b), (ushort)(14 - b)}; return as_h2((mag & 0x7fff7fffu) | (__builtin_bit_cast(uint, k) & 0x80008000u)); }
TIGHTFIT_FN void grid4(h2* w, const uint* lut, uint e, uint n, int b) { w[0] = sign2(lut[e * 2], n, b); w[1] = sign2(lut[e * 2 + 1], n, b + 2); }
// Integers 0..255 to FP16 without conversions: 0x6400 | v is exactly 1024 + v
TIGHTFIT_FN h2 ints(uint v, int mid) { const h1 o = (h1)(-1024 - mid); return as_h2(v | 0x64006400u) + (h2){o, o}; }
TIGHTFIT_FN void quad(h2* w, uint v, int mid) { w[0] = ints(v & 0x00ff00ffu, mid); w[1] = ints(v >> 8 & 0x00ff00ffu, mid); }

// w[16] are weight pairs without scale, shifted to zero; s[0], s[1] are the half scales (s[1] only for two_scales); zc is the multiplier of the input sum
template <int T, class P> TIGHTFIT_FN void decode32(const P& p, const uint* lut, float d, int g, h2* w, float* s, float& zc) {
    if constexpr (T == IQ2_XXS) {
        const uint i = p(2 * g), n4 = p(2 * g + 1); s[0] = d * (0.5f + (float)(n4 >> 28)) * 0.25f;
        for (int l = 0; l < 4; l++) { const uint e = bits(i, 8 * l, 8) * 2, n = sign7(bits(n4, 7 * l, 7)); grid4(w + l * 4, lut, e, n, 0); grid4(w + l * 4 + 2, lut, e + 1, n, 4); }
    } else if constexpr (T == IQ3_XXS) {
        const uint n4 = p(16 + g), i[2] = {p(2 * g), p(2 * g + 1)}; s[0] = d * (0.5f + (float)(n4 >> 28)) * 0.5f;
        for (int l = 0; l < 4; l++) { const uint n = sign7(bits(n4, 7 * l, 7)), v = i[l >> 1] >> 16 * (l & 1); grid4(w + l * 4, lut, v & 255, n, 0); grid4(w + l * 4 + 2, lut, v >> 8 & 255, n, 4); }
    } else if constexpr (T == IQ2_XS || T == IQ2_S) {
        const bool S = T == IQ2_S; const uint sc = p((S ? 18 : 16) + (g >> 2)) >> 8 * (g & 3), i0 = p(S ? g : 2 * g), i1 = S ? p(8 + g) : p(2 * g + 1), h = S ? p(16 + (g >> 2)) >> 8 * (g & 3) : 0;
        for (int q = 0; q < 2; q++) s[q] = d * (0.5f + (float)bits(sc, 4 * q, 4)) * 0.25f;
        for (int l = 0; l < 4; l++) {
            uint e, n; if (S) { e = bits(i0, 8 * l, 8) | bits(h, 2 * l, 2) << 8; n = i1 >> 8 * l; } else { const uint v = (l > 1 ? i1 : i0) >> 16 * (l & 1) & 0xffff; e = v & 511; n = sign7(v >> 9); }
            grid4(w + l * 4, lut, e * 2, n, 0); grid4(w + l * 4 + 2, lut, e * 2 + 1, n, 4);
        }
    } else if constexpr (T == IQ3_S) {
        const uint i[2] = {p(2 * g), p(2 * g + 1)}, h = p(16 + (g >> 2)) >> 8 * (g & 3), n = p(18 + g); s[0] = d * (float)(1 + 2 * bits(p(26), 4 * g, 4));
        for (int l = 0; l < 4; l++) { const uint v = i[l >> 1] >> 16 * (l & 1), m = n >> 8 * l; grid4(w + l * 4, lut, (v & 255) | bits(h, 2 * l, 1) << 8, m, 0); grid4(w + l * 4 + 2, lut, (v >> 8 & 255) | bits(h, 2 * l + 1, 1) << 8, m, 4); }
    } else if constexpr (T == IQ1_S) {
        const uint i = p(g), h = p(8 + (g >> 1)) >> 16 * (g & 1); s[0] = d * (float)(2 * bits(h, 12, 3) + 1); zc = s[0] * (h & 0x8000 ? -0.125f : 0.125f);
        for (int l = 0; l < 4; l++) { const uint e = (bits(i, 8 * l, 8) | bits(h, 3 * l, 3) << 8) * 2; quad(w + l * 4, lut[e], 1); quad(w + l * 4 + 2, lut[e + 1], 1); }
    } else if constexpr (T == IQ1_M) {
        const uint m0 = p(12), m1 = p(13);
        const float dm = half2f((m0 >> 12 & 0xf) | ((m0 >> 24) & 0x00f0) | ((m1 >> 4) & 0x0f00) | (m1 >> 16 & 0xf000));
        const uint sg = p(12 + (g >> 2)) >> (16 * ((g >> 1) & 1) + 6 * (g & 1)), i = p(g), h = p(8 + (g >> 1)) >> 16 * (g & 1);
        for (int q = 0; q < 2; q++) s[q] = dm * (float)(2 * bits(sg, 3 * q, 3) + 1);
        for (int l = 0; l < 4; l++) {
            const uint nib = h >> 4 * l, e = (bits(i, 8 * l, 8) | (nib & 7) << 8) * 2;
            const h1 d1 = nib & 8 ? (h1)-0.125f : (h1)0.125f;
            quad(w + l * 4, lut[e], 1); quad(w + l * 4 + 2, lut[e + 1], 1);
            for (int k = 0; k < 4; k++) w[l * 4 + k] += (h2){d1, d1};
        }
    } else if constexpr (is_nl<T>) {
        const int o = T == IQ4_XS ? 2 + g * 4 : 0; s[0] = d;
        if constexpr (T == IQ4_XS) { const uint m = p(0), lo = p(1); s[0] = half2f(m) * (float)((int)(bits(lo, 4 * g, 4) | bits(m, 16 + 2 * g, 2) << 4) - 32); }
        for (int k = 0; k < 4; k++) { const uint v = p(o + k); for (int j = 0; j < 4; j++) w[k * 4 + j] = as_h2(lut[bits(v, 8 * j, 8)]); }
    } else if constexpr (T == Q2_0) {
        s[0] = d; for (int k = 0; k < 2; k++) { const uint v = p(2 * g + k); for (int j = 0; j < 8; j++) w[k * 8 + j] = ints(v >> 2 * j & 0x00030003u, 1); }
    } else if constexpr (T == Q8_0) {
        s[0] = d; for (int k = 0; k < 8; k++) quad(w + k * 2, p(k) ^ 0x80808080u, 128);
    } else if constexpr (T == Q4_K || T == Q5_K) {
        const uint h = p(0), s0 = p(1), s1 = p(2), s2 = p(3), c = 8 * (g & 3); uint sc, m; constexpr int mid = T == Q4_K ? 8 : 16;
        if (g < 4) { sc = bits(s0, c, 6); m = bits(s1, c, 6); } else { sc = bits(s2, c, 4) | bits(s0, c + 6, 2) << 4; m = bits(s2, c + 4, 4) | bits(s1, c + 6, 2) << 4; }
        s[0] = half2f(h) * (float)sc; zc = s[0] * mid - half2f(h >> 16) * (float)m;
        for (int k = 0; k < 8; k++) {
            uint v = p((T == Q4_K ? 4 : 12) + g * 4 + (k >> 1)) >> 4 * (k & 1) & 0x0f0f0f0fu; if constexpr (T == Q5_K) v |= (p(4 + g) >> k & 0x01010101u) << 4;
            quad(w + k * 2, v, mid);
        }
    } else if constexpr (T == Q6_K) {
        const int n = g >> 2, c = g & 3; const uint sc = p(48 + n * 2 + (c >> 1)) >> 16 * (c & 1); for (int q = 0; q < 2; q++) s[q] = d * (float)((int)(sc << (24 - 8 * q)) >> 24);
        for (int k = 0; k < 8; k++) quad(w + k * 2, (p(g * 4 + (k >> 1)) >> 4 * (k & 1) & 0x0f0f0f0fu) | (p(32 + g * 2 + (k >> 2)) >> 2 * (k & 3) & 0x03030303u) << 4, 32);
    } else if constexpr (T == F16) {
        s[0] = 1.0f; for (int k = 0; k < 16; k++) w[k] = as_h2(p(k));
    } else if constexpr (T == BF16) {
        s[0] = 1.0f / 32.0f;
        for (int k = 0; k < 16; k++) { const uint v = p(k); w[k] = (h2){(h1)(__uint_as_float((v & 0xffffu) << 16) * 32.0f), (h1)(__uint_as_float(v & 0xffff0000u) * 32.0f)}; }
    }
}
// Group weights for W tokens of one tile. x: [32][8 words], z: [16].
// Inputs are loaded 4 at a time, one group of four ahead. An empty asm (without volatile, otherwise loads become vector ones) binds the address of the next load to what is already computed:
// without it the compiler hoists all loads to the top and runs out of scalar registers
// The address is in the constant space (4) and is the only asm output: otherwise reads become vector flat_load with a wait on each
typedef const __attribute__((address_space(4))) uint cuint;
template <int T, int W> TIGHTFIT_FN void tile32(const h2* w, const h1* s, h1 zc, const h2* x, const h1* z, h2* tot) {
    constexpr int PART = two_scales<T> ? 16 : 32, H = W / 2; struct Four { uint v[4][H]; };
    cuint* xs = (cuint*)x;
    auto load = [&](int i) { Four f; for (int j = 0; j < 4; j++) for (int k = 0; k < H; k++) f.v[j][k] = xs[(i + j) * HT + k]; return f; };
    Four next = load(0);
    #pragma unroll
    for (int h = 0; h < 32; h += PART) {
        h2 a[H] = {};
        #pragma unroll
        for (int i = h; i < h + PART; i += 4) {
            const Four now = next; if (i + 4 < 32) next = load(i + 4);
            for (int j = 0; j < 4; j++) for (int k = 0; k < H; k++) a[k] = F16M::mac(w[pr<T>(i + j)][hf<T>(i + j)], __builtin_bit_cast(h2, now.v[j][k]), a[k]);
            for (int k = 0; k < H; k++) asm("" : "+s"(xs) : "v"(__builtin_bit_cast(uint, a[k])));  // all accumulators of the four come before the next address: otherwise the a[k] chains are deferred and inputs spill from SGPR
        }
        for (int k = 0; k < H; k++) tot[k] = F16M::mac(s[h / 16], a[k], tot[k]);
    }
    if constexpr (uses_sum<T>) { const h2* z2 = (const h2*)z; for (int k = 0; k < H; k++) tot[k] = F16M::mac(zc, z2[k], tot[k]); }
}
// The compiler treats an asm output with a vector input as differing between threads; readfirstlane from a scalar register costs nothing
TIGHTFIT_FN cuint* same(cuint* p) { const uint64_t v = (uint64_t)p; return (cuint*)((uint64_t)(uint)__builtin_amdgcn_readfirstlane((int)(v >> 32)) << 32 | (uint)__builtin_amdgcn_readfirstlane((int)v)); }
// A row for K tiles: the first K - 1 are full, the last has W tokens. step is the tile step in h2 words. The result in tot is raised LIFT times
// b0, b1: which blocks of the row to compute (all by default)
template <int T, int K, int W> TIGHTFIT_FN void row_tiles(const uint* base, int lane, uint blocks, const uint* lut, const h2* x, const h1* z, size_t step, h2* tot, uint b0 = 0, uint b1 = ~0u) {
    constexpr int G = Ty<T>::weights / 32, P = (Ty<T>::bytes - (own_scale<T> ? 2 : 0)) / 4;
    const ushort* sc = (const ushort*)base + lane + (size_t)b0 * 64; const uint* body = base + (own_scale<T> ? blocks * 32 : 0) + lane + (size_t)b0 * P * 64;
    if (b1 > blocks) b1 = blocks; x += (size_t)b0 * Ty<T>::weights * HT; z += (size_t)b0 * G * TW;
    for (uint b = b0; b < b1; b++, body += P * 64, sc += 64, x += Ty<T>::weights * HT, z += G * TW) {
        const float d = own_scale<T> ? half2f(*sc) : 0.0f; auto p = [&](int k) { return body[k * 64]; };
        #pragma nounroll
        for (int g = 0; g < G; g++) {
            h2 w[16]; float s[2] = {}, zc = 0; decode32<T>(p, lut, d, g, w, s, zc); const h1 sh[2] = {(h1)(s[0] * LIFT), (h1)(s[1] * LIFT)}, zh = (h1)(zc * LIFT);
            const h2* xg = x + g * 32 * HT; const h1* zg = z + g * TW;
            if constexpr (K > 1) tile32<T, TW>(w, sh, zh, xg, zg, tot);
            tile32<T, W>(w, sh, zh, xg + (K - 1) * step, zg + (K - 1) * 2 * step, tot + (K - 1) * HT);
        }
    }
}
