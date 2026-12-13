// [tightfit-engine] A row of a packed matrix over W vectors. The weight layout is crates/tightfit-gguf/src/pack.rs:
// a thread walks a row, the wave reads contiguous 256 bytes.
#pragma once
#include "tf.h"

// Codebook in LDS: 8 bytes per row (4 for IQ3), IQ1 is stored with a +1 shift, IQ4 as ready floats
template <int T> struct Book { static constexpr int words = 0; };
template <> struct Book<IQ2_XXS> { static constexpr int words = 512; TIGHTFIT_FN static uint at(int i) { return (uint)(IQ2XXS_GRID[i >> 1] >> 32 * (i & 1)); } };
template <> struct Book<IQ2_XS> { static constexpr int words = 1024; TIGHTFIT_FN static uint at(int i) { return (uint)(IQ2XS_GRID[i >> 1] >> 32 * (i & 1)); } };
template <> struct Book<IQ2_S> { static constexpr int words = 2048; TIGHTFIT_FN static uint at(int i) { return (uint)(IQ2S_GRID[i >> 1] >> 32 * (i & 1)); } };
template <> struct Book<IQ3_XXS> { static constexpr int words = 256; TIGHTFIT_FN static uint at(int i) { return IQ3XXS_GRID[i]; } };
template <> struct Book<IQ3_S> { static constexpr int words = 512; TIGHTFIT_FN static uint at(int i) { return IQ3S_GRID[i]; } };
template <> struct Book<IQ1_S> { static constexpr int words = 4096; TIGHTFIT_FN static uint at(int i) { uint v = (uint)(IQ1S_GRID[i >> 1] >> 32 * (i & 1)); return ((v & 0x7f7f7f7fu) + 0x01010101u) ^ (v & 0x80808080u); } };
template <> struct Book<IQ1_M> : Book<IQ1_S> {};
template <> struct Book<IQ4_NL> { static constexpr int words = 16; TIGHTFIT_FN static uint at(int i) { return __float_as_uint((float)KVALUES_IQ4NL[i]); } };
template <> struct Book<IQ4_XS> : Book<IQ4_NL> {};
template <int T> inline constexpr bool own_scale = !(T == Q4_K || T == Q5_K || T == IQ4_XS || T == IQ1_M || T == F16 || T == BF16);

// Computation precision. F32M is decode: float weights and inputs. F16M is prompt: two tokens in one v_pk_fma_f16, the sum of 32 products in FP16, float after that
typedef _Float16 h1; typedef h1 h2 __attribute__((ext_vector_type(2)));
struct F32M {
    typedef float V; typedef float A; static constexpr int per = 1;
    TIGHTFIT_FN static V u(uint v) { return (float)v; } TIGHTFIT_FN static V s(int v) { return (float)v; } TIGHTFIT_FN static V nl(uint word) { return __uint_as_float(word); }
    TIGHTFIT_FN static V flip(V v, uint sign) { return __uint_as_float(__float_as_uint(v) | (sign & 0x80000000u)); }
    TIGHTFIT_FN static A mac(V v, A q, A a) { return __builtin_fmaf(v, q, a); } TIGHTFIT_FN static float get(const A* a, int w) { return a[w]; } TIGHTFIT_FN static void plus(A* a, int w, float v) { a[w] += v; }
};
struct F16M {
    typedef h1 V; typedef h2 A; static constexpr int per = 2;
    TIGHTFIT_FN static V u(uint v) { return (h1)(ushort)v; } TIGHTFIT_FN static V s(int v) { return (h1)(short)v; } TIGHTFIT_FN static V nl(uint word) { return __builtin_bit_cast(h1, (ushort)word); }
    TIGHTFIT_FN static V flip(V v, uint sign) { return __builtin_copysignf16(v, __builtin_bit_cast(h1, (ushort)(sign >> 16))); }
    TIGHTFIT_FN static A mac(V v, A q, A a) { return __builtin_elementwise_fma((A){v, v}, q, a); } TIGHTFIT_FN static float get(const A* a, int w) { return (float)a[w / 2][w & 1]; } TIGHTFIT_FN static void plus(A* a, int w, float v) { a[w / 2][w & 1] += (h1)v; }
};
template <int T> inline constexpr bool needs_sum = T == Q4_K || T == Q5_K || T == IQ1_S || T == Q2_0;
TIGHTFIT_FN uint bits(uint v, int at, int n) { return v >> at & ((1u << n) - 1); }
TIGHTFIT_FN uint sign7(uint s) { return s | (__popc(s) & 1) << 7; }                                  // the eighth sign is the parity of seven
template <int W, class M, class X> TIGHTFIT_FN void mac(typename M::A* a, typename M::V v, const X& q, int i) { for (int w = 0; w < W / M::per; w++) a[w] = M::mac(v, q(i, w), a[w]); }
// 4 weights from a codebook word with signs signs[at..at+4)
template <int W, class M, class X> TIGHTFIT_FN void mac4(typename M::A* a, uint grid, uint signs, int at, const X& q, int i) { for (int j = 0; j < 4; j++) mac<W, M>(a, M::flip(M::u(grid >> 8 * j & 255), signs << (31 - at - j)), q, i + j); }
template <int W, class M> TIGHTFIT_FN void add(float* acc, const typename M::A* a, float s) { for (int w = 0; w < W; w++) acc[w] = __builtin_fmaf(s, M::get(a, w), acc[w]); }
template <int W, class M> TIGHTFIT_FN void shift(typename M::A* a, const float* z, float s) { for (int w = 0; w < W; w++) M::plus(a, w, s * z[w]); }

// One group of 32 weights: p(k) is word k of the block, d the scale, q(i, w) input i of the group (per M::per vectors), z the sums of 32 inputs
template <int T, int W, class M, class P, class X> TIGHTFIT_FN void group32(const P& p, const uint* lut, float d, int g, const X& q, const float* z, float* acc) {
    // half: unsigned weights are shifted to zero, otherwise a large common sum eats the FP16 precision
    constexpr int N = W / M::per, mid = T == Q4_K ? 8 : 16; constexpr bool half = M::per == 2; typename M::A a[N] = {};
    if constexpr (T == IQ2_XXS) {
        const uint i = p(2 * g), s = p(2 * g + 1);
        for (int l = 0; l < 4; l++) { uint e = bits(i, 8 * l, 8) * 2, n = sign7(bits(s, 7 * l, 7)); mac4<W, M>(a, lut[e], n, 0, q, l * 8); mac4<W, M>(a, lut[e + 1], n, 4, q, l * 8 + 4); }
        add<W, M>(acc, a, d * (0.5f + (float)(s >> 28)) * 0.25f);
    } else if constexpr (T == IQ3_XXS) {
        const uint s = p(16 + g), i[2] = {p(2 * g), p(2 * g + 1)};
        for (int l = 0; l < 4; l++) { uint n = sign7(bits(s, 7 * l, 7)), v = i[l >> 1] >> 16 * (l & 1); mac4<W, M>(a, lut[v & 255], n, 0, q, l * 8); mac4<W, M>(a, lut[v >> 8 & 255], n, 4, q, l * 8 + 4); }
        add<W, M>(acc, a, d * (0.5f + (float)(s >> 28)) * 0.5f);
    } else if constexpr (T == IQ2_XS || T == IQ2_S) {
        const bool S = T == IQ2_S; const uint sc = p((S ? 18 : 16) + (g >> 2)) >> 8 * (g & 3), i0 = p(S ? g : 2 * g), i1 = S ? p(8 + g) : p(2 * g + 1), h = S ? p(16 + (g >> 2)) >> 8 * (g & 3) : 0;
        for (int hf = 0; hf < 2; hf++) {
            typename M::A b[N] = {};
            for (int l = 2 * hf; l < 2 * hf + 2; l++) {
                uint e, n;
                if (S) { e = bits(i0, 8 * l, 8) | bits(h, 2 * l, 2) << 8; n = i1 >> 8 * l; } else { uint v = (hf ? i1 : i0) >> 16 * (l & 1) & 0xffff; e = v & 511; n = sign7(v >> 9); }
                mac4<W, M>(b, lut[e * 2], n, 0, q, l * 8); mac4<W, M>(b, lut[e * 2 + 1], n, 4, q, l * 8 + 4);
            }
            add<W, M>(acc, b, d * (0.5f + (float)bits(sc, 4 * hf, 4)) * 0.25f);
        }
    } else if constexpr (T == IQ3_S) {
        const uint i[2] = {p(2 * g), p(2 * g + 1)}, h = p(16 + (g >> 2)) >> 8 * (g & 3), n = p(18 + g), sc = bits(p(26), 4 * g, 4);
        for (int l = 0; l < 4; l++) { uint v = i[l >> 1] >> 16 * (l & 1), m = n >> 8 * l; mac4<W, M>(a, lut[(v & 255) | bits(h, 2 * l, 1) << 8], m, 0, q, l * 8); mac4<W, M>(a, lut[(v >> 8 & 255) | bits(h, 2 * l + 1, 1) << 8], m, 4, q, l * 8 + 4); }
        add<W, M>(acc, a, d * (float)(1 + 2 * sc));
    } else if constexpr (T == IQ1_S) {
        const uint i = p(g), h = p(8 + (g >> 1)) >> 16 * (g & 1);
        for (int l = 0; l < 4; l++) { uint e = (bits(i, 8 * l, 8) | bits(h, 3 * l, 3) << 8) * 2; for (int k = 0; k < 2; k++) for (int j = 0; j < 4; j++) mac<W, M>(a, half ? M::s((int)(lut[e + k] >> 8 * j & 255) - 1) : M::u(lut[e + k] >> 8 * j & 255), q, l * 8 + k * 4 + j); }
        shift<W, M>(a, z, (h & 0x8000 ? -1.125f : -0.875f) + (half ? 1.0f : 0.0f)); add<W, M>(acc, a, d * (float)(2 * bits(h, 12, 3) + 1));
    } else if constexpr (T == IQ1_M) {
        const uint m0 = p(12), m1 = p(13);
        const float dm = half2f((m0 >> 12 & 0xf) | ((m0 >> 24) & 0x00f0) | ((m1 >> 4) & 0x0f00) | (m1 >> 16 & 0xf000));
        const uint sg = p(12 + (g >> 2)) >> (16 * ((g >> 1) & 1) + 6 * (g & 1)), i = p(g), h = p(8 + (g >> 1)) >> 16 * (g & 1);
        for (int hf = 0; hf < 2; hf++) {
            typename M::A b[N] = {};
            for (int l = 2 * hf; l < 2 * hf + 2; l++) {
                const uint nib = h >> 4 * l, e = (bits(i, 8 * l, 8) | (nib & 7) << 8) * 2;
                const float delta = nib & 8 ? -0.125f : 0.125f;
                for (int k = 0; k < 2; k++) for (int j = 0; j < 4; j++)
                    mac<W, M>(b, (typename M::V)((float)((int)(lut[e + k] >> 8 * j & 255) - 1) + delta), q, l * 8 + k * 4 + j);
            }
            add<W, M>(acc, b, dm * (float)(2 * bits(sg, 3 * hf, 3) + 1));
        }
    } else if constexpr (T == IQ4_NL || T == IQ4_XS) {
        const int o = T == IQ4_XS ? 2 + g * 4 : 0; float s = d;
        if constexpr (T == IQ4_XS) { uint m = p(0), lo = p(1); s = half2f(m) * (float)((int)(bits(lo, 4 * g, 4) | bits(m, 16 + 2 * g, 2) << 4) - 32); }
        for (int k = 0; k < 4; k++) { uint v = p(o + k); for (int j = 0; j < 4; j++) { mac<W, M>(a, M::nl(lut[bits(v, 8 * j, 4)]), q, k * 4 + j); mac<W, M>(a, M::nl(lut[bits(v, 8 * j + 4, 4)]), q, 16 + k * 4 + j); } }
        add<W, M>(acc, a, s);
    } else if constexpr (T == Q2_0) {
        for (int k = 0; k < 2; k++) { uint v = p(2 * g + k); for (int j = 0; j < 16; j++) mac<W, M>(a, half ? M::s((int)bits(v, 2 * j, 2) - 1) : M::u(bits(v, 2 * j, 2)), q, k * 16 + j); }
        if (!half) shift<W, M>(a, z, -1.0f); add<W, M>(acc, a, d);
    } else if constexpr (T == Q8_0) {
        for (int k = 0; k < 8; k++) { uint v = p(k); for (int j = 0; j < 4; j++) mac<W, M>(a, M::s((int)(v << (24 - 8 * j)) >> 24), q, k * 4 + j); }
        add<W, M>(acc, a, d);
    } else if constexpr (T == Q4_K || T == Q5_K) {
        const uint h = p(0), s0 = p(1), s1 = p(2), s2 = p(3), c = 8 * (g & 3); uint sc, m;
        if (g < 4) { sc = bits(s0, c, 6); m = bits(s1, c, 6); } else { sc = bits(s2, c, 4) | bits(s0, c + 6, 2) << 4; m = bits(s2, c + 4, 4) | bits(s1, c + 6, 2) << 4; }
        for (int k = 0; k < 8; k++) {
            uint v = p((T == Q4_K ? 4 : 12) + g * 4 + (k >> 1)) >> 4 * (k & 1) & 0x0f0f0f0fu;
            if constexpr (T == Q5_K) v |= (p(4 + g) >> k & 0x01010101u) << 4;
            for (int j = 0; j < 4; j++) mac<W, M>(a, half ? M::s((int)(v >> 8 * j & 255) - mid) : M::u(v >> 8 * j & 255), q, k * 4 + j);
        }
        const float ds = half2f(h) * (float)sc; add<W, M>(acc, a, ds); add<W, F32M>(acc, z, (half ? ds * mid : 0.0f) - half2f(h >> 16) * (float)m);
    } else if constexpr (T == Q6_K) {
        const int n = g >> 2, c = g & 3; const uint s = p(48 + n * 2 + (c >> 1)) >> 16 * (c & 1);
        for (int hf = 0; hf < 2; hf++) {
            typename M::A b[N] = {};
            for (int k = hf * 4; k < hf * 4 + 4; k++) {
                uint v = (p(g * 4 + (k >> 1)) >> 4 * (k & 1) & 0x0f0f0f0fu) | (p(32 + g * 2 + (k >> 2)) >> 2 * (k & 3) & 0x03030303u) << 4;
                for (int j = 0; j < 4; j++) mac<W, M>(b, M::s((int)(v >> 8 * j & 255) - 32), q, k * 4 + j);
            }
            add<W, M>(acc, b, d * (float)((int)(s << (24 - 8 * hf)) >> 24));
        }
    } else if constexpr (T == F16) {
        for (int k = 0; k < 16; k++) { const uint v = p(k); mac<W, M>(a, (typename M::V)half2f(v & 0xffffu), q, 2 * k); mac<W, M>(a, (typename M::V)half2f(v >> 16), q, 2 * k + 1); }
        add<W, M>(acc, a, 1.0f);
    } else if constexpr (T == BF16) {
        for (int k = 0; k < 16; k++) { const uint v = p(k); mac<W, M>(a, (typename M::V)__uint_as_float((v & 0xffffu) << 16), q, 2 * k); mac<W, M>(a, (typename M::V)__uint_as_float(v & 0xffff0000u), q, 2 * k + 1); }
        add<W, M>(acc, a, 1.0f);
    }
}

// Blocks [b0, b1) of a row: lane is the row number inside a wave, base the start of a group of 64 rows, x the inputs [n][S] (in units of M::A),
// z the sums over 32 inputs, col(w) the column of vector w. Pointers move with the block, so all offsets inside a block are constants.
// AHEAD: all words of a block are requested at once: memory returns them in parallel rather than one by one. Needed when there are few waves on the GPU
struct Same { TIGHTFIT_FN int operator()(int w) const { return w; } };
template <int T, int W, bool AHEAD = false, class M = F32M, int S = W / M::per, class C = Same> TIGHTFIT_FN void row_mul(const uint* base, int lane, uint blocks, const uint* lut, const typename M::A* x, const typename M::V* z, float* acc, uint b0 = 0, uint b1 = ~0u, const C& col = {}) {
    constexpr int G = Ty<T>::weights / 32, P = (Ty<T>::bytes - (own_scale<T> ? 2 : 0)) / 4;
    if (b1 > blocks) b1 = blocks;
    const ushort* sc = (const ushort*)base + lane + (size_t)b0 * 64; const uint* body = base + (own_scale<T> ? blocks * 32 : 0) + lane + (size_t)b0 * P * 64;
    x += (size_t)b0 * Ty<T>::weights * S; z += (size_t)b0 * G * S * M::per;
    for (uint b = b0; b < b1; b++, body += P * 64, sc += 64, x += Ty<T>::weights * S, z += G * S * M::per) {
        const float d = own_scale<T> ? half2f(*sc) : 0.0f; uint ahead[AHEAD ? P : 1];
        if constexpr (AHEAD) {
            #pragma unroll
            for (int k = 0; k < P; k++) ahead[k] = body[k * 64];
        }
        auto p = [&](int k) { if constexpr (AHEAD) return ahead[k]; else return body[k * 64]; };
        auto step = [&](int g) {
            float zz[W]; for (int w = 0; w < W; w++) zz[w] = needs_sum<T> ? (float)z[g * S * M::per + col(w)] : 0.0f;
            group32<T, W, M>(p, lut, d, g, [&](int i, int w) { return x[(g * 32 + i) * S + col(w)]; }, zz, acc);
        };
        // In an unrolled loop the compiler loads the data of all groups of a block in advance and exceeds 64 registers
        if constexpr (M::per == 2) {
            #pragma nounroll
            for (int g = 0; g < G; g++) step(g);
        } else {
            #pragma unroll
            for (int g = 0; g < G; g++) step(g);
        }
    }
}
// HALF: the IQ4 codebook is put into LDS as FP16 numbers, not float
template <int T, int N = 256, bool HALF = false> TIGHTFIT_FN void book_init(uint* lut) { if constexpr (Book<T>::words > 0) { for (int i = threadIdx.x; i < Book<T>::words; i += N) lut[i] = HALF && (T == IQ4_NL || T == IQ4_XS) ? (uint)__builtin_bit_cast(ushort, (h1)__uint_as_float(Book<T>::at(i))) : Book<T>::at(i); __syncthreads(); } }
// Bytes per group of 64 rows, in words
template <int T> TIGHTFIT_FN size_t group_words(uint blocks) { return (size_t)blocks * Ty<T>::bytes * 16; }
