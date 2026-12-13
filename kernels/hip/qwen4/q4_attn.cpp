// [tightfit-engine] Qwen4: full attention with quad selection. A tile of 16 tokens reads the union of its quads, the mask is 16 bits per quad.
// KV is compressed after a Hadamard 256. K: INT8 [quad][kv head][4][256] (after norm and RoPE) or 4 bits [quad][kv head][4][32 words]: a word is 8 coordinates, the low nibbles are the first 4, the high ones the next 4, code = q + 8, q in -7..7. V: 3 or 4 bits, [quad][kv head][32 groups of eight coordinates][a word per bit], a byte of a word is a token of the quad.
// S: [quad][kv head][4 K scales, 4 V scales]; the V scale is raised LIFT times and divided by 2: value = (2c - 7) * scale (2c - 15 for 4 bits).
#include "q4.h"
namespace q4 {
static constexpr int CH = 64, CK = CH * 4, QG = 2;                          // CH: quads in a chunk, CK: keys, QG: query heads per group
struct Attn {
    const h1 *q, *ky, *vy, *iq, *ik;                                        // multiplication outputs: q [token][8192] (256 q + 256 gate per head), k and v [token][512], indexer q [token][512], k [token][128]
    const float *qg, *kg, *iqg, *ikg, *rope;                                // norm weights; rope [position][cos 32, sin 32]
    int8_t* K; uint* V; h1 *S, *pool, *iring;                               // cache: pool [quad][128], iring [32][128] are raw indexer keys
    h1 *qt, *it; float* sc; uint8_t* sel; uint* list; int* cnt;             // qt [tile][head][256][16], it [tile][4][128][16], sc [token][quads], list [tile][]: quad | mask << 16
    h1 *p, *x; float* mz;                                                   // p [tile][head][chunk][256][16]: weights normalized per chunk; mz [tile][head][chunk][2][16]: logit maximum (after k_anorm the chunk multiplier) and sum
    int n, pos, cap, maxch, u0, nu, vb, few;                                         // cap: quads in the cache (step of sc, sel, list), maxch: chunks per tile (step of p); u0, nu: which tiles are computed per launch: p is large; few: a quad needed by fewer tokens of a tile is skipped
    uint64_t tree_p, tree_d; uint16_t desc[16];                                       // verification tree: ancestors, depths (4 bits) and descendant masks of each position
    int lay; const MTile* tt; const int* tl; const MAtt* sq; const float* mrope;  // lay: output layout (1 is wide); tt, tl, sq, mrope: multi-agent batch, null means one agent
};
// [tightfit-engine] Multi-agent batch: tile ti (sl is its place in the current selection part) gets the KV, position, tree and RoPE of its agent;
// token buffers are shifted to the tile start, tile buffers by the tile number; x is the usual [token][4096], q4_tpack moves it into matrix tiles
TIGHTFIT_FN Attn bind(Attn a, int ti, int sl) {
    ti = uni(ti); sl = uni(sl); const MTile& t = a.tt[ti]; const MAtt& s = a.sq[uni(t.slot)];
    a.K = uni(s.K); a.V = uni(s.V); a.S = uni(s.S); a.pool = uni(s.pool); a.iring = uni(s.iring);
    const int off = uni(t.off); a.q += (size_t)off * 2 * AH * AD; a.ky += (size_t)off * KV * AD; a.vy += (size_t)off * KV * AD; a.iq += (size_t)off * IH * ID; if (a.ik) a.ik += (size_t)off * ID; a.x += (size_t)off * OD;
    a.qt += (size_t)ti * AH * AD * TW; a.it += (size_t)ti * IH * ID * TW; a.list += (size_t)ti * a.cap; a.cnt += ti; a.sc += (size_t)sl * TW * a.cap; a.sel += (size_t)sl * TW * a.cap;
    a.n = uni(t.n); a.pos = uni(t.pos); a.rope = a.mrope + (size_t)ti * MROPE * 64 - (size_t)(a.pos & ~3) * 64; a.tree_p = uni64(t.tree_p); a.tree_d = uni64(t.tree_d); for (int i = 0; i < 16; i++) a.desc[i] = (uint16_t)uni(t.desc[i]); return a;
}
// Descendant mask without indexing by a variable number: otherwise the compiler keeps the whole parameter struct on the stack
TIGHTFIT_FN uint pick(const uint16_t (&d)[16], int i) { uint r = 0;
    #pragma unroll
    for (int j = 0; j < 16; j++) r |= i == j ? (uint)d[j] : 0u;
    return r; }
TIGHTFIT_FN float rot(const float* r, float v, float other, int i) { const float c = r[i & 31], s = r[32 + (i & 31)]; return i < 32 ? v * c - other * s : v * c + other * s; }
// The Hadamard 256 is orthonormal: a thread per coordinate, C numbers per thread; buf is LDS for 256 * C
template <int C> TIGHTFIT_FN void fwht(float* buf, float* v) {
    const int t = threadIdx.x;
    #pragma nounroll
    for (int k = 1; k < 256; k <<= 1) { for (int i = 0; i < C; i++) buf[i * 256 + t] = v[i]; __syncthreads(); for (int i = 0; i < C; i++) { const float o = buf[i * 256 + (t ^ k)]; v[i] = t & k ? o - v[i] : v[i] + o; } __syncthreads(); }
    for (int i = 0; i < C; i++) v[i] *= 0.0625f;
}
// Keys and values into the cache: a group per token and kv head
template <bool MT> __global__ void __launch_bounds__(256) k_akv(Attn a) {
    int bx = blockIdx.x; if constexpr (MT) { a = bind(a, bx / (TW * KV), 0); bx %= TW * KV; if ((bx >> 1) >= a.n) return; }
    __shared__ float red[512]; __shared__ int code[256]; const int w = bx >> 1, h = bx & 1, t = threadIdx.x, p = a.pos + w, rp = a.pos + (a.tree_p ? (int)(a.tree_d >> (w * 4) & 15) : w); const size_t row = (size_t)(p >> 2) * KV + h; float v = DROP * (float)a.ky[rx(KV * AD, h * AD + t, w)];
    v *= a.kg[t] / sqrtf(reduce1<256>(red, v * v) / AD + QEPS); red[t] = v; __syncthreads(); if (t < ROT) v = rot(a.rope + (size_t)rp * 64, v, red[t ^ 32], t);
    __syncthreads(); float x[2] = {v, (float)a.vy[rx(KV * AD, h * AD + t, w)]}; fwht<2>(red, x);
    // Key: step by the largest. Value: the step best for a normal distribution
    // vb: V bits, bit 16 means 4-bit keys (TIGHTFIT_K=4): step m/7, code q + 8 by nibbles
    const int vbits = a.vb & 15; const bool k4 = a.vb >> 4 & 1; __shared__ int kc[256];
    float m = fabsf(x[0]); reduce<256, 1, true>(red, &m); const float z = sqrtf(reduce1<256>(red, x[1] * x[1]) / AD), ks = m / (k4 ? 7.0f : 127.0f), vs = z * (vbits == 3 ? 0.5860f : 0.3352f); const int H = 1 << (vbits - 1);
    if (k4) kc[t] = m > 0 ? min(max(__float2int_rn(x[0] / ks), -7), 7) + 8 : 8;
    else a.K[(row * 4 + (p & 3)) * AD + t] = (int8_t)(m > 0 ? __float2int_rn(x[0] / ks) : 0);
    code[t] = z > 0 ? min(max((int)floorf(x[1] / vs) + H, 0), 2 * H - 1) : H; __syncthreads();
    if (k4 && t < 32) { uint o = 0; for (int j = 0; j < 4; j++) o |= (uint)(kc[t * 8 + j] | kc[t * 8 + 4 + j] << 4) << (8 * j); ((uint*)a.K)[(row * 4 + (p & 3)) * (AD / 8) + t] = o; }
    if (t < 32) for (int b = 0; b < vbits; b++) { uint o = 0; for (int j = 0; j < 8; j++) o |= (code[t * 8 + j] >> b & 1) << j; ((uint8_t*)(a.V + (row * 32 + t) * vbits + b))[p & 3] = (uint8_t)o; }
    if (t == 0) { a.S[row * 8 + (p & 3)] = (h1)ks; a.S[row * 8 + 4 + (p & 3)] = (h1)(0.5f * vs); }
}
// Queries: norm, RoPE, division by 16 (root of 256). N is the head size and threads in a group, H heads; q: [token][stride]
template <int N, int STEP> TIGHTFIT_FN void queries(const h1* q, int stride, const float* g, const float* rope, int pos, int n, h1* o, int H, float scale, uint64_t tree_p, uint64_t tree_d, int bx) {
    __shared__ float red[TW * N]; const int u = bx / H, h = bx % H, t = threadIdx.x; float v[TW], s[TW];
    for (int i = 0; i < TW; i++) { v[i] = DROP * (float)q[rx(stride, h * STEP + t, u * TW + i)]; red[i * N + t] = v[i] * v[i]; } __syncthreads();
    constexpr int M = N / 16; if (t < 16) for (int i = 0; i < TW; i++) { s[i] = 0; for (int j = 0; j < M; j++) s[i] += red[i * N + t + j * 16]; } __syncthreads(); if (t < 16) for (int i = 0; i < TW; i++) red[i * N + t] = s[i]; __syncthreads();
    for (int i = 0; i < TW; i++) { float z = 0; for (int j = 0; j < 16; j++) z += red[i * N + j]; v[i] *= g[t] / sqrtf(z / N + QEPS); } __syncthreads();
    if (t < ROT) for (int i = 0; i < TW; i++) red[i * N + t] = v[i];
    __syncthreads(); if (t < ROT) for (int i = 0; i < TW; i++) { const int w = min(u * TW + i, n - 1), rp = pos + (tree_p ? (int)(tree_d >> (w * 4) & 15) : w); v[i] = rot(rope + (size_t)rp * 64, v[i], red[i * N + (t ^ 32)], t); }
    if constexpr (N == 256) { __syncthreads(); fwht<TW>(red, v); }          // keys are rotated the same way: the product does not change
    h2* d = (h2*)(o + ((size_t)(u * H + h) * N + t) * TW); for (int i = 0; i < HT; i++) d[i] = pack2(v[2 * i] * scale, v[2 * i + 1] * scale);
}
template <bool MT> __global__ void __launch_bounds__(256) k_aq(Attn a) { int bx = blockIdx.x; if constexpr (MT) { a = bind(a, bx / AH, 0); bx %= AH; } queries<AD, 2 * AD>(a.q, 2 * AH * AD, a.qg, a.rope, a.pos, a.n, a.qt, AH, 1.0f / 16.0f, a.tree_p, a.tree_d, bx); }
template <bool MT> __global__ void __launch_bounds__(128) k_aiq(Attn a) { int bx = blockIdx.x; if constexpr (MT) { a = bind(a, bx / IH, 0); bx %= IH; } queries<ID, ID>(a.iq, IH * ID, a.iqg, a.rope, a.pos, a.n, a.it, IH, 1.0f / 16.0f, a.tree_p, a.tree_d, bx); }
// Shared key of each quad that the batch completes: mean of raw keys, norm, rotation to the first position
template <bool MT> __global__ void __launch_bounds__(128) k_apool(Attn a) {
    int bx = blockIdx.x; if constexpr (MT) { a = bind(a, bx / 5, 0); bx %= 5; if (a.tree_p || bx >= (a.pos + a.n) / 4 - a.pos / 4) return; }   // tree: commit_tree computes the quad key
    __shared__ float red[128]; const int b = (a.pos >> 2) + bx, t = threadIdx.x; float v = 0;
    for (int i = 0; i < 4; i++) { const int p = b * 4 + i, w = p - a.pos; v += (float)((w < 0 || !a.ik) ? a.iring[rx(ID, t, p & (RG - 1))] : a.ik[rx(ID, t, w)]); } v *= 0.25f * DROP;
    v *= a.ikg[t] / sqrtf(reduce1<128>(red, v * v) / ID + QEPS); red[t] = v; __syncthreads(); if (t < ROT) v = rot(a.rope + (size_t)b * 4 * 64, v, red[t ^ 32], t); a.pool[rx(ID, t, b)] = (h1)v;
}
// Quad score: sum of positive products over 4 heads. A thread per quad
template <bool MT> __global__ void __launch_bounds__(256) FEW k_aiscore(Attn a, int nch) {
    int ub = blockIdx.x / nch; if constexpr (MT) { a = bind(a, a.u0 + ub, ub); ub = 0; if ((a.pos + a.n) / 4 <= TOPB) return; }   // no selection needed: k_aisel does not read the scores
    const int u = ub, b = blockIdx.x % nch * 256 + threadIdx.x; if (b >= a.cap || (MT && b >= (a.pos + a.n + 3) >> 2)) return; const h2* k = (const h2*)(a.pool + (size_t)b * ID); float s[TW] = {};
    for (int h = 0; h < IH; h++) {
        cuint* q = (cuint*)(a.it + (size_t)(u * IH + h) * ID * TW); h2 c[HT] = {};
        for (int i = 0; i < ID / 2; i += 4) {
            const uint4 kv = *(const uint4*)(k + i); const uint kk[4] = {kv.x, kv.y, kv.z, kv.w};
            #pragma unroll
            for (int j = 0; j < 4; j++) for (int e = 0; e < 2; e++) for (int w = 0; w < HT; w++) { const h1 z = __builtin_bit_cast(h2, kk[j])[e]; c[w] = __builtin_elementwise_fma((h2){z, z}, __builtin_bit_cast(h2, (uint)q[((i + j) * 2 + e) * HT + w]), c[w]); }
        }
        for (int w = 0; w < TW; w++) s[w] += fmaxf((float)c[w / 2][w & 1], 0.0f);
    }
    for (int w = 0; w < TW; w++) a.sc[rx(a.cap, b, u * TW + w)] = s[w];
}
// The 512 best of the visible quads; with equal scores the smaller number. The threshold is found by histograms over the bits of the number, three passes
template <bool MT> __global__ void __launch_bounds__(256) k_aisel(Attn a) {
    int bx = blockIdx.x; if constexpr (MT) { a = bind(a, a.u0 + bx / TW, bx / TW); bx %= TW; if (bx >= a.n) return; }
    __shared__ uint hist[2048]; __shared__ float red[256]; const int w = bx, t = threadIdx.x, p = a.pos + w, vis = a.tree_p ? (a.pos >> 2) : ((p + 1) >> 2), last = (a.pos + a.n + 3) >> 2; uint8_t* o = a.sel + (size_t)w * a.cap; const float* s = a.sc + (size_t)w * a.cap;
    uint lo = 0, cut = vis;                                                 // take scores > threshold; among those equal to it, numbers below cut
    if (vis > TOPB) {
        int need = TOPB, sh = 21; uint eq = 0;
        #pragma nounroll
        for (int l = 0; l < 3; l++, sh = l == 1 ? 10 : 0) {
            const uint mask = l < 2 ? 2047 : 1023; for (int i = t; i < 2048; i += 256) hist[i] = 0; __syncthreads();
            for (int b = t; b < vis; b += 256) { const uint k = __float_as_uint(fabsf(s[b])); if (l == 0 || k >> (l == 1 ? 21 : 10) == lo) atomicAdd(&hist[k >> sh & mask], 1u); }
            __syncthreads(); uint c = 0; for (int i = 0; i < 8; i++) c += hist[t * 8 + i]; ((uint*)red)[t] = c; __syncthreads();
            int g = 255; while (g > 0 && (int)((uint*)red)[g] < need) need -= ((uint*)red)[g--];
            int i = g * 8 + 7; while (i > g * 8 && (int)hist[i] < need) need -= hist[i--];
            eq = hist[i]; lo = lo << (l < 2 ? 11 : 10) | i; __syncthreads();
        }
        if ((int)eq > need) {
            auto count = [&](auto f) { float c = 0; for (int b = t; b < vis; b += 256) c += f(b) ? 1.0f : 0.0f; return (int)reduce1<256>(red, c); };
            uint x = 0, y = vis; while (x < y) { const uint m = x + (y - x) / 2; if (count([&](int b) { return b <= (int)m && __float_as_uint(fabsf(s[b])) == lo; }) < need) x = m + 1; else y = m; } cut = x + 1;
        }
    }
    for (int b = t; b < last; b += 256) { const uint k = vis > TOPB && b < vis ? __float_as_uint(fabsf(s[b])) : 0; o[b] = b < vis ? vis <= TOPB || k > lo || (k == lo && b < (int)cut) : (a.tree_p ? 1 : b == vis && (p + 1 & 3)); }
}
// Quad list of a tile with token masks. Each thread walks a contiguous piece of numbers
template <bool MT> __global__ void __launch_bounds__(256) k_ailist(Attn a) {
    int bx = blockIdx.x; if constexpr (MT) { a = bind(a, a.u0 + bx, bx); bx = 0; }
    __shared__ int c[256]; const int u = bx, t = threadIdx.x, last = (a.pos + a.n + 3) >> 2, per = (last + 255) / 256, b0 = t * per, b1 = min(b0 + per, last);
    auto mask = [&](int b) { uint m = 0; for (int w = 0; w < TW && u * TW + w < a.n; w++) m |= (uint)(a.sel[(size_t)(u * TW + w) * a.cap + b] != 0) << w; return a.n - u * TW >= TW && b < (a.pos >> 2) - 4 && __popc(m) < a.few ? 0u : m; };
    int n = 0; for (int b = b0; b < b1; b++) n += mask(b) != 0; c[t] = n; __syncthreads(); int at = 0, all = 0; for (int i = 0; i < 256; i++) { at += i < t ? c[i] : 0; all += c[i]; }
    uint* o = a.list + (size_t)u * a.cap; for (int b = b0; b < b1; b++) { const uint m = mask(b); if (m) o[at++] = b | m << 16; } if (t == 0) a.cnt[u] = all;
    if (t < CH) for (int i = all + t; i < (all + CH - 1) / CH * CH; i += CH) o[i] = 0;      // chunk tail: mask 0
}
// Maximum or sum over 256 threads for 16 tokens. Thread t walks token t & 15: it reads 48 numbers from LDS, not 256 as reduce does. ALL means all threads need the answer, otherwise thread w < 16 (its token) has it in v[0]
template <bool MAX, bool ALL> TIGHTFIT_FN void reduce_tok(float* red, float* v) {
    const int t = threadIdx.x, w = t & 15; auto op = [](float a, float b) { return MAX ? fmaxf(a, b) : a + b; };
    #pragma unroll
    for (int i = 0; i < TW; i++) red[i * 256 + t] = v[i];
    __syncthreads(); float s = red[w * 256 + (t & ~15)];
    #pragma unroll
    for (int j = 1; j < 16; j++) s = op(s, red[w * 256 + (t & ~15) + j]);
    __syncthreads(); red[t] = s; __syncthreads();
    if (t < 16) { s = red[t];
        #pragma unroll
        for (int j = 1; j < 16; j++) s = op(s, red[t + j * 16]); }
    if constexpr (ALL) { __syncthreads(); if (t < 16) red[t] = s; __syncthreads();
        #pragma unroll
        for (int i = 0; i < TW; i++) v[i] = red[i]; } else v[0] = s;
    __syncthreads();
}
// Softmax of a chunk of 256 keys for 16 tokens: p are weights with their scale vs, mz the maximum and sum per token
TIGHTFIT_FN void chunk(const h2* c, float ks, float vs, h2* p, float* mz) {
    __shared__ float red[TW * 256]; const int t = threadIdx.x; float m[TW], z[TW];
    #pragma unroll
    for (int w = 0; w < HT; w++) { m[2 * w] = (float)c[w].x * ks; m[2 * w + 1] = (float)c[w].y * ks; }
    reduce_tok<true, true>(red, m);
    #pragma unroll
    for (int w = 0; w < TW; w++) { m[w] = fmaxf(m[w], -1e30f); if (t == w) mz[w] = m[w]; }
    #pragma unroll
    for (int w = 0; w < HT; w++) { z[2 * w] = __expf((float)c[w].x * ks - m[2 * w]); z[2 * w + 1] = __expf((float)c[w].y * ks - m[2 * w + 1]); p[w] = pack2(z[2 * w] * vs, z[2 * w + 1] * vs); }
    reduce_tok<false, false>(red, z); if (t < TW) mz[TW + t] = z[0];
}
// Key weights: logits and softmax within a chunk, closed keys get 0. A thread per key, QG query heads with a shared kv head
template <bool K4, bool MT> __global__ void __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(84))) k_ascore(Attn a) {
    const int G = AH / QG, v0 = blockIdx.x / (a.maxch * G); if constexpr (MT) a = bind(a, a.u0 + v0, 0);    // multi-agent batch: tile u0 + v0, its buffers are already shifted
    const int u = MT ? 0 : a.u0 + v0, ch = blockIdx.x / G % a.maxch, g = blockIdx.x % G, t = threadIdx.x; if (ch * CH >= a.cnt[u]) return;
    const uint e = a.list[(size_t)u * a.cap + ch * CH + (t >> 2)]; const int kp = (int)(e & 0xffff) * 4 + (t & 3), kvh = g * QG / (AH / KV); const size_t row = (size_t)kp / 4 * KV + kvh; const uint* k = (const uint*)(a.K + (row * 4 + (t & 3)) * (K4 ? AD / 2 : AD)); const float ks = (float)a.S[row * 8 + (t & 3)];
    // A pair of query coordinates for 16 tokens is exactly a cache line: one scalar load. The next ones load while these are computed
    h2 c[QG][HT] = {}; cuint* qb = uni((cuint*)(a.qt + (size_t)(u * AH + g * QG) * AD * TW)); struct Two { u16v h[QG]; };
    auto load = [&](int i) { Two r; for (int h = 0; h < QG; h++) r.h[h] = *(const __attribute__((address_space(4))) u16v*)(qb + h * AD * HT + i * 16); return r; };
    Two next = load(0);
    #pragma nounroll
    for (int i = 0; i < AD / 2; i += 4) {
        h2 kk[4]; if constexpr (K4) { const uint kv = k[i / 4]; quad(kk, kv & 0x0f0f0f0fu, 8); quad(kk + 2, kv >> 4 & 0x0f0f0f0fu, 8); } else { const uint2 kv = *(const uint2*)(k + i / 2); quad(kk, kv.x ^ 0x80808080u, 128); quad(kk + 2, kv.y ^ 0x80808080u, 128); }
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const Two now = next; next = load(i + j + 1); const h1 y0 = kk[j & 2][j & 1], y1 = kk[(j & 2) + 1][j & 1]; const h2 z0 = {y0, y0}, z1 = {y1, y1};
            #pragma unroll
            for (int h = 0; h < QG; h++)
                #pragma unroll
                for (int w = 0; w < HT; w++) c[h][w] = __builtin_elementwise_fma(z1, __builtin_bit_cast(h2, (uint)now.h[h][HT + w]), __builtin_elementwise_fma(z0, __builtin_bit_cast(h2, (uint)now.h[h][w]), c[h][w]));
            asm("" : "+s"(qb) : "v"(__builtin_bit_cast(uint, c[QG - 1][HT - 1])));
        }
    }
    // A closed key is minus infinity right in the accumulator
    const int lim = kp - (a.pos + u * TW); const uint cm = a.tree_p ? (lim < 0 ? 0xffffu : lim < 16 ? pick(a.desc, lim) : 0u) : (lim <= 0 ? 0xffffu : lim < 16 ? 0xffffu << lim : 0u); const uint on = e >> 16 & cm;
    #pragma unroll
    for (int w = 0; w < HT; w++) { const uint lo = on >> (2 * w) & 1 ? 0 : 0xffffu, hi = on >> (2 * w + 1) & 1 ? 0 : 0xffff0000u, m = lo | hi;
        #pragma unroll
        for (int h = 0; h < QG; h++) c[h][w] = as_h2((__builtin_bit_cast(uint, c[h][w]) & ~m) | (0xfc00fc00u & m)); }
    // Softmax inside a chunk, already with the value scale: all of p is written and read once. 1/16 is the FP16 margin
    const float k1 = fmaxf(ks, 1e-20f), vs = (float)a.S[row * 8 + 4 + (t & 3)] * 0.0625f; const size_t at = ((size_t)(v0 * AH + g * QG) * a.maxch + ch);
    #pragma unroll
    for (int h = 0; h < QG; h++) chunk(c[h], k1, vs, (h2*)(a.p + ((at + h * a.maxch) * CK + t) * TW), a.mz + (at + h * a.maxch) * 32);
}
// Chunk multipliers: exp(chunk maximum - overall) / overall sum. A group per tile and head, 16 threads per token
__global__ void __launch_bounds__(256) k_anorm(Attn a) {
    __shared__ float red[256]; const int v0 = blockIdx.x / AH, nc = (a.cnt[a.u0 + v0] + CH - 1) / CH, t = threadIdx.x, w = t & 15; float* mz = a.mz + (size_t)blockIdx.x * a.maxch * 32 + w; float m = -1e30f, z = 0;
    for (int c = t >> 4; c < nc; c += 16) m = fmaxf(m, mz[c * 32]);
    red[t] = m; __syncthreads(); for (int i = 0; i < 16; i++) m = fmaxf(m, red[i * 16 + w]); __syncthreads();
    for (int c = t >> 4; c < nc; c += 16) z += __expf(mz[c * 32] - m) * mz[c * 32 + 16];
    red[t] = z; __syncthreads(); z = 0; for (int i = 0; i < 16; i++) z += red[i * 16 + w];
    for (int c = t >> 4; c < nc; c += 16) mz[c * 32] = 16.0f * __expf(mz[c * 32] - m) / z;
}
// Short batch (W = 2/4/8): compute only W tokens and write the dense [OD + 128][W] at once without q4_prep
template <int B, int W> __global__ void __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(84))) k_avalue_dense(Attn a) {
    constexpr int H = W / 2; __shared__ float f[2 * W * 256]; struct Bits { uint v[B]; };
    const int g = blockIdx.x * 2, t = threadIdx.x, nc = (a.cnt[0] + CH - 1) / CH, kvh = g / (AH / KV); float s[2][W] = {};
    for (int c = 0; c < nc; c++) {
        h2 v[2][H] = {}; cuint* ls = (cuint*)(a.list + c * CH); cuint* p0 = (cuint*)(a.p + ((size_t)g * a.maxch + c) * CK * TW); cuint* p1 = (cuint*)(a.p + ((size_t)(g + 1) * a.maxch + c) * CK * TW);
        #pragma nounroll
        for (int b = 0; b < CH; b++) {
            const Bits q = *(const Bits*)(a.V + (((size_t)(ls[b] & 0xffff) * KV + kvh) * 32 + (t >> 3)) * B);
            uint x = 0; for (int i = B - 1; i >= 0; i--) { const uint sh = (t & 7) - i - 1 & 31, y = q.v[i] >> sh | q.v[i] << (32 - sh & 31), m = 0x02020202u << i; x = i == B - 1 ? y : (y & m) | (x & ~m); }
            constexpr uint M = ((2u << B) - 2) * 0x10001u; constexpr h1 O = (h1)(-1023 - (1 << B)); const h2 z[2] = {as_h2((x & M) | 0x64006400u) + (h2){O, O}, as_h2((x >> 8 & M) | 0x64006400u) + (h2){O, O}};
            #pragma unroll
            for (int k = 0; k < 4; k++) { const h1 y = z[k & 1][k >> 1];
                #pragma unroll
                for (int w = 0; w < H; w++) { v[0][w] = __builtin_elementwise_fma((h2){y, y}, __builtin_bit_cast(h2, (uint)p0[(b * 4 + k) * HT + w]), v[0][w]); v[1][w] = __builtin_elementwise_fma((h2){y, y}, __builtin_bit_cast(h2, (uint)p1[(b * 4 + k) * HT + w]), v[1][w]); } }
        }
        #pragma unroll
        for (int h = 0; h < 2; h++) { const f16v k = row16(a.mz + ((size_t)(g + h) * a.maxch + c) * 32); for (int w = 0; w < W; w++) s[h][w] += k[w] * (float)v[h][w / 2][w & 1]; }
    }
    fwht<2 * W>(f, &s[0][0]);
    h2* sr = (h2*)f;
    for (int h = 0; h < 2; h++) {
        for (int w = 0; w < W; w++) s[h][w] *= w < a.n ? DROP * gate(DROP * (float)a.q[rx(2 * AH * AD, (g + h) * 2 * AD + AD + t, w)]) : 0.0f;
        for (int w = 0; w < H; w++) { const h2 v = pack2(s[h][2 * w], s[h][2 * w + 1]); ((h2*)a.x)[((g + h) * AD + t) * H + w] = v; sr[(h * 256 + t) * H + w] = v; }
    }
    __syncthreads();
    if (t < 16) { const int h = t >> 3, k = t & 7; for (int w = 0; w < H; w++) { h2 acc = {}; for (int i = 0; i < 32; i++) acc += sr[(h * 256 + k * 32 + i) * H + w]; ((h2*)a.x)[(OD + (g + h) * 8 + k) * H + w] = acc; } }
}
// Weighted values, inverse Hadamard and gate. B is bits per value. A thread per head coordinate, 2 query heads per group
template <int B, bool MT> __global__ void __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(84))) k_avalue(Attn a) {
    __shared__ float f[TW * 256]; struct Bits { uint v[B]; };
    const int v0 = blockIdx.x / (AH / 2); if constexpr (MT) a = bind(a, a.u0 + v0, 0);
    const int u = MT ? 0 : a.u0 + v0, g = blockIdx.x % (AH / 2) * 2, t = threadIdx.x, nc = (a.cnt[u] + CH - 1) / CH, kvh = g / (AH / KV); float s[2][TW] = {};
    for (int c = 0; c < nc; c++) {
        h2 v[2][HT] = {}; cuint* ls = (cuint*)(a.list + (size_t)u * a.cap + c * CH); cuint* p0 = (cuint*)(a.p + ((size_t)(v0 * AH + g) * a.maxch + c) * CK * TW); cuint* p1 = (cuint*)(a.p + ((size_t)(v0 * AH + g + 1) * a.maxch + c) * CK * TW);
        #pragma nounroll
        for (int b = 0; b < CH; b++) {
            const Bits q = *(const Bits*)(a.V + (((size_t)(ls[b] & 0xffff) * KV + kvh) * 32 + (t >> 3)) * B);
            // Code digits are put in place by rotations, the code is already doubled; 0x6400 | 2c is exactly 1024 + 2c in FP16
            uint x = 0; for (int i = B - 1; i >= 0; i--) { const uint s = (t & 7) - i - 1 & 31, y = q.v[i] >> s | q.v[i] << (32 - s & 31), m = 0x02020202u << i; x = i == B - 1 ? y : (y & m) | (x & ~m); }
            constexpr uint M = ((2u << B) - 2) * 0x10001u; constexpr h1 O = (h1)(-1023 - (1 << B)); const h2 z[2] = {as_h2((x & M) | 0x64006400u) + (h2){O, O}, as_h2((x >> 8 & M) | 0x64006400u) + (h2){O, O}};
            #pragma unroll
            for (int k = 0; k < 4; k++) { const h1 y = z[k & 1][k >> 1];
                #pragma unroll
                for (int w = 0; w < HT; w++) { v[0][w] = __builtin_elementwise_fma((h2){y, y}, __builtin_bit_cast(h2, (uint)p0[(b * 4 + k) * HT + w]), v[0][w]); v[1][w] = __builtin_elementwise_fma((h2){y, y}, __builtin_bit_cast(h2, (uint)p1[(b * 4 + k) * HT + w]), v[1][w]); } }
        }
        #pragma unroll
        for (int h = 0; h < 2; h++) { const f16v k = row16(a.mz + ((size_t)(v0 * AH + g + h) * a.maxch + c) * 32); for (int w = 0; w < TW; w++) s[h][w] += k[w] * (float)v[h][w / 2][w & 1]; }
    }
    fwht<TW>(f, &s[0][0]); fwht<TW>(f, &s[1][0]);
    for (int h = 0; h < 2; h++) { h2* d = (h2*)(a.x + inx(a.lay, OD, (g + h) * AD + t, u));
        for (int w = 0; w < TW; w++) s[h][w] *= DROP * gate(DROP * (float)a.q[rx(2 * AH * AD, (g + h) * 2 * AD + AD + t, u * TW + w)]);
        if constexpr (MT) { for (int w = 0; w < TW; w++) if (w < a.n) a.x[rx(OD, (g + h) * AD + t, w)] = (h1)s[h][w]; }   // the usual [token][4096]
        else for (int w = 0; w < HT; w++) d[w] = pack2(s[h][2 * w], s[h][2 * w + 1]); }
}
// [tightfit-engine] Raw indexer keys of tiles into the rings of their agents (a tile is no longer than 16)
__global__ void __launch_bounds__(128) k_mring_att(Attn a) { a = bind(a, blockIdx.x / TW, 0); const int w = blockIdx.x % TW; if (w >= a.n) return; a.iring[rx(ID, threadIdx.x, (a.pos + w) & (RG - 1))] = a.ik[rx(ID, threadIdx.x, w)]; }
__global__ void __launch_bounds__(256) k_compact_att(int8_t* K, uint* V, h1* S, h1* iring, int vb, int pos, int ok, uint64_t map) {
    const int t = threadIdx.x;
    for (int j = 1; j < ok; j++) {
        const int src = (int)(map >> (j * 4) & 15), ps = pos + src, pd = pos + j;
        const size_t rs = (size_t)(ps >> 2) * KV, rd = (size_t)(pd >> 2) * KV;
        const int ls = ps & 3, ld = pd & 3;
        if (t < 128) iring[rx(ID, t, pd & (RG - 1))] = iring[rx(ID, t, ps & (RG - 1))];
        for (int h = 0; h < KV; h++) {
            { const int kb = vb >> 4 & 1 ? AD / 2 : AD; if (t < kb) K[((rd + h) * 4 + ld) * kb + t] = K[((rs + h) * 4 + ls) * kb + t]; }
            if (t < 32) for (int b = 0; b < (vb & 15); b++) ((uint8_t*)(V + ((rd + h) * 32 + t) * (vb & 15) + b))[ld] = ((uint8_t*)(V + ((rs + h) * 32 + t) * (vb & 15) + b))[ls];
            if (t == 0) { S[(rd + h) * 8 + ld] = S[(rs + h) * 8 + ls]; S[(rd + h) * 8 + 4 + ld] = S[(rs + h) * 8 + 4 + ls]; }
        }
    }
}
}
using namespace q4;
extern "C" {
int q4_akv(const Attn* a) { RUN(256, k_akv<false>, a->n * KV, *a); LAUNCHED(); }
int q4_aq(const Attn* a) { RUN(256, k_aq<false>, tiles(a->n) * AH, *a); LAUNCHED(); }
// Indexer: keys of completed quads and, if there are more than 512 visible quads, selection
int q4_apool(const Attn* a) { const int b = (a->pos + a->n) / 4 - a->pos / 4; if (b > 0) RUN(128, k_apool<false>, b, *a); LAUNCHED(); }
int q4_aiq(const Attn* a) { RUN(128, k_aiq<false>, tiles(a->n) * IH, *a); LAUNCHED(); }
int q4_aiscore(const Attn* a) { const int nch = ((a->pos + a->n) / 4 + 255) / 256; RUN(256, k_aiscore<false>, tiles(a->n) * nch, *a, nch); LAUNCHED(); }
int q4_aisel(const Attn* a) { RUN(256, k_aisel<false>, a->n, *a); LAUNCHED(); }
int q4_ailist(const Attn* a) { RUN(256, k_ailist<false>, tiles(a->n), *a); LAUNCHED(); }
int q4_ascore(const Attn* a) { if (a->vb >> 4 & 1) RUN(256, (k_ascore<true, false>), a->nu * a->maxch * (AH / QG), *a); else RUN(256, (k_ascore<false, false>), a->nu * a->maxch * (AH / QG), *a); LAUNCHED(); }
int q4_anorm(const Attn* a) { RUN(256, k_anorm, a->nu * AH, *a); LAUNCHED(); }
int q4_avalue(const Attn* a) {
    if (a->n <= 2) { if ((a->vb & 15) == 3) RUN(256, (k_avalue_dense<3, 2>), AH / 2, *a); else RUN(256, (k_avalue_dense<4, 2>), AH / 2, *a); }
    else if (a->n <= 4) { if ((a->vb & 15) == 3) RUN(256, (k_avalue_dense<3, 4>), AH / 2, *a); else RUN(256, (k_avalue_dense<4, 4>), AH / 2, *a); }
    else if (a->n <= 8) { if ((a->vb & 15) == 3) RUN(256, (k_avalue_dense<3, 8>), AH / 2, *a); else RUN(256, (k_avalue_dense<4, 8>), AH / 2, *a); }
    else { if ((a->vb & 15) == 3) RUN(256, (k_avalue<3, false>), a->nu * (AH / 2), *a); else RUN(256, (k_avalue<4, false>), a->nu * (AH / 2), *a); }
    LAUNCHED();
}
// [tightfit-engine] Multi-agent batch: nt tiles from a->tt, the agent KV is a->sq[tile.slot]. The number of launches does not depend on the number of agents
int q4_makv(const Attn* a, int nt) { RUN(256, k_akv<true>, nt * TW * KV, *a); LAUNCHED(); }
int q4_maq(const Attn* a, int nt) { RUN(256, k_aq<true>, nt * AH, *a); LAUNCHED(); }
int q4_maiq(const Attn* a, int nt) { RUN(128, k_aiq<true>, nt * IH, *a); LAUNCHED(); }
int q4_mapool(const Attn* a, int nt) { RUN(128, k_apool<true>, nt * 5, *a); LAUNCHED(); }
// Quad selection by a part of tiles u0..u0 + nu (scores and marks of the part lie from the start of sc and sel); nch is chunks of 256 quads of the longest one
int q4_maiscore(const Attn* a, int nch) { RUN(256, k_aiscore<true>, a->nu * nch, *a, nch); LAUNCHED(); }
int q4_maisel(const Attn* a) { RUN(256, k_aisel<true>, a->nu * TW, *a); LAUNCHED(); }
int q4_mailist(const Attn* a) { RUN(256, k_ailist<true>, a->nu, *a); LAUNCHED(); }
int q4_mascore(const Attn* a) { if (a->vb >> 4 & 1) RUN(256, (k_ascore<true, true>), a->nu * a->maxch * (AH / QG), *a); else RUN(256, (k_ascore<false, true>), a->nu * a->maxch * (AH / QG), *a); LAUNCHED(); }
int q4_mavalue(const Attn* a) { if ((a->vb & 15) == 3) RUN(256, (k_avalue<3, true>), a->nu * (AH / 2), *a); else RUN(256, (k_avalue<4, true>), a->nu * (AH / 2), *a); LAUNCHED(); }
int q4_mring_att(const Attn* a, int nt) { RUN(128, k_mring_att, nt * TW, *a); LAUNCHED(); }
int q4_compact_att(void* K, void* V, void* S, void* iring, int vb, int pos, int ok, uint64_t map) { RUN(256, k_compact_att, 1, (int8_t*)K, (uint*)V, (h1*)S, (h1*)iring, vb, pos, ok, map); LAUNCHED(); }
}
