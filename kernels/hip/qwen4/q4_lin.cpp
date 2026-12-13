// [tightfit-engine] Qwen4: linear attention (gated delta rule) in blocks of 16 tokens.
// S is [head][i][j] FP16 (no FP32 in storage; within a pass the row is accumulated in FP32 registers and rounded once on write): a thread walks row j, the wave reads contiguous 256 bytes. Corrections of the last batch (d, k, lam) are applied by the next one: so rejecting drafter tokens costs nothing.
#include "q4.h"
namespace q4 {
struct Lin {
    const h1* y; const h1* ba; const float *dt, *a, *cw, *gam;             // y: [token][12288] = q, k, v, z; ba: [token][64] = beta, alpha
    h1* ring;                                                              // [32 positions][8192] raw q, k, v
    h1 *q, *k;                                                             // [tile][head][128][16]
    h1* v; float* lb;                                                      // v: [token][4096]; lb: [tile][head][2][16] = lambda, beta
    float *gr;                                                             // [tile][head][2][16][16]: <k_t, k_s>, <q_t, k_s>: row t is needed by the substitution in full
    h1* S; h1* pd; h1* pk; h1* pl;                                              // state and corrections: pd [16][4096], pk [head][128][16], pl [head][2][16]: 1-lambda (more precise near 1) and beta
    h1 *o, *x;                                                             // output: [token][4096], then tiles for the output matrix
    int n, pos, m; uint64_t tree_p;                                        // m: how many corrections of the last batch are accepted; tree_p are tree ancestors (4 bits per node)
    int lay; const MTile* tt; const int* tl; const MLin* sq;                // lay: input layout of the output matrix (1 is wide); tt, tl, sq: multi-agent batch, null means one agent
};
// [tightfit-engine] Multi-agent batch: tile ti gets the state of its agent and its tokens; then the kernel computes it as a batch of one agent of n <= 16 tokens.
// Token buffers [token][...] are shifted to the tile start, tile buffers [tile][...] by the tile number; x is the usual [token][4096], q4_tpack moves it into matrix tiles
TIGHTFIT_FN Lin bind(Lin a, int ti) {
    ti = uni(ti); const MTile& t = a.tt[ti]; const MLin& s = a.sq[uni(t.slot)]; const int off = uni(t.off);
    a.ring = uni(s.ring); a.S = uni(s.S); a.pd = uni(s.pd); a.pk = uni(s.pk); a.pl = uni(s.pl);
    a.y += (size_t)off * 12288; a.ba += (size_t)off * 64; a.v += (size_t)off * OD; a.o += (size_t)off * OD; a.x += (size_t)off * OD;
    a.q += (size_t)ti * KH * 2048; a.k += (size_t)ti * KH * 2048; a.lb += (size_t)ti * VH * 32; a.gr += (size_t)ti * KH * 512;
    a.n = uni(t.n); a.pos = uni(t.pos); a.m = uni(t.m); a.tree_p = uni64(t.tree_p); return a;
}
// Correction in storage: places 0..15 are 1-lambda (more precise for lambda near 1), 16..31 are beta
TIGHTFIT_FN h1 keep(float v, int i) { return (h1)(i < TW ? 1.0f - v : v); }
// Decay and update step; places without a token get lambda = 1, beta = 0
__global__ void __launch_bounds__(64) k_lgate(Lin a) {
    const int u = blockIdx.x, h = threadIdx.x; if (h >= VH) return; float* o = a.lb + ((size_t)u * VH + h) * 32;
    for (int i = 0; i < TW; i++) { const int w = u * TW + i; float l = 1, b = 0; if (w < a.n) { const float z = DROP * (float)a.ba[rx(64, VH + h, w)] + a.dt[h]; b = gate(DROP * (float)a.ba[rx(64, h, w)]); l = __expf((z > 20.0f ? z : logf(1.0f + __expf(z))) * a.a[h]); } o[i] = l; o[16 + i] = b; }
}
// Convolution over 4 tokens, silu, unit head length for q and k. Group: a tile and 256 channels
template <bool MT> __global__ void __launch_bounds__(256) k_lconv(Lin a) {
    int bx = blockIdx.x; if constexpr (MT) { a = bind(a, bx / 32); bx %= 32; }
    __shared__ float red[2 * TW * 128]; const int u = bx / 32, t = threadIdx.x, c = bx % 32 * 256 + t, w0 = u * TW; float x[TW + 3], y[TW]; const float4 f = *(const float4*)(a.cw + c * 4);
    if (!a.tree_p) {
        #pragma unroll
        for (int i = 0; i < 3; i++) { const int w = w0 - 3 + i; x[i] = (float)(w < 0 ? a.ring[rx(HW, c, (a.pos + w) & (RG - 1))] : a.y[rx(12288, c, w)]); }
        #pragma unroll
        for (int i = 0; i < TW; i++) x[i + 3] = w0 + i < a.n ? (float)a.y[rx(12288, c, w0 + i)] : 0.0f;   // places without a token are zeroed: NaN from them would get into the state even with weight 0
        if (!is_wide(a.n) && c < VH) { float* lb = a.lb + c * 32; for (int i = 0; i < TW; i++) { float l = 1, b = 0; if (i < a.n) { const float z = DROP * (float)a.ba[rx(64, VH + c, i)] + a.dt[c]; b = gate(DROP * (float)a.ba[rx(64, c, i)]); l = __expf((z > 20.0f ? z : logf(1.0f + __expf(z))) * a.a[c]); } lb[i] = l; lb[16 + i] = b; } }
        if (!is_wide(a.n)) for (int i = 0; i < TW; i++) if (i < a.n) a.ring[rx(HW, c, (a.pos + i) & (RG - 1))] = (h1)x[i + 3];
        #pragma unroll
        for (int i = 0; i < TW; i++) y[i] = silu(DROP * (f.x * x[i] + f.y * x[i + 1] + f.z * x[i + 2] + f.w * x[i + 3]));
    } else {
        #pragma unroll
        for (int i = 0; i < 3; i++) x[i] = (float)a.ring[rx(HW, c, (a.pos - 3 + i) & (RG - 1))];
        #pragma unroll
        for (int i = 0; i < TW; i++) x[i + 3] = i < a.n ? (float)a.y[rx(12288, c, i)] : 0.0f;
        if (c < VH) { float* lb = a.lb + c * 32; for (int i = 0; i < TW; i++) { float l = 1, b = 0; if (i < a.n) { const float z = DROP * (float)a.ba[rx(64, VH + c, i)] + a.dt[c]; b = gate(DROP * (float)a.ba[rx(64, c, i)]); l = __expf((z > 20.0f ? z : logf(1.0f + __expf(z))) * a.a[c]); } lb[i] = l; lb[16 + i] = b; } }
        for (int i = 0; i < TW; i++) if (i < a.n) a.ring[rx(HW, c, (a.pos + i) & (RG - 1))] = (h1)x[i + 3];
        for (int i = 0; i < TW; i++) {
            auto prev = [&](int& nd, int& past) { if (nd >= 0) { nd = (int)(a.tree_p >> (nd * 4) & 15) - 1; if (nd < 0) past = 1; } else past++; return nd >= 0 ? x[3 + nd] : x[3 - past]; };
            int nd = i, past = 0; const float v2 = prev(nd, past), v1 = prev(nd, past), v0 = prev(nd, past);
            y[i] = silu(DROP * (f.x * v0 + f.y * v1 + f.z * v2 + f.w * x[3 + i]));
        }
    }
    if (c >= 4096) { for (int i = 0; i < TW; i++) if (!MT || i < a.n) a.v[rx(OD, c - 4096, w0 + i)] = (h1)y[i]; return; }
    const int hd = t >> 7, i0 = t & 127;                                   // two heads per group, sums of squares of each separately
    for (int i = 0; i < TW; i++) red[(hd * TW + i) * 128 + i0] = y[i] * y[i];
    __syncthreads();
    { float s[TW]; if (i0 < 16) { for (int i = 0; i < TW; i++) { s[i] = 0; for (int j = 0; j < 8; j++) s[i] += red[(hd * TW + i) * 128 + i0 + j * 16]; } } __syncthreads(); if (i0 < 16) for (int i = 0; i < TW; i++) red[(hd * TW + i) * 128 + i0] = s[i]; __syncthreads(); }
    h1* o = (c < 2048 ? a.q : a.k) + (((size_t)u * KH + (c & 2047) / 128) * 128 + i0) * TW;
    for (int i = 0; i < TW; i++) { float s = 0; for (int j = 0; j < 16; j++) s += red[(hd * TW + i) * 128 + j]; o[i] = (h1)(y[i] / sqrtf(s + QEPS)); }
}
// Gram matrices of a block: a thread is a pair (s, t)
__global__ void __launch_bounds__(256) k_lgram(Lin a) {
    __shared__ float k[128 * 16], q[128 * 16]; const size_t b = blockIdx.x; const int t = threadIdx.x, s = t >> 4, c = t & 15; const h1 *kk = a.k + b * 2048, *qq = a.q + b * 2048;
    for (int i = t; i < 2048; i += 256) { k[i] = kk[i]; q[i] = qq[i]; } __syncthreads();
    float x = 0, y = 0; for (int i = 0; i < 128; i++) { const float v = k[i * 16 + c]; x += v * k[i * 16 + s]; y += v * q[i * 16 + s]; }
    float* o = a.gr + b * 512; o[t] = x; o[256 + t] = y;
}
// Group: a head and 64 columns j of the state. A wave keeps 32 rows i right in registers and computes its share of the sums; shares are added through LDS.
// Every wave repeats the substitution (it needs the corrections e), the first one writes the output. C columns: 8 if both this and the last batch are no longer than 8
template <int C, bool MT> __global__ void __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(128))) k_lscan(Lin a) {
    int bx = blockIdx.x; if constexpr (MT) { a = bind(a, a.tl[bx / (VH * 2)]); bx %= VH * 2; }
    __shared__ h2 part[4 * C * 64]; constexpr int RI = 32; const int h = bx >> 1, t = threadIdx.x & 63, q4 = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), row = bx * 64 + t, kh = h & (KH - 1), nt = (a.n + TW - 1) / TW;
    h1* S = a.S + (size_t)h * 128 * 128 + (bx & 1) * 64 + t + q4 * RI * 128; float e[C] = {}, L = 1.0f, st[RI]; h2 ep[C / 2];
    { const h1* l = a.pl + h * 32; for (int s = a.m - 1; s >= 0; s--) { e[s] = (float)a.pd[s * OD + row] * L; L *= 1.0f - (float)l[s]; } }
    for (int c = 0; c < C / 2; c++) ep[c] = pack2(e[2 * c], e[2 * c + 1]);
    for (int i = 0; i < RI; i++) st[i] = (float)S[i * 128];
    // A row of k and q is 8 FP16 words, the same for the whole wave. The next row loads while this one is computed
    typedef uint uv __attribute__((ext_vector_type(C / 2), aligned(4))); struct Row { uv p, k, q; }; typedef const __attribute__((address_space(4))) uv cu8; cuint* kp = (cuint*)(a.pk + (size_t)kh * 2048 + q4 * RI * 16);
    for (int u = 0; u < nt; u++) {
        cuint *k0 = (cuint*)(a.k + ((size_t)u * KH + kh) * 2048 + q4 * RI * 16), *kn = k0, *q = (cuint*)(a.q + ((size_t)u * KH + kh) * 2048 + q4 * RI * 16); h2 A[C / 2] = {}, B[C / 2] = {};
        auto load = [&](int i) { return Row{*(cu8*)(kp + i * 8), *(cu8*)(kn + i * 8), *(cu8*)(q + i * 8)}; };
        
        #pragma unroll
        for (int i = 0; i < RI; i++) {
            // The state is accumulated in FP32, row corrections and its contribution to the sums as FP16 pairs
            const Row now = load(i); h2 d = as_h2(now.p[0]) * ep[0];
            #pragma unroll
            for (int c = 1; c < C / 2; c++) d = __builtin_elementwise_fma(as_h2(now.p[c]), ep[c], d);
            const float s = L * st[i] + (float)d.x + (float)d.y; st[i] = s; const h2 s2 = pack2(s, s);
            #pragma unroll
            for (int c = 0; c < C / 2; c++) { A[c] = __builtin_elementwise_fma(as_h2(now.k[c]), s2, A[c]); B[c] = __builtin_elementwise_fma(as_h2(now.q[c]), s2, B[c]); }
            asm("" : "+s"(kp) : "v"(__builtin_bit_cast(uint, A[C / 2 - 1]))); asm("" : "+s"(kn) : "v"(__builtin_bit_cast(uint, B[C / 2 - 1])));
        }
        h2* pt = part + t + q4 * C * 64;
        #pragma unroll
        for (int c = 0; c < C / 2; c++) { pt[c * 64] = A[c]; pt[(C / 2 + c) * 64] = B[c]; }
        __syncthreads(); constexpr int Q = C * 64; auto add = [&](int c) { const h2* p = part + t + c * 64; const h2 a = p[0], b = p[Q], x = p[2 * Q], y = p[3 * Q]; return pack2((float)a.x + (float)b.x + (float)x.x + (float)y.x, (float)a.y + (float)b.y + (float)x.y + (float)y.y); };
        #pragma unroll
        for (int c = 0; c < C / 2; c++) { A[c] = add(c); if (q4 == 0) B[c] = add(C / 2 + c); }
        __syncthreads();
        // Substitution: e[s] are corrections with the decay already accumulated
        const float* G = a.gr + ((size_t)u * KH + kh) * 512; const f16v lam = row16(a.lb + ((size_t)u * VH + h) * 32), be = row16(a.lb + ((size_t)u * VH + h) * 32 + 16); L = 1.0f; f16v gn = row16(G);
        #pragma unroll
        for (int c = 0; c < C; c++) e[c] = 0;
        #pragma unroll
        for (int c = 0; c < C; c++) {
            const int w = u * TW + c; float d = L * (float)A[c >> 1][c & 1]; const f16v gk = gn; if (c < C - 1) gn = row16(G + c * 16 + 16);
            #pragma unroll
            for (int s = 0; s < c; s++) d = __builtin_fmaf(e[s], gk[s], d);
            const float l = lam[c], dd = ((float)a.v[rx(OD, row, w)] - l * d) * be[c]; L *= l;
            #pragma unroll
            for (int s = 0; s < c; s++) e[s] *= l;
            e[c] = dd;
            if (q4 == 0) { const f16v gq = row16(G + 256 + c * 16); float o = L * (float)B[c >> 1][c & 1];
                #pragma unroll
                for (int s = 0; s <= c; s++) o = __builtin_fmaf(e[s], gq[s], o);
                if (!MT || w < a.n) a.o[rx(OD, row, w)] = (h1)(o * (0.08838834764831845f * LIFT)); if (u == nt - 1) a.pd[c * OD + row] = (h1)dd; }
        }
        kp = k0; for (int c = 0; c < C / 2; c++) ep[c] = pack2(e[2 * c], e[2 * c + 1]);
    }
    for (int i = 0; i < RI; i++) S[i * 128] = (h1)st[i];
}
// Branching tree (n <= 16, tree_p != 0): C=8 or 16, without spilling st[32] (in parts of CH=8 rows of S)
template <int C, bool MT> __global__ void __launch_bounds__(256) k_lscan_tree(Lin a) {
    int bx = blockIdx.x; if constexpr (MT) { a = bind(a, a.tl[bx / (VH * 2)]); bx %= VH * 2; }
    __shared__ h2 part[4 * C * 64]; __shared__ float lnode[C], path_dec[C][C]; __shared__ ushort anc_m[C]; constexpr int RI = 32, CH = 8;
    const int h = bx >> 1, t = threadIdx.x & 63, q4 = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), row = bx * 64 + t, kh = h & (KH - 1);
    h1* S = a.S + (size_t)h * 128 * 128 + (bx & 1) * 64 + t + q4 * RI * 128; float e[C] = {}, L = 1.0f; h2 ep[C / 2];
    { const h1* l = a.pl + h * 32; for (int s = a.m - 1; s >= 0; s--) { e[s] = (float)a.pd[s * OD + row] * L; L *= 1.0f - (float)l[s]; } }
    for (int c = 0; c < C / 2; c++) ep[c] = pack2(e[2 * c], e[2 * c + 1]);
    typedef uint uv __attribute__((ext_vector_type(C / 2), aligned(4))); struct Row { uv p, k, q; }; typedef const __attribute__((address_space(4))) uv cu8;
    cuint* kp = (cuint*)(a.pk + (size_t)kh * 2048 + q4 * RI * 16), *k0 = (cuint*)(a.k + (size_t)kh * 2048 + q4 * RI * 16), *q = (cuint*)(a.q + (size_t)kh * 2048 + q4 * RI * 16);
    h2 A[C / 2] = {}, B[C / 2] = {};
    #pragma nounroll
    for (int b = 0; b < RI; b += CH) {
        float st[CH];
        #pragma unroll
        for (int j = 0; j < CH; j++) st[j] = (float)S[(b + j) * 128];
        auto load = [&](int i) { return Row{*(cu8*)(kp + i * 8), *(cu8*)(k0 + i * 8), *(cu8*)(q + i * 8)}; };
        Row next = load(b);
        #pragma unroll
        for (int j = 0; j < CH; j++) {
            const int i = b + j; const Row now = next; if (j + 1 < CH) next = load(i + 1);
            h2 d = as_h2(now.p[0]) * ep[0];
            #pragma unroll
            for (int c = 1; c < C / 2; c++) d = __builtin_elementwise_fma(as_h2(now.p[c]), ep[c], d);
            const float s = L * st[j] + (float)d.x + (float)d.y; st[j] = s; const h2 s2 = pack2(s, s);
            #pragma unroll
            for (int c = 0; c < C / 2; c++) { A[c] = __builtin_elementwise_fma(as_h2(now.k[c]), s2, A[c]); B[c] = __builtin_elementwise_fma(as_h2(now.q[c]), s2, B[c]); }
            asm("" : "+s"(kp) : "v"(__builtin_bit_cast(uint, A[C / 2 - 1])));
        }
        #pragma unroll
        for (int j = 0; j < CH; j++) S[(b + j) * 128] = (h1)st[j];
    }
    h2* pt = part + t + q4 * C * 64;
    for (int c = 0; c < C / 2; c++) { pt[c * 64] = A[c]; pt[(C / 2 + c) * 64] = B[c]; }
    __syncthreads(); constexpr int Q = C * 64; auto add = [&](int c) { const h2* p = part + t + c * 64; const h2 a = p[0], b = p[Q], x = p[2 * Q], y = p[3 * Q]; return pack2((float)a.x + (float)b.x + (float)x.x + (float)y.x, (float)a.y + (float)b.y + (float)x.y + (float)y.y); };
    for (int c = 0; c < C / 2; c++) { A[c] = add(c); if (q4 == 0) B[c] = add(C / 2 + c); }
    const float* G = a.gr + (size_t)kh * 512; const f16v lam = row16(a.lb + (size_t)h * 32), be = row16(a.lb + (size_t)h * 32 + 16);
    if (threadIdx.x == 0) {
        for (int c = 0; c < C; c++) {
            const int p = (int)(a.tree_p >> (c * 4) & 15) - 1; const float l = lam[c];
            anc_m[c] = (ushort)((p < 0 ? 0 : anc_m[p]) | (1u << c));
            lnode[c] = (p < 0 ? 1.0f : lnode[p]) * l; path_dec[c][c] = 1.0f;
            for (int s = 0; s < c; s++) path_dec[c][s] = (p >= 0 && (anc_m[p] >> s & 1)) ? path_dec[p][s] * l : 0.0f;
        }
    }
    __syncthreads();
    for (int c = 0; c < C; c++) {
        const int p = (int)(a.tree_p >> (c * 4) & 15) - 1; const f16v gk = row16(G + c * 16);
        float d = (p < 0 ? 1.0f : lnode[p]) * (float)A[c >> 1][c & 1];
        if (p >= 0) { const ushort am = anc_m[p]; for (int s = 0; s < c; s++) if (am >> s & 1) d = __builtin_fmaf(e[s] * path_dec[p][s], gk[s], d); }
        const float l = lam[c], dd = ((float)a.v[rx(OD, row, c)] - l * d) * be[c]; e[c] = dd;
        if (q4 == 0) { const f16v gq = row16(G + 256 + c * 16); float o = lnode[c] * (float)B[c >> 1][c & 1]; const ushort cm = anc_m[c];
            for (int s = 0; s <= c; s++) if (cm >> s & 1) o = __builtin_fmaf(e[s] * path_dec[c][s], gq[s], o);
            if (!MT || c < a.n) a.o[rx(OD, row, c)] = (h1)(o * (0.08838834764831845f * LIFT)); a.pd[c * OD + row] = (h1)dd; }
    }
}
// Short batch (n <= 8, m <= 8): one block per tile and streaming read/write of S in parts of 8 rows without spilling to scratch
// MT is the multi-agent batch: a tile from list a->tl, the state of its agent; output only for the tokens of the tile
template <bool MT> __global__ void __launch_bounds__(256) k_lscan_short(Lin a) {
    int bx = blockIdx.x; if constexpr (MT) { a = bind(a, a.tl[bx / (VH * 2)]); bx %= VH * 2; }
    __shared__ h2 part[4 * 8 * 64];
    constexpr int RI = 32, CH = 8;
    const int h = bx >> 1, t = threadIdx.x & 63, q4 = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), row = bx * 64 + t, kh = h & (KH - 1);
    h1* S = a.S + (size_t)h * 128 * 128 + (bx & 1) * 64 + t + q4 * RI * 128;
    h2 ep[4]; float L = 1.0f;
    { float e0[8] = {}; const h1* l = a.pl + h * 32; for (int s = a.m - 1; s >= 0; s--) { e0[s] = (float)a.pd[s * OD + row] * L; L *= 1.0f - (float)l[s]; } for (int c = 0; c < 4; c++) ep[c] = pack2(e0[2 * c], e0[2 * c + 1]); }
    typedef uint uv __attribute__((ext_vector_type(4), aligned(4))); struct Row { uv p, k, q; }; typedef const __attribute__((address_space(4))) uv cu8;
    cuint* kp = (cuint*)(a.pk + (size_t)kh * 2048 + q4 * RI * 16);
    cuint* k0 = (cuint*)(a.k + (size_t)kh * 2048 + q4 * RI * 16);
    cuint* q = (cuint*)(a.q + (size_t)kh * 2048 + q4 * RI * 16);
    h2 A[4] = {}, B[4] = {};
    #pragma nounroll
    for (int b = 0; b < RI; b += CH) {
        float st[CH];
        #pragma unroll
        for (int j = 0; j < CH; j++) st[j] = (float)S[(b + j) * 128];
        auto load = [&](int i) { return Row{*(cu8*)(kp + i * 8), *(cu8*)(k0 + i * 8), *(cu8*)(q + i * 8)}; };
        Row next = load(b);
        #pragma unroll
        for (int j = 0; j < CH; j++) {
            const int i = b + j; const Row now = next; if (j + 1 < CH) next = load(i + 1);
            h2 d = as_h2(now.p[0]) * ep[0];
            #pragma unroll
            for (int c = 1; c < 4; c++) d = __builtin_elementwise_fma(as_h2(now.p[c]), ep[c], d);
            const float s = L * st[j] + (float)d.x + (float)d.y; st[j] = s; const h2 s2 = pack2(s, s);
            #pragma unroll
            for (int c = 0; c < 4; c++) { A[c] = __builtin_elementwise_fma(as_h2(now.k[c]), s2, A[c]); B[c] = __builtin_elementwise_fma(as_h2(now.q[c]), s2, B[c]); }
            asm("" : "+s"(kp) : "v"(__builtin_bit_cast(uint, A[3])));
            asm("" : "+s"(k0) : "v"(__builtin_bit_cast(uint, B[3])));
        }
        #pragma unroll
        for (int j = 0; j < CH; j++) S[(b + j) * 128] = (h1)st[j];
    }
    h2* pt = part + t + q4 * 8 * 64;
    #pragma unroll
    for (int c = 0; c < 4; c++) { pt[c * 64] = A[c]; pt[(4 + c) * 64] = B[c]; }
    __syncthreads();
    constexpr int Q = 8 * 64;
    auto add = [&](int c) { const h2* p = part + t + c * 64; const h2 x0 = p[0], x1 = p[Q], x2 = p[2 * Q], x3 = p[3 * Q]; return pack2((float)x0.x + (float)x1.x + (float)x2.x + (float)x3.x, (float)x0.y + (float)x1.y + (float)x2.y + (float)x3.y); };
    #pragma unroll
    for (int c = 0; c < 4; c++) { A[c] = add(c); if (q4 == 0) B[c] = add(4 + c); }
    const float* G = a.gr + (size_t)kh * 512; const f16v lam = row16(a.lb + (size_t)h * 32), be = row16(a.lb + (size_t)h * 32 + 16);
    float e[8] = {}; L = 1.0f; f16v gn = row16(G);
    #pragma unroll
    for (int c = 0; c < 8; c++) {
        float d = L * (float)A[c >> 1][c & 1]; const f16v gk = gn; if (c < 7) gn = row16(G + c * 16 + 16);
        #pragma unroll
        for (int s = 0; s < c; s++) d = __builtin_fmaf(e[s], gk[s], d);
        const float l = lam[c], dd = ((float)a.v[rx(OD, row, c)] - l * d) * be[c]; L *= l;
        #pragma unroll
        for (int s = 0; s < c; s++) e[s] *= l;
        e[c] = dd;
        if (q4 == 0) { const f16v gq = row16(G + 256 + c * 16); float o = L * (float)B[c >> 1][c & 1];
            #pragma unroll
            for (int s = 0; s <= c; s++) o = __builtin_fmaf(e[s], gq[s], o);
            if (!MT || c < a.n) a.o[rx(OD, row, c)] = (h1)(o * (0.08838834764831845f * LIFT)); a.pd[c * OD + row] = (h1)dd; }
    }
}
// Head norm and gate sigmoid(z); a short batch (W = 2/4/8) writes a dense input [4096 + 128][W] without q4_prep
template <int W> __global__ void __launch_bounds__(256) k_lout_dense(Lin a) {
    constexpr int H = W / 2; __shared__ float red[2 * W * 128];
    const int t = threadIdx.x, c = blockIdx.x * 256 + t, hd = t >> 7, i0 = t & 127; float y[W];
    #pragma unroll
    for (int i = 0; i < W; i++) { y[i] = i < a.n ? DROP * (float)a.o[rx(OD, c, i)] : 0.0f; red[(hd * W + i) * 128 + i0] = y[i] * y[i]; }
    __syncthreads();
    { float s[W]; if (i0 < 16) { for (int i = 0; i < W; i++) { s[i] = 0; for (int j = 0; j < 8; j++) s[i] += red[(hd * W + i) * 128 + i0 + j * 16]; } } __syncthreads(); if (i0 < 16) for (int i = 0; i < W; i++) red[(hd * W + i) * 128 + i0] = s[i]; __syncthreads(); }
    const float g = a.gam[i0]; h2 out[H];
    for (int i = 0; i < W; i++) { float s = 0; for (int j = 0; j < 16; j++) s += red[(hd * W + i) * 128 + j]; y[i] *= g / sqrtf(s / 128.0f + QEPS) * (i < a.n ? gate(DROP * (float)a.y[rx(12288, 8192 + c, i)]) : 0.0f); }
    for (int i = 0; i < H; i++) { out[i] = pack2(y[2 * i], y[2 * i + 1]); ((h2*)a.x)[c * H + i] = out[i]; }
    __syncthreads();
    h2* sr = (h2*)red; for (int i = 0; i < H; i++) sr[t * H + i] = out[i];
    __syncthreads();
    if (t < 8) for (int i = 0; i < H; i++) { h2 s = {}; for (int j = 0; j < 32; j++) s += sr[(t * 32 + j) * H + i]; ((h2*)a.x)[(OD + blockIdx.x * 8 + t) * H + i] = s; }
    // Keys and decays of the last tile are the corrections for the next batch (instead of 2x tf_copy_dev q4_lkeep)
    ((uint4*)(a.pk + blockIdx.x * 2048))[t] = ((const uint4*)(a.k + blockIdx.x * 2048))[t];
    if (t < 64) { const int h = blockIdx.x * 2 + (t >> 5); a.pl[h * 32 + (t & 31)] = keep(a.lb[h * 32 + (t & 31)], t & 31); }
}
// Head norm and gate sigmoid(z); input of the output matrix
template <bool MT> __global__ void __launch_bounds__(256) k_lout(Lin a) {
    int bx = blockIdx.x; if constexpr (MT) { a = bind(a, bx / 16); bx %= 16; }
    __shared__ float red[2 * TW * 128]; const int u = bx / 16, t = threadIdx.x, c = bx % 16 * 256 + t, w0 = u * TW, hd = t >> 7, i0 = t & 127; float y[TW];
    #pragma unroll
    for (int i = 0; i < TW; i++) { y[i] = DROP * (float)a.o[rx(OD, c, w0 + i)]; red[(hd * TW + i) * 128 + i0] = y[i] * y[i]; }
    __syncthreads();
    { float s[TW]; if (i0 < 16) { for (int i = 0; i < TW; i++) { s[i] = 0; for (int j = 0; j < 8; j++) s[i] += red[(hd * TW + i) * 128 + i0 + j * 16]; } } __syncthreads(); if (i0 < 16) for (int i = 0; i < TW; i++) red[(hd * TW + i) * 128 + i0] = s[i]; __syncthreads(); }
    const float g = a.gam[i0]; h2* d = (h2*)(a.x + inx(a.lay, OD, c, u));
    for (int i = 0; i < TW; i++) { float s = 0; for (int j = 0; j < 16; j++) s += red[(hd * TW + i) * 128 + j]; y[i] *= g / sqrtf(s / 128.0f + QEPS) * gate(DROP * (float)a.y[rx(12288, 8192 + c, w0 + i)]); }
    if constexpr (MT) { for (int i = 0; i < TW; i++) if (i < a.n) a.x[rx(OD, c, i)] = (h1)y[i]; }        // multi-agent batch: the usual [token][4096]
    else for (int i = 0; i < HT; i++) d[i] = pack2(y[2 * i], y[2 * i + 1]);
    if (u == tiles(a.n) - 1) {
        const int kh = bx % 16;
        ((uint4*)(a.pk + kh * 2048))[t] = ((const uint4*)(a.k + ((size_t)u * KH + kh) * 2048))[t];
        if (t < 64) { const int h = kh * 2 + (t >> 5); a.pl[h * 32 + (t & 31)] = keep(a.lb[((size_t)u * VH + h) * 32 + (t & 31)], t & 31); }
    }
}
// The last up to 16 tokens into the history ring: n_in columns of a row of width stride
__global__ void __launch_bounds__(256) k_ring(const h1* y, h1* ring, int stride, int cols, int n, int pos) { const int c = min(n, 16), w = n - c + blockIdx.x; for (int i = threadIdx.x; i < cols; i += 256) ring[rx(cols, i, (pos + w) & (RG - 1))] = y[rx(stride, i, w)]; }
// Compaction of the accepted tree branch in the linear layer states (j = 1..ok-1: accept[j] -> j)
__global__ void __launch_bounds__(256) k_compact_lin(h1* ring, h1* pd, h1* pk, h1* pl, int pos, int ok, uint64_t map) {
    const int t = threadIdx.x;
    for (int j = 1; j < ok; j++) {
        const int src = (int)(map >> (j * 4) & 15), r_s = (pos + src) & (RG - 1), r_d = (pos + j) & (RG - 1);
        for (int i = t; i < HW; i += 256) ring[rx(HW, i, r_d)] = ring[rx(HW, i, r_s)];
        for (int i = t; i < OD; i += 256) pd[j * OD + i] = pd[src * OD + i];
        for (int i = t; i < KH * 128; i += 256) pk[i * 16 + j] = pk[i * 16 + src];
        if (t < VH) { pl[t * 32 + j] = pl[t * 32 + src]; pl[t * 32 + 16 + j] = pl[t * 32 + 16 + src]; }
    }
}
}
using namespace q4;
extern "C" {
int q4_lgate(const Lin* a) { RUN(64, k_lgate, tiles(a->n), *a); LAUNCHED(); }
int q4_lconv(const Lin* a) { RUN(256, k_lconv<false>, tiles(a->n) * 32, *a); LAUNCHED(); }
int q4_lgram(const Lin* a) { RUN(256, k_lgram, tiles(a->n) * KH, *a); LAUNCHED(); }
int q4_lscan(const Lin* a) { if (a->tree_p) { if (a->n <= 8 && a->m <= 8) RUN(256, (k_lscan_tree<8, false>), VH * 2, *a); else RUN(256, (k_lscan_tree<16, false>), VH * 2, *a); } else if (a->n <= 8 && a->m <= 8) RUN(256, k_lscan_short<false>, VH * 2, *a); else RUN(256, (k_lscan<16, false>), VH * 2, *a); LAUNCHED(); }
int q4_lout(const Lin* a) { if (a->n <= 2) RUN(256, k_lout_dense<2>, 16, *a); else if (a->n <= 4) RUN(256, k_lout_dense<4>, 16, *a); else if (a->n <= 8) RUN(256, k_lout_dense<8>, 16, *a); else RUN(256, k_lout<false>, tiles(a->n) * 16, *a); LAUNCHED(); }
int q4_ring(const void* y, void* ring, int stride, int cols, int n, int pos) { RUN(256, k_ring, n < 16 ? n : 16, y, ring, stride, cols, n, pos); LAUNCHED(); }
// [tightfit-engine] Multi-agent batch: nt tiles from a->tt, each with the state of its agent (a->sq). The number of launches does not depend on the number of agents.
// Convolution and decays; the history ring is written right here (a tile is no longer than 16)
int q4_mlconv(const Lin* a, int nt) { RUN(256, k_lconv<true>, nt * 32, *a); LAUNCHED(); }
// Gram matrices: tile buffers are already by tile number
int q4_mlgram(const Lin* a, int nt) { RUN(256, k_lgram, nt * KH, *a); LAUNCHED(); }
// State: a->tl is the list of launch tiles; tree means branching trees (k_lscan_tree), otherwise chains (k_lscan<16>)
// mode: 0 is chains (k_lscan<16>), 1 trees, 3 trees whose current and previous tile are no longer than 8, 2 chains whose current and previous tile are no longer than 8 (k_lscan_short, as on the single path)
int q4_mlscan(const Lin* a, int cnt, int mode) { if (!cnt) return 0; if (mode == 3) RUN(256, (k_lscan_tree<8, true>), cnt * VH * 2, *a); else if (mode == 1) RUN(256, (k_lscan_tree<16, true>), cnt * VH * 2, *a); else if (mode == 2) RUN(256, k_lscan_short<true>, cnt * VH * 2, *a); else RUN(256, (k_lscan<16, true>), cnt * VH * 2, *a); LAUNCHED(); }
// Norm, gate and corrections for the next batch; the output is the usual [token][4096] in a->x
int q4_mlout(const Lin* a, int nt) { RUN(256, k_lout<true>, nt * 16, *a); LAUNCHED(); }
int q4_compact_lin(void* ring, void* pd, void* pk, void* pl, int pos, int ok, uint64_t map) { RUN(256, k_compact_lin, 1, ring, pd, pk, pl, pos, ok, map); LAUNCHED(); }
}
