// [tightfit-engine] Qwen4 vision encoder (ViT 27 layers + 2x2 Merger) on Vega 8 (gfx90c):
// - k_vis_wide: a clean R=64 wide GEMM (0 spills, 0 LDS, weights-once order in L2 -> ~2.3 TFLOPS FP16).
// - k_vis_add_ln / k_vis_add_post_ln: fused residual (res += add + bias) + LayerNorm straight into wide tiles tx.
// - k_vis_gelu_tx / k_vis_bias_f32: +bias + GELU tanh -> wide tx and the final mm2 -> float.
// - k_vis_rope_pack: +qkv_b + 2D IMRoPE + Q*scale + Q/K/V layout without bank conflicts.
// - k_vis_attn: non-causal FlashAttention on v_pk_fma_f16 in 26 KB of LDS (D_HEAD=72, 16 heads).
#include "q4.h"

namespace q4 {

static constexpr int VIS_D = 1152;
static constexpr int VIS_H = 16;
static constexpr int VIS_HD = 72;
static constexpr int VIS_M = 4608;
static constexpr float VIS_EPS = 1e-6f;
static constexpr float VIS_SCALE = 0.11785113019775793f; // 1 / sqrt(72)

TIGHTFIT_FN float vis_gelu_tanh(float v) {
    const float u = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    const float e = __expf(-2.0f * fabsf(u));
    float th = (1.0f - e) / (1.0f + e);
    if (u < 0.0f) th = -th;
    return 0.5f * v * (1.0f + th);
}

TIGHTFIT_FN float warp_sum16(float v) {
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

TIGHTFIT_FN float warp_max4(float v) {
    v = fmaxf(v, __shfl_xor(v, 2));
    v = fmaxf(v, __shfl_xor(v, 1));
    return v;
}
TIGHTFIT_FN float warp_sum4(float v) {
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

// If add != nullptr, updates the residual res += add + add_b; then a two-pass LayerNorm -> wide tiles tx [wv][1152][128]
__global__ void __launch_bounds__(256)
k_vis_add_ln(float* __restrict__ res, const h1* __restrict__ add, const float* __restrict__ add_b, const float* __restrict__ g, const float* __restrict__ b, h1* __restrict__ tx, int n) {
    __shared__ float mu[128], istd[128];
    __shared__ h1 tile[16][132];
    const int wv = blockIdx.x, tid = threadIdx.x, tk = tid >> 4, col = tid & 15;

    for (int grp = 0; grp < 8; grp++) {
        const int wl = grp * 16 + tk, w = wv * 128 + wl;
        float s = 0.0f;
        if (w < n) {
            float* row = res + (size_t)w * VIS_D;
            if (add) {
                const h1* arow = add + (size_t)w * VIS_D;
                for (int d = col; d < VIS_D; d += 16) {
                    const float nv = row[d] + (float)arow[d] + add_b[d];
                    row[d] = nv;
                    s += nv;
                }
            } else {
                for (int d = col; d < VIS_D; d += 16) s += row[d];
            }
        }
        const float m = warp_sum16(s) * (1.0f / (float)VIS_D);
        float v2 = 0.0f;
        if (w < n) {
            const float* row = res + (size_t)w * VIS_D;
            for (int d = col; d < VIS_D; d += 16) { const float df = row[d] - m; v2 += df * df; }
        }
        const float var = warp_sum16(v2) * (1.0f / (float)VIS_D);
        if (col == 0) {
            mu[wl] = m;
            istd[wl] = rsqrtf(var + VIS_EPS);
        }
    }
    __syncthreads();

    const int c_off = tid >> 6, t = tid & 63;
    for (int d0 = 0; d0 < VIS_D; d0 += 16) {
        const int d = d0 + col;
        const float gv = g[d], bv = b[d];
        for (int grp = 0; grp < 8; grp++) {
            const int wl = grp * 16 + tk, w = wv * 128 + wl;
            const h1 val = (w < n) ? (h1)((res[(size_t)w * VIS_D + d] - mu[wl]) * istd[wl] * gv + bv) : (h1)0.0f;
            tile[col][wl] = val;
        }
        __syncthreads();
        for (int k = 0; k < 16; k += 4) {
            const int dl = k + c_off;
            const h2 p = (h2){tile[dl][2 * t], tile[dl][2 * t + 1]};
            ((h2*)(tx + ((size_t)wv * VIS_D + (d0 + dl)) * 128))[t] = p;
        }
        __syncthreads();
    }
}

// Residual update after the last layer + final LayerNorm -> wide tiles [n_out/128][4608][128]
__global__ void __launch_bounds__(256)
k_vis_add_post_ln(float* __restrict__ res, const h1* __restrict__ add, const float* __restrict__ add_b, const float* __restrict__ g, const float* __restrict__ b, h1* __restrict__ tx_m, int n_pos) {
    __shared__ float red[256];
    const int p = blockIdx.x, t = threadIdx.x;
    float* row = res + (size_t)p * VIS_D;
    float s = 0.0f;
    if (add) {
        const h1* arow = add + (size_t)p * VIS_D;
        for (int c = t; c < VIS_D; c += 256) {
            const float nv = row[c] + (float)arow[c] + add_b[c];
            row[c] = nv;
            s += nv;
        }
    } else {
        for (int c = t; c < VIS_D; c += 256) s += row[c];
    }
    const float mean = reduce1<256>(red, s) * (1.0f / (float)VIS_D);
    float v2 = 0.0f;
    for (int c = t; c < VIS_D; c += 256) { const float df = row[c] - mean; v2 += df * df; }
    const float inv = rsqrtf(reduce1<256>(red, v2) * (1.0f / (float)VIS_D) + VIS_EPS);
    const int o = p >> 2, slot = p & 3, wv = o >> 7, wl = o & 127;
    for (int c = t; c < VIS_D; c += 256) {
        const float nv = (row[c] - mean) * inv * g[c] + b[c];
        const int km = slot * VIS_D + c;
        tx_m[((size_t)wv * VIS_M + km) * 128 + wl] = (h1)nv;
    }
}

// GEMM output [n][rows] + bias + GELU tanh -> wide tile tx [wv][rows][128]
__global__ void __launch_bounds__(256)
k_vis_gelu_tx(const h1* __restrict__ in_row, const float* __restrict__ bias, h1* __restrict__ tx_out, int rows, int n) {
    __shared__ h1 tile[16][132];
    const int rb = (rows + 15) / 16;
    const int r_blk = blockIdx.x % rb, wv = blockIdx.x / rb;
    const int row0 = r_blk * 16;
    const int tid = threadIdx.x, tk = tid >> 4, col = tid & 15;
    const int r = row0 + col;
    const float bi = (r < rows && bias) ? bias[r] : 0.0f;

    for (int grp = 0; grp < 8; grp++) {
        const int wl = grp * 16 + tk, w = wv * 128 + wl;
        h1 val = (h1)0.0f;
        if (w < n && r < rows) {
            val = (h1)vis_gelu_tanh((float)in_row[(size_t)w * rows + r] + bi);
        }
        tile[col][wl] = val;
    }
    __syncthreads();

    const int c_off = tid >> 6, t = tid & 63;
    for (int k = 0; k < 16; k += 4) {
        const int dl = k + c_off, rg = row0 + dl;
        if (rg < rows) {
            const h2 p = (h2){tile[dl][2 * t], tile[dl][2 * t + 1]};
            ((h2*)(tx_out + ((size_t)wv * rows + rg) * 128))[t] = p;
        }
    }
}

// Final mm2 output: row-major h1 + bias -> float
__global__ void __launch_bounds__(256)
k_vis_bias_f32(const h1* __restrict__ in_h1, const float* __restrict__ bias, float* __restrict__ out_f32, int cols, int total) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total) out_f32[i] = (float)in_h1[i] + bias[i % cols];
}

// A clean R=64 wide GEMM (a copy of q4_wide.cpp without spills, but with r in the outer loop and wv in the inner one)
struct VisW64 { uint v[32]; };
TIGHTFIT_FN VisW64 vis_wload64(cuint* p) {
    typedef const __attribute__((address_space(4))) u16v cu16v;
    VisW64 w;
    const u16v a = *(cu16v*)p, b = *(cu16v*)(p + 16);
    for (int k = 0; k < 16; k++) { w.v[k] = a[k]; w.v[16 + k] = b[k]; }
    return w;
}

__global__ void __launch_bounds__(64) __attribute__((amdgpu_num_vgpr(84)))
k_vis_wide64(const h1* __restrict__ m, const h1* __restrict__ x, h1* __restrict__ y, uint N, uint rows, int n) {
    constexpr int R = 64, WF = 4;
    const uint nw = (uint)(n + 127) / 128;
    const uint r = blockIdx.x / nw, wv = blockIdx.x % nw, t = threadIdx.x;
    cuint* w = (cuint*)(m + (size_t)r * N * R);
    const uint* xp = (const uint*)x + (size_t)wv * N * 64 + t;

    h2 a[R];
    for (int i = 0; i < R; i++) a[i] = (h2){0, 0};
    uint xn[WF];
    for (int i = 0; i < WF; i++) xn[i] = xp[i * 64];

    VisW64 f = vis_wload64(w);
    #pragma nounroll
    for (uint c = 0; c < N; c += 4) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const h2 v = as_h2(xn[0]);
            for (int k = 0; k + 1 < WF; k++) xn[k] = xn[k + 1];
            xn[WF - 1] = xp[(i + WF) * 64];
            const VisW64 q = f;
            f = vis_wload64(w + (i + 1) * (R / 2));
            #pragma unroll
            for (int z = 0; z < R; z++) {
                const h2 p = as_h2(q.v[z / 2]);
                a[z] = F16M::mac(p[z & 1], v, a[z]);
            }
            asm("" : "+s"(w) : "v"(__builtin_bit_cast(uint, a[R - 1])));
        }
        w = same(w) + 4 * (R / 2);
        xp += 4 * 64;
    }

    const int w0 = (int)(wv * 128 + t * 2);
    if (w0 >= n) return;
    h1* o = y + (size_t)w0 * rows + r * R;
    const int left = (int)rows - (int)(r * R);
    if (left >= R) {
        #pragma unroll
        for (int i = 0; i < R; i += 8) {
            uint4 p, q;
            uint *pp = &p.x, *qq = &q.x;
            for (int k = 0; k < 4; k++) {
                pp[k] = __builtin_bit_cast(uint, (h2){a[i + 2 * k].x, a[i + 2 * k + 1].x});
                qq[k] = __builtin_bit_cast(uint, (h2){a[i + 2 * k].y, a[i + 2 * k + 1].y});
            }
            *(uint4*)(o + i) = p;
            if (w0 + 1 < n) *(uint4*)(o + rows + i) = q;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < R; i++) {
            if (i < left) {
                o[i] = a[i].x;
                if (w0 + 1 < n) o[rows + i] = a[i].y;
            }
        }
    }
}

// Add bias qkv_b, apply 2D IMRoPE to Q and K (Q is multiplied by VIS_SCALE at once), lay out for FlashAttention
__global__ void __launch_bounds__(64)
k_vis_rope_pack(const h1* __restrict__ qkv, const float* __restrict__ qkv_b, const float* __restrict__ rope_tab, h1* __restrict__ q_t, uint* __restrict__ k_pack, h1* __restrict__ v_pack, int n_pos, int n_pad) {
    __shared__ h1 k_rot[VIS_HD];
    const int p = blockIdx.x / VIS_H, h = blockIdx.x % VIS_H, t = threadIdx.x;
    const int u = p >> 4, iq = p & 15, ck = p >> 6, kl = p & 63, nk = n_pad >> 6;
    constexpr int HD2 = VIS_HD / 2;

    if (p < n_pos) {
        if (t < HD2) {
            const float c = rope_tab[(size_t)p * VIS_HD + t];
            const float s = rope_tab[(size_t)p * VIS_HD + HD2 + t];
            const h1* qp = qkv + (size_t)p * (3 * VIS_D) + h * VIS_HD;
            const h1* kp = qkv + (size_t)p * (3 * VIS_D) + VIS_D + h * VIS_HD;
            const h1* vp = qkv + (size_t)p * (3 * VIS_D) + 2 * VIS_D + h * VIS_HD;
            const float* qb = qkv_b + h * VIS_HD;
            const float* kb = qkv_b + VIS_D + h * VIS_HD;
            const float* vb = qkv_b + 2 * VIS_D + h * VIS_HD;

            const float q0 = (float)qp[t] + qb[t], q1 = (float)qp[t + HD2] + qb[t + HD2];
            q_t[((size_t)(u * VIS_H + h) * VIS_HD + t) * 16 + iq] = (h1)((q0 * c - q1 * s) * VIS_SCALE);
            q_t[((size_t)(u * VIS_H + h) * VIS_HD + t + HD2) * 16 + iq] = (h1)((q0 * s + q1 * c) * VIS_SCALE);

            const float k0 = (float)kp[t] + kb[t], k1 = (float)kp[t + HD2] + kb[t + HD2];
            k_rot[t] = (h1)(k0 * c - k1 * s);
            k_rot[t + HD2] = (h1)(k0 * s + k1 * c);

            v_pack[((size_t)h * n_pad + p) * VIS_HD + t] = (h1)((float)vp[t] + vb[t]);
            v_pack[((size_t)h * n_pad + p) * VIS_HD + t + HD2] = (h1)((float)vp[t + HD2] + vb[t + HD2]);
        }
    } else {
        if (t < HD2) {
            q_t[((size_t)(u * VIS_H + h) * VIS_HD + t) * 16 + iq] = (h1)0.0f;
            q_t[((size_t)(u * VIS_H + h) * VIS_HD + t + HD2) * 16 + iq] = (h1)0.0f;
            k_rot[t] = (h1)0.0f;
            k_rot[t + HD2] = (h1)0.0f;
            v_pack[((size_t)h * n_pad + p) * VIS_HD + t] = (h1)0.0f;
            v_pack[((size_t)h * n_pad + p) * VIS_HD + t + HD2] = (h1)0.0f;
        }
    }
    __syncthreads();
    if (t < HD2) {
        const uint pair = __builtin_bit_cast(uint, (h2){k_rot[2 * t], k_rot[2 * t + 1]});
        k_pack[((((size_t)h * nk + ck) * HD2 + t) * 64) + kl] = pair;
    }
}

// Bidirectional FlashAttention for ViT (D_HEAD=72, 16 heads, 0 spills)
__global__ void __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(108)))
k_vis_attn(const h1* __restrict__ q_t, const uint* __restrict__ k_pack, const h1* __restrict__ v_pack, h1* __restrict__ tx_out, int n_pos, int n_pad) {
    typedef const __attribute__((address_space(4))) u16v cu16v;
    constexpr int HD2 = VIS_HD / 2;

    __shared__ union {
        uint K[HD2 * 64];
        float P[4][16 * 64];
    } kp;
    __shared__ h1 V_lds[64 * VIS_HD];
    __shared__ float m_state[4][16];
    __shared__ float l_state[4][16];
    __shared__ float w_alpha[4][16];

    const int bq = blockIdx.x / VIS_H, h = blockIdx.x % VIS_H;
    const int tid = threadIdx.x, w_id = __builtin_amdgcn_readfirstlane(tid >> 6), t = tid & 63;
    const int nk = n_pad >> 6;
    const int u = bq * 4 + w_id;
    const int q_pair = t >> 3, d_slice = t & 7;

    if (tid < 64) {
        m_state[tid >> 4][tid & 15] = -1e30f;
        l_state[tid >> 4][tid & 15] = 0.0f;
        w_alpha[tid >> 4][tid & 15] = 0.0f;
    }
    float o_acc[9][2] = {};

    const int u_clamped = __builtin_amdgcn_readfirstlane((u * 16 < n_pos) ? u : 0);
    cuint* q_base = (cuint*)(q_t + (size_t)(u_clamped * VIS_H + h) * VIS_HD * 16);

    #pragma nounroll
    for (int ck = 0; ck < nk; ck++) {
        const uint* kg = k_pack + ((size_t)h * nk + ck) * HD2 * 64;
        const uint* vg = (const uint*)(v_pack + ((size_t)h * n_pad + ck * 64) * VIS_HD);
        for (int i = tid; i < 36 * 64; i += 256) {
            kp.K[i] = kg[i];
            ((uint*)V_lds)[i] = vg[i];
        }
        __syncthreads();

        h2 c_acc[8] = {};
        cuint* qb = q_base;
        u16v q_next = *(cu16v*)qb;
        #pragma unroll
        for (int dp = 0; dp < HD2; dp++) {
            const u16v q_now = q_next;
            if (dp + 1 < HD2) q_next = *(cu16v*)(qb + (dp + 1) * 16);
            const h2 k2 = as_h2(kp.K[dp * 64 + t]);
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                c_acc[w] = F16M::mac(k2.x, as_h2(q_now[w]), c_acc[w]);
                c_acc[w] = F16M::mac(k2.y, as_h2(q_now[8 + w]), c_acc[w]);
            }
            asm("" : "+s"(qb) : "v"(__builtin_bit_cast(uint, c_acc[7])));
        }
        __syncthreads();

        float* Pw = kp.P[w_id];
        const int ik = ck * 64 + t;
        const bool k_valid = ik < n_pos;
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            Pw[(2 * w) * 64 + t] = k_valid ? (float)c_acc[w].x : -1e30f;
            Pw[(2 * w + 1) * 64 + t] = k_valid ? (float)c_acc[w].y : -1e30f;
        }
        __syncthreads();

        const int q_loc = t >> 2, lane = t & 3;
        float pv[16], cm = -1e30f;
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            pv[j] = Pw[q_loc * 64 + lane * 16 + j];
            cm = fmaxf(cm, pv[j]);
        }
        cm = warp_max4(cm);
        const float m_old = m_state[w_id][q_loc];
        const float m_new = fmaxf(m_old, cm);
        const float alpha = (ck == 0) ? 0.0f : __expf(m_old - m_new);
        float cs = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            pv[j] = __expf(pv[j] - m_new);
            cs += pv[j];
        }
        cs = warp_sum4(cs);
        if (lane == 0) {
            m_state[w_id][q_loc] = m_new;
            l_state[w_id][q_loc] = (ck == 0 ? 0.0f : l_state[w_id][q_loc] * alpha) + cs;
            w_alpha[w_id][q_loc] = alpha;
        }
        __syncthreads();
        h1* P16w = (h1*)Pw;
        #pragma unroll
        for (int j = 0; j < 16; j++) P16w[q_loc * 64 + lane * 16 + j] = (h1)pv[j];
        __syncthreads();

        const float a0 = w_alpha[w_id][2 * q_pair], a1 = w_alpha[w_id][2 * q_pair + 1];
        #pragma unroll
        for (int k = 0; k < 9; k++) {
            o_acc[k][0] *= a0;
            o_acc[k][1] *= a1;
        }
        h2 pv_acc[9] = {};
        for (int m0 = 0; m0 < 64; m0 += 4) {
            const uint2 p0 = *(const uint2*)(P16w + (2 * q_pair) * 64 + m0);
            const uint2 p1 = *(const uint2*)(P16w + (2 * q_pair + 1) * 64 + m0);
            const h2 p0a = as_h2(p0.x), p0b = as_h2(p0.y), p1a = as_h2(p1.x), p1b = as_h2(p1.y);
            const h2 ph[4] = {(h2){p0a.x, p1a.x}, (h2){p0a.y, p1a.y}, (h2){p0b.x, p1b.x}, (h2){p0b.y, p1b.y}};
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                const h1* vr = V_lds + (m0 + r) * VIS_HD + d_slice;
                #pragma unroll
                for (int k = 0; k < 9; k++) pv_acc[k] = F16M::mac(vr[k * 8], ph[r], pv_acc[k]);
            }
        }
        #pragma unroll
        for (int k = 0; k < 9; k++) {
            o_acc[k][0] += (float)pv_acc[k].x;
            o_acc[k][1] += (float)pv_acc[k].y;
        }
        __syncthreads();
    }

    const int q0 = bq * 64 + w_id * 16 + 2 * q_pair;
    if (q0 >= n_pos) return;
    const bool has1 = (q0 + 1) < n_pos;
    const float il0 = l_state[w_id][2 * q_pair] > 0.0f ? 1.0f / l_state[w_id][2 * q_pair] : 0.0f;
    const float il1 = (has1 && l_state[w_id][2 * q_pair + 1] > 0.0f) ? 1.0f / l_state[w_id][2 * q_pair + 1] : 0.0f;
    const int wv = q0 >> 7, sub_t = (q0 & 127) >> 1;
    #pragma unroll
    for (int k = 0; k < 9; k++) {
        const int col = h * VIS_HD + k * 8 + d_slice;
        const h2 val = pack2(o_acc[k][0] * il0, has1 ? o_acc[k][1] * il1 : 0.0f);
        ((h2*)(tx_out + ((size_t)wv * VIS_D + col) * 128))[sub_t] = val;
    }
}

} // namespace q4

extern "C" {
int q4_vis_add_ln(void* res, const void* add, const void* add_b, const void* g, const void* b, void* tx, int n) {
    using namespace q4;
    RUN(256, k_vis_add_ln, (n + 127) / 128, (float*)res, (const h1*)add, (const float*)add_b, (const float*)g, (const float*)b, (h1*)tx, n);
    LAUNCHED();
}
int q4_vis_add_post_ln(void* res, const void* add, const void* add_b, const void* g, const void* b, void* tx_m, int n_pos) {
    using namespace q4;
    RUN(256, k_vis_add_post_ln, n_pos, (float*)res, (const h1*)add, (const float*)add_b, (const float*)g, (const float*)b, (h1*)tx_m, n_pos);
    LAUNCHED();
}
int q4_vis_gelu_tx(const void* in_row, const void* bias, void* tx_out, int rows, int n) {
    using namespace q4;
    const uint nw = (uint)(n + 127) / 128, rb = (uint)(rows + 15) / 16;
    RUN(256, k_vis_gelu_tx, nw * rb, (const h1*)in_row, (const float*)bias, (h1*)tx_out, rows, n);
    LAUNCHED();
}
int q4_vis_bias_f32(const void* in_h1, const void* bias, void* out_f32, int cols, int n) {
    using namespace q4;
    const int total = cols * n;
    RUN(256, k_vis_bias_f32, (total + 255) / 256, (const h1*)in_h1, (const float*)bias, (float*)out_f32, cols, total);
    LAUNCHED();
}
int q4_vis_wide(const void* m, const void* x, void* y, uint32_t n_in, uint32_t rows, int n) {
    using namespace q4;
    const uint nw = (uint)(n + 127) / 128, groups = (rows + 63) / 64 * nw;
    RUN(64, k_vis_wide64, groups, (const h1*)m, (const h1*)x, (h1*)y, n_in, rows, n);
    LAUNCHED_AS((int)rows);
}
int q4_vis_rope(const void* qkv, const void* qkv_b, const void* rope_tab, void* q_t, void* k_pack, void* v_pack, int n_pos, int n_pad) {
    using namespace q4;
    RUN(64, k_vis_rope_pack, n_pad * VIS_H, (const h1*)qkv, (const float*)qkv_b, (const float*)rope_tab, (h1*)q_t, (uint*)k_pack, (h1*)v_pack, n_pos, n_pad);
    LAUNCHED();
}
int q4_vis_attn(const void* q_t, const void* k_pack, const void* v_pack, void* tx_out, int n_pos, int n_pad) {
    using namespace q4;
    RUN(256, k_vis_attn, (n_pos + 63) / 64 * VIS_H, (const h1*)q_t, (const uint*)k_pack, (const h1*)v_pack, (h1*)tx_out, n_pos, n_pad);
    LAUNCHED();
}
}
