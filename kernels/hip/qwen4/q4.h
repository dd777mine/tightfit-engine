// [tightfit-engine] Qwen4-35B-A3B: sizes and layouts.
// Multiplication input: FP16 [tile][n + n / 32][16 tokens] (tx), and for a batch longer than 16 a wide tile [128 tokens][n][128 tokens] without sums (q4_wide.cpp). Multiplication output: FP16 [token][rows], raised LIFT times (rx). Residual: float [token][8192].
#pragma once
#include "../pre_gemm.h"
namespace q4 {
static constexpr int QD = 2048, HC = 4, HW = QD * HC, LR = 256, NX = 256, FF = 512, RG = 32;   // RG: positions in the history rings
static constexpr int QX = QD + QD / 32, HX = HW + HW / 32, LX = LR + LR / 32, OD = 4096, OX = OD + OD / 32, FX = FF + FF / 32;
static constexpr int VH = 32, KH = 16, SD = 128;                                                // linear attention: V heads, QK heads, head size
static constexpr int AH = 16, AD = 256, KV = 2, IH = 4, ID = 128, ROT = 64, TOPB = 512;         // full attention; ROT: how many coordinates RoPE rotates
static constexpr float QEPS = 1e-6f;
TIGHTFIT_FN __host__ constexpr bool is_wide(int n) { return n > 16; }                            // n: tokens in the batch
// [tightfit-engine] Largest batch of the narrow (quantized) path, set by the host (q4_wmax); longer ones use wide FP16 tiles
extern int g_wmax;
inline bool host_wide(int n) { return n > g_wmax; }
// [tightfit-engine] Multi-agent batch. A tile is up to 16 tokens of one agent; batch tokens lie densely, a tile starts at token off.
// A state kernel takes its tile from the table by blockIdx and then computes as for one agent with n = tile.n
struct MTile { int slot, pos, n, m, off, pad[3]; uint64_t tree_p, tree_d; uint16_t desc[16]; };
struct MLin { h1* ring; h1* S; h1* pd; h1* pk; h1* pl; };                                  // linear layer state of an agent
struct MAtt { int8_t* K; uint* V; h1* S; h1* pool; h1* iring; };                                // KV of a full layer of an agent
static constexpr int MROPE = 24;
// [tightfit-engine] Tile fields are the same across the group: readfirstlane makes them scalar (otherwise asm "+s" in k_ascore does not compile)
TIGHTFIT_FN int uni(int x) { return __builtin_amdgcn_readfirstlane(x); }
template <class T> TIGHTFIT_FN T* uni(T* p) { const uint64_t v = (uint64_t)p; return (T*)((uint64_t)(uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)v) | (uint64_t)(uint32_t)__builtin_amdgcn_readfirstlane((int)(v >> 32)) << 32); }
TIGHTFIT_FN uint64_t uni64(uint64_t v) { return (uint64_t)(uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)v) | (uint64_t)(uint32_t)__builtin_amdgcn_readfirstlane((int)(v >> 32)) << 32; }                                                                 // RoPE rows per tile: from the start of a group of four to depth 16
// Into how many parts the input of matrices with 257-260 rows is split (otherwise too few waves): the output is partial sums [part][token][rows], the reader adds them
TIGHTFIT_FN __host__ constexpr int parts_of(int n_in, bool wide) { return wide ? n_in / (n_in == 8192 ? 1024 : 512) : 1; }
// Tokens in one part: even, because a thread writes tokens in pairs
TIGHTFIT_FN __host__ constexpr int part_n(int n) { return n + (n & 1); }
// Where the 16 neighbouring tokens of tile u of input e lie: number of FP16 from the start of the buffer
TIGHTFIT_FN __host__ size_t inx(bool wide, int n_in, int e, int u) { return wide ? ((size_t)(u >> 3) * n_in + e) * 128 + (u & 7) * 16 : ((size_t)u * (n_in + n_in / 32) + e) * 16; }
typedef const __attribute__((address_space(4))) float cfl;
typedef float f16v __attribute__((ext_vector_type(16), aligned(4)));
typedef const __attribute__((address_space(4))) f16v cf16;
typedef uint u16v __attribute__((ext_vector_type(16), aligned(4)));
typedef uint u8v __attribute__((ext_vector_type(8), aligned(4)));
TIGHTFIT_FN f16v row16(const float* p) { return *(cf16*)(cfl*)p; }                                   // the address is the same for the whole wave: a scalar load
TIGHTFIT_FN float silu(float x) { return x / (1.0f + __expf(-x)); }
TIGHTFIT_FN float gate(float x) { return 1.0f / (1.0f + __expf(-x)); }
// a + s * half of an FP16 pair from a scalar register, in one instruction (v_mad_mix_f32): the compiler does not emit it itself
template <bool HI> TIGHTFIT_FN float mix(uint p, float s, float a) { float r; if constexpr (HI) asm("v_mad_mix_f32 %0, %1, %2, %3 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "=v"(r) : "s"(p), "v"(s), "v"(a)); else asm("v_mad_mix_f32 %0, %1, %2, %3 op_sel_hi:[1,0,0]" : "=v"(r) : "s"(p), "v"(s), "v"(a)); return r; }
TIGHTFIT_FN h2 pack2(float a, float b) { return (h2){(h1)a, (h1)b}; }
// Short batch: dense input, [n + n / 32][W] FP16.
// A cache line of input (16 words) is 16 / H weights: one scalar load. The next two are already on the way while this one is computed
template <int T, int W> TIGHTFIT_FN void tile_short(const h2* w, const h1* s, h1 zc, cuint* x, const h1* z, h2* tot) {
    constexpr int H = W / 2, R = 16 / H, N = 32 / R, PART = two_scales<T> ? 16 : 32; auto load = [&](int i) { return *(const __attribute__((address_space(4))) u16v*)(x + i * 16); };
    u16v n0 = load(0), n1 = load(1); h2 a[H] = {};
    #pragma unroll
    for (int i = 0; i < N; i++) {
        const u16v now = n0; n0 = n1; if (i + 2 < N) n1 = load(i + 2);
        #pragma unroll
        for (int j = 0; j < R; j++) for (int k = 0; k < H; k++) a[k] = F16M::mac(w[pr<T>(i * R + j)][hf<T>(i * R + j)], __builtin_bit_cast(h2, (uint)now[j * H + k]), a[k]);
        asm("" : "+s"(x) : "v"(__builtin_bit_cast(uint, a[H - 1])));
        if ((i + 1) * R % PART == 0) for (int k = 0; k < H; k++) { tot[k] = F16M::mac(s[two_scales<T> ? i * R / 16 : 0], a[k], tot[k]); a[k] = (h2){0, 0}; }
    }
    if constexpr (uses_sum<T>) { const h2* z2 = (const h2*)z; for (int k = 0; k < H; k++) tot[k] = F16M::mac(zc, z2[k], tot[k]); }
}
// A row over a dense input, blocks b0..b1
template <int T, int W> TIGHTFIT_FN void row_short(const uint* base, uint r, uint blocks, const uint* lut, const h1* x, h2* a, uint b0, uint b1) {
    constexpr int G = Ty<T>::weights / 32, P = (Ty<T>::bytes - (own_scale<T> ? 2 : 0)) / 4; const ushort* sc = (const ushort*)base + r + (size_t)b0 * 64; const uint* body = base + (own_scale<T> ? blocks * 32 : 0) + r + (size_t)b0 * P * 64; const h1* z0 = x + (size_t)blocks * Ty<T>::weights * W;
    for (uint b = b0; b < b1; b++, body += P * 64, sc += 64) {
        const float d = own_scale<T> ? half2f(*sc) : 0.0f; auto p = [&](int k) { return body[k * 64]; };
        #pragma nounroll
        for (int g = 0; g < G; g++) { h2 w[16]; float s[2] = {}, zc = 0; decode32<T>(p, lut, d, g, w, s, zc); const h1 sh[2] = {(h1)(s[0] * LIFT), (h1)(s[1] * LIFT)}; const uint i = b * G + g; tile_short<T, W>(w, sh, (h1)(zc * LIFT), (cuint*)(x + (size_t)i * 32 * W), z0 + (size_t)i * W, a); }
    }
}
}
