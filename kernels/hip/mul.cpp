// [tightfit-engine] Multiplication of a packed matrix by W vectors with on-the-fly unpacking: y[r][w] = <W[r], x[w]>.
// x is common to all threads, so it goes through scalar loads into SGPR. Sums over 32 elements (zero shift) follow x.
#include "rows.h"
#include <chrono>

// Group = 64 rows x 3 input segments (a wave per segment): even a 1024-row matrix occupies all 8 CUs.
static constexpr int CUT = 3;
template <int W> TIGHTFIT_FN void join(float* red, float* a) {      // add up the segments; the result is in threads 0..63
    const int t = threadIdx.x; for (int w = 0; w < W; w++) red[w * 192 + t] = a[w]; __syncthreads();
    if (t < 64) for (int w = 0; w < W; w++) a[w] += red[w * 192 + t + 64] + red[w * 192 + t + 128];
}
// x: [n_in][W], followed by sums [n_in / 32][W]; y: [rows][W]
template <int T, int W> __global__ void __launch_bounds__(192) k_mul(const uint* __restrict__ m, const float* __restrict__ x, float* __restrict__ y, uint blocks, uint rows) {
    __shared__ uint lut[Book<T>::words ? Book<T>::words : 1]; __shared__ float red[W * 192]; book_init<T, 192>(lut);
    const int t = threadIdx.x, lane = t & 63; const uint cut = __builtin_amdgcn_readfirstlane(t >> 6), r = blockIdx.x * 64 + lane;
    const float* sums = x + (size_t)blocks * Ty<T>::weights * W; float acc[W] = {};
    row_mul<T, W, (W == 1)>(m + blockIdx.x * group_words<T>(blocks), lane, blocks, lut, x, sums, acc, blocks * cut / CUT, blocks * (cut + 1) / CUT);
    join<W>(red, acc); if (t < 64 && r < rows) for (int w = 0; w < W; w++) y[(size_t)r * W + w] = acc[w];
}
// Dense BF16, one or two with a shared input. Layout: [64 rows][input pair][row], a word is two neighbouring weights of a row
template <int W> __global__ void __launch_bounds__(192) k_dense(const uint* __restrict__ m, const uint* __restrict__ m2, const float* __restrict__ x, float* __restrict__ y, float* __restrict__ y2, uint n_in, uint rows, uint rows2) {
    __shared__ float red[W * 192]; const int t = threadIdx.x, lane = t & 63; const uint cut = __builtin_amdgcn_readfirstlane(t >> 6), n1 = (rows + 63) / 64; uint g = blockIdx.x;
    if (g >= n1) { g -= n1; m = m2; y = y2; rows = rows2; }
    const uint* b = m + (size_t)g * n_in * 32 + lane; float a[W] = {};
    for (uint i = n_in / 32 * cut / CUT * 16; i < n_in / 32 * (cut + 1) / CUT * 16; i += 16) {
        uint v[16];
        #pragma unroll
        for (int k = 0; k < 16; k++) v[k] = b[(i + k) * 64];
        #pragma unroll
        for (int k = 0; k < 16; k++) { const float lo = __uint_as_float(v[k] << 16), hi = __uint_as_float(v[k] & 0xffff0000u); for (int w = 0; w < W; w++) a[w] = __builtin_fmaf(hi, x[((i + k) * 2 + 1) * W + w], __builtin_fmaf(lo, x[(i + k) * 2 * W + w], a[w])); }
    }
    join<W>(red, a); const uint r = g * 64 + lane; if (t < 64 && r < rows) for (int w = 0; w < W; w++) y[r * W + w] = a[w];
}
template <int T> static int launch(int width, const void* m, const void* x, void* y, uint blocks, uint rows) {
    const uint n = (rows + 63) / 64;
    switch (width) {
#define X(w) case w: RUN(192, (k_mul<T, w>), n, (const uint*)m, (const float*)x, (float*)y, blocks, rows); return 0;
    X(1) X(2) X(4)
#undef X
    default: snprintf(g_err, sizeof g_err, "tf_mul: width %d is not supported", width); return 1; }
}
extern "C" {
int tf_mul_run(int ty, int width, const void* m, const void* x, void* y, uint n_in, uint rows) {
    switch (ty) {
#define X(t) case t: if (launch<t>(width, m, x, y, n_in / Ty<t>::weights, rows)) return 1; break;
    X(Q4_K) X(Q5_K) X(Q6_K) X(Q8_0) X(IQ4_XS)
#undef X
    default: snprintf(g_err, sizeof g_err, "tf_mul: type %d is not supported", ty); return 1; }
    LAUNCHED_AS(ty);
}
int tf_dense(const void* m, int rows, const void* m2, int rows2, const void* x, void* y, void* y2, int n_in, int W) {
    const int n = (rows + 63) / 64 + (rows2 + 63) / 64;
    switch (W) {
#define X(w) case w: RUN(192, k_dense<w>, n, m, m2, x, y, y2, n_in, rows, rows2); break;
    X(1) X(2) X(4)
#undef X
    default: snprintf(g_err, sizeof g_err, "tf_dense: width %d", W); return 1; }
    LAUNCHED();
}
// ms is the time of `reps` identical launches in a row
int tf_mul(int ty, int width, const void* m, const void* x, void* y, uint n_in, uint rows, int reps, float* ms) {
    if (aql_wait()) return 1; auto t = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; i++) if (tf_mul_run(ty, width, m, x, y, n_in, rows)) return 1;
    if (aql_wait()) return 1; *ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t).count(); return 0;
}
}
