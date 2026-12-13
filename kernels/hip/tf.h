// [tightfit-engine] Shared by the kernels: errors, reduction over group threads, model sizes.
#pragma once
#include "codec.h"
#include "aql.h"
#include <cstdio>
inline thread_local char g_err[256] = "";
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { snprintf(g_err, sizeof g_err, "%s: %s", #x, hipGetErrorString(e_)); return 1; } } while (0)
inline bool g_prof = false;                                    // profile by the GPU clock, see aql.cpp
#define RUN(...) do { if (run(__VA_ARGS__)) return 1; } while (0)
#define LAUNCHED_AS(tag) return aql_label(__func__, tag)
#define LAUNCHED() LAUNCHED_AS(0)

extern "C" int tf_copy_dev(const void* x, void* y, int words);  // prep.cpp
static constexpr int D = 2304, HD = 128, KVH = 8, QH = 24, NEXP = 128, TOPK = 8, MAXW = 4;
static constexpr float EPS = 1e-6f, QK_CLIP = 22.627417f;
// KV: 16 levels u = 0..15, value (u - 7.5) * s; s = 0.3352 * sigma is optimal for a normal distribution,
// and after a Hadamard the coordinates are nearly normal
static constexpr float KV_STEP = 0.3352f;

// Sum (or maximum) over N threads of a group for K values. red is LDS for K * N floats. All threads get the result.
template <int N, int K, bool MAX = false> TIGHTFIT_FN void reduce(float* red, float* v, int k = K) {
    const int t = threadIdx.x, n = N / 16;
    auto op = [](float a, float b) { return MAX ? fmaxf(a, b) : a + b; };
    for (int i = 0; i < k; i++) red[i * N + t] = v[i];
    __syncthreads();
    if (t < n) for (int i = 0; i < k; i++) { float s = red[i * N + t]; for (int j = 1; j < 16; j++) s = op(s, red[i * N + t + j * n]); red[i * N + t] = s; }
    __syncthreads();
    for (int i = 0; i < k; i++) { float s = red[i * N]; for (int j = 1; j < n; j++) s = op(s, red[i * N + j]); v[i] = s; }
    __syncthreads();
}
template <int N> TIGHTFIT_FN float reduce1(float* red, float v) { reduce<N, 1>(red, &v); return v; }
// Hadamard over 128 threads, orthonormal; buf is LDS for 128 floats
TIGHTFIT_FN float hadamard128(float* buf, float v) {
    const int t = threadIdx.x;
    for (int s = 1; s < 128; s <<= 1) { buf[t] = v; __syncthreads(); const float p = buf[t ^ s]; v = t & s ? p - v : v + p; __syncthreads(); }
    return v * 0.08838834764831845f;
}
TIGHTFIT_FN float bf(ushort v) { return __uint_as_float((uint)v << 16); }
TIGHTFIT_FN float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
