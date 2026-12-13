// [tightfit-engine] Prompt reading: up to BATCH tokens at once, in tiles of TW = 16 tokens. Multiplication inputs are FP16 [tile][n][16] (tx): scalars read them.
// Residual, states and multiplication outputs are [token][n] (rx): the wave reads them, and a cache line is used in full.
#pragma once
#include "rows.h"
// No more than 64 VGPR: then 4 waves fit on a SIMD and one covers the memory wait of another
#define FEW __attribute__((amdgpu_num_vgpr(64)))
static constexpr int TW = 16, HT = TW / 2, XN = D + D / 32, AO = QH * HD + QH * HD / 32;
// Multiplication outputs lie in FP16 raised LIFT times (group scales are about 1e-4: this keeps the digits); the reader multiplies by DROP
static constexpr float LIFT = 32.0f, DROP = 1.0f / LIFT;
TIGHTFIT_FN size_t tx(int n, int i, int w) { return ((size_t)(w >> 4) * n + i) * TW + (w & 15); }
TIGHTFIT_FN size_t rx(int n, int i, int w) { return (size_t)w * n + i; }
__host__ TIGHTFIT_FN constexpr int tiles(int n) { return (n + TW - 1) / TW; }
