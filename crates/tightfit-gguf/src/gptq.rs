//! Data-aware Q4_K quantization (AWQ scale search + GPTQ on the inverse Hessian H^{-1}).
//! The Q4_K block format and column order are kept as is: the GPU decode kernels do not change.
use crate::{decode::f16_to_f32, encode::half, GgmlType};

/// Upper triangular Cholesky factor of the inverse Hessian: H^{-1} = U^T U,
/// and the channel importance imp[j] = 1 / U[j, j]^2.
pub struct GptqFactor {
    pub n_in: usize,
    /// Rows of U (size n_in * n_in, only k >= j is stored)
    pub u: Vec<f32>,
    /// 1.0 / U[j, j]
    pub inv_diag: Vec<f32>,
    /// Channel importance 1.0 / U[j, j]^2
    pub imp: Vec<f32>,
}

#[inline(always)]
fn dot16(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 16];
    let (ac, bc) = (a.chunks_exact(16), b.chunks_exact(16));
    let (ar, br) = (ac.remainder(), bc.remainder());
    for (x, y) in ac.zip(bc) {
        for m in 0..16 {
            acc[m] += x[m] * y[m];
        }
    }
    let mut s = 0.0f32;
    for m in 0..8 {
        s += acc[m] + acc[m + 8];
    }
    for (&x, &y) in ar.iter().zip(br) {
        s += x * y;
    }
    s
}

#[inline(always)]
fn norm_sq16(a: &[f32]) -> f64 {
    let mut acc = [0.0f64; 8];
    let ac = a.chunks_exact(8);
    let ar = ac.remainder();
    for x in ac {
        for m in 0..8 {
            let v = x[m] as f64;
            acc[m] += v * v;
        }
    }
    let mut s = acc[0] + acc[1] + acc[2] + acc[3] + acc[4] + acc[5] + acc[6] + acc[7];
    for &x in ar {
        let v = x as f64;
        s += v * v;
    }
    s
}

impl GptqFactor {
    /// Builds the upper triangular factor U (H^{-1} = U^T U) in two passes:
    /// 1) reverse Cholesky decomposition H = R * R^T (R is upper triangular),
    /// 2) inversion of R: U = R^{-1}. Both steps run over contiguous SIMD runs.
    pub fn from_hessian(n_in: usize, h: &[f32]) -> Result<Self, String> {
        assert_eq!(h.len(), n_in * n_in, "[tightfit-engine] wrong Hessian size");
        let mut diag_sum = 0.0f64;
        for i in 0..n_in {
            diag_sum += (h[i * n_in + i] as f64).max(0.0);
        }
        let diag_mean = diag_sum / n_in.max(1) as f64;
        if diag_mean <= 0.0 || !diag_mean.is_finite() {
            return Err("[tightfit-engine] zero or non-numeric Hessian".into());
        }

        // Try damping from 1 % to 50 % of the mean diagonal
        let mut r = vec![0.0f32; n_in * n_in];
        let mut ok = false;
        for &alpha in &[0.01f64, 0.02, 0.05, 0.10, 0.25, 0.50] {
            r.fill(0.0);
            let damp = alpha * diag_mean + 1e-12;
            let mut good = true;
            for i in (0..n_in).rev() {
                let sum = (h[i * n_in + i] as f64 + damp) - norm_sq16(&r[i * n_in + i + 1..(i + 1) * n_in]);
                if sum <= 1e-15 * diag_mean {
                    good = false;
                    break;
                }
                let diag = sum.sqrt();
                r[i * n_in + i] = diag as f32;
                let inv_diag = (1.0 / diag) as f32;
                let (head, tail) = r.split_at_mut(i * n_in);
                let row_i = &tail[i + 1..n_in];
                for j in 0..i {
                    let row_j = &mut head[j * n_in..];
                    let s = dot16(&row_j[i + 1..n_in], row_i);
                    let hji = 0.5 * (h[j * n_in + i] + h[i * n_in + j]);
                    row_j[i] = (hji - s) * inv_diag;
                }
            }
            if good {
                ok = true;
                break;
            }
        }
        if !ok {
            return Err("[tightfit-engine] Cholesky decomposition of the Hessian failed".into());
        }

        // Transpose R -> rt[j * n_in + k] = R[k, j] so that U * R = I is computed with a contiguous dot16
        let mut rt = vec![0.0f32; n_in * n_in];
        for k in 0..n_in {
            for j in k..n_in {
                rt[j * n_in + k] = r[k * n_in + j];
            }
        }
        drop(r);

        let mut u = vec![0.0f32; n_in * n_in];
        let mut inv_diag = vec![0.0f32; n_in];
        let mut imp = vec![0.0f32; n_in];
        for i in 0..n_in {
            let ui = &mut u[i * n_in..];
            let d = 1.0 / rt[i * n_in + i];
            ui[i] = d;
            inv_diag[i] = 1.0 / d;
            imp[i] = inv_diag[i] * inv_diag[i];
            for j in i + 1..n_in {
                let s = dot16(&ui[i..j], &rt[j * n_in + i..j * n_in + j]);
                ui[j] = -s / rt[j * n_in + j];
            }
        }
        Ok(Self { n_in, u, inv_diag, imp })
    }
}

/// Fit of continuous (step, negated minimum) for 32 weights with channel importance weights imp[0..32]
/// and a check of clipping at the range edges (AWQ style).
fn fit_weighted(x: &[f32], imp: &[f32], top: f32) -> (f32, f32) {
    let mut imp_mean = 0.0f32;
    for &v in imp {
        imp_mean += v;
    }
    imp_mean /= 32.0;
    let floor = imp_mean * 1e-6 + 1e-24;
    let mut w = [0.0f32; 32];
    let mut sw = 0.0f32;
    let mut sx = 0.0f32;
    for i in 0..32 {
        w[i] = imp[i].max(floor);
        sw += w[i];
        sx += w[i] * x[i];
    }
    let mu = sx / sw;
    let (lo0, hi0) = x.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
    let lo0 = lo0.min(0.0);
    if hi0 <= lo0 {
        return (0.0, -lo0);
    }

    let err_fn = |s: f32, m: f32| -> f32 {
        let is = if s > 0.0 { 1.0 / s } else { 0.0 };
        let mut e = 0.0f32;
        for i in 0..32 {
            let q = ((x[i] - m) * is).round().clamp(0.0, top);
            let d = s * q + m - x[i];
            e += w[i] * d * d;
        }
        e
    };

    let mut best_s = (hi0 - lo0) / top;
    let mut best_m = lo0;
    let mut best_e = err_fn(best_s, best_m);

    // Search over range compression (clip outliers on unimportant channels) + weighted least squares
    for &clip in &[1.0f32, 0.90] {
        let at0 = (mu + clip * (lo0 - mu)).min(0.0);
        let hi_c = mu + clip * (hi0 - mu);
        let span = hi_c - at0;
        if span <= 1e-20 {
            continue;
        }
        for k in 0..=6 {
            let is = (top - 0.6 + 0.2 * k as f32) / span;
            if is <= 0.0 {
                continue;
            }
            let (mut sl, mut sl2, mut sxl) = (0.0f32, 0.0f32, 0.0f32);
            for i in 0..32 {
                let l = ((x[i] - at0) * is).round().clamp(0.0, top);
                sl += w[i] * l;
                sl2 += w[i] * l * l;
                sxl += w[i] * l * x[i];
            }
            let det = sw * sl2 - sl * sl;
            if det <= 0.0 {
                continue;
            }
            let (mut a, mut b) = ((sw * sxl - sx * sl) / det, (sl2 * sx - sl * sxl) / det);
            if b > 0.0 {
                a = sxl / sl2.max(1e-30);
                b = 0.0;
            }
            if a <= 0.0 || !a.is_finite() || !b.is_finite() {
                continue;
            }
            let e = err_fn(a, b);
            if e < best_e {
                best_e = e;
                best_s = a;
                best_m = b;
            }
        }
    }
    (best_s, -best_m)
}

/// Fast estimate of (step, negated minimum) for superblock (d, dm) without a full search
fn fit_quick(x: &[f32], imp: &[f32], top: f32) -> (f32, f32) {
    let mut imp_mean = 0.0f32;
    for &v in imp {
        imp_mean += v;
    }
    let floor = (imp_mean / 32.0) * 1e-6 + 1e-24;
    let (mut sw, mut sx) = (0.0f32, 0.0f32);
    let (mut lo, mut hi) = (0.0f32, f32::MIN);
    for i in 0..32 {
        let w = imp[i].max(floor);
        sw += w;
        sx += w * x[i];
        lo = lo.min(x[i]);
        hi = hi.max(x[i]);
    }
    if hi <= lo {
        return (0.0, -lo);
    }
    let is = top / (hi - lo);
    let (mut sl, mut sl2, mut sxl) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..32 {
        let w = imp[i].max(floor);
        let l = ((x[i] - lo) * is).round().clamp(0.0, top);
        sl += w * l;
        sl2 += w * l * l;
        sxl += w * l * x[i];
    }
    let det = sw * sl2 - sl * sl;
    if det > 0.0 {
        let (mut a, mut b) = ((sw * sxl - sx * sl) / det, (sl2 * sx - sl * sxl) / det);
        if b > 0.0 {
            a = sxl / sl2.max(1e-30);
            b = 0.0;
        }
        if a > 0.0 && a.is_finite() && b.is_finite() {
            return (a, -b);
        }
    }
    ((hi - lo) / top, -lo)
}

/// Fit of the 6-bit (sc, m) for fixed (d, dm) of a 256 superblock, refined over +-1 neighbours.
fn best_sc_m(x: &[f32], imp: &[f32], d_f32: f32, dm_f32: f32, top: f32) -> (u8, u8) {
    let (s_cont, m_cont) = fit_weighted(x, imp, top);
    let sc0 = if d_f32 > 0.0 { (s_cont / d_f32).round().clamp(0.0, 63.0) as i32 } else { 0 };
    let m0 = if dm_f32 > 0.0 { (m_cont / dm_f32).round().clamp(0.0, 63.0) as i32 } else { 0 };

    let mut best = (sc0 as u8, m0 as u8);
    let mut best_e = f32::MAX;
    for dsc in -1..=1 {
        let sc = (sc0 + dsc).clamp(0, 63);
        let step = d_f32 * sc as f32;
        let istep = if step > 0.0 { 1.0 / step } else { 0.0 };
        for dm in -1..=1 {
            let m = (m0 + dm).clamp(0, 63);
            let mv = dm_f32 * m as f32;
            let mut e = 0.0f32;
            for i in 0..32 {
                let q = if step > 0.0 { ((x[i] + mv) * istep).round().clamp(0.0, top) } else { 0.0 };
                let diff = step * q - mv - x[i];
                e += imp[i] * diff * diff;
            }
            if e < best_e {
                best_e = e;
                best = (sc as u8, m as u8);
            }
        }
    }
    best
}

/// Quantizes the matrix W [rows x n_in] to Q4_K (GGUF format) using the Cholesky factor U.
/// Processes bands of rows in parallel on all CPU threads.
pub fn quant_q4k_gptq(w_src: &[f32], rows: usize, f: &GptqFactor) -> Vec<u8> {
    let n_in = f.n_in;
    assert_eq!(w_src.len(), rows * n_in);
    assert_eq!(n_in % 256, 0);

    let bb = GgmlType::Q4_K.block_bytes(); // 144
    let blocks = n_in / 256;
    let row_bytes = blocks * bb;
    let mut out = vec![0u8; rows * row_bytes];

    let threads = std::thread::available_parallelism().map_or(8, |n| n.get()).min(rows.max(1));
    let rows_per_thread = rows.div_ceil(threads).max(1);
    const STRIP: usize = 32;

    std::thread::scope(|sc| {
        for (w_chunk, o_chunk) in w_src.chunks(rows_per_thread * n_in).zip(out.chunks_mut(rows_per_thread * row_bytes)) {
            sc.spawn(move || {
                let n_rows = w_chunk.len() / n_in;
                let mut w_strip = vec![0.0f32; STRIP * n_in];
                let mut err_strip = vec![0.0f32; STRIP * 32];
                let mut d_strip = [(0.0f32, 0.0f32); STRIP];

                for r0 in (0..n_rows).step_by(STRIP) {
                    let rc = (n_rows - r0).min(STRIP);
                    w_strip[..rc * n_in].copy_from_slice(&w_chunk[r0 * n_in..(r0 + rc) * n_in]);

                    for b in 0..blocks {
                        let b_col = b * 256;
                        // 1) Pick the shared (d, dm) of the 256 superblock from the current updated weights
                        for r in 0..rc {
                            let w_blk = &w_strip[r * n_in + b_col..][..256];
                            let mut max_s = 0.0f32;
                            let mut max_m = 0.0f32;
                            for g in 0..8 {
                                let (sg, mg) = fit_quick(&w_blk[g * 32..][..32], &f.imp[b_col + g * 32..][..32], 15.0);
                                max_s = max_s.max(sg);
                                max_m = max_m.max(mg);
                            }
                            // A small 2 % margin for weight shifts caused by corrections inside the superblock
                            let d16 = if max_s > 0.0 { half(max_s * 1.02 / 63.0) } else { 0 };
                            let dm16 = if max_m > 0.0 { half(max_m * 1.02 / 63.0) } else { 0 };
                            d_strip[r] = (f16_to_f32(d16), f16_to_f32(dm16));

                            let ob = &mut o_chunk[(r0 + r) * row_bytes + b * bb..][..bb];
                            ob.fill(0);
                            ob[..2].copy_from_slice(&d16.to_le_bytes());
                            ob[2..4].copy_from_slice(&dm16.to_le_bytes());
                        }

                        // 2) Walk groups of 32 columns with quantization and the GPTQ update
                        for g in 0..8 {
                            let g_col = b_col + g * 32;
                            let imp_g = &f.imp[g_col..g_col + 32];

                            for r in 0..rc {
                                let (d_f32, dm_f32) = d_strip[r];
                                let w_row = &mut w_strip[r * n_in..];
                                let (sc_u8, m_u8) = best_sc_m(&w_row[g_col..g_col + 32], imp_g, d_f32, dm_f32, 15.0);

                                let ob = &mut o_chunk[(r0 + r) * row_bytes + b * bb..][..bb];
                                if g < 4 {
                                    ob[4 + g] |= sc_u8;
                                    ob[8 + g] |= m_u8;
                                } else {
                                    ob[4 + g - 4] |= (sc_u8 >> 4) << 6;
                                    ob[8 + g - 4] |= (m_u8 >> 4) << 6;
                                    ob[12 + g - 4] = (sc_u8 & 15) | ((m_u8 & 15) << 4);
                                }

                                let step = d_f32 * sc_u8 as f32;
                                let istep = if step > 0.0 { 1.0 / step } else { 0.0 };
                                let mv = dm_f32 * m_u8 as f32;
                                let err_row = &mut err_strip[r * 32..r * 32 + 32];

                                for c in 0..32 {
                                    let col = g_col + c;
                                    let w_val = w_row[col];
                                    let q = if step > 0.0 { ((w_val + mv) * istep).round().clamp(0.0, 15.0) as u8 } else { 0 };
                                    let q_val = step * q as f32 - mv;
                                    let err = (w_val - q_val) * f.inv_diag[col];
                                    err_row[c] = err;

                                    let u_row = &f.u[col * n_in..];
                                    for k in c + 1..32 {
                                        w_row[g_col + k] -= err * u_row[g_col + k];
                                    }
                                    ob[16 + (g >> 1) * 32 + c] |= (q & 15) << (4 * (g & 1));
                                }
                            }

                            // 3) Batched update of the remaining columns after group g
                            let rest = g_col + 32;
                            if rest < n_in {
                                for r in 0..rc {
                                    let w_row = &mut w_strip[r * n_in..];
                                    let err_row = &err_strip[r * 32..r * 32 + 32];
                                    for c in 0..32 {
                                        let e = err_row[c];
                                        if e == 0.0 {
                                            continue;
                                        }
                                        let u_row = &f.u[(g_col + c) * n_in..];
                                        for k in rest..n_in {
                                            w_row[k] -= e * u_row[k];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
    });

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{decode::decode, encode::encode};

    #[test]
    fn cholesky_factor_gives_exact_inverse_hessian() {
        let n = 16usize;
        let mut r = 1234567u32;
        let mut rnd = || {
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            r as f32 / u32::MAX as f32 - 0.5
        };
        // Generate X [64 x 16] with correlated channels of different scales
        let mut x = vec![0.0f32; 64 * n];
        for t in 0..64 {
            let base = rnd();
            for j in 0..n {
                let scale = if j % 4 == 0 { 8.0 } else { 0.5 };
                x[t * n + j] = scale * (0.7 * base + 0.3 * rnd());
            }
        }
        let mut h = vec![0.0f32; n * n];
        for t in 0..64 {
            for i in 0..n {
                for j in 0..n {
                    h[i * n + j] += x[t * n + i] * x[t * n + j] / 64.0;
                }
            }
        }
        let f = GptqFactor::from_hessian(n, &h).unwrap();
        // Check U^T U = H_damped^{-1}
        let diag_mean: f32 = (0..n).map(|i| h[i * n + i]).sum::<f32>() / n as f32;
        let damp = 0.01 * diag_mean + 1e-12;
        let mut h_damp = h.clone();
        for i in 0..n {
            h_damp[i * n + i] += damp;
        }
        let mut prod_max_err = 0.0f32;
        for i in 0..n {
            for j in 0..n {
                // (U^T U)[k, j] = sum_{r <= min(k, j)} U[r, k] * U[r, j]
                let mut sum_id = 0.0f32;
                for k in 0..n {
                    let mut hinv_kj = 0.0f32;
                    for r_idx in 0..=k.min(j) {
                        hinv_kj += f.u[r_idx * n + k] * f.u[r_idx * n + j];
                    }
                    sum_id += h_damp[i * n + k] * hinv_kj;
                }
                let target = if i == j { 1.0 } else { 0.0 };
                prod_max_err = prod_max_err.max((sum_id - target).abs());
            }
        }
        assert!(prod_max_err < 1e-3, "max_err = {prod_max_err}");
    }

    #[test]
    fn gptq_beats_naive_q4k_on_output_error() {
        let (rows, n_in, t_cnt) = (32usize, 256usize, 512usize);
        let mut r = 7654321u32;
        let mut rnd = || {
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            r as f32 / u32::MAX as f32 - 0.5
        };
        // Inputs with strong outliers on some channels and correlations
        let mut x = vec![0.0f32; t_cnt * n_in];
        for t in 0..t_cnt {
            let common = rnd();
            for j in 0..n_in {
                let s = if j % 32 == 3 {
                    15.0
                } else if j % 8 == 0 {
                    3.0
                } else {
                    0.4
                };
                x[t * n_in + j] = s * (0.6 * common + 0.4 * rnd());
            }
        }
        let mut h = vec![0.0f32; n_in * n_in];
        for t in 0..t_cnt {
            for i in 0..n_in {
                let xi = x[t * n_in + i] / t_cnt as f32;
                for j in 0..n_in {
                    h[i * n_in + j] += xi * x[t * n_in + j];
                }
            }
        }
        let w: Vec<f32> = (0..rows * n_in).map(|i| rnd() * 0.1 + if i % 32 == 7 { 0.6 } else { 0.0 }).collect();

        let naive_bytes = encode(GgmlType::Q4_K, &w);
        let f = GptqFactor::from_hessian(n_in, &h).unwrap();
        let gptq_bytes = quant_q4k_gptq(&w, rows, &f);

        let mut w_naive = vec![0.0f32; w.len()];
        let mut w_gptq = vec![0.0f32; w.len()];
        decode(GgmlType::Q4_K, &naive_bytes, &mut w_naive);
        decode(GgmlType::Q4_K, &gptq_bytes, &mut w_gptq);

        let out_mse = |wq: &[f32]| -> f64 {
            let mut err = 0.0f64;
            for r_idx in 0..rows {
                for t in 0..t_cnt {
                    let mut d = 0.0f64;
                    for j in 0..n_in {
                        d += (wq[r_idx * n_in + j] - w[r_idx * n_in + j]) as f64 * x[t * n_in + j] as f64;
                    }
                    err += d * d;
                }
            }
            err / (rows * t_cnt) as f64
        };

        let e_naive = out_mse(&w_naive);
        let e_gptq = out_mse(&w_gptq);
        println!("output MSE: naive={e_naive:.6}, gptq={e_gptq:.6}");
        assert!(e_gptq < e_naive * 0.5, "expected at least half the error: {e_gptq} vs {e_naive}");
    }

    #[test]
    fn speed_of_cholesky_2048_and_quantization() {
        let n = 2048usize;
        let mut h = vec![0.0f32; n * n];
        for i in 0..n {
            h[i * n + i] = 10.0;
            if i + 1 < n {
                h[i * n + i + 1] = 1.0;
                h[(i + 1) * n + i] = 1.0;
            }
        }
        let t0 = std::time::Instant::now();
        let f = GptqFactor::from_hessian(n, &h).unwrap();
        let t_chol = t0.elapsed().as_secs_f64();
        let w = vec![0.05f32; 512 * n];
        let t1 = std::time::Instant::now();
        let _q = quant_q4k_gptq(&w, 512, &f);
        let t_q = t1.elapsed().as_secs_f64();
        println!("2048x2048 chol={t_chol:.3}s, 512x2048 quant={t_q:.3}s");
    }
}
