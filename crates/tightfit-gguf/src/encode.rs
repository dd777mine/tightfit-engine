//! Quantization to Q4_K and Q5_K: a block of 256 weights holds 8 groups of 32, each with its own step and minimum (6 bits each).
//! The step is found by search plus weighted least squares, as in ggml (make_qkx2_quants), but not bit-identical to it.
use crate::{decode::f16_to_f32, GgmlType};

/// f32 -> f16, rounding to nearest even
pub fn half(x: f32) -> u16 {
    let (b, s) = (x.to_bits(), ((x.to_bits() >> 16) & 0x8000) as u16);
    let e = ((b >> 23) & 255) as i32 - 112;
    let m = b & 0x7fffff;
    if e >= 31 {
        return s | 0x7c00;
    }
    let (v, sh) = if e <= 0 { (if e < -10 { return s } else { m | 0x800000 }, (14 - e) as u32) } else { (m | (e as u32) << 23, 13) };
    let r = v >> sh;
    let rest = v & ((1 << sh) - 1);
    s | (r + (rest > 1 << (sh - 1) || (rest == 1 << (sh - 1) && r & 1 == 1)) as u32) as u16
}

/// Step and negated minimum for 32 weights: x ~ step * q - minus, q from 0 to `top`
fn fit(x: &[f32], top: f32, from: f32, steps: usize) -> (f32, f32) {
    let av = (x.iter().map(|v| v * v).sum::<f32>() / 32.0).sqrt();
    let w: [f32; 32] = std::array::from_fn(|i| av + x[i].abs());
    let (mut lo, hi) = x.iter().fold((0f32, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
    if hi <= lo {
        return (0.0, -lo);
    }
    let err = |s: f32, m: f32, is: f32, at: f32| {
        (0..32)
            .map(|i| {
                let d = s * ((x[i] - at) * is).round().clamp(0.0, top) + m - x[i];
                w[i] * d * d
            })
            .sum::<f32>()
    };
    let (mut s, at0) = ((hi - lo) / top, lo);
    let mut best = err(s, lo, 1.0 / s, lo);
    let (sw, sx) = (w.iter().sum::<f32>(), (0..32).map(|i| w[i] * x[i]).sum::<f32>());
    for k in 0..=steps {
        let is = (from + 0.1 * k as f32 + top) / (hi - at0);
        let (mut sl, mut sl2, mut sxl) = (0f32, 0f32, 0f32);
        for i in 0..32 {
            let l = ((x[i] - at0) * is).round().clamp(0.0, top);
            sl += w[i] * l;
            sl2 += w[i] * l * l;
            sxl += w[i] * l * x[i];
        }
        let d = sw * sl2 - sl * sl;
        if d <= 0.0 {
            continue;
        }
        let (mut a, mut b) = ((sw * sxl - sx * sl) / d, (sl2 * sx - sl * sxl) / d);
        if b > 0.0 {
            (a, b) = (sxl / sl2, 0.0);
        }
        let e = err(a, b, is, at0);
        if e < best {
            (best, s, lo) = (e, a, b);
        }
    }
    (s, -lo)
}

fn block(ty: GgmlType, x: &[f32], o: &mut [u8]) {
    let five = ty == GgmlType::Q5_K;
    let (top, from, steps) = if five { (31f32, -0.5, 15) } else { (15f32, -1.0, 20) };
    let f: Vec<(f32, f32)> = x.chunks_exact(32).map(|x| fit(x, top, from, steps)).collect();
    let part = |m: f32| if m > 0.0 { (half(m / 63.0), 63.0 / m) } else { (0, 0.0) };
    let ((d, id), (dm, im)) = (part(f.iter().fold(0f32, |a, b| a.max(b.0))), part(f.iter().fold(0f32, |a, b| a.max(b.1))));
    o.fill(0);
    o[..2].copy_from_slice(&d.to_le_bytes());
    o[2..4].copy_from_slice(&dm.to_le_bytes());
    for (g, &(s, m)) in f.iter().enumerate() {
        let q = |v: f32| v.round().clamp(0.0, 63.0) as u8;
        let (s, m) = (q(s * id), q(m * im));
        if g < 4 {
            o[4 + g] |= s;
            o[8 + g] |= m;
        } else {
            o[4 + g - 4] |= s >> 4 << 6;
            o[8 + g - 4] |= m >> 4 << 6;
            o[12 + g - 4] = (s & 15) | (m & 15) << 4;
        }
        let (s, m) = (f16_to_f32(d) * s as f32, f16_to_f32(dm) * m as f32);
        for i in 0..32 {
            let l = if s > 0.0 { ((x[g * 32 + i] + m) / s).round().clamp(0.0, top) as u8 } else { 0 };
            o[if five { 48 } else { 16 } + (g >> 1) * 32 + i] |= (l & 15) << (4 * (g & 1));
            if five {
                o[16 + i] |= (l >> 4) << g;
            }
        }
    }
}

/// `x` is a whole number of blocks of 256. Uses all CPU threads
pub fn encode(ty: GgmlType, x: &[f32]) -> Vec<u8> {
    assert!(matches!(ty, GgmlType::Q4_K | GgmlType::Q5_K) && x.len().is_multiple_of(256));
    let bb = ty.block_bytes();
    let mut o = vec![0u8; x.len() / 256 * bb];
    let part = (x.len() / 256).div_ceil(std::thread::available_parallelism().map_or(8, |n| n.get())).max(1);
    std::thread::scope(|s| {
        for (x, o) in x.chunks(part * 256).zip(o.chunks_mut(part * bb)) {
            s.spawn(move || x.chunks_exact(256).zip(o.chunks_exact_mut(bb)).for_each(|(x, o)| block(ty, x, o)));
        }
    });
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantization_error_is_within_bounds() {
        // Normal distribution from sums; relative error: step / sqrt(12) over a range of about 4.5 sigma
        let mut r = 1u32;
        let mut rnd = || {
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            r as f32 / u32::MAX as f32 - 0.5
        };
        let x: Vec<f32> = (0..256 * 64).map(|_| (0..12).map(|_| rnd()).sum::<f32>() * 0.02).collect();
        for (ty, lim) in [(GgmlType::Q4_K, 0.085), (GgmlType::Q5_K, 0.042)] {
            let mut y = vec![0f32; x.len()];
            crate::decode::decode(ty, &encode(ty, &x), &mut y);
            let e = (x.iter().zip(&y).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / x.iter().map(|a| a * a).sum::<f32>()).sqrt();
            println!("{ty:?}: {e:.4}");
            assert!(e < lim, "{ty:?}: {e}");
        }
    }
}
