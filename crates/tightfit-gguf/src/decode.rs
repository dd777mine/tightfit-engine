//! Reference decoders of quantized blocks to f32. The order of operations follows ggml (dequantize_row_*, MIT),
//! so the result matches bit for bit. Accuracy matters here, not speed.
use crate::tables::*;
use crate::types::GgmlType;

#[inline]
fn u16le(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}
#[inline]
fn u32le(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

/// FP16 -> FP32, exact for every value including denormals
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let (e, m) = ((h as u32 >> 10) & 31, (h as u32) & 1023);
    let mag = match (e, m) {
        (0, _) => return f32::from_bits(sign | (m as f32 * f32::from_bits(0x3380_0000)).to_bits()), // m * 2^-24
        (31, _) => 0x7f80_0000 | (m << 13),
        _ => ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(sign | mag)
}

pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

#[inline]
fn sgn(signs: u8, j: usize) -> f32 {
    if signs >> j & 1 != 0 {
        -1.0
    } else {
        1.0
    }
}
#[inline]
fn put8(y: &mut [f32], scale: f32, grid: [u8; 8], signs: u8) {
    for j in 0..8 {
        y[j] = scale * grid[j] as f32 * sgn(signs, j);
    }
}
#[inline]
fn grid3(table: &[u32], a: usize, b: usize) -> [u8; 8] {
    let (a, b) = (table[a].to_le_bytes(), table[b].to_le_bytes());
    [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
}

/// Scale and minimum of group j in the 6-bit packing of Q4_K/Q5_K
#[inline]
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 15) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

fn q2_0(b: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(u16le(b, 0));
    for j in 0..64 {
        let q = (b[2 + j / 4] >> (j % 4 * 2)) & 3;
        y[j] = (q as i32 - 1) as f32 * d;
    }
}

fn q8_0(b: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(u16le(b, 0));
    for j in 0..32 {
        y[j] = b[2 + j] as i8 as f32 * d;
    }
}

/// Q4_K (`high` = None) and Q5_K (`high` is the offset of the high-bit array)
fn q45_k(b: &[u8], y: &mut [f32], high: Option<usize>, lo: usize) {
    let (d, min) = (f16_to_f32(u16le(b, 0)), f16_to_f32(u16le(b, 2)));
    let scales = &b[4..16];
    for g in 0..8 {
        let (sc, m) = scale_min_k4(g, scales);
        let (d1, m1) = (d * sc as f32, min * m as f32);
        for l in 0..32 {
            let nib = (b[lo + g / 2 * 32 + l] >> (g % 2 * 4)) & 15;
            let hi = high.map_or(0, |h| (b[h + l] >> g & 1) << 4);
            y[g * 32 + l] = d1 * (nib + hi) as f32 - m1;
        }
    }
}

fn q6_k(b: &[u8], y: &mut [f32]) {
    let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]);
    let d = f16_to_f32(u16le(b, 208));
    for n in 0..2 {
        for g in 0..4 {
            for l in 0..32 {
                let lo = (ql[n * 64 + g % 2 * 32 + l] >> (g / 2 * 4)) & 15;
                let q = (lo | ((qh[n * 32 + l] >> (g * 2)) & 3) << 4) as i32 - 32;
                y[n * 128 + g * 32 + l] = d * sc[n * 8 + g * 2 + l / 16] as i8 as f32 * q as f32;
            }
        }
    }
}

fn iq2_xxs(b: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(u16le(b, 0));
    for g in 0..8 {
        let s = u32le(b, 2 + g * 8 + 4);
        let db = d * (0.5 + (s >> 28) as f32) * 0.25;
        for l in 0..4 {
            let grid = IQ2XXS_GRID[b[2 + g * 8 + l] as usize].to_le_bytes();
            put8(&mut y[g * 32 + l * 8..], db, grid, KSIGNS_IQ2XS[(s >> (7 * l) & 127) as usize]);
        }
    }
}

fn iq2_xs(b: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(u16le(b, 0));
    for g in 0..8 {
        let sc = b[66 + g];
        for l in 0..4 {
            let db = d * (0.5 + (sc >> (l / 2 * 4) & 15) as f32) * 0.25;
            let q = u16le(b, 2 + (g * 4 + l) * 2) as usize;
            put8(&mut y[g * 32 + l * 8..], db, IQ2XS_GRID[q & 511].to_le_bytes(), KSIGNS_IQ2XS[q >> 9]);
        }
    }
}

fn iq2_s(b: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(u16le(b, 0));
    for g in 0..8 {
        let (sc, qh) = (b[74 + g], b[66 + g] as usize);
        for l in 0..4 {
            let db = d * (0.5 + (sc >> (l / 2 * 4) & 15) as f32) * 0.25;
            let i = b[2 + g * 4 + l] as usize | (qh << (8 - 2 * l) & 0x300);
            put8(&mut y[g * 32 + l * 8..], db, IQ2S_GRID[i].to_le_bytes(), b[34 + g * 4 + l]);
        }
    }
}

fn iq3_xxs(b: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(u16le(b, 0));
    for g in 0..8 {
        let s = u32le(b, 66 + g * 4);
        let db = d * (0.5 + (s >> 28) as f32) * 0.5;
        for l in 0..4 {
            let q = &b[2 + g * 8 + l * 2..];
            put8(&mut y[g * 32 + l * 8..], db, grid3(&IQ3XXS_GRID, q[0] as usize, q[1] as usize), KSIGNS_IQ2XS[(s >> (7 * l) & 127) as usize]);
        }
    }
}

fn iq3_s(b: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(u16le(b, 0));
    for g in 0..8 {
        let qh = b[66 + g] as usize;
        let sc = b[106 + g / 2] >> (g % 2 * 4) & 15;
        let db = d * (1 + 2 * sc as i32) as f32;
        for l in 0..4 {
            let q = &b[2 + g * 8 + l * 2..];
            let i1 = q[0] as usize | (qh << (8 - 2 * l) & 256);
            let i2 = q[1] as usize | (qh << (7 - 2 * l) & 256);
            put8(&mut y[g * 32 + l * 8..], db, grid3(&IQ3S_GRID, i1, i2), b[74 + g * 4 + l]);
        }
    }
}

fn iq1_s(b: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(u16le(b, 0));
    for g in 0..8 {
        let qh = u16le(b, 34 + g * 2) as usize;
        let dl = d * (2 * (qh >> 12 & 7) + 1) as f32;
        let delta = if qh & 0x8000 != 0 { -0.125f32 } else { 0.125 };
        for l in 0..4 {
            let grid = IQ1S_GRID[b[2 + g * 4 + l] as usize | (qh >> (3 * l) & 7) << 8].to_le_bytes();
            for j in 0..8 {
                y[g * 32 + l * 8 + j] = dl * (grid[j] as i8 as f32 + delta);
            }
        }
    }
}

fn iq1_m(b: &[u8], y: &mut [f32]) {
    let sc = [u16le(b, 48), u16le(b, 50), u16le(b, 52), u16le(b, 54)];
    let d = f16_to_f32((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    for ib in 0..8 {
        let s = sc[ib / 2] >> (6 * (ib % 2));
        let dl1 = d * (2 * (s & 7) + 1) as f32;
        let dl2 = d * (2 * ((s >> 3) & 7) + 1) as f32;
        for l in 0..4 {
            let qh = b[32 + ib * 2 + l / 2] as usize;
            let idx = b[ib * 4 + l] as usize | ((qh << (8 - 4 * (l & 1))) & 0x700);
            let delta = if qh & (0x08 << (4 * (l & 1))) != 0 { -0.125f32 } else { 0.125 };
            let dl = if l < 2 { dl1 } else { dl2 };
            let grid = IQ1S_GRID[idx].to_le_bytes();
            for j in 0..8 {
                y[ib * 32 + l * 8 + j] = dl * (grid[j] as i8 as f32 + delta);
            }
        }
    }
}

fn iq4_nl(b: &[u8], y: &mut [f32]) {
    let d = f16_to_f32(u16le(b, 0));
    for j in 0..16 {
        y[j] = d * KVALUES_IQ4NL[(b[2 + j] & 15) as usize] as f32;
        y[j + 16] = d * KVALUES_IQ4NL[(b[2 + j] >> 4) as usize] as f32;
    }
}

fn iq4_xs(b: &[u8], y: &mut [f32]) {
    let (d, sh) = (f16_to_f32(u16le(b, 0)), u16le(b, 2) as i32);
    for g in 0..8 {
        let ls = (b[4 + g / 2] as i32 >> (4 * (g % 2)) & 15) | (sh >> (2 * g) & 3) << 4;
        let dl = d * (ls - 32) as f32;
        for j in 0..16 {
            let q = b[8 + g * 16 + j];
            y[g * 32 + j] = dl * KVALUES_IQ4NL[(q & 15) as usize] as f32;
            y[g * 32 + j + 16] = dl * KVALUES_IQ4NL[(q >> 4) as usize] as f32;
        }
    }
}

/// Decodes a whole number of blocks. Panics if the sizes of `src` and `dst` disagree.
pub fn decode(ty: GgmlType, src: &[u8], dst: &mut [f32]) {
    assert_eq!(ty.size_of(dst.len()), Some(src.len()), "[tightfit-engine] decode {ty:?}: sizes disagree");
    let blocks = src.chunks_exact(ty.block_bytes()).zip(dst.chunks_exact_mut(ty.block_len()));
    let f: fn(&[u8], &mut [f32]) = match ty {
        GgmlType::F32 => |b, y| y[0] = f32::from_bits(u32le(b, 0)),
        GgmlType::F16 => |b, y| y[0] = f16_to_f32(u16::from_le_bytes([b[0], b[1]])),
        GgmlType::BF16 => |b, y| y[0] = bf16_to_f32(u16le(b, 0)),
        GgmlType::Q2_0 => q2_0,
        GgmlType::Q8_0 => q8_0,
        GgmlType::Q4_K => |b, y| q45_k(b, y, None, 16),
        GgmlType::Q5_K => |b, y| q45_k(b, y, Some(16), 48),
        GgmlType::Q6_K => q6_k,
        GgmlType::IQ1_S => iq1_s,
        GgmlType::IQ1_M => iq1_m,
        GgmlType::IQ2_XXS => iq2_xxs,
        GgmlType::IQ2_XS => iq2_xs,
        GgmlType::IQ2_S => iq2_s,
        GgmlType::IQ3_XXS => iq3_xxs,
        GgmlType::IQ3_S => iq3_s,
        GgmlType::IQ4_NL => iq4_nl,
        GgmlType::IQ4_XS => iq4_xs,
    };
    for (b, y) in blocks {
        f(b, y);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_extreme_values() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x8001), -(2f32.powi(-24)));
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000);
        assert!(f16_to_f32(0x7c00).is_infinite() && f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn q2_0_codes() {
        let mut b = [0u8; 18];
        b[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        b[2] = 0b11_10_01_00;
        let mut y = [0f32; 64];
        decode(GgmlType::Q2_0, &b, &mut y);
        assert_eq!(&y[..5], &[-1.0, 0.0, 1.0, 2.0, -1.0]);
    }

    #[test]
    fn iq1_m_basic_block() {
        // scale = 0x3c00 (1.0) is encoded by the high nibbles of sc[0..3]; dl1 for ib=0 is set by the low 3 bits of sc[0].
        let mut b = [0u8; 56];
        b[48..56].copy_from_slice(&[0x01, 0x00, 0x00, 0x00, 0x00, 0xc0, 0x00, 0x30]);
        // sc[0]=0x0001 (sub=1 -> dl1 = 1.0*(2*1+1) = 3.0, nibble 0x0),
        // sc[1]=0x0000 (0x00), sc[2]=0xc000 (0xc00), sc[3]=0x3000 (0x3000) -> f16=0x3c00=1.0
        b[32] = 0x08; // qh[0]: sign of delta=-0.125 for l=0, +0.125 for l=1
        let mut y = [0f32; 256];
        decode(GgmlType::IQ1_M, &b, &mut y);
        let g0 = IQ1S_GRID[0].to_le_bytes();
        assert_eq!(y[0], 3.0 * (g0[0] as i8 as f32 - 0.125));
        assert_eq!(y[8], 3.0 * (g0[0] as i8 as f32 + 0.125));
        assert_eq!(y[16], 1.0 * (g0[0] as i8 as f32 + 0.125));
    }
}
