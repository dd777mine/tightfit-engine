//! Layout for a 64-thread wave: a thread handles a row, so the words of 64 rows lie next to each other.
//! A group of 64 rows: [f16 scales: block][row], then [u32 words: block][word][row].
//! The size does not change. For Q4_K, Q5_K and IQ4_XS the scale stays in the zeroth word of the block.
//! Q4_K, Q5_K, Q6_K: in GGUF the bits of one weight lie in different places of a block, so a kernel would read every word 2-4 times.
//! Here 32 neighbouring weights are gathered together: 4 words of low nibbles followed by their own high bits (`regroup`).
use crate::types::GgmlType;

pub const WAVE: usize = 64;

/// Where in the block the separate f16 scale lies
fn scale_at(ty: GgmlType) -> Option<usize> {
    match ty {
        GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::IQ4_XS | GgmlType::IQ1_M | GgmlType::F16 | GgmlType::BF16 => None,
        GgmlType::Q6_K => Some(208),
        _ => Some(0),
    }
}

/// Words of a block (without the separate scale): each group of 32 weights gets its own words. A byte of word `k` of a group holds weights 4k..4k + 3
fn regroup(ty: GgmlType, w: &mut [u32]) {
    let o = w.to_vec();
    let (lo, hi, bits) = match ty {
        GgmlType::Q4_K => (4, 0, 0),
        GgmlType::Q5_K => (12, 4, 1),
        GgmlType::Q6_K => (0, 32, 2),
        _ => return,
    };
    w[lo..lo + 32].fill(0);
    w[hi..hi + 8 * bits].fill(0);
    for g in 0..8 {
        for k in 0..8 {
            let (l, h) = if bits == 2 {
                (o[(g >> 2) * 16 + (g & 1) * 8 + k] >> (4 * (g >> 1 & 1)), o[32 + (g >> 2) * 8 + k] >> (2 * (g & 3)) & 0x0303_0303)
            } else {
                (o[lo + (g >> 1) * 8 + k] >> (4 * (g & 1)), if bits == 1 { o[4 + k] >> g & 0x0101_0101 } else { 0 })
            };
            w[lo + g * 4 + k / 2] |= (l & 0x0f0f_0f0f) << (4 * (k & 1));
            if let Some(per) = 8usize.checked_div(bits) {
                w[hi + g * bits + k / per] |= h << (bits * (k % per));
            }
        }
    }
}

/// `src` and `dst` are a whole number of groups of 64 rows, `row` is bytes per row
pub fn pack(ty: GgmlType, row: usize, src: &[u8], dst: &mut [u8]) {
    let (bl, bb) = if ty.block_len() == 1 && ty.block_bytes() == 2 { (32, 64) } else { (ty.block_len(), ty.block_bytes()) };
    assert!(bl > 1 && row.is_multiple_of(bb) && src.len() == dst.len() && src.len().is_multiple_of(row * WAVE));
    let (blocks, sc) = (row / bb, scale_at(ty));
    let skip = if sc == Some(0) { 2 } else { 0 };
    let words = (bb - if sc.is_some() { 2 } else { 0 }) / 4;
    let head = if sc.is_some() { blocks * WAVE * 2 } else { 0 };
    let mut buf = [0u32; 64];
    for (s, d) in src.chunks_exact(row * WAVE).zip(dst.chunks_exact_mut(row * WAVE)) {
        for r in 0..WAVE {
            for b in 0..blocks {
                let blk = &s[r * row + b * bb..][..bb];
                if let Some(o) = sc {
                    d[(b * WAVE + r) * 2..][..2].copy_from_slice(&blk[o..o + 2]);
                }
                let w = &mut buf[..words];
                for (w, c) in w.iter_mut().zip(blk[skip..].chunks_exact(4)) {
                    *w = u32::from_le_bytes(c.try_into().unwrap());
                }
                regroup(ty, w);
                for (k, w) in w.iter().enumerate() {
                    d[head + ((b * words + k) * WAVE + r) * 4..][..4].copy_from_slice(&w.to_le_bytes());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_permutes_bytes_without_loss() {
        for &ty in GgmlType::ALL.iter().filter(|t| t.block_len() > 1 && !matches!(t, GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K)) {
            let row = ty.block_bytes() * 3;
            // pair index of a byte: each must occur exactly once
            let src: Vec<u8> = (0..row * WAVE / 2).flat_map(|i| (i as u16).to_le_bytes()).collect();
            let mut dst = vec![0u8; src.len()];
            pack(ty, row, &src, &mut dst);
            let mut ids: Vec<u16> = dst.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            ids.sort_unstable();
            assert!(ids.iter().enumerate().all(|(i, &v)| i == v as usize), "{ty:?}");
        }
    }

    #[test]
    fn regrouping_loses_no_bits() {
        // Every single bit must land in exactly one place, and places do not repeat
        for (ty, n) in [(GgmlType::Q4_K, 36), (GgmlType::Q5_K, 44), (GgmlType::Q6_K, 52)] {
            let mut seen = vec![0u32; n];
            for i in 0..n * 32 {
                let mut w = vec![0u32; n];
                w[i / 32] = 1 << (i % 32);
                regroup(ty, &mut w);
                assert_eq!(w.iter().map(|x| x.count_ones()).sum::<u32>(), 1, "{ty:?} bit {i}");
                seen.iter_mut().zip(&w).for_each(|(s, w)| *s |= w);
            }
            assert!(seen.iter().all(|&s| s == !0), "{ty:?}");
        }
    }
}
