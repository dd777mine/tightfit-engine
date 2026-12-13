//! GPU unpacking against tightfit-gguf bit for bit: random blocks of all types, then all model weights
//! loaded into the dual-channel zone. Also measures the read bandwidth over the buffer.
//! usage: verify-gpu-codec <file.gguf> [random]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use tightfit_gguf::{decode::decode, GgmlType, Gguf};
use tightfit_hip::{decode as gpu_decode, device_name, weights::Weights, Buf, Pinned, Res};

const CHUNK: usize = 32 << 20; // weights per step

fn floats(b: &[u8]) -> impl Iterator<Item = u32> + '_ {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()))
}
fn nan(b: u32) -> bool {
    b & 0x7fff_ffff > 0x7f80_0000
}

/// Mismatched weights. NaN occurs only in random blocks
fn diff(ty: GgmlType, raw: &[u8], got: &[u8]) -> usize {
    let blocks = (raw.len() / ty.block_bytes()).div_ceil(8);
    let bad = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for (r, g) in raw.chunks(blocks * ty.block_bytes()).zip(got.chunks(blocks * ty.block_len() * 4)) {
            let bad = &bad;
            s.spawn(move || {
                let mut w = vec![0f32; g.len() / 4];
                decode(ty, r, &mut w);
                let n = w.iter().zip(floats(g)).filter(|(a, b)| a.to_bits() != *b && !(a.is_nan() && nan(*b))).count();
                bad.fetch_add(n, Ordering::Relaxed);
            });
        }
    });
    bad.into_inner()
}

fn main() -> Res<()> {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() > 1, "usage: verify-gpu-codec <gguf> [random]");
    println!("[tightfit-engine] GPU: {}", device_name()?);
    let dst = Buf::new(CHUNK * 4)?;
    let mut host = Pinned::new(CHUNK * 4)?;
    let mut failed = false;
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    for &ty in GgmlType::ALL.iter().filter(|t| t.block_len() > 1) {
        let n = 1 << 22;
        let raw: Vec<u8> = (0..ty.size_of(n).unwrap())
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 32) as u8
            })
            .collect();
        let src = Buf::new(raw.len())?;
        src.write(0, &raw)?;
        gpu_decode(ty, &src, 0, &dst, n)?;
        let h = &mut host.bytes()[..n * 4];
        dst.read(0, h)?;
        let bad = diff(ty, &raw, h);
        println!("  random blocks {ty:?}: weights {n}, mismatches {bad}");
        failed |= bad > 0;
    }
    if a.get(2).is_none_or(|s| s != "random") {
        let g = Gguf::open(&a[1]).map_err(|e| e.to_string())?;
        let t0 = Instant::now();
        let w = Weights::load(&g, false, 0)?;
        println!(
            "[tightfit-engine] weights {:.3} GB loaded in {:.1} s; the plug found {:.2} GB fast, held {:.2} GB slow",
            w.buf.len() as f64 / 1e9,
            t0.elapsed().as_secs_f64(),
            w.placement.fast_gb,
            w.placement.slow_gb
        );
        let step = 512 << 20;
        for _ in 0..8 {
            w.buf.read_gbs(0, w.buf.len())?; // warm up clocks
        }
        let bw: Vec<f64> = (0..w.buf.len() / step).map(|i| w.buf.read_gbs(i * step, step)).collect::<Res<_>>()?;
        println!("  bandwidth by 512 MB blocks: {}", bw.iter().map(|v| format!("{v:.1}")).collect::<Vec<_>>().join(" "));
        let mut all: Vec<f64> = (0..5).map(|_| w.buf.read_gbs(0, w.buf.len())).collect::<Res<_>>()?;
        all.sort_by(f64::total_cmp);
        println!("  whole buffer: median {:.2} GB/s ({:.2}..{:.2})", all[2], all[0], all[4]);
        let (mut total, mut bad, t0) = (0usize, 0usize, Instant::now());
        for t in g.tensors.iter().filter(|t| t.ty.block_len() > 1) {
            let off = w.offset(&t.name).expect("tensor is loaded");
            let chunk = CHUNK / t.ty.block_len() * t.ty.block_len();
            let mut at = 0;
            while at < t.len() {
                let n = (t.len() - at).min(chunk);
                let bo = t.ty.size_of(at).unwrap();
                gpu_decode(t.ty, &w.buf, off + bo, &dst, n)?;
                let h = &mut host.bytes()[..n * 4];
                dst.read(0, h)?;
                let mut raw = vec![0u8; t.ty.size_of(n).unwrap()];
                g.read(t, bo, &mut raw).map_err(|e| e.to_string())?;
                let b = diff(t.ty, &raw, h);
                if b > 0 && bad == 0 {
                    println!("  first mismatch: {} {:?}, {b} weights", t.name, t.ty);
                }
                (bad, total, at) = (bad + b, total + n, at + n);
            }
        }
        g.forget_cache();
        println!("[tightfit-engine] checked {:.2} billion weights in {:.0} s, mismatches {bad}", total as f64 / 1e9, t0.elapsed().as_secs_f64());
        failed |= bad > 0;
    }
    if failed {
        Err("[tightfit-engine] GPU unpacking does not match".into())
    } else {
        Ok(())
    }
}
