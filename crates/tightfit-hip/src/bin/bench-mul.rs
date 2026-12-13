//! Multiplication with on-the-fly unpacking: check against the CPU and speed on real weights in the dual-channel zone.
//! The largest tensor of each type is taken. usage: bench-mul <file.gguf>
use tightfit_gguf::{decode::decode, GgmlType, Gguf};
use tightfit_hip::{mul, weights::Weights, with_sums, Buf, Mat, Res};

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn main() -> Res<()> {
    let path = std::env::args().nth(1).expect("usage: bench-mul <gguf>");
    let g = Gguf::open(&path).map_err(|e| e.to_string())?;
    let w = Weights::load(&g, true, 0)?;
    println!("[tightfit-engine] weights loaded, fast pages {:.2} GB", w.placement.fast_gb);
    for _ in 0..8 {
        w.buf.read_gbs(0, w.buf.len())?;
    }
    println!("pure read: {:.1} GB/s", w.buf.read_gbs(0, w.buf.len())?);
    // Zone map: 64 MB blocks, print those slower than 30 GB/s
    let step = 64 << 20;
    let map: Vec<f64> = (0..w.buf.len() / step).map(|i| (0..5).map(|_| w.buf.read_gbs(i * step, step)).try_fold(0f64, |a, v| v.map(|v| a.max(v)))).collect::<Res<_>>()?;
    let slow: Vec<String> = map.iter().enumerate().filter(|x| *x.1 < 30.0).map(|(i, v)| format!("{i}:{v:.0}")).collect();
    println!("slow blocks {} of {}: {}", slow.len(), map.len(), slow.join(" "));
    println!("{:8} {:>7} {:>2} {:>7} {:>9} {:>9} {:>9} {:>10}", "type", "MB", "W", "read", "GB/s", "GMAC/s", "spread %", "error");
    for &ty in GgmlType::ALL.iter().filter(|t| t.block_len() > 1) {
        let Some(t) = g.tensors.iter().filter(|t| t.ty == ty && w.offset(&t.name).is_some()).max_by_key(|t| t.bytes) else { continue };
        let (n_in, rows) = (t.dims[0], t.len() / t.dims[0]);
        let m = Mat { ty, buf: &w.buf, off: w.offset(&t.name).unwrap(), n_in, rows };
        println!("{} from {:.0} MB", t.name, m.off as f64 / 1048576.0);
        // Pure read of the same tensor: shows which zone it lies in
        let mut rd: Vec<f64> = (0..9).map(|_| w.buf.read_gbs(m.off, t.bytes)).collect::<Res<_>>()?;
        rd.sort_by(f64::total_cmp);
        let pure = rd[4];
        for width in [1usize, 2, 4, 8] {
            let x: Vec<f32> = (0..n_in * width).map(|i| ((i * 7919 % 1009) as f32 / 504.0 - 1.0) * 1.7).collect();
            let (bx, by) = (Buf::new((n_in + n_in / 32) * width * 4)?, Buf::new(rows * width * 4)?);
            bx.write(0, &bytes(&with_sums(&x, width)))?;
            let one = mul(&m, width, &bx, &by, 1)?;
            let reps = (150.0 / one).ceil().max(1.0) as usize;
            mul(&m, width, &bx, &by, reps)?;
            let mut ms: Vec<f32> = (0..5).map(|_| mul(&m, width, &bx, &by, reps)).collect::<Res<_>>()?;
            ms.sort_by(f32::total_cmp);
            let s = ms[2] as f64 / 1e3 / reps as f64;
            // Check: the first 64 and the last 64 rows
            let (mut err, mut norm) = (0f64, 0f64);
            for r0 in [0, rows - 64] {
                let rb = ty.size_of(n_in).unwrap();
                let (mut raw, mut d, mut got) = (vec![0u8; rb * 64], vec![0f32; n_in * 64], vec![0u8; 64 * width * 4]);
                g.read(t, r0 * rb, &mut raw).map_err(|e| e.to_string())?;
                decode(ty, &raw, &mut d);
                by.read(r0 * width * 4, &mut got)?;
                for (i, c) in got.chunks_exact(4).enumerate() {
                    let (r, k) = (i / width, i % width);
                    let y: f64 = (0..n_in).map(|j| d[r * n_in + j] as f64 * x[j * width + k] as f64).sum();
                    err += (f32::from_le_bytes(c.try_into().unwrap()) as f64 - y).powi(2);
                    norm += y * y;
                }
            }
            println!(
                "{:8} {:7.1} {width:2} {pure:7.1} {:9.1} {:9.1} {:9.1} {:10.1e}",
                format!("{ty:?}"),
                t.bytes as f64 / 1e6,
                t.bytes as f64 / s / 1e9,
                (t.len() * width) as f64 / s / 1e9,
                (ms[4] - ms[0]) / ms[2] * 100.0,
                (err / norm).sqrt()
            );
        }
    }
    g.forget_cache();
    Ok(())
}
