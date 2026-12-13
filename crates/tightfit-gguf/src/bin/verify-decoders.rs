//! Bit-exact check of our decoders against ggml.
//! 1) random blocks of every supported quantized type (any bit combinations);
//! 2) every quantized and BF16 tensor of a real file, in full.
//!
//! usage: verify-decoders <libggml-base.so> <file.gguf>
use std::collections::BTreeMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;
use tightfit_gguf::{decode::decode, GgmlType, Gguf};

extern "C" {
    fn dlopen(p: *const c_char, f: c_int) -> *mut c_void;
    fn dlsym(h: *mut c_void, s: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
type Deq = unsafe extern "C" fn(*const c_void, *mut f32, i64);

fn symbol(ty: GgmlType) -> Option<String> {
    Some(match ty {
        GgmlType::F32 | GgmlType::F16 => return None,
        GgmlType::BF16 => "ggml_bf16_to_fp32_row".into(),
        GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K => format!("dequantize_row_{}", format!("{ty:?}").replace('Q', "q")),
        _ => format!("dequantize_row_{}", format!("{ty:?}").to_lowercase()),
    })
}

/// Number of mismatched weights. NaN against NaN counts as a match: real weights have none, that is checked separately.
fn diff(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits() && !(x.is_nan() && y.is_nan())).count()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() == 3, "usage: verify-decoders <libggml-base.so> <file.gguf>");
    let mut fns: BTreeMap<GgmlType, Deq> = BTreeMap::new();
    unsafe {
        let lib = CString::new(a[1].as_str()).unwrap();
        let h = dlopen(lib.as_ptr(), 2);
        assert!(!h.is_null(), "dlopen: {:?}", CStr::from_ptr(dlerror()));
        for &ty in GgmlType::ALL {
            if let Some(s) = symbol(ty) {
                let c = CString::new(s.clone()).unwrap();
                let p = dlsym(h, c.as_ptr());
                assert!(!p.is_null(), "no symbol {s}");
                fns.insert(ty, std::mem::transmute::<*mut c_void, Deq>(p));
            }
        }
    }
    let mut failed = false;

    // 1. Random blocks. The buffer is u32 so that ggml gets a legal alignment
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    for (&ty, &f) in &fns {
        let blocks = 4096 * 16;
        let (nb, n) = (blocks * ty.block_bytes(), blocks * ty.block_len());
        let mut buf = vec![0u32; nb.div_ceil(4)];
        for v in buf.iter_mut() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *v = (x >> 32) as u32;
        }
        let src = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, nb) };
        let (mut r, mut o) = (vec![0f32; n], vec![0f32; n]);
        unsafe { f(src.as_ptr() as *const c_void, r.as_mut_ptr(), n as i64) };
        decode(ty, src, &mut o);
        let d = diff(&r, &o);
        failed |= d != 0;
        println!("random {:8} {n:9} weights, mismatches {d}", format!("{ty:?}"));
    }

    // 2. The whole file
    let g = Gguf::open(&a[2]).expect("open GGUF");
    let todo: Vec<_> = g.tensors.iter().filter(|t| fns.contains_key(&t.ty)).collect();
    let next = AtomicUsize::new(0);
    let stat: Mutex<BTreeMap<GgmlType, [usize; 4]>> = Mutex::new(BTreeMap::new());
    let t0 = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                while let Some(t) = todo.get(next.fetch_add(1, Ordering::Relaxed)) {
                    const CH: usize = 1 << 18;
                    let mut buf = vec![0u32; t.ty.size_of(CH).unwrap().div_ceil(4)];
                    let (mut r, mut o) = (vec![0f32; CH], vec![0f32; CH]);
                    let (mut d, mut nan, mut at) = (0, 0, 0);
                    while at < t.len() {
                        let n = CH.min(t.len() - at);
                        let nb = t.ty.size_of(n).unwrap();
                        let src = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, nb) };
                        g.read(t, t.ty.size_of(at).unwrap(), src).expect("read");
                        unsafe { fns[&t.ty](src.as_ptr() as *const c_void, r.as_mut_ptr(), n as i64) };
                        decode(t.ty, src, &mut o[..n]);
                        d += diff(&r[..n], &o[..n]);
                        nan += o[..n].iter().filter(|v| !v.is_finite()).count();
                        at += n;
                    }
                    let mut m = stat.lock().unwrap();
                    let e = m.entry(t.ty).or_default();
                    e[0] += 1;
                    e[1] += t.len();
                    e[2] += d;
                    e[3] += nan;
                }
            });
        }
    });
    let m = stat.into_inner().unwrap();
    for (ty, [c, n, d, nan]) in &m {
        failed |= d + nan != 0;
        println!("file {:8} {c:3} tensors {n:12} weights, mismatches {d}, non-finite {nan}", format!("{ty:?}"));
    }
    println!("[tightfit-engine] {} in {:.1} s", if failed { "MISMATCHES FOUND" } else { "EVERYTHING MATCHED bit for bit" }, t0.elapsed().as_secs_f32());
    std::process::exit(failed as i32);
}
