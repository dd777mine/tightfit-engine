//! Qwen4 weights in two memory zones. Fast buffer: working data, dense matrices, then experts by descending frequency;
//! what did not fit, and the KV (little is read from it), go to the slow buffer. Expert addresses lie in a table [expert][gate + up, down] per layer.
use std::{
    collections::HashMap,
    io::{Read, Write},
    path::{Path, PathBuf},
};
use tightfit_gguf::{
    decode::{bf16_to_f32, decode},
    encode::{encode, half},
    pack::{pack, WAVE},
    GgmlType, Gguf, Tensor,
};
use tightfit_hip::{zone, Buf, Locked, Pinned, Res};

pub const LAYERS: usize = 40;
pub const EXPERTS: usize = 256;
const ALIGN: usize = 256;
const STAGE: usize = 64 << 20;
pub const QUANT_VER: u32 = 1;

/// Quantization mode of the dense projections (except the hc_* mixers and the router)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseMode {
    Q5K,
    Q4K,
    Q8_0,
    Q4A,
}

impl DenseMode {
    pub fn from_env() -> Self {
        match tightfit_hip::config::var("TIGHTFIT_DENSE").as_deref() {
            Ok("4") => Self::Q4K,
            Ok("4a") => Self::Q4A,
            Ok("8") => Self::Q8_0,
            _ => Self::Q5K,
        }
    }
    /// For models whose attention projections are already quantized by the author (GSQ-RCO), do not compress Q8_0 (shexp) to Q5_K by default
    pub fn resolve_for(g: &Gguf) -> Self {
        if tightfit_hip::config::is_set("TIGHTFIT_DENSE") {
            return Self::from_env();
        }
        let prequant = g.tensor("blk.0.ssm_out.weight").is_some_and(|t| t.ty != GgmlType::Q8_0 && t.ty.block_len() > 1);
        if prequant {
            Self::Q8_0
        } else {
            Self::Q5K
        }
    }
    pub fn target_type(self) -> GgmlType {
        match self {
            Self::Q5K => GgmlType::Q5_K,
            Self::Q4K | Self::Q4A => GgmlType::Q4_K,
            Self::Q8_0 => GgmlType::Q8_0,
        }
    }
    pub fn mode_id(self) -> u32 {
        match self {
            Self::Q5K => 5,
            Self::Q4K => 4,
            Self::Q8_0 => 8,
            Self::Q4A => 41,
        }
    }
    pub fn cache_name(self) -> Option<&'static str> {
        match self {
            Self::Q4A => Some("dense-4a.inkq"),
            _ => None,
        }
    }
}

pub type CacheMap = HashMap<String, (GgmlType, usize, usize, Vec<u8>)>;

/// Matrix in the wave layout: type, input, rows (real ones, without padding to 64)
#[derive(Clone, Copy, Debug)]
pub struct Mat {
    pub ty: GgmlType,
    pub n_in: usize,
    pub rows: usize,
    pub at: usize,
    /// Copy for the prompt, a place in `Store::wide`: FP16, ready for multiplication (q4_wide.cpp)
    pub wide: usize,
}
/// Rows in a wide matrix group, as in q4_wide
fn wide_rows(rows: usize) -> usize {
    if !rows.is_multiple_of(64) {
        52
    } else {
        64
    }
}
fn wide_bytes(n_in: usize, rows: usize) -> usize {
    let r = wide_rows(rows);
    rows.div_ceil(r) * r * n_in * 2
}
/// A batch longer than 16 tokens does not need the output matrix and most drafter matrices
fn has_wide(name: &str) -> bool {
    if name.starts_with("d.") {
        name.ends_with("fc") || name.ends_with(".kv")
    } else {
        !name.starts_with("output")
    }
}
/// [group of R rows][input][R], FP16, 32 times the true values (LIFT). The two extra cache lines at the end are for prefetch
fn pack_wide(n_in: usize, rows: usize, v: &[f32], out: &mut [u8]) {
    let r = wide_rows(rows);
    let per = rows.div_ceil(r).div_ceil(8);
    std::thread::scope(|sc| {
        for (a, b) in v.chunks(per * r * n_in).zip(out.chunks_mut(per * r * n_in * 2)) {
            sc.spawn(move || {
                for (a, b) in a.chunks(r * n_in).zip(b.chunks_mut(r * n_in * 2)) {
                    for (z, row) in a.chunks(n_in).enumerate() {
                        for (c, x) in row.iter().enumerate() {
                            b[(c * r + z) * 2..][..2].copy_from_slice(&half(x * 32.0).to_le_bytes());
                        }
                    }
                }
            });
        }
    });
}
/// Numbers of a tensor of any type
fn values(ty: GgmlType, raw: &[u8]) -> Vec<f32> {
    if ty.block_len() == 1 {
        return match ty {
            GgmlType::F32 => raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            GgmlType::BF16 => raw.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes(c.try_into().unwrap()) as u32) << 16)).collect(),
            _ => panic!("[tightfit-engine] expected F32 or BF16"),
        };
    }
    let (bl, bb) = (ty.block_len(), ty.block_bytes());
    let mut v = vec![0f32; raw.len() / bb * bl];
    let part = (raw.len() / bb).div_ceil(8);
    std::thread::scope(|sc| raw.chunks(part * bb).zip(v.chunks_mut(part * bl)).for_each(|(a, b)| drop(sc.spawn(move || decode(ty, a, b)))));
    v
}

pub struct Store {
    pub fast: Buf,
    pub slow: Option<Buf>,
    /// Wide copies of the dense matrices for the prompt
    pub wide: Locked,
    pub mats: HashMap<String, Mat>,
    /// Small vectors as is, f32 (or f16 for the n-gram convolution)
    pub vecs: HashMap<String, usize>,
    /// Tables of expert addresses, types of gate_up and down
    pub tabs: Vec<(usize, GgmlType, GgmlType)>,
    /// Share of experts in the fast zone, fast memory that was free (GB) and the split by zones (bytes/count)
    pub hot: f64,
    pub free_fast: f64,
    pub cap_fast: usize,
    pub fast_exp_cnt: usize,
    pub total_exp_cnt: usize,
    pub fast_dense_bytes: usize,
    pub fast_exp_bytes: usize,
    pub slow_exp_bytes: usize,
    pub wide_bytes: usize,
}

fn io(e: std::io::Error) -> String {
    format!("[tightfit-engine] reading weights: {e}")
}

/// Q8_0 from f32: a block of 32 numbers, f16 scale and int8
pub fn quant_q8(v: &[f32]) -> Vec<u8> {
    v.chunks_exact(32)
        .flat_map(|b| {
            let m = b.iter().fold(0f32, |m, x| m.max(x.abs()));
            let d = half(m / 127.0);
            let id = if m > 0.0 { 127.0 / m } else { 0.0 };
            let mut o = [0u8; 34];
            o[..2].copy_from_slice(&d.to_le_bytes());
            for (o, x) in o[2..].iter_mut().zip(b) {
                *o = (x * id).round() as i8 as u8;
            }
            o
        })
        .collect()
}
/// Rearrange rows for the wave in several threads; the tail is padded with zero rows
pub fn pack_rows(ty: GgmlType, row: usize, src: &[u8]) -> Vec<u8> {
    let gr = row * WAVE;
    let mut s = src.to_vec();
    s.resize(src.len().next_multiple_of(gr), 0);
    let mut d = vec![0u8; s.len()];
    let part = (s.len() / gr).div_ceil(8) * gr;
    std::thread::scope(|sc| s.chunks(part).zip(d.chunks_mut(part)).for_each(|(a, b)| drop(sc.spawn(move || pack(ty, row, a, b)))));
    d
}

/// GGUF fingerprint for checking that the disk cache of dense matrices is current
pub fn gguf_signature(g: &Gguf) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    if let Some(s) = g.meta.get("general.name").and_then(|v| v.as_str()) {
        mix(&mut h, s.as_bytes());
    }
    if let Some(n) = g.meta.get("split.tensors.count").and_then(|v| v.as_u64()) {
        mix(&mut h, &n.to_le_bytes());
    }
    for t in &g.tensors {
        mix(&mut h, t.name.as_bytes());
        mix(&mut h, &(t.ty as u32).to_le_bytes());
        for &d in &t.dims {
            mix(&mut h, &(d as u64).to_le_bytes());
        }
        mix(&mut h, &t.offset.to_le_bytes());
        mix(&mut h, &(t.bytes as u64).to_le_bytes());
    }
    h
}

pub fn cache_path(model: &str, mode: DenseMode) -> Option<PathBuf> {
    let name = mode.cache_name()?;
    Some(Path::new(model).parent()?.join(name))
}

const CACHE_MAGIC: &[u8; 8] = b"INKDENSE";

/// Reads the dense matrix cache; returns None if the file is missing or the GGUF or quantizer version changed
pub fn read_cache(path: &Path, gguf_sig: u64, mode: DenseMode) -> Res<Option<CacheMap>> {
    let mut f = match std::fs::File::open(path) {
        Ok(f) => std::io::BufReader::new(f),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io(e)),
    };
    let mut hdr = [0u8; 36];
    if f.read_exact(&mut hdr).is_err() || &hdr[..8] != CACHE_MAGIC {
        println!("[tightfit-engine] cache {} is damaged, recomputing", path.display());
        return Ok(None);
    }
    let ver = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
    let mid = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
    let sig = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
    let _calib_sig = u64::from_le_bytes(hdr[24..32].try_into().unwrap());
    let count = u32::from_le_bytes(hdr[32..36].try_into().unwrap()) as usize;
    if ver != QUANT_VER || mid != mode.mode_id() || sig != gguf_sig {
        println!("[tightfit-engine] cache {} is outdated (ver={ver}/{QUANT_VER}, mode={mid}/{}, gguf_sig={sig:#x}/{gguf_sig:#x}), recomputing", path.display(), mode.mode_id());
        return Ok(None);
    }
    let mut map = HashMap::with_capacity(count);
    for _ in 0..count {
        let mut lb = [0u8; 4];
        f.read_exact(&mut lb).map_err(io)?;
        let mut nb = vec![0u8; u32::from_le_bytes(lb) as usize];
        f.read_exact(&mut nb).map_err(io)?;
        let name = String::from_utf8(nb).map_err(|e| format!("[tightfit-engine] name in cache: {e}"))?;
        let mut meta = [0u8; 20];
        f.read_exact(&mut meta).map_err(io)?;
        let ty = GgmlType::from_id(u32::from_le_bytes(meta[0..4].try_into().unwrap())).ok_or("[tightfit-engine] unknown type in cache")?;
        let n_in = u32::from_le_bytes(meta[4..8].try_into().unwrap()) as usize;
        let rows = u32::from_le_bytes(meta[8..12].try_into().unwrap()) as usize;
        let len = u64::from_le_bytes(meta[12..20].try_into().unwrap()) as usize;
        let mut data = vec![0u8; len];
        f.read_exact(&mut data).map_err(io)?;
        map.insert(name, (ty, n_in, rows, data));
    }
    Ok(Some(map))
}

/// Atomically writes the cache of quantized matrices to disk
pub fn write_cache(path: &Path, gguf_sig: u64, calib_sig: u64, mode: DenseMode, mats: &[(String, GgmlType, usize, usize, Vec<u8>)]) -> Res<()> {
    let tmp = path.with_extension("inkq.tmp");
    {
        let f = std::fs::File::create(&tmp).map_err(io)?;
        let mut w = std::io::BufWriter::new(f);
        w.write_all(CACHE_MAGIC).map_err(io)?;
        w.write_all(&QUANT_VER.to_le_bytes()).map_err(io)?;
        w.write_all(&mode.mode_id().to_le_bytes()).map_err(io)?;
        w.write_all(&gguf_sig.to_le_bytes()).map_err(io)?;
        w.write_all(&calib_sig.to_le_bytes()).map_err(io)?;
        w.write_all(&(mats.len() as u32).to_le_bytes()).map_err(io)?;
        for (name, ty, n_in, rows, data) in mats {
            w.write_all(&(name.len() as u32).to_le_bytes()).map_err(io)?;
            w.write_all(name.as_bytes()).map_err(io)?;
            w.write_all(&(*ty as u32).to_le_bytes()).map_err(io)?;
            w.write_all(&(*n_in as u32).to_le_bytes()).map_err(io)?;
            w.write_all(&(*rows as u32).to_le_bytes()).map_err(io)?;
            w.write_all(&(data.len() as u64).to_le_bytes()).map_err(io)?;
            w.write_all(data).map_err(io)?;
        }
        w.flush().map_err(io)?;
    }
    std::fs::rename(&tmp, path).map_err(io)
}

pub fn dense_type_for(t: &Tensor, to: GgmlType, exact_bf16: bool) -> GgmlType {
    match t.ty {
        // The mixers touch every number of the residual: in 5 bits the residual error grows twofold
        GgmlType::Q8_0 if t.name.contains("hc_") => GgmlType::Q8_0,
        GgmlType::Q8_0 => to,
        GgmlType::Q6_K if to == GgmlType::Q4_K && t.name.contains("attn_qkv_gate") => to,
        GgmlType::BF16 => match tightfit_hip::config::var("TIGHTFIT_EXACT_BF16").as_deref() {
            Ok("0") | Ok("q8") => GgmlType::Q8_0,
            Ok("all") => GgmlType::BF16,
            Ok("hc") => {
                if t.name.starts_with("output_hc_") {
                    GgmlType::BF16
                } else {
                    GgmlType::Q8_0
                }
            }
            _ => {
                if exact_bf16 {
                    GgmlType::BF16
                } else {
                    GgmlType::Q8_0
                }
            }
        },
        t if t.block_len() == 1 => GgmlType::Q8_0,
        t => t,
    }
}
/// Type of a dense matrix in memory: Q8_0 from the file is requantized to `to`, BF16 to Q8_0
pub fn dense_type(t: &Tensor, to: GgmlType) -> GgmlType {
    dense_type_for(t, to, false)
}
/// The tensor is one of the compressible dense projections (not a mixer, router, indexer or output)
pub fn is_dense_proj(name: &str) -> bool {
    !name.starts_with("d.") && !name.contains("hc_") && !name.ends_with("router") && !name.contains("indexer.") && !name.starts_with("output")
}
/// Tensor bytes in the needed type
fn convert(t: &Tensor, raw: Vec<u8>, to: GgmlType) -> Vec<u8> {
    if t.ty == to {
        return raw;
    }
    let v = values(t.ty, &raw);
    if to == GgmlType::Q8_0 {
        quant_q8(&v)
    } else {
        encode(to, &v)
    }
}
pub fn shared(il: usize, p: &str) -> String {
    format!("blk.{il}.ffn_{p}_shexp.weight")
}
pub fn values_of(ty: GgmlType, raw: &[u8]) -> Vec<f32> {
    values(ty, raw)
}
fn is_mat(t: &Tensor) -> bool {
    t.dims.len() == 2 && t.dims[1] >= 64 && t.dims[0] >= 64
}
fn skip(name: &str) -> bool {
    name.starts_with("blk.40.") || name.ends_with("gate_shexp.weight") || name.ends_with("up_shexp.weight") || name.contains("_exps.") || name == "token_embd.weight" || name.contains("ffn_gate_inp")
}

impl Store {
    /// `work`: room for working buffers and KV at the start of the fast buffer; `extra`: ready drafter matrices (name, type, input, bytes in GGUF layout);
    /// `heat`: how many times an expert was called, [layer][expert]; `cap`: how many bytes to ask for in the fast zone;
    /// `dense`: what to requantize the dense Q8_0 matrices into; `slow_work`: room for KV at the start of the slow buffer
    pub fn load(g: &Gguf, work: usize, extra: &[(String, GgmlType, usize, Vec<u8>)], heat: Option<&[u32]>, cap: usize, dense: GgmlType, slow_work: usize, overrides: Option<&CacheMap>) -> Res<Self> {
        let mut size = work.next_multiple_of(ALIGN);
        let mut take = |n: usize| {
            let at = size;
            size += n.next_multiple_of(ALIGN);
            at
        };
        let (mut mats, mut vecs) = (HashMap::new(), HashMap::new());
        for (n, ty, n_in, b) in extra {
            let row = ty.size_of(*n_in).unwrap();
            let rows = b.len() / row;
            mats.insert(n.clone(), Mat { ty: *ty, n_in: *n_in, rows, at: take(rows.next_multiple_of(WAVE) * row), wide: 0 });
        }
        let prequant = g.tensor("blk.0.ssm_out.weight").is_some_and(|t| t.ty != GgmlType::Q8_0 && t.ty.block_len() > 1);
        for t in g.tensors.iter().filter(|t| !skip(&t.name)) {
            if is_mat(t) {
                let ty = overrides.and_then(|m| m.get(&t.name)).map_or_else(|| dense_type_for(t, dense, prequant), |x| x.0);
                let at = take(ty.size_of(t.dims[0]).unwrap() * t.dims[1].next_multiple_of(WAVE));
                mats.insert(t.name.clone(), Mat { ty, n_in: t.dims[0], rows: t.dims[1], at, wide: 0 });
            } else {
                vecs.insert(t.name.clone(), take(t.bytes));
            }
        }
        // gate and up of the shared expert form one matrix of 1024 rows
        for il in 0..LAYERS {
            let name = shared(il, "gate_up");
            let t = g.tensor(&shared(il, "gate")).ok_or("[tightfit-engine] no shared expert")?;
            let ty = overrides.and_then(|m| m.get(&name)).map_or_else(|| dense_type_for(t, dense, prequant), |x| x.0);
            mats.insert(name, Mat { ty, n_in: t.dims[0], rows: 2 * t.dims[1], at: take(ty.size_of(t.dims[0]).unwrap() * 2 * t.dims[1]), wide: 0 });
        }
        // Router together with the shared expert gate: kept in F16 for GSQ (prequant), Q8_0 for the old model (overridden by TIGHTFIT_ROUTER)
        let rty = match tightfit_hip::config::var("TIGHTFIT_ROUTER").as_deref() {
            Ok("q8") => GgmlType::Q8_0,
            Ok("f16") => GgmlType::F16,
            Ok("bf16") => GgmlType::BF16,
            _ => {
                if prequant {
                    GgmlType::F16
                } else {
                    GgmlType::Q8_0
                }
            }
        };
        for il in 0..LAYERS {
            let ty = rty;
            mats.insert(format!("blk.{il}.router"), Mat { ty, n_in: 2048, rows: EXPERTS + 1, at: take((EXPERTS + 1).next_multiple_of(WAVE) * ty.size_of(2048).unwrap()), wide: 0 });
        }
        let ex = |il: usize, p: &str| g.tensor(&format!("blk.{il}.ffn_{p}_exps.weight")).ok_or(format!("[tightfit-engine] no blk.{il}.ffn_{p}_exps"));
        let mut tabs = Vec::new();
        for il in 0..LAYERS {
            let (a, b, c) = (ex(il, "gate")?, ex(il, "up")?, ex(il, "down")?);
            if a.ty != b.ty {
                return Err(format!("[tightfit-engine] layer {il}: gate and up have different types"));
            }
            tabs.push((take(EXPERTS * 16), a.ty, c.ty));
        }
        // Experts from frequent to rare; without statistics, round-robin over layers
        let bytes = |il: usize| (ex(il, "gate").unwrap().bytes * 2 / EXPERTS, ex(il, "down").unwrap().bytes / EXPERTS);
        let mut order: Vec<(usize, usize)> = (0..EXPERTS).flat_map(|e| (0..LAYERS).map(move |il| (il, e))).collect();
        if let Some(h) = heat {
            let gain = |&(il, e): &(usize, usize)| h[il * EXPERTS + e] as u64;
            order.sort_by_key(|x| std::cmp::Reverse(gain(x)));
        }
        let mut place = vec![(false, 0usize); LAYERS * EXPERTS];
        let (mut slow, mut hot) = (slow_work.next_multiple_of(ALIGN), 0usize);
        let mut wide = ALIGN; // 0 means there is no copy
        for (_, m) in mats.iter_mut().filter(|m| has_wide(m.0)) {
            m.wide = wide;
            wide += wide_bytes(m.n_in, m.rows) + ALIGN;
        }
        let (mut fast_exp_bytes, mut slow_exp_bytes) = (0usize, 0usize);
        for &(il, e) in &order {
            let n = bytes(il).0.next_multiple_of(ALIGN) + bytes(il).1.next_multiple_of(ALIGN);
            place[il * EXPERTS + e] = if size + n <= cap {
                size += n;
                hot += 1;
                fast_exp_bytes += n;
                (true, size - n)
            } else {
                slow += n;
                slow_exp_bytes += n;
                (false, slow - n)
            };
        }
        let fast_dense_bytes = size - work.next_multiple_of(ALIGN) - fast_exp_bytes;
        g.forget_cache();
        let (fast, pl) = zone::alloc_fast(size)?;
        let slow = if slow > 0 { Some(zone::alloc_slow(slow)?) } else { None };
        let mut s = Self {
            fast,
            slow,
            wide: Locked::new(wide)?,
            mats,
            vecs,
            tabs,
            hot: hot as f64 / order.len() as f64,
            free_fast: pl.fast_gb,
            cap_fast: cap,
            fast_exp_cnt: hot,
            total_exp_cnt: order.len(),
            fast_dense_bytes,
            fast_exp_bytes,
            slow_exp_bytes,
            wide_bytes: wide,
        };
        for (n, ty, n_in, b) in extra {
            s.fast.write(s.mats[n].at, &pack_rows(*ty, ty.size_of(*n_in).unwrap(), b))?;
            if has_wide(n) {
                s.widen(s.mats[n], &values(*ty, b));
            }
        }
        s.fill(g, &place, overrides)?;
        g.forget_cache();
        Ok(s)
    }

    fn widen(&mut self, m: Mat, v: &[f32]) {
        let n = wide_bytes(m.n_in, m.rows);
        pack_wide(m.n_in, m.rows, v, &mut self.wide.bytes()[m.wide..][..n]);
    }

    /// Matrix bytes of one decode pass: (dense projections without ple, hc_* mixers, router+indexer, coarse output)
    pub fn pass_dense_bytes(&self) -> (usize, usize, usize, usize) {
        let (mut proj, mut mix, mut other, mut out) = (0usize, 0usize, 0usize, 0usize);
        for (name, m) in &self.mats {
            if name.starts_with("d.") || name.contains("ple_") {
                continue;
            }
            let b = m.ty.size_of(m.n_in).unwrap() * m.rows;
            if name == "output.weight" {
                // k_qcoarse reads 82 bytes of 210 in a Q6_K block
                out += (m.n_in / 256) * 82 * m.rows;
            } else if name.contains("hc_") {
                mix += b;
            } else if name.ends_with("router") || name.contains("indexer.") {
                other += b;
            } else {
                proj += b;
            }
        }
        (proj, mix, other, out)
    }

    /// Size of one expert of layer `il`: (gate+up, down) in bytes
    pub fn expert_bytes(&self, il: usize) -> (usize, usize) {
        let (_, tu, td) = self.tabs[il];
        (tu.size_of(2048).unwrap() * 1024, td.size_of(512).unwrap() * 2048)
    }

    fn fill(&mut self, g: &Gguf, place: &[(bool, usize)], overrides: Option<&CacheMap>) -> Res<()> {
        let whole = |n: &str| -> Res<(&Tensor, Vec<u8>)> {
            let t = g.tensor(n).ok_or(format!("[tightfit-engine] no {n}"))?;
            let mut v = vec![0u8; t.bytes];
            g.read(t, 0, &mut v).map_err(io)?;
            Ok((t, v))
        };
        for t in g.tensors.iter().filter(|t| !skip(&t.name)) {
            if let Some(&at) = self.vecs.get(&t.name) {
                let raw = whole(&t.name)?.1;
                let bytes = if t.ty == GgmlType::BF16 && t.name.ends_with("ple_conv1d.weight") {
                    raw.chunks_exact(2).flat_map(|c| half(bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).to_le_bytes()).collect()
                } else {
                    raw
                };
                self.fast.write(at, &bytes)?;
                continue;
            }
            let m = self.mats[&t.name];
            let row = m.ty.size_of(m.n_in).unwrap();
            if has_wide(&t.name) {
                let (t, raw) = whole(&t.name)?;
                let mut v = values(t.ty, &raw);
                // A long batch multiplies `down` straight onto the residual: norm weights are folded into the matrix (q4_hcw.cpp)
                if let Some(pre) = t.name.strip_suffix("_down_inject.weight") {
                    let (g, raw) = whole(&format!("{pre}_norm.weight"))?;
                    let g = values(g.ty, &raw);
                    v.chunks_mut(m.n_in).for_each(|r| r.iter_mut().zip(&g).for_each(|(x, g)| *x *= g));
                }
                // In `up` a group of 64 rows is 16 coordinates of all four streams (k_upmix)
                if t.name.contains("hc_") && t.name.ends_with("_up.weight") {
                    let n = m.n_in;
                    v = (0..m.rows)
                        .flat_map(|i| {
                            let r = (i / 16 % 4) * 2048 + i / 64 * 16 + i % 16;
                            &v[r * n..(r + 1) * n]
                        })
                        .copied()
                        .collect();
                }
                self.widen(m, &v);
                if let Some(ovr) = overrides.and_then(|c| c.get(&t.name)) {
                    assert_eq!((ovr.0, ovr.1, ovr.2), (m.ty, m.n_in, m.rows));
                    self.fast.write(m.at, &pack_rows(m.ty, row, &ovr.3))?;
                } else {
                    self.fast.write(m.at, &pack_rows(m.ty, row, &convert(t, raw, m.ty)))?;
                }
                continue;
            }
            if let Some(ovr) = overrides.and_then(|c| c.get(&t.name)) {
                assert_eq!((ovr.0, ovr.1, ovr.2), (m.ty, m.n_in, m.rows));
                self.fast.write(m.at, &pack_rows(m.ty, row, &ovr.3))?;
                continue;
            }
            if t.ty != m.ty {
                let (_, raw) = whole(&t.name)?;
                self.fast.write(m.at, &pack_rows(m.ty, row, &convert(t, raw, m.ty)))?;
                continue;
            }
            let step = STAGE / (row * WAVE) * row * WAVE;
            for at in (0..t.bytes).step_by(step) {
                let mut raw = vec![0u8; step.min(t.bytes - at)];
                g.read(t, at, &mut raw).map_err(io)?;
                self.fast.write(m.at + at, &pack_rows(m.ty, row, &raw))?;
            }
        }
        for il in 0..LAYERS {
            let name = shared(il, "gate_up");
            let m = self.mats[&name];
            let (t, mut v) = whole(&shared(il, "gate"))?;
            v.extend(whole(&shared(il, "up"))?.1);
            self.widen(m, &values(t.ty, &v));
            let row = m.ty.size_of(m.n_in).unwrap();
            if let Some(ovr) = overrides.and_then(|c| c.get(&name)) {
                assert_eq!((ovr.0, ovr.1, ovr.2), (m.ty, m.n_in, m.rows));
                self.fast.write(m.at, &pack_rows(m.ty, row, &ovr.3))?;
            } else {
                self.fast.write(m.at, &pack_rows(m.ty, row, &convert(t, v, m.ty)))?;
            }
        }
        let mut stage = Pinned::new(STAGE)?;
        for il in 0..LAYERS {
            let (t, raw) = whole(&format!("blk.{il}.ffn_gate_inp.weight"))?;
            let mut v = values(t.ty, &raw);
            let (t, raw) = whole(&format!("blk.{il}.ffn_gate_inp_shexp.weight"))?;
            v.extend(values(t.ty, &raw));
            let m = self.mats[&format!("blk.{il}.router")];
            self.widen(m, &v);
            let rb = match m.ty {
                GgmlType::F16 => v.iter().flat_map(|&x| half(x).to_le_bytes()).collect(),
                GgmlType::BF16 => v.iter().flat_map(|&x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect(),
                _ => quant_q8(&v),
            };
            self.fast.write(m.at, &pack_rows(m.ty, m.ty.size_of(2048).unwrap(), &rb))?;
            // Layer experts: gate and up in a row, then down; eight threads, each expert is a separate record
            let t: Vec<&Tensor> = ["gate", "up", "down"].iter().map(|p| g.tensor(&format!("blk.{il}.ffn_{p}_exps.weight")).unwrap()).collect();
            let b: Vec<usize> = t.iter().map(|t| t.bytes / EXPERTS).collect();
            let d_at = (b[0] + b[1]).next_multiple_of(ALIGN);
            let one = d_at + b[2].next_multiple_of(ALIGN);
            let mut tab = Vec::with_capacity(EXPERTS * 16);
            let per = STAGE / one;
            for e0 in (0..EXPERTS).step_by(per) {
                let n = per.min(EXPERTS - e0);
                let buf = &mut stage.bytes()[..n * one];
                let bad = std::sync::Mutex::new(None);
                std::thread::scope(|sc| {
                    for (c, part) in buf.chunks_mut(one * n.div_ceil(8)).enumerate() {
                        let (t, b, bad) = (&t, &b, &bad);
                        sc.spawn(move || {
                            let mut raw = vec![0u8; *b.iter().max().unwrap()];
                            for (i, out) in part.chunks_mut(one).enumerate() {
                                let e = e0 + c * n.div_ceil(8) + i;
                                for (p, at) in [0, b[0], d_at].into_iter().enumerate() {
                                    if let Err(x) = g.read(t[p], e * b[p], &mut raw[..b[p]]) {
                                        *bad.lock().unwrap() = Some(io(x));
                                        return;
                                    }
                                    pack(t[p].ty, t[p].ty.size_of(t[p].dims[0]).unwrap(), &raw[..b[p]], &mut out[at..at + b[p]]);
                                }
                            }
                        });
                    }
                });
                if let Some(e) = bad.into_inner().unwrap() {
                    return Err(e);
                }
                for i in 0..n {
                    let (hot, at) = place[il * EXPERTS + e0 + i];
                    let dst = if hot { &self.fast } else { self.slow.as_ref().unwrap() };
                    dst.write(at, &buf[i * one..][..one])?;
                    let p = dst.at(at, one) as u64;
                    tab.extend([p, p + d_at as u64].into_iter().flat_map(u64::to_le_bytes));
                }
            }
            self.fast.write(self.tabs[il].0, &tab)?;
        }
        Ok(())
    }
}
