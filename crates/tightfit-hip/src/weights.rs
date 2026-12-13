//! All model weights except the embedding in one buffer in the dual-channel zone, either as in GGUF or in the wave layout.
use crate::{zone, Buf, Pinned, Res};
use std::collections::HashMap;
use tightfit_gguf::{
    pack::{pack, WAVE},
    GgmlType, Gguf, Tensor,
};

const ALIGN: usize = 256;
const STAGE: usize = 64 << 20;

pub struct Weights {
    pub buf: Buf,
    pub placement: zone::Placement,
    at: HashMap<String, usize>,
}

fn io(e: std::io::Error) -> String {
    format!("[tightfit-engine] reading GGUF: {e}")
}

/// How many times a tensor is read per token: the more often, the closer to the start of the buffer (slow memory may end up in the tail)
fn visits(name: &str) -> usize {
    let il = name.strip_prefix("blk.").and_then(|s| s.split('.').next()?.parse::<usize>().ok());
    if il.is_some_and(|i| (6..18).contains(&i)) {
        3
    } else {
        1
    }
}

fn f32s(raw: &[u8]) -> impl Iterator<Item = u32> + '_ {
    raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()))
}

/// Dense matrices for tf_dense: BF16 by 64 rows, a word is two neighbouring weights of a row
fn dense(t: &Tensor) -> bool {
    ["attn_rel.weight", "attn_sink_proj.weight", "_conv_proj.weight", "ffn_gate_inp.weight"].iter().any(|s| t.name.ends_with(s))
}
/// The loop controller matrices are stored twice: prompt batches need the second layout (57 MB)
fn ctrl(t: &Tensor) -> bool {
    t.name.contains("_ctrl_")
}
pub fn for_batch(name: &str) -> String {
    format!("{name}#batch")
}
fn stored(t: &Tensor, wave: bool) -> usize {
    if wave && dense(t) {
        t.dims[0] * t.dims[1].next_multiple_of(WAVE) * 2
    } else {
        t.bytes
    }
}
fn pack_dense(t: &Tensor, raw: &[u8]) -> Res<Vec<u8>> {
    let (n, rows) = (t.dims[0], t.dims[1]);
    let v: Vec<u16> = match t.ty {
        GgmlType::BF16 => raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect(),
        GgmlType::F32 if f32s(raw).all(|b| b & 0xffff == 0) => f32s(raw).map(|b| (b >> 16) as u16).collect(),
        _ => return Err(format!("[tightfit-engine] {}: cannot be represented in BF16 without loss", t.name)),
    };
    let at = |r: usize, i: usize| if r < rows { v[r * n + i] } else { 0 };
    Ok((0..rows.div_ceil(WAVE))
        .flat_map(|g| (0..n / 2).flat_map(move |p| (0..WAVE).map(move |l| (g * WAVE + l, p * 2))))
        .flat_map(|(r, i)| (at(r, i) as u32 | (at(r, i + 1) as u32) << 16).to_le_bytes())
        .collect())
}

/// Small dense tensors in the form the kernels expect
fn convert(t: &Tensor, raw: Vec<u8>) -> Res<Vec<u8>> {
    let transpose = |v: Vec<u32>| -> Vec<u32> {
        let (n, rows) = (t.dims[0], t.dims[1]);
        (0..n).flat_map(|i| (0..rows).map(move |r| (i, r))).map(|(i, r)| v[r * n + i]).collect()
    };
    if t.name.contains(".loop_") && t.name.contains("_ctrl_") {
        let mut v: Vec<u32> = f32s(&raw).collect();
        if v.iter().any(|b| b & 0xffff != 0) {
            return Err(format!("[tightfit-engine] {}: cannot be represented in BF16 without loss", t.name));
        }
        if !t.name.contains("_ctrl_down") {
            v = transpose(v);
        }
        return Ok(v.iter().flat_map(|b| ((b >> 16) as u16).to_le_bytes()).collect());
    }
    if t.name.contains("attn_rel_bias") {
        return Ok(transpose(f32s(&raw).collect()).iter().flat_map(|b| b.to_le_bytes()).collect());
    }
    Ok(raw)
}

impl Weights {
    /// `wave`: rearrange matrices for the kernels; `extra`: room for KV and states at the start of the buffer, in the fast zone
    pub fn load(g: &Gguf, wave: bool, extra: usize) -> Res<Self> {
        let (mut at, mut size) = (HashMap::new(), extra.next_multiple_of(ALIGN));
        let mut ts: Vec<&Tensor> = g.tensors.iter().filter(|t| t.name != "token_embd.weight").collect();
        if wave {
            ts.sort_by_key(|t| std::cmp::Reverse(visits(&t.name)));
        }
        for t in &ts {
            at.insert(t.name.clone(), size);
            size += stored(t, wave).next_multiple_of(ALIGN);
            if wave && ctrl(t) {
                at.insert(for_batch(&t.name), size);
                size += t.bytes / 2;
            }
        }
        // The file cache of our own GGUF occupies the fast zone, drop it before placement
        g.forget_cache();
        let (buf, placement) = zone::alloc_fast(size)?;
        let mut stage = Pinned::new(STAGE)?;
        let s = stage.bytes();
        let mut raw = vec![0u8; STAGE];
        for t in &ts {
            if wave && t.ty.block_len() == 1 {
                let mut v = vec![0u8; t.bytes];
                g.read(t, 0, &mut v).map_err(io)?;
                if ctrl(t) {
                    buf.write(at[&for_batch(&t.name)], &pack_dense(t, &v)?)?;
                }
                buf.write(at[&t.name], &if dense(t) { pack_dense(t, &v)? } else { convert(t, v)? })?;
                continue;
            }
            let group = wave.then(|| t.ty.size_of(t.dims[0]).expect("[tightfit-engine] row is not a multiple of the block") * WAVE);
            if group.is_some_and(|n| t.bytes % n != 0) {
                return Err(format!("[tightfit-engine] {}: row count is not a multiple of {WAVE}", t.name));
            }
            let mut done = 0;
            while done < t.bytes {
                let n = (t.bytes - done).min(group.map_or(STAGE, |n| STAGE / n * n));
                if let Some(gr) = group {
                    g.read(t, done, &mut raw[..n]).map_err(io)?;
                    let part = (n / gr).div_ceil(8) * gr;
                    std::thread::scope(|sc| {
                        for (a, b) in raw[..n].chunks(part).zip(s[..n].chunks_mut(part)) {
                            sc.spawn(move || pack(t.ty, gr / WAVE, a, b));
                        }
                    });
                } else {
                    g.read(t, done, &mut s[..n]).map_err(io)?;
                }
                buf.write(at[&t.name] + done, &s[..n])?;
                done += n;
            }
        }
        g.forget_cache();
        Ok(Self { buf, placement, at })
    }
    pub fn offset(&self, name: &str) -> Option<usize> {
        self.at.get(name).copied()
    }
}
