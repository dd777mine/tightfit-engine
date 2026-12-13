//! Qwen3.5 / Qwen3-VL vision encoder (`mmproj`, 27 ViT layers + `qwen3vl_merger`):
//! base64 / URL / byte decoding, Pillow bicubic resize, 2D RoPE, inference on the Vega 8 GPU (or the AVX2 CPU fallback).
use crate::ffi::*;
use std::{
    collections::{HashMap, VecDeque},
    ffi::{c_int, c_void},
    process::Command,
    sync::{Arc, Condvar, Mutex},
};
use tightfit_gguf::{decode::decode, encode::half, types::GgmlType, Gguf};
use tightfit_hip::{ck, ffi::tf_sync, Buf, Locked, Res};

const PATCH: usize = 16;
const MERGE: usize = 2;
const FACTOR: usize = PATCH * MERGE;
const D_VIS: usize = 1152;
const HEADS: usize = 16;
const D_HEAD: usize = D_VIS / HEADS; // 72
const FF_VIS: usize = 4304;
const D_LLM: usize = 2048;
const LAYERS: usize = 27;
const EPS: f32 = 1e-6;
const IMG_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
const IMG_STD: [f32; 3] = [0.5, 0.5, 0.5];

#[cfg(vision_native)]
extern "C" {
    fn tf_vis_decode(buf: *const u8, len: i32, w: *mut i32, h: *mut i32) -> *mut u8;
    fn tf_vis_free(p: *mut std::ffi::c_void);
    fn tf_vis_mm_q8_0(w: *const std::ffi::c_void, x: *const f32, y: *mut f32, m: i32, n: i32, k: i32, k_pad: i32, bias: *const f32);
    fn tf_vis_mm_bf16(w: *const u16, x: *const f32, y: *mut f32, m: i32, n: i32, k: i32, bias: *const f32);
    fn tf_vis_mm_f16(w: *const u16, x: *const f32, y: *mut f32, m: i32, n: i32, k: i32, bias: *const f32);
    fn tf_vis_mm_f32(w: *const f32, x: *const f32, y: *mut f32, m: i32, n: i32, k: i32, bias: *const f32);
    fn tf_vis_attn(qkv: *const f32, out: *mut f32, n_pos: i32, n_head: i32, d_head: i32);
    fn tf_vis_gelu_tanh(x: *mut f32, n: i32);
}

extern "C" {
    fn tf_copy(d: P, s: *const c_void, n: usize) -> c_int;
}

#[derive(Clone)]
#[allow(dead_code)]
struct MatW {
    ty: GgmlType,
    k_pad: usize,
    raw: Vec<u8>,
}

struct BlockW {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    qkv_w: MatW,
    qkv_b: Vec<f32>,
    out_w: MatW,
    out_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    up_w: MatW,
    up_b: Vec<f32>,
    down_w: MatW,
    down_b: Vec<f32>,
}

#[derive(Clone, Copy)]
struct GpuLayer {
    ln1_w: usize,
    ln1_b: usize,
    qkv_w: usize,
    qkv_b: usize,
    out_w: usize,
    out_b: usize,
    ln2_w: usize,
    ln2_b: usize,
    up_w: usize,
    up_b: usize,
    down_w: usize,
    down_b: usize,
}

struct GpuVis {
    locked: Locked,
    patch_w: usize,
    patch_b: usize,
    post_ln_w: usize,
    post_ln_b: usize,
    mm0_w: usize,
    mm0_b: usize,
    mm2_w: usize,
    mm2_b: usize,
    blocks: Vec<GpuLayer>,
    bytes: usize,
}
// SAFETY: weights in Locked are written once when Vision is opened and only read afterwards.
unsafe impl Send for GpuVis {}
unsafe impl Sync for GpuVis {}

/// Inputs of one image prepared on the CPU for the later ViT computation on the GPU
pub struct VisPreproc {
    pub nx: usize,
    pub ny: usize,
    pub n_pos: usize,
    pub hash_tag: i32,
    tx_patch: Vec<u16>,
    pos_interp: Vec<f32>,
    rope_tab: Vec<f32>,
}

/// Loaded `mmproj` of Qwen3.5 / Qwen3-VL (weights in Locked host memory for the Vega 8 GPU or the CPU fallback)
pub struct Vision {
    patch_w: Vec<f32>, // [D_VIS, 3*16*16 = 768], w0 + w1
    patch_b: Vec<f32>,
    pos_emb: Vec<f32>, // [n_side * n_side * D_VIS]
    n_side: usize,
    blocks: Vec<BlockW>,
    post_ln_w: Vec<f32>,
    post_ln_b: Vec<f32>,
    mm0_w: MatW,
    mm0_b: Vec<f32>,
    mm2_w: MatW,
    mm2_b: Vec<f32>,
    gpu: Option<GpuVis>,
    pub max_tokens: usize,
    pub bytes: usize,
    pub proj_sig: u64,
}

#[derive(Clone)]
pub struct EncodedImg {
    pub nx: usize,
    pub ny: usize,
    pub embds: Arc<Vec<f32>>, // [nx * ny * D_LLM]
    pub hash_tag: i32,        // unique negative marker for the KV cache
}

type InflightImg = Arc<(Mutex<Option<Res<EncodedImg>>>, Condvar)>;

#[derive(Default)]
pub struct ImgCache {
    items: VecDeque<(u64, EncodedImg)>,
    inflight: HashMap<u64, InflightImg>,
}

impl ImgCache {
    pub fn get(&self, sig: u64) -> Option<EncodedImg> {
        self.items.iter().find(|x| x.0 == sig).map(|x| x.1.clone())
    }
    pub fn put(&mut self, sig: u64, img: EncodedImg) {
        if self.items.iter().any(|x| x.0 == sig) {
            return;
        }
        if self.items.len() >= 16 {
            self.items.pop_front();
        }
        self.items.push_back((sig, img));
    }
}

fn read_f32_t(g: &Gguf, name: &str) -> Res<Vec<f32>> {
    let t = g.tensor(name).ok_or_else(|| format!("[tightfit-engine] mmproj has no {name}"))?;
    let mut raw = vec![0u8; t.bytes];
    g.read(t, 0, &mut raw).map_err(|e| e.to_string())?;
    let mut out = vec![0f32; t.len()];
    tightfit_gguf::decode::decode(t.ty, &raw, &mut out);
    Ok(out)
}

fn bf16_to_q8_0(raw: &[u8], k: usize, k_pad: usize) -> Vec<u8> {
    let rows = raw.len() / (k * 2);
    let nb = k_pad / 32;
    let mut out = Vec::with_capacity(rows * nb * 34);
    for r in 0..rows {
        let row = &raw[r * k * 2..(r + 1) * k * 2];
        for b in 0..nb {
            let mut vals = [0f32; 32];
            let mut mx = 0.0f32;
            let base = b * 32;
            for i in 0..32 {
                if base + i < k {
                    let o = (base + i) * 2;
                    let v = f32::from_bits((u16::from_le_bytes([row[o], row[o + 1]]) as u32) << 16);
                    vals[i] = v;
                    mx = mx.max(v.abs());
                }
            }
            let d = mx / 127.0;
            let inv = if d > 0.0 { 127.0 / mx } else { 0.0 };
            out.extend_from_slice(&tightfit_gguf::encode::half(d).to_le_bytes());
            for v in vals {
                let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                out.push(q as u8);
            }
        }
    }
    out
}

fn read_mat(g: &Gguf, name: &str) -> Res<MatW> {
    let t = g.tensor(name).ok_or_else(|| format!("[tightfit-engine] mmproj has no {name}"))?;
    let mut raw = vec![0u8; t.bytes];
    g.read(t, 0, &mut raw).map_err(|e| e.to_string())?;
    let k = t.dims.first().copied().unwrap_or(0);
    if t.ty == GgmlType::BF16 && k > 0 {
        let k_pad = k.next_multiple_of(32);
        return Ok(MatW { ty: GgmlType::Q8_0, k_pad, raw: bf16_to_q8_0(&raw, k, k_pad) });
    }
    if t.ty == GgmlType::Q8_0 {
        // Do not allow -128, for a safe _mm256_maddubs_epi16
        for blk in raw.chunks_exact_mut(34) {
            for b in &mut blk[2..] {
                if *b == 0x80 {
                    *b = 0x81;
                }
            }
        }
    }
    if !matches!(t.ty, GgmlType::Q8_0 | GgmlType::BF16 | GgmlType::F16 | GgmlType::F32) {
        return Err(format!("[tightfit-engine] mmproj {name}: type {:?} is not supported", t.ty));
    }
    Ok(MatW { ty: t.ty, k_pad: k, raw })
}

const VIS_WIDE_PAD: usize = 512;

fn wide_vis_bytes(n_in: usize, rows: usize) -> usize {
    rows.div_ceil(64) * 64 * n_in * 2 + VIS_WIDE_PAD
}

fn pack_vis_wide(n_in: usize, rows: usize, v: &[f32], out: &mut [u8]) {
    let groups = rows.div_ceil(64);
    let per = groups.div_ceil(8).max(1);
    std::thread::scope(|sc| {
        for (gi, out_chunk) in out[..groups * 64 * n_in * 2].chunks_mut(per * 64 * n_in * 2).enumerate() {
            let g0 = gi * per;
            sc.spawn(move || {
                for (lg, dst_g) in out_chunk.chunks_mut(64 * n_in * 2).enumerate() {
                    let grp = g0 + lg;
                    for z in 0..64 {
                        let row = grp * 64 + z;
                        if row >= rows {
                            break;
                        }
                        let src_row = &v[row * n_in..(row + 1) * n_in];
                        for (c, &x) in src_row.iter().enumerate() {
                            dst_g[(c * 64 + z) * 2..][..2].copy_from_slice(&half(x).to_le_bytes());
                        }
                    }
                }
            });
        }
    });
}

fn read_f32_mat(g: &Gguf, name: &str) -> Res<(usize, usize, Vec<f32>)> {
    let t = g.tensor(name).ok_or_else(|| format!("[tightfit-engine] mmproj has no {name}"))?;
    let mut raw = vec![0u8; t.bytes];
    g.read(t, 0, &mut raw).map_err(|e| e.to_string())?;
    let k = t.dims.first().copied().unwrap_or(0);
    if k == 0 || t.len() % k != 0 {
        return Err(format!("[tightfit-engine] wrong shape of {name}: {:?}", t.dims));
    }
    let mut out = vec![0f32; t.len()];
    let (bl, bb) = (t.ty.block_len(), t.ty.block_bytes());
    if bl == 1 {
        decode(t.ty, &raw, &mut out);
    } else {
        let part = (raw.len() / bb).div_ceil(8).max(1);
        std::thread::scope(|sc| raw.chunks(part * bb).zip(out.chunks_mut(part * bl)).for_each(|(a, b)| drop(sc.spawn(move || decode(t.ty, a, b)))));
    }
    Ok((k, t.len() / k, out))
}

fn as_bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast(), std::mem::size_of_val(s)) }
}

impl GpuVis {
    fn at(&self, off: usize) -> P {
        self.locked.at(off)
    }
    fn load(g: &Gguf, patch_w: &[f32], patch_b: &[f32]) -> Res<Self> {
        let mut cursor = 256usize;
        let mut alloc = |n: usize| -> usize {
            let at = cursor;
            cursor += n.next_multiple_of(256);
            at
        };
        let pw_off = alloc(wide_vis_bytes(768, D_VIS));
        let pb_off = alloc(patch_b.len() * 4);
        let mut layer_specs = Vec::with_capacity(LAYERS);
        let mut layers = Vec::with_capacity(LAYERS);
        for il in 0..LAYERS {
            let l1w = read_f32_t(g, &format!("v.blk.{il}.ln1.weight"))?;
            let l1b = read_f32_t(g, &format!("v.blk.{il}.ln1.bias"))?;
            let qkv_b = read_f32_t(g, &format!("v.blk.{il}.attn_qkv.bias"))?;
            let out_b = read_f32_t(g, &format!("v.blk.{il}.attn_out.bias"))?;
            let l2w = read_f32_t(g, &format!("v.blk.{il}.ln2.weight"))?;
            let l2b = read_f32_t(g, &format!("v.blk.{il}.ln2.bias"))?;
            let up_b = read_f32_t(g, &format!("v.blk.{il}.ffn_up.bias"))?;
            let dn_b = read_f32_t(g, &format!("v.blk.{il}.ffn_down.bias"))?;
            let gl = GpuLayer {
                ln1_w: alloc(l1w.len() * 4),
                ln1_b: alloc(l1b.len() * 4),
                qkv_w: alloc(wide_vis_bytes(D_VIS, 3 * D_VIS)),
                qkv_b: alloc(qkv_b.len() * 4),
                out_w: alloc(wide_vis_bytes(D_VIS, D_VIS)),
                out_b: alloc(out_b.len() * 4),
                ln2_w: alloc(l2w.len() * 4),
                ln2_b: alloc(l2b.len() * 4),
                up_w: alloc(wide_vis_bytes(D_VIS, FF_VIS)),
                up_b: alloc(up_b.len() * 4),
                down_w: alloc(wide_vis_bytes(FF_VIS, D_VIS)),
                down_b: alloc(dn_b.len() * 4),
            };
            layers.push(gl);
            layer_specs.push((l1w, l1b, qkv_b, out_b, l2w, l2b, up_b, dn_b));
        }
        let post_w = read_f32_t(g, "v.post_ln.weight")?;
        let post_b = read_f32_t(g, "v.post_ln.bias")?;
        let mm0_b = read_f32_t(g, "mm.0.bias")?;
        let mm2_b = read_f32_t(g, "mm.2.bias")?;
        let post_ln_w = alloc(post_w.len() * 4);
        let post_ln_b = alloc(post_b.len() * 4);
        let mm0_w = alloc(wide_vis_bytes(4 * D_VIS, 4 * D_VIS));
        let mm0_bo = alloc(mm0_b.len() * 4);
        let mm2_w = alloc(wide_vis_bytes(4 * D_VIS, D_LLM));
        let mm2_bo = alloc(mm2_b.len() * 4);

        let mut locked = Locked::new(cursor)?;
        {
            let mem = locked.bytes();
            pack_vis_wide(768, D_VIS, patch_w, &mut mem[pw_off..][..wide_vis_bytes(768, D_VIS)]);
            mem[pb_off..][..patch_b.len() * 4].copy_from_slice(as_bytes(patch_b));
            for (il, (gl, (l1w, l1b, qkv_b, out_b, l2w, l2b, up_b, dn_b))) in layers.iter().zip(&layer_specs).enumerate() {
                mem[gl.ln1_w..][..l1w.len() * 4].copy_from_slice(as_bytes(l1w));
                mem[gl.ln1_b..][..l1b.len() * 4].copy_from_slice(as_bytes(l1b));
                mem[gl.qkv_b..][..qkv_b.len() * 4].copy_from_slice(as_bytes(qkv_b));
                mem[gl.out_b..][..out_b.len() * 4].copy_from_slice(as_bytes(out_b));
                mem[gl.ln2_w..][..l2w.len() * 4].copy_from_slice(as_bytes(l2w));
                mem[gl.ln2_b..][..l2b.len() * 4].copy_from_slice(as_bytes(l2b));
                mem[gl.up_b..][..up_b.len() * 4].copy_from_slice(as_bytes(up_b));
                mem[gl.down_b..][..dn_b.len() * 4].copy_from_slice(as_bytes(dn_b));

                for (name, off, exp_k, exp_r) in [
                    (format!("v.blk.{il}.attn_qkv.weight"), gl.qkv_w, D_VIS, 3 * D_VIS),
                    (format!("v.blk.{il}.attn_out.weight"), gl.out_w, D_VIS, D_VIS),
                    (format!("v.blk.{il}.ffn_up.weight"), gl.up_w, D_VIS, FF_VIS),
                    (format!("v.blk.{il}.ffn_down.weight"), gl.down_w, FF_VIS, D_VIS),
                ] {
                    let (k, r, v) = read_f32_mat(g, &name)?;
                    assert_eq!((k, r), (exp_k, exp_r), "[tightfit-engine] shape of {name}");
                    pack_vis_wide(k, r, &v, &mut mem[off..][..wide_vis_bytes(k, r)]);
                }
            }
            mem[post_ln_w..][..post_w.len() * 4].copy_from_slice(as_bytes(&post_w));
            mem[post_ln_b..][..post_b.len() * 4].copy_from_slice(as_bytes(&post_b));
            let (k0, r0, v0) = read_f32_mat(g, "mm.0.weight")?;
            assert_eq!((k0, r0), (4 * D_VIS, 4 * D_VIS));
            pack_vis_wide(k0, r0, &v0, &mut mem[mm0_w..][..wide_vis_bytes(k0, r0)]);
            mem[mm0_bo..][..mm0_b.len() * 4].copy_from_slice(as_bytes(&mm0_b));
            let (k2, r2, v2) = read_f32_mat(g, "mm.2.weight")?;
            assert_eq!((k2, r2), (4 * D_VIS, D_LLM));
            pack_vis_wide(k2, r2, &v2, &mut mem[mm2_w..][..wide_vis_bytes(k2, r2)]);
            mem[mm2_bo..][..mm2_b.len() * 4].copy_from_slice(as_bytes(&mm2_b));
        }
        Ok(Self { locked, patch_w: pw_off, patch_b: pb_off, post_ln_w, post_ln_b, mm0_w, mm0_b: mm0_bo, mm2_w, mm2_b: mm2_bo, blocks: layers, bytes: cursor })
    }
}

/// Layout of scratch space inside the fast zone (`Engine::scratch()` or a temporary `Buf`) for ViT
pub struct VisLayout {
    pub n_pos: usize,
    pub n_pad64: usize,
    pub n_out: usize,
    pub res: usize,
    pub rope: usize,
    pub tx_1152: usize,
    pub row_1152: usize,
    pub qkv: usize,
    pub q_t: usize,
    pub k_pack: usize,
    pub v_pack: usize,
    pub up_row: usize,
    pub tx_ffn: usize,
    pub tx_m0: usize,
    pub mm_row: usize,
    pub tx_m2: usize,
    pub embds: usize,
    pub total: usize,
}

impl VisLayout {
    pub fn new(n_pos: usize) -> Self {
        let mut a = 0usize;
        let take = |a: &mut usize, n: usize| -> usize {
            let at = *a;
            *a += n.next_multiple_of(256);
            at
        };
        let n_pad64 = n_pos.next_multiple_of(64);
        let nw = n_pos.div_ceil(128);
        let n_out = n_pos / 4;
        let nw_out = n_out.div_ceil(128);
        let res = take(&mut a, n_pos * D_VIS * 4);
        let rope = take(&mut a, n_pos * D_HEAD * 4);
        let work0 = a;
        let tx_1152 = take(&mut a, nw * D_VIS * 128 * 2 + 4096);
        let row_1152 = take(&mut a, n_pos * D_VIS * 2 + 256);
        let work1 = a;

        // Attention branch (tx_1152 and row_1152 do not overlap qkv..v_pack)
        let qkv = take(&mut a, n_pos * 3 * D_VIS * 2 + 256);
        let q_t = take(&mut a, n_pad64 * D_VIS * 2 + 256);
        let k_pack = take(&mut a, n_pad64 * D_VIS * 2 + 256);
        let v_pack = take(&mut a, n_pad64 * D_VIS * 2 + 256);
        let end_att = a;

        // FFN branch (overlaps qkv..v_pack; tx_ffn does not overlap row_1152)
        a = work1;
        let up_row = take(&mut a, n_pos * FF_VIS * 2 + 256);
        let tx_ffn = take(&mut a, nw * FF_VIS * 128 * 2 + 4096);
        let end_ffn = a;

        // Merger branch (tx_m0 holds the 4*1152 input from post_ln, which reads row_1152!)
        a = work1;
        let tx_m0 = take(&mut a, nw_out * (4 * D_VIS) * 128 * 2 + 4096);
        let mm_row = take(&mut a, n_out * (4 * D_VIS) * 2 + 256);
        let tx_m2 = take(&mut a, nw_out * (4 * D_VIS) * 128 * 2 + 4096);
        let embds = take(&mut a, n_out * D_LLM * 4 + 256);
        let _keep_work0 = work0;
        let end_merge = a;

        Self { n_pos, n_pad64, n_out, res, rope, tx_1152, row_1152, qkv, q_t, k_pack, v_pack, up_row, tx_ffn, tx_m0, mm_row, tx_m2, embds, total: end_att.max(end_ffn).max(end_merge) }
    }
}

/// State of the layer-by-layer GPU run of one image (lets ViT be interrupted between layers)
pub struct VisGpuSession {
    vis: Arc<Vision>,
    pre: VisPreproc,
    lay: VisLayout,
    next_layer: usize,
    res_saved: Vec<f32>,
}

impl VisGpuSession {
    pub fn new(vis: Arc<Vision>, pre: VisPreproc) -> Self {
        let lay = VisLayout::new(pre.n_pos);
        Self { vis, pre, lay, next_layer: 0, res_saved: Vec::new() }
    }
    pub fn layer(&self) -> usize {
        self.next_layer
    }
    pub fn step_slice(&mut self, scratch_ptr: P, scratch_bytes: usize, yield_now: &dyn Fn() -> bool) -> Res<Option<EncodedImg>> {
        let g = self.vis.gpu.as_ref().ok_or("[tightfit-engine] GPU ViT is not initialized")?;
        if self.lay.total > scratch_bytes {
            return Err(format!("[tightfit-engine] scratch of {} B is too small for ViT ({} B)", scratch_bytes, self.lay.total));
        }
        let at = |off: usize| -> P { unsafe { scratch_ptr.cast::<u8>().add(off).cast() } };
        let res = at(self.lay.res);
        let rope = at(self.lay.rope);
        let tx_1152 = at(self.lay.tx_1152);
        let row_1152 = at(self.lay.row_1152);
        let n_pos = self.pre.n_pos as c_int;
        let n_pad64 = self.lay.n_pad64 as c_int;

        ck(unsafe { tf_copy(rope, self.pre.rope_tab.as_ptr().cast(), self.pre.rope_tab.len() * 4) })?;
        let mut pend_add: (P, P) = (std::ptr::null_mut(), std::ptr::null_mut());
        if self.next_layer == 0 {
            ck(unsafe { tf_copy(res, self.pre.pos_interp.as_ptr().cast(), self.pre.pos_interp.len() * 4) })?;
            ck(unsafe { tf_copy(tx_1152, self.pre.tx_patch.as_ptr().cast(), self.pre.tx_patch.len() * 2) })?;
            ck(unsafe { q4_vis_wide(g.at(g.patch_w), tx_1152, row_1152, 768, D_VIS as u32, n_pos) })?;
            pend_add = (row_1152, g.at(g.patch_b));
        } else {
            ck(unsafe { tf_copy(res, self.res_saved.as_ptr().cast(), self.res_saved.len() * 4) })?;
        }

        let qkv = at(self.lay.qkv);
        let q_t = at(self.lay.q_t);
        let k_pack = at(self.lay.k_pack);
        let v_pack = at(self.lay.v_pack);
        let up_row = at(self.lay.up_row);
        let tx_ffn = at(self.lay.tx_ffn);

        while self.next_layer < LAYERS {
            let b = &g.blocks[self.next_layer];
            unsafe {
                ck(q4_vis_add_ln(res, pend_add.0, pend_add.1, g.at(b.ln1_w), g.at(b.ln1_b), tx_1152, n_pos))?;
                ck(q4_vis_wide(g.at(b.qkv_w), tx_1152, qkv, D_VIS as u32, (3 * D_VIS) as u32, n_pos))?;
                ck(q4_vis_rope(qkv, g.at(b.qkv_b), rope, q_t, k_pack, v_pack, n_pos, n_pad64))?;
                ck(q4_vis_attn(q_t, k_pack, v_pack, tx_1152, n_pos, n_pad64))?;
                ck(q4_vis_wide(g.at(b.out_w), tx_1152, row_1152, D_VIS as u32, D_VIS as u32, n_pos))?;
                ck(q4_vis_add_ln(res, row_1152, g.at(b.out_b), g.at(b.ln2_w), g.at(b.ln2_b), tx_1152, n_pos))?;
                ck(q4_vis_wide(g.at(b.up_w), tx_1152, up_row, D_VIS as u32, FF_VIS as u32, n_pos))?;
                ck(q4_vis_gelu_tx(up_row, g.at(b.up_b), tx_ffn, FF_VIS as c_int, n_pos))?;
                ck(q4_vis_wide(g.at(b.down_w), tx_ffn, row_1152, FF_VIS as u32, D_VIS as u32, n_pos))?;
            }
            pend_add = (row_1152, g.at(b.down_b));
            self.next_layer += 1;
            if self.next_layer < LAYERS && yield_now() {
                let nb = &g.blocks[self.next_layer];
                unsafe {
                    ck(q4_vis_add_ln(res, pend_add.0, pend_add.1, g.at(nb.ln1_w), g.at(nb.ln1_b), tx_1152, n_pos))?;
                    ck(tf_sync())?;
                }
                self.res_saved.resize(self.pre.n_pos * D_VIS, 0.0);
                ck(unsafe { tf_copy(self.res_saved.as_mut_ptr().cast(), res, self.res_saved.len() * 4) })?;
                return Ok(None);
            }
        }

        let tx_m0 = at(self.lay.tx_m0);
        let mm_row = at(self.lay.mm_row);
        let tx_m2 = at(self.lay.tx_m2);
        let embds_p = at(self.lay.embds);
        let n_out = self.lay.n_out as c_int;
        unsafe {
            ck(q4_vis_add_post_ln(res, pend_add.0, pend_add.1, g.at(g.post_ln_w), g.at(g.post_ln_b), tx_m0, n_pos))?;
            ck(q4_vis_wide(g.at(g.mm0_w), tx_m0, mm_row, (4 * D_VIS) as u32, (4 * D_VIS) as u32, n_out))?;
            ck(q4_vis_gelu_tx(mm_row, g.at(g.mm0_b), tx_m2, (4 * D_VIS) as c_int, n_out))?;
            ck(q4_vis_wide(g.at(g.mm2_w), tx_m2, mm_row, (4 * D_VIS) as u32, D_LLM as u32, n_out))?;
            ck(q4_vis_bias_f32(mm_row, g.at(g.mm2_b), embds_p, D_LLM as c_int, n_out))?;
            ck(tf_sync())?;
        }
        let mut embds = vec![0f32; self.lay.n_out * D_LLM];
        ck(unsafe { tf_copy(embds.as_mut_ptr().cast(), embds_p, embds.len() * 4) })?;
        Ok(Some(EncodedImg { nx: self.pre.nx, ny: self.pre.ny, embds: Arc::new(embds), hash_tag: self.pre.hash_tag }))
    }
}

impl Vision {
    pub fn open(path: &str, max_tokens: usize) -> Res<Self> {
        let g = Gguf::open(path).map_err(|e| format!("[tightfit-engine] mmproj {path}: {e}"))?;
        let mut patch_w = read_f32_t(&g, "v.patch_embd.weight")?;
        if g.tensor("v.patch_embd.weight.1").is_some() {
            let w1 = read_f32_t(&g, "v.patch_embd.weight.1")?;
            for (a, b) in patch_w.iter_mut().zip(w1) {
                *a += b;
            }
        }
        let patch_b = read_f32_t(&g, "v.patch_embd.bias")?;
        let pos_t = g.tensor("v.position_embd.weight").ok_or("[tightfit-engine] no v.position_embd.weight")?;
        let n_pos_emb = pos_t.dims.get(1).copied().unwrap_or(2304);
        let n_side = (n_pos_emb as f64).sqrt().round() as usize;
        let pos_emb = read_f32_t(&g, "v.position_embd.weight")?;

        let mut sig_bytes = Vec::with_capacity(patch_b.len() * 4);
        for &v in &patch_b {
            sig_bytes.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        let mm2_b_sig = read_f32_t(&g, "mm.2.bias")?;
        for &v in &mm2_b_sig {
            sig_bytes.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        let proj_sig = fnv64(&sig_bytes);

        let force_cpu = tightfit_hip::config::var("TIGHTFIT_VIS_CPU").is_ok_and(|x| x == "1");
        if !force_cpu {
            let gv = GpuVis::load(&g, &patch_w, &patch_b)?;
            let total_bytes = gv.bytes + pos_emb.len() * 4;
            g.forget_cache();
            let empty_mat = MatW { ty: GgmlType::F32, k_pad: 0, raw: Vec::new() };
            return Ok(Self {
                patch_w: Vec::new(),
                patch_b: Vec::new(),
                pos_emb,
                n_side,
                blocks: Vec::new(),
                post_ln_w: Vec::new(),
                post_ln_b: Vec::new(),
                mm0_w: empty_mat.clone(),
                mm0_b: Vec::new(),
                mm2_w: empty_mat,
                mm2_b: Vec::new(),
                gpu: Some(gv),
                max_tokens: max_tokens.max(64),
                bytes: total_bytes,
                proj_sig,
            });
        }

        let mut blocks = Vec::with_capacity(LAYERS);
        let mut total_bytes = patch_w.len() * 4 + pos_emb.len() * 4;
        for il in 0..LAYERS {
            let b = BlockW {
                ln1_w: read_f32_t(&g, &format!("v.blk.{il}.ln1.weight"))?,
                ln1_b: read_f32_t(&g, &format!("v.blk.{il}.ln1.bias"))?,
                qkv_w: read_mat(&g, &format!("v.blk.{il}.attn_qkv.weight"))?,
                qkv_b: read_f32_t(&g, &format!("v.blk.{il}.attn_qkv.bias"))?,
                out_w: read_mat(&g, &format!("v.blk.{il}.attn_out.weight"))?,
                out_b: read_f32_t(&g, &format!("v.blk.{il}.attn_out.bias"))?,
                ln2_w: read_f32_t(&g, &format!("v.blk.{il}.ln2.weight"))?,
                ln2_b: read_f32_t(&g, &format!("v.blk.{il}.ln2.bias"))?,
                up_w: read_mat(&g, &format!("v.blk.{il}.ffn_up.weight"))?,
                up_b: read_f32_t(&g, &format!("v.blk.{il}.ffn_up.bias"))?,
                down_w: read_mat(&g, &format!("v.blk.{il}.ffn_down.weight"))?,
                down_b: read_f32_t(&g, &format!("v.blk.{il}.ffn_down.bias"))?,
            };
            total_bytes += b.qkv_w.raw.len() + b.out_w.raw.len() + b.up_w.raw.len() + b.down_w.raw.len();
            blocks.push(b);
        }
        let post_ln_w = read_f32_t(&g, "v.post_ln.weight")?;
        let post_ln_b = read_f32_t(&g, "v.post_ln.bias")?;
        let mm0_w = read_mat(&g, "mm.0.weight")?;
        let mm0_b = read_f32_t(&g, "mm.0.bias")?;
        let mm2_w = read_mat(&g, "mm.2.weight")?;
        let mm2_b = mm2_b_sig;
        total_bytes += mm0_w.raw.len() + mm2_w.raw.len();
        g.forget_cache();
        Ok(Self { patch_w, patch_b, pos_emb, n_side, blocks, post_ln_w, post_ln_b, mm0_w, mm0_b, mm2_w, mm2_b, gpu: None, max_tokens: max_tokens.max(64), bytes: total_bytes, proj_sig })
    }

    pub fn uses_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    pub fn encode_url(&self, url: &str, cache: &mut ImgCache) -> Res<EncodedImg> {
        let bytes = fetch_image_bytes(url)?;
        let sig = image_sig(&bytes) ^ ((self.max_tokens as u64) << 40) ^ self.proj_sig;
        if let Some(hit) = cache.get(sig) {
            return Ok(hit);
        }
        let enc = self.encode_bytes(&bytes, sig)?;
        cache.put(sig, enc.clone());
        Ok(enc)
    }

    /// Thread-safe image encoding: cache/dedup on the CPU, the heavy ViT through the given GPU scheduler or a standalone buffer
    pub fn encode_url_with<F>(&self, url: &str, cache: &Mutex<ImgCache>, gpu_exec: Option<&mut F>) -> Res<EncodedImg>
    where
        F: FnMut(VisPreproc) -> Res<EncodedImg>,
    {
        let bytes = fetch_image_bytes(url)?;
        let sig = image_sig(&bytes) ^ ((self.max_tokens as u64) << 40) ^ self.proj_sig;
        let waiter: Option<InflightImg>;
        let owner: Option<InflightImg>;
        {
            let mut c = cache.lock().unwrap();
            if let Some(hit) = c.get(sig) {
                return Ok(hit);
            }
            if let Some(w) = c.inflight.get(&sig) {
                waiter = Some(Arc::clone(w));
                owner = None;
            } else {
                let slot = Arc::new((Mutex::new(None), Condvar::new()));
                c.inflight.insert(sig, Arc::clone(&slot));
                waiter = None;
                owner = Some(slot);
            }
        }
        if let Some(w) = waiter {
            let (m, cv) = &*w;
            let mut g = m.lock().unwrap();
            while g.is_none() {
                g = cv.wait(g).unwrap();
            }
            return g.as_ref().unwrap().clone();
        }
        let res = match (gpu_exec, self.gpu.as_ref()) {
            (Some(exec), Some(_)) => self.preprocess(&bytes, sig).and_then(exec),
            _ => self.encode_bytes(&bytes, sig),
        };
        let slot = owner.unwrap();
        {
            let mut c = cache.lock().unwrap();
            c.inflight.remove(&sig);
            if let Ok(ref enc) = res {
                c.put(sig, enc.clone());
            }
        }
        {
            let (m, cv) = &*slot;
            *m.lock().unwrap() = Some(res.clone());
            cv.notify_all();
        }
        res
    }

    pub fn encode_url_shared(&self, url: &str, cache: &Mutex<ImgCache>) -> Res<EncodedImg> {
        self.encode_url_with::<fn(VisPreproc) -> Res<EncodedImg>>(url, cache, None)
    }

    /// Image preprocessing on the CPU (JPEG/PNG -> bicubic -> FP16 patches + 2D RoPE + pos_emb)
    pub fn preprocess(&self, bytes: &[u8], sig: u64) -> Res<VisPreproc> {
        let (rgb, w, h) = decode_rgb(bytes)?;
        let min_px = 64 * FACTOR * FACTOR;
        let max_px = self.max_tokens * FACTOR * FACTOR;
        let (rw, rh) = smart_resize(w, h, FACTOR, min_px, max_px);
        let resized = resize_bicubic(&rgb, w, h, rw, rh);
        let chw = normalize_chw(&resized, rw, rh);

        let npx = rw / PATCH;
        let npy = rh / PATCH;
        let nx = npx / MERGE;
        let ny = npy / MERGE;
        let n_pos = npx * npy;
        let nw = n_pos.div_ceil(128);
        let mut tx_patch = vec![0u16; nw * 768 * 128];
        let mut coords = Vec::with_capacity(n_pos);
        let mut ptr = 0usize;
        for ty in 0..ny {
            for tx in 0..nx {
                for dy in 0..MERGE {
                    for dx in 0..MERGE {
                        let py = ty * MERGE + dy;
                        let px = tx * MERGE + dx;
                        coords.push((py, px));
                        let (wv, wl) = (ptr >> 7, ptr & 127);
                        for c in 0..3 {
                            for ky in 0..PATCH {
                                let src_row = (c * rh + py * PATCH + ky) * rw + px * PATCH;
                                for kx in 0..PATCH {
                                    let k = (c * PATCH + ky) * PATCH + kx;
                                    tx_patch[((wv * 768 + k) * 128) + wl] = half(chw[src_row + kx]);
                                }
                            }
                        }
                        ptr += 1;
                    }
                }
            }
        }
        let pos_interp = interp_pos_emb(&self.pos_emb, self.n_side, npx, npy, nx, ny);
        let rope_tab = build_vit_rope(&coords);
        let hash_tag = -(((sig & 0x3fff_ffff) as i32) + 1);
        Ok(VisPreproc { nx, ny, n_pos, hash_tag, tx_patch, pos_interp, rope_tab })
    }

    pub fn encode_bytes(&self, bytes: &[u8], sig: u64) -> Res<EncodedImg> {
        if self.gpu.is_some() {
            let pre = self.preprocess(bytes, sig)?;
            let lay = VisLayout::new(pre.n_pos);
            let buf = Buf::new(lay.total)?;
            let ptr = buf.at(0, lay.total);
            // Standalone run (tests): no temporary Arc over a clone is needed, call by reference through a local helper
            return self.run_gpu_standalone(&pre, &lay, ptr);
        }
        self.encode_bytes_cpu(bytes, sig)
    }

    fn run_gpu_standalone(&self, pre: &VisPreproc, lay: &VisLayout, scratch_ptr: P) -> Res<EncodedImg> {
        let g = self.gpu.as_ref().unwrap();
        let at = |off: usize| -> P { unsafe { scratch_ptr.cast::<u8>().add(off).cast() } };
        let res = at(lay.res);
        let rope = at(lay.rope);
        let tx_1152 = at(lay.tx_1152);
        let row_1152 = at(lay.row_1152);
        let qkv = at(lay.qkv);
        let q_t = at(lay.q_t);
        let k_pack = at(lay.k_pack);
        let v_pack = at(lay.v_pack);
        let up_row = at(lay.up_row);
        let tx_ffn = at(lay.tx_ffn);
        let tx_m0 = at(lay.tx_m0);
        let mm_row = at(lay.mm_row);
        let tx_m2 = at(lay.tx_m2);
        let embds_p = at(lay.embds);
        let n_pos = pre.n_pos as c_int;
        let n_pad64 = lay.n_pad64 as c_int;
        let n_out = lay.n_out as c_int;
        unsafe {
            ck(tf_copy(rope, pre.rope_tab.as_ptr().cast(), pre.rope_tab.len() * 4))?;
            ck(tf_copy(res, pre.pos_interp.as_ptr().cast(), pre.pos_interp.len() * 4))?;
            ck(tf_copy(tx_1152, pre.tx_patch.as_ptr().cast(), pre.tx_patch.len() * 2))?;
            ck(q4_vis_wide(g.at(g.patch_w), tx_1152, row_1152, 768, D_VIS as u32, n_pos))?;
            let mut pend = (row_1152, g.at(g.patch_b));
            for b in &g.blocks {
                ck(q4_vis_add_ln(res, pend.0, pend.1, g.at(b.ln1_w), g.at(b.ln1_b), tx_1152, n_pos))?;
                ck(q4_vis_wide(g.at(b.qkv_w), tx_1152, qkv, D_VIS as u32, (3 * D_VIS) as u32, n_pos))?;
                ck(q4_vis_rope(qkv, g.at(b.qkv_b), rope, q_t, k_pack, v_pack, n_pos, n_pad64))?;
                ck(q4_vis_attn(q_t, k_pack, v_pack, tx_1152, n_pos, n_pad64))?;
                ck(q4_vis_wide(g.at(b.out_w), tx_1152, row_1152, D_VIS as u32, D_VIS as u32, n_pos))?;
                ck(q4_vis_add_ln(res, row_1152, g.at(b.out_b), g.at(b.ln2_w), g.at(b.ln2_b), tx_1152, n_pos))?;
                ck(q4_vis_wide(g.at(b.up_w), tx_1152, up_row, D_VIS as u32, FF_VIS as u32, n_pos))?;
                ck(q4_vis_gelu_tx(up_row, g.at(b.up_b), tx_ffn, FF_VIS as c_int, n_pos))?;
                ck(q4_vis_wide(g.at(b.down_w), tx_ffn, row_1152, FF_VIS as u32, D_VIS as u32, n_pos))?;
                pend = (row_1152, g.at(b.down_b));
            }
            ck(q4_vis_add_post_ln(res, pend.0, pend.1, g.at(g.post_ln_w), g.at(g.post_ln_b), tx_m0, n_pos))?;
            ck(q4_vis_wide(g.at(g.mm0_w), tx_m0, mm_row, (4 * D_VIS) as u32, (4 * D_VIS) as u32, n_out))?;
            ck(q4_vis_gelu_tx(mm_row, g.at(g.mm0_b), tx_m2, (4 * D_VIS) as c_int, n_out))?;
            ck(q4_vis_wide(g.at(g.mm2_w), tx_m2, mm_row, (4 * D_VIS) as u32, D_LLM as u32, n_out))?;
            ck(q4_vis_bias_f32(mm_row, g.at(g.mm2_b), embds_p, D_LLM as c_int, n_out))?;
            ck(tf_sync())?;
        }
        let mut embds = vec![0f32; lay.n_out * D_LLM];
        ck(unsafe { tf_copy(embds.as_mut_ptr().cast(), embds_p, embds.len() * 4) })?;
        Ok(EncodedImg { nx: pre.nx, ny: pre.ny, embds: Arc::new(embds), hash_tag: pre.hash_tag })
    }

    pub fn encode_bytes_cpu(&self, bytes: &[u8], sig: u64) -> Res<EncodedImg> {
        let (rgb, w, h) = decode_rgb(bytes)?;
        let min_px = 64 * FACTOR * FACTOR;
        let max_px = self.max_tokens * FACTOR * FACTOR;
        let (rw, rh) = smart_resize(w, h, FACTOR, min_px, max_px);
        let resized = resize_bicubic(&rgb, w, h, rw, rh);
        let chw = normalize_chw(&resized, rw, rh);

        let npx = rw / PATCH;
        let npy = rh / PATCH;
        let nx = npx / MERGE;
        let ny = npy / MERGE;
        let n_pos = npx * npy;

        // 1. 16x16 convolution and reordering into 2x2 merge order: (ty, tx, dy, dx)
        let mut patches = vec![0f32; n_pos * 768];
        let mut ptr = 0usize;
        for ty in 0..ny {
            for tx in 0..nx {
                for dy in 0..MERGE {
                    for dx in 0..MERGE {
                        let py = ty * MERGE + dy;
                        let px = tx * MERGE + dx;
                        let dst = &mut patches[ptr * 768..(ptr + 1) * 768];
                        for c in 0..3 {
                            for ky in 0..PATCH {
                                let src_row = (c * rh + py * PATCH + ky) * rw + px * PATCH;
                                let dst_row = (c * PATCH + ky) * PATCH;
                                dst[dst_row..dst_row + PATCH].copy_from_slice(&chw[src_row..src_row + PATCH]);
                            }
                        }
                        ptr += 1;
                    }
                }
            }
        }
        let mut x = vec![0f32; n_pos * D_VIS];
        mm_f32(&self.patch_w, &patches, &mut x, n_pos, D_VIS, 768, Some(&self.patch_b));

        // 2. Bilinear interpolation of position embeddings (align_corners=true) and 2D RoPE coordinates
        let pos_interp = interp_pos_emb(&self.pos_emb, self.n_side, npx, npy, nx, ny);
        for (a, b) in x.iter_mut().zip(pos_interp) {
            *a += b;
        }
        let mut coords = Vec::with_capacity(n_pos);
        for ty in 0..ny {
            for tx in 0..nx {
                for dy in 0..MERGE {
                    for dx in 0..MERGE {
                        coords.push((ty * MERGE + dy, tx * MERGE + dx));
                    }
                }
            }
        }
        let rope_tab = build_vit_rope(&coords);

        // 3. 27 ViT layers
        let mut norm = vec![0f32; n_pos * D_VIS];
        let mut qkv = vec![0f32; n_pos * 3 * D_VIS];
        let mut attn_out = vec![0f32; n_pos * D_VIS];
        let mut proj = vec![0f32; n_pos * D_VIS];
        let mut ffn = vec![0f32; n_pos * FF_VIS];

        for b in &self.blocks {
            layer_norm(&x, &b.ln1_w, &b.ln1_b, &mut norm, n_pos, D_VIS);
            mm_w(&b.qkv_w, &norm, &mut qkv, n_pos, 3 * D_VIS, D_VIS, Some(&b.qkv_b));
            apply_vit_rope(&mut qkv, &rope_tab, n_pos);
            attn_cpu(&qkv, &mut attn_out, n_pos, HEADS, D_HEAD);
            mm_w(&b.out_w, &attn_out, &mut proj, n_pos, D_VIS, D_VIS, Some(&b.out_b));
            for (dst, add) in x.iter_mut().zip(&proj) {
                *dst += *add;
            }

            layer_norm(&x, &b.ln2_w, &b.ln2_b, &mut norm, n_pos, D_VIS);
            mm_w(&b.up_w, &norm, &mut ffn, n_pos, FF_VIS, D_VIS, Some(&b.up_b));
            gelu_tanh(&mut ffn);
            mm_w(&b.down_w, &ffn, &mut proj, n_pos, D_VIS, FF_VIS, Some(&b.down_b));
            for (dst, add) in x.iter_mut().zip(&proj) {
                *dst += *add;
            }
        }

        // 4. Final norm + 2x2 merge (qwen3vl_merger)
        layer_norm(&x, &self.post_ln_w, &self.post_ln_b, &mut norm, n_pos, D_VIS);
        let n_out = n_pos / 4;
        let mut merged = vec![0f32; n_out * (4 * D_VIS)];
        mm_w(&self.mm0_w, &norm, &mut merged, n_out, 4 * D_VIS, 4 * D_VIS, Some(&self.mm0_b));
        gelu_tanh(&mut merged);
        let mut embds = vec![0f32; n_out * D_LLM];
        mm_w(&self.mm2_w, &merged, &mut embds, n_out, D_LLM, 4 * D_VIS, Some(&self.mm2_b));

        let hash_tag = -(((sig & 0x3fff_ffff) as i32) + 1);
        Ok(EncodedImg { nx, ny, embds: Arc::new(embds), hash_tag })
    }
}

/// Cache key of an image: cryptographic, so that one client cannot craft an image that collides with another's
fn image_sig(b: &[u8]) -> u64 {
    let h = crate::disk_cache::sha256_bytes(b);
    u64::from_le_bytes(h[..8].try_into().unwrap())
}

fn fnv64(b: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

pub fn fetch_image_bytes(url: &str) -> Res<Vec<u8>> {
    let u = url.trim();
    if let Some(rest) = u.strip_prefix("data:") {
        let (_, b64) = rest.split_once(";base64,").or_else(|| rest.split_once(',')).ok_or("[tightfit-engine] invalid image data URL")?;
        return decode_base64(b64);
    }
    if u.starts_with("http://") || u.starts_with("https://") {
        // Otherwise any client could make the server browse its local network (SSRF): enabled only explicitly
        if !tightfit_hip::config::var("TIGHTFIT_IMAGE_URL").is_ok_and(|x| x == "1") {
            return Err("[tightfit-engine] remote image URLs are disabled; send a data: URL (or set TIGHTFIT_IMAGE_URL=1)".into());
        }
        let out = Command::new("curl").args(["-fsSL", "--max-time", "15", "--max-filesize", "26214400", u]).output().map_err(|e| format!("[tightfit-engine] curl for image {u}: {e}"))?;
        if !out.status.success() {
            return Err(format!("[tightfit-engine] could not download image {u}"));
        }
        return Ok(out.stdout);
    }
    Err("[tightfit-engine] image_url must be data:image/...;base64,... or http(s)://...".into())
}

fn decode_base64(s: &str) -> Res<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut val = 0u32;
    let mut bits = 0i32;
    for b in s.bytes() {
        let d = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\n' | b'\r' | b' ' | b'\t' => continue,
            _ => return Err("[tightfit-engine] broken image base64".into()),
        };
        val = (val << 6) | d as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((val >> bits) as u8);
            val &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

#[cfg(vision_native)]
fn decode_rgb(bytes: &[u8]) -> Res<(Vec<u8>, usize, usize)> {
    let (mut w, mut h) = (0i32, 0i32);
    let len = i32::try_from(bytes.len()).map_err(|_| "[tightfit-engine] the image is too large")?;
    let p = unsafe { tf_vis_decode(bytes.as_ptr(), len, &mut w, &mut h) };
    if p.is_null() || w <= 0 || h <= 0 {
        return Err("[tightfit-engine] could not decode the image (JPEG/PNG/BMP/GIF are supported)".into());
    }
    let (wu, hu) = (w as usize, h as usize);
    let out = unsafe { std::slice::from_raw_parts(p, wu * hu * 3) }.to_vec();
    unsafe { tf_vis_free(p.cast()) };
    Ok((out, wu, hu))
}

#[cfg(not(vision_native))]
fn decode_rgb(_bytes: &[u8]) -> Res<(Vec<u8>, usize, usize)> {
    Err("[tightfit-engine] vision_native is available only on Linux".into())
}

/// Size choice on the 32x32 grid (Qwen3-VL smart_resize with round-half-to-even)
pub fn smart_resize(width: usize, height: usize, factor: usize, min_pixels: usize, max_pixels: usize) -> (usize, usize) {
    let h = height as f64;
    let w = width as f64;
    let f = factor as f64;
    let mut h_bar = ((h / f).round_ties_even() as usize).max(1) * factor;
    let mut w_bar = ((w / f).round_ties_even() as usize).max(1) * factor;
    if h_bar * w_bar > max_pixels {
        let beta = (h * w / max_pixels as f64).sqrt();
        h_bar = ((h / beta / f).floor() as usize).max(1) * factor;
        w_bar = ((w / beta / f).floor() as usize).max(1) * factor;
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        h_bar = ((h * beta / f).ceil() as usize).max(1) * factor;
        w_bar = ((w * beta / f).ceil() as usize).max(1) * factor;
    }
    (w_bar.max(factor), h_bar.max(factor))
}

fn bicubic_weight(mut x: f64) -> f64 {
    if x < 0.0 {
        x = -x;
    }
    const A: f64 = -0.5;
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

fn precompute_1d(in_sz: usize, out_sz: usize) -> (Vec<(usize, usize)>, Vec<f32>, usize) {
    let scale = in_sz as f64 / out_sz as f64;
    let fscale = scale.max(1.0);
    let support = 2.0 * fscale;
    let ksize = (support.ceil() as usize) * 2 + 1;
    let mut bounds = Vec::with_capacity(out_sz);
    let mut weights = vec![0f32; out_sz * ksize];
    for xx in 0..out_sz {
        let center = (xx as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5).floor() as isize).max(0) as usize;
        let xmax = (((center + support + 0.5).floor() as isize).min(in_sz as isize) as usize).saturating_sub(xmin);
        let mut sum = 0.0f64;
        for x in 0..xmax {
            let w = bicubic_weight(((x + xmin) as f64 - center + 0.5) / fscale);
            weights[xx * ksize + x] = w as f32;
            sum += w;
        }
        if sum != 0.0 {
            for x in 0..xmax {
                weights[xx * ksize + x] /= sum as f32;
            }
        }
        bounds.push((xmin, xmax));
    }
    (bounds, weights, ksize)
}

fn resize_bicubic(rgb: &[u8], in_w: usize, in_h: usize, out_w: usize, out_h: usize) -> Vec<u8> {
    if in_w == out_w && in_h == out_h {
        return rgb.to_vec();
    }
    let (bx, wx, kx) = precompute_1d(in_w, out_w);
    let (by, wy, ky) = precompute_1d(in_h, out_h);
    let mut tmp = vec![0f32; in_h * out_w * 3];
    for y in 0..in_h {
        for xx in 0..out_w {
            let (xmin, xmax) = bx[xx];
            let wr = &wx[xx * kx..];
            let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
            for x in 0..xmax {
                let p = (y * in_w + xmin + x) * 3;
                let w = wr[x];
                r += rgb[p] as f32 * w;
                g += rgb[p + 1] as f32 * w;
                b += rgb[p + 2] as f32 * w;
            }
            let d = (y * out_w + xx) * 3;
            (tmp[d], tmp[d + 1], tmp[d + 2]) = (r, g, b);
        }
    }
    let mut out = vec![0u8; out_w * out_h * 3];
    for yy in 0..out_h {
        let (ymin, ymax) = by[yy];
        let wr = &wy[yy * ky..];
        for x in 0..out_w {
            let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
            for y in 0..ymax {
                let p = ((ymin + y) * out_w + x) * 3;
                let w = wr[y];
                r += tmp[p] * w;
                g += tmp[p + 1] * w;
                b += tmp[p + 2] * w;
            }
            let d = (yy * out_w + x) * 3;
            out[d] = r.round().clamp(0.0, 255.0) as u8;
            out[d + 1] = g.round().clamp(0.0, 255.0) as u8;
            out[d + 2] = b.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn normalize_chw(rgb: &[u8], w: usize, h: usize) -> Vec<f32> {
    let hw = w * h;
    let mut out = vec![0f32; 3 * hw];
    for i in 0..hw {
        for c in 0..3 {
            out[c * hw + i] = (rgb[i * 3 + c] as f32 / 255.0 - IMG_MEAN[c]) / IMG_STD[c];
        }
    }
    out
}

fn interp_pos_emb(src: &[f32], n_side: usize, npx: usize, npy: usize, nx: usize, ny: usize) -> Vec<f32> {
    let mut out = vec![0f32; npx * npy * D_VIS];
    let mut ptr = 0usize;
    for ty in 0..ny {
        for tx in 0..nx {
            for dy in 0..MERGE {
                for dx in 0..MERGE {
                    let y = ty * MERGE + dy;
                    let x = tx * MERGE + dx;
                    let ys = if npy > 1 { y as f32 * (n_side - 1) as f32 / (npy - 1) as f32 } else { 0.0 };
                    let xs = if npx > 1 { x as f32 * (n_side - 1) as f32 / (npx - 1) as f32 } else { 0.0 };
                    let y0 = (ys.floor() as usize).min(n_side - 1);
                    let x0 = (xs.floor() as usize).min(n_side - 1);
                    let y1 = (y0 + 1).min(n_side - 1);
                    let x1 = (x0 + 1).min(n_side - 1);
                    let wy = ys - y0 as f32;
                    let wx = xs - x0 as f32;
                    let (w00, w01, w10, w11) = ((1.0 - wy) * (1.0 - wx), (1.0 - wy) * wx, wy * (1.0 - wx), wy * wx);
                    let p00 = &src[(y0 * n_side + x0) * D_VIS..];
                    let p01 = &src[(y0 * n_side + x1) * D_VIS..];
                    let p10 = &src[(y1 * n_side + x0) * D_VIS..];
                    let p11 = &src[(y1 * n_side + x1) * D_VIS..];
                    let dst = &mut out[ptr * D_VIS..(ptr + 1) * D_VIS];
                    for c in 0..D_VIS {
                        dst[c] = p00[c] * w00 + p01[c] * w01 + p10[c] * w10 + p11[c] * w11;
                    }
                    ptr += 1;
                }
            }
        }
    }
    out
}

fn build_vit_rope(coords: &[(usize, usize)]) -> Vec<f32> {
    let n_dims = D_HEAD / 2; // 36
    let half = n_dims / 2; // 18 (sections = [18, 18])
    let freqs: Vec<f64> = (0..half).map(|i| 10000.0f64.powf(-(i as f64) / half as f64)).collect();
    let mut tab = vec![0f32; coords.len() * 2 * n_dims];
    for (p, &(y, x)) in coords.iter().enumerate() {
        let r = &mut tab[p * 2 * n_dims..(p + 1) * 2 * n_dims];
        for i in 0..half {
            let (sy, cy) = (y as f64 * freqs[i]).sin_cos();
            let (sx, cx) = (x as f64 * freqs[i]).sin_cos();
            r[i] = cy as f32;
            r[n_dims + i] = sy as f32;
            r[half + i] = cx as f32;
            r[n_dims + half + i] = sx as f32;
        }
    }
    tab
}

fn apply_vit_rope(qkv: &mut [f32], tab: &[f32], n_pos: usize) {
    let n_dims = D_HEAD / 2; // 36
    for p in 0..n_pos {
        let r = &tab[p * 2 * n_dims..];
        let tok = &mut qkv[p * 3 * D_VIS..];
        // Q (0..D_VIS) and K (D_VIS..2*D_VIS)
        for base in [0usize, D_VIS] {
            for h in 0..HEADS {
                let head = &mut tok[base + h * D_HEAD..base + (h + 1) * D_HEAD];
                for i in 0..n_dims {
                    let (c, s) = (r[i], r[n_dims + i]);
                    let (x0, x1) = (head[i], head[i + n_dims]);
                    head[i] = x0 * c - x1 * s;
                    head[i + n_dims] = x0 * s + x1 * c;
                }
            }
        }
    }
}

fn layer_norm(x: &[f32], w: &[f32], b: &[f32], out: &mut [f32], n_pos: usize, dim: usize) {
    for t in 0..n_pos {
        let src = &x[t * dim..(t + 1) * dim];
        let dst = &mut out[t * dim..(t + 1) * dim];
        let mean = src.iter().sum::<f32>() / dim as f32;
        let var = src
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            / dim as f32;
        let inv = 1.0 / (var + EPS).sqrt();
        for i in 0..dim {
            dst[i] = (src[i] - mean) * inv * w[i] + b[i];
        }
    }
}

#[cfg(vision_native)]
fn gelu_tanh(v: &mut [f32]) {
    unsafe { tf_vis_gelu_tanh(v.as_mut_ptr(), v.len() as i32) };
}
#[cfg(not(vision_native))]
fn gelu_tanh(v: &mut [f32]) {
    let k = (2.0f32 / std::f32::consts::PI).sqrt();
    for x in v {
        let z = *x;
        *x = 0.5 * z * (1.0 + (k * (z + 0.044715 * z * z * z)).tanh());
    }
}

#[cfg(vision_native)]
fn mm_f32(w: &[f32], x: &[f32], y: &mut [f32], m: usize, n: usize, k: usize, bias: Option<&[f32]>) {
    unsafe { tf_vis_mm_f32(w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), m as i32, n as i32, k as i32, bias.map_or(std::ptr::null(), |b| b.as_ptr())) };
}
#[cfg(not(vision_native))]
fn mm_f32(w: &[f32], x: &[f32], y: &mut [f32], m: usize, n: usize, k: usize, bias: Option<&[f32]>) {
    for i in 0..m {
        for j in 0..n {
            let mut s = bias.map_or(0.0, |b| b[j]);
            for l in 0..k {
                s += w[j * k + l] * x[i * k + l];
            }
            y[i * n + j] = s;
        }
    }
}

#[cfg(vision_native)]
fn mm_w(w: &MatW, x: &[f32], y: &mut [f32], m: usize, n: usize, k: usize, bias: Option<&[f32]>) {
    let bp = bias.map_or(std::ptr::null(), |b| b.as_ptr());
    unsafe {
        match w.ty {
            GgmlType::Q8_0 => tf_vis_mm_q8_0(w.raw.as_ptr().cast(), x.as_ptr(), y.as_mut_ptr(), m as i32, n as i32, k as i32, w.k_pad as i32, bp),
            GgmlType::BF16 => tf_vis_mm_bf16(w.raw.as_ptr().cast(), x.as_ptr(), y.as_mut_ptr(), m as i32, n as i32, k as i32, bp),
            GgmlType::F16 => tf_vis_mm_f16(w.raw.as_ptr().cast(), x.as_ptr(), y.as_mut_ptr(), m as i32, n as i32, k as i32, bp),
            GgmlType::F32 => tf_vis_mm_f32(w.raw.as_ptr().cast(), x.as_ptr(), y.as_mut_ptr(), m as i32, n as i32, k as i32, bp),
            _ => unreachable!(),
        }
    }
}
#[cfg(not(vision_native))]
fn mm_w(_w: &MatW, _x: &[f32], _y: &mut [f32], _m: usize, _n: usize, _k: usize, _bias: Option<&[f32]>) {}

#[cfg(vision_native)]
fn attn_cpu(qkv: &[f32], out: &mut [f32], n_pos: usize, n_head: usize, d_head: usize) {
    unsafe { tf_vis_attn(qkv.as_ptr(), out.as_mut_ptr(), n_pos as i32, n_head as i32, d_head as i32) };
}
#[cfg(not(vision_native))]
fn attn_cpu(_qkv: &[f32], _out: &mut [f32], _n_pos: usize, _n_head: usize, _d_head: usize) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_image_urls_are_off_by_default() {
        for u in ["http://127.0.0.1:1/a.png", "https://example.invalid/a.png"] {
            assert!(fetch_image_bytes(u).unwrap_err().contains("disabled"), "{u}");
        }
        assert_eq!(fetch_image_bytes("data:image/png;base64,aGk=").unwrap(), b"hi");
    }

    #[test]
    fn resize_is_multiple_of_32() {
        let (w, h) = smart_resize(1280, 960, FACTOR, 64 * 1024, 1024 * 1024);
        assert_eq!((w % 32, h % 32), (0, 0));
        assert!(w * h <= 1024 * 1024 && w * h >= 64 * 1024);
    }

    #[test]
    fn base64_decodes() {
        let b = decode_base64("SGVsbG8=").unwrap();
        assert_eq!(b, b"Hello");
    }

    #[cfg(vision_native)]
    #[test]
    fn q8_matmul_matches_reference() {
        for (m, n, k) in [(9usize, 7usize, 64usize), (5, 5, 48), (1, 3, 64)] {
            let k_pad = k.next_multiple_of(32);
            let mut w_f32 = vec![0f32; n * k];
            let mut w_bf16 = Vec::with_capacity(n * k * 2);
            for (idx, v) in w_f32.iter_mut().enumerate() {
                let f = ((idx * 37 % 101) as f32 - 50.0) * 0.02;
                let u = ((f.to_bits() >> 16) as u16).to_le_bytes();
                *v = f32::from_bits((u16::from_le_bytes(u) as u32) << 16);
                w_bf16.extend_from_slice(&u);
            }
            let x: Vec<f32> = (0..m * k).map(|i| ((i * 19 % 89) as f32 - 44.0) * 0.03).collect();
            let bias: Vec<f32> = (0..n).map(|i| (i as f32 - 2.0) * 0.1).collect();
            let w_mat = MatW { ty: GgmlType::Q8_0, k_pad, raw: bf16_to_q8_0(&w_bf16, k, k_pad) };
            let mut y_q8 = vec![0f32; m * n];
            mm_w(&w_mat, &x, &mut y_q8, m, n, k, Some(&bias));
            // Also check the 1x1 path row by row for m=1 and the 2x4 path (at n+1)
            for i in 0..m {
                let mut y_row = vec![0f32; n];
                mm_w(&w_mat, &x[i * k..(i + 1) * k], &mut y_row, 1, n, k, Some(&bias));
                for j in 0..n {
                    assert!((y_q8[i * n + j] - y_row[j]).abs() < 1e-4, "batch vs single mismatch m={m} n={n} k={k} ({i},{j}): {} vs {}", y_q8[i * n + j], y_row[j]);
                    let mut ref_v = bias[j];
                    for l in 0..k {
                        ref_v += w_f32[j * k + l] * x[i * k + l];
                    }
                    assert!((y_q8[i * n + j] - ref_v).abs() < 0.12, "m={m} n={n} k={k} ({i},{j}): {} vs {ref_v}", y_q8[i * n + j]);
                }
            }
        }
    }

    #[cfg(vision_native)]
    #[test]
    fn fast_gelu_and_attn_match_reference() {
        let mut g: Vec<f32> = (-200..=200).map(|i| i as f32 * 0.03).collect();
        let ref_g: Vec<f32> = g.iter().map(|&z| 0.5 * z * (1.0 + ((2.0f32 / std::f32::consts::PI).sqrt() * (z + 0.044715 * z * z * z)).tanh())).collect();
        gelu_tanh(&mut g);
        for (a, b) in g.iter().zip(&ref_g) {
            assert!((a - b).abs() < 1e-4, "gelu {a} vs {b}");
        }
        let (n_pos, n_head, d_head) = (17usize, 4usize, 72usize);
        let embd = n_head * d_head;
        let qkv: Vec<f32> = (0..n_pos * 3 * embd).map(|i| ((i * 29 % 97) as f32 - 48.0) * 0.02).collect();
        let mut out_fast = vec![0f32; n_pos * embd];
        attn_cpu(&qkv, &mut out_fast, n_pos, n_head, d_head);
        let scale = 1.0 / (d_head as f32).sqrt();
        for h in 0..n_head {
            for iq in 0..n_pos {
                let q = &qkv[iq * 3 * embd + h * d_head..];
                let mut sc = vec![0f32; n_pos];
                let mut mx = f32::NEG_INFINITY;
                for ik in 0..n_pos {
                    let k = &qkv[ik * 3 * embd + embd + h * d_head..];
                    let d: f32 = (0..d_head).map(|j| q[j] * k[j]).sum::<f32>() * scale;
                    sc[ik] = d;
                    mx = mx.max(d);
                }
                let sum: f32 = sc.iter().map(|&x| (x - mx).exp()).sum();
                for j in 0..d_head {
                    let mut ref_v = 0.0f32;
                    for ik in 0..n_pos {
                        ref_v += ((sc[ik] - mx).exp() / sum) * qkv[ik * 3 * embd + 2 * embd + h * d_head + j];
                    }
                    let got = out_fast[iq * embd + h * d_head + j];
                    assert!((got - ref_v).abs() < 1e-4, "attn h={h} iq={iq} j={j}: {got} vs {ref_v}");
                }
            }
        }
    }

    #[cfg(vision_native)]
    #[test]
    #[ignore = "needs a Vega GPU: run with --include-ignored on the device"]
    fn gpu_vit_layers_match_reference() {
        let n_pos = 144usize;
        let lay = VisLayout::new(n_pos);
        let det = |i: usize, sc: f32| -> f32 {
            let mut x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let u = ((x ^ (x >> 31)) & 0xffff) as f32 / 32768.0 - 1.0;
            u * sc
        };

        let x0: Vec<f32> = (0..n_pos * D_VIS).map(|i| det(i, 1.0)).collect();
        let coords: Vec<(usize, usize)> = (0..n_pos).map(|i| (i / 12, i % 12)).collect();
        let rope_tab = build_vit_rope(&coords);
        let ln1_w: Vec<f32> = (0..D_VIS).map(|i| 1.0 + det(i + 1, 0.2)).collect();
        let ln1_b: Vec<f32> = (0..D_VIS).map(|i| det(i + 5, 0.2)).collect();
        let qkv_w: Vec<f32> = (0..(3 * D_VIS) * D_VIS).map(|i| det(i + 100, 0.05)).collect();
        let qkv_b: Vec<f32> = (0..3 * D_VIS).map(|i| det(i + 7, 0.2)).collect();
        let out_w: Vec<f32> = (0..D_VIS * D_VIS).map(|i| det(i + 200, 0.05)).collect();
        let out_b: Vec<f32> = (0..D_VIS).map(|i| det(i + 13, 0.2)).collect();
        let ln2_w: Vec<f32> = (0..D_VIS).map(|i| 1.0 + det(i + 300, 0.2)).collect();
        let ln2_b: Vec<f32> = (0..D_VIS).map(|i| det(i + 17, 0.2)).collect();
        let up_w: Vec<f32> = (0..FF_VIS * D_VIS).map(|i| det(i + 400, 0.05)).collect();
        let up_b: Vec<f32> = (0..FF_VIS).map(|i| det(i + 23, 0.2)).collect();
        let dn_w: Vec<f32> = (0..D_VIS * FF_VIS).map(|i| det(i + 500, 0.03)).collect();
        let dn_b: Vec<f32> = (0..D_VIS).map(|i| det(i + 31, 0.2)).collect();
        let post_w: Vec<f32> = (0..D_VIS).map(|i| 1.0 + det(i + 600, 0.2)).collect();
        let post_b: Vec<f32> = (0..D_VIS).map(|i| det(i + 37, 0.2)).collect();
        let mm0_w: Vec<f32> = (0..(4 * D_VIS) * (4 * D_VIS)).map(|i| det(i + 700, 0.02)).collect();
        let mm0_b: Vec<f32> = (0..4 * D_VIS).map(|i| det(i + 43, 0.2)).collect();
        let mm2_w: Vec<f32> = (0..D_LLM * (4 * D_VIS)).map(|i| det(i + 800, 0.02)).collect();
        let mm2_b: Vec<f32> = (0..D_LLM).map(|i| det(i + 53, 0.2)).collect();

        // Reference on the CPU (f32)
        let mut x_ref = x0.clone();
        let mut norm = vec![0f32; n_pos * D_VIS];
        let mut qkv = vec![0f32; n_pos * 3 * D_VIS];
        let mut att = vec![0f32; n_pos * D_VIS];
        let mut proj = vec![0f32; n_pos * D_VIS];
        let mut ffn = vec![0f32; n_pos * FF_VIS];
        layer_norm(&x_ref, &ln1_w, &ln1_b, &mut norm, n_pos, D_VIS);
        mm_f32(&qkv_w, &norm, &mut qkv, n_pos, 3 * D_VIS, D_VIS, Some(&qkv_b));
        apply_vit_rope(&mut qkv, &rope_tab, n_pos);
        attn_cpu(&qkv, &mut att, n_pos, HEADS, D_HEAD);
        mm_f32(&out_w, &att, &mut proj, n_pos, D_VIS, D_VIS, Some(&out_b));
        for (d, a) in x_ref.iter_mut().zip(&proj) {
            *d += *a;
        }
        layer_norm(&x_ref, &ln2_w, &ln2_b, &mut norm, n_pos, D_VIS);
        mm_f32(&up_w, &norm, &mut ffn, n_pos, FF_VIS, D_VIS, Some(&up_b));
        gelu_tanh(&mut ffn);
        mm_f32(&dn_w, &ffn, &mut proj, n_pos, D_VIS, FF_VIS, Some(&dn_b));
        for (d, a) in x_ref.iter_mut().zip(&proj) {
            *d += *a;
        }
        layer_norm(&x_ref, &post_w, &post_b, &mut norm, n_pos, D_VIS);
        let n_out = n_pos / 4;
        let mut merged = vec![0f32; n_out * 4 * D_VIS];
        mm_f32(&mm0_w, &norm, &mut merged, n_out, 4 * D_VIS, 4 * D_VIS, Some(&mm0_b));
        gelu_tanh(&mut merged);
        let mut emb_ref = vec![0f32; n_out * D_LLM];
        mm_f32(&mm2_w, &merged, &mut emb_ref, n_out, D_LLM, 4 * D_VIS, Some(&mm2_b));

        // Pack the weights into Locked and run the GPU kernels
        let mut c = 256usize;
        let mut al = |n: usize| {
            let a = c;
            c += n.next_multiple_of(256);
            a
        };
        let o_l1w = al(D_VIS * 4);
        let o_l1b = al(D_VIS * 4);
        let o_qkv_w = al(wide_vis_bytes(D_VIS, 3 * D_VIS));
        let o_qkv_b = al(3 * D_VIS * 4);
        let o_out_w = al(wide_vis_bytes(D_VIS, D_VIS));
        let o_out_b = al(D_VIS * 4);
        let o_l2w = al(D_VIS * 4);
        let o_l2b = al(D_VIS * 4);
        let o_up_w = al(wide_vis_bytes(D_VIS, FF_VIS));
        let o_up_b = al(FF_VIS * 4);
        let o_dn_w = al(wide_vis_bytes(FF_VIS, D_VIS));
        let o_dn_b = al(D_VIS * 4);
        let o_pw = al(D_VIS * 4);
        let o_pb = al(D_VIS * 4);
        let o_m0w = al(wide_vis_bytes(4 * D_VIS, 4 * D_VIS));
        let o_m0b = al(4 * D_VIS * 4);
        let o_m2w = al(wide_vis_bytes(4 * D_VIS, D_LLM));
        let o_m2b = al(D_LLM * 4);

        let mut locked = Locked::new(c).unwrap();
        {
            let m = locked.bytes();
            m[o_l1w..][..D_VIS * 4].copy_from_slice(as_bytes(&ln1_w));
            m[o_l1b..][..D_VIS * 4].copy_from_slice(as_bytes(&ln1_b));
            pack_vis_wide(D_VIS, 3 * D_VIS, &qkv_w, &mut m[o_qkv_w..][..wide_vis_bytes(D_VIS, 3 * D_VIS)]);
            m[o_qkv_b..][..3 * D_VIS * 4].copy_from_slice(as_bytes(&qkv_b));
            pack_vis_wide(D_VIS, D_VIS, &out_w, &mut m[o_out_w..][..wide_vis_bytes(D_VIS, D_VIS)]);
            m[o_out_b..][..D_VIS * 4].copy_from_slice(as_bytes(&out_b));
            m[o_l2w..][..D_VIS * 4].copy_from_slice(as_bytes(&ln2_w));
            m[o_l2b..][..D_VIS * 4].copy_from_slice(as_bytes(&ln2_b));
            pack_vis_wide(D_VIS, FF_VIS, &up_w, &mut m[o_up_w..][..wide_vis_bytes(D_VIS, FF_VIS)]);
            m[o_up_b..][..FF_VIS * 4].copy_from_slice(as_bytes(&up_b));
            pack_vis_wide(FF_VIS, D_VIS, &dn_w, &mut m[o_dn_w..][..wide_vis_bytes(FF_VIS, D_VIS)]);
            m[o_dn_b..][..D_VIS * 4].copy_from_slice(as_bytes(&dn_b));
            m[o_pw..][..D_VIS * 4].copy_from_slice(as_bytes(&post_w));
            m[o_pb..][..D_VIS * 4].copy_from_slice(as_bytes(&post_b));
            pack_vis_wide(4 * D_VIS, 4 * D_VIS, &mm0_w, &mut m[o_m0w..][..wide_vis_bytes(4 * D_VIS, 4 * D_VIS)]);
            m[o_m0b..][..4 * D_VIS * 4].copy_from_slice(as_bytes(&mm0_b));
            pack_vis_wide(4 * D_VIS, D_LLM, &mm2_w, &mut m[o_m2w..][..wide_vis_bytes(4 * D_VIS, D_LLM)]);
            m[o_m2b..][..D_LLM * 4].copy_from_slice(as_bytes(&mm2_b));
        }

        let buf = Buf::new(lay.total).unwrap();
        let sc = buf.at(0, lay.total);
        let at = |off: usize| -> P { unsafe { sc.cast::<u8>().add(off).cast() } };
        let res = at(lay.res);
        let rope = at(lay.rope);
        let tx1 = at(lay.tx_1152);
        let row1 = at(lay.row_1152);
        let qkv_p = at(lay.qkv);
        let qt_p = at(lay.q_t);
        let kp_p = at(lay.k_pack);
        let vp_p = at(lay.v_pack);
        let upr = at(lay.up_row);
        let txf = at(lay.tx_ffn);
        let txm0 = at(lay.tx_m0);
        let mmr = at(lay.mm_row);
        let txm2 = at(lay.tx_m2);
        let em_p = at(lay.embds);
        let (np, np64, no) = (n_pos as c_int, lay.n_pad64 as c_int, n_out as c_int);
        unsafe {
            ck(tf_copy(res, x0.as_ptr().cast(), x0.len() * 4)).unwrap();
            ck(tf_copy(rope, rope_tab.as_ptr().cast(), rope_tab.len() * 4)).unwrap();
            ck(q4_vis_add_ln(res, std::ptr::null_mut(), std::ptr::null_mut(), locked.at(o_l1w), locked.at(o_l1b), tx1, np)).unwrap();
            ck(q4_vis_wide(locked.at(o_qkv_w), tx1, qkv_p, D_VIS as u32, (3 * D_VIS) as u32, np)).unwrap();
            ck(q4_vis_rope(qkv_p, locked.at(o_qkv_b), rope, qt_p, kp_p, vp_p, np, np64)).unwrap();
            ck(q4_vis_attn(qt_p, kp_p, vp_p, tx1, np, np64)).unwrap();
            ck(q4_vis_wide(locked.at(o_out_w), tx1, row1, D_VIS as u32, D_VIS as u32, np)).unwrap();
            ck(q4_vis_add_ln(res, row1, locked.at(o_out_b), locked.at(o_l2w), locked.at(o_l2b), tx1, np)).unwrap();
            ck(q4_vis_wide(locked.at(o_up_w), tx1, upr, D_VIS as u32, FF_VIS as u32, np)).unwrap();
            ck(q4_vis_gelu_tx(upr, locked.at(o_up_b), txf, FF_VIS as c_int, np)).unwrap();
            ck(q4_vis_wide(locked.at(o_dn_w), txf, row1, FF_VIS as u32, D_VIS as u32, np)).unwrap();
            ck(q4_vis_add_post_ln(res, row1, locked.at(o_dn_b), locked.at(o_pw), locked.at(o_pb), txm0, np)).unwrap();
            ck(q4_vis_wide(locked.at(o_m0w), txm0, mmr, (4 * D_VIS) as u32, (4 * D_VIS) as u32, no)).unwrap();
            ck(q4_vis_gelu_tx(mmr, locked.at(o_m0b), txm2, (4 * D_VIS) as c_int, no)).unwrap();
            ck(q4_vis_wide(locked.at(o_m2w), txm2, mmr, (4 * D_VIS) as u32, D_LLM as u32, no)).unwrap();
            ck(q4_vis_bias_f32(mmr, locked.at(o_m2b), em_p, D_LLM as c_int, no)).unwrap();
            ck(tf_sync()).unwrap();
        }
        let mut x_gpu = vec![0f32; x_ref.len()];
        let mut emb_gpu = vec![0f32; emb_ref.len()];
        unsafe {
            ck(tf_copy(x_gpu.as_mut_ptr().cast(), res, x_gpu.len() * 4)).unwrap();
            ck(tf_copy(emb_gpu.as_mut_ptr().cast(), em_p, emb_gpu.len() * 4)).unwrap();
        }
        let cos = |a: &[f32], b: &[f32]| -> f64 {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b) {
                dot += x as f64 * y as f64;
                na += x as f64 * x as f64;
                nb += y as f64 * y as f64;
            }
            dot / (na.sqrt() * nb.sqrt() + 1e-12)
        };
        let max_x = x_ref.iter().zip(&x_gpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_e = emb_ref.iter().zip(&emb_gpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let (cx, ce) = (cos(&x_ref, &x_gpu), cos(&emb_ref, &emb_gpu));
        println!("GPU vs F32: max_x={max_x:.5} (cos={cx:.6}), max_e={max_e:.5} (cos={ce:.6})");
        assert!(max_x < 0.12 && cx > 0.9995, "GPU layer mismatch max_x={max_x} cos={cx}");
        assert!(max_e < 0.08 && ce > 0.9995, "GPU merger mismatch max_e={max_e} cos={ce}");
    }

    #[cfg(vision_native)]
    #[test]
    #[ignore]
    fn profile_vit_588() {
        let p = "/w/models/qwen4-gsq/mmproj-Qwen4-35B-A3B-BF16.gguf";
        let t0 = std::time::Instant::now();
        let v = Vision::open(p, 1024).unwrap();
        println!("open (gpu={}): {:.2}s", v.uses_gpu(), t0.elapsed().as_secs_f64());
        let n_pos = 2352usize; // 588 merged tokens
        let coords: Vec<(usize, usize)> = (0..n_pos).map(|i| (i / 48, i % 48)).collect();
        let pre = VisPreproc { nx: 24, ny: 24, n_pos, hash_tag: -1, tx_patch: vec![0u16; n_pos.div_ceil(128) * 768 * 128], pos_interp: vec![0.1f32; n_pos * D_VIS], rope_tab: build_vit_rope(&coords) };
        if v.uses_gpu() {
            let lay = VisLayout::new(n_pos);
            let buf = Buf::new(lay.total).unwrap();
            // Warm-up + per-kernel profile
            let _ = v.run_gpu_standalone(&pre, &lay, buf.at(0, lay.total)).unwrap();
            tightfit_hip::profile(true).unwrap();
            let t_all = std::time::Instant::now();
            let _ = v.run_gpu_standalone(&pre, &lay, buf.at(0, lay.total)).unwrap();
            let dt = t_all.elapsed().as_secs_f64();
            tightfit_hip::profile(false).unwrap();
            println!("GPU ViT 588 (2352 patches): {dt:.3} s");
            for (ms, cnt, name) in tightfit_hip::profile_report() {
                println!("  {ms:8.2} ms  {cnt:4}x  {name}");
            }
            return;
        }
        let x = vec![0.1f32; n_pos * D_VIS];
        let mut norm = vec![0f32; n_pos * D_VIS];
        let mut qkv = vec![0f32; n_pos * 3 * D_VIS];
        let mut attn_out = vec![0f32; n_pos * D_VIS];
        let mut proj = vec![0f32; n_pos * D_VIS];
        let mut ffn = vec![0f32; n_pos * FF_VIS];
        let (mut t_ln, mut t_qkv, mut t_rope, mut t_attn, mut t_out, mut t_up, mut t_gelu, mut t_dn) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let t_all = std::time::Instant::now();
        for b in &v.blocks {
            let t = std::time::Instant::now();
            layer_norm(&x, &b.ln1_w, &b.ln1_b, &mut norm, n_pos, D_VIS);
            t_ln += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            mm_w(&b.qkv_w, &norm, &mut qkv, n_pos, 3 * D_VIS, D_VIS, Some(&b.qkv_b));
            t_qkv += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            apply_vit_rope(&mut qkv, &pre.rope_tab, n_pos);
            t_rope += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            attn_cpu(&qkv, &mut attn_out, n_pos, HEADS, D_HEAD);
            t_attn += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            mm_w(&b.out_w, &attn_out, &mut proj, n_pos, D_VIS, D_VIS, Some(&b.out_b));
            t_out += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            layer_norm(&x, &b.ln2_w, &b.ln2_b, &mut norm, n_pos, D_VIS);
            t_ln += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            mm_w(&b.up_w, &norm, &mut ffn, n_pos, FF_VIS, D_VIS, Some(&b.up_b));
            t_up += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            gelu_tanh(&mut ffn);
            t_gelu += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            mm_w(&b.down_w, &ffn, &mut proj, n_pos, D_VIS, FF_VIS, Some(&b.down_b));
            t_dn += t.elapsed().as_secs_f64();
        }
        println!("total={:.2}s | ln={t_ln:.2} qkv={t_qkv:.2} rope={t_rope:.2} attn={t_attn:.2} out={t_out:.2} up={t_up:.2} gelu={t_gelu:.2} dn={t_dn:.2}", t_all.elapsed().as_secs_f64());
    }
}
