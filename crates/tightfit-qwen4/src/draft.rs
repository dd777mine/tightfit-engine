//! DFlash2 drafter: from the features of five layers of the main model it proposes up to 7 tokens in one pass. Kernels: kernels/hip/qwen4/q4_draft.cpp.
use crate::{
    engine::{bytes, from_half, rope, Engine, Opts, BATCH},
    ffi::*,
    json::Json,
    store::quant_q8,
};
use std::{
    cell::RefCell,
    cmp::Ordering as CmpOrd,
    collections::BinaryHeap,
    ffi::c_int,
    io::{Read, Seek, SeekFrom},
    ptr::null_mut,
    sync::atomic::{fence, Ordering},
};
use tightfit_gguf::{encode::encode, GgmlType};
use tightfit_hip::{
    ck,
    ffi::{tf_copy_dev, tf_flush},
    Pinned, Res,
};

const D: usize = 2048;
const LAYERS: usize = 5;
const CELLS: usize = 2048 + 64;
const WINDOW: usize = 2048;
const FF: usize = 6144;
const KV: usize = 2 * 128 * CELLS * 2;
/// Tokens in a drafter batch: the anchor and 7 proposals
pub const BLOCK: usize = 8;
const MASK: i32 = 248077;
const TOPK: usize = 16;
const RANK: usize = 256;
/// Agents in one batched drafter pass
pub const DMAX: usize = 16;
/// Agents in one batched KV write (not less than the largest number of agents in a main model batch)
const FMAX: usize = 64;
const DKEEP_BYTES: usize = std::mem::size_of::<DraftK>();
const DM_BYTES: usize = std::mem::size_of::<DraftM>();
/// Tables of the batched kernels in the fast zone: attention [layer][agent] and KV write [layer][agent]
const TAB_QUERY: usize = 0;
const TAB_KEEP: usize = TAB_QUERY + LAYERS * DMAX * DM_BYTES;
const TAB_MAP: usize = TAB_KEEP + LAYERS * FMAX * DKEEP_BYTES;
const TAB_BYTES: usize = TAB_MAP + DMAX * BLOCK * 4;
/// Places in the coherent buffer of the batched pass
const MP_RES: usize = 0;
const MP_ROPE1: usize = MP_RES + DMAX * BLOCK * D * 4;
const MP_ROPE0: usize = MP_ROPE1 + DMAX * BLOCK * 512;
const MP_TAB: usize = MP_ROPE0 + FMAX * 16 * 512;
const MP_GATE: usize = MP_TAB + TAB_BYTES.next_multiple_of(256);
const MP_MAP: usize = MP_GATE + DMAX * BLOCK * RANK * 2;
const MP_SIZE: usize = MP_MAP + DMAX * BLOCK * 4;

/// As in q4_draft.cpp
#[repr(C)]
#[derive(Clone, Copy)]
struct DraftM {
    a: Draft,
    base: c_int,
    pad: c_int,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct DraftK {
    a: Draft,
    n: c_int,
    row: [c_int; 16],
    pad: c_int,
}
const _: () = assert!(std::mem::size_of::<DraftM>() == 144 && std::mem::size_of::<DraftK>() == 208);

/// Drafter candidates for one agent: TOPK for each of the 8 block places, and the selector rows
pub struct DraftRaw {
    c: Vec<Vec<(i32, f32)>>,
    gate: Vec<f32>,
}
/// Layers whose input the drafter needs: the config holds output numbers, i.e. one less
pub const TAPS: [usize; 5] = [20, 24, 28, 32, 36];

/// Weights read before the engine is created: it places the matrices together with its own
pub struct Weights {
    vecs: Vec<(String, Vec<f32>)>,
    prev: Vec<u16>,
    next: Vec<u16>,
}

fn take(at: &mut usize, n: usize) -> usize {
    let a = *at;
    *at += n.next_multiple_of(256);
    a
}
fn bf(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

impl Weights {
    /// Reads the file and adds matrices, spare memory and feature layers to the engine options
    pub fn read(path: &str, o: &mut Opts) -> Res<Self> {
        let er = |e: std::io::Error| format!("[tightfit-engine] {path}: {e}");
        let mut f = std::fs::File::open(path).map_err(er)?;
        let mut n = [0u8; 8];
        f.read_exact(&mut n).map_err(er)?;
        let n = u64::from_le_bytes(n) as usize;
        if n > 1 << 24 {
            return Err(format!("[tightfit-engine] {path}: not safetensors"));
        }
        let mut h = vec![0u8; n];
        f.read_exact(&mut h).map_err(er)?;
        let h = Json::parse(&String::from_utf8_lossy(&h))?;
        let mut raw = |name: &str| -> Res<Vec<u16>> {
            let t = h.get(name).ok_or(format!("[tightfit-engine] the drafter has no {name}"))?;
            if t.get("dtype").and_then(Json::str) != Some("BF16") {
                return Err(format!("[tightfit-engine] {name}: expected BF16"));
            }
            let r: Vec<u64> = t.get("data_offsets").unwrap().arr().iter().map(|x| x.num().unwrap() as u64).collect();
            let mut v = vec![0u8; (r[1] - r[0]) as usize];
            f.seek(SeekFrom::Start(8 + n as u64 + r[0])).map_err(er)?;
            f.read_exact(&mut v).map_err(er)?;
            Ok(v.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
        };
        let mut get = |names: &[String]| -> Res<Vec<f32>> {
            let mut v = Vec::new();
            for n in names {
                v.extend(raw(n)?.into_iter().map(bf));
            }
            Ok(v)
        };
        let (mut mats, mut vecs) = (Vec::new(), Vec::new());
        // TIGHTFIT_DRAFT=5|8 is more accurate but costlier
        let ty = match tightfit_hip::config::var("TIGHTFIT_DRAFT").as_deref() {
            Ok("5") => GgmlType::Q5_K,
            Ok("8") => GgmlType::Q8_0,
            _ => GgmlType::Q4_K,
        };
        let mut mat = |n: String, n_in: usize, v: Vec<f32>| mats.push((n, ty, n_in, if ty == GgmlType::Q8_0 { quant_q8(&v) } else { encode(ty, &v) }));
        mat("d.fc".into(), 5 * D, get(&["fc.weight".into()])?);
        mat("d.gate".into(), D, get(&["candidate_selector.hidden_projection.weight".into()])?);
        for n in ["hidden_norm", "norm"] {
            vecs.push((n.to_string(), get(&[format!("{n}.weight")])?));
        }
        for i in 0..LAYERS {
            let l = |n: &str| format!("layers.{i}.{n}.weight");
            mat(format!("d.{i}.ac"), D, get(&[l("attention_conv.kernel_projection")])?);
            mat(format!("d.{i}.q"), D, get(&[l("self_attn.q_proj")])?);
            mat(format!("d.{i}.kv"), D, get(&[l("self_attn.k_proj"), l("self_attn.v_proj")])?);
            mat(format!("d.{i}.o"), D, get(&[l("self_attn.o_proj")])?);
            mat(format!("d.{i}.mc"), D, get(&[l("mlp_conv.kernel_projection")])?);
            mat(format!("d.{i}.gu"), D, get(&[l("mlp.gate_proj"), l("mlp.up_proj")])?);
            mat(format!("d.{i}.down"), FF, get(&[l("mlp.down_proj")])?);
            for (s, n) in [
                ("an", l("input_layernorm")),
                ("mn", l("post_attention_layernorm")),
                ("qg", l("self_attn.q_norm")),
                ("kg", l("self_attn.k_norm")),
                ("ab", format!("layers.{i}.attention_conv.base_kernel")),
                ("mb", format!("layers.{i}.mlp_conv.base_kernel")),
            ] {
                vecs.push((format!("{i}.{s}"), get(&[n])?));
            }
        }
        let (prev, next) = (raw("candidate_selector.predecessor_codebook")?, raw("candidate_selector.successor_codebook")?);
        o.mats = mats;
        o.tap_layers = TAPS.to_vec();
        o.dkv = LAYERS * 2 * KV.next_multiple_of(256);
        o.extra = LAYERS * 2 * KV.next_multiple_of(256)
            + vecs.iter().map(|v: &(String, Vec<f32>)| (v.1.len() * 4).next_multiple_of(256)).sum::<usize>()
            + 2 * (BATCH + 8) * 512
            + TAB_BYTES.next_multiple_of(256);
        Ok(Self { vecs, prev, next })
    }
}

/// Temporary buffers inside the main model's scratch area: it is free between its passes
struct Tmp {
    res: usize,
    nt: usize,
    nf: usize,
    dy: usize,
    x: usize,
    q: usize,
    kv: usize,
    gu: usize,
    out: usize,
    qt: usize,
    sc: usize,
    gate: usize,
    fx: usize,
    fy: usize,
    ft: usize,
}

const PIN_ROPE0: usize = 0;
const PIN_RES: usize = 16 * 512;
const PIN_ROPE1: usize = PIN_RES + BLOCK * D * 4;
const PIN_GATE: usize = PIN_ROPE1 + BLOCK * 512;
const PIN_SIZE: usize = PIN_GATE + BLOCK * RANK * 2;

pub struct Drafter {
    w: Weights,
    at: Vec<usize>,
    k: [usize; LAYERS],
    v: [usize; LAYERS],
    /// RoPE tables for the positions of the current batch: for features and for proposals
    rope: [usize; 2],
    t: Tmp,
    /// Pre-decoded embedding of the MASK token
    mask: Vec<f32>,
    /// Coherent buffer without aql_wait()/hipMemcpy for the inputs of feed/propose and for reading the gate
    pin: RefCell<Pinned>,
    /// Coherent buffer and tables of the batched agent pass
    multi: RefCell<Pinned>,
    tab: usize,
}

impl Drafter {
    pub fn new(e: &Engine, w: Weights) -> Res<Self> {
        // k and v are offsets inside the agent KV (for agent 0 they are at the start of the fast memory spare)
        let mut rel = 0;
        let k = std::array::from_fn(|_| take(&mut rel, KV));
        let v = std::array::from_fn(|_| take(&mut rel, KV));
        let mut a = e.extra.0 + rel;
        // Empty cells enter the sums with weight 0: garbage in them would give NaN
        ck(unsafe { tightfit_hip::ffi::tf_zero(e.b(e.extra.0), a - e.extra.0) })?;
        let mut at = Vec::new();
        for x in &w.vecs {
            at.push(take(&mut a, x.1.len() * 4));
            e.st.fast.write(*at.last().unwrap(), &bytes(&x.1))?;
        }
        let rope = [take(&mut a, (BATCH + 8) * 512), take(&mut a, (BATCH + 8) * 512)];
        let tab = take(&mut a, TAB_BYTES);
        assert!(a <= e.extra.0 + e.extra.1);
        let (mut s, tile) = (e.scratch().0, |n: usize| (n + n / 32) * 32);
        let mut z = |n: usize| take(&mut s, n);
        // Scratch area sized for the batched pass: DMAX agents of BLOCK tokens
        let m = DMAX * BLOCK;
        let t = Tmp {
            res: z(m * D * 4),
            nt: z(DMAX * BLOCK / 16 * tile(D)),
            nf: z(m * D * 4),
            dy: z(m * 512 * 2),
            x: z(DMAX * BLOCK / 16 * tile(FF)),
            q: z(m * D * 2),
            kv: z(BATCH * 512 * 2),
            gu: z(m * 2 * FF * 2),
            out: z(m * D * 2),
            qt: z(DMAX * 16 * 128 * 32),
            sc: z(DMAX * 16 * CELLS * 32),
            gate: z(m * RANK * 2),
            fx: z(BATCH / 16 * tile(5 * D)),
            fy: z(BATCH * D * 2),
            ft: z(BATCH / 16 * tile(D)),
        };
        assert!(s <= e.scratch().0 + e.scratch().1, "[tightfit-engine] the drafter ran out of scratch space");
        let mask = e.embed(&[MASK])?;
        let pin = RefCell::new(Pinned::new(PIN_SIZE)?);
        let multi = RefCell::new(Pinned::new(MP_SIZE)?);
        Ok(Self { w, at, k, v, rope, t, mask, pin, multi, tab })
    }
    /// Drafter KV as one piece
    pub fn state(&self, e: &Engine) -> crate::session::Part {
        let (slow, at) = e.draft_kv();
        (crate::session::Zone::of(slow), at, self.v[LAYERS - 1] + KV)
    }
    fn vec(&self, e: &Engine, n: &str) -> P {
        e.b(self.at[self.w.vecs.iter().position(|v| v.0 == n).unwrap()])
    }
    fn args(&self, e: &Engine, i: usize, base: &str, n: usize, pos: usize, step: bool) -> Draft {
        let (t, b) = (&self.t, |x: usize| e.b(x));
        let cells = 64 + pos.min(WINDOW).next_multiple_of(64);
        Draft {
            res: b(t.res),
            nt: b(t.nt),
            nf: b(t.nf),
            dy: b(t.dy),
            base: self.vec(e, &format!("{i}.{base}")),
            x: b(t.x),
            q: b(t.q),
            kv: b(t.kv),
            qg: self.vec(e, &format!("{i}.qg")),
            kg: self.vec(e, &format!("{i}.kg")),
            rope: b(self.rope[step as usize]).wrapping_byte_sub(pos * 512),
            k: e.zp(e.draft_kv().0, e.draft_kv().1 + self.k[i]),
            v: e.zp(e.draft_kv().0, e.draft_kv().1 + self.v[i]),
            qt: b(t.qt),
            sc: b(t.sc),
            n: n as c_int,
            pos: pos as c_int,
            cells: cells as c_int,
        }
    }
    /// Features of accepted tokens into the drafter KV: rows first..first + n of the last batch, `pos` is the place of the first
    pub fn feed(&self, e: &Engine, first: usize, n: usize, pos: usize) -> Res<()> {
        let (t, taps, ni) = (&self.t, e.logits_buffers().3, n as c_int);
        let rp = rope(pos, n, 64);
        if n <= 16 {
            let rope_bytes = rp.len() * 4;
            let src_dev = {
                let mut pin = self.pin.borrow_mut();
                // SAFETY: rp is [f32], written to coherent memory without hipMemcpy
                let rp_b = unsafe { std::slice::from_raw_parts(rp.as_ptr().cast::<u8>(), rope_bytes) };
                pin.bytes()[PIN_ROPE0..PIN_ROPE0 + rope_bytes].copy_from_slice(rp_b);
                pin.dev(PIN_ROPE0, rope_bytes)
            };
            fence(Ordering::SeqCst);
            ck(unsafe { tf_flush() })?;
            ck(unsafe { tf_copy_dev(src_dev, e.b(self.rope[0]), (rope_bytes / 4) as c_int) })?;
        } else {
            e.st.fast.write(self.rope[0], &bytes(&rp))?;
        }
        ck(unsafe { q4_dtap(e.b(taps + first * 5 * D * 2), e.b(t.fx), 5 * D as c_int, ni) })?;
        e.mul("d.fc", t.fx, t.fy, n)?;
        ck(unsafe { q4_dfnorm(e.b(t.fy), self.vec(e, "hidden_norm"), e.b(t.ft), ni) })?;
        e.prep(t.ft, D, n)?;
        for i in 0..LAYERS {
            e.mul_ready(&format!("d.{i}.kv"), t.ft, t.kv, n)?;
            ck(unsafe { q4_dkeep(&self.args(e, i, "ab", n, pos, false)) })?;
        }
        Ok(())
    }
    /// Queues a drafter pass (5 layers + candidate logits) and rings the GPU doorbell without waiting for the answer
    pub fn propose_submit(&self, e: &Engine, last: i32, pos: usize, n: usize) -> Res<()> {
        let t = &self.t;
        let res_bytes = n * D * 4;
        let rp = rope(pos, n, 64);
        let rope_bytes = rp.len() * 4;
        let (res_dev, rope_dev) = {
            let mut pin = self.pin.borrow_mut();
            let buf = pin.bytes();
            // SAFETY: the emb slice in PIN_RES is aligned for f32 and does not overlap PIN_ROPE0
            let emb = unsafe { std::slice::from_raw_parts_mut(buf[PIN_RES..].as_mut_ptr().cast::<f32>(), n * D) };
            e.embed_into(&[last], &mut emb[..D])?;
            for i in 1..n {
                emb[i * D..(i + 1) * D].copy_from_slice(&self.mask);
            }
            // SAFETY: rp — [f32]
            let rp_b = unsafe { std::slice::from_raw_parts(rp.as_ptr().cast::<u8>(), rope_bytes) };
            buf[PIN_ROPE1..PIN_ROPE1 + rope_bytes].copy_from_slice(rp_b);
            (pin.dev(PIN_RES, res_bytes), pin.dev(PIN_ROPE1, rope_bytes))
        };
        fence(Ordering::SeqCst);
        ck(unsafe { tf_flush() })?;
        ck(unsafe { tf_copy_dev(res_dev, e.b(t.res), (res_bytes / 4) as c_int) })?;
        ck(unsafe { tf_copy_dev(rope_dev, e.b(self.rope[1]), (rope_bytes / 4) as c_int) })?;
        let mut a = self.args(e, 0, "ab", n, pos, true);
        ck(unsafe { q4_dstep(&a, null_mut(), self.vec(e, "0.an")) })?;
        for i in 0..LAYERS {
            let m = |p: &str, x: usize, y: usize| e.mul(&format!("d.{i}.{p}"), x, y, n);
            a = self.args(e, i, "ab", n, pos, true);
            unsafe {
                m("ac", t.nt, t.dy)?;
                ck(q4_dpre(&a))?;
                e.muls(t.x, n, &[(&format!("d.{i}.q"), t.q), (&format!("d.{i}.kv"), t.kv)])?;
                ck(q4_dqk(&a))?;
                ck(q4_dscore(&a))?;
                ck(q4_dsoft(&a))?;
                ck(q4_dvalue(&a))?;
                m("o", t.x, t.out)?;
                ck(q4_dstep(&a, e.b(t.out), self.vec(e, &format!("{i}.mn"))))?;
                a = self.args(e, i, "mb", n, pos, true);
                m("mc", t.nt, t.dy)?;
                ck(q4_dpre(&a))?;
                m("gu", t.x, t.gu)?;
                ck(q4_dact(e.b(t.gu), e.b(t.x), n as c_int))?;
                m("down", t.x, t.out)?;
                let g = if i + 1 < LAYERS { format!("{}.an", i + 1) } else { "norm".into() };
                ck(q4_dstep(&a, e.b(t.out), self.vec(e, &g)))?;
            }
        }
        e.mul("d.gate", t.nt, t.gate, n)?;
        let gate_bytes = n * RANK * 2;
        let gate_dev = self.pin.borrow().dev(PIN_GATE, gate_bytes);
        ck(unsafe { tf_copy_dev(e.b(t.gate), gate_dev, (gate_bytes / 4) as c_int) })?;
        let (_, y, top, _) = e.logits_buffers();
        e.logits_submit(t.nt, y, top, n, TOPK, false)?;
        ck(unsafe { tf_flush() })
    }
    /// Waits for the drafter results and builds a tree of up to `max_nodes` nodes (root 0 + proposals 1..)
    pub fn propose_tree(&self, e: &Engine, last: i32, w: usize, max_nodes: usize, floor: f32, temp: f32, seed: &mut u64) -> Res<TreeDraft> {
        let (_, _, top, _) = e.logits_buffers();
        let c = e.logits_read(top, w, TOPK)?;
        fence(Ordering::Acquire);
        let gate: Vec<f32> = {
            let mut pin = self.pin.borrow_mut();
            let raw = &pin.bytes()[PIN_GATE..PIN_GATE + w * RANK * 2];
            raw.chunks_exact(2).map(|x| from_half(u16::from_le_bytes([x[0], x[1]]))).collect()
        };
        Ok(self.build_tree(last, &c, &gate, w, max_nodes, floor, temp, seed))
    }
    /// Waits for the drafter results and builds up to `n - 1` proposals (a linear chain)
    pub fn propose_finish(&self, e: &Engine, last: i32, n: usize, floor: f32) -> Res<Vec<i32>> {
        let mut seed = 1u64;
        let td = self.propose_tree(e, last, n, n, floor, 0.0, &mut seed)?;
        let mut out = Vec::new();
        let mut cur = 0usize;
        while let Some(&nxt) = td.children[cur].first() {
            out.push(td.tokens[nxt]);
            cur = nxt;
        }
        Ok(out)
    }
    /// Kernel arguments of layer `i` for an agent with KV `kv`: qt and sc buffers are its own (number `j`), rope from row `row` at position `pos`
    #[allow(clippy::too_many_arguments)]
    fn agent_args(&self, e: &Engine, i: usize, n: usize, pos: usize, j: usize, kv: P, rope_at: usize) -> Draft {
        let mut a = self.args(e, i, "ab", n, pos, true);
        a.k = kv.wrapping_byte_add(self.k[i]);
        a.v = kv.wrapping_byte_add(self.v[i]);
        a.qt = e.b(self.t.qt + j * 16 * 128 * 32);
        a.sc = e.b(self.t.sc + j * 16 * CELLS * 32);
        a.rope = e.b(rope_at).wrapping_byte_sub(pos * 512);
        a
    }

    /// Batched drafter pass: a block of 8 tokens per agent `(slot, last token, its place, tree depth)`, at most DMAX agents
    pub fn propose_multi(&self, e: &Engine, agents: &[(usize, i32, usize, usize)]) -> Res<Vec<DraftRaw>> {
        let (t, na) = (&self.t, agents.len());
        assert!((1..=DMAX).contains(&na));
        let n = na * BLOCK;
        // Embeddings, rope and attention tables as one piece
        let (res_dev, rope_dev, tab_dev, cells) = {
            let mut mp = self.multi.borrow_mut();
            let mut tabs: Vec<DraftM> = Vec::with_capacity(LAYERS * DMAX);
            let mut cells = 0;
            for i in 0..LAYERS {
                for j in 0..DMAX {
                    let (slot, _, pos, _) = agents[j.min(na - 1)];
                    let a = self.agent_args(e, i, BLOCK, pos, j, e.draft_kv_of(slot), self.rope[1] + j * BLOCK * 512);
                    cells = cells.max(a.cells as usize);
                    tabs.push(DraftM { a, base: (j * BLOCK) as c_int, pad: 0 });
                }
            }
            let buf = mp.bytes();
            // SAFETY: the embedding slice is aligned for f32 and does not overlap the other places
            let emb = unsafe { std::slice::from_raw_parts_mut(buf[MP_RES..].as_mut_ptr().cast::<f32>(), n * D) };
            for (j, &(_, last, pos, _)) in agents.iter().enumerate() {
                let out = &mut emb[j * BLOCK * D..(j + 1) * BLOCK * D];
                e.embed_into(&[last], &mut out[..D])?;
                for k in 1..BLOCK {
                    out[k * D..(k + 1) * D].copy_from_slice(&self.mask);
                }
                let rp = bytes(&rope(pos, BLOCK, 64));
                buf[MP_ROPE1 + j * BLOCK * 512..][..rp.len()].copy_from_slice(&rp);
            }
            // SAFETY: DraftM is repr(C) of addresses and integers
            let tb = unsafe { std::slice::from_raw_parts(tabs.as_ptr().cast::<u8>(), tabs.len() * DM_BYTES) };
            buf[MP_TAB..MP_TAB + tb.len()].copy_from_slice(tb);
            (mp.dev(MP_RES, n * D * 4), mp.dev(MP_ROPE1, n * 512), mp.dev(MP_TAB, tb.len()), cells)
        };
        fence(Ordering::SeqCst);
        ck(unsafe { tf_flush() })?;
        ck(unsafe { tf_copy_dev(res_dev, e.b(t.res), (n * D) as c_int) })?;
        ck(unsafe { tf_copy_dev(rope_dev, e.b(self.rope[1]), (n * 128) as c_int) })?;
        ck(unsafe { tf_copy_dev(tab_dev, e.b(self.tab + TAB_QUERY), (LAYERS * DMAX * DM_BYTES / 4) as c_int) })?;
        let (ni, ai) = (n as c_int, na as c_int);
        let p0 = agents[0].2;
        ck(unsafe { q4_dstep(&self.args(e, 0, "ab", n, p0, true), null_mut(), self.vec(e, "0.an")) })?;
        for i in 0..LAYERS {
            let m = |p: &str, x: usize, y: usize| e.muls_narrow(x, n, &[(&format!("d.{i}.{p}"), y)]);
            let tab = e.b(self.tab + TAB_QUERY + i * DMAX * DM_BYTES);
            let mut a = self.args(e, i, "ab", n, p0, true);
            unsafe {
                m("ac", t.nt, t.dy)?;
                ck(q4_dpre(&a))?;
                e.muls_narrow(t.x, n, &[(&format!("d.{i}.q"), t.q), (&format!("d.{i}.kv"), t.kv)])?;
                ck(q4_mdqk(tab, ai))?;
                ck(q4_mdscore(tab, ai, cells as c_int))?;
                ck(q4_mdsoft(tab, ai))?;
                ck(q4_mdvalue(tab, ai))?;
                m("o", t.x, t.out)?;
                ck(q4_dstep(&a, e.b(t.out), self.vec(e, &format!("{i}.mn"))))?;
                a = self.args(e, i, "mb", n, p0, true);
                m("mc", t.nt, t.dy)?;
                ck(q4_dpre(&a))?;
                m("gu", t.x, t.gu)?;
                ck(q4_dact(e.b(t.gu), e.b(t.x), ni))?;
                m("down", t.x, t.out)?;
                let g = if i + 1 < LAYERS { format!("{}.an", i + 1) } else { "norm".into() };
                ck(q4_dstep(&a, e.b(t.out), self.vec(e, &g)))?;
            }
        }
        e.muls_narrow(t.nt, n, &[("d.gate", t.gate)])?;
        let gate_bytes = n * RANK * 2;
        let gate_dev = self.multi.borrow().dev(MP_GATE, gate_bytes);
        ck(unsafe { tf_copy_dev(e.b(t.gate), gate_dev, (gate_bytes / 4) as c_int) })?;
        // Output matrix only for places 1..=depth of each agent (place 0 is the anchor, nobody reads it): columns in a row, in tiles of 16
        let map: Vec<i32> = agents.iter().enumerate().flat_map(|(j, a)| (1..=a.3.clamp(1, BLOCK - 1)).map(move |d| (j * BLOCK + d) as i32)).collect();
        let map_dev = {
            let mut mp = self.multi.borrow_mut();
            let raw: Vec<u8> = map.iter().flat_map(|x| x.to_le_bytes()).collect();
            mp.bytes()[MP_MAP..MP_MAP + raw.len()].copy_from_slice(&raw);
            mp.dev(MP_MAP, raw.len())
        };
        fence(Ordering::SeqCst);
        ck(unsafe { tf_flush() })?;
        ck(unsafe { tf_copy_dev(map_dev, e.b(self.tab + TAB_MAP), map.len() as c_int) })?;
        ck(unsafe { q4_dgather(e.b(t.nt), e.b(t.x), e.b(self.tab + TAB_MAP), map.len() as c_int) })?;
        let (_, y, top, _) = e.logits_buffers();
        let mut found = Vec::with_capacity(map.len());
        for first in (0..map.len()).step_by(16) {
            let cnt = (map.len() - first).min(16);
            e.logits_submit(t.x + first / 16 * ((D + D / 32) * 32), y, top, cnt, TOPK, false)?;
            found.extend(e.logits_read(top, cnt, TOPK)?);
        }
        let mut found = found.into_iter();
        fence(Ordering::Acquire);
        let gate: Vec<f32> = {
            let mut mp = self.multi.borrow_mut();
            mp.bytes()[MP_GATE..MP_GATE + gate_bytes].chunks_exact(2).map(|x| from_half(u16::from_le_bytes([x[0], x[1]]))).collect()
        };
        Ok(agents
            .iter()
            .enumerate()
            .map(|(j, a)| {
                let c = std::iter::once(Vec::new()).chain(found.by_ref().take(a.3.clamp(1, BLOCK - 1))).collect();
                DraftRaw { c, gate: gate[j * BLOCK * RANK..(j + 1) * BLOCK * RANK].to_vec() }
            })
            .collect())
    }

    /// Tree from the raw output of the batched pass
    #[allow(clippy::too_many_arguments)]
    pub fn tree_from(&self, raw: &DraftRaw, last: i32, max_nodes: usize, floor: f32, temp: f32, seed: &mut u64) -> TreeDraft {
        self.build_tree(last, &raw.c, &raw.gate, BLOCK, max_nodes, floor, temp, seed)
    }

    /// Accepted tokens of several agents into their KV: `(slot, place of the first, rows of the main model batch)`; `nb` is tokens in the batch
    pub fn feed_multi(&self, e: &Engine, feeds: &[(usize, usize, Vec<usize>)], nb: usize) -> Res<()> {
        let (t, taps) = (&self.t, e.logits_buffers().3);
        assert!(!feeds.is_empty() && feeds.len() <= FMAX);
        let na = feeds.len();
        let (rope_dev, tab_dev, tab_len) = {
            let mut mp = self.multi.borrow_mut();
            let mut tabs: Vec<DraftK> = Vec::with_capacity(LAYERS * FMAX);
            for i in 0..LAYERS {
                for j in 0..FMAX {
                    let (slot, pos, ref rows) = feeds[j.min(na - 1)];
                    let mut row = [0; 16];
                    rows.iter().zip(&mut row).for_each(|(&r, o)| *o = r as c_int);
                    let a = self.agent_args(e, i, rows.len(), pos, 0, e.draft_kv_of(slot), self.rope[0] + j * 16 * 512);
                    tabs.push(DraftK { a, n: if j < na { rows.len() as c_int } else { 0 }, row, pad: 0 });
                }
            }
            let buf = mp.bytes();
            for (j, (_, pos, rows)) in feeds.iter().enumerate() {
                let rp = bytes(&rope(*pos, rows.len(), 64));
                buf[MP_ROPE0 + j * 16 * 512..][..rp.len()].copy_from_slice(&rp);
            }
            // SAFETY: DraftK is repr(C) of addresses and integers
            let tb = unsafe { std::slice::from_raw_parts(tabs.as_ptr().cast::<u8>(), tabs.len() * DKEEP_BYTES) };
            buf[MP_TAB + TAB_KEEP..MP_TAB + TAB_KEEP + tb.len()].copy_from_slice(tb);
            (mp.dev(MP_ROPE0, na * 16 * 512), mp.dev(MP_TAB + TAB_KEEP, tb.len()), tb.len())
        };
        fence(Ordering::SeqCst);
        ck(unsafe { tf_flush() })?;
        ck(unsafe { tf_copy_dev(rope_dev, e.b(self.rope[0]), (na * 16 * 128) as c_int) })?;
        ck(unsafe { tf_copy_dev(tab_dev, e.b(self.tab + TAB_KEEP), (tab_len / 4) as c_int) })?;
        let ni = nb as c_int;
        ck(unsafe { q4_dtap(e.b(taps), e.b(t.fx), 5 * D as c_int, ni) })?;
        e.mul("d.fc", t.fx, t.fy, nb)?;
        ck(unsafe { q4_dfnorm(e.b(t.fy), self.vec(e, "hidden_norm"), e.b(t.ft), ni) })?;
        e.prep(t.ft, D, nb)?;
        for i in 0..LAYERS {
            e.mul_ready(&format!("d.{i}.kv"), t.ft, t.kv, nb)?;
            ck(unsafe { q4_mdkeep(e.b(self.tab + TAB_KEEP + i * FMAX * DKEEP_BYTES), na as c_int) })?;
        }
        Ok(())
    }
    /// Up to `n - 1` proposals after token `last` at place `pos`. Proposals stop when the probability of reaching the next one falls below `floor`
    pub fn propose(&self, e: &Engine, last: i32, pos: usize, n: usize, floor: f32) -> Res<Vec<i32>> {
        self.propose_submit(e, last, pos, n)?;
        self.propose_finish(e, last, n, floor)
    }
    /// Conditional distribution over candidates c[depth] given ancestor `from`, sorted by descending probability
    fn cond_probs(&self, from: i32, c: &[(i32, f32)], gate_row: &[f32], temp: f32) -> Vec<(i32, f32)> {
        let m = c.len().min(TOPK);
        if m == 0 {
            return Vec::new();
        }
        let p = &self.w.prev[from as usize * RANK..][..RANK];
        let mut cond = [0f32; RANK];
        for j in 0..RANK {
            cond[j] = bf(p[j]) * gate_row[j] / 32.0;
        }
        let mut sc = Vec::with_capacity(m);
        for &(t, l) in &c[..m] {
            let nx = &self.w.next[t as usize * RANK..][..RANK];
            let mut sum = 0.0f32;
            for j in 0..RANK {
                sum += bf(nx[j]) * cond[j];
            }
            sc.push((t, l + sum));
        }
        let scale = if temp > 0.0 { (0.5 + 0.5 * temp).max(0.65) } else { 1.0 };
        let mx = sc.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
        let mut exps: Vec<(i32, f32)> = sc.into_iter().map(|(t, s)| (t, ((s - mx) / scale).exp())).collect();
        let sum: f32 = exps.iter().map(|x| x.1).sum::<f32>().max(1e-30);
        for x in &mut exps {
            x.1 /= sum;
        }
        exps.sort_by(|a, b| b.1.total_cmp(&a.1));
        exps
    }
    /// Build a verification tree of up to `max_nodes <= 16` nodes (when max_nodes == w && temp == 0 and without branching it is a plain chain)
    fn build_tree(&self, last: i32, c: &[Vec<(i32, f32)>], gate: &[f32], w: usize, max_nodes: usize, floor: f32, temp: f32, seed: &mut u64) -> TreeDraft {
        let max_nodes = max_nodes.clamp(1, 16);
        let max_depth = c.len().min(w).saturating_sub(1);
        let mut tokens = vec![last];
        let mut parent = vec![-1i32];
        let mut depth = vec![0u8];
        let mut children = vec![Vec::new()];
        let mut q_probs = vec![Vec::new()];
        let mut path = vec![1.0f32];
        if max_nodes <= 1 || max_depth == 0 {
            return TreeDraft { tokens, parent, children, q_probs, p: path };
        }
        // Linear fast mode if max_nodes <= w and the tree is off
        let tree_on = max_nodes > w || (tightfit_hip::config::var("TIGHTFIT_TREE").as_deref() != Ok("0") && max_nodes > 2);
        if !tree_on && temp <= 0.0 {
            let (mut cur, mut alive) = (0usize, 1.0f32);
            for d in 1..=max_depth {
                if tokens.len() >= max_nodes {
                    break;
                }
                let probs = self.cond_probs(tokens[cur], &c[d], &gate[d * RANK..][..RANK], temp);
                if probs.is_empty() {
                    break;
                }
                alive *= probs[0].1;
                if alive < floor {
                    break;
                }
                let id = tokens.len();
                q_probs[cur] = probs.clone();
                path.push(alive);
                tokens.push(probs[0].0);
                parent.push(cur as i32);
                depth.push(d as u8);
                children[cur].push(id);
                children.push(Vec::new());
                q_probs.push(Vec::new());
                cur = id;
            }
            return TreeDraft { tokens, parent, children, q_probs, p: path };
        }
        #[derive(Clone)]
        struct Edge {
            p: f32,
            parent: usize,
            tok: i32,
            depth: usize,
        }
        impl Eq for Edge {}
        impl PartialEq for Edge {
            fn eq(&self, o: &Self) -> bool {
                self.p == o.p
            }
        }
        impl Ord for Edge {
            fn cmp(&self, o: &Self) -> CmpOrd {
                self.p.total_cmp(&o.p)
            }
        }
        impl PartialOrd for Edge {
            fn partial_cmp(&self, o: &Self) -> Option<CmpOrd> {
                Some(self.cmp(o))
            }
        }

        let branch_p: f32 = tightfit_hip::config::var("TIGHTFIT_BRANCH_P").ok().and_then(|x| x.parse().ok()).unwrap_or(0.24);
        let top1_thr: f32 = tightfit_hip::config::var("TIGHTFIT_BRANCH_TOP1").ok().and_then(|x| x.parse().ok()).unwrap_or(0.60);
        let joint_floor: f32 = tightfit_hip::config::var("TIGHTFIT_TREE_FLOOR").ok().and_then(|x| x.parse().ok()).unwrap_or(floor);

        let sample_wo_rep = |probs: &[(i32, f32)], cap: usize, seed: &mut u64| -> Vec<(i32, f32)> {
            let mut rem = probs.to_vec();
            let mut chosen = Vec::with_capacity(cap);
            for _ in 0..cap.min(rem.len()) {
                let sum: f32 = rem.iter().map(|x| x.1).sum();
                if sum <= 0.0 {
                    break;
                }
                *seed ^= *seed << 13;
                *seed ^= *seed >> 7;
                *seed ^= *seed << 17;
                let mut u = ((*seed >> 40) as f32 / (1u64 << 24) as f32) * sum;
                let mut idx = rem.len() - 1;
                for (j, &(_, pr)) in rem.iter().enumerate() {
                    u -= pr;
                    if u < 0.0 {
                        idx = j;
                        break;
                    }
                }
                chosen.push(rem.remove(idx));
            }
            chosen
        };
        if temp > 0.0 {
            // At T>0 expand by parent nodes, fixing k before sampling and adding all children in sampling order, without the SpecInfer bias
            #[derive(Clone)]
            struct NodeQ {
                p: f32,
                id: usize,
                depth: usize,
            }
            impl Eq for NodeQ {}
            impl PartialEq for NodeQ {
                fn eq(&self, o: &Self) -> bool {
                    self.p == o.p
                }
            }
            impl Ord for NodeQ {
                fn cmp(&self, o: &Self) -> CmpOrd {
                    self.p.total_cmp(&o.p)
                }
            }
            impl PartialOrd for NodeQ {
                fn partial_cmp(&self, o: &Self) -> Option<CmpOrd> {
                    Some(self.cmp(o))
                }
            }
            let mut nq: BinaryHeap<NodeQ> = BinaryHeap::new();
            nq.push(NodeQ { p: 1.0, id: 0, depth: 0 });
            while let Some(u) = nq.pop() {
                let rem_slots = max_nodes.saturating_sub(tokens.len());
                if rem_slots == 0 {
                    break;
                }
                if u.depth >= max_depth {
                    continue;
                }
                let nd = u.depth + 1;
                let probs = self.cond_probs(tokens[u.id], &c[nd], &gate[nd * RANK..][..RANK], temp);
                let want_cap = if probs.is_empty() {
                    0
                } else if nd <= 2 && probs.len() > 1 && probs[0].1 < 0.62 && u.p * probs[1].1 >= 0.16 {
                    if nd == 1 && probs.len() > 2 && probs[0].1 < 0.40 && u.p * probs[2].1 >= 0.14 {
                        3
                    } else {
                        2
                    }
                } else {
                    1
                };
                let cap = want_cap.min(rem_slots);
                let ch = sample_wo_rep(&probs, cap, seed);
                q_probs[u.id] = probs;
                for (tok, pr) in ch {
                    let cid = tokens.len();
                    path.push(u.p * pr);
                    tokens.push(tok);
                    parent.push(u.id as i32);
                    depth.push(nd as u8);
                    children[u.id].push(cid);
                    children.push(Vec::new());
                    q_probs.push(Vec::new());
                    if nd < max_depth && u.p * pr >= floor * 0.7 {
                        nq.push(NodeQ { p: u.p * pr, id: cid, depth: nd });
                    }
                }
            }
            return TreeDraft { tokens, parent, children, q_probs, p: path };
        }

        let pick_children = |probs: &[(i32, f32)], d: usize, par_p: f32| -> Vec<(i32, f32)> {
            if probs.is_empty() {
                return Vec::new();
            }
            let mut out = vec![probs[0]];
            if d <= 2 && probs.len() > 1 && probs[0].1 < top1_thr && par_p * probs[1].1 >= branch_p {
                out.push(probs[1]);
                if d == 1 && probs.len() > 2 && probs[0].1 < 0.45 && par_p * probs[2].1 >= branch_p {
                    out.push(probs[2]);
                }
            }
            out
        };

        let mut heap: BinaryHeap<Edge> = BinaryHeap::new();
        let probs0 = self.cond_probs(last, &c[1], &gate[RANK..2 * RANK], 0.0);
        let ch0 = pick_children(&probs0, 1, 1.0);
        q_probs[0] = probs0;
        for (tok, pr) in ch0 {
            heap.push(Edge { p: pr, parent: 0, tok, depth: 1 });
        }
        while let Some(e) = heap.pop() {
            if tokens.len() >= max_nodes {
                break;
            }
            if e.depth > 1 && e.p < joint_floor {
                continue;
            }
            let id = tokens.len();
            path.push(e.p);
            tokens.push(e.tok);
            parent.push(e.parent as i32);
            depth.push(e.depth as u8);
            children[e.parent].push(id);
            children.push(Vec::new());
            q_probs.push(Vec::new());
            if e.depth < max_depth && tokens.len() < max_nodes {
                let d = e.depth + 1;
                let probs = self.cond_probs(e.tok, &c[d], &gate[d * RANK..][..RANK], 0.0);
                let ch = pick_children(&probs, d, e.p);
                q_probs[id] = probs;
                for (tok, pr) in ch {
                    heap.push(Edge { p: e.p * pr, parent: id, tok, depth: d });
                }
            }
        }
        TreeDraft { tokens, parent, children, q_probs, p: path }
    }
}

/// Candidate tree from the drafter in topological order (`tokens[0]` is the anchor)
#[derive(Clone, Debug)]
pub struct TreeDraft {
    pub tokens: Vec<i32>,
    pub parent: Vec<i32>,
    pub children: Vec<Vec<usize>>,
    pub q_probs: Vec<Vec<(i32, f32)>>,
    /// Probability of reaching a node by the drafter's estimate (root is 1): nodes are shared between agents by it
    pub p: Vec<f32>,
}
