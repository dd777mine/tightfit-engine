//! Qwen4-35B-A3B graph. A batch of 1 to BATCH tokens goes the same way; rejecting the last tokens means lowering the position.
use crate::{
    ffi::*,
    ngram::{NgJob, Ngram},
    session::{Part, Zone},
    store::{cache_path, gguf_signature, is_dense_proj, read_cache, shared, values_of, write_cache, DenseMode, Mat, Store, LAYERS},
    tok::Tok,
};
use tightfit_gguf::{
    decode::decode,
    gptq::{quant_q4k_gptq, GptqFactor},
    GgmlType, Gguf,
};
use tightfit_hip::{
    ck,
    ffi::{tf_copy_dev, tf_flush, tf_par, tf_sync, tf_zero},
    Buf, Pinned, Region, Res, CHUNK,
};
#[path = "multi.rs"]
mod multi;
pub use multi::Seg;
use std::{cell::RefCell, collections::HashMap, ffi::c_int, path::Path, ptr::null_mut, time::Instant};

pub const D: usize = 2048;
const HW: usize = 4 * D;
pub const VOCAB: usize = 248320;
pub const BATCH: usize = 2048;
/// Largest batch for which the logits of all tokens are needed
pub const MAXOUT: usize = 16;
/// Largest multi-agent batch: narrow path tiles of 16 tokens (measured: 16 / 32 / 64 take 172 / 256 / 409 ms)
pub const BMAX: usize = 64;
/// Bytes taken by the attention weight table of one launch: tiles are processed in parts
const PSLICE: usize = 64 << 20;
const RING: usize = 32;
/// State of linear attention S: [head 32][128][128] FP16 (FP32 is not allowed in storage, computation in FP32 registers)
const SBYTES: usize = 32 * 128 * 128 * 2;
/// Bytes taken by the quad scores of one launch: selection also goes in parts
const SSLICE: usize = 64 << 20;
/// A tile sees no more quads than this: each of 16 tokens has its 512 best and its own unfinished one
const UNION: usize = 16 * 512 + 8;
/// Largest context: the quad number in a list is 16 bits
pub const MAXCTX: usize = 1 << 18;
/// Layers whose input the drafter reads
pub const TAPS: usize = 5;

/// A batch larger than one tile: decays and the linear layer history ring are computed by separate kernels (is_wide in q4.h)
fn tiles_gt1(n: usize) -> bool {
    n > 16
}
pub fn full(il: usize) -> bool {
    il % 4 == 3
}

#[derive(Default)]
struct Arena(usize);
impl Arena {
    fn take(&mut self, n: usize) -> usize {
        let at = self.0;
        self.0 += n.next_multiple_of(256);
        at
    }
}

#[derive(Clone, Copy)]
/// State of a linear attention layer; `slow` lies in the slow zone (agents 1.. of a multi-agent batch)
struct LinSt {
    slow: bool,
    ring: usize,
    s: usize,
    pd: usize,
    pk: usize,
    pl: usize,
}
#[derive(Clone, Copy)]
/// KV and indexer keys of full attention: k, v, s and pool are offsets in chat memory, iring there or in the fast zone
struct AttSt {
    /// iring in the slow zone
    slow: bool,
    k: usize,
    v: usize,
    s: usize,
    pool: usize,
    iring: usize,
}
/// The layout a chat KV starts with, quads (8K positions)
const QC0: usize = 2048;
/// Where K, V, s and pool of each layer lie if `qc` quads are laid out; arrays are aligned to a pool chunk
fn kv_layout(qc: usize, st: [usize; 4]) -> (Vec<[usize; 4]>, usize) {
    let mut at = 0;
    let v = (0..LAYERS)
        .map(|il| {
            if full(il) {
                st.map(|s| {
                    let o = at;
                    at += (qc * s).next_multiple_of(CHUNK);
                    o
                })
            } else {
                [0; 4]
            }
        })
        .collect();
    (v, at)
}
/// Chat KV for `pos` positions: in portions of 512 quads (attention reads ahead). true means it moved and tables must be rewritten
fn kv_ensure(chat: &mut Region, att: &mut [AttSt], qc: &mut usize, st: [usize; 4], ctx: usize, pos: usize) -> Res<bool> {
    let cap = (ctx / 4 + 1).next_multiple_of(64);
    let q = (pos / 4 + 1).next_multiple_of(512).min(cap);
    let mut moved = false;
    if q > *qc {
        let nq = q.next_power_of_two().min(cap);
        let ((old, _), (new, len)) = (kv_layout(*qc, st), kv_layout(nq, st));
        // A chunk belongs to the array with the largest start not beyond it
        let mut parts: Vec<(usize, usize)> = (0..LAYERS).filter(|&il| full(il)).flat_map(|il| (0..4).map(move |k| (il, k))).map(|(il, k)| (old[il][k], new[il][k])).collect();
        parts.sort();
        chat.moved(len, |o| {
            let (a, b) = parts[parts.partition_point(|p| p.0 <= o) - 1];
            b + (o - a)
        })?;
        for il in (0..LAYERS).filter(|&il| full(il)) {
            [att[il].k, att[il].v, att[il].s, att[il].pool] = new[il];
        }
        *qc = nq;
        moved = true;
    }
    for il in (0..LAYERS).filter(|&il| full(il)) {
        let a = att[il];
        for (off, s) in [a.k, a.v, a.s, a.pool].into_iter().zip(st) {
            chat.ensure(off, q * s)?;
        }
    }
    Ok(moved)
}
/// Working buffers. Everything after `x` lives inside one block and shares one place
struct Work {
    emb: usize,
    res: usize,
    /// Remainder of a long batch: FP16 wide tiles and stream scales (q4_hcw.cpp); `res` is then free
    rw: usize,
    ks: usize,
    nrm: usize,
    inj: usize,
    out: usize,
    x: usize,
    flat: usize,
    xn: usize,
    lo: usize,
    lt: usize,
    up: usize,
    cin: usize,
    pring: usize,
    mt: usize,
    rope: usize,
    small: usize,
    logits: usize,
    top: usize,
    taps: usize,
    l: [usize; 9],
    a: [usize; 13],
    f: [usize; 15],
}

/// Needed logits: only of the last token or of all (at most MAXOUT)
#[derive(Clone, Copy, PartialEq)]
pub enum Head {
    None,
    Last,
    All,
}
/// Candidates of one token, best to worst
pub type Top = Vec<(i32, f32)>;

/// Collector of second moment matrices H = X^T X for data-aware quantization
struct Calib {
    h_gpu: Buf,
    map: HashMap<String, (usize, Vec<f32>)>,
    tokens: usize,
}

pub struct Engine {
    pub g: Gguf,
    pub st: Store,
    ngram: Ngram,
    /// Embedding table as in the file: 0.3 GB of ordinary memory instead of a disk read on every pass
    emb: Vec<u8>,
    k: Work,
    lin: Vec<LinSt>,
    att: Vec<AttSt>,
    /// Memory of the active agent: KV of all layers (and states if the agent is not slot zero)
    pub(crate) chat: Region,
    /// States of the active agent (except slot zero: its states are in the fast zone)
    pub(crate) head: Option<Region>,
    /// For how many quads of positions the active agent's KV is laid out
    qc: usize,
    /// State layout of a new agent
    shape: multi::Shape,
    /// n-gram history ring of the active agent: (slow zone, offset)
    pring: (bool, usize),
    /// Position limit of the active agent
    room: usize,
    /// States of inactive agents; None at the place of the active one
    slots: Vec<Option<multi::SlotSt>>,
    /// Active agent: its state is in the fields lin/att/pring/tokens/…
    cur: usize,
    /// Tables of the multi-agent batch in the fast zone: MLin and MAtt [layer][agent], n-gram rings [agent], tiles and rope
    mt: usize,
    mt_pin: Pinned,
    pub ctx: usize,
    /// All accepted tokens: needed by the n-gram hash
    pub tokens: Vec<i32>,
    /// IMRoPE coordinates `[t, h, w]` and cache key tokens (with negative image marks)
    pub coords: Vec<[i32; 3]>,
    pub cache_tokens: Vec<i32>,
    /// Tokens accepted in the last tile of the previous batch
    pub(crate) m: usize,
    /// Layers whose input is stored for the drafter
    pub tap_layers: Vec<usize>,
    /// Fast memory spare for the drafter: (offset, size)
    pub extra: (usize, usize),
    /// Drafter KV of the active agent: (slow zone, offset)
    dkv: (bool, usize),
    /// Compute the whole output matrix without the coarse step (TIGHTFIT_HEAD=full)
    full_head: bool,
    tmp: (usize, usize),
    /// Bits per value in KV
    vb: usize,
    /// A quad needed by fewer than `few` tokens of a tile is not read; 1 reads all (TIGHTFIT_FEW, changes the output)
    few: c_int,
    /// 4-bit KV keys (TIGHTFIT_K=4): two coordinates per byte in the cache; passed to the kernel as bit 16 of vb
    k4: bool,
    calib: Option<RefCell<Calib>>,
    /// Counter of real traffic on decode passes (enabled by TIGHTFIT_TRAFFIC=1): (bytes, layer_passes)
    pub traffic_bytes: Option<RefCell<(u64, u64)>>,
    /// Coherent host buffer for the n-gram tile of a short batch (filled in parallel with layer 0)
    ng_pin: Pinned,
    /// Coherent host buffer for the input of a short batch (emb + rope) without hipMemcpy and aql_wait
    in_pin: Pinned,
    /// Largest batch of the narrow (quantized) path (TIGHTFIT_NARROW, 16 by default); longer ones use FP16 wide tiles
    wmax: usize,
}

/// Called after each layer: (engine, layer, tokens)
pub type Probe<'a> = dyn FnMut(&Engine, usize, usize) -> Res<()> + 'a;

impl Drop for Engine {
    /// Memory must not be released while the queue is not empty
    fn drop(&mut self) {
        unsafe { tf_sync() };
    }
}

/// Verification tree masks: ancestors and depths at 4 bits per node, descendant masks; a chain has tree_p = 0
struct TreeMasks {
    tree_p: u64,
    tree_d: u64,
    desc: [u16; 16],
    depth: [u8; 16],
    max_d: usize,
}
impl TreeMasks {
    fn new(parent: Option<&[i32]>, n: usize) -> Self {
        let mut t = Self { tree_p: 0, tree_d: 0, desc: [0; 16], depth: [0; 16], max_d: n.saturating_sub(1) };
        let Some(ps) = parent else { return t };
        let mut anc = [0u16; 16];
        t.max_d = 0;
        for (i, &p) in ps.iter().enumerate() {
            if p >= 0 {
                assert!((p as usize) < i);
                t.depth[i] = t.depth[p as usize] + 1;
                t.tree_p |= ((p as u64 + 1) & 15) << (i * 4);
                t.tree_d |= ((t.depth[i] as u64) & 15) << (i * 4);
                t.max_d = t.max_d.max(t.depth[i] as usize);
            }
            anc[i] = (if p >= 0 { anc[p as usize] } else { 0 }) | (1u16 << i);
            for k in 0..=i {
                if (anc[i] >> k) & 1 != 0 {
                    t.desc[k] |= 1u16 << i;
                }
            }
        }
        t
    }
}

pub struct Opts {
    pub ctx: usize,
    pub heat: Option<Vec<u32>>,
    /// How many bytes to ask for in the fast zone
    pub cap: usize,
    /// Drafter matrices and its working memory
    pub mats: Vec<(String, GgmlType, usize, Vec<u8>)>,
    pub extra: usize,
    pub tap_layers: Vec<usize>,
    /// Drafter KV bytes per agent
    pub dkv: usize,
    /// What to requantize the dense Q8_0 matrices of the main model into
    pub dense: GgmlType,
    pub dense_mode: DenseMode,
    /// Compute full logits of all 248320 tokens even at n <= 16 (needed by q4-bench nll)
    pub full_head: bool,
}
impl Default for Opts {
    fn default() -> Self {
        let dense_mode = DenseMode::from_env();
        Self {
            ctx: 8192,
            heat: None,
            cap: tightfit_hip::zone::fast_budget_bytes(),
            mats: Vec::new(),
            extra: 0,
            tap_layers: Vec::new(),
            dkv: 0,
            dense: dense_mode.target_type(),
            dense_mode,
            full_head: tightfit_hip::config::var("TIGHTFIT_HEAD").is_ok_and(|x| x == "full"),
        }
    }
}

impl Engine {
    pub fn open(model: &str, table: &str, mut o: Opts) -> Res<Self> {
        let mut g = Gguf::open(model).map_err(|e| format!("[tightfit-engine] {model}: {e}"))?;
        if o.dense_mode == DenseMode::Q5K && !tightfit_hip::config::is_set("TIGHTFIT_DENSE") {
            o.dense_mode = DenseMode::resolve_for(&g);
            o.dense = o.dense_mode.target_type();
        }
        let gguf_sig = gguf_signature(&g);
        let overrides = if let Some(cpath) = cache_path(model, o.dense_mode) {
            match read_cache(&cpath, gguf_sig, o.dense_mode)? {
                Some(m) => Some(m),
                None => {
                    drop(g);
                    Self::build_dense_cache(model, table, &cpath, o.dense_mode, o.heat.as_deref(), o.cap, None)?;
                    g = Gguf::open(model).map_err(|e| format!("[tightfit-engine] {model}: {e}"))?;
                    Some(read_cache(&cpath, gguf_sig, o.dense_mode)?.ok_or("[tightfit-engine] could not read the cache that was just created")?)
                }
            }
        } else {
            None
        };
        let ngram = Ngram::open(&g, table)?;
        let ctx = o.ctx.next_multiple_of(64);
        if ctx > MAXCTX {
            return Err(format!("[tightfit-engine] context {ctx} is larger than {MAXCTX}"));
        }
        let (cap, tn) = ((ctx / 4 + 1).next_multiple_of(64), BATCH / 16);
        let wmax: usize = tightfit_hip::config::num("TIGHTFIT_NARROW", BMAX).clamp(16, 256) / 16 * 16;
        ck(unsafe { q4_wmax(wmax as c_int) })?;
        println!("{}", tightfit_hip::config::report());
        let vb = if tightfit_hip::config::var("TIGHTFIT_V").is_ok_and(|x| x == "4") { 4 } else { 3 };
        // KV keys: 8 bits or 4 bits (two coordinates per byte), both after a Hadamard 256
        let k4 = tightfit_hip::config::var("TIGHTFIT_K").is_ok_and(|x| x == "4");
        let sel = (SSLICE / (64 * cap)).clamp(1, tn) * 16;
        let mut a = Arena::default();
        let extra = (a.take(o.extra), o.extra);
        let lin = (0..LAYERS).map(|il| multi::lin_st(il, &mut a, false)).collect();
        // [tightfit-engine] Chats are created on request; KV lives at its own addresses and grows in chunks
        let mut hd = Arena::default();
        let shape = multi::Shape::new(&mut hd, o.dkv);
        let skip = hd.0.next_multiple_of(CHUNK);
        let strides = [if k4 { 1024 } else { 2048 }, 256 * vb, 32, 256];
        let (kv0, kv_len) = kv_layout(QC0.min(cap), strides);
        let att = (0..LAYERS).map(|il| multi::att_st(il, kv0[il], &mut a, false)).collect::<Vec<_>>();
        let b = BATCH;
        let mut k = Work {
            emb: a.take(b * D * 4),
            res: a.take(b * HW * 4),
            rw: a.take(b * HW * 2),
            ks: a.take(b * 16),
            nrm: a.take(b * 16),
            inj: a.take(b * 16),
            out: a.take(b * D * 2),
            x: a.take(tn * (D + 64) * 32),
            flat: a.take(b * (D + 64) * 2),
            pring: a.take(RING * HW * 2),
            mt: a.take(multi::MT_BYTES),
            rope: a.take((b + 8) * 256),
            small: a.take(MAXOUT * HW * 4),
            logits: a.take(MAXOUT * VOCAB.next_multiple_of(64) * 2),
            top: a.take(MAXOUT * VOCAB.div_ceil(1024) * 64 * 8),
            taps: a.take(if o.tap_layers.is_empty() { 4 } else { b * D * TAPS * 2 }),
            xn: 0,
            lo: 0,
            lt: 0,
            up: 0,
            cin: 0,
            l: [0; 9],
            a: [0; 13],
            f: [0; 15],
        };
        // Blocks run one after another, so their temporary buffers overlap
        let base = a.0;
        let mut end = base;
        let mut part = |f: &mut dyn FnMut(&mut Arena)| {
            let mut s = Arena(base);
            f(&mut s);
            end = end.max(s.0);
        };
        part(&mut |s| {
            k.xn = s.take(tn * (HW + 256) * 32);
            k.lo = s.take(b * 260 * 2 * 8);
            k.lt = s.take(tn * (256 + 8) * 32);
            k.up = s.take(b * HW * 2);
            k.cin = s.take(b * HW * 2);
        });
        part(&mut |s| k.l = [b * 12288 * 2, b * 64 * 2, b * 2048 * 4, b * 2048 * 4, b * 4096 * 2, tn * 32 * 32 * 4, tn * 16 * 512 * 4, b * 4096 * 2, tn * (4096 + 128) * 32].map(|n| s.take(n)));
        part(&mut |s| {
            let y = [b * 8192 * 2, b * 512 * 2, b * 512 * 2, b * 512 * 2, b * 128 * 2];
            let w = [tn * 16 * 256 * 32, tn * 4 * 128 * 32, sel * cap * 4, sel * cap, tn * cap * 4, tn * 4];
            let z = [PSLICE + PSLICE / 64, tn * (4096 + 128) * 32];
            k.a = std::array::from_fn(|i| s.take(*y.iter().chain(&w).chain(&z).nth(i).unwrap()));
        });
        let mt = (b * 8 / 32 + 256) * 2; // expert tiles, as the max in experts()
        part(&mut |s| {
            k.f = [b * 257 * 8, b * 32, b * 32, b * 4, mt * 80, 256, b * 32, mt * (D + 64) * 32, mt * 16 * D * 2, mt * 528 * 32, b * 1024 * 2, b * D * 2, tn * 528 * 32, mt * 64, b * 4]
                .map(|n| s.take(n))
        });
        let st = Store::load(&g, end, &o.mats, o.heat.as_deref(), o.cap, o.dense, 0, overrides.as_ref())?;
        let chat = Region::new(kv_len, 0, false)?;
        let slots = (0..multi::MAXSLOTS).map(|_| None).collect();
        let t = g.tensor("token_embd.weight").ok_or("[tightfit-engine] no token_embd")?;
        let mut emb = vec![0u8; t.bytes];
        g.read(t, 0, &mut emb).map_err(|e| e.to_string())?;
        println!(
            "[tightfit-engine] zones (ctx={ctx}): fast {:.2} GB (budget {:.2} GB: scratch+state {:.2}, dense+draft {:.2}, experts {}/{} = {:.1} % / {:.2} GB), slow {:.2} GB (chat state {:.2}, experts {}/{} = {:.1} % / {:.2} GB); host wide {:.2} + emb {:.2} GB",
            st.fast.len() as f64 / 1e9,
            st.cap_fast as f64 / 1e9,
            end as f64 / 1e9,
            st.fast_dense_bytes as f64 / 1e9,
            st.fast_exp_cnt,
            st.total_exp_cnt,
            st.hot * 100.0,
            st.fast_exp_bytes as f64 / 1e9,
            st.slow.as_ref().map_or(0, |b| b.len()) as f64 / 1e9,
            skip as f64 / 1e9,
            st.total_exp_cnt - st.fast_exp_cnt,
            st.total_exp_cnt,
            (1.0 - st.hot) * 100.0,
            st.slow_exp_bytes as f64 / 1e9,
            st.wide_bytes as f64 / 1e9,
            emb.len() as f64 / 1e9,
        );
        let (pring, mt) = ((false, k.pring), k.mt);
        let mut e = Self {
            g,
            st,
            ngram,
            emb,
            k,
            lin,
            att,
            chat,
            head: None,
            qc: QC0.min(cap),
            shape,
            pring,
            room: ctx,
            slots,
            cur: 0,
            mt,
            mt_pin: Pinned::new(multi::PIN_BYTES)?,
            ctx,
            tokens: Vec::new(),
            coords: Vec::new(),
            cache_tokens: Vec::new(),
            m: 0,
            full_head: o.full_head,
            tap_layers: o.tap_layers,
            extra,
            tmp: (base, end - base),
            vb,
            dkv: (false, extra.0),
            few: tightfit_hip::config::var("TIGHTFIT_FEW").ok().and_then(|v| v.parse().ok()).unwrap_or(1),
            k4,
            calib: None,
            traffic_bytes: tightfit_hip::config::var("TIGHTFIT_TRAFFIC").is_ok().then(|| RefCell::new((0, 0))),
            ng_pin: Pinned::new((D + 64) * 16 * 2 * (BMAX / 16))?,
            in_pin: Pinned::new(BMAX * D * 4 + (MAXOUT + 8) * 256)?,
            wmax,
        };
        // Unfilled quad places enter the sums with weight 0: garbage in them would give NaN
        e.reset()?;
        e.write_tables()?;
        Ok(e)
    }

    /// Records the second moment matrix of the input in the wide layout while calibration is active
    fn calib_record(&self, key: &str, n_in: usize, x_off: usize, n: usize) -> Res<()> {
        let Some(ref cell) = self.calib else { return Ok(()) };
        if !self.wide(n) {
            return Ok(());
        }
        let mut c = cell.borrow_mut();
        let bytes = n_in * n_in * 4;
        ck(unsafe { tf_zero(c.h_gpu.at(0, bytes), bytes) })?;
        ck(unsafe { q4_calib_h(self.b(x_off), c.h_gpu.at(0, bytes), n_in as u32, n as c_int) })?;
        ck(unsafe { tf_sync() })?;
        let mut tmp = vec![0u8; bytes];
        c.h_gpu.read(0, &mut tmp)?;
        let entry = c.map.entry(key.to_string()).or_insert_with(|| (n_in, vec![0.0f32; n_in * n_in]));
        for (dst, src) in entry.1.iter_mut().zip(tmp.chunks_exact(4)) {
            *dst += f32::from_le_bytes(src.try_into().unwrap());
        }
        Ok(())
    }

    /// Calibration on the uncompressed model (TIGHTFIT_DENSE=8) + GPTQ quantization + writing the .inkq cache to disk
    pub fn build_dense_cache(model: &str, table: &str, out_path: &Path, mode: DenseMode, heat: Option<&[u32]>, cap: usize, calib_files: Option<&str>) -> Res<()> {
        let t0 = Instant::now();
        let env_files = tightfit_hip::config::var("TIGHTFIT_CALIB").ok();
        let list_str = calib_files.or(env_files.as_deref()).map(str::to_string).unwrap_or_else(|| {
            if Path::new("tests/prompts/mix_code.txt").exists() {
                "tests/prompts/mix_code.txt,tests/prompts/mix_russian.txt,tests/prompts/mix_english.txt".into()
            } else {
                "engine/tests/prompts/mix_code.txt,engine/tests/prompts/mix_russian.txt,engine/tests/prompts/mix_english.txt".into()
            }
        });
        let mut calib_text = String::new();
        let mut calib_sig: u64 = 0xcbf2_9ce4_8422_2325;
        for p in list_str.split(',') {
            let s = std::fs::read_to_string(p).map_err(|e| format!("[tightfit-engine] calibration {p}: {e}"))?;
            for &b in p.as_bytes().iter().chain(s.as_bytes()) {
                calib_sig ^= b as u64;
                calib_sig = calib_sig.wrapping_mul(0x0000_0100_0000_01b3);
            }
            calib_text.push_str(&s);
            calib_text.push('\n');
        }

        let mut e = Self::open(
            model,
            table,
            Opts { ctx: 8192, heat: heat.map(|h| h.to_vec()), cap, mats: Vec::new(), extra: 0, tap_layers: Vec::new(), dkv: 0, dense: GgmlType::Q8_0, dense_mode: DenseMode::Q8_0, full_head: false },
        )?;
        let tk = Tok::new(&e.g)?;
        let toks = tk.encode(&calib_text);
        if toks.len() < 32 {
            return Err(format!("[tightfit-engine] too few calibration tokens: {}", toks.len()));
        }
        e.calib = Some(RefCell::new(Calib { h_gpu: Buf::new(4096 * 4096 * 4)?, map: HashMap::new(), tokens: 0 }));

        let t_cal = Instant::now();
        let usable = toks.len() - if toks.len() % BATCH <= 16 { toks.len() % BATCH } else { 0 };
        for c in toks[..usable].chunks(BATCH) {
            if e.pos() + c.len() > e.ctx {
                e.reset()?;
            }
            e.forward(c, Head::None, 1, None)?;
            e.calib.as_ref().unwrap().borrow_mut().tokens += c.len();
        }
        let mut calib = e.calib.take().unwrap().into_inner();
        let n_tok = calib.tokens;
        drop(e);
        println!("[tightfit-engine] collecting H ({n_tok} tok from {list_str}): {:.1} s", t_cal.elapsed().as_secs_f64());

        let t_q = Instant::now();
        let g = Gguf::open(model).map_err(|e| format!("[tightfit-engine] {model}: {e}"))?;
        let gguf_sig = gguf_signature(&g);
        let to_ty = mode.target_type();

        // Group matrices by the name of the input space H
        let mut groups: HashMap<String, Vec<String>> = HashMap::new();
        for il in 0..LAYERS {
            if full(il) {
                for p in ["attn_q", "attn_k", "attn_v"] {
                    groups.entry(format!("blk.{il}.x_attn")).or_default().push(format!("blk.{il}.{p}.weight"));
                }
                groups.entry(format!("blk.{il}.a_out")).or_default().push(format!("blk.{il}.attn_output.weight"));
            } else {
                for p in ["attn_qkv_gate", "ssm_beta_alpha"] {
                    groups.entry(format!("blk.{il}.x_attn")).or_default().push(format!("blk.{il}.{p}.weight"));
                }
                groups.entry(format!("blk.{il}.l_out")).or_default().push(format!("blk.{il}.ssm_out.weight"));
            }
            groups.entry(format!("blk.{il}.x_ffn")).or_default().push(shared(il, "gate_up"));
            groups.entry(format!("blk.{il}.shexp")).or_default().push(shared(il, "down"));
        }
        for p in ["ple_key", "ple_value"] {
            let name = format!("blk.1.{p}.weight");
            if let Some(t) = g.tensor(&name) {
                if t.ty == GgmlType::Q8_0 {
                    groups.entry("blk.1.ple".into()).or_default().push(name);
                }
            }
        }

        let mut items: Vec<(String, Vec<String>, usize, Vec<f32>)> = Vec::with_capacity(groups.len());
        for (space, mats) in groups {
            let (n_in, mut h) = calib.map.remove(&space).ok_or(format!("[tightfit-engine] no Hessian for {space}"))?;
            let inv_t = 1.0 / n_tok as f32;
            for v in &mut h {
                *v *= inv_t;
            }
            items.push((space, mats, n_in, h));
        }
        items.sort_by(|a, b| a.0.cmp(&b.0));

        let threads = std::thread::available_parallelism().map_or(8, |n| n.get()).min(8);
        let mut results: Vec<(String, GgmlType, usize, usize, Vec<u8>)> = Vec::new();
        let total_spaces = items.len();
        let mut done_spaces = 0usize;
        for chunk in items.chunks_mut(threads) {
            let factors: Vec<Res<GptqFactor>> = std::thread::scope(|sc| {
                let handles: Vec<_> = chunk
                    .iter_mut()
                    .map(|(_, _, n_in, h)| {
                        let n = *n_in;
                        let h_vec = std::mem::take(h);
                        sc.spawn(move || GptqFactor::from_hessian(n, &h_vec))
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for ((_, mats, n_in, _), factor) in chunk.iter().zip(factors) {
                let factor = factor?;
                let n_in = *n_in;
                for name in mats {
                    let (w, rows) = if let Some(prefix) = name.strip_suffix("gate_up_shexp.weight") {
                        let tg = g.tensor(&format!("{prefix}gate_shexp.weight")).ok_or("[tightfit-engine] no gate_shexp")?;
                        let tu = g.tensor(&format!("{prefix}up_shexp.weight")).ok_or("[tightfit-engine] no up_shexp")?;
                        let mut raw = vec![0u8; tg.bytes + tu.bytes];
                        g.read(tg, 0, &mut raw[..tg.bytes]).map_err(|e| e.to_string())?;
                        g.read(tu, 0, &mut raw[tg.bytes..]).map_err(|e| e.to_string())?;
                        (values_of(tg.ty, &raw), tg.dims[1] + tu.dims[1])
                    } else {
                        let t = g.tensor(name).ok_or(format!("[tightfit-engine] no {name}"))?;
                        let mut raw = vec![0u8; t.bytes];
                        g.read(t, 0, &mut raw).map_err(|e| e.to_string())?;
                        (values_of(t.ty, &raw), t.dims[1])
                    };
                    if is_dense_proj(name) {
                        let q = match to_ty {
                            GgmlType::Q4_K => quant_q4k_gptq(&w, rows, &factor),
                            _ => return Err(format!("[tightfit-engine] GPTQ for {to_ty:?} is not implemented")),
                        };
                        results.push((name.clone(), to_ty, n_in, rows, q));
                    }
                }
            }
            done_spaces += chunk.len();
            println!("[tightfit-engine] GPTQ progress: {done_spaces}/{total_spaces} spaces ({:.1} s)", t_q.elapsed().as_secs_f64());
        }
        write_cache(out_path, gguf_sig, calib_sig, mode, &results)?;
        println!("[tightfit-engine] GPTQ {mode:?} ({} matrices): {:.1} s, {:.1} s in total -> {}", results.len(), t_q.elapsed().as_secs_f64(), t0.elapsed().as_secs_f64(), out_path.display());
        Ok(())
    }

    /// New dialog. The KV need not be cleared: the position closes it
    pub fn reset(&mut self) -> Res<()> {
        // Chat memory is zeroed only by a kernel (tightfit_hip::Region)
        let z = |slow: bool, at: usize, n: usize| if slow { self.head.as_ref().unwrap().zero(at, n) } else { ck(unsafe { tf_zero(self.b(at), n) }) };
        for il in 0..LAYERS {
            if full(il) {
                z(self.att[il].slow, self.att[il].iring, RING * 256)?;
            } else {
                z(self.lin[il].slow, self.lin[il].ring, RING * HW * 2)?;
                z(self.lin[il].slow, self.lin[il].s, SBYTES)?;
            }
        }
        z(self.pring.0, self.pring.1, RING * HW * 2)?;
        self.tokens.clear();
        self.coords.clear();
        self.cache_tokens.clear();
        self.m = 0;
        Ok(())
    }
    /// Attach the KV of the active chat for `pos` positions
    pub(crate) fn ensure_kv(&mut self, pos: usize) -> Res<()> {
        let (st, ctx) = (self.kv_strides(), self.ctx);
        if kv_ensure(&mut self.chat, &mut self.att, &mut self.qc, st, ctx, pos)? {
            self.write_tables()?;
        }
        Ok(())
    }
    /// Bytes per quad of positions in K, V, s and pool
    pub(crate) fn kv_strides(&self) -> [usize; 4] {
        [if self.k4 { 1024 } else { 2048 }, 256 * self.vb, 32, 256]
    }
    /// Everything that cannot be restored from the position: linear attention states and history rings
    pub(crate) fn state_parts(&self) -> Vec<Part> {
        let mut v = vec![(Zone::of(self.pring.0), self.pring.1, RING * HW * 2)];
        for il in 0..LAYERS {
            let (l, a) = (&self.lin[il], &self.att[il]);
            if full(il) {
                v.push((Zone::of(a.slow), a.iring, RING * 256));
            } else {
                v.extend([(l.ring, RING * HW * 2), (l.s, SBYTES), (l.pd, 16 * 4096 * 2), (l.pk, 16 * 2048 * 4), (l.pl, 32 * 32 * 2)].map(|(o, n)| (Zone::of(l.slow), o, n)));
            }
        }
        v
    }
    /// KV of the first `n` tokens
    pub(crate) fn kv_parts(&self, n: usize) -> Vec<Part> {
        let q = n.div_ceil(4);
        self.att.iter().enumerate().filter(|x| full(x.0)).flat_map(|(_, a)| [a.k, a.v, a.s, a.pool].into_iter().zip(self.kv_strides()).map(move |(o, s)| (Zone::Kv, o, q * s))).collect()
    }
    /// Bytes per quad in each KV piece, for the disk cache
    pub fn kv_part_strides(&self) -> Vec<usize> {
        self.kv_parts(4).iter().map(|p| p.2).collect()
    }
    pub fn kv_bytes(&self, n: usize) -> usize {
        self.kv_parts(n).iter().map(|p| p.2).sum()
    }
    pub fn pos(&self) -> usize {
        self.tokens.len()
    }
    /// A long batch is multiplied by wide FP16 copies of the matrices and keeps inputs as wide tiles; up to `wmax` is the narrow quantized path
    fn wide(&self, n: usize) -> bool {
        n > self.wmax
    }
    /// Signature of the model and context settings for cache keys
    pub fn model_sig(&self, has_drafter: bool) -> u64 {
        let mut h = gguf_signature(&self.g);
        for v in [self.ctx as u64, self.vb as u64, self.few as u64, u64::from(has_drafter), 3] {
            h ^= v.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            h = h.rotate_left(13);
        }
        if self.k4 {
            h ^= 0x4b34_4b34_4b34_4b34; // a K4 cache does not mix with a regular one
        }
        h
    }
    pub fn next_pos(&self) -> i32 {
        self.coords.last().map_or(0, |c| c[0].max(c[1]).max(c[2]) + 1)
    }
    /// Drop the last `n` tokens of the last batch (the batch is at most 16 and n is smaller than it)
    pub fn rollback(&mut self, n: usize) {
        assert!(n < self.m || n == 0, "[tightfit-engine] rollback {n} of {}", self.m);
        self.m -= n;
        self.tokens.truncate(self.tokens.len() - n);
        self.coords.truncate(self.coords.len() - n);
        self.cache_tokens.truncate(self.cache_tokens.len() - n);
    }

    /// Only for time measurements (q4-bench pass): return the position to `pos` and the number of corrections to `m`.
    /// Linear attention states are not rolled back, the output is wrong afterwards
    pub fn bench_rewind(&mut self, pos: usize, m: usize) {
        self.tokens.truncate(pos);
        self.coords.truncate(pos);
        self.cache_tokens.truncate(pos);
        self.m = m;
    }

    /// Scratch area (offset, size): free between passes
    pub fn scratch(&self) -> (usize, usize) {
        self.tmp
    }
    /// Drafter KV of the active agent
    pub(crate) fn draft_kv(&self) -> (bool, usize) {
        self.dkv
    }
    /// Address in the fast or slow zone
    pub(crate) fn zp(&self, slow: bool, off: usize) -> P {
        if slow {
            self.head.as_ref().unwrap().at(off, 4)
        } else {
            self.b(off)
        }
    }
    fn kv(&self, off: usize) -> P {
        self.chat.at(off, 4)
    }
    pub fn b(&self, off: usize) -> P {
        self.st.fast.at(off, 4)
    }
    fn vec(&self, n: &str) -> P {
        self.b(*self.st.vecs.get(n).unwrap_or_else(|| panic!("[tightfit-engine] no tensor {n}")))
    }
    pub fn mat(&self, n: &str) -> Mat {
        *self.st.mats.get(n).unwrap_or_else(|| panic!("[tightfit-engine] no matrix {n}"))
    }
    pub fn mul(&self, name: &str, x: usize, y: usize, n: usize) -> Res<()> {
        self.prep(x, self.mat(name).n_in, n)?;
        self.mul_ready(name, x, y, n)
    }
    /// Prepare input `x`; after that it can be multiplied by several matrices at once
    pub fn prep(&self, x: usize, n_in: usize, n: usize) -> Res<()> {
        if self.wide(n) {
            return Ok(());
        }
        ck(unsafe { q4_prep(self.b(x), n_in as u32, n as c_int, 1) })
    }
    /// One input for several matrices: the multiplications run at once
    pub fn muls(&self, x: usize, n: usize, list: &[(&str, usize)]) -> Res<()> {
        self.prep(x, self.mat(list[0].0).n_in, n)?;
        ck(unsafe { tf_par(1) })?;
        for &(name, y) in list {
            self.mul_ready(name, x, y, n)?;
        }
        ck(unsafe { tf_par(0) })
    }
    /// Quantized matrices for any number of tokens in tiles of 16: drafter matrices have no wide copy, and its batched block is longer than wmax
    pub(crate) fn muls_narrow(&self, x: usize, n: usize, list: &[(&str, usize)]) -> Res<()> {
        ck(unsafe { q4_prep(self.b(x), self.mat(list[0].0).n_in as u32, n as c_int, 1) })?;
        ck(unsafe { tf_par(1) })?;
        for &(name, y) in list {
            let m = self.mat(name);
            ck(unsafe { q4_mul(m.ty as c_int, self.b(m.at), self.b(x), self.b(y), m.n_in as u32, m.rows as u32, n as c_int) })?;
        }
        ck(unsafe { tf_par(0) })
    }
    /// Multiplication by an already prepared dense input (n <= 8, without q4_prep)
    pub fn mul_dense_only(&self, name: &str, x: usize, y: usize, n: usize) -> Res<()> {
        let m = self.mat(name);
        ck(unsafe { q4_mul_dense(m.ty as c_int, self.b(m.at), self.b(x), self.b(y), m.n_in as u32, m.rows as u32, n as c_int) })
    }
    fn mul_dense(&self, name: &str, x: usize, y: usize, n: usize) -> Res<()> {
        if n <= 8 {
            self.mul_dense_only(name, x, y, n)
        } else {
            self.mul(name, x, y, n)
        }
    }
    fn muls_dense(&self, x: usize, n: usize, list: &[(&str, usize)]) -> Res<()> {
        if n > 8 {
            return self.muls(x, n, list);
        }
        ck(unsafe { tf_par(1) })?;
        for &(name, y) in list {
            self.mul_dense_only(name, x, y, n)?;
        }
        ck(unsafe { tf_par(0) })
    }
    /// Multiplication by an already prepared input
    pub fn mul_ready(&self, name: &str, x: usize, y: usize, n: usize) -> Res<()> {
        let m = self.mat(name);
        if self.wide(n) {
            assert!(m.wide > 0, "[tightfit-engine] {name}: no copy for the prompt");
            return ck(unsafe { q4_wide(self.st.wide.at(m.wide), self.b(x), self.b(y), m.n_in as u32, m.rows as u32, n as c_int) });
        }
        ck(unsafe { q4_mul(m.ty as c_int, self.b(m.at), self.b(x), self.b(y), m.n_in as u32, m.rows as u32, n as c_int) })
    }

    /// Mixer: the output of the previous block is added to the residual `res`, the input `x` is made from the residual. `pre` is a name like "blk.3.hc_attn"; "output_hc" is the last
    fn mix(&self, res: usize, pre: &str, add: bool, flat: bool, n: usize) -> Res<()> {
        if self.wide(n) {
            return self.mix_wide(pre, add, flat, n);
        }
        let (k, ni, last) = (&self.k, n as c_int, pre == "output_hc");
        let down = if last { "output_hc_down.weight".into() } else { format!("{pre}_down_inject.weight") };
        let rows = self.mat(&down).rows as c_int;
        let (out, inj) = if add { (self.b(k.out), self.b(k.inj)) } else { (null_mut(), null_mut()) };
        unsafe {
            ck(q4_hcadd(self.b(res), out, inj, self.b(k.nrm), ni))?;
            ck(q4_hcnorm(self.b(res), self.b(k.nrm), self.vec(&format!("{pre}_norm.weight")), self.b(k.xn), ni))?;
            self.mul_dense(&down, k.xn, k.lo, n)?;
            ck(q4_hclo(self.b(k.lo), self.b(k.lt), if last { null_mut() } else { self.b(k.inj) }, rows, ni, null_mut()))?;
            self.mul_dense(&format!("{pre}_up.weight"), k.lt, k.up, n)?;
            ck(q4_hcmix(self.b(k.xn), self.b(k.up), self.b(k.x), if flat { self.b(k.flat) } else { null_mut() }, ni))
        }
    }

    /// The same for a long batch. Without `add` the residual is ready and its norms are known
    fn mix_wide(&self, pre: &str, add: bool, flat: bool, n: usize) -> Res<()> {
        let (k, ni, down) = (&self.k, n as c_int, format!("{pre}_down_inject.weight"));
        if add {
            self.add_wide(true, n)?;
        }
        unsafe {
            self.mul(&down, k.rw, k.lo, n)?;
            ck(q4_hclo(self.b(k.lo), self.b(k.lt), self.b(k.inj), self.mat(&down).rows as c_int, ni, self.b(k.nrm)))?;
            let up = self.st.wide.at(self.mat(&format!("{pre}_up.weight")).wide);
            ck(q4_upmix(up, self.b(k.lt), self.b(k.rw), self.b(k.nrm), self.vec(&format!("{pre}_norm.weight")), self.b(k.x), if flat { self.b(k.flat) } else { null_mut() }, ni))
        }
    }
    /// Add the previous block output (if any) to the residual and compute the stream norms
    fn add_wide(&self, out: bool, n: usize) -> Res<()> {
        let k = &self.k;
        let (o, i) = if out { (self.b(k.out), self.b(k.inj)) } else { (null_mut(), null_mut()) };
        ck(unsafe { q4_wadd(self.b(k.rw), o, i, self.b(k.ks), self.b(k.nrm), n as c_int) })
    }
    /// Residual of tokens first..first + n of a long batch in the usual form into `to`
    fn plain(&self, to: usize, first: usize, n: usize) -> Res<()> {
        ck(unsafe { q4_wconv(self.b(self.k.rw), self.b(self.k.ks), self.b(to), first as c_int, n as c_int, 0) })
    }

    fn linear(&self, il: usize, n: usize, tree_p: u64) -> Res<()> {
        let (k, s, v) = (&self.k, &self.lin[il], |p: &str| self.vec(&format!("blk.{il}.{p}")));
        let (pos, l) = (self.pos(), k.l.map(|o| self.b(o)));
        self.calib_record(&format!("blk.{il}.x_attn"), D, k.x, n)?;
        // Small matrices go first in tf_par: their single groups start together with the large one without delaying the tail
        self.muls_dense(k.x, n, &[(&format!("blk.{il}.ssm_beta_alpha.weight"), k.l[1]), (&format!("blk.{il}.attn_qkv_gate.weight"), k.l[0])])?;
        let a = Lin {
            y: l[0],
            ba: l[1],
            q: l[2],
            k: l[3],
            v: l[4],
            lb: l[5],
            gr: l[6],
            o: l[7],
            x: l[8],
            dt: v("ssm_dt.bias"),
            a: v("ssm_a"),
            cw: v("ssm_conv1d.weight"),
            gam: v("ssm_norm.weight"),
            ring: self.zp(s.slow, s.ring),
            s: self.zp(s.slow, s.s),
            pd: self.zp(s.slow, s.pd),
            pk: self.zp(s.slow, s.pk),
            pl: self.zp(s.slow, s.pl),
            n: n as c_int,
            pos: pos as c_int,
            m: self.m as c_int,
            tree_p,
            lay: self.wide(n) as c_int,
            tt: null_mut(),
            tl: null_mut(),
            sq: null_mut(),
        };
        unsafe {
            // At n <= 16 q4_lconv computes the decays (lgate) at once and writes the history ring (ring), and q4_lout the corrections (lkeep)
            if tiles_gt1(n) {
                ck(tf_par(1))?;
                ck(q4_lgate(&a))?;
                ck(q4_lconv(&a))?;
                ck(tf_par(0))?;
            } else {
                ck(q4_lconv(&a))?;
            }
            ck(q4_lgram(&a))?;
            ck(q4_lscan(&a))?;
            if tiles_gt1(n) {
                ck(tf_par(1))?;
                ck(q4_ring(a.y, a.ring, 12288, 8192, n as c_int, pos as c_int))?;
                ck(q4_lout(&a))?;
                ck(tf_par(0))?;
            } else {
                ck(q4_lout(&a))?;
            }
        }
        self.calib_record(&format!("blk.{il}.l_out"), 2 * D, k.l[8], n)?;
        self.mul_dense(&format!("blk.{il}.ssm_out.weight"), k.l[8], k.out, n)
    }

    /// `keys`: only fill the cache, nobody needs the layer output
    fn attention(&self, il: usize, n: usize, keys: bool, tree_p: u64, tree_d: u64, desc: [u16; 16]) -> Res<()> {
        let (k, s, v) = (&self.k, &self.att[il], |p: &str| self.vec(&format!("blk.{il}.{p}")));
        let (pos, w, tiles) = (self.pos(), k.a.map(|o| self.b(o)), n.div_ceil(16));
        let blocks = (pos + n).div_ceil(4);
        let choose = (pos + n) / 4 > 512 && !keys;
        let maxch = blocks.min(UNION).div_ceil(64);
        let names = ["attn_k", "attn_v", "indexer.k_proj", "attn_q", "indexer.q_proj"].map(|p| format!("blk.{il}.{p}.weight"));
        let list: Vec<(&str, usize)> = names.iter().map(String::as_str).zip([k.a[1], k.a[2], k.a[4], k.a[0], k.a[3]]).collect();
        self.calib_record(&format!("blk.{il}.x_attn"), D, k.x, n)?;
        // With keys=true compute attn_k, attn_v, indexer.k_proj (without attn_q and indexer.q_proj)
        if keys {
            self.muls_dense(k.x, n, &list[..3])?;
        } else if choose {
            self.muls_dense(k.x, n, &list)?;
        } else {
            self.muls_dense(k.x, n, &list[..4])?;
        }
        let mut a = Attn {
            q: w[0],
            ky: w[1],
            vy: w[2],
            iq: w[3],
            ik: w[4],
            qt: w[5],
            it: w[6],
            sc: w[7],
            sel: w[8],
            list: w[9],
            cnt: w[10],
            p: w[11],
            x: w[12],
            mz: w[11].wrapping_byte_add(PSLICE),
            qg: v("attn_q_norm.weight"),
            kg: v("attn_k_norm.weight"),
            iqg: v("indexer.q_norm.weight"),
            ikg: v("indexer.k_norm.weight"),
            rope: self.b(k.rope).wrapping_byte_sub((pos & !3) * 256),
            kc: self.kv(s.k),
            vc: self.kv(s.v),
            vs: self.kv(s.s),
            pool: self.kv(s.pool),
            iring: self.zp(s.slow, s.iring),
            n: n as c_int,
            pos: pos as c_int,
            cap: (self.ctx / 4 + 1).next_multiple_of(64) as c_int,
            maxch: maxch as c_int,
            u0: 0,
            nu: 0,
            vb: (self.vb | if self.k4 { 16 } else { 0 }) as c_int,
            few: self.few,
            tree_p,
            tree_d,
            desc,
            lay: self.wide(n) as c_int,
            tt: null_mut(),
            tl: null_mut(),
            sq: null_mut(),
            mrope: null_mut(),
        };
        unsafe {
            ck(tf_par(1))?;
            ck(q4_akv(&a))?;
            if !keys {
                ck(q4_aq(&a))?;
            }
            if tree_p == 0 {
                ck(q4_apool(&a))?;
            }
            if choose {
                ck(q4_aiq(&a))?;
            }
            ck(tf_par(0))?;
            if keys {
                return ck(q4_ring(a.ik, a.iring, 128, 128, n as c_int, pos as c_int));
            }
            let cap = a.cap as usize;
            let per = (SSLICE / (64 * cap)).clamp(1, tiles);
            for u in (0..tiles).step_by(per) {
                // Tiles u..u + per as a separate batch: scores and marks in the same place each time
                let mut b = a;
                (b.pos, b.n) = ((pos + u * 16) as c_int, (n - u * 16).min(per * 16) as c_int);
                (b.it, b.list, b.cnt) = (a.it.wrapping_byte_add(u * 4 * 128 * 32), a.list.wrapping_byte_add(u * cap * 4), a.cnt.wrapping_byte_add(u * 4));
                if choose {
                    ck(q4_aiscore(&b))?;
                }
                ck(q4_aisel(&b))?;
                ck(q4_ailist(&b))?;
            }
            ck(q4_ring(a.ik, a.iring, 128, 128, n as c_int, pos as c_int))?;
            let per = (PSLICE / (16 * maxch * 256 * 32)).clamp(1, tiles);
            for u0 in (0..tiles).step_by(per) {
                (a.u0, a.nu) = (u0 as c_int, per.min(tiles - u0) as c_int);
                ck(q4_ascore(&a))?;
                ck(q4_anorm(&a))?;
                ck(q4_avalue(&a))?;
            }
        }
        self.calib_record(&format!("blk.{il}.a_out"), 2 * D, k.a[12], n)?;
        self.mul_dense(&format!("blk.{il}.attn_output.weight"), k.a[12], k.out, n)
    }

    fn experts(&self, il: usize, n: usize) -> Res<()> {
        let (k, ni, f) = (&self.k, n as c_int, self.k.f.map(|o| self.b(o)));
        let [logits, ids, wt, sg, tl, cnt, loc, gx, ey, eh, sy, sd, sx, hs, hs1] = f;
        let (tab, tu, td) = self.st.tabs[il];
        let sh = |p: &str| format!("blk.{il}.ffn_{p}_shexp.weight");
        let max = (n * 8 / 32 + (n * 8).min(256)) * 2;
        let t = n.div_ceil(16) as c_int;
        self.calib_record(&format!("blk.{il}.x_ffn"), D, k.x, n)?;
        unsafe {
            // The shared expert is computed along the way: each of its steps runs together with a step of the regular ones
            self.muls_dense(k.x, n, &[(&format!("blk.{il}.router"), k.f[0]), (&sh("gate_up"), k.f[10])])?;
            ck(q4_froute(logits, ids, wt, sg, ni))?;
            ck(q4_ftiles(ids, tl, cnt, loc, ni))?;
            ck(tf_par(1))?;
            ck(q4_fgather(self.b(k.flat), tl, cnt, gx, max as c_int))?;
            ck(q4_fact(sy, null_mut(), null_mut(), sx, hs1, t, ni))?;
            ck(tf_par(0))?;
            ck(tf_par(1))?;
            ck(q4_fexpert(tu as c_int, 0, self.b(tab), gx, tl, cnt, ey, max as c_int))?;
            if n > 8 {
                self.prep(k.f[12], 512, n)?;
            }
            ck(tf_par(0))?;
            ck(q4_fact(ey, tl, cnt, eh, hs, max as c_int, ni))?;
            self.calib_record(&format!("blk.{il}.shexp"), 512, k.f[12], n)?;
            ck(tf_par(1))?;
            if n <= 8 {
                self.mul_dense_only(&sh("down"), k.f[12], k.f[11], n)?;
            } else {
                self.mul_ready(&sh("down"), k.f[12], k.f[11], n)?;
            }
            ck(q4_fexpert(td as c_int, 1, self.b(tab), eh, tl, cnt, ey, max as c_int))?;
            ck(tf_par(0))?;
            ck(q4_fsum(ey, loc, wt, sd, sg, self.b(k.out), hs, hs1, self.b(k.inj), ni))?;
        }
        if let Some(ref tr) = self.traffic_bytes {
            if !self.wide(n) {
                let ids = self.expert_ids(n)?;
                let mut cnt = [0usize; 256];
                for &id in &ids {
                    if (0..256).contains(&id) {
                        cnt[id as usize] += 1;
                    }
                }
                let (eb_gu, eb_dn) = self.st.expert_bytes(il);
                let reads: usize = cnt.iter().map(|&c| c.div_ceil(32)).sum();
                let mut st = tr.borrow_mut();
                st.0 += (reads * (eb_gu + eb_dn)) as u64;
                if il == 0 {
                    // Per pass: dense projections + mixers + router + coarse output + 30*S (read+write 125.8 MB) + KV/pool by context
                    let (proj, mix, other, out) = self.st.pass_dense_bytes();
                    let s_bytes = 30 * 2 * SBYTES;
                    let blocks = (self.pos() + n).div_ceil(4);
                    let kv_blocks = blocks.min(512);
                    let kv_bytes = 10 * (kv_blocks * (if self.k4 { 1024 } else { 2048 } + 256 * self.vb) + if blocks > 512 { blocks * 256 } else { 0 });
                    st.0 += (proj + mix + other + out + s_bytes + kv_bytes) as u64;
                    st.1 += 1;
                }
            }
        }
        Ok(())
    }

    /// n-grams before layer 1
    fn ple(&self, emb: usize, n: usize, tree_p: u64) -> Res<()> {
        let (k, ni, v) = (&self.k, n as c_int, |p: &str| self.vec(&format!("blk.1.{p}.weight")));
        self.calib_record("blk.1.ple", D, emb, n)?;
        self.muls(emb, n, &[("blk.1.ple_key.weight", k.up), ("blk.1.ple_value.weight", k.flat)])?;
        unsafe {
            ck(q4_ple(self.b(k.res), self.b(k.up), self.b(k.flat), v("ple_norm_key"), v("ple_norm_query"), v("ple_norm_conv"), self.b(k.cin), ni))?;
            ck(q4_pleconv(self.b(k.res), self.b(k.cin), self.zp(self.pring.0, self.pring.1), v("ple_conv1d"), self.pos() as c_int, ni, tree_p))?;
            ck(q4_ring(self.b(k.cin), self.zp(self.pring.0, self.pring.1), HW as c_int, HW as c_int, ni, self.pos() as c_int))
        }
    }

    /// Decodes the embeddings of `tokens` straight into the given slice [tokens.len() * D]
    pub fn embed_into(&self, tokens: &[i32], out: &mut [f32]) -> Res<()> {
        embed_slice(self.g.tensor("token_embd.weight").unwrap(), &self.emb, tokens, out)
    }

    pub fn embed(&self, tokens: &[i32]) -> Res<Vec<f32>> {
        let mut out = vec![0f32; tokens.len() * D];
        self.embed_into(tokens, &mut out)?;
        Ok(out)
    }

    /// Start reading the n-grams of the history tail + `extra` in the background on the persistent pool
    pub fn ngram_start(&self, extra: &[i32]) -> NgJob {
        let from = self.pos();
        let mut all = self.tokens[from.saturating_sub(2)..].to_vec();
        let skip = all.len();
        all.extend_from_slice(extra);
        self.ngram.start_fetch(&all, skip)
    }

    /// One batch. Returns the `top` best candidates after the needed tokens
    pub fn forward(&mut self, tokens: &[i32], head: Head, top: usize, probe: Option<&mut Probe>) -> Res<Vec<Top>> {
        self.forward_ng(tokens, None, head, top, probe)
    }

    /// One batch with an optionally pre-started n-gram fetch for the first token (ng0)
    pub fn forward_ng(&mut self, tokens: &[i32], ng0: Option<NgJob>, head: Head, top: usize, probe: Option<&mut Probe>) -> Res<Vec<Top>> {
        self.forward_tree(tokens, None, ng0, head, top, probe)
    }

    /// A pass over a tree (or a chain when `parent == None`): `parent[0] = -1`, `0 <= parent[i] < i`.
    /// For a tree with branching, `commit_tree` must be called at the end.
    pub fn forward_tree(&mut self, tokens: &[i32], parent: Option<&[i32]>, ng0: Option<NgJob>, head: Head, top: usize, probe: Option<&mut Probe>) -> Res<Vec<Top>> {
        self.forward_tree_mm(tokens, None, None, None, parent, ng0, head, top, probe)
    }

    /// A pass over a tree or a multimodal batch (custom IMRoPE coordinates, image embeddings and the cache key)
    pub fn forward_tree_mm(
        &mut self,
        tokens: &[i32],
        cache_toks: Option<&[i32]>,
        batch_coords: Option<&[[i32; 3]]>,
        emb_override: Option<&[f32]>,
        parent: Option<&[i32]>,
        ng0: Option<NgJob>,
        head: Head,
        top: usize,
        mut probe: Option<&mut Probe>,
    ) -> Res<Vec<Top>> {
        let n = tokens.len();
        assert!((1..=BATCH).contains(&n) && (head != Head::All || n <= MAXOUT));
        if self.pos() + n > self.room {
            return Err(format!("[tightfit-engine] context {} is exhausted", self.room));
        }
        self.ensure_kv(self.pos() + n)?;
        let is_branch = parent.is_some_and(|ps| {
            assert_eq!(ps.len(), n);
            assert!(n <= MAXOUT && ps[0] == -1);
            ps.iter().enumerate().any(|(i, &p)| p != i as i32 - 1)
        });
        let TreeMasks { tree_p, tree_d, desc, depth, max_d } = TreeMasks::new(is_branch.then(|| parent.unwrap()), n);
        let from = self.pos();
        let base_p = self.next_pos();
        let owned_coords: Vec<[i32; 3]> = match batch_coords {
            Some(c) => {
                assert_eq!(c.len(), n);
                c.to_vec()
            }
            None if is_branch => (0..n).map(|i| [base_p + depth[i] as i32; 3]).collect(),
            None => (0..n).map(|i| [base_p + i as i32; 3]).collect(),
        };
        let aligned = from & !3;
        let mut rp_coords: Vec<[i32; 3]> = (aligned..from).map(|i| self.coords[i]).collect();
        if is_branch {
            rp_coords.extend((0..=max_d).map(|d| [base_p + d as i32; 3]));
        } else {
            rp_coords.extend_from_slice(&owned_coords);
        }
        let rp = rope_imrope(&rp_coords, 32, [11, 11, 10, 0]);
        let mut all = self.tokens[from.saturating_sub(2)..].to_vec();
        let skip = all.len();
        all.extend(tokens);
        let ni = n as c_int;
        let mut ng0_job = ng0;
        let mut ng_rest_job = None;
        if self.wide(n) || n > MAXOUT {
            let narrow = !self.wide(n);
            let mut ng = if let Some(j) = ng0_job.take() { j.wait()? } else { Vec::new() };
            let skip_from = if ng.is_empty() { skip } else { skip + 1 };
            if skip_from < all.len() {
                ng.extend(self.ngram.fetch(&all, skip_from)?);
            }
            let emb = match emb_override {
                Some(ov) => {
                    assert_eq!(ov.len(), n * D);
                    ov.to_vec()
                }
                None => self.embed(tokens)?,
            };
            let k = &self.k;
            // Narrow path longer than a tile (TIGHTFIT_NARROW > 16): n-grams as narrow tiles [tile][D + 64][16], sums are computed by q4_prep
            let mut tile = vec![0u16; if narrow { n.div_ceil(16) * (D + 64) * 16 } else { n.div_ceil(128) * D * 128 }];
            for (w, row) in ng.chunks(D).enumerate() {
                for (i, x) in row.iter().enumerate() {
                    let at = if narrow { (w / 16 * (D + 64) + i) * 16 + w % 16 } else { (w / 128 * D + i) * 128 + w % 128 };
                    tile[at] = tightfit_gguf::encode::half(*x);
                }
            }
            self.st.fast.write(k.emb, &bytes(&emb))?;
            self.st.fast.write(k.x, &tile.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())?;
            self.st.fast.write(k.rope, &bytes(&rp))?;
            if narrow {
                ck(unsafe { q4_hcinit(self.b(k.emb), self.b(k.res), ni) })?;
            } else {
                ck(unsafe { q4_winit(self.b(k.emb), self.b(k.rw), self.b(k.ks), self.b(k.nrm), ni) })?;
                self.add_wide(false, n)?;
            }
            ck(unsafe { tf_copy_dev(self.b(k.x), self.b(k.emb), (tile.len() / 2) as c_int) })?;
        } else {
            // Layer 0 does not use k.emb: start fetching the other n-grams right away, send the input through in_pin without hipMemcpy
            if is_branch {
                let ps = parent.unwrap();
                let start_i = usize::from(ng0_job.is_some());
                if start_i < n {
                    let prev_tok = |node: usize, steps: usize| -> Option<i32> {
                        let (mut cur, mut left) = (node as i32, steps);
                        while left > 0 && cur >= 0 {
                            cur = ps[cur as usize];
                            left -= 1;
                        }
                        if cur >= 0 {
                            Some(tokens[cur as usize])
                        } else {
                            from.checked_sub(left + 1).map(|j| self.tokens[j])
                        }
                    };
                    let rows: Vec<_> = (start_i..n).map(|i| self.ngram.rows_for(tokens[i], prev_tok(i, 1), prev_tok(i, 2))).collect();
                    ng_rest_job = Some(self.ngram.start_fetch_rows(rows));
                }
            } else {
                let skip_from = if ng0_job.is_some() { skip + 1 } else { skip };
                if skip_from < all.len() {
                    ng_rest_job = Some(self.ngram.start_fetch(&all, skip_from));
                }
            }
            let emb_bytes = n * D * 4;
            let rope_off = MAXOUT * D * 4;
            let rope_bytes = rp.len() * 4;
            {
                let pin_bytes = self.in_pin.bytes();
                // SAFETY: the pin_bytes prefix of length emb_bytes is aligned for f32 and stays inside the buffer
                let dst = unsafe { std::slice::from_raw_parts_mut(pin_bytes.as_mut_ptr().cast::<f32>(), n * D) };
                match emb_override {
                    Some(ov) => {
                        assert_eq!(ov.len(), n * D);
                        dst.copy_from_slice(ov);
                    }
                    None => embed_slice(self.g.tensor("token_embd.weight").unwrap(), &self.emb, tokens, dst)?,
                }
                // SAFETY: rp is [f32], raw bytes are rewritten without an intermediate Vec<u8>
                let rp_b = unsafe { std::slice::from_raw_parts(rp.as_ptr().cast::<u8>(), rope_bytes) };
                pin_bytes[rope_off..rope_off + rope_bytes].copy_from_slice(rp_b);
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            let k = &self.k;
            ck(unsafe { tf_flush() })?;
            ck(unsafe { tf_copy_dev(self.in_pin.dev(0, emb_bytes), self.b(k.emb), (emb_bytes / 4) as c_int) })?;
            ck(unsafe { tf_copy_dev(self.in_pin.dev(rope_off, rope_bytes), self.b(k.rope), (rope_bytes / 4) as c_int) })?;
            ck(unsafe { q4_hcinit(self.b(k.emb), self.b(k.res), ni) })?;
        }
        let mut left = n;
        for il in 0..LAYERS {
            let k = &self.k;
            if il == 1 && n <= MAXOUT {
                let mut ng = if let Some(j) = ng0_job.take() { j.wait()? } else { Vec::new() };
                if let Some(rj) = ng_rest_job.take() {
                    ng.extend(rj.wait()?);
                }
                let raw = self.ng_pin.bytes();
                raw.fill(0);
                // SAFETY: ng_pin is (D + 64) * 16 * 2 bytes long, aligned for u16
                let tile = unsafe { std::slice::from_raw_parts_mut(raw.as_mut_ptr().cast::<u16>(), (D + 64) * 16) };
                for (w, row) in ng.chunks(D).enumerate() {
                    for (i, x) in row.iter().enumerate() {
                        tile[i * 16 + w] = tightfit_gguf::encode::half(*x);
                    }
                }
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                ck(unsafe { tf_flush() })?;
                ck(unsafe { tf_copy_dev(self.ng_pin.dev(0, (D + 64) * 16 * 2), self.b(k.emb), ((D + 64) * 16 / 2) as c_int) })?;
            }
            let add = il > 0;
            if il == 1 || self.tap_layers.contains(&il) {
                // The residual must be ready before the mixer: add the previous block output separately
                if self.wide(n) {
                    self.add_wide(true, n)?;
                } else {
                    ck(unsafe { q4_hcadd(self.b(k.res), self.b(k.out), self.b(k.inj), self.b(k.nrm), ni) })?;
                }
                if il == 1 {
                    if self.wide(n) {
                        self.plain(k.res, 0, n)?;
                    }
                    self.ple(k.emb, n, tree_p)?;
                    if self.wide(n) {
                        ck(unsafe { q4_wconv(self.b(k.rw), self.b(k.ks), self.b(k.res), 0, ni, 1) })?;
                        // The residual changed: norms again
                        self.add_wide(false, n)?;
                    }
                }
                let tap = self.tap_layers.iter().position(|&x| x == il);
                self.mix(k.res, &format!("blk.{il}.hc_attn"), false, tap.is_some(), n)?;
                if let Some(i) = tap {
                    ck(unsafe { q4_hctap(self.b(k.flat), self.b(k.taps + i * D * 2), (D * TAPS) as c_int, ni) })?;
                }
            } else {
                self.mix(k.res, &format!("blk.{il}.hc_attn"), add, false, n)?;
            }
            // The last layer needs only the cache, and the last token output if an answer is wanted
            let last = il + 1 == LAYERS && self.wide(n) && head != Head::All && probe.is_none() && self.calib.is_none();
            if last && head == Head::None {
                self.attention(il, n, true, 0, 0, [0; 16])?;
                break;
            }
            if full(il) {
                self.attention(il, n, false, tree_p, tree_d, desc)?
            } else {
                self.linear(il, n, tree_p)?
            }
            if last {
                self.add_wide(true, n)?;
                self.plain(k.res, n - 1, 1)?;
                ck(unsafe { q4_hcadd(self.b(k.res), null_mut(), null_mut(), self.b(k.nrm), 1) })?;
                self.mix(k.res, &format!("blk.{il}.hc_ffn"), false, true, 1)?;
                self.experts(il, 1)?;
                left = 1;
                break;
            }
            let k = &self.k;
            self.mix(k.res, &format!("blk.{il}.hc_ffn"), true, true, n)?;
            self.experts(il, n)?;
            if let Some(p) = probe.as_mut() {
                p(self, il, n)?;
            }
            if il == 0 && !self.wide(n) {
                // Start layer 0 immediately while the host finishes reading and packing n-grams into ng_pin
                ck(unsafe { tf_flush() })?;
            }
        }
        let tops = if head == Head::None {
            if !self.wide(n) {
                ck(unsafe { tf_sync() })?;
            }
            Vec::new()
        } else {
            self.head(left, head, top)?
        };
        self.tokens.extend(tokens);
        self.coords.extend(owned_coords);
        self.cache_tokens.extend(cache_toks.unwrap_or(tokens));
        self.m = (n - 1) % 16 + 1;
        Ok(tops)
    }

    /// Candidates after each of the n tokens of a narrow batch: the output part is computed in pieces of MAXOUT in the same buffers
    fn head_all(&self, n: usize, top: usize) -> Res<Vec<Top>> {
        let k = &self.k;
        ck(unsafe { q4_hcadd(self.b(k.res), self.b(k.out), self.b(k.inj), self.b(k.nrm), n as c_int) })?;
        let mut tops = Vec::with_capacity(n);
        for first in (0..n).step_by(MAXOUT) {
            let cnt = (n - first).min(MAXOUT);
            ck(unsafe { q4_hcpick(self.b(k.res), self.b(k.small), first as c_int, cnt as c_int) })?;
            self.mix(k.small, "output_hc", false, false, cnt)?;
            tops.extend(self.logits_impl(k.x, k.logits, k.top, cnt, top, cnt <= 8)?);
        }
        Ok(tops)
    }

    fn head(&self, n: usize, head: Head, top: usize) -> Res<Vec<Top>> {
        let k = &self.k;
        let (first, cnt) = if head == Head::All { (0, n) } else { (n - 1, 1) };
        let c = cnt as c_int;
        unsafe {
            if self.wide(n) {
                self.add_wide(true, n)?;
                self.plain(k.small, first, cnt)?;
            } else {
                ck(q4_hcadd(self.b(k.res), self.b(k.out), self.b(k.inj), self.b(k.nrm), n as c_int))?;
                ck(q4_hcpick(self.b(k.res), self.b(k.small), first as c_int, c))?;
            }
        }
        self.mix(k.small, "output_hc", false, false, cnt)?;
        self.logits_impl(k.x, k.logits, k.top, cnt, top, cnt <= 8)
    }
    /// Output matrix and best candidates; x is the input tile
    pub fn logits(&self, x: usize, y: usize, out: usize, n: usize, top: usize) -> Res<Vec<Top>> {
        self.logits_impl(x, y, out, n, top, false)
    }
    fn logits_impl(&self, x: usize, y: usize, out: usize, n: usize, top: usize, dense_ready: bool) -> Res<Vec<Top>> {
        self.logits_submit(x, y, out, n, top, dense_ready)?;
        self.logits_read(out, n, top)
    }
    /// Commit the accepted tree path `accept` (indices `0..n`, `accept[0] == 0`):
    /// for a non-contiguous branch compacts states and KV; with branching recomputes the `pool` of accepted quads.
    pub fn commit_tree(&mut self, n: usize, accept: &[usize], was_branch: bool) -> Res<()> {
        self.commit_path(n, accept, was_branch, true)
    }
    /// `taps`: compact drafter features (in an agent batch the drafter takes rows by number, compaction is not needed)
    fn commit_path(&mut self, n: usize, accept: &[usize], was_branch: bool, taps: bool) -> Res<()> {
        assert!(!accept.is_empty() && accept[0] == 0 && accept.len() <= n && n <= MAXOUT);
        let ok = accept.len();
        let pos_before = self.tokens.len() - n;
        let is_linear = accept.iter().enumerate().all(|(j, &idx)| j == idx);
        if is_linear && !was_branch {
            self.rollback(n - ok);
            return Ok(());
        }
        let kept: Vec<i32> = accept.iter().map(|&i| self.tokens[pos_before + i]).collect();
        let kept_c: Vec<[i32; 3]> = accept.iter().map(|&i| self.coords[pos_before + i]).collect();
        let kept_k: Vec<i32> = accept.iter().map(|&i| self.cache_tokens[pos_before + i]).collect();
        if !is_linear {
            let mut map = 0u64;
            for (j, &idx) in accept.iter().enumerate() {
                map |= ((idx as u64) & 15) << (j * 4);
            }
            unsafe {
                ck(q4_compact_ring(self.zp(self.pring.0, self.pring.1), HW as c_int, pos_before as c_int, ok as c_int, map))?;
                if taps && !self.tap_layers.is_empty() {
                    ck(q4_compact_taps(self.b(self.k.taps), (D * TAPS) as c_int, ok as c_int, map))?;
                }
                for il in 0..LAYERS {
                    if full(il) {
                        let s = &self.att[il];
                        ck(q4_compact_att(
                            self.kv(s.k),
                            self.kv(s.v),
                            self.kv(s.s),
                            self.zp(s.slow, s.iring),
                            (self.vb | if self.k4 { 16 } else { 0 }) as c_int,
                            pos_before as c_int,
                            ok as c_int,
                            map,
                        ))?;
                    } else {
                        let s = &self.lin[il];
                        ck(q4_compact_lin(self.zp(s.slow, s.ring), self.zp(s.slow, s.pd), self.zp(s.slow, s.pk), self.zp(s.slow, s.pl), pos_before as c_int, ok as c_int, map))?;
                    }
                }
            }
        }
        if was_branch && (pos_before + ok) / 4 > pos_before / 4 {
            let cap = (self.ctx / 4 + 1).next_multiple_of(64) as c_int;
            let rope_ptr = self.b(self.k.rope).wrapping_byte_sub((pos_before & !3) * 256);
            for il in 0..LAYERS {
                if full(il) {
                    let s = &self.att[il];
                    let a = Attn {
                        q: null_mut(),
                        ky: null_mut(),
                        vy: null_mut(),
                        iq: null_mut(),
                        ik: null_mut(),
                        qt: null_mut(),
                        it: null_mut(),
                        sc: null_mut(),
                        sel: null_mut(),
                        list: null_mut(),
                        cnt: null_mut(),
                        p: null_mut(),
                        x: null_mut(),
                        mz: null_mut(),
                        qg: null_mut(),
                        kg: null_mut(),
                        iqg: null_mut(),
                        ikg: self.vec(&format!("blk.{il}.indexer.k_norm.weight")),
                        rope: rope_ptr,
                        kc: null_mut(),
                        vc: null_mut(),
                        vs: null_mut(),
                        pool: self.kv(s.pool),
                        iring: self.zp(s.slow, s.iring),
                        n: ok as c_int,
                        pos: pos_before as c_int,
                        cap,
                        maxch: 0,
                        u0: 0,
                        nu: 0,
                        vb: (self.vb | if self.k4 { 16 } else { 0 }) as c_int,
                        few: self.few,
                        tree_p: 0,
                        tree_d: 0,
                        desc: [0; 16],
                        lay: 0,
                        tt: null_mut(),
                        tl: null_mut(),
                        sq: null_mut(),
                        mrope: null_mut(),
                    };
                    ck(unsafe { q4_apool(&a) })?;
                }
            }
        }
        self.tokens.truncate(pos_before);
        self.tokens.extend(kept);
        self.coords.truncate(pos_before);
        self.coords.extend(kept_c);
        self.cache_tokens.truncate(pos_before);
        self.cache_tokens.extend(kept_k);
        self.m = ok;
        Ok(())
    }

    pub fn logits_submit(&self, x: usize, y: usize, out: usize, n: usize, top: usize, dense_ready: bool) -> Res<()> {
        let (m, ni, v) = (self.mat("output.weight"), n as c_int, VOCAB as c_int);
        if n <= 16 && m.ty == GgmlType::Q6_K && !self.full_head {
            // Spare in the number of candidates: the coarse logit is off by about one
            let k = (top * 2).clamp(32, 128) as c_int;
            let xp = if dense_ready || n > 8 {
                self.b(x)
            } else {
                self.prep(x, D, n)?;
                null_mut()
            };
            unsafe {
                ck(q4_coarse(self.b(m.at), xp, self.b(y), D as u32, VOCAB as u32, ni))?;
                ck(q4_topk(self.b(y), self.b(out), v, v, k, ni))?;
                ck(q4_exact(self.b(m.at), xp, self.b(out), D as u32, ni))?;
            }
        } else {
            if dense_ready {
                self.mul_dense("output.weight", x, y, n)?;
            } else {
                self.mul("output.weight", x, y, n)?;
            }
            ck(unsafe { q4_topk(self.b(y), self.b(out), v, v, top as c_int, ni) })?;
        }
        Ok(())
    }
    pub fn logits_read(&self, out: usize, n: usize, top: usize) -> Res<Vec<Top>> {
        let mut raw = vec![0u8; n * 8192];
        self.st.fast.read(out, &mut raw)?;
        Ok(raw
            .chunks_exact(8192)
            .map(|t| {
                let cnt = i32::from_le_bytes(t[..4].try_into().unwrap()).min(if self.full_head || n > 16 { 1023 } else { 512 }) as usize;
                let mut v: Top = t[8..8 + cnt * 8].chunks_exact(8).map(|c| (i32::from_le_bytes(c[..4].try_into().unwrap()), f32::from_le_bytes(c[4..].try_into().unwrap()))).collect();
                v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                v.truncate(top);
                v
            })
            .collect())
    }
    pub fn logits_buffers(&self) -> (usize, usize, usize, usize) {
        (self.k.x, self.k.logits, self.k.top, self.k.taps)
    }

    /// While a batch is computed, the disk prepares the n-grams of the next one, t[from..from + BATCH]
    pub fn ahead(&self, t: &[i32], from: usize) {
        if from < t.len() {
            let a = from.saturating_sub(2);
            self.ngram.prefetch(&t[a..t.len().min(from + BATCH)], from - a);
        }
    }
    /// Read the prompt in batches; candidates after the last token
    pub fn prefill(&mut self, t: &[i32], top: usize) -> Res<Top> {
        let mut last = Vec::new();
        let n = t.len();
        for (i, c) in t.chunks(BATCH).enumerate() {
            self.ahead(t, (i + 1) * BATCH);
            last = self.forward(c, if (i + 1) * BATCH >= n { Head::Last } else { Head::None }, top, None)?;
        }
        Ok(last.remove(0))
    }

    /// Output of the last computed layer together with the expert output: [token][8192]
    pub fn layer_output(&self, n: usize) -> Res<Vec<f32>> {
        if self.wide(n) {
            self.plain(self.k.res, 0, n)?;
        }
        ck(unsafe { tf_sync() })?;
        let mut res = read_f32(&self.st.fast, self.k.res, n * HW)?;
        let (out, inj) = (self.half(self.k.out, n * D)?, read_f32(&self.st.fast, self.k.inj, n * 4)?);
        for (w, r) in res.chunks_mut(HW).enumerate() {
            for s in 0..4 {
                for i in 0..D {
                    r[s * D + i] += inj[w * 4 + s] * out[w * D + i] / 32.0;
                }
            }
        }
        Ok(res)
    }
    pub fn half(&self, at: usize, n: usize) -> Res<Vec<f32>> {
        let mut raw = vec![0u8; n * 2];
        self.st.fast.read(at, &mut raw)?;
        Ok(raw.chunks_exact(2).map(|c| from_half(u16::from_le_bytes([c[0], c[1]]))).collect())
    }
    /// Largest absolute values after a layer: expert output (at true scale; the FP16 limit is 65504 / LIFT = 2047) and residual; how many non-numbers. For finding overflows
    pub fn extremes(&self, n: usize) -> Res<[(f32, usize, usize); 2]> {
        ck(unsafe { tf_sync() })?;
        let f = |v: Vec<f32>, w: usize| {
            let i = (0..v.len()).filter(|&i| v[i].is_finite()).max_by(|&a, &b| v[a].abs().total_cmp(&v[b].abs())).unwrap_or(0);
            (v[i], i / w, v.iter().filter(|x| !x.is_finite()).count())
        };
        Ok([f(self.half(self.k.out, n * D)?.iter().map(|x| x / 32.0).collect(), D), f(read_f32(&self.st.fast, self.k.res, n * HW)?, HW)])
    }
    /// Expert numbers of the last layer: [token][8]
    pub fn expert_ids(&self, n: usize) -> Res<Vec<i32>> {
        let mut raw = vec![0u8; n * 32];
        self.st.fast.read(self.k.f[1], &mut raw)?;
        Ok(raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    /// Read bandwidth of the fast and slow buffers, GB/s
    pub fn memory(&self) -> Res<(f64, f64)> {
        let gbs = |b: &Buf| -> Res<f64> {
            for _ in 0..3 {
                b.read_gbs(0, b.len())?;
            }
            b.read_gbs(0, b.len())
        };
        Ok((gbs(&self.st.fast)?, self.st.slow.as_ref().map_or(Ok(0.0), gbs)?))
    }
}

fn embed_slice(t: &tightfit_gguf::gguf::Tensor, emb: &[u8], tokens: &[i32], out: &mut [f32]) -> Res<()> {
    let rb = t.ty.size_of(D).unwrap();
    assert_eq!(out.len(), tokens.len() * D);
    for (o, &tok) in out.chunks_mut(D).zip(tokens) {
        let raw = emb.get(tok as usize * rb..(tok as usize + 1) * rb).ok_or(format!("[tightfit-engine] no token {tok}"))?;
        decode(t.ty, raw, o);
    }
    Ok(())
}

/// RoPE table for positions from..from + n: [position][cos d, sin d]
pub fn rope(from: usize, n: usize, d: usize) -> Vec<f32> {
    let f: Vec<f64> = (0..d).map(|i| 1e7f64.powf(-(i as f64) / d as f64)).collect();
    let mut v = vec![0f32; n * 2 * d];
    for (p, r) in v.chunks_mut(2 * d).enumerate() {
        for i in 0..d {
            let (s, c) = ((from + p) as f64 * f[i]).sin_cos();
            (r[i], r[d + i]) = (c as f32, s as f32);
        }
    }
    v
}

/// Interleaved IMRoPE table `[t, h, w]` for sections `[11, 11, 10, 0]`: for `[p, p, p]` it equals `rope`
pub fn rope_imrope(coords: &[[i32; 3]], d: usize, sections: [usize; 4]) -> Vec<f32> {
    let f: Vec<f64> = (0..d).map(|i| 1e7f64.powf(-(i as f64) / d as f64)).collect();
    let mut v = vec![0f32; coords.len() * 2 * d];
    let (s1, s2) = (3 * sections[1], 3 * sections[2]);
    for (&[t, h, w], r) in coords.iter().zip(v.chunks_mut(2 * d)) {
        for i in 0..d {
            let p = if i % 3 == 1 && i < s1 {
                h
            } else if i % 3 == 2 && i < s2 {
                w
            } else {
                t
            };
            let (s, c) = (p as f64 * f[i]).sin_cos();
            (r[i], r[d + i]) = (c as f32, s as f32);
        }
    }
    v
}
pub fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn read_f32(b: &Buf, at: usize, n: usize) -> Res<Vec<f32>> {
    let mut raw = vec![0u8; n * 4];
    b.read(at, &mut raw)?;
    Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}
pub fn from_half(h: u16) -> f32 {
    let (s, e, m) = ((h as u32 & 0x8000) << 16, (h >> 10 & 31) as u32, (h & 1023) as u32);
    match e {
        0 => f32::from_bits(s | 0x3f80_0000) * m as f32 * 2f32.powi(-24),
        31 => f32::from_bits(s | 0x7f80_0000 | m << 13),
        _ => f32::from_bits(s | (e + 112) << 23 | m << 13),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn imrope_matches_1d() {
        let coords: Vec<[i32; 3]> = (10..18).map(|p| [p; 3]).collect();
        assert_eq!(super::rope_imrope(&coords, 32, [11, 11, 10, 0]), super::rope(10, 8, 32));
    }
}
