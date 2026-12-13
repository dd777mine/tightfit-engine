//! [tightfit-engine] Multi-agent batch. Each agent (slot) keeps its own state: linear attention, KV, n-gram ring.
//! A batch holds up to BMAX tokens of different agents; a tile is the tokens of one agent (up to 16). Dense matrices, mixers, experts and the head
//! are computed once per batch, state kernels take a tile from the MTile table by group number: the number of launches
//! does not grow with the number of agents. Agent 0 lives in the fast zone (like the single path), agents 1.. in the slow one.
use super::*;

/// Largest number of agents (size of the state tables)
pub const MAXSLOTS: usize = 64;
/// Tiles in a batch: no more than tokens in a batch
const MTILES: usize = BMAX;
/// rope rows per tile: from a position aligned to 4 to the end of the tile (3 + 16), with spare
const MROPE: usize = 24;
const OFF_LIN: usize = 0;
const OFF_ATT: usize = OFF_LIN + LAYERS * MAXSLOTS * 40;
const OFF_PR: usize = OFF_ATT + LAYERS * MAXSLOTS * 40;
const OFF_TILE: usize = OFF_PR + MAXSLOTS * 8;
const OFF_LIST: usize = OFF_TILE + MTILES * 80;
const OFF_ROPE: usize = (OFF_LIST + MTILES * 4).next_multiple_of(256);
/// Tables in the fast zone
pub const MT_BYTES: usize = OFF_ROPE + MTILES * MROPE * 64 * 4;
/// The part that changes every pass (tiles, list, rope) goes through a coherent host buffer
pub const PIN_BYTES: usize = MT_BYTES - OFF_TILE;

/// Tokens of one agent in a batch (a chain)
pub struct Seg<'a> {
    pub slot: usize,
    pub tokens: &'a [i32],
    /// Verification tree: `parent[0] = -1`, `parent[i] < i`; None is a chain
    pub parent: Option<&'a [i32]>,
}

/// Layout of agent states at the start of its memory, the same for all agents except slot zero
pub(super) struct Shape {
    lin: Vec<LinSt>,
    iring: Vec<usize>,
    pring: usize,
    dkv: usize,
    len: usize,
}

impl Shape {
    pub(super) fn new(a: &mut Arena, dkv: usize) -> Self {
        let lin = (0..LAYERS).map(|il| lin_st(il, a, true)).collect();
        let iring = (0..LAYERS).map(|il| if full(il) { a.take(RING * 128 * 2) } else { 0 }).collect();
        let (pring, dkv) = (a.take(RING * HW * 2), a.take(dkv));
        Self { lin, iring, pring, dkv, len: a.0 }
    }
}

/// State of an inactive agent
pub(crate) struct SlotSt {
    lin: Vec<LinSt>,
    att: Vec<AttSt>,
    chat: Region,
    head: Option<Region>,
    qc: usize,
    pring: (bool, usize),
    dkv: (bool, usize),
    room: usize,
    tokens: Vec<i32>,
    coords: Vec<[i32; 3]>,
    cache_tokens: Vec<i32>,
    m: usize,
}

pub(super) fn lin_st(il: usize, a: &mut Arena, slow: bool) -> LinSt {
    if full(il) {
        return LinSt { slow, ring: 0, s: 0, pd: 0, pk: 0, pl: 0 };
    }
    LinSt { slow, ring: a.take(RING * HW * 2), s: a.take(SBYTES), pd: a.take(16 * 4096 * 2), pk: a.take(16 * 2048 * 4), pl: a.take(32 * 32 * 2) }
}

/// KV at offsets `kv` in chat memory, iring in `a` (agent 0: the fast zone)
pub(super) fn att_st(il: usize, kv: [usize; 4], a: &mut Arena, slow: bool) -> AttSt {
    if !full(il) {
        return AttSt { slow, k: 0, v: 0, s: 0, pool: 0, iring: 0 };
    }
    AttSt { slow, k: kv[0], v: kv[1], s: kv[2], pool: kv[3], iring: a.take(RING * 128 * 2) }
}

impl SlotSt {
    /// A new agent: states by `shape` in its own memory, KV is the initial layout, attached as it grows
    pub(super) fn alloc(ctx: usize, shape: &Shape, len: usize, st: [usize; 4]) -> Res<Self> {
        let head = Region::new(len, len, true)?;
        let cap = (ctx / 4 + 1).next_multiple_of(64);
        let qc = QC0.min(cap);
        let (kv, kv_len) = kv_layout(qc, st);
        let chat = Region::new(kv_len, 0, false)?;
        let att = kv
            .iter()
            .zip(&shape.iring)
            .enumerate()
            .map(|(il, (&[k, v, s, pool], &iring))| if full(il) { AttSt { slow: true, k, v, s, pool, iring } } else { AttSt { slow: true, k: 0, v: 0, s: 0, pool: 0, iring: 0 } })
            .collect();
        Ok(Self {
            lin: shape.lin.clone(),
            att,
            chat,
            head: Some(head),
            qc,
            pring: (true, shape.pring),
            dkv: (true, shape.dkv),
            room: ctx,
            tokens: Vec::new(),
            coords: Vec::new(),
            cache_tokens: Vec::new(),
            m: 0,
        })
    }
}

/// Table tile, like MTile in q4.h (80 bytes)
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MTile {
    slot: i32,
    pos: i32,
    n: i32,
    m: i32,
    off: i32,
    pad: [i32; 3],
    tree_p: u64,
    tree_d: u64,
    desc: [u16; 16],
}
const _: () = assert!(std::mem::size_of::<MTile>() == 80);

impl Engine {
    /// Numbers for chats (size of the tables)
    pub fn slots(&self) -> usize {
        self.slots.len()
    }
    /// Whether chat `j` exists
    pub fn chat_open(&self, j: usize) -> bool {
        j == self.cur || self.slots[j].is_some()
    }
    /// Bytes taken by chats: states and attached KV chunks
    pub fn chats_bytes(&self) -> usize {
        let open = self.slots.iter().flatten().filter(|s| s.head.is_some()).count() + usize::from(self.head.is_some());
        open * self.shape.len.next_multiple_of(CHUNK) + tightfit_hip::pool_used()
    }
    /// Bytes of state per chat
    pub fn chat_state_bytes(&self) -> usize {
        self.shape.len.next_multiple_of(CHUNK)
    }
    /// Create chat `j` if it does not exist yet
    pub fn open_chat(&mut self, j: usize) -> Res<()> {
        if self.chat_open(j) {
            return Ok(());
        }
        let s = SlotSt::alloc(self.ctx, &self.shape, self.shape.len.next_multiple_of(CHUNK), self.kv_strides())?;
        self.slots[j] = Some(s);
        self.write_tables()
    }
    /// Delete chat `j` (not active and not slot zero), the memory is returned
    pub fn close_chat(&mut self, j: usize) -> Res<()> {
        assert!(j != 0 && j != self.cur, "[tightfit-engine] chat {j} cannot be closed");
        ck(unsafe { tf_sync() })?;
        self.slots[j] = None;
        Ok(())
    }
    /// Largest multi-agent batch, tokens
    pub fn batch_max(&self) -> usize {
        self.wmax.min(BMAX)
    }
    /// The active agent: forward, rollback, commit_tree and sessions see its state
    pub fn active(&self) -> usize {
        self.cur
    }
    /// Position limit of the active agent
    pub fn room(&self) -> usize {
        self.room
    }
    /// Make agent `j` active. State addresses do not change: the batch tables stay valid
    pub fn activate(&mut self, j: usize) {
        if j == self.cur {
            return;
        }
        self.open_chat(j).unwrap_or_else(|e| panic!("{e}"));
        let mut s = self.slots[j].take().unwrap();
        std::mem::swap(&mut self.lin, &mut s.lin);
        std::mem::swap(&mut self.att, &mut s.att);
        std::mem::swap(&mut self.chat, &mut s.chat);
        std::mem::swap(&mut self.head, &mut s.head);
        std::mem::swap(&mut self.qc, &mut s.qc);
        std::mem::swap(&mut self.pring, &mut s.pring);
        std::mem::swap(&mut self.dkv, &mut s.dkv);
        std::mem::swap(&mut self.room, &mut s.room);
        std::mem::swap(&mut self.tokens, &mut s.tokens);
        std::mem::swap(&mut self.coords, &mut s.coords);
        std::mem::swap(&mut self.cache_tokens, &mut s.cache_tokens);
        std::mem::swap(&mut self.m, &mut s.m);
        self.slots[self.cur] = Some(s);
        self.cur = j;
    }
    /// Attach the KV of agent `j` for `pos` positions (without activation)
    fn ensure_kv_of(&mut self, j: usize, pos: usize) -> Res<()> {
        if j == self.cur {
            return self.ensure_kv(pos);
        }
        self.open_chat(j)?;
        let (st, ctx) = (self.kv_strides(), self.ctx);
        let s = self.slots[j].as_mut().unwrap();
        if kv_ensure(&mut s.chat, &mut s.att, &mut s.qc, st, ctx, pos)? {
            self.write_tables()?;
        }
        Ok(())
    }
    /// Tokens of agent `j` (without activation)
    pub fn slot_tokens(&self, j: usize) -> &[i32] {
        if j == self.cur {
            &self.tokens
        } else {
            self.slots[j].as_ref().map_or(&[], |s| &s.tokens)
        }
    }
    /// Tokens of agent `j` by which the dialog beginning is recognised (images have their own marks instead of placeholders)
    pub fn slot_cache_tokens(&self, j: usize) -> &[i32] {
        if j == self.cur {
            &self.cache_tokens
        } else {
            self.slots[j].as_ref().map_or(&[], |s| &s.cache_tokens)
        }
    }
    /// Position limit of agent `j`
    pub fn slot_room(&self, j: usize) -> usize {
        self.slot_view(j).3
    }
    fn slot_view(&self, j: usize) -> (&[i32], &[[i32; 3]], usize, usize) {
        if j == self.cur {
            (&self.tokens, &self.coords, self.m, self.room)
        } else if let Some(s) = self.slots[j].as_ref() {
            (&s.tokens, &s.coords, s.m, s.room)
        } else {
            (&[], &[], 0, self.ctx)
        }
    }

    /// Tables of agent states [layer][agent] and n-gram rings [agent] in the fast zone; written once
    pub(super) fn write_tables(&self) -> Res<()> {
        let mut lin = vec![0u64; LAYERS * MAXSLOTS * 5];
        let mut att = vec![0u64; LAYERS * MAXSLOTS * 5];
        let mut pr = vec![0u64; MAXSLOTS];
        for j in 0..self.slots.len() {
            let (ls, at, p, c, h) = if j == self.cur {
                (&self.lin, &self.att, self.pring, &self.chat, &self.head)
            } else if let Some(s) = self.slots[j].as_ref() {
                (&s.lin, &s.att, s.pring, &s.chat, &s.head)
            } else {
                continue;
            };
            let zp = |slow: bool, off: usize| if slow { h.as_ref().unwrap().at(off, 4) } else { self.b(off) };
            for il in 0..LAYERS {
                let o = (il * MAXSLOTS + j) * 5;
                if full(il) {
                    let a = &at[il];
                    att[o..o + 5].copy_from_slice(&[c.at(a.k, 4), c.at(a.v, 4), c.at(a.s, 4), c.at(a.pool, 4), zp(a.slow, a.iring)].map(|x| x as u64));
                } else {
                    let l = &ls[il];
                    lin[o..o + 5].copy_from_slice(&[l.ring, l.s, l.pd, l.pk, l.pl].map(|x| zp(l.slow, x) as u64));
                }
            }
            pr[j] = zp(p.0, p.1) as u64;
        }
        let b = |v: &[u64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        self.st.fast.write(self.mt + OFF_LIN, &b(&lin))?;
        self.st.fast.write(self.mt + OFF_ATT, &b(&att))?;
        self.st.fast.write(self.mt + OFF_PR, &b(&pr))
    }

    /// Drafter KV of agent `j` (without activation)
    pub(crate) fn draft_kv_of(&self, j: usize) -> P {
        if j == self.cur {
            return self.zp(self.dkv.0, self.dkv.1);
        }
        let s = self.slots[j].as_ref().unwrap();
        if s.dkv.0 {
            s.head.as_ref().unwrap().at(s.dkv.1, 4)
        } else {
            self.b(s.dkv.1)
        }
    }

    /// Commit the accepted path `accept` of the agent in tile `ti` of the last batch (n tree nodes)
    pub fn commit_multi(&mut self, ti: usize, slot: usize, n: usize, accept: &[usize], was_branch: bool) -> Res<()> {
        self.activate(slot);
        if was_branch {
            // Quad keys of the accepted branch are computed with the RoPE of this tile
            let pos = self.tokens.len() - n;
            let _ = pos;
            ck(unsafe { tf_copy_dev(self.b(self.mt + OFF_ROPE + ti * MROPE * 64 * 4), self.b(self.k.rope), (MROPE * 64) as c_int) })?;
        }
        self.commit_path(n, accept, was_branch, false)
    }

    /// One batch of several agents (chains, at most 16 tokens in total, different agents).
    /// Returns `top` candidates after each token, by segments
    pub fn forward_multi(&mut self, segs: &[Seg], top: usize) -> Res<Vec<Vec<Top>>> {
        self.forward_multi_probe(segs, top, None)
    }
    /// The same with a `probe` call after each layer (checking)
    pub fn forward_multi_probe(&mut self, segs: &[Seg], top: usize, mut probe: Option<&mut Probe>) -> Res<Vec<Vec<Top>>> {
        let nb: usize = segs.iter().map(|s| s.tokens.len()).sum();
        let nt = segs.len();
        assert!((1..=MTILES).contains(&nt) && nb <= self.batch_max(), "[tightfit-engine] batch of {nb} tokens, {nt} agents");
        for sg in segs {
            let end = self.slot_view(sg.slot).0.len() + sg.tokens.len();
            self.ensure_kv_of(sg.slot, end)?;
        }
        // Tiles, rope, n-gram rows, embeddings
        let mut tiles = [MTile::default(); MTILES];
        let mut rope = vec![0f32; MTILES * MROPE * 64];
        let mut rows = Vec::with_capacity(nb);
        let mut toks = Vec::with_capacity(nb);
        let mut news: Vec<Vec<[i32; 3]>> = Vec::with_capacity(nt);
        let (mut off, mut maxblk, mut choose, mut short, mut short_tree) = (0usize, 0usize, false, true, true);
        // Tile order for the linear attention scan: chains first, then trees
        let (mut chains, mut trees) = (Vec::new(), Vec::new());
        for (ti, sg) in segs.iter().enumerate() {
            let n = sg.tokens.len();
            assert!((1..=MAXOUT).contains(&n) && segs[..ti].iter().all(|o| o.slot != sg.slot), "[tightfit-engine] agent {} is in the batch twice", sg.slot);
            let (hist, coords, m, room) = self.slot_view(sg.slot);
            let pos = hist.len();
            if pos + n > room {
                return Err(format!("[tightfit-engine] agent {}: context {room} is exhausted", sg.slot));
            }
            let ps = sg.parent.filter(|ps| ps.iter().enumerate().any(|(i, &p)| p != i as i32 - 1));
            let t = TreeMasks::new(ps, n);
            tiles[ti] = MTile { slot: sg.slot as i32, pos: pos as i32, n: n as i32, m: m as i32, off: off as i32, tree_p: t.tree_p, tree_d: t.tree_d, desc: t.desc, ..Default::default() };
            let base = coords.last().map_or(0, |c| c[0].max(c[1]).max(c[2]) + 1);
            let new: Vec<[i32; 3]> = (0..n).map(|i| [base + if ps.is_some() { t.depth[i] as i32 } else { i as i32 }; 3]).collect();
            let mut rc: Vec<[i32; 3]> = coords[pos & !3..pos].to_vec();
            if ps.is_some() {
                rc.extend((0..=t.max_d as i32).map(|d| [base + d; 3]));
                trees.push(ti as i32);
                short_tree &= n <= 8 && m <= 8;
            } else {
                rc.extend_from_slice(&new);
                chains.push(ti as i32);
                short &= n <= 8 && m <= 8;
            }
            let rp = rope_imrope(&rc, 32, [11, 11, 10, 0]);
            rope[ti * MROPE * 64..ti * MROPE * 64 + rp.len()].copy_from_slice(&rp);
            // Previous token for n-grams: by node ancestors, then by history
            let prev = |i: usize, s: usize| {
                let (mut cur, mut left) = (i as i32, s);
                while left > 0 && cur >= 0 {
                    cur = ps.map_or(cur - 1, |p| p[cur as usize]);
                    left -= 1;
                }
                if cur >= 0 {
                    Some(sg.tokens[cur as usize])
                } else {
                    pos.checked_sub(left + 1).map(|j| hist[j])
                }
            };
            rows.extend((0..n).map(|i| self.ngram.rows_for(sg.tokens[i], prev(i, 1), prev(i, 2))));
            toks.extend_from_slice(sg.tokens);
            news.push(new);
            maxblk = maxblk.max((pos + n).div_ceil(4));
            choose |= (pos + n) / 4 > 512;
            off += n;
        }
        let ng_job = self.ngram.start_fetch_rows(rows);
        {
            let p = self.mt_pin.bytes();
            // SAFETY: MTile is repr(C) of integers, without gaps beyond pad
            let tb = unsafe { std::slice::from_raw_parts(tiles.as_ptr().cast::<u8>(), MTILES * 80) };
            p[..MTILES * 80].copy_from_slice(tb);
            for (i, &x) in chains.iter().chain(&trees).enumerate() {
                p[OFF_LIST - OFF_TILE + i * 4..OFF_LIST - OFF_TILE + i * 4 + 4].copy_from_slice(&x.to_le_bytes());
            }
            let rb = unsafe { std::slice::from_raw_parts(rope.as_ptr().cast::<u8>(), rope.len() * 4) };
            p[OFF_ROPE - OFF_TILE..].copy_from_slice(rb);
        }
        {
            let pin = self.in_pin.bytes();
            // SAFETY: the in_pin prefix is aligned for f32, nb <= BMAX
            let dst = unsafe { std::slice::from_raw_parts_mut(pin.as_mut_ptr().cast::<f32>(), nb * D) };
            embed_slice(self.g.tensor("token_embd.weight").unwrap(), &self.emb, &toks, dst)?;
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        let (k, ni, ntc) = (&self.k, nb as c_int, nt as c_int);
        ck(unsafe { tf_flush() })?;
        ck(unsafe { tf_copy_dev(self.mt_pin.dev(0, PIN_BYTES), self.b(self.mt + OFF_TILE), (PIN_BYTES / 4) as c_int) })?;
        ck(unsafe { tf_copy_dev(self.in_pin.dev(0, nb * D * 4), self.b(k.emb), (nb * D) as c_int) })?;
        ck(unsafe { q4_hcinit(self.b(k.emb), self.b(k.res), ni) })?;
        let mut ng_job = Some(ng_job);
        for il in 0..LAYERS {
            let k = &self.k;
            if il == 1 {
                let ng = ng_job.take().unwrap().wait()?;
                let raw = self.ng_pin.bytes();
                raw.fill(0);
                // SAFETY: ng_pin is (D + 64) * 16 * 2 bytes long, aligned for u16
                let len = nb.div_ceil(16) * (D + 64) * 16;
                let tile = unsafe { std::slice::from_raw_parts_mut(raw.as_mut_ptr().cast::<u16>(), len) };
                for (w, row) in ng.chunks(D).enumerate() {
                    for (i, x) in row.iter().enumerate() {
                        tile[(w / 16 * (D + 64) + i) * 16 + w % 16] = tightfit_gguf::encode::half(*x);
                    }
                }
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                ck(unsafe { tf_flush() })?;
                ck(unsafe { tf_copy_dev(self.ng_pin.dev(0, len * 2), self.b(k.emb), (len / 2) as c_int) })?;
                ck(unsafe { q4_hcadd(self.b(k.res), self.b(k.out), self.b(k.inj), self.b(k.nrm), ni) })?;
                self.ple_multi(nb, ntc)?;
                self.mix(k.res, "blk.1.hc_attn", false, false, nb)?;
            } else if let Some(i) = self.tap_layers.iter().position(|&x| x == il) {
                // Drafter features: the residual must be ready before the mixer
                ck(unsafe { q4_hcadd(self.b(k.res), self.b(k.out), self.b(k.inj), self.b(k.nrm), ni) })?;
                self.mix(k.res, &format!("blk.{il}.hc_attn"), false, true, nb)?;
                ck(unsafe { q4_hctap(self.b(k.flat), self.b(k.taps + i * D * 2), (D * TAPS) as c_int, ni) })?;
            } else {
                self.mix(k.res, &format!("blk.{il}.hc_attn"), il > 0, false, nb)?;
            }
            if full(il) {
                self.attention_multi(il, nb, nt, maxblk, choose)?;
            } else {
                self.linear_multi(il, nb, chains.len() as c_int, trees.len() as c_int, short, short_tree)?;
            }
            self.mix(k.res, &format!("blk.{il}.hc_ffn"), true, true, nb)?;
            self.experts(il, nb)?;
            if let Some(p) = probe.as_mut() {
                p(self, il, nb)?;
            }
            if il == 0 {
                ck(unsafe { tf_flush() })?;
            }
        }
        let tops = self.head_all(nb, top)?;
        // Agent states: history, coordinates, corrections of the last tile
        let mut it = tops.into_iter();
        let mut out = Vec::with_capacity(nt);
        for (sg, new) in segs.iter().zip(news) {
            let n = sg.tokens.len();
            out.push(it.by_ref().take(n).collect());
            let (t, c, ct, m) = if sg.slot == self.cur {
                (&mut self.tokens, &mut self.coords, &mut self.cache_tokens, &mut self.m)
            } else {
                let s = self.slots[sg.slot].as_mut().unwrap();
                (&mut s.tokens, &mut s.coords, &mut s.cache_tokens, &mut s.m)
            };
            t.extend_from_slice(sg.tokens);
            ct.extend_from_slice(sg.tokens);
            c.extend(new);
            // Tree: commit_multi will fix m and drop extra nodes
            *m = n;
        }
        Ok(out)
    }

    fn ple_multi(&self, nb: usize, nt: c_int) -> Res<()> {
        let (k, ni, v) = (&self.k, nb as c_int, |p: &str| self.vec(&format!("blk.1.{p}.weight")));
        self.muls(k.emb, nb, &[("blk.1.ple_key.weight", k.up), ("blk.1.ple_value.weight", k.flat)])?;
        let (tt, pr) = (self.b(self.mt + OFF_TILE), self.b(self.mt + OFF_PR));
        unsafe {
            ck(q4_ple(self.b(k.res), self.b(k.up), self.b(k.flat), v("ple_norm_key"), v("ple_norm_query"), v("ple_norm_conv"), self.b(k.cin), ni))?;
            ck(q4_mpleconv(tt, pr, self.b(k.res), self.b(k.cin), v("ple_conv1d"), nt))?;
            ck(q4_mring_ple(tt, pr, self.b(k.cin), nt))
        }
    }

    fn linear_multi(&self, il: usize, nb: usize, nc: c_int, nd: c_int, short: bool, short_tree: bool) -> Res<()> {
        let nt = nc + nd;
        let (k, v) = (&self.k, |p: &str| self.vec(&format!("blk.{il}.{p}")));
        let l = k.l.map(|o| self.b(o));
        self.muls_dense(k.x, nb, &[(&format!("blk.{il}.ssm_beta_alpha.weight"), k.l[1]), (&format!("blk.{il}.attn_qkv_gate.weight"), k.l[0])])?;
        // Tile output is written as usual [token][4096] into the second half of y, then packed into the matrix input
        let plain = l[0].wrapping_byte_add(BATCH / 2 * 12288 * 2);
        let a = Lin {
            y: l[0],
            ba: l[1],
            q: l[2],
            k: l[3],
            v: l[4],
            lb: l[5],
            gr: l[6],
            o: l[7],
            x: plain,
            dt: v("ssm_dt.bias"),
            a: v("ssm_a"),
            cw: v("ssm_conv1d.weight"),
            gam: v("ssm_norm.weight"),
            ring: null_mut(),
            s: null_mut(),
            pd: null_mut(),
            pk: null_mut(),
            pl: null_mut(),
            n: nb as c_int,
            pos: 0,
            m: 0,
            tree_p: 0,
            lay: 0,
            tt: self.b(self.mt + OFF_TILE),
            tl: self.b(self.mt + OFF_LIST),
            sq: self.b(self.mt + OFF_LIN + il * MAXSLOTS * 40),
        };
        unsafe {
            ck(q4_mlconv(&a, nt))?;
            ck(q4_mlgram(&a, nt))?;
            // All tiles and their previous tiles are no longer than 8: the short scan, as on the single path
            ck(q4_mlscan(&a, nc, if short { 2 } else { 0 }))?;
            let mut t = a;
            t.tl = a.tl.wrapping_byte_add(nc as usize * 4);
            ck(q4_mlscan(&t, nd, if short_tree { 3 } else { 1 }))?;
            ck(q4_mlout(&a, nt))?;
            ck(q4_tpack(plain, l[8], 4096, nb as c_int, 0))?;
        }
        self.mul(&format!("blk.{il}.ssm_out.weight"), k.l[8], k.out, nb)
    }

    fn attention_multi(&self, il: usize, nb: usize, nt: usize, maxblk: usize, choose: bool) -> Res<()> {
        let (k, v) = (&self.k, |p: &str| self.vec(&format!("blk.{il}.{p}")));
        let w = k.a.map(|o| self.b(o));
        let maxch = maxblk.min(UNION).div_ceil(64);
        let names = ["attn_k", "attn_v", "indexer.k_proj", "attn_q", "indexer.q_proj"].map(|p| format!("blk.{il}.{p}.weight"));
        let list: Vec<(&str, usize)> = names.iter().map(String::as_str).zip([k.a[1], k.a[2], k.a[4], k.a[0], k.a[3]]).collect();
        self.muls_dense(k.x, nb, if choose { &list } else { &list[..4] })?;
        let plain = w[0].wrapping_byte_add(BATCH / 2 * 8192 * 2);
        let cap = (self.ctx / 4 + 1).next_multiple_of(64);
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
            x: plain,
            mz: w[11].wrapping_byte_add(PSLICE),
            qg: v("attn_q_norm.weight"),
            kg: v("attn_k_norm.weight"),
            iqg: v("indexer.q_norm.weight"),
            ikg: v("indexer.k_norm.weight"),
            rope: null_mut(),
            kc: null_mut(),
            vc: null_mut(),
            vs: null_mut(),
            pool: null_mut(),
            iring: null_mut(),
            n: nb as c_int,
            pos: 0,
            cap: cap as c_int,
            maxch: maxch as c_int,
            u0: 0,
            nu: 0,
            vb: (self.vb | if self.k4 { 16 } else { 0 }) as c_int,
            few: self.few,
            tree_p: 0,
            tree_d: 0,
            desc: [0; 16],
            lay: 0,
            tt: self.b(self.mt + OFF_TILE),
            tl: self.b(self.mt + OFF_LIST),
            sq: self.b(self.mt + OFF_ATT + il * MAXSLOTS * 40),
            mrope: self.b(self.mt + OFF_ROPE),
        };
        let ntc = nt as c_int;
        unsafe {
            ck(tf_par(1))?;
            ck(q4_makv(&a, ntc))?;
            ck(q4_maq(&a, ntc))?;
            ck(q4_mapool(&a, ntc))?;
            if choose {
                ck(q4_maiq(&a, ntc))?;
            }
            ck(tf_par(0))?;
            let nch = (maxblk.div_ceil(256)).max(1) as c_int;
            let per = (SSLICE / (64 * cap)).clamp(1, nt);
            for u0 in (0..nt).step_by(per) {
                let mut b = a;
                (b.u0, b.nu) = (u0 as c_int, per.min(nt - u0) as c_int);
                if choose {
                    ck(q4_maiscore(&b, nch))?;
                }
                ck(q4_maisel(&b))?;
                ck(q4_mailist(&b))?;
            }
            ck(q4_mring_att(&a, ntc))?;
            let per = (PSLICE / (16 * maxch * 256 * 32)).clamp(1, nt);
            for u0 in (0..nt).step_by(per) {
                (a.u0, a.nu) = (u0 as c_int, per.min(nt - u0) as c_int);
                ck(q4_mascore(&a))?;
                ck(q4_anorm(&a))?;
                ck(q4_mavalue(&a))?;
            }
            ck(q4_tpack(plain, w[12], 4096, nb as c_int, 0))?;
        }
        self.mul(&format!("blk.{il}.attn_output.weight"), k.a[12], k.out, nb)
    }
}
