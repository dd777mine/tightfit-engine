//! Shared LRU+TTL disk cache of prefixes by SHA-256 of `(model_sig, tokens[..pos])`.
//! The same system prompt or history is deduplicated across all users and survives a server restart.
//! A record stores only the KV after the longest record with the same token beginning (`base`) and refers to it;
//! KV is stored as pieces by quads (`strides`: bytes per quad in each piece), the state is each record's own.
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{mpsc, Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};
use tightfit_hip::Res;

const MAGIC: &[u8; 8] = b"INKCACH3";
const HDR_LEN: usize = 128;
/// A common beginning shorter than this many quads is easier to write again than to refer to
const MIN_BASE: usize = 64;

#[rustfmt::skip]
const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let bit_len = (data.len() as u64) * 8;
    let rem = data.len() % 64;
    let pad = if rem < 56 { 56 - rem } else { 120 - rem };
    let total = data.len() + pad + 8;
    let block = |i: usize| -> u8 {
        if i < data.len() {
            data[i]
        } else if i == data.len() {
            0x80
        } else if i >= total - 8 {
            bit_len.to_be_bytes()[i - (total - 8)]
        } else {
            0
        }
    };
    for off in (0..total).step_by(64) {
        let mut w = [0u32; 64];
        for (i, slot) in w[..16].iter_mut().enumerate() {
            let b = off + i * 4;
            *slot = u32::from_be_bytes([block(b), block(b + 1), block(b + 2), block(b + 3)]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(add);
        }
    }
    let mut out = [0u8; 32];
    for (i, v) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_be_bytes());
    }
    out
}

/// Hash of the prefix `(model_sig, tokens)` for unambiguous addressing without collisions
pub fn prefix_hash(model_sig: u64, tokens: &[i32]) -> [u8; 32] {
    let mut buf = Vec::with_capacity(16 + tokens.len() * 4);
    buf.extend_from_slice(&model_sig.to_le_bytes());
    buf.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for &t in tokens {
        buf.extend_from_slice(&t.to_le_bytes());
    }
    sha256_bytes(&buf)
}

pub fn hex_key(k: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in k {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn mtime_secs(p: &Path) -> u64 {
    fs::metadata(p).and_then(|m| m.modified()).ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs())
}

pub struct DiskEntry {
    pub key: [u8; 32],
    pub pos: usize,
    pub m: usize,
    pub is_sys: bool,
    pub has_mm: bool,
    pub bytes: usize,
    pub last_used: u64,
    pub touched_at: u64,
    pub cache_tokens: Vec<i32>,
    pub path: PathBuf,
    /// The record with the KV beginning and how many first quads are taken from it (0: the KV is entirely own)
    pub base: Option<[u8; 32]>,
    pub base_q: usize,
}

struct OtherFile {
    path: PathBuf,
    bytes: usize,
    last_used: u64,
    is_sys: bool,
}

pub type LoadedBlob = (Arc<Vec<u8>>, Arc<Vec<u8>>, Vec<i32>, Vec<[i32; 3]>);
type InflightMap = HashMap<[u8; 32], LoadedBlob>;

enum DiskOp {
    Write {
        path: PathBuf,
        key: [u8; 32],
        model_sig: u64,
        pos: usize,
        m: usize,
        is_sys: bool,
        has_mm: bool,
        cache_tokens: Vec<i32>,
        tokens: Vec<i32>,
        coords: Vec<[i32; 3]>,
        state: Arc<Vec<u8>>,
        kv: Arc<Vec<u8>>,
        base: Option<[u8; 32]>,
        base_q: usize,
        strides: Vec<usize>,
    },
    Delete(PathBuf),
    Touch(PathBuf),
}

pub struct DiskStore {
    pub dir: PathBuf,
    pub model_sig: u64,
    pub max_bytes: usize,
    pub ttl_secs: u64,
    pub entries: Vec<DiskEntry>,
    /// Bytes per quad in each KV piece; empty means records do not refer to each other
    pub strides: Vec<usize>,
    others: Vec<OtherFile>,
    total_bytes: usize,
    inflight: Arc<Mutex<InflightMap>>,
    tx: mpsc::Sender<DiskOp>,
}

struct Header {
    sig: u64,
    key: [u8; 32],
    pos: usize,
    m: usize,
    is_sys: bool,
    has_mm: bool,
    state_len: usize,
    kv_len: usize,
    stride: usize,
    base: Option<[u8; 32]>,
    bytes: usize,
}

fn read_header(path: &Path) -> Option<Header> {
    let mut f = File::open(path).ok()?;
    let file_len = f.metadata().ok()?.len() as usize;
    if file_len < HDR_LEN {
        return None;
    }
    let mut h = [0u8; HDR_LEN];
    f.read_exact(&mut h).ok()?;
    if &h[0..8] != MAGIC {
        return None;
    }
    let u = |o: usize| u64::from_le_bytes(h[o..o + 8].try_into().unwrap());
    let model_sig = u(8);
    let mut key = [0u8; 32];
    key.copy_from_slice(&h[16..48]);
    let pos = u(48) as usize;
    let m = u(56) as usize;
    let is_sys = (h[64] & 1) != 0;
    let has_mm = (h[64] & 2) != 0;
    let state_len = u(72) as usize;
    let kv_len = u(80) as usize;
    let mm_len = if has_mm { pos.checked_mul(16)? } else { 0 };
    let expect = HDR_LEN.checked_add(pos.checked_mul(4)?)?.checked_add(mm_len)?.checked_add(state_len)?.checked_add(kv_len)?;
    if file_len != expect {
        return None;
    }
    let mut base = [0u8; 32];
    base.copy_from_slice(&h[96..128]);
    let base = (base != [0u8; 32]).then_some(base);
    Some(Header { sig: model_sig, key, pos, m, is_sys, has_mm, state_len, kv_len, stride: u(88) as usize, base, bytes: file_len })
}

fn read_tokens(path: &Path, pos: usize) -> Option<Vec<i32>> {
    let mut f = File::open(path).ok()?;
    f.seek(SeekFrom::Start(HDR_LEN as u64)).ok()?;
    let mut raw = vec![0u8; pos * 4];
    f.read_exact(&mut raw).ok()?;
    Some(raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
}

fn write_blob(
    path: &Path,
    model_sig: u64,
    key: &[u8; 32],
    pos: usize,
    m: usize,
    is_sys: bool,
    has_mm: bool,
    cache_tokens: &[i32],
    tokens: &[i32],
    coords: &[[i32; 3]],
    state: &[u8],
    kv: &[u8],
    base: Option<[u8; 32]>,
    base_q: usize,
    strides: &[usize],
) -> Res<()> {
    let io = |e: std::io::Error| format!("[tightfit-engine] ssd cache {}: {e}", path.display());
    let tmp = path.with_extension("inkc.tmp");
    {
        let mut f = File::create(&tmp).map_err(io)?;
        let mut h = [0u8; HDR_LEN];
        h[0..8].copy_from_slice(MAGIC);
        h[8..16].copy_from_slice(&model_sig.to_le_bytes());
        h[16..48].copy_from_slice(key);
        h[48..56].copy_from_slice(&(pos as u64).to_le_bytes());
        h[56..64].copy_from_slice(&(m as u64).to_le_bytes());
        h[64] = u8::from(is_sys) | (u8::from(has_mm) << 1);
        h[72..80].copy_from_slice(&(state.len() as u64).to_le_bytes());
        let stride: usize = strides.iter().sum();
        let q = pos.div_ceil(4);
        h[80..88].copy_from_slice(&((kv.len() - base_q * stride) as u64).to_le_bytes());
        h[88..96].copy_from_slice(&(stride as u64).to_le_bytes());
        if let Some(b) = base {
            h[96..128].copy_from_slice(&b);
        }
        f.write_all(&h).map_err(io)?;
        let mut tb = Vec::with_capacity(cache_tokens.len() * 4);
        for &t in cache_tokens {
            tb.extend_from_slice(&t.to_le_bytes());
        }
        f.write_all(&tb).map_err(io)?;
        if has_mm {
            let mut mb = Vec::with_capacity(pos * 16);
            for &t in tokens {
                mb.extend_from_slice(&t.to_le_bytes());
            }
            for &c in coords {
                for x in c {
                    mb.extend_from_slice(&x.to_le_bytes());
                }
            }
            f.write_all(&mb).map_err(io)?;
        }
        f.write_all(state).map_err(io)?;
        if base_q == 0 {
            f.write_all(kv).map_err(io)?;
        } else {
            let mut at = 0;
            for &st in strides {
                f.write_all(&kv[at + base_q * st..at + q * st]).map_err(io)?;
                at += q * st;
            }
        }
        f.sync_data().map_err(io)?;
    }
    fs::rename(&tmp, path).map_err(io)
}

impl DiskStore {
    pub fn open(dir: PathBuf, model_sig: u64, max_bytes: usize, ttl_secs: u64) -> Res<Self> {
        fs::create_dir_all(&dir).map_err(|e| format!("[tightfit-engine] ssd cache {}: {e}", dir.display()))?;
        let inflight = Arc::new(Mutex::new(HashMap::<[u8; 32], LoadedBlob>::new()));
        let bg_inflight = inflight.clone();
        let (tx, rx) = mpsc::channel::<DiskOp>();
        std::thread::spawn(move || {
            for op in rx {
                match op {
                    DiskOp::Write { path, key, model_sig, pos, m, is_sys, has_mm, cache_tokens, tokens, coords, state, kv, base, base_q, strides } => {
                        if !path.exists() {
                            if let Err(e) = write_blob(&path, model_sig, &key, pos, m, is_sys, has_mm, &cache_tokens, &tokens, &coords, &state, &kv, base, base_q, &strides) {
                                eprintln!("{e}");
                                let _ = fs::remove_file(path.with_extension("inkc.tmp"));
                            }
                        }
                        bg_inflight.lock().unwrap().remove(&key);
                    }
                    DiskOp::Delete(path) => {
                        let _ = fs::remove_file(path);
                    }
                    DiskOp::Touch(path) => {
                        if let Ok(f) = File::open(path) {
                            let _ = f.set_modified(SystemTime::now());
                        }
                    }
                }
            }
        });
        let mut store = Self { dir, model_sig, max_bytes, ttl_secs, entries: Vec::new(), strides: Vec::new(), others: Vec::new(), total_bytes: 0, inflight, tx };
        store.scan_dir();
        Ok(store)
    }

    fn scan_dir(&mut self) {
        let Ok(rd) = fs::read_dir(&self.dir) else { return };
        let now = now_secs();
        for ent in rd.flatten() {
            let path = ent.path();
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else { continue };
            if name.ends_with(".tmp") {
                let _ = fs::remove_file(&path);
                continue;
            }
            if !name.ends_with(".inkc") {
                continue;
            }
            let Some(Header { sig, key, pos, m, is_sys, has_mm, kv_len, stride, base, bytes, .. }) = read_header(&path) else {
                let _ = fs::remove_file(&path);
                continue;
            };
            let lu = mtime_secs(&path);
            if sig == self.model_sig {
                if let Some(cache_tokens) = read_tokens(&path, pos) {
                    if prefix_hash(self.model_sig, &cache_tokens) == key {
                        self.total_bytes += bytes;
                        let base_q = if base.is_some() && stride > 0 { pos.div_ceil(4).saturating_sub(kv_len / stride) } else { 0 };
                        self.entries.push(DiskEntry { key, pos, m, is_sys, has_mm, bytes, last_used: lu, touched_at: lu, cache_tokens, path, base, base_q });
                        continue;
                    }
                }
                let _ = fs::remove_file(&path);
            } else if self.ttl_secs > 0 && now.saturating_sub(lu) > self.ttl_secs {
                let _ = fs::remove_file(&path);
            } else {
                self.total_bytes += bytes;
                self.others.push(OtherFile { path, bytes, last_used: lu, is_sys });
            }
        }
        // Records without their base are useless
        loop {
            let keys: std::collections::HashSet<[u8; 32]> = self.entries.iter().map(|e| e.key).collect();
            let Some(i) = self.entries.iter().position(|e| e.base.is_some_and(|b| !keys.contains(&b))) else { break };
            self.remove_entry(i);
        }
        self.prune_expired();
        self.evict_to_fit(0, None);
    }

    fn index(&self, key: &[u8; 32]) -> Option<usize> {
        self.entries.iter().position(|e| &e.key == key)
    }

    fn remove_entry(&mut self, i: usize) {
        let rm = self.entries.remove(i);
        self.total_bytes = self.total_bytes.saturating_sub(rm.bytes);
        // A record not yet written is deleted by the queue after writing, others right away
        if self.inflight.lock().unwrap().contains_key(&rm.key) {
            let _ = self.tx.send(DiskOp::Delete(rm.path));
        } else {
            let _ = fs::remove_file(rm.path);
        }
    }

    /// Keys of records that someone refers to (they must not be deleted)
    fn referenced(&self) -> std::collections::HashSet<[u8; 32]> {
        self.entries.iter().filter_map(|e| e.base).collect()
    }

    pub fn contains(&self, key: &[u8; 32]) -> bool {
        self.entries.iter().any(|e| &e.key == key)
    }

    pub fn summary(&self) -> (usize, usize) {
        (self.entries.len(), self.total_bytes)
    }

    pub fn best_match(&self, p: &[i32]) -> Option<(usize, usize)> {
        let room = p.len().saturating_sub(1);
        self.entries.iter().enumerate().filter(|(_, e)| e.pos > 0 && e.pos <= room && p[..e.pos] == e.cache_tokens[..]).max_by_key(|(_, e)| e.pos).map(|(i, e)| (e.pos, i))
    }

    pub fn touch(&mut self, idx: usize) {
        let now = now_secs();
        let mut at = Some(idx);
        while let Some(i) = at {
            let e = &mut self.entries[i];
            e.last_used = now;
            if now.saturating_sub(e.touched_at) >= 60 {
                e.touched_at = now;
                let _ = self.tx.send(DiskOp::Touch(e.path.clone()));
            }
            at = e.base.and_then(|b| self.index(&b));
        }
    }

    pub fn load_blob(&mut self, idx: usize) -> Res<LoadedBlob> {
        self.touch(idx);
        let key = self.entries[idx].key;
        if let Some(hit) = self.inflight.lock().unwrap().get(&key).cloned() {
            return Ok(hit);
        }
        let path = &self.entries[idx].path;
        let io = |e: std::io::Error| format!("[tightfit-engine] ssd cache {}: {e}", path.display());
        let (mut f, h) = self.open_entry(idx)?;
        let pos = h.pos;
        f.seek(SeekFrom::Start((HDR_LEN + pos * 4) as u64)).map_err(io)?;
        let (tokens, coords) = if h.has_mm {
            let mut mb = vec![0u8; pos * 16];
            f.read_exact(&mut mb).map_err(io)?;
            let toks: Vec<i32> = mb[..pos * 4].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
            let cs: Vec<[i32; 3]> = mb[pos * 4..]
                .chunks_exact(12)
                .map(|c| [i32::from_le_bytes(c[0..4].try_into().unwrap()), i32::from_le_bytes(c[4..8].try_into().unwrap()), i32::from_le_bytes(c[8..12].try_into().unwrap())])
                .collect();
            (toks, cs)
        } else {
            (self.entries[idx].cache_tokens.clone(), (0..pos).map(|i| [i as i32; 3]).collect())
        };
        let mut state = vec![0u8; h.state_len];
        f.read_exact(&mut state).map_err(io)?;
        let kv = if self.entries[idx].base_q == 0 {
            let mut kv = vec![0u8; h.kv_len];
            f.read_exact(&mut kv).map_err(io)?;
            kv
        } else {
            self.assemble(idx)?
        };
        Ok((Arc::new(state), Arc::new(kv), tokens, coords))
    }

    fn open_entry(&self, idx: usize) -> Res<(File, Header)> {
        let e = &self.entries[idx];
        let path = &e.path;
        let h = read_header(path).ok_or_else(|| format!("[tightfit-engine] ssd cache is damaged {}", path.display()))?;
        if h.sig != self.model_sig || h.key != e.key || h.pos != e.pos || (h.base.is_some() && h.stride != self.strides.iter().sum::<usize>()) {
            return Err(format!("[tightfit-engine] ssd cache does not match {}", path.display()));
        }
        let f = File::open(path).map_err(|e| format!("[tightfit-engine] ssd cache {}: {e}", path.display()))?;
        Ok((f, h))
    }

    /// Assemble the KV of a record along the chain of bases: each quad is read once
    fn assemble(&self, idx: usize) -> Res<Vec<u8>> {
        let stride: usize = self.strides.iter().sum();
        let q = self.entries[idx].pos.div_ceil(4);
        let mut out = vec![0u8; q * stride];
        let (mut cur, mut hi) = (idx, q);
        loop {
            let e = &self.entries[cur];
            let (lo, cq) = (e.base_q.min(hi), e.pos.div_ceil(4));
            // A record not yet written lies in memory in full
            let live = self.inflight.lock().unwrap().get(&e.key).map(|x| x.1.clone());
            let mut file = if live.is_none() && lo < hi {
                let (f, h) = self.open_entry(cur)?;
                let kv_at = HDR_LEN + h.pos * 4 + if h.has_mm { h.pos * 16 } else { 0 } + h.state_len;
                Some((f, kv_at))
            } else {
                None
            };
            let (mut out_at, mut live_at, mut tail_at) = (0, 0, 0);
            for &st in &self.strides {
                let dst = &mut out[out_at + lo * st..out_at + hi * st];
                if let Some(v) = &live {
                    dst.copy_from_slice(&v[live_at + lo * st..live_at + hi * st]);
                } else if let Some((f, kv_at)) = &mut file {
                    let io = |e: std::io::Error| format!("[tightfit-engine] ssd cache: {e}");
                    f.seek(SeekFrom::Start((*kv_at + tail_at + (lo - e.base_q) * st) as u64)).map_err(io)?;
                    f.read_exact(dst).map_err(io)?;
                }
                out_at += q * st;
                live_at += cq * st;
                tail_at += (cq - e.base_q) * st;
            }
            hi = lo;
            if hi == 0 {
                return Ok(out);
            }
            cur = e.base.and_then(|b| self.index(&b)).ok_or_else(|| format!("[tightfit-engine] ssd cache: no base for {}", e.path.display()))?;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn save_async(&mut self, key: [u8; 32], cache_tokens: Vec<i32>, tokens: Vec<i32>, coords: Vec<[i32; 3]>, m: usize, is_sys: bool, state: Arc<Vec<u8>>, kv: Arc<Vec<u8>>) {
        if self.max_bytes == 0 || self.contains(&key) {
            return;
        }
        let pos = cache_tokens.len();
        let has_mm = cache_tokens != tokens || coords.iter().enumerate().any(|(i, &c)| c != [i as i32; 3]);
        self.prune_expired();
        // The base is the longest record with the same beginning (images are recognised by marks in `cache_tokens`) whose KV has the expected length
        let stride: usize = self.strides.iter().sum();
        let found = (stride > 0 && kv.len() == pos.div_ceil(4) * stride)
            .then(|| self.entries.iter().filter(|e| e.pos < pos && e.pos / 4 >= MIN_BASE && cache_tokens[..e.pos] == e.cache_tokens[..]).max_by_key(|e| e.pos).map(|e| (e.key, e.pos / 4)))
            .flatten();
        let (base, base_q) = found.map_or((None, 0), |(k, q)| (Some(k), q));
        let bytes = HDR_LEN + pos * 4 + if has_mm { pos * 16 } else { 0 } + state.len() + kv.len() - base_q * stride;
        if bytes > self.max_bytes {
            return;
        }
        self.evict_to_fit(bytes, base);
        if self.total_bytes + bytes > self.max_bytes {
            return;
        }
        let now = now_secs();
        let path = self.dir.join(format!("{}.inkc", hex_key(&key)));
        self.inflight.lock().unwrap().insert(key, (state.clone(), kv.clone(), tokens.clone(), coords.clone()));
        self.total_bytes += bytes;
        self.entries.push(DiskEntry { key, pos, m, is_sys, has_mm, bytes, last_used: now, touched_at: now, cache_tokens: cache_tokens.clone(), path: path.clone(), base, base_q });
        let _ = self.tx.send(DiskOp::Write { path, key, model_sig: self.model_sig, pos, m, is_sys, has_mm, cache_tokens, tokens, coords, state, kv, base, base_q, strides: self.strides.clone() });
    }

    fn prune_expired(&mut self) {
        if self.ttl_secs == 0 {
            return;
        }
        let now = now_secs();
        loop {
            let used = self.referenced();
            let Some(i) = self.entries.iter().position(|e| now.saturating_sub(e.last_used) > self.ttl_secs && !used.contains(&e.key)) else { break };
            self.remove_entry(i);
        }
        let tx = &self.tx;
        let total = &mut self.total_bytes;
        self.others.retain(|o| {
            let keep = now.saturating_sub(o.last_used) <= self.ttl_secs;
            if !keep {
                *total = total.saturating_sub(o.bytes);
                let _ = tx.send(DiskOp::Delete(o.path.clone()));
            }
            keep
        });
    }

    fn evict_to_fit(&mut self, need: usize, keep: Option<[u8; 32]>) {
        let score = |lu: u64, sys: bool| lu / 60 + if sys { 10080 } else { 0 };
        while self.total_bytes + need > self.max_bytes {
            let used = self.referenced();
            let best_ent = self.entries.iter().enumerate().filter(|(_, e)| !used.contains(&e.key) && keep != Some(e.key)).min_by_key(|(_, e)| score(e.last_used, e.is_sys));
            let best_oth = self.others.iter().enumerate().min_by_key(|(_, o)| score(o.last_used, o.is_sys));
            match (best_ent, best_oth) {
                (Some((ei, e)), Some((oi, o))) => {
                    if score(o.last_used, o.is_sys) <= score(e.last_used, e.is_sys) {
                        let rm = self.others.remove(oi);
                        self.total_bytes = self.total_bytes.saturating_sub(rm.bytes);
                        let _ = self.tx.send(DiskOp::Delete(rm.path));
                    } else {
                        let rm = self.entries.remove(ei);
                        self.total_bytes = self.total_bytes.saturating_sub(rm.bytes);
                        let _ = self.tx.send(DiskOp::Delete(rm.path));
                    }
                }
                (Some((ei, _)), None) => {
                    let rm = self.entries.remove(ei);
                    self.total_bytes = self.total_bytes.saturating_sub(rm.bytes);
                    let _ = self.tx.send(DiskOp::Delete(rm.path));
                }
                (None, Some((oi, _))) => {
                    let rm = self.others.remove(oi);
                    self.total_bytes = self.total_bytes.saturating_sub(rm.bytes);
                    let _ = self.tx.send(DiskOp::Delete(rm.path));
                }
                (None, None) => break,
            }
        }
    }

    /// Tests only: wait until the queue of the background writer thread is empty
    #[cfg(test)]
    pub(crate) fn flush_for_test(&self) {
        for _ in 0..200 {
            if self.inflight.lock().unwrap().is_empty() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("tf_cache_test_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        p
    }

    #[test]
    fn sha256_reference() {
        let d = sha256_bytes(b"abc");
        assert_eq!(hex_key(&d), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    #[test]
    fn common_prefix_disk_dedup_and_lru() {
        let dir = temp_dir("lru");
        let sys_toks: Vec<i32> = (1..=32).collect();
        let k_sys = prefix_hash(42, &sys_toks);
        let st = Arc::new(vec![1u8; 256]);
        let kv = Arc::new(vec![2u8; 256]);
        {
            let mut ds = DiskStore::open(dir.clone(), 42, 2000, 3600).unwrap();
            let cs = |v: &[i32]| -> Vec<[i32; 3]> { (0..v.len()).map(|i| [i as i32; 3]).collect() };
            ds.save_async(k_sys, sys_toks.clone(), sys_toks.clone(), cs(&sys_toks), 0, true, st.clone(), kv.clone());
            // A second user with the same system prompt creates no duplicate
            ds.save_async(k_sys, sys_toks.clone(), sys_toks.clone(), cs(&sys_toks), 0, true, st.clone(), kv.clone());
            assert_eq!(ds.entries.len(), 1);
            // A plain tail is evicted first when the limit is exceeded
            let chat_a: Vec<i32> = (1..=40).collect();
            ds.save_async(prefix_hash(42, &chat_a), chat_a.clone(), chat_a.clone(), cs(&chat_a), 1, false, st.clone(), kv.clone());
            let chat_b: Vec<i32> = (101..=140).collect();
            ds.save_async(prefix_hash(42, &chat_b), chat_b.clone(), chat_b.clone(), cs(&chat_b), 1, false, st.clone(), kv.clone());
            ds.flush_for_test();
        }
        // Restart with another session on the same disk
        let mut ds2 = DiskStore::open(dir.clone(), 42, 2000, 3600).unwrap();
        let mut user2_prompt = sys_toks.clone();
        user2_prompt.extend([999, 1000, 1001]);
        let hit = ds2.best_match(&user2_prompt);
        assert!(hit.is_some(), "a shared system prompt must survive a restart and the cleanup of plain tails");
        let (pos, idx) = hit.unwrap();
        assert_eq!(pos, 32);
        let (lst, lkv, _, _) = ds2.load_blob(idx).unwrap();
        assert_eq!(&*lst, &*st);
        assert_eq!(&*lkv, &*kv);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn expired_ttl_is_removed() {
        let dir = temp_dir("ttl");
        let toks = vec![10, 20, 30];
        let key = prefix_hash(7, &toks);
        let p = dir.join(format!("{}.inkc", hex_key(&key)));
        fs::create_dir_all(&dir).unwrap();
        write_blob(&p, 7, &key, toks.len(), 0, true, false, &toks, &toks, &[], &[3u8; 16], &[4u8; 16], None, 0, &[]).unwrap();
        let old = SystemTime::now() - std::time::Duration::from_secs(3600);
        File::open(&p).unwrap().set_modified(old).unwrap();
        let ds = DiskStore::open(dir.clone(), 7, 10_000, 60).unwrap();
        assert_eq!(ds.entries.len(), 0);
        assert!(!p.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn common_kv_beginning_is_stored_once() {
        let dir = temp_dir("base");
        let strides = vec![3usize, 2];
        // KV of two pieces: a byte depends on the piece and the quad number, as with identical beginnings
        let kv = |n: usize| -> Arc<Vec<u8>> { Arc::new([3usize, 2].iter().enumerate().flat_map(|(p, &st)| (0..n.div_ceil(4) * st).map(move |i| (i * 7 + p * 101) as u8)).collect()) };
        let cs = |n: usize| -> Vec<[i32; 3]> { (0..n).map(|i| [i as i32; 3]).collect() };
        let toks: Vec<i32> = (0..2000).collect();
        let lens = [401usize, 900, 1503];
        {
            let mut ds = DiskStore::open(dir.clone(), 9, 1 << 20, 3600).unwrap();
            ds.strides = strides.clone();
            for &n in &lens {
                let t = toks[..n].to_vec();
                ds.save_async(prefix_hash(9, &t), t.clone(), t.clone(), cs(n), 1, false, Arc::new(vec![n as u8; 16]), kv(n));
            }
            assert_eq!((ds.entries[1].base_q, ds.entries[2].base_q), (100, 225));
            ds.flush_for_test();
        }
        let mut ds = DiskStore::open(dir.clone(), 9, 1 << 20, 3600).unwrap();
        ds.strides = strides;
        for &n in &lens {
            let (pos, i) = ds.best_match(&toks[..n + 1]).unwrap();
            assert_eq!(pos, n);
            let (state, got, _, _) = ds.load_blob(i).unwrap();
            assert_eq!(&*got, &*kv(n), "KV of length {n} assembled along the chain");
            assert_eq!(state[0], n as u8);
        }
        // A dialog with images (own marks and coordinates) also writes only the new part
        {
            let t = toks[..1801].to_vec();
            let (mut real, mut coords) = (t.clone(), cs(1801));
            (real[50], coords[60]) = (-7, [3, 4, 5]);
            let key = prefix_hash(9, &t);
            ds.save_async(key, t.clone(), real.clone(), coords.clone(), 1, false, Arc::new(vec![8u8; 16]), kv(1801));
            assert_eq!(ds.entries.last().unwrap().base_q, 375);
            ds.flush_for_test();
            let i = ds.index(&key).unwrap();
            let (_, got, tk, c) = ds.load_blob(i).unwrap();
            assert_eq!(&*got, &*kv(1801), "KV of a dialog with an image assembled along the chain");
            assert_eq!((tk, c), (real, coords));
            ds.remove_entry(i);
        }
        // Eviction does not touch a base that others refer to
        ds.max_bytes = ds.total_bytes - 1;
        ds.evict_to_fit(0, None);
        assert!(ds.entries.iter().any(|e| e.pos == 401) && ds.entries.iter().any(|e| e.pos == 900) && ds.entries.len() == 2);
        let _ = fs::remove_dir_all(&dir);
    }
}
