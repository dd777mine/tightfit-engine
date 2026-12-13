//! Two-level memory of read dialogs and prefixes: active snapshots in RAM (LRU) + a shared hash cache on SSD.
//! Identical prefixes (system prompts of different programs or users) are deduplicated by SHA-256 and shared through Arc.
use crate::{
    disk_cache::{prefix_hash, DiskStore},
    engine::Engine,
    gen::Gen,
};
use std::{sync::Arc, time::Instant};
use tightfit_hip::Res;

/// An active slot parked in RAM for the preemptive scheduler
pub struct ParkedSlot {
    pub pos: usize,
    m: usize,
    tokens: Vec<i32>,
    coords: Vec<[i32; 3]>,
    cache_tokens: Vec<i32>,
    snaps: Vec<Snap>,
    state: Vec<u8>,
    kv: Vec<u8>,
    /// File on SSD if the state and KV were unloaded from RAM; the state length in it
    file: Option<(std::path::PathBuf, usize)>,
}

impl ParkedSlot {
    /// Taken in RAM, bytes
    pub fn bytes(&self) -> usize {
        self.state.len() + self.kv.len()
    }
    /// Unload the state and KV to SSD
    pub fn spill(&mut self, path: std::path::PathBuf) -> Res<()> {
        use std::io::Write;
        let io = |e: std::io::Error| format!("[tightfit-engine] {}: {e}", path.display());
        let mut f = std::fs::File::create(&path).map_err(io)?;
        f.write_all(&self.state).and_then(|()| f.write_all(&self.kv)).map_err(io)?;
        let n = self.state.len();
        (self.state, self.kv) = (Vec::new(), Vec::new());
        self.file = Some((path, n));
        Ok(())
    }
    fn unspill(&mut self) -> Res<()> {
        let Some((path, n)) = self.file.take() else { return Ok(()) };
        let mut v = std::fs::read(&path).map_err(|e| format!("[tightfit-engine] {}: {e}", path.display()))?;
        self.kv = v.split_off(n);
        self.state = v;
        let _ = std::fs::remove_file(&path);
        Ok(())
    }
}

/// An abandoned parked record leaves no file
impl Drop for ParkedSlot {
    fn drop(&mut self) {
        if let Some((path, _)) = &self.file {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// State after `pos` tokens: linear attention, rings, drafter KV
#[derive(Clone)]
pub struct Snap {
    pub pos: usize,
    m: usize,
    key: [u8; 32],
    data: Arc<Vec<u8>>,
}

#[derive(Clone)]
struct Saved {
    key: [u8; 32],
    cache_tokens: Vec<i32>,
    tokens: Vec<i32>,
    coords: Vec<[i32; 3]>,
    snaps: Vec<Snap>,
    kv: Arc<Vec<u8>>,
    last_used: u64,
}

#[derive(Default)]
pub struct Cache {
    /// Snapshots of the current active dialog by ascending place
    snaps: Vec<Snap>,
    /// Recent dialogs and system prefixes in RAM (LRU by `last_used`)
    saved: Vec<Saved>,
    /// How many bytes may be taken in RAM
    pub limit: usize,
    tick: u64,
    pub model_sig: u64,
    pub disk: Option<DiskStore>,
}

/// Snapshots per dialog, and the smallest loss worth saving a prefix or dialog for
/// A snapshot is the whole chat state (~64 MB) in host memory, so there are few: system, one middle and the two last
const SNAPS: usize = 4;
const WORTH: usize = 128;

fn common(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

/// The farthest snapshot within the common beginning
fn best(snaps: &[Snap], same: usize) -> usize {
    snaps.iter().rev().find(|s| s.pos <= same).map_or(0, |s| s.pos)
}

impl Cache {
    pub fn new(limit: usize) -> Self {
        Self { limit, ..Default::default() }
    }

    pub fn with_disk(limit: usize, model_sig: u64, disk: Option<DiskStore>) -> Self {
        Self { limit, model_sig, disk, ..Default::default() }
    }

    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    /// Physical memory taken by the RAM cache without double counting shared `Arc` blocks
    fn bytes(&self) -> usize {
        let mut seen: Vec<usize> = Vec::new();
        let mut total = 0usize;
        let mut add = |arc: &Arc<Vec<u8>>| {
            let ptr = Arc::as_ptr(arc) as usize;
            if !seen.contains(&ptr) {
                seen.push(ptr);
                total += arc.len();
            }
        };
        for s in &self.snaps {
            add(&s.data);
        }
        for d in &self.saved {
            add(&d.kv);
            for s in &d.snaps {
                add(&s.data);
            }
        }
        total
    }

    fn snap_by_key(&self, key: &[u8; 32]) -> Option<Arc<Vec<u8>>> {
        self.snaps.iter().chain(self.saved.iter().flat_map(|d| d.snaps.iter())).find(|s| &s.key == key).map(|s| Arc::clone(&s.data))
    }

    fn trim_ram(&mut self) {
        while self.bytes() > self.limit && !self.saved.is_empty() {
            let victim = self.saved.iter().enumerate().min_by_key(|(_, d)| d.last_used).unwrap().0;
            self.saved.remove(victim);
        }
    }

    fn add(&mut self, s: Snap) {
        self.snaps.retain(|x| x.pos < s.pos);
        self.snaps.push(s);
        // The first snapshot (end of the system part) and the two last ones are needed most
        if self.snaps.len() > SNAPS {
            let i = (1..self.snaps.len() - 2).min_by_key(|&i| self.snaps[i + 1].pos - self.snaps[i - 1].pos).unwrap();
            self.snaps.remove(i);
        }
        self.trim_ram();
    }

    fn upsert_ram(&mut self, mut entry: Saved) {
        if self.limit == 0 {
            return;
        }
        if let Some(old) = self.saved.iter_mut().find(|d| d.key == entry.key) {
            old.last_used = entry.last_used;
            if entry.snaps.len() > old.snaps.len() {
                old.snaps = entry.snaps;
            }
            return;
        }
        if entry.kv.len() <= self.limit {
            entry.last_used = entry.last_used.max(self.tick);
            self.saved.push(entry);
            self.trim_ram();
        }
    }
}

impl Gen {
    fn capture_state(&self) -> Res<Arc<Vec<u8>>> {
        let mut data = self.e.save(&self.e.state_parts())?;
        if let Some(d) = &self.d {
            data.extend(self.e.save(&[d.state(&self.e)])?);
        }
        Ok(Arc::new(data))
    }

    fn snap_as(&mut self, persist_disk: bool, is_sys: bool) -> Res<()> {
        let (pos, m) = (self.e.pos(), self.e.m);
        if pos == 0 || (self.cache.limit == 0 && self.cache.disk.is_none()) {
            return Ok(());
        }
        let key = prefix_hash(self.cache.model_sig, &self.e.cache_tokens);
        let data = match self.cache.snap_by_key(&key) {
            Some(arc) => arc,
            None => self.capture_state()?,
        };
        let snap = Snap { pos, m, key, data: Arc::clone(&data) };
        if self.cache.snaps.last().is_none_or(|s| s.pos != pos) {
            self.cache.add(snap.clone());
        }
        if !persist_disk || pos < WORTH {
            return Ok(());
        }
        let in_ram = self.cache.saved.iter().any(|d| d.key == key);
        let in_disk = self.cache.disk.as_ref().is_some_and(|d| d.contains(&key));
        if in_ram && in_disk {
            let tick = self.cache.next_tick();
            if let Some(d) = self.cache.saved.iter_mut().find(|d| d.key == key) {
                d.last_used = tick;
            }
            if let Some(disk) = &mut self.cache.disk {
                if let Some(idx) = disk.entries.iter().position(|e| e.key == key) {
                    disk.touch(idx);
                }
            }
            return Ok(());
        }
        let kv = Arc::new(self.e.save(&self.e.kv_parts(pos))?);
        let cache_tokens = self.e.cache_tokens.clone();
        let tokens = self.e.tokens.clone();
        let coords = self.e.coords.clone();
        if is_sys && self.cache.limit > 0 {
            let tick = self.cache.next_tick();
            self.cache.upsert_ram(Saved { key, cache_tokens: cache_tokens.clone(), tokens: tokens.clone(), coords: coords.clone(), snaps: vec![snap], kv: Arc::clone(&kv), last_used: tick });
        }
        if let Some(disk) = &mut self.cache.disk {
            disk.save_async(key, cache_tokens, tokens, coords, m, is_sys, data, kv);
        }
        Ok(())
    }

    pub fn snap(&mut self) -> Res<()> {
        self.snap_as(false, false)
    }

    /// Save a system mark (a prefix shared by different users) and send it to SSD
    pub fn save_mark(&mut self) -> Res<()> {
        self.snap_as(true, true)
    }

    /// Asynchronously commit the tail of the active dialog to SSD after answering the client
    pub fn persist_tail(&mut self) -> Res<()> {
        self.snap_as(true, false)
    }

    fn restore(&mut self, s: Snap) -> Res<()> {
        let mut at = self.e.load(&self.e.state_parts(), &s.data)?;
        if let Some(d) = &self.d {
            at += self.e.load(&[d.state(&self.e)], &s.data[at..])?;
        }
        assert_eq!(at, s.data.len());
        self.e.tokens.truncate(s.pos);
        self.e.coords.truncate(s.pos);
        self.e.cache_tokens.truncate(s.pos);
        self.e.m = s.m;
        self.cache.snaps.retain(|x| x.pos <= s.pos);
        Ok(())
    }

    /// [tightfit-engine] Snapshots belong to an agent; when the active agent changes they are swapped with the scheduler's storage
    pub fn swap_snaps(&mut self, v: &mut Vec<Snap>) {
        std::mem::swap(&mut self.cache.snaps, v);
    }

    /// Forget the current dialog: after an error it cannot be trusted
    pub fn forget(&mut self) {
        self.e.tokens.clear();
        self.e.coords.clear();
        self.e.cache_tokens.clear();
        self.e.m = 0;
        self.cache.snaps.clear();
    }

    /// Quick parking of the active slot in RAM when the scheduler switches context
    pub fn park_slot(&mut self) -> Res<ParkedSlot> {
        let pos = self.e.pos();
        let state = if pos > 0 {
            let mut v = self.e.save(&self.e.state_parts())?;
            if let Some(d) = &self.d {
                v.extend(self.e.save(&[d.state(&self.e)])?);
            }
            v
        } else {
            Vec::new()
        };
        let kv = if pos > 0 { self.e.save(&self.e.kv_parts(pos))? } else { Vec::new() };
        Ok(ParkedSlot {
            pos,
            m: self.e.m,
            tokens: self.e.tokens.clone(),
            coords: self.e.coords.clone(),
            cache_tokens: self.e.cache_tokens.clone(),
            snaps: self.cache.snaps.clone(),
            state,
            kv,
            file: None,
        })
    }

    /// Return a previously parked slot to the GPU
    pub fn resume_slot(&mut self, mut p: ParkedSlot) -> Res<()> {
        p.unspill()?;
        if p.pos > 0 {
            self.e.ensure_kv(p.pos)?;
            self.e.load(&self.e.kv_parts(p.pos), &p.kv)?;
            let mut at = self.e.load(&self.e.state_parts(), &p.state)?;
            if let Some(d) = &self.d {
                at += self.e.load(&[d.state(&self.e)], &p.state[at..])?;
            }
            assert_eq!(at, p.state.len());
        } else {
            self.e.reset()?;
        }
        self.e.tokens = std::mem::take(&mut p.tokens);
        self.e.coords = std::mem::take(&mut p.coords);
        self.e.cache_tokens = std::mem::take(&mut p.cache_tokens);
        self.e.m = p.m;
        self.cache.snaps = std::mem::take(&mut p.snaps);
        Ok(())
    }

    fn stash_live(&mut self, here: usize, len: usize) -> Res<()> {
        if len < WORTH || len.saturating_sub(here) <= WORTH {
            return Ok(());
        }
        let key = prefix_hash(self.cache.model_sig, &self.e.cache_tokens);
        self.snap()?;
        let need_ram = self.cache.limit > 0 && self.e.kv_bytes(len) < self.cache.limit;
        let need_disk = self.cache.disk.as_ref().is_some_and(|d| !d.contains(&key));
        if !need_ram && !need_disk {
            return Ok(());
        }
        let kv = Arc::new(self.e.save(&self.e.kv_parts(len))?);
        let cache_tokens = self.e.cache_tokens.clone();
        let tokens = self.e.tokens.clone();
        let coords = self.e.coords.clone();
        let m = self.e.m;
        let state = self.cache.snaps.last().map(|s| Arc::clone(&s.data));
        if need_ram {
            let tick = self.cache.next_tick();
            self.cache.upsert_ram(Saved {
                key,
                cache_tokens: cache_tokens.clone(),
                tokens: tokens.clone(),
                coords: coords.clone(),
                snaps: self.cache.snaps.clone(),
                kv: Arc::clone(&kv),
                last_used: tick,
            });
        }
        if need_disk {
            if let (Some(disk), Some(st)) = (&mut self.cache.disk, state) {
                disk.save_async(key, cache_tokens, tokens, coords, m, false, st, kv);
            }
        }
        Ok(())
    }

    /// Prepare the engine for a prompt: finds the best snapshot among the live dialog, the active RAM cache and SSD
    pub fn seat(&mut self, p: &[i32]) -> Res<usize> {
        let room = p.len().saturating_sub(1);
        let len = self.e.pos();
        let same = common(&self.e.cache_tokens, p).min(room);

        let ram_hit = (self.cache.limit > 0)
            .then(|| self.cache.saved.iter().enumerate().map(|(i, d)| (best(&d.snaps, common(&d.cache_tokens, p).min(room)), i)).max_by_key(|x| x.0).filter(|x| x.0 > 0))
            .flatten();
        let disk_hit = self.cache.disk.as_ref().and_then(|d| d.best_match(p));

        if same == len && len > 0 {
            let better_ram = ram_hit.is_some_and(|(at, _)| at > len + WORTH / 8);
            let better_disk = disk_hit.is_some_and(|(dp, _)| dp > len + WORTH / 8);
            if !better_ram && !better_disk {
                return Ok(len);
            }
        }

        let here = if same == len { len } else { best(&self.cache.snaps, same) };
        let best_ram_at = ram_hit.map_or(0, |x| x.0);
        let best_disk_pos = disk_hit.map_or(0, |x| x.0);

        // Clone the candidate Arc from RAM before stash_live() so that trim_ram() does not shift indices
        let win_ram = if best_ram_at > here + WORTH / 8 && best_ram_at >= best_disk_pos {
            let idx = ram_hit.unwrap().1;
            let tick = self.cache.next_tick();
            self.cache.saved[idx].last_used = tick;
            Some((best_ram_at, self.cache.saved[idx].clone()))
        } else {
            None
        };
        let win_disk = if win_ram.is_none() && best_disk_pos > here + WORTH / 8 { disk_hit } else { None };

        let mine = (win_ram.is_none() && win_disk.is_none() && here > 0).then(|| self.cache.snaps.iter().find(|s| s.pos == here).cloned()).flatten();

        if win_ram.is_some() || win_disk.is_some() || here < len {
            self.stash_live(here, len)?;
        }

        if let Some((at, s)) = win_ram {
            self.e.ensure_kv(s.tokens.len())?;
            self.e.load(&self.e.kv_parts(s.tokens.len()), &s.kv)?;
            (self.e.tokens, self.e.coords, self.e.cache_tokens, self.cache.snaps) = (s.tokens, s.coords, s.cache_tokens, s.snaps);
            let snap = self.cache.snaps.iter().find(|s| s.pos == at).cloned().unwrap();
            self.restore(snap)?;
            return Ok(at);
        }

        if let Some((dp, di)) = win_disk {
            let t0 = Instant::now();
            let (cache_tokens, m, key, is_sys) = {
                let d = &self.cache.disk.as_ref().unwrap().entries[di];
                (d.cache_tokens.clone(), d.m, d.key, d.is_sys)
            };
            let (state, kv, tokens, coords) = self.cache.disk.as_mut().unwrap().load_blob(di)?;
            let mb = (state.len() + kv.len()) as f64 / 1e6;
            self.e.ensure_kv(dp)?;
            self.e.load(&self.e.kv_parts(dp), &kv)?;
            self.e.tokens = tokens.clone();
            self.e.coords = coords.clone();
            self.e.cache_tokens = cache_tokens.clone();
            let snap = Snap { pos: dp, m, key, data: Arc::clone(&state) };
            self.cache.snaps = vec![snap.clone()];
            self.restore(snap.clone())?;
            if self.cache.limit > 0 {
                let tick = self.cache.next_tick();
                self.cache.upsert_ram(Saved { key, cache_tokens, tokens, coords, snaps: vec![snap], kv, last_used: tick });
            }
            println!("[tightfit-engine] ssd cache: loaded {}prefix {dp} ({mb:.1} MB in {:.2} s)", if is_sys { "system " } else { "" }, t0.elapsed().as_secs_f64());
            return Ok(dp);
        }

        if let Some(s) = mine {
            if here < len {
                self.restore(s)?;
            }
            Ok(here)
        } else {
            self.e.reset()?;
            self.cache.snaps.clear();
            Ok(0)
        }
    }

    /// Save the live dialog to RAM and SSD before deleting the chat
    pub fn stash(&mut self) -> Res<()> {
        self.stash_live(0, self.e.pos())
    }

    /// Evicted dialogs in RAM and bytes taken
    pub fn cached(&self) -> (usize, usize) {
        (self.cache.saved.len(), self.cache.bytes())
    }

    /// Records on SSD and bytes taken on disk
    pub fn disk_cached(&self) -> (usize, usize) {
        self.cache.disk.as_ref().map_or((0, 0), DiskStore::summary)
    }

    /// How many tokens of the beginning of `p` are already in the live dialog, the RAM cache or on SSD (without rearranging)
    pub fn match_len(&self, p: &[i32]) -> usize {
        let room = p.len().saturating_sub(1);
        let len = self.e.pos();
        let same = common(&self.e.cache_tokens, p).min(room);
        let here = if same == len { len } else { best(&self.cache.snaps, same) };
        let ram = (self.cache.limit > 0).then(|| self.cache.saved.iter().map(|d| best(&d.snaps, common(&d.cache_tokens, p).min(room))).max()).flatten().unwrap_or(0);
        let disk = self.cache.disk.as_ref().and_then(|d| d.best_match(p)).map_or(0, |x| x.0);
        here.max(ram).max(disk)
    }
}

/// Where a piece of engine memory lies
#[derive(Clone, Copy)]
pub enum Zone {
    Fast,
    State,
    Kv,
}
impl Zone {
    pub(crate) fn of(slow: bool) -> Self {
        if slow {
            Zone::State
        } else {
            Zone::Fast
        }
    }
}
/// A piece of engine memory: where, offset, length
pub type Part = (Zone, usize, usize);
impl Engine {
    pub fn save(&self, parts: &[Part]) -> Res<Vec<u8>> {
        let mut v = vec![0u8; parts.iter().map(|p| p.2).sum()];
        let mut at = 0;
        for &(z, off, n) in parts {
            let dst = &mut v[at..at + n];
            match z {
                Zone::Fast => self.st.fast.read(off, dst)?,
                Zone::State => self.head.as_ref().unwrap().read(off, dst)?,
                Zone::Kv => self.chat.read(off, dst)?,
            }
            at += n;
        }
        Ok(v)
    }
    /// Put the pieces back; how many bytes were taken
    pub fn load(&mut self, parts: &[Part], v: &[u8]) -> Res<usize> {
        let mut at = 0;
        for &(z, off, n) in parts {
            let src = &v[at..at + n];
            match z {
                Zone::Fast => self.st.fast.write(off, src)?,
                Zone::State => self.head.as_mut().unwrap().write(off, src)?,
                Zone::Kv => self.chat.write(off, src)?,
            }
            at += n;
        }
        Ok(at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ram_dedup_by_key_and_lru() {
        let mut c = Cache::with_disk(500, 1, None);
        let d1 = Arc::new(vec![1u8; 100]);
        let kv1 = Arc::new(vec![2u8; 200]);
        let toks1 = vec![1, 2, 3];
        let k1 = prefix_hash(1, &toks1);
        let s1 = Snap { pos: 3, m: 0, key: k1, data: Arc::clone(&d1) };
        c.upsert_ram(Saved { key: k1, cache_tokens: toks1.clone(), tokens: toks1.clone(), coords: vec![[0; 3]; 3], snaps: vec![s1.clone()], kv: kv1.clone(), last_used: 1 });
        // Inserting the same key again does not double the record and refreshes LRU
        let t2 = c.next_tick() + 5;
        c.upsert_ram(Saved { key: k1, cache_tokens: toks1.clone(), tokens: toks1, coords: vec![[0; 3]; 3], snaps: vec![s1.clone()], kv: kv1, last_used: t2 });
        assert_eq!(c.saved.len(), 1);
        // The second record with the old tick is evicted first when the limit of 500 is exceeded
        let toks2 = vec![4, 5, 6];
        let k2 = prefix_hash(1, &toks2);
        c.upsert_ram(Saved { key: k2, cache_tokens: toks2.clone(), tokens: toks2, coords: vec![[0; 3]; 3], snaps: vec![s1.clone()], kv: Arc::new(vec![3u8; 200]), last_used: 2 });
        let toks3 = vec![7, 8, 9];
        let k3 = prefix_hash(1, &toks3);
        c.upsert_ram(Saved { key: k3, cache_tokens: toks3.clone(), tokens: toks3, coords: vec![[0; 3]; 3], snaps: vec![s1], kv: Arc::new(vec![4u8; 200]), last_used: 10 });
        assert!(c.saved.iter().any(|d| d.key == k1), "the active record k1 must survive the LRU eviction of k2");
        assert!(!c.saved.iter().any(|d| d.key == k2), "the oldest record k2 must be removed");
    }
}
