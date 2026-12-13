//! Qwen4 n-grams (ple): row numbers by the hash of the last 2 and 3 tokens, the rows are read from disk by a persistent thread pool.
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Condvar, Mutex,
};
use std::thread::JoinHandle;
use tightfit_gguf::{
    decode::decode,
    gguf::{Tensor, Value},
    Gguf,
};
use tightfit_hip::Res;

pub const HEADS: usize = 16;
const DIM: usize = 128;
const THREADS: usize = 16;

struct Inner {
    g: Gguf,
    tab: Tensor,
    rb: usize,
    mult: [u64; 3],
    off: Vec<u64>,
    size: Vec<u64>,
    eos: i32,
}

struct WorkState {
    gen_id: u64,
    active: bool,
    stop: bool,
    rows: Vec<[u64; HEADS]>,
    total: usize,
    out_ptr: usize,
    err: Option<String>,
}

struct Shared {
    inner: Inner,
    next: AtomicUsize,
    done: AtomicUsize,
    lock: Mutex<WorkState>,
    wake_workers: Condvar,
    wake_caller: Condvar,
}

/// Asynchronous n-gram fetch on a persistent pool of 16 threads
pub struct NgJob {
    shared: Arc<Shared>,
    out: Vec<f32>,
    waited: bool,
}

impl NgJob {
    fn wait_inner(&mut self) -> Res<()> {
        if self.waited {
            return Ok(());
        }
        let mut st = self.shared.lock.lock().unwrap();
        while st.active {
            st = self.shared.wake_caller.wait(st).unwrap();
        }
        self.waited = true;
        if let Some(e) = st.err.take() {
            return Err(e);
        }
        Ok(())
    }
    pub fn wait(mut self) -> Res<Vec<f32>> {
        self.wait_inner()?;
        Ok(std::mem::take(&mut self.out))
    }
}

impl Drop for NgJob {
    fn drop(&mut self) {
        let _ = self.wait_inner();
    }
}

pub struct Ngram {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl Drop for Ngram {
    fn drop(&mut self) {
        {
            let mut st = self.shared.lock.lock().unwrap();
            while st.active {
                st = self.shared.wake_caller.wait(st).unwrap();
            }
            st.stop = true;
            self.shared.wake_workers.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

impl Ngram {
    /// `main` is the first GGUF file with the hash constants, `table` the file with the table
    pub fn open(main: &Gguf, table: &str) -> Res<Self> {
        let g = Gguf::open(table).map_err(|e| format!("[tightfit-engine] {table}: {e}"))?;
        let arr = |k: &str| -> Res<Vec<u64>> {
            match main.meta.get(&format!("qwen4exp.ple.{k}")) {
                Some(Value::Arr(v)) => v.iter().map(|x| x.as_u64().ok_or(format!("[tightfit-engine] ple.{k}: not a number"))).collect(),
                _ => Err(format!("[tightfit-engine] no qwen4exp.ple.{k}")),
            }
        };
        let eos = main.meta.get("qwen4exp.ple.eos_token_id").and_then(Value::as_u64).ok_or("[tightfit-engine] no ple.eos_token_id")? as i32;
        let tab = g.tensor("per_layer_token_embd.weight").ok_or("[tightfit-engine] no n-gram table")?.clone();
        assert_eq!(tab.dims[0], DIM);
        let rb = tab.ty.size_of(DIM).unwrap();
        g.random_access();
        let inner = Inner { mult: arr("layer_multipliers")?[..3].try_into().unwrap(), off: arr("head_offsets")?, size: arr("head_vocab_sizes")?, eos, g, tab, rb };
        let shared = Arc::new(Shared {
            inner,
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            lock: Mutex::new(WorkState { gen_id: 0, active: false, stop: false, rows: Vec::new(), total: 0, out_ptr: 0, err: None }),
            wake_workers: Condvar::new(),
            wake_caller: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(THREADS);
        for _ in 0..THREADS {
            let sh = Arc::clone(&shared);
            workers.push(std::thread::spawn(move || {
                let mut my_gen = 0u64;
                let mut raw = vec![0u8; sh.inner.rb];
                loop {
                    let (rows_ptr, total, out_ptr) = {
                        let mut st = sh.lock.lock().unwrap();
                        while !st.stop && (st.gen_id == my_gen || !st.active) {
                            st = sh.wake_workers.wait(st).unwrap();
                        }
                        if st.stop {
                            return;
                        }
                        my_gen = st.gen_id;
                        (st.rows.as_ptr() as usize, st.total, st.out_ptr)
                    };
                    loop {
                        let idx = sh.next.fetch_add(1, Ordering::Relaxed);
                        if idx >= total {
                            break;
                        }
                        // SAFETY: rows_ptr and out_ptr are alive while active == true; each idx writes its own slice of length DIM
                        let r = unsafe { (*(rows_ptr as *const [u64; HEADS]).add(idx / HEADS))[idx % HEADS] };
                        let dst = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(idx * DIM), DIM) };
                        if let Err(e) = sh.inner.g.read(&sh.inner.tab, r as usize * sh.inner.rb, &mut raw) {
                            let mut st = sh.lock.lock().unwrap();
                            if st.err.is_none() {
                                st.err = Some(format!("[tightfit-engine] n-grams: {e}"));
                            }
                        } else {
                            decode(sh.inner.tab.ty, &raw, dst);
                        }
                        if sh.done.fetch_add(1, Ordering::AcqRel) + 1 == total {
                            let mut st = sh.lock.lock().unwrap();
                            st.active = false;
                            sh.wake_caller.notify_all();
                        }
                    }
                }
            }));
        }
        Ok(Self { shared, workers })
    }
    /// Table rows for the triple `[token, -1, -2]`: the window does not cross EOS
    pub fn rows_for(&self, tok: i32, prev1: Option<i32>, prev2: Option<i32>) -> [u64; HEADS] {
        let eos = self.shared.inner.eos;
        let mut c = [tok as u64, eos as u64, eos as u64];
        if let Some(p1) = prev1.filter(|&x| x != eos) {
            c[1] = p1 as u64;
            if let Some(p2) = prev2.filter(|&x| x != eos) {
                c[2] = p2 as u64;
            }
        }
        let two = c[0].wrapping_mul(self.shared.inner.mult[0]) ^ c[1].wrapping_mul(self.shared.inner.mult[1]);
        let three = two ^ c[2].wrapping_mul(self.shared.inner.mult[2]);
        std::array::from_fn(|h| (if h < HEADS / 2 { two } else { three }) % self.shared.inner.size[h] + self.shared.inner.off[h])
    }
    /// Table rows for token `t[i]`: the window does not cross EOS
    fn rows(&self, t: &[i32], i: usize) -> [u64; HEADS] {
        let p1 = i.checked_sub(1).map(|j| t[j]);
        let p2 = i.checked_sub(2).map(|j| t[j]);
        self.rows_for(t[i], p1, p2)
    }
    /// Start reading rows for tokens t[from..] without waiting: the disk takes them all at once
    pub fn prefetch(&self, t: &[i32], from: usize) {
        let sh = &self.shared.inner;
        for r in (from..t.len()).flat_map(|i| self.rows(t, i)) {
            sh.g.prefetch(&sh.tab, r as usize * sh.rb, sh.rb);
        }
    }
    /// Start fetching inserts for a ready list of rows (e.g. tree branches)
    pub fn start_fetch_rows(&self, rows: Vec<[u64; HEADS]>) -> NgJob {
        let n = rows.len();
        if n == 0 {
            return NgJob { shared: Arc::clone(&self.shared), out: Vec::new(), waited: true };
        }
        if n <= 16 {
            let sh = &self.shared.inner;
            for r in rows.iter().flat_map(|x| x.iter().copied()) {
                sh.g.prefetch(&sh.tab, r as usize * sh.rb, sh.rb);
            }
        }
        let total = n * HEADS;
        let mut out = vec![0f32; total * DIM];
        let out_ptr = out.as_mut_ptr() as usize;
        let mut st = self.shared.lock.lock().unwrap();
        while st.active {
            st = self.shared.wake_caller.wait(st).unwrap();
        }
        self.shared.next.store(0, Ordering::Relaxed);
        self.shared.done.store(0, Ordering::Relaxed);
        st.rows = rows;
        st.total = total;
        st.out_ptr = out_ptr;
        st.err = None;
        st.gen_id += 1;
        st.active = true;
        self.shared.wake_workers.notify_all();
        drop(st);
        NgJob { shared: Arc::clone(&self.shared), out, waited: false }
    }
    /// Start fetching inserts for tokens t[from..] on the thread pool without waiting for completion
    pub fn start_fetch(&self, t: &[i32], from: usize) -> NgJob {
        let rows: Vec<[u64; HEADS]> = (from..t.len()).map(|i| self.rows(t, i)).collect();
        self.start_fetch_rows(rows)
    }
    /// Inserts for tokens t[from..]: [token][2048]
    pub fn fetch(&self, t: &[i32], from: usize) -> Res<Vec<f32>> {
        self.start_fetch(t, from).wait()
    }
}
