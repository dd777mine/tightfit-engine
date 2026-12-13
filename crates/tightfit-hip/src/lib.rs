//! Wrapper over the C ABI of kernels/hip. All GPU work goes through it.
pub mod config;
pub mod ffi;
pub mod weights;
pub mod zone;

use std::ffi::{c_char, c_int, c_void, CStr};

extern "C" {
    fn tf_error() -> *const c_char;
    fn tf_name(s: *mut c_char, n: c_int) -> c_int;
    fn tf_alloc(p: *mut *mut c_void, n: usize) -> c_int;
    fn tf_lock(p: *mut c_void, n: usize, dev: *mut *mut c_void) -> c_int;
    fn tf_unlock(p: *mut c_void) -> c_int;
    fn tf_alloc_host(p: *mut *mut c_void, n: usize) -> c_int;
    fn tf_host_dev(p: *mut c_void, dev: *mut *mut c_void) -> c_int;
    fn tf_free(p: *mut c_void) -> c_int;
    fn tf_free_host(p: *mut c_void) -> c_int;
    fn tf_va_reserve(p: *mut *mut c_void, n: usize) -> c_int;
    fn tf_va_free(p: *mut c_void, n: usize) -> c_int;
    fn tf_chunk_new(h: *mut *mut c_void, n: usize) -> c_int;
    fn tf_chunk_free(h: *mut c_void) -> c_int;
    fn tf_va_map(at: *mut c_void, h: *mut c_void, n: usize) -> c_int;
    fn tf_va_unmap(at: *mut c_void, n: usize) -> c_int;
    fn tf_copy(d: *mut c_void, s: *const c_void, n: usize) -> c_int;
    fn tf_decode(ty: c_int, src: *const c_void, dst: *mut c_void, weights: usize) -> c_int;
    fn tf_mul(ty: c_int, width: c_int, m: *const c_void, x: *const c_void, y: *mut c_void, n_in: u32, rows: u32, reps: c_int, ms: *mut f32) -> c_int;
    fn tf_read_gbs(p: *const c_void, n: usize, gbs: *mut f64) -> c_int;
}

pub type Res<T> = Result<T, String>;

pub fn ck(code: c_int) -> Res<()> {
    if code == 0 {
        return Ok(());
    }
    // SAFETY: tf_error returns a NUL-terminated string that lives in the thread
    Err(format!("[tightfit-engine] HIP: {}", unsafe { CStr::from_ptr(tf_error()) }.to_string_lossy()))
}

pub fn device_name() -> Res<String> {
    let mut b = [0 as c_char; 128];
    // SAFETY: the buffer length is passed
    ck(unsafe { tf_name(b.as_mut_ptr(), b.len() as c_int) })?;
    Ok(unsafe { CStr::from_ptr(b.as_ptr()) }.to_string_lossy().into_owned())
}

/// Per-kernel profile: enable it, then collect "ms, launches, name" lines sorted by time
pub fn profile(on: bool) -> Res<()> {
    ck(unsafe { ffi::tf_prof(on as c_int) })
}
pub fn profile_report() -> Vec<(f64, usize, String)> {
    // SAFETY: the string lives until the next call, copy it right away
    let s = unsafe { CStr::from_ptr(ffi::tf_prof_report()) }.to_string_lossy().into_owned();
    let mut v: Vec<_> = s
        .lines()
        .filter_map(|l| {
            let (ms, rest) = l.trim().split_once(' ')?;
            let (n, name) = rest.trim().split_once(' ')?;
            Some((ms.parse().ok()?, n.parse().ok()?, name.to_string()))
        })
        .collect();
    v.sort_by(|a: &(f64, usize, String), b| b.0.total_cmp(&a.0));
    v
}

/// [tightfit-engine] Chat memory is copied only by a kernel through a pinned buffer: `hipMemcpy` on virtual addresses
/// leaves pages read-only, and the next kernel write crashes the GPU
const STAGE: usize = 4 << 20;
// Buffer in GPU memory: a plain hipMemcpy copies to and from it reliably
thread_local!(static STAGING: std::cell::RefCell<Option<Buf>> = const { std::cell::RefCell::new(None) });
fn with_stage(f: impl FnOnce(&Buf) -> Res<()>) -> Res<()> {
    STAGING.with(|s| {
        let mut s = s.borrow_mut();
        if s.is_none() {
            *s = Some(Buf::new(STAGE)?);
        }
        f(s.as_ref().unwrap())
    })
}
/// `src` -> buffer, then `run(offset, buffer address, words)` moves it into place with a kernel
fn staged(src: &[u8], run: impl Fn(usize, *mut c_void, c_int) -> Res<()>) -> Res<()> {
    with_stage(|b| {
        for (i, part) in src.chunks(STAGE).enumerate() {
            assert!(part.len() % 4 == 0);
            b.write(0, part)?;
            run(i * STAGE, b.at(0, part.len()), (part.len() / 4) as c_int)?;
        }
        Ok(())
    })
}
fn unstaged(from: *mut c_void, dst: &mut [u8]) -> Res<()> {
    with_stage(|b| {
        for (i, part) in dst.chunks_mut(STAGE).enumerate() {
            assert!(part.len() % 4 == 0);
            // SAFETY: the piece is inside a range checked in `pieces`
            let p = unsafe { from.cast::<u8>().add(i * STAGE).cast() };
            ck(unsafe { ffi::tf_flush() })?;
            ck(unsafe { ffi::tf_copy_dev(p, b.at(0, part.len()), (part.len() / 4) as c_int) })?;
            ck(unsafe { ffi::tf_sync() })?;
            b.read(0, part)?;
        }
        Ok(())
    })
}

/// Chunk of the shared KV pool
pub const CHUNK: usize = 512 << 10;
/// Free pool chunks and how many bytes were created in total
static POOL: std::sync::Mutex<(Vec<usize>, usize)> = std::sync::Mutex::new((Vec::new(), 0));

/// Limit of the chunk pool, bytes (TIGHTFIT_KV_GB)
fn pool_cap() -> usize {
    (config::num("TIGHTFIT_KV_GB", 8.0f64) * 1e9) as usize
}

/// How many bytes of the pool are attached to chats
pub fn pool_used() -> usize {
    let p = POOL.lock().unwrap();
    p.1 - p.0.len() * CHUNK
}

/// Memory of one chat: `len` bytes of contiguous addresses, only the attached part is physically used.
/// The beginning `head` (states) is attached at once as one object, the rest (KV) in chunks as it is written
pub struct Region {
    base: *mut c_void,
    len: usize,
    head: (usize, usize),
    map: Vec<Option<usize>>,
}

impl Region {
    /// `head` = 0: the chat states do not live here (slot 0 is in the fast zone), but their addresses are still skipped
    pub fn new(len: usize, skip: usize, head: bool) -> Res<Self> {
        let (skip, len) = (skip.next_multiple_of(CHUNK), len.next_multiple_of(CHUNK));
        let mut base = std::ptr::null_mut();
        ck(unsafe { tf_va_reserve(&mut base, len) })?;
        let mut r = Self { base, len, head: (0, skip), map: vec![None; (len - skip) / CHUNK] };
        if head && skip > 0 {
            let mut h = std::ptr::null_mut();
            ck(unsafe { tf_chunk_new(&mut h, skip) })?;
            ck(unsafe { tf_va_map(base, h, skip) })?;
            r.head.0 = h as usize;
            r.zero(0, skip)?;
        }
        Ok(r)
    }
    pub fn at(&self, off: usize, n: usize) -> *mut c_void {
        assert!(off.checked_add(n).is_some_and(|e| e <= self.len), "[tightfit-engine] out of chat memory: {off}+{n} > {}", self.len);
        // SAFETY: the bound is checked on the line above
        unsafe { self.base.cast::<u8>().add(off).cast() }
    }
    /// Attach chunks under `off..off+n` (new ones are zeroed)
    pub fn ensure(&mut self, off: usize, n: usize) -> Res<()> {
        if n == 0 || off + n <= self.head.1 {
            return Ok(());
        }
        assert!(off >= self.head.1 && off + n <= self.len, "[tightfit-engine] KV out of range: {off}+{n}");
        for i in (off - self.head.1) / CHUNK..(off + n - self.head.1).div_ceil(CHUNK) {
            if self.map[i].is_some() {
                continue;
            }
            let h = {
                let mut p = POOL.lock().unwrap();
                match p.0.pop() {
                    Some(h) => h,
                    None => {
                        if p.1 + CHUNK > pool_cap() {
                            return Err(format!("[tightfit-engine] out of KV memory: {:.2} GB used (TIGHTFIT_KV_GB)", p.1 as f64 / 1e9));
                        }
                        let mut h = std::ptr::null_mut();
                        ck(unsafe { tf_chunk_new(&mut h, CHUNK) })?;
                        p.1 += CHUNK;
                        h as usize
                    }
                }
            };
            let at = self.at(self.head.1 + i * CHUNK, CHUNK);
            ck(unsafe { tf_va_map(at, h as *mut c_void, CHUNK) })?;
            self.map[i] = Some(h);
            self.zero(self.head.1 + i * CHUNK, CHUNK)?;
        }
        Ok(())
    }
    /// Zero an attached range (with a kernel, see STAGE)
    pub fn zero(&self, off: usize, n: usize) -> Res<()> {
        let zeros = vec![0u8; n.min(CHUNK)];
        let mut done = 0;
        while done < n {
            let k = (n - done).min(zeros.len());
            self.pieces(off + done, k, |p, at, len| {
                staged(&zeros[at..at + len], |i, dev, words| unsafe {
                    ck(ffi::tf_flush())?;
                    ck(ffi::tf_copy_dev(dev, p.cast::<u8>().add(i).cast(), words))?;
                    ck(ffi::tf_sync())
                })
            })?;
            done += k;
        }
        Ok(())
    }
    /// Return all KV chunks to the pool
    pub fn clear(&mut self) -> Res<()> {
        for i in 0..self.map.len() {
            if let Some(h) = self.map[i] {
                ck(unsafe { tf_va_unmap(self.at(self.head.1 + i * CHUNK, CHUNK), CHUNK) })?;
                self.map[i] = None;
                POOL.lock().unwrap().0.push(h);
            }
        }
        Ok(())
    }
    /// HIP does not copy across the boundary of two mappings, so go piece by piece
    fn pieces(&self, off: usize, n: usize, mut f: impl FnMut(*mut c_void, usize, usize) -> Res<()>) -> Res<()> {
        let mut done = 0;
        while done < n {
            let a = off + done;
            let end = if a < self.head.1 { self.head.1 } else { self.head.1 + ((a - self.head.1) / CHUNK + 1) * CHUNK };
            let k = (n - done).min(end - a);
            f(self.at(a, k), done, k)?;
            done += k;
        }
        Ok(())
    }
    pub fn size(&self) -> usize {
        self.len
    }
    /// Move to a range of `len` bytes: the same chunks are attached at addresses `at(old offset)`, no data is copied (only for memory without `head`)
    pub fn moved(&mut self, len: usize, at: impl Fn(usize) -> usize) -> Res<()> {
        assert!(self.head.1 == 0);
        let mut new = Self::new(len, 0, false)?;
        for (i, h) in self.map.iter().enumerate() {
            if let Some(h) = *h {
                let off = at(i * CHUNK);
                ck(unsafe { tf_va_map(new.at(off, CHUNK), h as *mut c_void, CHUNK) })?;
                new.map[off / CHUNK] = Some(h);
            }
        }
        // Old mappings are removed, the chunks stay with the new range
        for i in 0..self.map.len() {
            if self.map[i].take().is_some() {
                ck(unsafe { tf_va_unmap(self.at(i * CHUNK, CHUNK), CHUNK) })?;
            }
        }
        std::mem::swap(self, &mut new);
        Ok(())
    }
    pub fn write(&mut self, off: usize, src: &[u8]) -> Res<()> {
        self.ensure(off, src.len())?;
        self.pieces(off, src.len(), |p, at, k| {
            staged(&src[at..at + k], |i, dev, words| unsafe {
                let p = p.cast::<u8>().add(i).cast();
                ck(ffi::tf_flush())?;
                ck(ffi::tf_copy_dev(dev, p, words))?;
                ck(ffi::tf_sync())
            })
        })
    }
    pub fn read(&self, off: usize, dst: &mut [u8]) -> Res<()> {
        let n = dst.len();
        self.pieces(off, n, |p, at, k| unstaged(p, &mut dst[at..at + k]))
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        let _ = self.clear();
        // SAFETY: everything is unmapped before the addresses are freed
        unsafe {
            if self.head.0 != 0 {
                tf_va_unmap(self.base, self.head.1);
                tf_chunk_free(self.head.0 as *mut c_void);
            }
            tf_va_free(self.base, self.len);
        }
    }
}

/// GPU memory (hipMalloc)
pub struct Buf {
    ptr: *mut c_void,
    len: usize,
}

impl Buf {
    pub fn new(len: usize) -> Res<Self> {
        let mut ptr = std::ptr::null_mut();
        ck(unsafe { tf_alloc(&mut ptr, len) })?;
        Ok(Self { ptr, len })
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Address on the GPU; bounds are checked
    pub fn at(&self, off: usize, n: usize) -> *mut c_void {
        assert!(off.checked_add(n).is_some_and(|e| e <= self.len), "[tightfit-engine] out of buffer: {off}+{n} > {}", self.len);
        // SAFETY: the bound is checked on the line above
        unsafe { self.ptr.cast::<u8>().add(off).cast() }
    }
    pub fn write(&self, off: usize, src: &[u8]) -> Res<()> {
        ck(unsafe { tf_copy(self.at(off, src.len()), src.as_ptr().cast(), src.len()) })
    }
    pub fn read(&self, off: usize, dst: &mut [u8]) -> Res<()> {
        ck(unsafe { tf_copy(dst.as_mut_ptr().cast(), self.at(off, dst.len()), dst.len()) })
    }
    pub fn read_gbs(&self, off: usize, n: usize) -> Res<f64> {
        let mut v = 0.0;
        ck(unsafe { tf_read_gbs(self.at(off, n), n, &mut v) })?;
        Ok(v)
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        // SAFETY: the pointer comes from tf_alloc and lives nowhere else
        unsafe { tf_free(self.ptr) };
    }
}

/// Ordinary process memory in huge pages, opened to the GPU: does not spend the driver's GPU memory limit
pub struct Locked {
    map: zone::Map,
    dev: *mut c_void,
}
impl Locked {
    pub fn new(len: usize) -> Res<Self> {
        let map = zone::Map::huge(len)?;
        let mut dev = std::ptr::null_mut();
        ck(unsafe { tf_lock(map.ptr(), map.len(), &mut dev) })?;
        Ok(Self { map, dev })
    }
    pub fn at(&self, off: usize) -> *mut c_void {
        assert!(off < self.map.len());
        // SAFETY: the bound is checked on the line above
        unsafe { self.dev.cast::<u8>().add(off).cast() }
    }
    /// The GPU does not read memory at this time: called only during loading
    pub fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the only owner, pages are zeroed in Map::huge
        unsafe { std::slice::from_raw_parts_mut(self.map.ptr().cast(), self.map.len()) }
    }
}
impl Drop for Locked {
    fn drop(&mut self) {
        unsafe { tf_unlock(self.map.ptr()) };
    }
}

/// Pinned coherent host memory, directly accessible to the GPU
pub struct Pinned {
    ptr: *mut c_void,
    dev: *mut c_void,
    len: usize,
}

impl Pinned {
    pub fn new(len: usize) -> Res<Self> {
        let mut ptr = std::ptr::null_mut();
        ck(unsafe { tf_alloc_host(&mut ptr, len) })?;
        let mut dev = std::ptr::null_mut();
        ck(unsafe { tf_host_dev(ptr, &mut dev) })?;
        // SAFETY: the memory was just allocated, same size
        unsafe { std::ptr::write_bytes(ptr.cast::<u8>(), 0, len) };
        Ok(Self { ptr, dev, len })
    }
    pub fn dev(&self, off: usize, n: usize) -> *mut c_void {
        assert!(off.checked_add(n).is_some_and(|e| e <= self.len), "[tightfit-engine] out of Pinned: {off}+{n} > {}", self.len);
        // SAFETY: the bound is checked on the line above
        unsafe { self.dev.cast::<u8>().add(off).cast() }
    }
    pub fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: the only owner, the memory is zero-initialized in new
        unsafe { std::slice::from_raw_parts_mut(self.ptr.cast(), self.len) }
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        unsafe { tf_free_host(self.ptr) };
    }
}

/// Unpack `weights` weights of a quantized type on the GPU to f32
pub fn decode(ty: tightfit_gguf::GgmlType, src: &Buf, src_off: usize, dst: &Buf, weights: usize) -> Res<()> {
    let bytes = ty.size_of(weights).expect("[tightfit-engine] not a whole number of blocks");
    ck(unsafe { tf_decode(ty as c_int, src.at(src_off, bytes), dst.at(0, weights * 4), weights) })
}

/// Multiplication input: [n_in][width], followed by sums over 32 elements [n_in / 32][width]
pub fn with_sums(x: &[f32], width: usize) -> Vec<f32> {
    let mut v = x.to_vec();
    for g in x.chunks_exact(32 * width) {
        v.extend((0..width).map(|w| g.iter().skip(w).step_by(width).sum::<f32>()));
    }
    v
}

/// Matrix [rows][n_in] in the wave layout inside a buffer
pub struct Mat<'a> {
    pub ty: tightfit_gguf::GgmlType,
    pub buf: &'a Buf,
    pub off: usize,
    pub n_in: usize,
    pub rows: usize,
}

/// y[r][w] = <m[r], x[..][w]>; x is prepared by `with_sums`. Returns milliseconds for `reps` launches.
pub fn mul(m: &Mat, width: usize, x: &Buf, y: &Buf, reps: usize) -> Res<f32> {
    let bytes = m.ty.size_of(m.n_in).expect("[tightfit-engine] row is not a multiple of the block") * m.rows;
    let mut ms = 0f32;
    // SAFETY: the sizes of all three buffers are checked in at()
    ck(unsafe {
        tf_mul(m.ty as c_int, width as c_int, m.buf.at(m.off, bytes), x.at(0, (m.n_in + m.n_in / 32) * width * 4), y.at(0, m.rows * width * 4), m.n_in as u32, m.rows as u32, reps as c_int, &mut ms)
    })?;
    Ok(ms)
}
