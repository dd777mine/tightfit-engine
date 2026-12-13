//! Placement of GPU memory in the dual-channel zone (physical addresses from 24.75 GiB).
//! The "plug" trick: grab the free memory, release the fast pages, hold the slow ones,
//! hipMalloc takes what is left. Then release the slow ones too.
//! With numa=fake=8 the plug is not needed and harmful: the kernel walks node 7. There, during hipMalloc, the container is allowed only nodes 5-7 (only_nodes).
use crate::{Buf, Res};
use std::ffi::{c_int, c_long, c_void};
use std::fs::File;

const HP: usize = 2 << 20;
const PAGE: usize = 4096;
/// Physical address where the dual-channel zone begins with 8 + 32 GB of RAM (24.75 GiB)
const EDGE: u64 = 99 << 28;
/// The same boundary for another memory configuration, set by the user in GiB
fn edge_setting() -> Option<u64> {
    let gib: f64 = crate::config::var("TIGHTFIT_FAST_FROM_GB").ok()?.parse().ok()?;
    (gib >= 0.0).then_some((gib * (1u64 << 30) as f64) as u64)
}
/// How much memory is always left to the other programs on the machine
const RESERVE_KB: u64 = 5 << 19; // 2.5 GiB
const MAX_PLUG: usize = 38 << 30;
const DEFAULT_CAP: usize = 10_700_000_000;

extern "C" {
    fn mmap(a: *mut c_void, n: usize, prot: c_int, flags: c_int, fd: c_int, off: c_long) -> *mut c_void;
    fn munmap(a: *mut c_void, n: usize) -> c_int;
    fn madvise(a: *mut c_void, n: usize, advice: c_int) -> c_int;
    fn syscall(n: c_long, ...) -> c_long;
}
const SYS_MBIND: c_long = 237; // x86-64
const RW: c_int = 3;
const MAP_FLAGS: c_int = 0x02 | 0x20 | 0x4000; // PRIVATE | ANONYMOUS | NORESERVE
const DONTNEED: c_int = 4;
const HUGEPAGE: c_int = 14;

pub struct Placement {
    pub fast_gb: f64,
    pub slow_gb: f64,
}

fn has_numa_fast_nodes() -> bool {
    // Nodes 5-7 are the fast zone only for the built-in boundary
    edge_setting().is_none() && std::path::Path::new("/sys/devices/system/node/node7/meminfo").exists() && !std::path::Path::new("/sys/devices/system/node/node8").exists()
}

/// Total free memory in the fast NUMA nodes 5..7, bytes
fn numa_fast_free_bytes() -> Option<usize> {
    if !has_numa_fast_nodes() {
        return None;
    }
    let mut kb = 0u64;
    for n in 5..=7 {
        let s = std::fs::read_to_string(format!("/sys/devices/system/node/node{n}/meminfo")).ok()?;
        let free_kb: u64 = s.lines().find_map(|l| {
            let rest = l.split_once("MemFree:")?.1;
            rest.trim().strip_suffix(" kB")?.trim().parse().ok()
        })?;
        kb += free_kb;
    }
    Some((kb as usize) * 1024)
}

/// How many bytes to ask for in the fast zone (honours TIGHTFIT_FAST_CAP and the free nodes 5..7)
pub fn fast_budget_bytes() -> usize {
    if let Ok(v) = crate::config::var("TIGHTFIT_FAST_CAP") {
        if let Ok(b) = v.parse::<usize>() {
            return b;
        }
    }
    if let Some(free) = numa_fast_free_bytes() {
        // Keep a small margin (512 MiB) for page tables and the driver
        return free.saturating_sub(512 << 20).max(DEFAULT_CAP);
    }
    DEFAULT_CAP
}

fn avail_kb() -> Res<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").map_err(|e| e.to_string())?;
    s.lines().find_map(|l| l.strip_prefix("MemAvailable:")?.trim().strip_suffix(" kB")?.parse().ok()).ok_or_else(|| "[tightfit-engine] no MemAvailable".into())
}

#[cfg(unix)]
fn entries(pm: &File, p: usize, out: &mut [u64]) -> Res<()> {
    use std::os::unix::fs::FileExt;
    let mut raw = vec![0u8; out.len() * 8];
    pm.read_exact_at(&mut raw, (p / PAGE * 8) as u64).map_err(|e| format!("[tightfit-engine] pagemap: {e}"))?;
    for (o, c) in out.iter_mut().zip(raw.chunks_exact(8)) {
        *o = u64::from_le_bytes(c.try_into().unwrap());
    }
    Ok(())
}
#[cfg(not(unix))]
fn entries(_: &File, _: usize, _: &mut [u64]) -> Res<()> {
    Err("[tightfit-engine] Linux only".into())
}

struct Plug(*mut c_void, usize);
impl Drop for Plug {
    fn drop(&mut self) {
        // SAFETY: address and length are exactly what mmap returned
        unsafe { munmap(self.0, self.1) };
        let _ = std::fs::write("/proc/self/oom_score_adj", "0");
    }
}

/// Anonymous memory in huge pages; all pages are already allocated and zeroed
pub struct Map {
    raw: *mut c_void,
    total: usize,
    at: usize,
    len: usize,
}
impl Map {
    pub fn huge(len: usize) -> Res<Self> {
        let len = len.next_multiple_of(HP);
        let total = len + HP;
        // SAFETY: a plain anonymous mapping, the result is checked
        let raw = unsafe { mmap(std::ptr::null_mut(), total, RW, MAP_FLAGS, -1, 0) };
        if raw as isize == -1 {
            return Err(format!("[tightfit-engine] mmap of {len} B failed"));
        }
        let at = (raw as usize).next_multiple_of(HP);
        // SAFETY: the range is inside the mapping
        unsafe {
            madvise(at as *mut c_void, len, HUGEPAGE);
            // An own memory policy (MPOL_LOCAL) takes the range out of NUMA autobalancing: that unmaps pages and the driver stops the GPU queues every time
            if syscall(SYS_MBIND, at, len, 4usize, 0usize, 0usize, 0usize) != 0 {
                println!("[tightfit-engine] mbind failed: {}", std::io::Error::last_os_error());
            }
            std::ptr::write_bytes(at as *mut u8, 0, len);
        }
        Ok(Self { raw, total, at, len })
    }
    pub fn ptr(&self) -> *mut c_void {
        self.at as *mut c_void
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}
impl Drop for Map {
    fn drop(&mut self) {
        // SAFETY: address and length are exactly what mmap returned
        unsafe { munmap(self.raw, self.total) };
    }
}

/// Allocates memory in the slow zone (or a plain hipMalloc if there is no isolation)
pub fn alloc_slow(need: usize) -> Res<Buf> {
    Buf::new(need)
}

/// Allow the container only these memory nodes. vega_run.sh does it on the host: request in TIGHTFIT_MEMS.req, reply in TIGHTFIT_MEMS.ack.
/// The driver obeys only cpuset: it bypasses set_mempolicy and the plug
fn only_nodes(nodes: &str) -> bool {
    let Some(f) = crate::config::var("TIGHTFIT_MEMS").ok().filter(|f| !f.is_empty()) else { return false };
    let ack = format!("{f}.ack");
    let _ = std::fs::remove_file(&ack);
    if std::fs::write(format!("{f}.tmp"), nodes).and_then(|_| std::fs::rename(format!("{f}.tmp"), format!("{f}.req"))).is_err() {
        return false;
    }
    for _ in 0..200 {
        if let Ok(s) = std::fs::read_to_string(&ack) {
            return s.trim() == nodes;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    eprintln!("[tightfit-engine] the host did not answer the request for nodes {nodes}");
    false
}

/// Allocates `need` bytes so that as many pages as possible land in the dual-channel zone
pub fn alloc_fast(need: usize) -> Res<(Buf, Placement)> {
    if numa_fast_free_bytes().is_some_and(|f| f > need + (128 << 20)) && only_nodes("5-7") {
        let was = free_nodes();
        let buf = Buf::new(need);
        // From here on everything else (experts, KV and CPU memory) lives in the slow nodes
        let back = only_nodes("0-4");
        let now = free_nodes();
        let got = (5..8).map(|i| was[i].saturating_sub(now[i])).sum::<u64>() as f64 * 1048576.0 / 1e9;
        println!("[tightfit-engine] nodes 5-7: {got:.2} of {:.2} GB of the buffer placed; free per node, MB: {now:?}", need as f64 / 1e9);
        if !back {
            return Err("[tightfit-engine] the container stayed in nodes 5-7".into());
        }
        return Ok((buf?, Placement { fast_gb: got, slow_gb: 0.0 }));
    }
    // If memory runs out, the OOM killer must pick us, not the neighbours on the machine
    let _ = std::fs::write("/proc/self/oom_score_adj", "1000");
    let total = MAX_PLUG + HP;
    // SAFETY: a plain anonymous mapping, the result is checked
    let raw = unsafe { mmap(std::ptr::null_mut(), total, RW, MAP_FLAGS, -1, 0) };
    if raw as isize == -1 {
        return Err("[tightfit-engine] mmap of the plug failed".into());
    }
    let plug = Plug(raw, total);
    let base = (raw as usize).div_ceil(HP) * HP;
    unsafe { madvise(base as *mut c_void, MAX_PLUG, HUGEPAGE) };
    let pm = File::open("/proc/self/pagemap").map_err(|e| format!("[tightfit-engine] pagemap: {e}"))?;
    // 1.5 GB margin: the more slow pages the plug holds, the fewer go to hipMalloc
    let want = need + (3 << 29);
    let (mut fast, mut slow) = (0usize, 0usize);
    let mut free: Vec<(usize, usize)> = Vec::new();
    let mut e = [0u64; HP / PAGE];
    let edge = edge_setting().unwrap_or(EDGE);
    for i in 0..MAX_PLUG / HP {
        if fast >= want || (i % 16 == 0 && avail_kb()? < RESERVE_KB) {
            break;
        }
        let p = base + i * HP;
        // SAFETY: the address is inside our mapping
        unsafe { std::ptr::write_bytes(p as *mut u8, 1, HP) };
        entries(&pm, p, &mut e)?;
        for (k, &v) in e.iter().enumerate() {
            let pa = (v & ((1 << 55) - 1)) * PAGE as u64;
            if v >> 63 != 0 && pa == 0 {
                return Err("[tightfit-engine] physical addresses are hidden: CAP_SYS_ADMIN is needed".into());
            }
            if pa >= edge {
                fast += PAGE;
                match free.last_mut() {
                    Some(l) if l.0 + l.1 == p + k * PAGE => l.1 += PAGE,
                    _ => free.push((p + k * PAGE, PAGE)),
                }
            } else {
                slow += PAGE;
            }
        }
    }
    for (p, n) in free {
        unsafe { madvise(p as *mut c_void, n, DONTNEED) };
    }
    if crate::config::var("TIGHTFIT_ZONE").is_ok() {
        println!("[tightfit-engine] plug: fast {:.2} GB, slow {:.2} GB; free per node, MB: {:?}", fast as f64 / 1e9, slow as f64 / 1e9, free_nodes());
    }
    let buf = Buf::new(need);
    drop(plug);
    let buf = buf?;
    if crate::config::var("TIGHTFIT_ZONE").is_ok() {
        println!("[tightfit-engine] free per node afterwards, MB: {:?}", free_nodes());
    }
    Ok((buf, Placement { fast_gb: fast as f64 / 1e9, slow_gb: slow as f64 / 1e9 }))
}

fn free_nodes() -> Vec<u64> {
    (0..8)
        .map_while(|n| std::fs::read_to_string(format!("/sys/devices/system/node/node{n}/meminfo")).ok())
        .map(|s| s.lines().find_map(|l| l.split_once("MemFree:")?.1.trim().strip_suffix(" kB")?.trim().parse::<u64>().ok()).unwrap_or(0) / 1024)
        .collect()
}
