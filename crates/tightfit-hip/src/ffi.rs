//! Model kernels (kernels/hip). Pointers are GPU addresses from `Buf::at`.
use std::ffi::{c_int, c_void};
pub type P = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PrepJ {
    pub query: P,
    pub mq: P,
    pub down: P,
    pub gain: P,
    pub forget: P,
    pub nw: P,
    pub out: P,
}

#[repr(C)]
pub struct Prep {
    pub st: [P; 4],
    pub bank: [P; 2],
    pub cur: P,
    pub ctl: P,
    pub j: [PrepJ; 3],
    pub ns: c_int,
    pub nb: c_int,
    pub w: c_int,
    pub nj: c_int,
}

/// Layer input for a prompt batch, kernels/hip/pre_prep.cpp
#[repr(C)]
pub struct PPrep {
    pub st: [P; 4],
    pub bank: [P; 2],
    pub cur: P,
    pub scl: P,
    pub nrm: P,
    pub gx: P,
    pub fx: P,
    pub query: [P; 3],
    pub mq: [P; 3],
    pub nw: [P; 3],
    pub out: [P; 3],
    pub flat: P,
    pub ns: c_int,
    pub nb: c_int,
    /// Tokens including padding up to 16
    pub pad: c_int,
    pub nj: c_int,
}

/// Attention of a prompt batch, kernels/hip/pre_attn.cpp
#[repr(C)]
pub struct PAttn {
    pub k: P,
    pub ks: P,
    pub v: P,
    pub qh: P,
    pub rh: P,
    pub rb: P,
    pub sink: P,
    pub gate: P,
    pub bias: P,
    pub top: P,
    pub zs: P,
    pub sc: P,
    pub p: P,
    pub iz: P,
    pub part: P,
    pub out: P,
    pub pos: c_int,
    pub n: c_int,
    pub cap: c_int,
    pub window: c_int,
}

extern "C" {
    pub fn tf_pmul(ty: c_int, m: P, x: P, y: P, n_in: u32, rows: u32, n: c_int) -> c_int;
    pub fn tf_pdown(m: P, x: P, y: P, n: c_int) -> c_int;
    pub fn tf_pdense(out: c_int, m: P, rows: c_int, m2: P, rows2: c_int, x: P, y: P, y2: P, n_in: c_int, xs: c_int, n: c_int) -> c_int;
    pub fn tf_pprep(a: *const PPrep) -> c_int;
    pub fn tf_pfin(a: *const PPrep) -> c_int;
    pub fn tf_ppush(x: P, y: P, n: c_int) -> c_int;
    pub fn tf_pick(half: c_int, x: P, y: P, w: c_int) -> c_int;
    pub fn tf_proute(logits: P, bias: P, ids: P, wt: P, n: c_int) -> c_int;
    pub fn tf_ptiles(ids: P, tl: P, cnt: P, loc: P, n: c_int) -> c_int;
    pub fn tf_pgather(x: P, tl: P, cnt: P, o: P, max: c_int) -> c_int;
    pub fn tf_pexpert(ty: c_int, m: P, x: P, tl: P, cnt: P, y: P, n_in: c_int, max: c_int) -> c_int;
    pub fn tf_pact(y: P, tl: P, cnt: P, h: P, max: c_int) -> c_int;
    pub fn tf_pconv(x: P, loc: P, wt: P, cw: P, hist: P, tmp: P, res: P, out: P, n: c_int) -> c_int;
    pub fn tf_pkv(x: P, cw: P, dy: P, hist: P, store: P, scale: P, pos: c_int, cap: c_int, n: c_int, is_k: c_int) -> c_int;
    pub fn tf_phist(x: P, hist: P, n: c_int) -> c_int;
    pub fn tf_pquery(q: P, qc: P, r: P, rc: P, tau: P, qh: P, rh: P, n: c_int) -> c_int;
    pub fn tf_pattn(a: *const PAttn) -> c_int;
    pub fn tf_prof(on: c_int) -> c_int;
    pub fn tf_prof_report() -> *const std::ffi::c_char;
    pub fn tf_sync() -> c_int;
    /// Copy inside GPU memory, queued together with the kernels; n is in 4-byte words
    pub fn tf_copy_dev(s: P, d: P, n: c_int) -> c_int;
    /// 1: the following kernels are independent and run at once; 0: in order again
    pub fn tf_par(on: c_int) -> c_int;
    pub fn tf_flush() -> c_int;
    pub fn tf_zero(p: P, n: usize) -> c_int;
    pub fn tf_mul_run(ty: c_int, w: c_int, m: P, x: P, y: P, n_in: u32, rows: u32) -> c_int;
    pub fn tf_prep(a: *const Prep) -> c_int;
    pub fn tf_push(x: P, y: P, w: c_int) -> c_int;
    pub fn tf_dense(m: P, rows: c_int, m2: P, rows2: c_int, x: P, y: P, y2: P, n_in: c_int, w: c_int) -> c_int;
    pub fn tf_argmax(y: P, out: P, rows: c_int, w: c_int) -> c_int;
    pub fn tf_kv(x: P, cw: P, dy: P, hist: P, store: P, scale: P, pos: c_int, cap: c_int, w: c_int, is_k: c_int) -> c_int;
    pub fn tf_query(q: P, qc: P, r: P, rc: P, tau: P, qh: P, qs: P, rh: P, w: c_int) -> c_int;
    pub fn tf_score(k: P, ks: P, qh: P, qs: P, rh: P, rb: P, sink: P, p: P, iz: P, pos: c_int, cap: c_int, window: c_int, w: c_int) -> c_int;
    pub fn tf_value(v: P, p: P, iz: P, gate: P, part: P, out: P, pos: c_int, cap: c_int, window: c_int, w: c_int) -> c_int;
    pub fn tf_route(logits: P, bias: P, ids: P, wt: P, w: c_int) -> c_int;
    pub fn tf_units(ids: P, units: P, n: P, loc: P, w: c_int) -> c_int;
    pub fn tf_expert(ty: c_int, w: c_int, m: P, x: P, units: P, n: P, y: P) -> c_int;
    pub fn tf_act(y: P, n: P, h: P, w: c_int) -> c_int;
    pub fn tf_conv(x: P, loc: P, wt: P, cw: P, hist: P, res: P, out: P, w: c_int) -> c_int;
}
