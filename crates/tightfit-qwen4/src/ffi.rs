//! Qwen4 kernels (kernels/hip/qwen4). Pointers are GPU addresses.
use std::ffi::c_int;
pub type P = *mut std::ffi::c_void;

/// Linear attention, kernels/hip/qwen4/q4_lin.cpp
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Lin {
    pub y: P,
    pub ba: P,
    pub dt: P,
    pub a: P,
    pub cw: P,
    pub gam: P,
    pub ring: P,
    pub q: P,
    pub k: P,
    pub v: P,
    pub lb: P,
    pub gr: P,
    pub s: P,
    pub pd: P,
    pub pk: P,
    pub pl: P,
    pub o: P,
    pub x: P,
    pub n: c_int,
    pub pos: c_int,
    pub m: c_int,
    pub tree_p: u64,
    /// Input layout of the output matrix: 1 is wide tiles (q4_wide), 0 is narrow tiles of 16
    pub lay: c_int,
    /// Multi-agent batch: tile table, list of launch tiles, agent states of the layer; null means one agent
    pub tt: P,
    pub tl: P,
    pub sq: P,
}

/// Full attention, kernels/hip/qwen4/q4_attn.cpp
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Attn {
    pub q: P,
    pub ky: P,
    pub vy: P,
    pub iq: P,
    pub ik: P,
    pub qg: P,
    pub kg: P,
    pub iqg: P,
    pub ikg: P,
    pub rope: P,
    pub kc: P,
    pub vc: P,
    pub vs: P,
    pub pool: P,
    pub iring: P,
    pub qt: P,
    pub it: P,
    pub sc: P,
    pub sel: P,
    pub list: P,
    pub cnt: P,
    pub p: P,
    pub x: P,
    pub mz: P,
    pub n: c_int,
    pub pos: c_int,
    pub cap: c_int,
    pub maxch: c_int,
    pub u0: c_int,
    pub nu: c_int,
    pub vb: c_int,
    pub few: c_int,
    pub tree_p: u64,
    pub tree_d: u64,
    pub desc: [u16; 16],
    /// Input layout of the output matrix (as in Lin)
    pub lay: c_int,
    /// Multi-agent batch: tile table, list of launch tiles, agent KV of the layer, tile RoPE; null means one agent
    pub tt: P,
    pub tl: P,
    pub sq: P,
    pub mrope: P,
}

/// Drafter, kernels/hip/qwen4/q4_draft.cpp
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Draft {
    pub res: P,
    pub nt: P,
    pub nf: P,
    pub dy: P,
    pub base: P,
    pub x: P,
    pub q: P,
    pub kv: P,
    pub qg: P,
    pub kg: P,
    pub rope: P,
    pub k: P,
    pub v: P,
    pub qt: P,
    pub sc: P,
    pub n: c_int,
    pub pos: c_int,
    pub cells: c_int,
}

extern "C" {
    pub fn q4_dstep(a: *const Draft, out: P, g: P) -> c_int;
    pub fn q4_dpre(a: *const Draft) -> c_int;
    pub fn q4_dqk(a: *const Draft) -> c_int;
    pub fn q4_dscore(a: *const Draft) -> c_int;
    pub fn q4_dsoft(a: *const Draft) -> c_int;
    pub fn q4_dvalue(a: *const Draft) -> c_int;
    pub fn q4_dact(y: P, o: P, n: c_int) -> c_int;
    pub fn q4_dtap(x: P, o: P, cols: c_int, n: c_int) -> c_int;
    pub fn q4_dfnorm(y: P, g: P, o: P, n: c_int) -> c_int;
    pub fn q4_dkeep(a: *const Draft) -> c_int;
    /// Drafter agent batch: tab is a DraftM / DraftK table in GPU memory
    pub fn q4_mdqk(tab: P, na: c_int) -> c_int;
    pub fn q4_mdscore(tab: P, na: c_int, cells: c_int) -> c_int;
    pub fn q4_mdsoft(tab: P, na: c_int) -> c_int;
    pub fn q4_mdvalue(tab: P, na: c_int) -> c_int;
    pub fn q4_mdkeep(tab: P, na: c_int) -> c_int;
    pub fn q4_dgather(x: P, o: P, map: P, n: c_int) -> c_int;
    pub fn q4_coarse(m: P, x: P, y: P, n_in: u32, rows: u32, n: c_int) -> c_int;
    pub fn q4_exact(m: P, x: P, o: P, n_in: u32, n: c_int) -> c_int;
    pub fn q4_prep(x: P, n_in: u32, n: c_int, sum: c_int) -> c_int;
    pub fn q4_mul(ty: c_int, m: P, x: P, y: P, n_in: u32, rows: u32, n: c_int) -> c_int;
    pub fn q4_mul_dense(ty: c_int, m: P, x: P, y: P, n_in: u32, rows: u32, n: c_int) -> c_int;
    pub fn q4_calib_h(x: P, h_out: P, n_in: u32, n: c_int) -> c_int;
    /// Largest batch of the narrow (quantized) path; longer ones use wide FP16 (16 by default)
    pub fn q4_wmax(n: c_int) -> c_int;
    // [tightfit-engine] Multi-agent batch: tiles from the MTile table, agent states from the MLin/MAtt tables
    pub fn q4_mlconv(a: *const Lin, nt: c_int) -> c_int;
    pub fn q4_mlgram(a: *const Lin, nt: c_int) -> c_int;
    pub fn q4_mlscan(a: *const Lin, cnt: c_int, mode: c_int) -> c_int;
    pub fn q4_mlout(a: *const Lin, nt: c_int) -> c_int;
    pub fn q4_makv(a: *const Attn, nt: c_int) -> c_int;
    pub fn q4_maq(a: *const Attn, nt: c_int) -> c_int;
    pub fn q4_maiq(a: *const Attn, nt: c_int) -> c_int;
    pub fn q4_mapool(a: *const Attn, nt: c_int) -> c_int;
    pub fn q4_maiscore(a: *const Attn, nch: c_int) -> c_int;
    pub fn q4_maisel(a: *const Attn) -> c_int;
    pub fn q4_mailist(a: *const Attn) -> c_int;
    pub fn q4_mascore(a: *const Attn) -> c_int;
    pub fn q4_mavalue(a: *const Attn) -> c_int;
    pub fn q4_mring_att(a: *const Attn, nt: c_int) -> c_int;
    pub fn q4_mpleconv(tt: P, rings: P, res: P, cin: P, cw: P, nt: c_int) -> c_int;
    pub fn q4_mring_ple(tt: P, rings: P, cin: P, nt: c_int) -> c_int;
    pub fn q4_tpack(x: P, o: P, n_in: c_int, n: c_int, wide: c_int) -> c_int;
    pub fn q4_wide(m: P, x: P, y: P, n_in: u32, rows: u32, n: c_int) -> c_int;
    pub fn q4_hcinit(e: P, res: P, n: c_int) -> c_int;
    pub fn q4_hcadd(res: P, out: P, inj: P, nrm: P, n: c_int) -> c_int;
    pub fn q4_hcnorm(res: P, nrm: P, g: P, o: P, n: c_int) -> c_int;
    pub fn q4_hclo(lo: P, o: P, inj: P, rows: c_int, n: c_int, nf: P) -> c_int;
    pub fn q4_winit(e: P, r: P, ks: P, nf: P, n: c_int) -> c_int;
    pub fn q4_wadd(r: P, out: P, inj: P, ks: P, nf: P, n: c_int) -> c_int;
    pub fn q4_upmix(m: P, lo: P, r: P, nf: P, g: P, x: P, flat: P, n: c_int) -> c_int;
    pub fn q4_wconv(r: P, ks: P, res: P, first: c_int, n: c_int, dir: c_int) -> c_int;
    pub fn q4_hcmix(xn: P, up: P, x: P, flat: P, n: c_int) -> c_int;
    pub fn q4_hcpick(res: P, o: P, first: c_int, n: c_int) -> c_int;
    pub fn q4_hctap(flat: P, o: P, stride: c_int, n: c_int) -> c_int;
    pub fn q4_lgate(a: *const Lin) -> c_int;
    pub fn q4_lconv(a: *const Lin) -> c_int;
    pub fn q4_lgram(a: *const Lin) -> c_int;
    pub fn q4_lscan(a: *const Lin) -> c_int;
    pub fn q4_lout(a: *const Lin) -> c_int;
    pub fn q4_ring(y: P, ring: P, stride: c_int, cols: c_int, n: c_int, pos: c_int) -> c_int;
    pub fn q4_compact_lin(ring: P, pd: P, pk: P, pl: P, pos: c_int, ok: c_int, map: u64) -> c_int;
    pub fn q4_akv(a: *const Attn) -> c_int;
    pub fn q4_aq(a: *const Attn) -> c_int;
    pub fn q4_apool(a: *const Attn) -> c_int;
    pub fn q4_aiq(a: *const Attn) -> c_int;
    pub fn q4_aiscore(a: *const Attn) -> c_int;
    pub fn q4_aisel(a: *const Attn) -> c_int;
    pub fn q4_ailist(a: *const Attn) -> c_int;
    pub fn q4_ascore(a: *const Attn) -> c_int;
    pub fn q4_anorm(a: *const Attn) -> c_int;
    pub fn q4_avalue(a: *const Attn) -> c_int;
    pub fn q4_compact_att(k: P, v: P, s: P, iring: P, vb: c_int, pos: c_int, ok: c_int, map: u64) -> c_int;
    pub fn q4_froute(l: P, ids: P, wt: P, sg: P, n: c_int) -> c_int;
    pub fn q4_ftiles(ids: P, tl: P, cnt: P, loc: P, n: c_int) -> c_int;
    pub fn q4_fgather(x: P, tl: P, cnt: P, o: P, max: c_int) -> c_int;
    pub fn q4_fexpert(ty: c_int, down: c_int, tab: P, x: P, tl: P, cnt: P, y: P, max: c_int) -> c_int;
    pub fn q4_fact(y: P, tl: P, cnt: P, h: P, hs: P, max: c_int, n: c_int) -> c_int;
    pub fn q4_fsum(y: P, loc: P, wt: P, sh: P, sg: P, out: P, hs: P, hs1: P, inj: P, n: c_int) -> c_int;
    pub fn q4_ple(res: P, key: P, val: P, gk: P, gq: P, gc: P, cin: P, n: c_int) -> c_int;
    pub fn q4_pleconv(res: P, cin: P, ring: P, cw: P, pos: c_int, n: c_int, tree_p: u64) -> c_int;
    pub fn q4_compact_ring(ring: P, cols: c_int, pos: c_int, ok: c_int, map: u64) -> c_int;
    pub fn q4_compact_taps(taps: P, cols: c_int, ok: c_int, map: u64) -> c_int;
    pub fn q4_topk(y: P, o: P, rows: c_int, vocab: c_int, k: c_int, n: c_int) -> c_int;
    pub fn q4_vis_add_ln(res: P, add: P, add_b: P, g: P, b: P, tx: P, n: c_int) -> c_int;
    pub fn q4_vis_add_post_ln(res: P, add: P, add_b: P, g: P, b: P, tx_m: P, n_pos: c_int) -> c_int;
    pub fn q4_vis_gelu_tx(in_row: P, bias: P, tx_out: P, rows: c_int, n: c_int) -> c_int;
    pub fn q4_vis_bias_f32(in_h1: P, bias: P, out_f32: P, cols: c_int, n: c_int) -> c_int;
    pub fn q4_vis_wide(m: P, x: P, y: P, n_in: u32, rows: u32, n: c_int) -> c_int;
    pub fn q4_vis_rope(qkv: P, qkv_b: P, rope_tab: P, q_t: P, k_pack: P, v_pack: P, n_pos: c_int, n_pad: c_int) -> c_int;
    pub fn q4_vis_attn(q_t: P, k_pack: P, v_pack: P, tx_out: P, n_pos: c_int, n_pad: c_int) -> c_int;
}
