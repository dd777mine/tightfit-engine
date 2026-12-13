//! Generation: prompt reading, token choice and batches with the drafter. The main model checks every token itself, so the drafter changes only speed.
use crate::{
    draft::{DraftRaw, Drafter, TreeDraft, BLOCK, DMAX},
    engine::{Top, BATCH, D},
    session::Cache,
    Engine, Head,
};
use std::{sync::Arc, time::Instant};
use tightfit_hip::Res;

/// Dialog input with optional images: plain tokens, cache key, IMRoPE coordinates and ready patch embeddings
#[derive(Clone, Default)]
pub struct Prompt {
    pub tokens: Vec<i32>,
    pub cache_tokens: Vec<i32>,
    pub coords: Vec<[i32; 3]>,
    pub emb_spans: Vec<(usize, Arc<Vec<f32>>)>,
}

impl Prompt {
    /// Place of the next text position
    pub fn next_pos(&self) -> i32 {
        self.coords.last().map_or(0, |c| c[0].max(c[1]).max(c[2]) + 1)
    }
    /// Append plain (non-image) tokens
    pub fn push_text(&mut self, toks: &[i32]) {
        for (at, &t) in (self.next_pos()..).zip(toks) {
            self.tokens.push(t);
            self.cache_tokens.push(t);
            self.coords.push([at; 3]);
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    /// 0 means always the best token
    pub temp: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
}
impl Default for Sampling {
    fn default() -> Self {
        Self { temp: 0.0, top_p: 0.95, top_k: 20, seed: 1 }
    }
}
/// Counters of one answer
#[derive(Clone, Copy, Default, Debug)]
pub struct Stats {
    pub prompt: usize,
    /// How many prompt tokens were taken from a past dialog
    pub cached: usize,
    pub prompt_s: f64,
    pub out: usize,
    pub out_s: f64,
    /// Main model passes, drafter proposals and how many of them were accepted
    pub steps: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// Drafter time within out_s
    pub draft_s: f64,
}

fn rnd(s: &mut u64) -> f32 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    (*s >> 40) as f32 / (1u64 << 24) as f32
}
pub fn pick(top: &Top, s: &Sampling, seed: &mut u64) -> i32 {
    if s.temp <= 0.0 || top.len() < 2 {
        return top[0].0;
    }
    let n = s.top_k.clamp(1, top.len());
    let p: Vec<f32> = top[..n].iter().map(|x| ((x.1 - top[0].1) / s.temp).exp()).collect();
    let all: f32 = p.iter().sum();
    let mut keep = 0.0;
    let m = p
        .iter()
        .position(|x| {
            keep += x;
            keep >= s.top_p * all
        })
        .map_or(n, |i| i + 1);
    let mut u = rnd(seed) * p[..m].iter().sum::<f32>();
    for i in 0..m {
        u -= p[i];
        if u < 0.0 {
            return top[i].0;
        }
    }
    top[m - 1].0
}

/// Continuation of the most recent place where the last `MATCH` tokens already occurred: code edits and quotes go this way without the drafter
const MATCH: usize = 6;
fn repeat(seen: &[i32], last: i32, n: usize) -> Vec<i32> {
    let mut key = seen[seen.len().saturating_sub(MATCH - 1)..].to_vec();
    key.push(last);
    if key.len() < MATCH {
        return Vec::new();
    }
    (0..=seen.len() - MATCH).rev().find(|&i| seen[i..i + MATCH] == key[..]).map_or(Vec::new(), |i| seen[i + MATCH..].iter().take(n).copied().collect())
}
/// Time of a multi-agent batch pass, ms: measured (1 / 8 / 16 / 32 / 64 tokens take 72 / 110 / 172 / 256 / 409) plus ~7.5 ms per agent
fn pass_ms(n: usize, agents: usize) -> f32 {
    const T: [(f32, f32); 5] = [(1.0, 72.0), (8.0, 110.0), (16.0, 172.0), (32.0, 256.0), (64.0, 409.0)];
    let x = n as f32;
    let k = T.iter().position(|p| x <= p.0).unwrap_or(T.len() - 1).max(1);
    let ((x0, y0), (x1, y1)) = (T[k - 1], T[k]);
    y0 + (y1 - y0) * (x - x0) / (x1 - x0) + 7.5 * agents as f32
}
/// A tree of one chain of repeats
fn chain(last: i32, rep: &[i32]) -> TreeDraft {
    let mut t = TreeDraft { tokens: vec![last], parent: vec![-1], children: vec![Vec::new()], q_probs: vec![Vec::new()], p: vec![1.0] };
    for (idx, &tok) in rep.iter().enumerate() {
        t.q_probs[idx].push((tok, 1.0));
        t.tokens.push(tok);
        t.parent.push(idx as i32);
        t.children[idx].push(idx + 1);
        t.children.push(Vec::new());
        t.q_probs.push(Vec::new());
        t.p.push(1.0);
    }
    t
}
fn repeat_k(seen: &[i32], last: i32, k: usize, n: usize) -> Vec<i32> {
    if k == 0 || seen.len() + 1 < k {
        return Vec::new();
    }
    let mut key = seen[seen.len() - (k - 1)..].to_vec();
    key.push(last);
    (0..=seen.len().saturating_sub(k)).rev().find(|&i| i + k <= seen.len() && seen[i..i + k] == key[..]).map_or(Vec::new(), |i| seen[i + k..].iter().take(n).copied().collect())
}
fn target_dist(top: &Top, s: &Sampling) -> Vec<(i32, f32)> {
    let n = s.top_k.clamp(1, top.len());
    let p: Vec<f32> = top[..n].iter().map(|x| ((x.1 - top[0].1) / s.temp).exp()).collect();
    let all: f32 = p.iter().sum::<f32>().max(1e-30);
    let mut keep = 0.0;
    let m = p
        .iter()
        .position(|x| {
            keep += x;
            keep >= s.top_p * all
        })
        .map_or(n, |i| i + 1);
    let sub: f32 = p[..m].iter().sum::<f32>().max(1e-30);
    (0..m).map(|i| (top[i].0, p[i] / sub)).collect()
}
fn sample_dist(dist: &[(i32, f32)], seed: &mut u64) -> i32 {
    let mut u = rnd(seed) * dist.iter().map(|x| x.1).sum::<f32>();
    for &(tok, pr) in dist {
        u -= pr;
        if u < 0.0 {
            return tok;
        }
    }
    dist.last().unwrap().0
}
fn verify_node(tops_u: &Top, u: usize, tree: &TreeDraft, s: &Sampling, soft: f32, soft_min_p: f32, seed: &mut u64) -> (Option<usize>, i32) {
    let ch = &tree.children[u];
    if s.temp <= 0.0 || tops_u.len() < 2 {
        let best = tops_u[0].0;
        if let Some(&v) = ch.iter().find(|&&v| tree.tokens[v] == best) {
            return (Some(v), best);
        }
        if soft > 0.0 && !ch.is_empty() && tops_u.len() >= 2 {
            // Logits in tops already have DROP removed (scale T=1)
            let exps: Vec<f32> = tops_u.iter().map(|x| (x.1 - tops_u[0].1).exp()).collect();
            let sum: f32 = exps.iter().sum::<f32>().max(1e-30);
            let p0 = exps[0] / sum;
            let mut pick_v: Option<(usize, f32)> = None;
            for &v in ch {
                let tok = tree.tokens[v];
                if let Some(idx) = tops_u.iter().position(|x| x.0 == tok) {
                    let pv = exps[idx] / sum;
                    if pv / p0 >= soft && pv >= soft_min_p && pick_v.is_none_or(|(_, bp)| pv > bp) {
                        pick_v = Some((v, pv));
                    }
                }
            }
            if let Some((v, _)) = pick_v {
                return (Some(v), tree.tokens[v]);
            }
        }
        return (None, best);
    }
    let mut p_res = target_dist(tops_u, s);
    let mut q_rem = tree.q_probs[u].clone();
    for &v in ch {
        let tok = tree.tokens[v];
        let p_x = p_res.iter().find(|x| x.0 == tok).map_or(0.0, |x| x.1);
        let p_max = p_res[0].1.max(1e-30);
        if soft > 0.0 && p_x / p_max >= soft && p_x >= soft_min_p {
            return (Some(v), tok);
        }
        let q_sum: f32 = q_rem.iter().map(|x| x.1).sum();
        let q_x = if q_sum > 0.0 { q_rem.iter().find(|x| x.0 == tok).map_or(0.0, |x| x.1) / q_sum } else { 0.0 };
        let alpha = if q_x > 0.0 { (p_x / q_x).min(1.0) } else { 0.0 };
        if rnd(seed) < alpha {
            return (Some(v), tok);
        }
        if q_sum > 0.0 {
            let mut sum_next = 0.0f32;
            let mut next = Vec::with_capacity(p_res.len());
            for &(t, pt) in &p_res {
                let qt = q_rem.iter().find(|x| x.0 == t).map_or(0.0, |x| x.1) / q_sum;
                let nt = (pt - qt).max(0.0);
                if nt > 0.0 {
                    sum_next += nt;
                    next.push((t, nt));
                }
            }
            if sum_next > 1e-12 {
                for x in &mut next {
                    x.1 /= sum_next;
                }
                p_res = next;
            }
            q_rem.retain(|&(t, _)| t != tok);
        }
    }
    (None, sample_dist(&p_res, seed))
}

pub struct Gen {
    pub e: Engine,
    pub d: Option<Drafter>,
    /// Threshold of the probability of reaching the next proposal, and the largest batch
    pub floor: f32,
    pub width: usize,
    pub cache: Cache,
}
/// After how many reading batches to take a state snapshot
const SNAP_EVERY: usize = 1;

/// Result of one prompt reading batch
pub enum ReadStep {
    More,
    Aborted,
    Done(Option<Top>),
}

/// State of step-by-step prompt reading for the preemptive scheduler
pub struct PrefillState {
    pub cached: usize,
    pub at: usize,
    i: usize,
    from: usize,
    end: usize,
    stops: Vec<usize>,
    top: usize,
}

impl PrefillState {
    /// How many prompt tokens are still unread
    pub fn left(&self) -> usize {
        self.end.saturating_sub(self.from + self.at)
    }
    /// How many candidates are needed after the last token
    pub fn top(&self) -> usize {
        self.top
    }
}

/// State of step-by-step generation for the preemptive scheduler
pub struct DecState {
    pub st: Stats,
    pub last: i32,
    pub done: bool,
    first_pending: bool,
    ema_acc: f32,
    seed: u64,
    soft: f32,
    soft_min_p: f32,
    logit_top: usize,
    tree_on: bool,
    tree_max: usize,
    adapt: bool,
    max: usize,
    stop: Vec<i32>,
}

impl Gen {
    pub fn prefill_init(&self, total_len: usize, cached: usize, marks: &[usize], s: &Sampling) -> PrefillState {
        let from = self.e.pos();
        let rem = total_len.saturating_sub(cached);
        let end = from + rem;
        let stops = marks.iter().copied().filter(|&m| m > from && m < end).chain([end]).collect();
        PrefillState { cached, at: 0, i: 0, from, end, stops, top: logit_top(s) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prefill_step(
        &mut self,
        t: &[i32],
        cache_toks: Option<&[i32]>,
        coords: Option<&[[i32; 3]]>,
        emb_spans: &[(usize, Arc<Vec<f32>>)],
        base_off: usize,
        ps: &mut PrefillState,
        max_batch: usize,
        marks: &[usize],
        seen: &mut dyn FnMut(usize) -> bool,
    ) -> Res<ReadStep> {
        if ps.from + ps.at >= ps.end {
            return Ok(ReadStep::Done(None));
        }
        let pos = ps.from + ps.at;
        let stop = *ps.stops.iter().find(|&&s| s > pos).unwrap();
        let n = max_batch.min(BATCH).min(stop - pos);
        self.e.ahead(t, ps.at + n);
        let head = if pos + n == ps.end { Head::Last } else { Head::None };
        let cur_off = base_off + ps.at;
        let has_img = emb_spans.iter().any(|(s, e)| *s < cur_off + n && *s + e.len() / D > cur_off);
        let emb_buf = if has_img {
            let mut eb = self.e.embed(&t[ps.at..ps.at + n])?;
            for (s, ev) in emb_spans {
                let slen = ev.len() / D;
                let lo = cur_off.max(*s);
                let hi = (cur_off + n).min(*s + slen);
                if lo < hi {
                    let dst = &mut eb[(lo - cur_off) * D..(hi - cur_off) * D];
                    let src = &ev[(lo - *s) * D..(hi - *s) * D];
                    dst.copy_from_slice(src);
                }
            }
            Some(eb)
        } else {
            None
        };
        let ct = cache_toks.map(|c| &c[ps.at..ps.at + n]);
        let cr = coords.map(|c| &c[ps.at..ps.at + n]);
        let last = if ct.is_some() || cr.is_some() || emb_buf.is_some() {
            self.e.forward_tree_mm(&t[ps.at..ps.at + n], ct, cr, emb_buf.as_deref(), None, None, head, ps.top, None)?
        } else {
            self.e.forward(&t[ps.at..ps.at + n], head, ps.top, None)?
        };
        if self.width > 1 {
            if let Some(d) = &self.d {
                let skip = (stop.saturating_sub(2048)).saturating_sub(pos).min(n);
                if skip < n {
                    d.feed(&self.e, skip, n - skip, pos + skip)?;
                }
            }
        }
        ps.at += n;
        ps.i += 1;
        if pos + n == stop || ps.i.is_multiple_of(SNAP_EVERY) {
            if pos + n == stop && marks.contains(&stop) {
                self.save_mark()?;
            } else {
                self.snap()?;
            }
        }
        let go = seen(ps.at);
        if pos + n == ps.end {
            return Ok(ReadStep::Done(last.into_iter().next()));
        }
        if !go {
            return Ok(ReadStep::Aborted);
        }
        Ok(ReadStep::More)
    }

    /// Reads the tokens after the accepted ones; candidates after the last one, or nothing if `seen` said to stop.
    /// `marks`: dialog places where a state snapshot is taken, besides every SNAP_EVERY-th batch and the end
    pub fn read(&mut self, t: &[i32], top: usize, marks: &[usize], seen: &mut dyn FnMut(usize) -> bool) -> Res<Option<Top>> {
        self.read_slice(t, None, None, &[], 0, top, marks, seen)
    }

    #[allow(clippy::too_many_arguments)]
    fn read_slice(
        &mut self,
        t: &[i32],
        cache_toks: Option<&[i32]>,
        coords: Option<&[[i32; 3]]>,
        emb_spans: &[(usize, Arc<Vec<f32>>)],
        base_off: usize,
        top: usize,
        marks: &[usize],
        seen: &mut dyn FnMut(usize) -> bool,
    ) -> Res<Option<Top>> {
        let from = self.e.pos();
        let end = from + t.len();
        let stops = marks.iter().copied().filter(|&m| m > from && m < end).chain([end]).collect();
        let mut ps = PrefillState { cached: base_off, at: 0, i: 0, from, end, stops, top };
        loop {
            match self.prefill_step(t, cache_toks, coords, emb_spans, base_off, &mut ps, BATCH, marks, seen)? {
                ReadStep::More => {}
                ReadStep::Aborted => return Ok(None),
                ReadStep::Done(r) => return Ok(r),
            }
        }
    }
    /// Continue a dialog: the common beginning with the past one is not reread. `emit` gets a token and returns whether to go on
    pub fn run(&mut self, prompt: &[i32], max: usize, s: &Sampling, stop: &[i32], marks: &[usize], seen: &mut dyn FnMut(usize) -> bool, emit: &mut dyn FnMut(i32, &Stats) -> bool) -> Res<Stats> {
        let mut st = Stats { prompt: prompt.len(), ..Default::default() };
        let (t0, mut seed) = (Instant::now(), s.seed | 1);
        st.cached = self.seat(prompt)?;
        let logit_top = logit_top(s);
        let first = self.read(&prompt[st.cached..], logit_top, marks, seen)?;
        self.decode_tail(first, t0, st, max, s, stop, &mut seed, emit)
    }

    /// Variant of `run` for a multimodal prompt (images + IMRoPE)
    pub fn run_mm(&mut self, p: &Prompt, max: usize, s: &Sampling, stop: &[i32], marks: &[usize], seen: &mut dyn FnMut(usize) -> bool, emit: &mut dyn FnMut(i32, &Stats) -> bool) -> Res<Stats> {
        let mut st = Stats { prompt: p.tokens.len(), ..Default::default() };
        let (t0, mut seed) = (Instant::now(), s.seed | 1);
        let key_toks = if p.cache_tokens.is_empty() { &p.tokens[..] } else { &p.cache_tokens[..] };
        st.cached = self.seat(key_toks)?;
        let logit_top = logit_top(s);
        let ct = (!p.cache_tokens.is_empty()).then(|| &p.cache_tokens[st.cached..]);
        let cr = (!p.coords.is_empty()).then(|| &p.coords[st.cached..]);
        let first = self.read_slice(&p.tokens[st.cached..], ct, cr, &p.emb_spans, st.cached, logit_top, marks, seen)?;
        self.decode_tail(first, t0, st, max, s, stop, &mut seed, emit)
    }

    pub fn decode_init(&self, first: &[(i32, f32)], st: Stats, max: usize, s: &Sampling, stop: &[i32]) -> DecState {
        let mut seed = s.seed | 1;
        let top_vec = first.to_vec();
        let last = pick(&top_vec, s, &mut seed);
        let soft: f32 = match tightfit_hip::config::var("TIGHTFIT_SOFT").as_deref() {
            Ok("1") => 0.65,
            Ok(v) => v.parse().unwrap_or(0.0),
            Err(_) => 0.0,
        };
        let soft_min_p: f32 = tightfit_hip::config::var("TIGHTFIT_SOFT_MIN_P").ok().and_then(|x| x.parse().ok()).unwrap_or(0.15);
        let tree_on = tightfit_hip::config::var("TIGHTFIT_TREE").as_deref() != Ok("0");
        let tree_max: usize = tightfit_hip::config::var("TIGHTFIT_TREE_MAX").ok().and_then(|x| x.parse().ok()).unwrap_or(16).clamp(2, 16);
        let adapt = self.width >= 8 && tightfit_hip::config::var("TIGHTFIT_ADAPT").as_deref() != Ok("0");
        DecState { st, last, done: false, first_pending: true, ema_acc: 1.8, seed, soft, soft_min_p, logit_top: logit_top(s), tree_on, tree_max, adapt, max, stop: stop.to_vec() }
    }

    /// [tightfit-engine] One pass of the multi-agent batch. Each live agent `(slot, state, sampling)` verifies a tree
    /// of its last token and proposals (a repeat from history or the shared drafter pass). Nodes are shared between agents
    /// by path probability while the token gain pays for the longer pass. `emit(index in items, token, statistics)`.
    /// `reads`: prompt pieces of other agents in the same batch: `(slot, tokens (at most 16), candidates)`;
    /// returns the candidates after the last token of each piece
    pub fn decode_multi(&mut self, items: &mut [(usize, &mut DecState, Sampling)], reads: &[(usize, Vec<i32>, usize)], emit: &mut dyn FnMut(usize, i32, &Stats) -> bool) -> Res<Vec<Top>> {
        let t0 = Instant::now();
        // The first token was already chosen while reading the prompt: emit it first
        for (i, (_, ds, _)) in items.iter_mut().enumerate() {
            if !ds.done && ds.first_pending {
                ds.first_pending = false;
                ds.st.out += 1;
                if ds.stop.contains(&ds.last) || !emit(i, ds.last, &ds.st) || ds.st.out >= ds.max {
                    ds.done = true;
                }
            }
        }
        let live: Vec<usize> = (0..items.len()).filter(|&i| !items[i].1.done).collect();
        if live.is_empty() && reads.is_empty() {
            return Ok(Vec::new());
        }
        let na = live.len();
        let nread: usize = reads.iter().map(|r| r.1.len()).sum();
        let budget = self.e.batch_max().saturating_sub(nread).max(na);
        let drafting = self.d.is_some() && self.width >= 8 && budget > na;
        // How many tree nodes the agent can verify at all
        let mut limit = vec![1usize; na];
        // Proposals from repeats, and the queue for the drafter
        let mut plan: Vec<Vec<i32>> = vec![Vec::new(); na];
        let mut ask: Vec<usize> = Vec::new();
        for (a, &i) in live.iter().enumerate() {
            let (slot, ds, _) = &items[i];
            let pos = self.e.slot_tokens(*slot).len();
            let room = self.e.slot_room(*slot).saturating_sub(pos);
            limit[a] = room.min(ds.max - ds.st.out + 1).min(if ds.tree_on { ds.tree_max } else { BLOCK }).max(1);
            if !drafting || limit[a] < 2 {
                limit[a] = 1;
                continue;
            }
            plan[a] = repeat(self.e.slot_tokens(*slot), ds.last, limit[a].min(BLOCK) - 1);
            if plan[a].is_empty() {
                ask.push(a);
            }
        }
        // Batched drafter
        let t_draft = Instant::now();
        let mut raws: Vec<Option<DraftRaw>> = (0..na).map(|_| None).collect();
        if let Some(d) = &self.d {
            for chunk in ask.chunks(DMAX) {
                // Tree depth follows the agent's recent accepted length: the output matrix is not computed beyond it
                let req: Vec<(usize, i32, usize, usize)> = chunk
                    .iter()
                    .map(|&a| {
                        let (slot, ds, _) = &items[live[a]];
                        (*slot, ds.last, self.e.slot_tokens(*slot).len(), ((ds.ema_acc + 2.0).round() as usize).clamp(1, limit[a] - 1))
                    })
                    .collect();
                for (&a, r) in chunk.iter().zip(d.propose_multi(&self.e, &req)?) {
                    raws[a] = Some(r);
                }
            }
        }
        let draft_s = t_draft.elapsed().as_secs_f64();
        // Expected node probabilities of each agent: batch places are given out by them and by the pass time model
        let mut cand: Vec<(f32, usize)> = Vec::new();
        for a in 0..na {
            let (_, ds, _) = &items[live[a]];
            if let (Some(d), Some(r)) = (&self.d, &raws[a]) {
                let est = d.tree_from(r, ds.last, limit[a], self.floor, 0.0, &mut 1);
                limit[a] = est.tokens.len();
                cand.extend(est.p.iter().skip(1).map(|&p| (p, a)));
            } else {
                limit[a] = plan[a].len() + 1;
                cand.extend((1..limit[a]).map(|k| (0.85f32.powi(k as i32), a)));
            }
        }
        // Stable sort: equal probabilities keep the agent's node order
        cand.sort_by(|x, y| y.0.total_cmp(&x.0));
        let mut nodes = vec![1usize; na];
        let (mut total, mut gain) = (na, na as f32);
        for (p, a) in cand {
            if total >= budget {
                break;
            }
            let (now, next) = (pass_ms(total + nread, na + reads.len()), pass_ms(total + nread + 1, na + reads.len()));
            if p * now <= gain * (next - now) {
                break;
            }
            nodes[a] += 1;
            total += 1;
            gain += p;
        }
        // Trees
        let mut trees: Vec<TreeDraft> = Vec::with_capacity(na);
        for a in 0..na {
            let (_, ds, smp) = &mut items[live[a]];
            let tree = match (&self.d, &raws[a]) {
                (Some(d), Some(r)) => d.tree_from(r, ds.last, nodes[a], self.floor, smp.temp, &mut ds.seed),
                _ => chain(ds.last, &plan[a][..nodes[a] - 1]),
            };
            trees.push(tree);
        }
        let branch: Vec<bool> = trees.iter().map(|t| t.parent.iter().enumerate().any(|(k, &p)| p != k as i32 - 1)).collect();
        let mut segs: Vec<crate::engine::Seg> = (0..na).map(|a| crate::engine::Seg { slot: items[live[a]].0, tokens: &trees[a].tokens, parent: branch[a].then(|| &trees[a].parent[..]) }).collect();
        segs.extend(reads.iter().map(|r| crate::engine::Seg { slot: r.0, tokens: &r.1, parent: None }));
        let starts: Vec<usize> = segs.iter().map(|s| self.e.slot_tokens(s.slot).len()).collect();
        let top = live.iter().map(|&i| items[i].1.logit_top).chain(reads.iter().map(|r| r.2)).max().unwrap();
        let mut tops = self.e.forward_multi(&segs, top)?;
        let nb: usize = trees.iter().map(|t| t.tokens.len()).sum::<usize>() + nread;
        let read_tops = tops.split_off(na);
        let dt = t0.elapsed().as_secs_f64();
        // Verification, commit of the accepted path and writing its features into the drafter KV
        let mut feeds = Vec::with_capacity(na + reads.len());
        let mut off = 0;
        for (a, (&i, tops)) in live.iter().zip(tops).enumerate() {
            let tree = &trees[a];
            let n = tree.tokens.len();
            let (slot, ds, smp) = &mut items[i];
            ds.st.steps += 1;
            ds.st.drafted += n - 1;
            ds.st.out_s += dt;
            ds.st.draft_s += draft_s / na as f64;
            let (mut accept, mut u, mut done) = (vec![0usize], 0usize, false);
            loop {
                let (next_u, tok) = verify_node(&tops[u], u, tree, smp, ds.soft, ds.soft_min_p, &mut ds.seed);
                ds.last = tok;
                let Some(v) = next_u else { break };
                accept.push(v);
                ds.st.accepted += 1;
                ds.st.out += 1;
                u = v;
                if ds.stop.contains(&ds.last) || !emit(i, ds.last, &ds.st) || ds.st.out >= ds.max {
                    done = true;
                    break;
                }
            }
            self.e.commit_multi(a, *slot, n, &accept, branch[a])?;
            if n > 1 {
                ds.ema_acc = 0.85 * ds.ema_acc + 0.15 * (accept.len() - 1) as f32;
            }
            feeds.push((*slot, starts[a], accept.iter().map(|&k| off + k).collect::<Vec<_>>()));
            off += n;
            if !done {
                ds.st.out += 1;
                done = ds.stop.contains(&ds.last) || !emit(i, ds.last, &ds.st) || ds.st.out >= ds.max;
            }
            ds.done = done;
        }
        // Prompt pieces are accepted in full
        for (k, r) in reads.iter().enumerate() {
            feeds.push((r.0, starts[na + k], (off..off + r.1.len()).collect::<Vec<_>>()));
            off += r.1.len();
        }
        if self.width > 1 {
            if let Some(d) = &self.d {
                d.feed_multi(&self.e, &feeds, nb)?;
            }
        }
        Ok(read_tops.into_iter().map(|mut t| t.pop().unwrap_or_default()).collect())
    }

    /// Cache snapshot of the active agent after its prompt was read in agent batches
    pub fn finish_read(&mut self) -> Res<()> {
        self.snap()
    }

    /// Runs at most `slice_tokens` tokens, yielding to the scheduler on `yield_now()`. Returns `true` when the answer is finished
    pub fn decode_slice(&mut self, ds: &mut DecState, s: &Sampling, slice_tokens: usize, yield_now: &dyn Fn() -> bool, emit: &mut dyn FnMut(i32, &Stats) -> bool) -> Res<bool> {
        if ds.done {
            return Ok(true);
        }
        let t_slice = Instant::now();
        let base_out_s = ds.st.out_s;
        let mut emitted = 0usize;
        if ds.first_pending {
            ds.first_pending = false;
            ds.st.out += 1;
            emitted += 1;
            ds.st.out_s = base_out_s + t_slice.elapsed().as_secs_f64();
            if ds.stop.contains(&ds.last) || !emit(ds.last, &ds.st) || ds.st.out >= ds.max {
                ds.done = true;
                return Ok(true);
            }
        }
        loop {
            if emitted >= slice_tokens && yield_now() {
                ds.st.out_s = base_out_s + t_slice.elapsed().as_secs_f64();
                return Ok(false);
            }
            let pos = self.e.pos();
            let w_cap = if ds.adapt {
                if ds.ema_acc < 0.95 {
                    3
                } else if ds.ema_acc < 1.15 {
                    4
                } else {
                    self.width
                }
            } else {
                self.width
            };
            let w = w_cap.min(BLOCK).min(self.e.ctx.saturating_sub(pos)).min(ds.max - ds.st.out);
            let max_nodes = if ds.tree_on && self.width >= 8 {
                let cap_t = if ds.adapt && ds.ema_acc < 0.85 {
                    w_cap
                } else if ds.adapt && ds.ema_acc < 1.15 {
                    ds.tree_max.min(4)
                } else {
                    ds.tree_max
                };
                cap_t.min(self.e.ctx.saturating_sub(pos)).min(ds.max - ds.st.out + 1).max(1)
            } else {
                w
            };
            if w == 0 {
                ds.done = true;
                break;
            }
            let mut tree = chain(ds.last, &[]);
            let mut ng0 = None;
            if let (Some(d), true) = (&self.d, w > 1) {
                let t = Instant::now();
                let rep = repeat(&self.e.tokens, ds.last, w - 1);
                if !rep.is_empty() {
                    tree = chain(ds.last, &rep);
                } else {
                    d.propose_submit(&self.e, ds.last, pos, w)?;
                    // While the drafter runs on the GPU (~14 ms) the host reads the n-gram of the first token in advance
                    ng0 = Some(self.e.ngram_start(&[ds.last]));
                    tree = d.propose_tree(&self.e, ds.last, w, max_nodes, self.floor, s.temp, &mut ds.seed)?;
                    // Suffix hint (4 tokens) behind the TIGHTFIT_GRAFT=1 flag
                    if ds.tree_on && s.temp <= 0.0 && tightfit_hip::config::var("TIGHTFIT_GRAFT").as_deref() == Ok("1") && tree.tokens.len() + 2 <= max_nodes {
                        let r4 = repeat_k(&self.e.tokens, ds.last, 4, (max_nodes - tree.tokens.len()).min(4));
                        if !r4.is_empty() && !tree.children[0].iter().any(|&c| tree.tokens[c] == r4[0]) {
                            let mut cur = 0usize;
                            for tok in r4 {
                                let id = tree.tokens.len();
                                tree.tokens.push(tok);
                                tree.parent.push(cur as i32);
                                tree.children[cur].push(id);
                                tree.children.push(Vec::new());
                                tree.q_probs.push(Vec::new());
                                cur = id;
                            }
                        }
                    }
                }
                ds.st.draft_s += t.elapsed().as_secs_f64();
            }
            let n = tree.tokens.len();
            let was_branch = tree.parent.iter().enumerate().any(|(i, &p)| p != i as i32 - 1);
            let tops = self.e.forward_tree(&tree.tokens, if was_branch { Some(&tree.parent) } else { None }, ng0, Head::All, ds.logit_top, None)?;
            if tightfit_hip::config::var("TIGHTFIT_DEBUG").is_ok() {
                println!("{pos}: {:?} (p={:?}) -> {:?}", tree.tokens, tree.parent, tops.iter().map(|t| t[0]).collect::<Vec<_>>());
            }
            ds.st.steps += 1;
            ds.st.drafted += n - 1;
            let (mut accept, mut u, mut done) = (vec![0usize], 0usize, false);
            loop {
                let (next_u, tok) = verify_node(&tops[u], u, &tree, s, ds.soft, ds.soft_min_p, &mut ds.seed);
                ds.last = tok;
                let Some(v) = next_u else { break };
                accept.push(v);
                ds.st.accepted += 1;
                ds.st.out += 1;
                emitted += 1;
                ds.st.out_s = base_out_s + t_slice.elapsed().as_secs_f64();
                u = v;
                if ds.stop.contains(&ds.last) || !emit(ds.last, &ds.st) || ds.st.out >= ds.max {
                    done = true;
                    break;
                }
            }
            let ok = accept.len();
            self.e.commit_tree(n, &accept, was_branch)?;
            if n > 1 {
                ds.ema_acc = 0.85 * ds.ema_acc + 0.15 * (ok - 1) as f32;
            }
            if self.width > 1 {
                if let Some(d) = &self.d {
                    d.feed(&self.e, 0, ok, pos)?;
                }
            }
            if done {
                ds.done = true;
                break;
            }
            // The first token of the next iteration (already chosen `ds.last`) is verified and emitted right in the next step
            ds.st.out += 1;
            emitted += 1;
            ds.st.out_s = base_out_s + t_slice.elapsed().as_secs_f64();
            if ds.stop.contains(&ds.last) || !emit(ds.last, &ds.st) || ds.st.out >= ds.max {
                ds.done = true;
                break;
            }
        }
        if ds.st.out >= 16 {
            self.snap()?;
        }
        ds.st.out_s = base_out_s + t_slice.elapsed().as_secs_f64();
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_tail(&mut self, first: Option<Top>, t0: Instant, mut st: Stats, max: usize, s: &Sampling, stop: &[i32], _seed: &mut u64, emit: &mut dyn FnMut(i32, &Stats) -> bool) -> Res<Stats> {
        st.prompt_s = t0.elapsed().as_secs_f64();
        let Some(first) = first else { return Ok(st) };
        let mut ds = self.decode_init(&first, st, max, s, stop);
        self.decode_slice(&mut ds, s, usize::MAX, &|| false, emit)?;
        Ok(ds.st)
    }
}

fn logit_top(s: &Sampling) -> usize {
    let soft_on = matches!(tightfit_hip::config::var("TIGHTFIT_SOFT").as_deref(), Ok(v) if v != "0" && !v.is_empty());
    let top = if s.temp > 0.0 { s.top_k.max(1) } else { 1 };
    if soft_on {
        top.max(16)
    } else {
        top
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn repeat_finds_the_last_place() {
        let seen = [1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5];
        assert_eq!(super::repeat(&seen, 6, 3), [7, 8, 9]);
        assert!(super::repeat(&seen, 7, 3).is_empty());
        assert!(super::repeat(&[1, 2], 3, 3).is_empty());
    }
}
