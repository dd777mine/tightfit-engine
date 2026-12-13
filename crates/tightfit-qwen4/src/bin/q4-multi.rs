//! [tightfit-engine] Check and measurement of the multi-agent batch.
//! usage: q4-multi <model folder> <text file> <comma-separated agent counts> [prompt tokens] [output tokens]
//! Chats are created on the way. Each agent reads its own piece of text and answers greedily.
//! Compared: an agent alone on the single path (forward), alone on the multi-agent path (forward_multi with one agent)
//! and together with everyone. Time is the median batch pass while all agents answer token by token.
use std::time::Instant;
use tightfit_hip::{
    ck,
    ffi::{tf_prof, tf_prof_report, tf_sync},
    Res,
};
use tightfit_qwen4::{
    draft::{Drafter, Weights},
    engine::Seg,
    files,
    gen::{DecState, Gen, Sampling, Stats},
    heat,
    session::Cache,
    tok::Tok,
    Engine, Head, Opts,
};

/// Margin of the best candidate over the second
fn margin(t: &[(i32, f32)]) -> f32 {
    if t.len() > 1 {
        t[0].1 - t[1].1
    } else {
        f32::INFINITY
    }
}

/// Agent prompt, then a greedy answer token by token; `multi` uses the multi-agent path with one agent
fn alone(e: &mut Engine, j: usize, p: &[i32], g: usize, multi: bool) -> Res<(Vec<i32>, Vec<f32>, f64)> {
    e.activate(j);
    e.reset()?;
    let first = e.prefill(p, 2)?;
    let (mut toks, mut mar) = (vec![first[0].0], vec![margin(&first)]);
    ck(unsafe { tf_sync() })?;
    let t0 = Instant::now();
    for _ in 1..g {
        let t = *toks.last().unwrap();
        let top = if multi { e.forward_multi(&[Seg { slot: j, tokens: &[t], parent: None }], 2)?.remove(0).remove(0) } else { e.forward(&[t], Head::Last, 2, None)?.remove(0) };
        toks.push(top[0].0);
        mar.push(margin(&top));
    }
    Ok((toks, mar, t0.elapsed().as_secs_f64() * 1e3 / (g - 1).max(1) as f64))
}

/// Length of the common beginning and the reference margin where they diverge
fn cmp(a: &[i32], b: &[i32], mar: &[f32]) -> (usize, f32) {
    let same = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    (same, mar.get(same).copied().unwrap_or(f32::NAN))
}

/// All agents answer greedily in batches with the drafter; then each answer is replayed on the single path token by token
fn generate(g: &mut Gen, prompts: &[Vec<i32>], n: usize) -> Res<()> {
    let s = Sampling::default();
    let mut st = Vec::new();
    for (j, p) in prompts.iter().enumerate() {
        g.e.activate(j);
        g.e.reset()?;
        let first = g.read(p, 1, &[], &mut |_| true)?.ok_or("[tightfit-engine] the prompt was not read")?;
        st.push((j, g.decode_init(&first, Stats::default(), n, &s, &[]), s));
    }
    let mut out: Vec<Vec<i32>> = vec![Vec::new(); prompts.len()];
    ck(unsafe { tf_sync() })?;
    let t0 = Instant::now();
    let mut rounds = Vec::new();
    let prof = tightfit_hip::config::var("TIGHTFIT_PROF").is_ok();
    ck(unsafe { tf_prof(prof as i32) })?;
    while st.iter().any(|x| !x.1.done) {
        let mut items: Vec<(usize, &mut DecState, Sampling)> = st.iter_mut().map(|(j, d, s)| (*j, d, *s)).collect();
        let t = Instant::now();
        g.decode_multi(&mut items, &[], &mut |k, tok, _| {
            out[k].push(tok);
            true
        })?;
        rounds.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let dt = t0.elapsed().as_secs_f64();
    if prof {
        ck(unsafe { tf_prof(0) })?;
        // SAFETY: the string lives until the next call
        print!("{}", unsafe { std::ffi::CStr::from_ptr(tf_prof_report()) }.to_string_lossy());
    }
    let total: usize = out.iter().map(Vec::len).sum();
    let (drafted, accepted): (usize, usize) = st.iter().fold((0, 0), |a, x| (a.0 + x.1.st.drafted, a.1 + x.1.st.accepted));
    let draft_s: f64 = st.iter().map(|x| x.1.st.draft_s).sum();
    rounds.sort_by(f64::total_cmp);
    println!(
        "[tightfit-engine] {:2} agents with the drafter: {total} tokens in {dt:.2} s: {:.1} tok/s in total; passes {}, median {:.1} ms, drafter {:.1} ms per pass; proposed {drafted}, accepted {accepted}",
        prompts.len(),
        total as f64 / dt,
        rounds.len(),
        rounds[rounds.len() / 2],
        draft_s * 1e3 / rounds.len() as f64,
    );
    if tightfit_hip::config::var("TIGHTFIT_MDIAG").is_ok() {
        return Ok(());
    }
    let (mut hit, mut all) = (0, 0);
    for (j, p) in prompts.iter().enumerate() {
        g.e.activate(j);
        g.e.reset()?;
        let mut top = g.e.prefill(p, 2)?;
        for &t in out[j].iter().take(n.min(48)) {
            hit += usize::from(top[0].0 == t);
            all += 1;
            top = g.e.forward(&[t], Head::Last, 2, None)?.remove(0);
        }
    }
    println!("[tightfit-engine] {:2} agents: the single path choice matched on {hit} of {all} emitted tokens", prompts.len());
    Ok(())
}

/// Distribution over the head candidates: log probabilities within them (probability outside the list is negligible)
fn logp(t: &[(i32, f32)]) -> Vec<(i32, f64)> {
    let max = f64::from(t[0].1);
    let z = t.iter().map(|x| (f64::from(x.1) - max).exp()).sum::<f64>().ln();
    t.iter().map(|x| (x.0, f64::from(x.1) - max - z)).collect()
}

/// Cost of a batch: each agent gets real text tokens alone (reference) and in a shared batch; NLL, KL and best-token agreement
fn quality(e: &mut Engine, texts: &[&[i32]], counts: &[usize], plen: usize, g: usize) -> Res<()> {
    const TOP: usize = 64;
    let start = |e: &mut Engine, j: usize| -> Res<()> {
        e.activate(j);
        e.reset()?;
        e.prefill(&texts[j][..plen], 2)?;
        Ok(())
    };
    // All agents alone, token by token on the single path
    let single = |e: &mut Engine| -> Res<Vec<Vec<Vec<(i32, f64)>>>> {
        let mut all = Vec::new();
        for (j, x) in texts.iter().enumerate() {
            start(e, j)?;
            let mut v = Vec::with_capacity(g);
            for &t in &x[plen..plen + g] {
                v.push(logp(&e.forward(&[t], Head::Last, TOP, None)?.remove(0)));
            }
            all.push(v);
        }
        Ok(all)
    };
    // The first run over clean memory differs from the following ones (zeros past the end of history there): it does not count
    single(e)?;
    let base = single(e)?;
    // Reference and tested NLL, KL and best-token matches for agent j at step i
    let score = |acc: &mut (f64, f64, f64, usize, usize), j: usize, i: usize, b: &[(i32, f64)]| {
        let a = &base[j][i];
        let floor = b.iter().map(|x| x.1).fold(0.0, f64::min);
        let find = |d: &[(i32, f64)], t: i32, or: f64| d.iter().find(|x| x.0 == t).map_or(or, |x| x.1);
        let next = texts[j][plen + i + 1];
        acc.0 -= find(a, next, a[a.len() - 1].1);
        acc.1 -= find(b, next, floor);
        acc.2 += a.iter().map(|x| x.1.exp() * (x.1 - find(b, x.0, floor))).sum::<f64>();
        acc.3 += usize::from(a[0].0 == b[0].0);
        acc.4 += 1;
    };
    let show = |what: &str, a: (f64, f64, f64, usize, usize)| {
        let n = a.4 as f64;
        println!("[tightfit-engine] quality, {what}: NLL of reference {:.4}, of tested {:.4}; KL {:.5}; same best token {} of {}", a.0 / n, a.1 / n, a.2 / n, a.3, a.4);
    };
    let again = single(e)?;
    let mut acc = Default::default();
    for (j, v) in again.iter().enumerate() {
        for (i, b) in v.iter().enumerate() {
            score(&mut acc, j, i, b);
        }
    }
    show("repeat alone (noise)", acc);
    for &s in counts {
        for j in 0..s {
            start(e, j)?;
        }
        let mut acc = Default::default();
        for i in 0..g {
            let last: Vec<[i32; 1]> = (0..s).map(|j| [texts[j][plen + i]]).collect();
            let segs: Vec<Seg> = (0..s).map(|j| Seg { slot: j, tokens: &last[j], parent: None }).collect();
            for (j, mut r) in e.forward_multi(&segs, TOP)?.into_iter().enumerate() {
                score(&mut acc, j, i, &logp(&r.remove(0)));
            }
        }
        show(&format!("{s:2} agents together"), acc);
    }
    Ok(())
}

/// Make chat `j` active, as the server scheduler does: chat snapshots move together with it
fn enter(g: &mut Gen, snaps: &mut [Vec<tightfit_qwen4::session::Snap>], j: usize) {
    let c = g.e.active();
    if c != j {
        g.swap_snaps(&mut snaps[c]);
        g.e.activate(j);
        g.swap_snaps(&mut snaps[j]);
    }
}

/// Chats 1..: the reference of each, then rounds of "save, close, create, answer" on the same path as the server (cache and drafter)
fn cycle(mut g: Gen, prompts: &[Vec<i32>], n_out: usize) -> Res<()> {
    let n = prompts.len() - 1;
    let prompts: Vec<&[i32]> = prompts.iter().enumerate().map(|(j, p)| &p[..p.len() * (j % 3 + 1) / 3]).collect();
    let s = Sampling { temp: 0.0, ..Default::default() };
    let mut snaps: Vec<Vec<tightfit_qwen4::session::Snap>> = (0..g.e.slots()).map(|_| Vec::new()).collect();
    let answer = |g: &mut Gen, p: &[i32]| -> Res<Vec<i32>> {
        let mut out = Vec::new();
        g.run(p, n_out, &s, &[], &[], &mut |_| true, &mut |t, _| {
            out.push(t);
            true
        })?;
        Ok(out)
    };
    let mut want = vec![Vec::new(); n + 1];
    for j in 1..=n {
        enter(&mut g, &mut snaps, j);
        want[j] = answer(&mut g, prompts[j])?;
        println!("[tightfit-engine] reference of chat {j}: {} prompt tokens", prompts[j].len());
    }
    let mut bad = 0;
    for it in 0..6 * n {
        let j = 1 + (it * 7 + it / n) % n;
        enter(&mut g, &mut snaps, j);
        g.stash()?;
        g.forget();
        enter(&mut g, &mut snaps, 0);
        g.e.close_chat(j)?;
        enter(&mut g, &mut snaps, j);
        let got = answer(&mut g, prompts[j])?;
        let same = got.iter().zip(&want[j]).take_while(|(a, b)| a == b).count();
        println!("[tightfit-engine] round {it:2}: chat {j} closed and created, matched {same}/{}", want[j].len());
        bad += usize::from(same < want[j].len());
    }
    println!("[tightfit-engine] rounds with a mismatch: {bad}");
    Ok(())
}

/// A pass of "s chats by one token" against "s tokens of one chat" on the same history; time and per-kernel profile
fn bench(mut e: Engine, prompts: &[Vec<i32>], counts: &[usize]) -> Res<()> {
    let mut next = Vec::new();
    for (j, p) in prompts.iter().enumerate() {
        e.activate(j);
        e.reset()?;
        next.push(e.prefill(p, 2)?[0].0);
    }
    println!("[tightfit-engine] history of {} tokens read by each of {} chats", prompts[0].len(), prompts.len());
    const WARM: usize = 2;
    const TIMED: usize = 8;
    const PROF: usize = 4;
    for &s in counts {
        for single in [false, true] {
            let mut ms = Vec::new();
            for step in 0..WARM + TIMED + PROF {
                ck(unsafe { tf_prof((step >= WARM + TIMED) as i32) })?;
                ck(unsafe { tf_sync() })?;
                let t = Instant::now();
                if single {
                    e.activate(0);
                    let toks = prompts[0][step * s..(step + 1) * s].to_vec();
                    e.forward(&toks, Head::All, 2, None)?;
                } else {
                    let last: Vec<[i32; 1]> = next[..s].iter().map(|&t| [t]).collect();
                    let segs: Vec<Seg> = (0..s).map(|j| Seg { slot: j, tokens: &last[j], parent: None }).collect();
                    for (j, x) in e.forward_multi(&segs, 2)?.into_iter().enumerate() {
                        next[j] = x[0][0].0;
                    }
                }
                ck(unsafe { tf_sync() })?;
                if (WARM..WARM + TIMED).contains(&step) {
                    ms.push(t.elapsed().as_secs_f64() * 1e3);
                }
            }
            ck(unsafe { tf_prof(0) })?;
            ms.sort_by(f64::total_cmp);
            println!("=== {} {s}: pass {:.1} ms; profile over {PROF} passes", if single { "tokens_of_one_chat" } else { "chats_by_one_token" }, ms[ms.len() / 2]);
            // SAFETY: the string lives until the next call
            print!("{}", unsafe { std::ffi::CStr::from_ptr(tf_prof_report()) }.to_string_lossy());
        }
    }
    Ok(())
}

fn main() -> Res<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        return Err("usage: q4-multi <model> <file> <comma-separated agent counts> [prompt] [output]".into());
    }
    let (m, t) = files(&a[1]);
    let counts: Vec<usize> = a[3].split(',').map(|x| x.parse().expect("number of agents")).collect();
    let plen: usize = a.get(4).map_or(256, |x| x.parse().unwrap());
    let g: usize = a.get(5).map_or(64, |x| x.parse().unwrap());
    let mut o = Opts { ctx: tightfit_hip::config::var("TIGHTFIT_CTX").map_or(8192, |x| x.parse().unwrap()), heat: heat(&a[1]), ..Default::default() };
    // Sixth argument "gen": answers with the drafter through decode_multi and a check of every token against the single path
    let cycle_mode = a.get(6).is_some_and(|x| x == "cycle");
    let gen_mode = a.get(6).is_some_and(|x| x == "gen") || cycle_mode;
    let weights = if gen_mode { Some(Weights::read(&format!("{}/dflash2.safetensors", a[1]), &mut o)?) } else { None };
    let mut e = Engine::open(&m, &t, o)?;
    let smax = *counts.iter().max().unwrap();
    if e.slots() < smax {
        return Err(format!("[tightfit-engine] at most {} agents", e.slots()));
    }
    let tk = Tok::new(&e.g)?;
    let mut toks = tk.encode(&std::fs::read_to_string(&a[2]).map_err(|x| format!("{}: {x}", a[2]))?);
    while toks.len() < plen + smax * 211 {
        toks.extend(toks.clone());
    }
    let prompts: Vec<Vec<i32>> = (0..smax).map(|j| toks[j * 211..j * 211 + plen].to_vec()).collect();
    // Sixth argument "kl": batch quality on real text tokens (agents take pieces 1009 tokens apart)
    if a.get(6).is_some_and(|x| x == "kl") {
        while toks.len() < smax * 1009 + plen + g + 1 {
            toks.extend(toks.clone());
        }
        let texts: Vec<&[i32]> = (0..smax).map(|j| &toks[j * 1009..j * 1009 + plen + g + 1]).collect();
        return quality(&mut e, &texts, &counts, plen, g);
    }
    // Sixth argument "bench"
    if a.get(6).is_some_and(|x| x == "bench") {
        return bench(e, &prompts[..smax], &counts);
    }
    if let Some(w) = weights {
        let d = Drafter::new(&e, w)?;
        let mut gn = Gen { e, d: Some(d), floor: 0.2, width: 8, cache: Cache::new(if cycle_mode { 4_000_000_000 } else { 0 }) };
        if cycle_mode {
            return cycle(gn, &prompts[..smax], g);
        }
        // TIGHTFIT_MDIAG: each agent count twice, with and without the drafter (width 1 turns it off)
        let widths: &[usize] = if tightfit_hip::config::var("TIGHTFIT_MDIAG").is_ok() { &[8, 1] } else { &[8] };
        for &s in &counts {
            for &w in widths {
                gn.width = w;
                println!("[tightfit-engine] branch width {w} ({})", if w >= 8 { "with the drafter" } else { "without the drafter" });
                generate(&mut gn, &prompts[..s], g)?;
            }
        }
        return Ok(());
    }
    if tightfit_hip::config::var("TIGHTFIT_MDIAG").is_ok() {
        // Diagnostics: one prompt for agents 0..4; the same token alone, in a pair and on the single path
        let p = &prompts[0];
        let mut first = 0;
        for j in 0..5 {
            e.activate(j);
            e.reset()?;
            first = e.prefill(p, 2)?[0].0;
        }
        let mut refl: Vec<Vec<f32>> = Vec::new();
        e.activate(3);
        let r3_first = e
            .forward(
                &[first],
                Head::Last,
                3,
                Some(&mut |e: &Engine, _il: usize, n: usize| {
                    refl.push(e.layer_output(n)?);
                    Ok(())
                }),
            )?
            .remove(0);
        let mut got: Vec<Vec<f32>> = Vec::new();
        e.forward_multi_probe(
            &[Seg { slot: 1, tokens: &[first], parent: None }, Seg { slot: 2, tokens: &[first], parent: None }],
            3,
            Some(&mut |e: &Engine, _il: usize, n: usize| {
                got.push(e.layer_output(n)?);
                Ok(())
            }),
        )?;
        for (il, (r, gv)) in refl.iter().zip(&got).enumerate() {
            let d = |o: usize| r.iter().zip(&gv[o..o + r.len()]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            println!("[tightfit-engine] diag layer {il:2}: tile 0 {:.3e}, tile 1 {:.3e}", d(0), d(r.len()));
        }
        if e.slots() >= 16 {
            // 16 agents with one history and one token: tile outputs must be bit-identical to each other
            for j in 0..16 {
                e.activate(j);
                e.reset()?;
                e.prefill(p, 2)?;
            }
            let one = [first];
            let segs: Vec<Seg> = (0..16).map(|j| Seg { slot: j, tokens: &one, parent: None }).collect();
            let r = e.forward_multi(&segs, 5)?;
            let same = r.iter().filter(|x| x[0] == r[0][0]).count();
            println!("[tightfit-engine] diag 16 identical agents: identical outputs {same}/16; tile 0 {:?}", &r[0][0][..3]);
            println!("[tightfit-engine] diag the same step on the single path (batch 1): {:?}", &r3_first[..3]);
        }
        return Ok(());
    }
    // Alone: the single path and the multi-agent path with one agent
    let mut solo = Vec::new();
    let mut times = Vec::new();
    let (mut same_sm, mut all_sm) = (0, 0);
    for j in 0..smax {
        let (ts, ms, t_s) = alone(&mut e, j, &prompts[j], g, false)?;
        let (tm, _, t_m) = alone(&mut e, j, &prompts[j], g, true)?;
        times.push((t_s, t_m));
        let (s, mg) = cmp(&ts, &tm, &ms);
        same_sm += s;
        all_sm += g;
        println!(
            "[tightfit-engine] agent {j:2}: the multi-agent path with one agent matched the single one on {s}/{g}{}",
            if s < g { format!(" (reference margin where they diverge {mg:.3})") } else { String::new() }
        );
        solo.push((tm, ms));
    }
    println!("[tightfit-engine] total for one agent: multi-agent path = single path on {same_sm}/{all_sm} tokens");
    let avg = |f: fn(&(f64, f64)) -> f64| times.iter().map(f).sum::<f64>() / times.len() as f64;
    println!("[tightfit-engine] one agent, answer step: single path {:.1} ms, multi-agent {:.1} ms (mean over agents)", avg(|x| x.0), avg(|x| x.1));
    for &s in &counts {
        for j in 0..s {
            e.activate(j);
            e.reset()?;
        }
        let mut out: Vec<Vec<i32>> = Vec::new();
        for j in 0..s {
            e.activate(j);
            out.push(vec![e.prefill(&prompts[j], 2)?[0].0]);
        }
        let mut ms = Vec::new();
        // Per-kernel profile (TIGHTFIT_PROF=1) on the last 8 passes of the largest agent count
        let prof = tightfit_hip::config::var("TIGHTFIT_PROF").is_ok() && s == smax;
        for step in 1..g {
            ck(unsafe { tf_prof((prof && step + 8 >= g) as i32) })?;
            let last: Vec<[i32; 1]> = out.iter().map(|o| [*o.last().unwrap()]).collect();
            let segs: Vec<Seg> = (0..s).map(|j| Seg { slot: j, tokens: &last[j], parent: None }).collect();
            ck(unsafe { tf_sync() })?;
            let t0 = Instant::now();
            let r = e.forward_multi(&segs, 2)?;
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
            for (j, x) in r.into_iter().enumerate() {
                out[j].push(x[0][0].0);
            }
        }
        let (mut same, mut worst) = (0, (g, 0usize, 0f32));
        for j in 0..s {
            let (k, mg) = cmp(&solo[j].0, &out[j], &solo[j].1);
            same += k;
            if k < worst.0 {
                worst = (k, j, mg);
            }
        }
        if prof {
            ck(unsafe { tf_prof(0) })?;
            // SAFETY: the string lives until the next call
            print!("{}", unsafe { std::ffi::CStr::from_ptr(tf_prof_report()) }.to_string_lossy());
        }
        ms.sort_by(f64::total_cmp);
        let med = ms[ms.len() / 2];
        println!(
            "[tightfit-engine] {s:2} agents together: pass {med:.1} ms (spread {:.1}-{:.1}), {:.1} tok/s for all, {:.1} per agent; same as alone {same}/{} tokens{}",
            ms[0],
            ms[ms.len() - 1],
            s as f64 * 1e3 / med,
            1e3 / med,
            s * g,
            if worst.0 < g { format!(", the first to diverge was agent {} at token {} (reference margin {:.3})", worst.1, worst.0, worst.2) } else { String::new() }
        );
    }
    Ok(())
}
