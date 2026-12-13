//! Comparison with the llama.cpp reference: residual difference after each layer and greedy tokens.
//! usage: q4-check <model folder> <layers.inkd> <greedy.inkd>
use std::collections::HashMap;
use tightfit_hip::Res;
use tightfit_qwen4::{
    draft::{Drafter, Weights},
    files,
    gen::{Gen, Sampling},
    heat,
    session::Cache,
    tok::Tok,
    Engine, Head, Opts,
};
use tightfit_ref::{Data, Record};

fn f(r: &Record) -> &[f32] {
    if let Data::F32(v) = &r.data {
        v
    } else {
        panic!("{}: expected f32", r.name)
    }
}
fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        d += (*x as f64 - *y as f64).powi(2);
        n += (*y as f64).powi(2);
    }
    (d / n.max(1e-30)).sqrt()
}

fn main() -> Res<()> {
    let a: Vec<String> = std::env::args().collect();
    if tightfit_hip::config::var("TIGHTFIT_SAMPLE_CHECK").is_ok() {
        return check_sampling(&a[1]);
    }
    if tightfit_hip::config::var("TIGHTFIT_TAP_CHECK").is_ok() {
        return check_tap(&a[1], &a[3]);
    }
    if tightfit_hip::config::var("TIGHTFIT_SOFT_CHECK").is_ok() {
        return check_soft(&a[1], &a[2]);
    }
    let (m, t) = files(&a[1]);
    let refs = tightfit_ref::read(&a[2]).map_err(|e| e.to_string())?;
    let t0 = std::time::Instant::now();
    let mut e = Engine::open(&m, &t, Opts { ctx: 4096, heat: heat(&a[1]), ..Default::default() })?;
    println!("[tightfit-engine] loaded in {:.1} s; experts in the fast zone {:.1} %, {:.2} GB was free", t0.elapsed().as_secs_f64(), e.st.hot * 100.0, e.st.free_fast);
    let toks = refs.iter().find(|r| r.name == "tokens").unwrap().i32().to_vec();
    let get = |n: &str| refs.iter().find(|r| r.step == 0 && r.name == n);
    println!("prompt {} tokens", toks.len());
    let tops = e.forward(
        &toks,
        Head::Last,
        10,
        Some(&mut |e, il, n| {
            let ex = get(&format!("ffn_moe_topk-{il}")).map(|r| {
                let (mine, want) = (e.expert_ids(n).unwrap(), r.i32());
                let hit = mine.chunks(8).zip(want.chunks(8)).map(|(a, b)| a.iter().filter(|x| b.contains(x)).count()).sum::<usize>();
                hit as f64 / want.len() as f64 * 100.0
            });
            if let Some(r) = get(&format!("l_last-{il}")) {
                println!("layer {il:2}: residual {:.2e}, experts {:.1} %", rel(&e.layer_output(n)?, f(r)), ex.unwrap_or(0.0));
            }
            Ok(())
        }),
    )?;
    println!("best: {:?}", &tops[0][..5]);
    let gr = tightfit_ref::read(&a[3]).map_err(|e| e.to_string())?;
    let find = |n: &str| gr.iter().find(|r| r.name == n).unwrap();
    let (gen, ids, lg) = (find("greedy_tokens").i32(), find("greedy_top_ids").i32(), f(find("greedy_top_logits")));
    println!("reference: {:?}", (0..5).map(|i| (ids[i], lg[i])).collect::<Vec<_>>());
    let text = gr.iter().find(|r| r.name == "tokens").unwrap().i32();
    e.reset()?;
    let (mut hit, mut tops) = (0, vec![e.prefill(text, 10)?]);
    // One reference token at a time: the next token is compared
    for (i, &g) in gen.iter().enumerate() {
        let ok = tops[0][0].0 == g;
        hit += ok as usize;
        if !ok {
            println!("  step {i}: ours {:?}, reference {:?}", &tops[0][..2], [(ids[i * 10], lg[i * 10]), (ids[i * 10 + 1], lg[i * 10 + 1])]);
        }
        tops = e.forward(&[g], Head::Last, 10, None)?;
    }
    println!("[tightfit-engine] next token one at a time: {hit} of {}", gen.len());
    // Batches of 8 with rollback: read 8, accept 5, reread the rest
    e.reset()?;
    let first = e.prefill(text, 10)?;
    let (mut hit, mut i) = ((first[0].0 == gen[0]) as usize, 0);
    while i + 8 < gen.len() {
        let t = e.forward(&gen[i..i + 8], Head::All, 10, None)?;
        e.rollback(3);
        hit += (0..5).filter(|&j| t[j][0].0 == gen[i + j + 1]).count();
        i += 5;
    }
    println!("[tightfit-engine] batches of 8 with rollback by 3: {hit} of {}", i + 1);
    if tightfit_hip::config::var("TIGHTFIT_TREE_CHECK").is_ok() {
        check_tree(e, text, &a[1])?;
    }
    Ok(())
}

/// Taking features for the drafter must not change the model output: logits with and without features are bit-exact.
/// The same batches in both runs: a long prompt, one token at a time, 8 at a time with rollback.
fn check_tap(dir: &str, greedy: &str) -> Res<()> {
    let (m, t) = files(dir);
    let gr = tightfit_ref::read(greedy).map_err(|e| e.to_string())?;
    let find = |n: &str| gr.iter().find(|r| r.name == n).unwrap().i32().to_vec();
    let (text, gen) = (find("tokens"), find("greedy_tokens"));
    let long: Vec<i32> = text.iter().cycle().take(700).chain(&text).copied().collect();
    let run = |taps: bool| -> Res<Vec<(i32, u32)>> {
        let mut o = Opts { ctx: 4096, heat: heat(dir), ..Default::default() };
        if taps {
            Weights::read(&format!("{dir}/dflash2.safetensors"), &mut o)?;
            assert!(!o.tap_layers.is_empty(), "features were not enabled");
        }
        let mut e = Engine::open(&m, &t, o)?;
        let mut tops = vec![e.prefill(&long, 10)?];
        for &g in &gen[..24] {
            tops.extend(e.forward(&[g], Head::Last, 10, None)?);
        }
        for c in gen[24..64].chunks(8) {
            tops.extend(e.forward(c, Head::All, 10, None)?);
            e.rollback(3);
        }
        Ok(tops.iter().flatten().map(|&(i, l)| (i, l.to_bits())).collect())
    };
    let (off, on) = (run(false)?, run(true)?);
    let diff = off.iter().zip(&on).filter(|(a, b)| a != b).count();
    println!("[tightfit-engine] drafter features do not change the output: {diff} of {} values differ", off.len());
    assert!(off.len() == on.len() && diff == 0, "taking features changed the output");
    Ok(())
}

fn check_branch(e: &mut Engine, prefix: &[i32], junk_n: usize, label: &str) -> Res<()> {
    // Reference: 4 sequential steps (W=2) + 20 tokens (stream pos..pos+24)
    e.reset()?;
    let p0 = e.prefill(prefix, 10)?;
    let mut seq = vec![p0[0].0];
    let mut seq_tops = vec![p0];
    for _ in 0..24 {
        let t = e.forward(&[*seq.last().unwrap()], Head::Last, 10, None)?;
        seq.push(t[0][0].0);
        seq_tops.push(t[0].clone());
    }
    // Linear batch of the same width n=4+junk_n + rollback
    let n = 4 + junk_n;
    let mut lin = vec![seq[0], seq[1], seq[2], seq[3]];
    lin.resize(n, 11);
    e.reset()?;
    let _ = e.prefill(prefix, 10)?;
    let lt = e.forward(&lin, Head::All, 10, None)?;
    e.rollback(junk_n);
    let mut lin_post = Vec::with_capacity(20);
    for j in 0..20 {
        lin_post.push(e.forward(&[seq[4 + j]], Head::Last, 10, None)?[0].clone());
    }

    // Branching tree of 7 (k_lscan_tree<8>) or 11 (k_lscan_tree<16>) nodes with a non-contiguous accept
    let (nodes, parent, accept): (Vec<i32>, Vec<i32>, [usize; 4]) = if n <= 8 {
        (vec![seq[0], 11, seq[1], 22, seq[2], 33, seq[3]], vec![-1, 0, 0, 2, 2, 0, 4], [0, 2, 4, 6])
    } else {
        (vec![seq[0], 11, 22, seq[1], 33, 44, seq[2], 55, seq[3], 66, 77], vec![-1, 0, 1, 0, 3, 3, 3, 0, 6, 6, 8], [0, 3, 6, 8])
    };
    e.reset()?;
    let b0 = e.prefill(prefix, 10)?;
    assert_eq!(b0[0].0, seq[0], "{label}: prefill mismatch");
    let bt = e.forward_tree(&nodes, Some(&parent), None, Head::All, 10, None)?;
    e.commit_tree(nodes.len(), &accept, true)?;
    let (mut hit_seq, mut hit_lin, mut max_d_seq, mut max_d_lin) = (0usize, 0usize, 0.0f32, 0.0f32);
    for (j, &idx) in accept.iter().enumerate() {
        hit_seq += usize::from(bt[idx][0].0 == seq_tops[j + 1][0].0);
        hit_lin += usize::from(bt[idx][0].0 == lt[j][0].0);
        max_d_seq = max_d_seq.max((bt[idx][0].1 - seq_tops[j + 1][0].1).abs());
        max_d_lin = max_d_lin.max((bt[idx][0].1 - lt[j][0].1).abs());
    }
    for j in 0..20 {
        let gt = &e.forward(&[seq[4 + j]], Head::Last, 10, None)?[0];
        let (gs, gl) = (&seq_tops[5 + j], &lin_post[j]);
        hit_seq += usize::from(gt[0].0 == gs[0].0);
        hit_lin += usize::from(gt[0].0 == gl[0].0);
        max_d_seq = max_d_seq.max((gt[0].1 - gs[0].1).abs());
        max_d_lin = max_d_lin.max((gt[0].1 - gl[0].1).abs());
    }
    println!("[tightfit-engine] tree {label} (n={n}): vs lin={hit_lin}/24 (max_d={max_d_lin:.4}), vs seq={hit_seq}/24 (max_d={max_d_seq:.4})");
    assert!(hit_lin >= 22 && hit_seq >= 22, "{label}: too few matches ({hit_lin}, {hit_seq})");
    Ok(())
}

fn check_tree(mut e: Engine, base: &[i32], dir: &str) -> Res<()> {
    check_branch(&mut e, base, 3, "W8 pos<2048")?;
    let mut long_p = Vec::with_capacity(2063);
    while long_p.len() < 2063 {
        long_p.extend_from_slice(base);
    }
    long_p.truncate(2063);
    check_branch(&mut e, &long_p, 7, "W16 pos>2048")?;
    let dp = format!("{dir}/dflash2.safetensors");
    if !std::path::Path::new(&dp).exists() {
        return Ok(());
    }
    drop(e);
    let (m, t) = files(dir);
    let mut o = Opts { ctx: 4096, heat: heat(dir), ..Default::default() };
    let w = Weights::read(&dp, &mut o)?;
    let de = Engine::open(&m, &t, o)?;
    let d = Drafter::new(&de, w)?;
    let s = Sampling::default();
    let run_mode = |g: &mut Gen, tree: &str, max_n: &str| -> Res<Vec<i32>> {
        std::env::set_var("TIGHTFIT_TREE", tree);
        std::env::set_var("TIGHTFIT_TREE_MAX", max_n);
        std::env::remove_var("TIGHTFIT_SOFT");
        g.e.reset()?;
        let mut out = Vec::new();
        g.run(base, 64, &s, &[], &[], &mut |_| true, &mut |tok, _| {
            out.push(tok);
            true
        })?;
        Ok(out)
    };
    let mut g_no = Gen { e: de, d: None, floor: 0.2, width: 8, cache: Default::default() };
    let r_no = run_mode(&mut g_no, "0", "8")?;
    g_no.d = Some(d);
    let r_lin = run_mode(&mut g_no, "0", "8")?;
    let r_t8 = run_mode(&mut g_no, "1", "8")?;
    let r_t16 = run_mode(&mut g_no, "1", "16")?;
    let same = |a: &[i32], b: &[i32]| a.iter().zip(b).filter(|(x, y)| x == y).count();
    println!("[tightfit-engine] greedy gen (64): LIN={} TREE8={} TREE16={} / 64 vs NODRAFT; TREE8 vs LIN={}/64", same(&r_lin, &r_no), same(&r_t8, &r_no), same(&r_t16, &r_no), same(&r_t8, &r_lin));
    Ok(())
}

fn check_sampling(dir: &str) -> Res<()> {
    let (m, t) = files(dir);
    let mut o = Opts { ctx: 4096, heat: heat(dir), ..Default::default() };
    let w = Weights::read(&format!("{dir}/dflash2.safetensors"), &mut o)?;
    let e = Engine::open(&m, &t, o)?;
    let tk = Tok::new(&e.g)?;
    let prompt = tk.encode("def solve(xs):\n    # sort and return ");
    let mark = [prompt.len() - 1];
    let mut d_slot = Some(Drafter::new(&e, w)?);
    let mut g = Gen { e, d: None, floor: 0.2, width: 8, cache: Cache::new(1 << 28) };
    let n_samp: usize = tightfit_hip::config::var("TIGHTFIT_N_SAMP").ok().and_then(|x| x.parse().ok()).unwrap_or(500);
    let draw = |g: &mut Gen, temp: f32, use_draft: bool, base_seed: u64| -> Res<(Vec<i32>, Vec<i32>)> {
        let (mut t1, mut t2) = (Vec::with_capacity(n_samp), Vec::with_capacity(n_samp));
        g.width = if use_draft { 8 } else { 1 };
        for i in 0..n_samp {
            let mut toks = Vec::with_capacity(3);
            let s = Sampling { temp, seed: base_seed + i as u64 * 131 + 1, ..Default::default() };
            let _ = g.run(&prompt, 3, &s, &[], &mark, &mut |_| true, &mut |tok, _| {
                toks.push(tok);
                true
            })?;
            t1.push(toks[1]);
            t2.push(toks[2]);
        }
        Ok((t1, t2))
    };
    let stats = |a: &[i32], b: &[i32]| -> (f64, f64, usize, usize) {
        let mut keys: Vec<i32> = a.iter().chain(b).copied().collect();
        keys.sort_unstable();
        keys.dedup();
        let (mut ca, mut cb) = (HashMap::<i32, usize>::new(), HashMap::<i32, usize>::new());
        for &x in a {
            *ca.entry(x).or_default() += 1;
        }
        for &x in b {
            *cb.entry(x).or_default() += 1;
        }
        let n = a.len() as f64;
        let tvd = 0.5 * keys.iter().map(|k| ((*ca.get(k).unwrap_or(&0) as f64) - (*cb.get(k).unwrap_or(&0) as f64)).abs() / n).sum::<f64>();
        let max_d = keys.iter().map(|k| ((*ca.get(k).unwrap_or(&0) as f64) - (*cb.get(k).unwrap_or(&0) as f64)).abs() / n).fold(0.0f64, f64::max);
        let mut chi2 = 0.0f64;
        let mut dof = 0usize;
        for k in &keys {
            let (xa, xb) = (*ca.get(k).unwrap_or(&0) as f64, *cb.get(k).unwrap_or(&0) as f64);
            if xa + xb >= 10.0 {
                chi2 += (xa - xb).powi(2) / (xa + xb);
                dof += 1;
            }
        }
        (tvd, max_d, chi2.round() as usize, dof.saturating_sub(1).max(1))
    };
    let temps: Vec<f32> = tightfit_hip::config::var("TIGHTFIT_CHECK_TEMP").ok().map_or_else(|| vec![0.7, 1.0], |s| vec![s.parse().unwrap()]);
    for temp in temps {
        g.forget();
        g.e.reset()?;
        let (ra1, ra2) = draw(&mut g, temp, false, 10)?;
        let (rb1, rb2) = draw(&mut g, temp, false, 100_000)?;
        g.forget();
        g.e.reset()?;
        g.d = d_slot.take();
        let (s1, s2) = draw(&mut g, temp, true, 200_000)?;
        d_slot = g.d.take();
        let (tc1, mc1, xc1, dc1) = stats(&ra1, &rb1);
        let (ts1, ms1, xs1, ds1) = stats(&ra1, &s1);
        let (tc2, _, xc2, dc2) = stats(&ra2, &rb2);
        let (ts2, _, xs2, ds2) = stats(&ra2, &s2);
        println!("[tightfit-engine] T={temp:.1} N={n_samp} pos1: ctrl TVD={tc1:.4} max={mc1:.4} chi2={xc1}/{dc1} | SpecTree TVD={ts1:.4} max={ms1:.4} chi2={xs1}/{ds1}");
        println!("[tightfit-engine] T={temp:.1} N={n_samp} pos2: ctrl TVD={tc2:.4} chi2={xc2}/{dc2} | SpecTree TVD={ts2:.4} chi2={xs2}/{ds2}");
    }
    Ok(())
}

fn check_soft(dir: &str, greedy_path: &str) -> Res<()> {
    let gr = tightfit_ref::read(greedy_path).map_err(|e| e.to_string())?;
    let text = gr.iter().find(|r| r.name == "tokens").unwrap().i32();
    let gen = gr.iter().find(|r| r.name == "greedy_tokens").unwrap().i32();
    let (m, t) = files(dir);
    let mut o = Opts { ctx: 4096, heat: heat(dir), ..Default::default() };
    let w = Weights::read(&format!("{dir}/dflash2.safetensors"), &mut o)?;
    let mut e = Engine::open(&m, &t, o)?;
    let d = Drafter::new(&e, w)?;
    let first = e.prefill(text, 16)?;
    d.feed(&e, 0, text.len(), 0)?;
    let mut rows = Vec::with_capacity(gen.len());
    rows.push((first, Vec::new(), gen[0]));
    let mut seed = 1u64;
    for i in 0..gen.len() - 1 {
        let pos = e.pos();
        d.propose_submit(&e, gen[i], pos, 8)?;
        let tree = d.propose_tree(&e, gen[i], 8, 16, 0.2, 0.0, &mut seed)?;
        let ch0: Vec<i32> = tree.children[0].iter().map(|&c| tree.tokens[c]).collect();
        let top = e.forward(&[gen[i]], Head::Last, 16, None)?.into_iter().next().unwrap();
        d.feed(&e, 0, 1, pos)?;
        rows.push((top, ch0, gen[i + 1]));
    }
    drop(e);
    for soft in [0.0f32, 0.80, 0.65, 0.50] {
        let (mut hit_ref, mut same_g, mut ov, mut dnll) = (0usize, 0usize, 0usize, 0.0f64);
        for (top, ch0, rtok) in &rows {
            let exps: Vec<f32> = top.iter().map(|x| (x.1 - top[0].1).exp()).collect();
            let sum: f32 = exps.iter().sum::<f32>().max(1e-30);
            let p0 = exps[0] / sum;
            let mut chosen = (top[0].0, p0);
            if soft > 0.0 && !ch0.contains(&top[0].0) {
                let mut best: Option<(i32, f32)> = None;
                for &tok in ch0 {
                    if let Some(idx) = top.iter().position(|x| x.0 == tok) {
                        let pv = exps[idx] / sum;
                        if pv / p0 >= soft && pv >= 0.15 && best.is_none_or(|(_, bp)| pv > bp) {
                            best = Some((tok, pv));
                        }
                    }
                }
                if let Some((tok, pv)) = best {
                    chosen = (tok, pv);
                    ov += 1;
                }
            }
            if chosen.0 == *rtok {
                hit_ref += 1;
            }
            if chosen.0 == top[0].0 {
                same_g += 1;
            }
            dnll += ((p0 / chosen.1).max(1.0) as f64).ln();
        }
        let n = rows.len() as f64;
        println!(
            "[tightfit-engine] TIGHTFIT_SOFT={soft:.2}: q4-check {hit_ref}/{} ({:.2}%), top-1 vs greedy {same_g}/{} ({:.2}%), overrides {ov}, mean ΔNLL/KL={:.5}",
            rows.len(),
            100.0 * hit_ref as f64 / n,
            rows.len(),
            100.0 * same_g as f64 / n,
            dnll / n
        );
    }
    Ok(())
}
