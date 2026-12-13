//! Qwen4 speed. usage: q4-bench <model folder> prompt <file> <tokens> [repeats]
//!                     q4-bench <model folder> gen <comma-separated prompt files> <output tokens> [batch width] [comma-separated thresholds]
//!                     q4-bench <model folder> nll <file> <tokens before scoring> <how many to score> [file: write it, or compare if it exists]
//!                     q4-bench <model folder> calib <comma-separated calibration files> [4a]
//! TIGHTFIT_PROF=1: per-kernel profile, TIGHTFIT_RAW=1: prompt without the chat template, TIGHTFIT_HEAT_OUT=<file>: accumulate expert frequencies
use std::{
    io::{BufReader, BufWriter, Read, Write},
    time::Instant,
};
use tightfit_hip::{
    ck,
    ffi::{tf_prof, tf_prof_report},
    Res,
};
use tightfit_qwen4::{
    chat,
    draft::{Drafter, Weights},
    engine::from_half,
    files,
    gen::{Gen, Sampling},
    heat,
    store::{cache_path, DenseMode},
    tok::{self, Tok},
    Engine, Head, Opts,
};

fn report() {
    // SAFETY: the string lives until the next call
    print!("{}", unsafe { std::ffi::CStr::from_ptr(tf_prof_report()) }.to_string_lossy());
}
fn main() -> Res<()> {
    let a: Vec<String> = std::env::args().collect();
    let env = |k: &str| tightfit_hip::config::var(k).ok();
    let num = |i: usize, d: f64| a.get(i).map_or(d, |x| x.parse().expect("number"));
    let (m, t) = files(&a[1]);
    if a.get(2).map(String::as_str) == Some("calib") {
        let mode = match a.get(4).map(String::as_str) {
            Some("4a") | None => DenseMode::Q4A,
            Some(x) => return Err(format!("[tightfit-engine] unknown calib mode: {x}")),
        };
        let out = cache_path(&m, mode).ok_or("[tightfit-engine] could not determine the cache path")?;
        return Engine::build_dense_cache(&m, &t, &out, mode, heat(&a[1]).as_deref(), tightfit_hip::zone::fast_budget_bytes(), a.get(3).map(String::as_str));
    }
    let t0 = Instant::now();
    let mut o = Opts { ctx: env("TIGHTFIT_CTX").map_or(8192, |x| x.parse().unwrap()), heat: heat(&a[1]), ..Default::default() };
    if a.get(2).map(String::as_str) == Some("nll") {
        o.full_head = true;
    }
    let w = if a[2] == "gen" && env("TIGHTFIT_NODRAFT").is_none() { Some(Weights::read(&format!("{}/dflash2.safetensors", a[1]), &mut o)?) } else { None };
    let mut e = Engine::open(&m, &t, o)?;
    let tk = Tok::new(&e.g)?;
    let (f, s) = e.memory()?;
    let (dp, dm, dro, dout) = e.st.pass_dense_bytes();
    println!(
        "[tightfit-engine] loaded in {:.1} s; experts in the fast zone {:.1} %, buffers {:.2} + {:.2} GB, read {f:.1} / {s:.1} GB/s",
        t0.elapsed().as_secs_f64(),
        e.st.hot * 100.0,
        e.st.fast.len() as f64 / 1e9,
        e.st.slow.as_ref().map_or(0, |b| b.len()) as f64 / 1e9
    );
    println!(
        "[tightfit-engine] matrices per pass: projections {:.1} MB + mixers {:.1} MB + router/index {:.1} MB + coarse output {:.1} MB",
        dp as f64 / 1e6,
        dm as f64 / 1e6,
        dro as f64 / 1e6,
        dout as f64 / 1e6
    );
    let texts: Vec<String> = a[3].split(',').map(|p| std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))).collect::<Res<_>>()?;
    let text = &texts[0];
    let prof = env("TIGHTFIT_PROF").is_some();
    if a[2] == "prompt" {
        let n = num(4, 1024.0) as usize;
        let mut toks = tk.encode(text);
        while toks.len() < n {
            toks.extend(toks.clone());
        }
        toks.truncate(n);
        let mut v = Vec::new();
        for r in 0..num(5, 5.0) as usize + 1 {
            e.reset()?;
            ck(unsafe { tf_prof((prof && r > 0) as i32) })?;
            let t = Instant::now();
            e.prefill(&toks, 1)?;
            if r > 0 {
                v.push(n as f64 / t.elapsed().as_secs_f64());
            }
        }
        if prof {
            report();
        }
        v.sort_by(f64::total_cmp);
        println!("[tightfit-engine] prompt {n}: median {:.1} tok/s, from {:.1} to {:.1}", v[v.len() / 2], v[0], v[v.len() - 1]);
        return Ok(());
    }
    if a[2] == "pass" {
        // [tightfit-engine] Time of one pass as a function of the token count n after context `from`.
        // usage: q4-bench <model> pass <file> <comma-separated contexts> <comma-separated n> [repeats] [m]
        let froms: Vec<usize> = a[4].split(',').map(|x| x.parse().expect("context")).collect();
        let ns: Vec<usize> = a[5].split(',').map(|x| x.parse().expect("n")).collect();
        let reps = num(6, 5.0) as usize;
        let m0 = num(7, 4.0) as usize;
        let mut toks = tk.encode(text);
        let need = froms.iter().max().unwrap() + ns.iter().max().unwrap();
        while toks.len() < need {
            toks.extend(toks.clone());
        }
        for &from in &froms {
            e.reset()?;
            e.prefill(&toks[..from], 1)?;
            for &n in &ns {
                let heads: &[(Head, &str)] = if n <= 16 { &[(Head::None, "none"), (Head::All, "all")] } else { &[(Head::None, "none"), (Head::Last, "last")] };
                for &(hd, hn) in heads {
                    let mut v = Vec::new();
                    for r in 0..reps + 1 {
                        e.bench_rewind(from, m0);
                        ck(unsafe { tf_prof((prof && r == reps) as i32) })?;
                        let t = Instant::now();
                        e.forward(&toks[from..from + n], hd, 8, None)?;
                        ck(unsafe { tightfit_hip::ffi::tf_sync() })?;
                        if r > 0 {
                            v.push(t.elapsed().as_secs_f64() * 1e3);
                        }
                        if prof && r == reps {
                            println!("[tightfit-engine] profile: context {from}, n {n}, head {hn}");
                            report();
                            ck(unsafe { tf_prof(0) })?;
                        }
                    }
                    v.sort_by(f64::total_cmp);
                    println!(
                        "[tightfit-engine] pass ctx={from} n={n} head={hn}: median {:.2} ms (from {:.2} to {:.2}), {:.1} tok/s",
                        v[v.len() / 2],
                        v[0],
                        v[v.len() - 1],
                        n as f64 * 1e3 / v[v.len() / 2]
                    );
                }
            }
        }
        return Ok(());
    }
    if a[2] == "nll" {
        let (from, cnt) = (num(4, 4096.0) as usize, num(5, 1024.0) as usize / 16 * 16);
        let t = tk.encode(text);
        if t.len() <= from + cnt {
            return Err(format!("[tightfit-engine] the text has only {} tokens", t.len()));
        }
        let t0 = Instant::now();
        e.prefill(&t[..from], 1)?;
        println!("[tightfit-engine] read {from} in {:.1} s ({:.1} tok/s)", t0.elapsed().as_secs_f64(), from as f64 / t0.elapsed().as_secs_f64());
        // Per token: index of the best one, probability of the correct one (nll) and log probability of the best one
        let kl_path = env("TIGHTFIT_KL_FILE");
        let kl_write = kl_path.as_ref().is_some_and(|p| !std::path::Path::new(p).exists());
        let mut kl_w = if kl_write { Some(BufWriter::new(std::fs::File::create(kl_path.as_ref().unwrap()).map_err(|e| e.to_string())?)) } else { None };
        let mut kl_r = if let Some(path) = kl_path.as_ref().filter(|_| !kl_write) { Some(BufReader::new(std::fs::File::open(path).map_err(|e| e.to_string())?)) } else { None };
        let (mut nll, mut kl_sum, mut rows) = (0f64, 0f64, Vec::new());
        let mut ref_raw = if kl_r.is_some() { vec![0u8; 248320 * 2] } else { Vec::new() };
        for c in (from..from + cnt).step_by(16) {
            e.forward(&t[c..c + 16], Head::All, 1, None)?;
            let mut raw = vec![0u8; 16 * 248320 * 2];
            e.st.fast.read(e.logits_buffers().1, &mut raw)?;
            if let Some(w) = kl_w.as_mut() {
                w.write_all(&raw).map_err(|e| e.to_string())?;
            }
            for (i, chunk) in raw.chunks_exact(248320 * 2).enumerate() {
                let l: Vec<f32> = chunk.chunks_exact(2).map(|b| from_half(u16::from_le_bytes([b[0], b[1]]))).collect();
                let best = (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap();
                let z: f64 = l.iter().map(|x| ((x - l[best]) as f64 / 32.0).exp()).sum();
                let log_z = z.ln();
                let p = |k: usize| (l[k] - l[best]) as f64 / 32.0 - log_z;
                nll -= p(t[c + i + 1] as usize);
                rows.push((best as i32, p(t[c + i + 1] as usize) as f32, p(best) as f32));
                if let Some(r) = kl_r.as_mut() {
                    r.read_exact(&mut ref_raw).map_err(|e| e.to_string())?;
                    let lr: Vec<f32> = ref_raw.chunks_exact(2).map(|b| from_half(u16::from_le_bytes([b[0], b[1]]))).collect();
                    let best_r = (0..lr.len()).max_by(|&a, &b| lr[a].total_cmp(&lr[b])).unwrap();
                    let zr: f64 = lr.iter().map(|x| ((x - lr[best_r]) as f64 / 32.0).exp()).sum();
                    let lzr = zr.ln();
                    let mut kl = 0.0f64;
                    for v in 0..248320 {
                        let log_pr = (lr[v] - lr[best_r]) as f64 / 32.0 - lzr;
                        let pr = log_pr.exp();
                        let log_pn = (l[v] - l[best]) as f64 / 32.0 - log_z;
                        kl += pr * (log_pr - log_pn);
                    }
                    kl_sum += kl;
                }
            }
        }
        if let Some(mut w) = kl_w {
            w.flush().map_err(|e| e.to_string())?;
        }
        println!("[tightfit-engine] nll {:.4} over {cnt} tokens after {from}", nll / cnt as f64);
        if kl_r.is_some() {
            println!("[tightfit-engine] KL(ref || cur) = {:.5}", kl_sum / cnt as f64);
        }
        let Some(path) = a.get(6) else { return Ok(()) };
        if let Ok(b) = std::fs::read(path) {
            let old: Vec<(i32, f32, f32)> =
                b.chunks_exact(12).map(|c| (i32::from_le_bytes(c[..4].try_into().unwrap()), f32::from_le_bytes(c[4..8].try_into().unwrap()), f32::from_le_bytes(c[8..].try_into().unwrap()))).collect();
            let same = old.iter().zip(&rows).filter(|(a, b)| a.0 == b.0).count();
            let d: f64 = old.iter().zip(&rows).map(|(a, b)| (a.1 - b.1).abs() as f64).sum::<f64>() / cnt as f64;
            println!(
                "[tightfit-engine] against {path}: nll {:.4}, same best token {same} of {cnt} ({:.2} %), mean log shift {d:.4}",
                -old.iter().map(|x| x.1 as f64).sum::<f64>() / cnt as f64,
                100.0 * same as f64 / cnt as f64
            );
        } else {
            std::fs::write(path, rows.iter().flat_map(|r| [r.0.to_le_bytes(), r.1.to_le_bytes(), r.2.to_le_bytes()].concat()).collect::<Vec<_>>()).map_err(|e| e.to_string())?;
        }
        return Ok(());
    }
    if let Some(path) = env("TIGHTFIT_HEAT_OUT") {
        let mut h = heat(&a[1]).unwrap_or(vec![0; 40 * 256]);
        for c in tk.encode(text).chunks(1024) {
            if e.pos() + c.len() > e.ctx {
                e.reset()?;
            }
            e.forward(
                c,
                Head::None,
                1,
                Some(&mut |e, il, n| {
                    let ids = e.expert_ids(n)?;
                    if env("TIGHTFIT_EXTREMES").is_some() {
                        println!("layer {il}: {:?}", e.extremes(n)?);
                    }
                    if let Some(i) = ids.iter().position(|x| !(0..256).contains(x)) {
                        return Err(format!(
                            "[tightfit-engine] layer {il}, token {} from position {}: expert number {}, bad ones {}",
                            i / 8,
                            e.pos(),
                            ids[i],
                            ids.iter().filter(|x| !(0..256).contains(*x)).count()
                        ));
                    }
                    for x in ids {
                        h[il * 256 + x as usize] += 1;
                    }
                    Ok(())
                }),
            )?;
        }
        return std::fs::write(path, h.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).map_err(|e| e.to_string());
    }
    let d = w.map(|w| Drafter::new(&e, w)).transpose()?;
    let floors: Vec<f32> = a.get(6).map_or("0.2", |x| x).split(',').map(|x| x.parse().expect("threshold")).collect();
    let mut g = Gen { e, d, floor: floors[0], width: num(5, 8.0) as usize, cache: Default::default() };
    let s = Sampling { temp: env("TIGHTFIT_TEMP").map_or(0.0, |x| x.parse().unwrap()), ..Default::default() };
    let ask = |t: &str| if env("TIGHTFIT_RAW").is_some() { tk.encode(t) } else { chat::prompt(&tk, &[chat::Msg::new("user", t)], &env("TIGHTFIT_EFFORT").unwrap_or("low".into()), &[]).0 };
    g.run(&ask(text), 8, &s, &[], &[], &mut |_| true, &mut |_, _| true)?;
    ck(unsafe { tf_prof(prof as i32) })?;
    for (path, text) in a[3].split(',').zip(&texts) {
        for &f in &floors {
            g.floor = f;
            g.e.reset()?;
            let mut out = Vec::new();
            let st = g.run(&ask(text), num(4, 128.0) as usize, &s, &[tok::IM_END, tok::EOT], &[], &mut |_| true, &mut |t, _| {
                out.push(t);
                true
            })?;
            if prof {
                report();
            }
            if env("TIGHTFIT_DEBUG").is_some() {
                println!("{out:?}");
            }
            if floors.len() == 1 {
                println!("{}", tk.decode(&out));
            }
            println!(
                "[tightfit-engine] {path}, threshold {f}: prompt {} in {:.2} s ({:.1} tok/s); output {} in {:.2} s: {:.1} tok/s",
                st.prompt,
                st.prompt_s,
                st.prompt as f64 / st.prompt_s,
                st.out,
                st.out_s,
                st.out as f64 / st.out_s
            );
            println!(
                "[tightfit-engine]   passes {}, tokens per pass {:.2}, proposed {}, accepted {} ({:.0} %), drafter {:.1} ms, main model {:.1} ms per pass",
                st.steps,
                st.out as f64 / st.steps.max(1) as f64,
                st.drafted,
                st.accepted,
                100.0 * st.accepted as f64 / st.drafted.max(1) as f64,
                st.draft_s * 1e3 / st.steps.max(1) as f64,
                (st.out_s - st.draft_s) * 1e3 / st.steps.max(1) as f64
            );
            if let Some(ref tr) = g.e.traffic_bytes {
                let (bytes, passes) = *tr.borrow();
                if passes > 0 {
                    let per_pass = bytes as f64 / passes as f64;
                    let main_s = (st.out_s - st.draft_s) / st.steps.max(1) as f64;
                    println!("[tightfit-engine]   main model traffic: {:.3} GB/pass ({:.1} GB/s at {:.1} ms/pass)", per_pass / 1e9, per_pass / 1e9 / main_s, main_s * 1e3);
                }
                *tr.borrow_mut() = (0, 0);
            }
        }
    }
    Ok(())
}
