//! Comparison of two dumps: relative L2 error for every tensor type, by pass and step.
//! usage: ref-compare <reference.inkd> <candidate.inkd>
use std::collections::{BTreeMap, HashMap};
use tightfit_ref::{read, slot_to_layer, Data, Record};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() == 3, "usage: ref-compare <reference> <candidate>");
    let (r, c) = (read(&a[1]).expect("reference"), read(&a[2]).expect("candidate"));
    let idx: HashMap<(u32, &str), &Record> = c.iter().map(|x| ((x.step, x.name.as_str()), x)).collect();
    // (name, pass) -> (sum, maximum, where the maximum is, count)
    let mut st: BTreeMap<(String, usize), (f64, f64, String, usize)> = BTreeMap::new();
    let (mut miss, mut topk) = (0, (0usize, 0usize));
    for x in &r {
        let Some(y) = idx.get(&(x.step, x.name.as_str())).filter(|y| y.ne == x.ne) else {
            miss += 1;
            continue;
        };
        let (n, slot) = x.split();
        match (&x.data, &y.data) {
            (Data::F32(p), Data::F32(q)) => {
                let (mut e, mut s) = (0f64, 0f64);
                for (u, v) in p.iter().zip(q) {
                    e += (*u as f64 - *v as f64).powi(2);
                    s += (*u as f64).powi(2);
                }
                let rel = (e / s.max(1e-300)).sqrt();
                let t = st.entry((n.into(), slot.map_or(0, |s| slot_to_layer(s).1))).or_default();
                t.0 += rel;
                t.3 += 1;
                if rel >= t.1 {
                    (t.1, t.2) = (rel, format!("{} step {}", x.name, x.step));
                }
            }
            (Data::I32(p), Data::I32(q)) if n == "ffn_moe_topk" => {
                for (u, v) in p.chunks_exact(8).zip(q.chunks_exact(8)) {
                    topk.0 += u.iter().filter(|e| v.contains(e)).count();
                    topk.1 += 8;
                }
            }
            (Data::I32(p), Data::I32(q)) => {
                let same = p.iter().zip(q).take_while(|(u, v)| u == v).count();
                println!("{:22} matched in a row {same} of {}", x.name, p.len());
            }
            _ => miss += 1,
        }
    }
    println!("{:24} {:6} {:>11} {:>11}  worst", "tensor", "pass", "mean error", "max");
    for ((n, p), (s, m, w, k)) in &st {
        println!("{n:24} {:6} {:11.3e} {m:11.3e}  {w}", p + 1, s / *k as f64);
    }
    if topk.1 > 0 {
        println!("expert choice: matched {:.2}% ({} of {})", 100.0 * topk.0 as f64 / topk.1 as f64, topk.0, topk.1);
    }
    println!("records without a pair: {miss}");
}
