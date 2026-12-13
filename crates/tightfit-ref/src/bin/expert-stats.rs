//! How many different experts a batch of W neighbouring tokens needs: that is the price of verifying a draft in bytes.
//! usage: expert-stats <experts-*.inkd>...
use std::collections::BTreeMap;
use tightfit_ref::{read, slot_to_layer};

fn main() {
    for path in std::env::args().skip(1) {
        let mut slots: BTreeMap<usize, Vec<[i32; 8]>> = BTreeMap::new();
        for r in read(&path).expect("dump") {
            if let ("ffn_moe_topk", Some(s)) = r.split() {
                slots.entry(s).or_default().extend(r.i32().chunks_exact(8).map(|c| <[i32; 8]>::try_from(c).unwrap()));
            }
        }
        let n = slots[&0].len();
        assert!(slots.len() == 48 && slots.values().all(|v| v.len() == n), "incomplete dump");
        println!("\n{path}: {n} tokens, 48 layer passes");
        println!("{:>4} {:>14} {:>10} {:>18}", "W", "experts/layer", "x of W=1", "random choice, x");
        for w in [1usize, 2, 3, 4, 5, 6, 8, 12, 16] {
            let (mut sum, mut k) = (0usize, 0usize);
            for v in slots.values() {
                for win in v.windows(w) {
                    let m = win.iter().flatten().fold(0u128, |m, &e| m | 1 << e);
                    sum += m.count_ones() as usize;
                    k += 1;
                }
            }
            let avg = sum as f64 / k as f64;
            let rnd = 128.0 * (1.0 - (1.0 - 8.0 / 128.0f64).powi(w as i32)) / 8.0;
            println!("{w:4} {avg:14.2} {:10.2} {rnd:18.2}", avg / 8.0);
        }
        // Overlap of the experts of one layer between loop passes for the same token
        let mut m = [[0usize; 2]; 3];
        for (&s, v) in slots.iter().filter(|(s, _)| **s >= 24) {
            let (l, p) = slot_to_layer(s);
            let prev = &slots[&if p == 1 { l } else { s - 12 }];
            for (a, b) in v.iter().zip(prev) {
                m[p][0] += a.iter().filter(|e| b.contains(e)).count();
                m[p][1] += 8;
            }
        }
        println!("experts shared with the previous pass: pass 2: {:.1}%, pass 3: {:.1}%", 100.0 * m[1][0] as f64 / m[1][1] as f64, 100.0 * m[2][0] as f64 / m[2][1] as f64);
        // Skew: what share of accesses the hottest experts of a layer cover
        let mut cov = [0f64; 3];
        for v in slots.values() {
            let mut c = [0usize; 128];
            v.iter().flatten().for_each(|&e| c[e as usize] += 1);
            c.sort_unstable_by(|a, b| b.cmp(a));
            for (i, k) in [16, 32, 64].into_iter().enumerate() {
                cov[i] += c[..k].iter().sum::<usize>() as f64 / (n * 8 * 48) as f64;
            }
        }
        println!("the hottest 16 / 32 / 64 experts of a layer cover {:.1}% / {:.1}% / {:.1}% of accesses", cov[0] * 100.0, cov[1] * 100.0, cov[2] * 100.0);
    }
}
