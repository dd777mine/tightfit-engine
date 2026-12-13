//! Data for drafter fine-tuning. The main model output does not change.
//! usage: q4-dump <model folder> tok <folder with texts> <out.seqs> <token limit>
//!        q4-dump <model folder> feats <comma-separated .seqs files> <output without extension>   : features of the drafter layers
//!        q4-dump <model folder> tables <folder>                                               : embeddings and output matrix, FP32
//! .seqs: u32 count, then for each a u32 length and i32 tokens. feats writes <out>.f16 [token][5 x 2048] and <out>.seqs.
use std::io::{BufWriter, Write};
use tightfit_hip::Res;
use tightfit_qwen4::{draft::Weights, files, heat, tok::Tok, Engine, Head, Opts};

const D: usize = 2048;
const ROW: usize = 5 * D * 2;

fn err<E: std::fmt::Display>(e: E) -> String {
    format!("[tightfit-engine] q4-dump: {e}")
}
fn read_seqs(path: &str) -> Res<Vec<Vec<i32>>> {
    let b = std::fs::read(path).map_err(err)?;
    let u = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
    let (n, mut at, mut out) = (u(0), 4, Vec::new());
    for _ in 0..n {
        let len = u(at) as usize;
        at += 4;
        out.push(b[at..at + len * 4].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect());
        at += len * 4;
    }
    Ok(out)
}
fn write_seqs(path: &str, s: &[Vec<i32>]) -> Res<()> {
    let mut f = BufWriter::new(std::fs::File::create(path).map_err(err)?);
    f.write_all(&(s.len() as u32).to_le_bytes()).map_err(err)?;
    for x in s {
        f.write_all(&(x.len() as u32).to_le_bytes()).map_err(err)?;
        for t in x {
            f.write_all(&t.to_le_bytes()).map_err(err)?;
        }
    }
    f.flush().map_err(err)
}
fn main() -> Res<()> {
    let a: Vec<String> = std::env::args().collect();
    let (m, t) = files(&a[1]);
    if a[2] == "tok" {
        let tk = Tok::new(&tightfit_gguf::Gguf::open(&m).map_err(err)?)?;
        let mut names: Vec<_> = std::fs::read_dir(&a[3]).map_err(err)?.flatten().map(|e| e.path()).collect();
        names.sort();
        let (limit, mut total, mut cur, mut out) = (a[5].parse::<usize>().map_err(err)?, 0, Vec::new(), Vec::new());
        for p in names {
            let Ok(text) = std::fs::read_to_string(&p) else { continue };
            cur.extend(tk.encode(&text));
            while cur.len() >= 8192 && total < limit {
                out.push(cur.drain(..8192).collect::<Vec<i32>>());
                total += 8192;
            }
            if total >= limit {
                break;
            }
        }
        println!("[tightfit-engine] pieces {}, tokens {total}", out.len());
        return write_seqs(&a[4], &out);
    }
    let mut o = Opts { ctx: 32768, heat: heat(&a[1]), ..Default::default() };
    // Drafter weights are needed only so that the engine saves the features of its layers
    let _w = Weights::read(&format!("{}/dflash2.safetensors", a[1]), &mut o)?;
    let mut e = Engine::open(&m, &t, o)?;
    if a[2] == "tables" {
        let mut f = BufWriter::new(std::fs::File::create(format!("{}/embed.f32", a[3])).map_err(err)?);
        let vocab = e.g.tensor("token_embd.weight").ok_or("[tightfit-engine] no token_embd")?.dims[1];
        for from in (0..vocab).step_by(1024) {
            let ids: Vec<i32> = (from..(from + 1024).min(vocab)).map(|x| x as i32).collect();
            for x in e.embed(&ids)? {
                f.write_all(&x.to_le_bytes()).map_err(err)?;
            }
        }
        let h = e.g.tensor("output.weight").ok_or("[tightfit-engine] no output.weight")?.clone();
        let rb = h.ty.size_of(D).ok_or("[tightfit-engine] output.weight: type")?;
        let mut f = BufWriter::new(std::fs::File::create(format!("{}/head.f32", a[3])).map_err(err)?);
        let (mut raw, mut row) = (vec![0u8; rb], vec![0f32; D]);
        for r in 0..h.dims[1] {
            e.g.read(&h, r * rb, &mut raw).map_err(err)?;
            tightfit_gguf::decode::decode(h.ty, &raw, &mut row);
            for x in &row {
                f.write_all(&x.to_le_bytes()).map_err(err)?;
            }
        }
        println!("[tightfit-engine] vocabulary {vocab}, output matrix {} rows", h.dims[1]);
        return f.flush().map_err(err);
    }
    let mut seqs = Vec::new();
    for p in a[3].split(',') {
        seqs.extend(read_seqs(p)?);
    }
    let mut f = std::fs::File::create(format!("{}.f16", a[4])).map_err(err)?;
    let mut raw = vec![0u8; 2048 * ROW];
    let (start, mut done) = (std::time::Instant::now(), 0usize);
    for (i, s) in seqs.iter().enumerate() {
        e.reset()?;
        for c in s.chunks(2048) {
            e.forward(c, Head::None, 1, None)?;
            let n = c.len() * ROW;
            e.st.fast.read(e.logits_buffers().3, &mut raw[..n])?;
            f.write_all(&raw[..n]).map_err(err)?;
        }
        done += s.len();
        println!("[tightfit-engine] {}/{}: {done} tokens, {:.0} tok/s", i + 1, seqs.len(), done as f64 / start.elapsed().as_secs_f64());
    }
    write_seqs(&format!("{}.seqs", a[4]), &seqs)
}
