//! Tokenizer check against llama.cpp. usage: q4-tok <gguf> <text file> <file with space-separated token numbers>
//! Without the third file: token numbers of the text in ascending order, i.e. which part of the vocabulary it needs
fn main() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    let t = tightfit_qwen4::tok::Tok::new(&tightfit_gguf::Gguf::open(&a[1]).map_err(|e| e.to_string())?)?;
    let text = std::fs::read_to_string(&a[2]).map_err(|e| e.to_string())?;
    if a.len() < 4 {
        let mut v = t.encode_special(&text);
        v.sort_unstable();
        println!(
            "[tightfit-engine] {}: {} tokens; share with a number below the threshold: {}",
            a[2],
            v.len(),
            [16384, 32768, 49152, 65536, 98304, 131072, 163840, 196608].map(|m| format!("{m}: {:.1} %", 100.0 * v.partition_point(|&x| x < m) as f64 / v.len() as f64)).join(", ")
        );
        return Ok(());
    }
    let want: Vec<i32> = std::fs::read_to_string(&a[3]).map_err(|e| e.to_string())?.split_whitespace().map(|x| x.parse().unwrap()).collect();
    let got = t.encode_special(&text);
    let i = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
    println!("[tightfit-engine] {}: we have {} tokens, the reference {}, first difference {i}; round trip {}", a[2], got.len(), want.len(), t.decode(&got) == text);
    if got != want {
        println!("  ours {:?}, reference {:?}", got[i..].iter().take(5).map(|&x| t.decode(&[x])).collect::<Vec<_>>(), want[i..].iter().take(5).map(|&x| t.decode(&[x])).collect::<Vec<_>>());
        std::process::exit(1);
    }
    Ok(())
}
