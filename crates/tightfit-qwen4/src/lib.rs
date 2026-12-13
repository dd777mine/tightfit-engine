//! Qwen4-35B-A3B on Vega 8.
pub mod admin;
pub mod chat;
pub mod disk_cache;
pub mod draft;
pub mod engine;
pub mod ffi;
pub mod gen;
pub mod http;
pub mod json;
pub mod ngram;
pub mod past;
pub mod session;
pub mod store;
pub mod tok;
pub mod vision;

pub use engine::{Engine, Head, Opts};

/// Program arguments: the folder with the model files
pub fn files(dir: &str) -> (String, String) {
    let f = |i: usize| format!("{dir}/Qwen4-35B-A3B-UD-IQ3_XXS-0000{i}-of-00002.gguf");
    if std::path::Path::new(&f(1)).exists() {
        return (f(1), f(2));
    }
    let (mut s1, mut s2, mut ng) = (Vec::new(), Vec::new(), Vec::new());
    if let Ok(rd) = std::fs::read_dir(dir) {
        for p in rd.flatten().map(|e| e.path()) {
            let Some(n) = p.file_name().and_then(|s| s.to_str()) else { continue };
            let s = || p.to_string_lossy().into_owned();
            if n.ends_with("-00001-of-00002.gguf") {
                s1.push(s());
            } else if n.ends_with("-00002-of-00002.gguf") {
                s2.push(s());
            } else if n.contains("ngram") && n.ends_with(".gguf") {
                ng.push(s());
            }
        }
    }
    s1.sort();
    s2.sort();
    ng.sort();
    (s1.into_iter().next().unwrap_or_else(|| f(1)), s2.into_iter().chain(ng).next().unwrap_or_else(|| f(2)))
}
/// Expert frequencies, if the file was taken (`q4-bench` with TIGHTFIT_HEAT_OUT): u32 [layer][expert]
pub fn heat(dir: &str) -> Option<Vec<u32>> {
    let v = std::fs::read(format!("{dir}/experts.heat")).ok()?;
    (v.len() == store::LAYERS * store::EXPERTS * 4).then(|| v.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}
