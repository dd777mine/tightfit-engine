//! Qwen4 tokenizer (byte-level BPE from GGUF). The chat template is chat.rs. Splitting rules follow LLAMA_VOCAB_PRE_TYPE_QWEN35 in llama.cpp.
use std::collections::HashMap;
use tightfit_gguf::{gguf::Value, Gguf};

pub const IM_START: i32 = 248045;
pub const IM_END: i32 = 248046;
pub const EOT: i32 = 248044;
pub const THINK: i32 = 248068;
pub const THINK_END: i32 = 248069;
pub const VISION_START: i32 = 248053;
pub const VISION_END: i32 = 248054;
pub const IMAGE_PAD: i32 = 248056;

pub struct Tok {
    ids: HashMap<Vec<u8>, i32>,
    bytes: Vec<Vec<u8>>,
    merges: HashMap<(i32, i32), (u32, i32)>,
    special: Vec<(String, i32)>,
}

/// Letter or combining mark: [\p{L}\p{M}]. Characters missing from Alphabetic are given by their main ranges
fn word(c: char) -> bool {
    let u = c as u32;
    (c.is_alphabetic() && !c.is_numeric())
        || matches!(u, 0x300..=0x36f | 0x483..=0x489 | 0x591..=0x5bd | 0x5bf | 0x5c1..=0x5c2 | 0x64b..=0x65f | 0x93c | 0x94d | 0x9bc | 0x9cd | 0xa4d | 0xacd | 0xb4d | 0xbcd | 0xc4d | 0xccd | 0xd4d | 0xe47..=0xe4e | 0xeb8..=0xebc | 0xec8..=0xecd | 0xf39 | 0xf84 | 0x1039..=0x103a | 0x17d2 | 0x1ab0..=0x1aff | 0x1dc0..=0x1dff | 0x20d0..=0x20f0 | 0x302a..=0x302f | 0x3099..=0x309a | 0xfe00..=0xfe0f | 0xfe20..=0xfe2f | 0xe0100..=0xe01ef)
}
/// Pieces of text inside which BPE works
fn split(text: &str) -> Vec<&str> {
    let c: Vec<(usize, char)> = text.char_indices().collect();
    let at = |i: usize| c.get(i).map(|x| x.1);
    let run = |mut i: usize, f: &dyn Fn(char) -> bool| {
        while at(i).is_some_and(f) {
            i += 1;
        }
        i
    };
    let nl = |c: char| c == '\r' || c == '\n';
    let (mut out, mut i) = (Vec::new(), 0);
    while i < c.len() {
        let x = c[i].1;
        let tail = |n: usize| (i + 1..=i + n).filter_map(at).map(|c| c.to_ascii_lowercase()).collect::<String>();
        let e = if x == '\'' && ["s", "t", "m", "d"].contains(&tail(1).as_str()) {
            i + 2
        } else if x == '\'' && ["re", "ve", "ll"].contains(&tail(2).as_str()) {
            i + 3
        } else if word(x) {
            run(i, &word)
        } else if !nl(x) && !x.is_numeric() && at(i + 1).is_some_and(word) {
            run(i + 1, &word)
        } else if x.is_numeric() {
            i + 1
        } else {
            let sym = |c: char| !c.is_whitespace() && !word(c) && !c.is_numeric();
            let s = if x == ' ' { i + 1 } else { i };
            let e = run(s, &sym);
            if e > s {
                run(e, &nl)
            } else {
                let e = run(i, &|c| c.is_whitespace());
                match (i..e).rev().find(|&j| nl(c[j].1)) {
                    Some(j) => j + 1,
                    None if e < c.len() && e - i > 1 => e - 1,
                    None => e,
                }
            }
        };
        out.push(&text[c[i].0..c.get(e).map_or(text.len(), |x| x.0)]);
        i = e;
    }
    out
}

impl Tok {
    pub fn new(g: &Gguf) -> Result<Self, String> {
        let arr = |k: &str| match g.meta.get(k) {
            Some(Value::Arr(v)) => Ok(v),
            _ => Err(format!("[tightfit-engine] the GGUF has no {k}")),
        };
        // Bytes are written in the vocabulary as printable characters: visible ones as themselves, the rest starting from U+0100
        let mut back = HashMap::new();
        let mut n = 0;
        for b in 0..=255u8 {
            let c = if matches!(b, 33..=126 | 161..=172 | 174..=255) {
                b as char
            } else {
                n += 1;
                char::from_u32(255 + n).unwrap()
            };
            back.insert(c, b);
        }
        let raw = |s: &str| -> Vec<u8> { s.chars().flat_map(|c| back.get(&c).map_or_else(|| c.to_string().into_bytes(), |b| vec![*b])).collect() };
        let (toks, types) = (arr("tokenizer.ggml.tokens")?, arr("tokenizer.ggml.token_type")?);
        let (mut ids, mut bytes, mut special) = (HashMap::with_capacity(toks.len()), Vec::with_capacity(toks.len()), Vec::new());
        for (i, (t, ty)) in toks.iter().zip(types).enumerate() {
            let s = t.as_str().ok_or("[tightfit-engine] a token is not a string")?;
            if ty.as_u64() == Some(1) {
                bytes.push(raw(s));
                ids.insert(bytes[i].clone(), i as i32);
            } else {
                bytes.push(s.as_bytes().to_vec());
                if ty.as_u64() != Some(5) {
                    special.push((s.to_string(), i as i32));
                }
            }
        }
        let mut merges = HashMap::new();
        for (r, m) in arr("tokenizer.ggml.merges")?.iter().enumerate() {
            let (a, b) = m.as_str().and_then(|m| m.split_once(' ')).ok_or("[tightfit-engine] bad merge")?;
            let (a, b) = (raw(a), raw(b));
            if let (Some(&x), Some(&y), Some(&z)) = (ids.get(&a), ids.get(&b), ids.get(&[a, b].concat())) {
                merges.entry((x, y)).or_insert((r as u32, z));
            }
        }
        Ok(Self { ids, bytes, merges, special })
    }
    /// Text without special tokens
    pub fn encode(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        for w in split(text) {
            if let Some(&t) = self.ids.get(w.as_bytes()) {
                out.push(t);
                continue;
            }
            let mut v: Vec<i32> = w.bytes().map(|b| self.ids[&[b][..]]).collect();
            while let Some((_, z, i)) = v.windows(2).enumerate().filter_map(|(i, p)| self.merges.get(&(p[0], p[1])).map(|&(r, z)| (r, z, i))).min() {
                v[i] = z;
                v.remove(i + 1);
            }
            out.extend(v);
        }
        out
    }
    /// Text where special tokens are written out as words
    pub fn encode_special(&self, mut text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        while let Some((at, s, t)) = self.special.iter().filter_map(|(s, t)| text.find(s.as_str()).map(|p| (p, s, *t))).min_by_key(|x| x.0) {
            out.extend(self.encode(&text[..at]));
            out.push(t);
            text = &text[at + s.len()..];
        }
        out.extend(self.encode(text));
        out
    }
    pub fn bytes(&self, t: i32) -> &[u8] {
        self.bytes.get(t as usize).map_or(&[], |v| v)
    }
    pub fn decode(&self, t: &[i32]) -> String {
        String::from_utf8_lossy(&t.iter().flat_map(|&t| self.bytes(t).to_vec()).collect::<Vec<_>>()).into_owned()
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn pieces() {
        let s = |t| super::split(t);
        assert_eq!(s("Hello, it's  me\n\n  x 12"), ["Hello", ",", " it", "'s", " ", " me", "\n\n", " ", " x", " ", "1", "2"]);
        assert_eq!(s("a = (b)\n"), ["a", " =", " (", "b", ")\n"]);
        assert_eq!(s("héllo wörld  "), ["héllo", " wörld", "  "]);
    }
}
