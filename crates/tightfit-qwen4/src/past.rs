//! [tightfit-engine] Remembered dialogs: tokens exactly as the model emitted them. A rebuild from client messages
//! differs from them, and the KV cache past the difference is lost. They are also on SSD to survive a server restart
use crate::{
    chat::Msg,
    disk_cache::{hex_key, sha256_bytes},
    gen::Prompt,
};
use std::{
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

pub type Key = [u8; 32];
const EFFORTS: [&str; 4] = ["off", "low", "high", "xhigh"];
const MAGIC: &[u8; 8] = b"INKPAST1";

/// Message fingerprint: the same things `Msg::same` compares
pub fn key(m: &Msg) -> Key {
    let mut s = format!("{}\0{}", m.role, m.text.trim());
    for i in &m.images {
        s.push('\0');
        s += i;
    }
    for c in &m.calls {
        s += &format!("\0{}\0{}", c.name, crate::json::Json::Obj(c.args.clone()).dump());
    }
    sha256_bytes(s.as_bytes())
}

pub struct Dialog {
    /// Fingerprints of dialog messages together with the answer
    pub keys: Vec<Key>,
    /// Prompt and answer as they lie in KV
    pub seen: Prompt,
    pub head: Vec<i32>,
    pub effort: &'static str,
}

impl Dialog {
    fn name(&self) -> String {
        format!("{}.past", hex_key(&sha256_bytes(&[self.keys.concat(), self.effort.as_bytes().to_vec()].concat())))
    }

    fn bytes(&self, sig: u64) -> Option<Vec<u8>> {
        let effort = EFFORTS.iter().position(|e| *e == self.effort)?;
        let mut v = MAGIC.to_vec();
        let num = |v: &mut Vec<u8>, n: u64| v.extend(n.to_le_bytes());
        let ints = |v: &mut Vec<u8>, a: &[i32]| {
            v.extend((a.len() as u64).to_le_bytes());
            v.extend(a.iter().flat_map(|x| x.to_le_bytes()));
        };
        num(&mut v, sig);
        num(&mut v, effort as u64);
        num(&mut v, self.keys.len() as u64);
        v.extend(self.keys.concat());
        ints(&mut v, &self.head);
        ints(&mut v, &self.seen.tokens);
        ints(&mut v, &self.seen.cache_tokens);
        ints(&mut v, &self.seen.coords.concat());
        num(&mut v, self.seen.emb_spans.len() as u64);
        for (at, e) in &self.seen.emb_spans {
            num(&mut v, *at as u64);
            num(&mut v, e.len() as u64);
            v.extend(e.iter().flat_map(|x| x.to_le_bytes()));
        }
        Some(v)
    }

    fn parse(mut b: &[u8], sig: u64) -> Option<Self> {
        fn take<'a>(b: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
            let (a, rest) = b.split_at_checked(n)?;
            *b = rest;
            Some(a)
        }
        fn num(b: &mut &[u8]) -> Option<usize> {
            Some(u64::from_le_bytes(take(b, 8)?.try_into().ok()?) as usize)
        }
        fn words(b: &mut &[u8]) -> Option<Vec<[u8; 4]>> {
            let n = num(b)?;
            Some(take(b, n.checked_mul(4)?)?.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect())
        }
        let ints = |b: &mut &[u8]| Some(words(b)?.into_iter().map(i32::from_le_bytes).collect::<Vec<_>>());
        if take(&mut b, 8)? != MAGIC || num(&mut b)? as u64 != sig {
            return None;
        }
        let effort = *EFFORTS.get(num(&mut b)?)?;
        let n = num(&mut b)?;
        let keys = take(&mut b, n.checked_mul(32)?)?.chunks_exact(32).map(|c| c.try_into().unwrap()).collect();
        let (head, tokens, cache_tokens, coords) = (ints(&mut b)?, ints(&mut b)?, ints(&mut b)?, ints(&mut b)?);
        if cache_tokens.len() != tokens.len() || coords.len() != tokens.len() * 3 {
            return None;
        }
        let coords = coords.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let mut emb_spans = Vec::new();
        for _ in 0..num(&mut b)? {
            let at = num(&mut b)?;
            let e: Vec<f32> = words(&mut b)?.into_iter().map(f32::from_le_bytes).collect();
            emb_spans.push((at, Arc::new(e)));
        }
        b.is_empty().then_some(Self { keys, seen: Prompt { tokens, cache_tokens, coords, emb_spans }, head, effort })
    }
}

pub struct Past {
    dir: Option<PathBuf>,
    sig: u64,
    cap: usize,
    /// Oldest to newest
    list: Vec<Arc<Dialog>>,
}

fn write(path: &Path, data: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create(true).truncate(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    o.open(&tmp)?.write_all(data)?;
    std::fs::rename(tmp, path)
}

impl Past {
    /// `dir` = None: in memory only. Foreign (another model) and damaged files are removed
    pub fn open(dir: Option<PathBuf>, sig: u64, cap: usize) -> Self {
        let mut found = Vec::new();
        if let Some(d) = &dir {
            let _ = std::fs::create_dir_all(d);
            for f in std::fs::read_dir(d).into_iter().flatten().flatten() {
                let path = f.path();
                let mut data = Vec::new();
                let dialog =
                    (path.extension().is_some_and(|x| x == "past") && std::fs::File::open(&path).and_then(|mut f| f.read_to_end(&mut data)).is_ok()).then(|| Dialog::parse(&data, sig)).flatten();
                match dialog {
                    Some(x) => found.push((f.metadata().and_then(|m| m.modified()).ok(), Arc::new(x))),
                    None => {
                        let _ = std::fs::remove_file(path);
                    }
                }
            }
        }
        found.sort_by_key(|x| x.0);
        let mut p = Self { dir, sig, cap, list: found.into_iter().map(|x| x.1).collect() };
        p.trim();
        p
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Arc<Dialog>> {
        self.list.iter()
    }

    pub fn len(&self) -> usize {
        self.list.len()
    }

    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    fn trim(&mut self) {
        while self.list.len() > self.cap {
            let old = self.list.remove(0);
            if let Some(d) = &self.dir {
                let _ = std::fs::remove_file(d.join(old.name()));
            }
        }
    }

    /// Remember a dialog; written to SSD in a separate thread (the handle lets the caller wait for the write)
    pub fn push(&mut self, d: Dialog) -> Option<std::thread::JoinHandle<()>> {
        let d = Arc::new(d);
        self.list.push(Arc::clone(&d));
        self.trim();
        let (path, sig) = (self.dir.as_ref()?.join(d.name()), self.sig);
        Some(std::thread::spawn(move || {
            if let Some(Err(e)) = d.bytes(sig).map(|b| write(&path, &b)) {
                eprintln!("[tightfit-engine] history was not written: {e}");
            }
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_survives_restart() {
        let dir = std::env::temp_dir().join(format!("tf-past-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let dialog = |n: u8| Dialog {
            keys: vec![[n; 32], [n + 1; 32]],
            seen: Prompt { tokens: vec![1, 2, n.into()], cache_tokens: vec![1, -5, n.into()], coords: vec![[0; 3], [1, 2, 3], [4; 3]], emb_spans: vec![(1, Arc::new(vec![0.5, -1.25]))] },
            head: vec![7, 8],
            effort: "low",
        };
        let mut p = Past::open(Some(dir.clone()), 9, 2);
        for n in [1, 3, 5] {
            p.push(dialog(n)).unwrap().join().unwrap();
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let q = Past::open(Some(dir.clone()), 9, 2);
        let got: Vec<_> = q.iter().map(|d| d.keys[0][0]).collect();
        assert_eq!(got, [3, 5], "the fresh ones remain, in order");
        let (a, b) = (q.iter().last().unwrap(), dialog(5));
        assert!(a.keys == b.keys && a.seen.tokens == b.seen.tokens && a.seen.cache_tokens == b.seen.cache_tokens && a.seen.coords == b.seen.coords && a.head == b.head && a.effort == "low");
        assert_eq!(*a.seen.emb_spans[0].1, vec![0.5, -1.25]);
        // Another model does not take foreign tokens
        assert!(Past::open(Some(dir.clone()), 10, 2).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
