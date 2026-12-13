//! The INKDUMP1 format (written by a dumper built on llama.cpp).
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

#[derive(Clone, Debug)]
pub enum Data {
    F32(Vec<f32>),
    I32(Vec<i32>),
}

#[derive(Clone, Debug)]
pub struct Record {
    /// 0 is the prompt, then decode steps
    pub step: u32,
    pub name: String,
    pub ne: [usize; 4],
    pub data: Data,
}

impl Record {
    /// Name without the layer index, and the index itself (cache slot: 0..23 pass 1, 24..35 pass 2, 36..47 pass 3)
    pub fn split(&self) -> (&str, Option<usize>) {
        match self.name.rsplit_once('-') {
            Some((n, i)) => i.parse().map_or((self.name.as_str(), None), |i| (n, Some(i))),
            None => (&self.name, None),
        }
    }
    pub fn i32(&self) -> &[i32] {
        match &self.data {
            Data::I32(v) => v,
            Data::F32(_) => panic!("[tightfit-engine] {}: expected i32", self.name),
        }
    }
}

/// Traversal order: cache slot -> (physical layer, pass 0..2)
pub fn slot_to_layer(slot: usize) -> (usize, usize) {
    if slot < 24 {
        (slot, 0)
    } else {
        (6 + (slot - 24) % 12, 1 + (slot - 24) / 12)
    }
}

pub fn read(path: impl AsRef<Path>) -> io::Result<Vec<Record>> {
    let mut r = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != b"INKDUMP1" {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not INKDUMP1"));
    }
    let mut out = Vec::new();
    loop {
        let mut b4 = [0u8; 4];
        match r.read_exact(&mut b4) {
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(out),
            x => x?,
        }
        let step = u32::from_le_bytes(b4);
        let mut u32_ = || -> io::Result<u32> {
            r.read_exact(&mut b4)?;
            Ok(u32::from_le_bytes(b4))
        };
        let n = u32_()? as usize;
        let mut name = vec![0u8; n];
        r.read_exact(&mut name)?;
        r.read_exact(&mut b4)?;
        let ty = u32::from_le_bytes(b4);
        let mut ne = [0usize; 4];
        for v in ne.iter_mut() {
            let mut b8 = [0u8; 8];
            r.read_exact(&mut b8)?;
            *v = u64::from_le_bytes(b8) as usize;
        }
        let mut raw = vec![0u8; ne.iter().product::<usize>() * 4];
        r.read_exact(&mut raw)?;
        let words = raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        let data = if ty == 1 { Data::I32(words.map(|w| w as i32).collect()) } else { Data::F32(words.map(f32::from_bits).collect()) };
        out.push(Record { step, name: String::from_utf8_lossy(&name).into_owned(), ne, data });
    }
}

/// Write a dump in the same format
pub struct Writer(std::io::BufWriter<File>);

impl Writer {
    pub fn create(path: impl AsRef<Path>) -> io::Result<Self> {
        use std::io::Write;
        let mut w = std::io::BufWriter::with_capacity(1 << 20, File::create(path)?);
        w.write_all(b"INKDUMP1")?;
        Ok(Self(w))
    }
    pub fn put(&mut self, r: &Record) -> io::Result<()> {
        use std::io::Write;
        let w = &mut self.0;
        w.write_all(&r.step.to_le_bytes())?;
        w.write_all(&(r.name.len() as u32).to_le_bytes())?;
        w.write_all(r.name.as_bytes())?;
        w.write_all(&(matches!(r.data, Data::I32(_)) as u32).to_le_bytes())?;
        for d in r.ne {
            w.write_all(&(d as u64).to_le_bytes())?;
        }
        match &r.data {
            Data::F32(v) => v.iter().try_for_each(|x| w.write_all(&x.to_le_bytes())),
            Data::I32(v) => v.iter().try_for_each(|x| w.write_all(&x.to_le_bytes())),
        }
    }
    pub fn finish(mut self) -> io::Result<()> {
        use std::io::Write;
        self.0.flush()
    }
}
