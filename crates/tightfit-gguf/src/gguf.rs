//! GGUF v3 header parsing. Tensor data is read on demand with pread, without mmap:
//! the file cache must not occupy the dual-channel memory zone longer than needed.
use crate::types::GgmlType;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::U64(v) => Some(*v),
            Value::I64(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        if let Value::F64(v) = self {
            Some(*v)
        } else {
            None
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Value::Str(v) = self {
            Some(v)
        } else {
            None
        }
    }
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub name: String,
    /// ggml order: dims[0] is the fastest axis (row length)
    pub dims: Vec<usize>,
    pub ty: GgmlType,
    /// Offset from the start of the file
    pub offset: u64,
    pub bytes: usize,
}

impl Tensor {
    pub fn len(&self) -> usize {
        self.dims.iter().product()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

pub struct Gguf {
    file: File,
    pub meta: BTreeMap<String, Value>,
    pub tensors: Vec<Tensor>,
    index: HashMap<String, usize>,
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("[tightfit-engine] GGUF: {}", msg.into()))
}

const MAX_STR: u64 = 1 << 28;
const MAX_ITEMS: u64 = 1 << 28;

struct Rd<R> {
    r: R,
    pos: u64,
}

impl<R: Read> Rd<R> {
    fn bytes<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut b = [0u8; N];
        self.r.read_exact(&mut b)?;
        self.pos += N as u64;
        Ok(b)
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn string(&mut self) -> io::Result<String> {
        let n = self.u64()?;
        if n > MAX_STR {
            return Err(bad("string is too long"));
        }
        let mut v = vec![0u8; n as usize];
        self.r.read_exact(&mut v)?;
        self.pos += n;
        // BPE tokens are stored in UTF-8; replace damaged bytes instead of failing
        Ok(String::from_utf8(v).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
    }
    fn value(&mut self, ty: u32, depth: u32) -> io::Result<Value> {
        Ok(match ty {
            0 => Value::U64(self.bytes::<1>()?[0] as u64),
            1 => Value::I64(self.bytes::<1>()?[0] as i8 as i64),
            2 => Value::U64(u16::from_le_bytes(self.bytes()?) as u64),
            3 => Value::I64(i16::from_le_bytes(self.bytes()?) as i64),
            4 => Value::U64(self.u32()? as u64),
            5 => Value::I64(self.u32()? as i32 as i64),
            6 => Value::F64(f32::from_le_bytes(self.bytes()?) as f64),
            7 => Value::Bool(self.bytes::<1>()?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let (et, n) = (self.u32()?, self.u64()?);
                if n > MAX_ITEMS || depth > 2 {
                    return Err(bad("invalid array in metadata"));
                }
                let mut v = Vec::new();
                for _ in 0..n {
                    v.push(self.value(et, depth + 1)?);
                }
                Value::Arr(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_le_bytes(self.bytes()?)),
            t => return Err(bad(format!("unknown metadata type {t}"))),
        })
    }
}

impl Gguf {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let mut r = Rd { r: BufReader::with_capacity(1 << 20, &file), pos: 0 };
        if &r.bytes::<4>()? != b"GGUF" {
            return Err(bad("no signature"));
        }
        let ver = r.u32()?;
        if ver != 3 {
            return Err(bad(format!("version {ver}, only 3 is supported")));
        }
        let (n_tensors, n_kv) = (r.u64()?, r.u64()?);
        let mut meta = BTreeMap::new();
        for _ in 0..n_kv {
            let k = r.string()?;
            let ty = r.u32()?;
            meta.insert(k, r.value(ty, 0)?);
        }
        let align = meta.get("general.alignment").and_then(Value::as_u64).unwrap_or(32);
        if !align.is_power_of_two() {
            return Err(bad("alignment is not a power of two"));
        }
        let mut tensors = Vec::new();
        for _ in 0..n_tensors {
            let name = r.string()?;
            let nd = r.u32()?;
            if nd == 0 || nd > 4 {
                return Err(bad(format!("{name}: {nd} dimensions")));
            }
            let mut dims = Vec::with_capacity(nd as usize);
            for _ in 0..nd {
                dims.push(usize::try_from(r.u64()?).map_err(|_| bad("size does not fit in usize"))?);
            }
            let id = r.u32()?;
            let ty = GgmlType::from_id(id).ok_or_else(|| bad(format!("{name}: type {id} is not supported")))?;
            let offset = r.u64()?;
            if offset % align != 0 {
                return Err(bad(format!("{name}: offset is not aligned")));
            }
            let n = dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).ok_or_else(|| bad("size overflow"))?;
            if dims[0] % ty.block_len() != 0 {
                return Err(bad(format!("{name}: row {} is not a multiple of the {ty:?} block", dims[0])));
            }
            let bytes = ty.size_of(n).ok_or_else(|| bad("size overflow"))?;
            tensors.push(Tensor { name, dims, ty, offset, bytes });
        }
        let base = r.pos.next_multiple_of(align);
        drop(r);
        let mut index = HashMap::new();
        for (i, t) in tensors.iter_mut().enumerate() {
            t.offset = t.offset.checked_add(base).ok_or_else(|| bad("offset overflow"))?;
            if t.offset.checked_add(t.bytes as u64).is_none_or(|e| e > file_len) {
                return Err(bad(format!("{}: data goes past the end of the file", t.name)));
            }
            if index.insert(t.name.clone(), i).is_some() {
                return Err(bad(format!("{}: duplicate name", t.name)));
            }
        }
        Ok(Self { file, meta, tensors, index })
    }

    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    /// Reads `dst.len()` bytes of the tensor starting at byte `at`. May be called from several threads.
    pub fn read(&self, t: &Tensor, at: usize, dst: &mut [u8]) -> io::Result<()> {
        if at.checked_add(dst.len()).is_none_or(|e| e > t.bytes) {
            return Err(bad(format!("{}: read past the tensor boundary", t.name)));
        }
        read_exact_at(&self.file, dst, t.offset + at as u64)
    }

    /// Asks the kernel to drop this file's pages from the cache
    pub fn forget_cache(&self) {
        self.hint(0, 0, 4);
    }
    /// The file will be read in random order: extra readahead is not wanted
    pub fn random_access(&self) {
        self.hint(0, 0, 1);
    }
    /// Start reading a range into the kernel cache without waiting for it
    pub fn prefetch(&self, t: &Tensor, at: usize, len: usize) {
        self.hint(t.offset + at as u64, len, 3);
    }
    /// posix_fadvise. Only a hint: an error breaks nothing
    fn hint(&self, _off: u64, _len: usize, _advice: i32) {
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            extern "C" {
                fn posix_fadvise(fd: i32, off: i64, len: i64, advice: i32) -> i32;
            }
            // SAFETY: the descriptor is open, the call does not touch memory
            unsafe { posix_fadvise(self.file.as_raw_fd(), _off as i64, _len as i64, _advice) };
        }
    }
}

#[cfg(unix)]
fn read_exact_at(f: &File, dst: &mut [u8], off: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(f, dst, off)
}

#[cfg(windows)]
fn read_exact_at(f: &File, mut dst: &mut [u8], mut off: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !dst.is_empty() {
        let n = f.seek_read(dst, off)?;
        if n == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        dst = &mut dst[n..];
        off += n as u64;
    }
    Ok(())
}
