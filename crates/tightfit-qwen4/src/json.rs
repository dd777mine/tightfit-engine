//! Small JSON parser and writer: safetensors header, server requests.
use std::fmt::Write;

#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}
pub use Json::*;

impl Json {
    pub fn parse(s: &str) -> Result<Json, String> {
        let mut p = P { b: s.as_bytes(), at: 0, deep: 0 };
        let v = p.value()?;
        p.ws();
        if p.at == p.b.len() {
            Ok(v)
        } else {
            Err(p.bad("trailing data"))
        }
    }
    pub fn get(&self, k: &str) -> Option<&Json> {
        if let Obj(v) = self {
            v.iter().find(|x| x.0 == k).map(|x| &x.1)
        } else {
            None
        }
    }
    pub fn str(&self) -> Option<&str> {
        if let Str(s) = self {
            Some(s)
        } else {
            None
        }
    }
    pub fn num(&self) -> Option<f64> {
        if let Num(x) = self {
            Some(*x)
        } else {
            None
        }
    }
    pub fn bool(&self) -> Option<bool> {
        if let Bool(x) = self {
            Some(*x)
        } else {
            None
        }
    }
    /// Written like Python's json.dumps: spaces after comma and colon, non-ASCII as is. This is how the model template sees tools
    pub fn dump(&self) -> String {
        match self {
            Null => "null".into(),
            Bool(b) => b.to_string(),
            Num(x) if x.fract() == 0.0 && x.abs() < 1e15 => (*x as i64).to_string(),
            Num(x) => x.to_string(),
            Str(s) => quote(s),
            Arr(v) => format!("[{}]", v.iter().map(Json::dump).collect::<Vec<_>>().join(", ")),
            Obj(v) => format!("{{{}}}", v.iter().map(|(k, x)| format!("{}: {}", quote(k), x.dump())).collect::<Vec<_>>().join(", ")),
        }
    }
    pub fn arr(&self) -> &[Json] {
        if let Arr(v) = self {
            v
        } else {
            &[]
        }
    }
}
/// A quoted string with escaping
pub fn quote(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\t' => o.push_str("\\t"),
            '\r' => o.push_str("\\r"),
            c if (c as u32) < 32 => write!(o, "\\u{:04x}", c as u32).unwrap(),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

struct P<'a> {
    b: &'a [u8],
    at: usize,
    deep: usize,
}
impl P<'_> {
    fn bad(&self, m: &str) -> String {
        format!("JSON, byte {}: {m}", self.at)
    }
    fn ws(&mut self) {
        while self.b.get(self.at).is_some_and(|c| c.is_ascii_whitespace()) {
            self.at += 1;
        }
    }
    fn eat(&mut self, c: u8) -> bool {
        self.ws();
        let ok = self.b.get(self.at) == Some(&c);
        self.at += ok as usize;
        ok
    }
    fn need(&mut self, c: u8) -> Result<(), String> {
        if self.eat(c) {
            Ok(())
        } else {
            Err(self.bad(&format!("expected {}", c as char)))
        }
    }
    fn value(&mut self) -> Result<Json, String> {
        self.ws();
        if self.deep > 64 {
            return Err(self.bad("too deeply nested"));
        }
        self.deep += 1;
        let r = match self.b.get(self.at) {
            Some(b'{') => {
                self.at += 1;
                let mut v = Vec::new();
                if !self.eat(b'}') {
                    loop {
                        self.ws();
                        let k = self.string()?;
                        self.need(b':')?;
                        v.push((k, self.value()?));
                        if !self.eat(b',') {
                            break;
                        }
                    }
                    self.need(b'}')?;
                }
                Obj(v)
            }
            Some(b'[') => {
                self.at += 1;
                let mut v = Vec::new();
                if !self.eat(b']') {
                    loop {
                        v.push(self.value()?);
                        if !self.eat(b',') {
                            break;
                        }
                    }
                    self.need(b']')?;
                }
                Arr(v)
            }
            Some(b'"') => Str(self.string()?),
            _ => {
                let e = self.b[self.at..].iter().position(|c| b",]} \t\r\n".contains(c)).map_or(self.b.len(), |i| self.at + i);
                let w = std::str::from_utf8(&self.b[self.at..e]).map_err(|_| self.bad("not UTF-8"))?;
                let r = match w {
                    "null" => Null,
                    "true" => Bool(true),
                    "false" => Bool(false),
                    w => Num(w.parse().map_err(|_| self.bad("not a number"))?),
                };
                self.at = e;
                r
            }
        };
        self.deep -= 1;
        Ok(r)
    }
    fn hex(&mut self) -> Result<u32, String> {
        let h = self.b.get(self.at..self.at + 4).and_then(|h| std::str::from_utf8(h).ok()).and_then(|h| u32::from_str_radix(h, 16).ok()).ok_or(self.bad("bad \\u"))?;
        self.at += 4;
        Ok(h)
    }
    fn string(&mut self) -> Result<String, String> {
        if self.b.get(self.at) != Some(&b'"') {
            return Err(self.bad("expected a string"));
        }
        self.at += 1;
        let mut o = Vec::new();
        loop {
            let c = *self.b.get(self.at).ok_or(self.bad("unterminated string"))?;
            self.at += 1;
            match c {
                b'"' => return String::from_utf8(o).map_err(|_| self.bad("not UTF-8")),
                b'\\' => {
                    let e = *self.b.get(self.at).ok_or(self.bad("unterminated string"))?;
                    self.at += 1;
                    match e {
                        b'n' => o.push(b'\n'),
                        b't' => o.push(b'\t'),
                        b'r' => o.push(b'\r'),
                        b'b' => o.push(8),
                        b'f' => o.push(12),
                        b'u' => {
                            let mut u = self.hex()?;
                            if (0xd800..0xdc00).contains(&u) && self.b[self.at..].starts_with(b"\\u") {
                                self.at += 2;
                                u = 0x10000 + ((u - 0xd800) << 10) + self.hex()?.wrapping_sub(0xdc00) % 0x400;
                            }
                            o.extend(char::from_u32(u).unwrap_or('\u{fffd}').to_string().bytes());
                        }
                        c => o.push(c),
                    }
                }
                c => o.push(c),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn round() {
        let j = Json::parse(r#" {"a":[1,-2.5e1,true,null],"s":"é😀\n\"","o":{}} "#).unwrap();
        assert_eq!(j.get("a").unwrap().arr()[1].num(), Some(-25.0));
        let s = j.get("s").unwrap().str().unwrap();
        assert_eq!(s, "é😀\n\"");
        assert_eq!(Json::parse(&quote(s)).unwrap().str(), Some(s));
        assert!(Json::parse("{\"a\":").is_err() && Json::parse(&"[".repeat(1000)).is_err());
    }
}
