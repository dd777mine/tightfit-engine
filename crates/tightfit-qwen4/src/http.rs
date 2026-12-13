//! HTTP request parsing and responses: exactly as much as a local server needs.
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{IpAddr, TcpStream},
    time::{Duration, Instant},
};

pub struct Req {
    pub method: String,
    pub path: String,
    pub body: String,
    host: String,
    origin: Option<String>,
    key: Option<String>,
    cookie: String,
    /// Client address: failed sign-ins are counted per address
    pub peer: IpAddr,
}
const MAX_BODY: usize = 8 << 20;
/// The whole request must arrive within this time, otherwise slow clients would hold every connection slot
const READ_TOTAL: Duration = Duration::from_secs(30);

struct Deadline<'a> {
    s: &'a TcpStream,
    until: Instant,
}
impl Read for Deadline<'_> {
    fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
        let left = self.until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(std::io::ErrorKind::TimedOut.into());
        }
        self.s.set_read_timeout(Some(left.min(Duration::from_secs(10))))?;
        self.s.read(b)
    }
}

pub fn read(s: &TcpStream) -> Option<Req> {
    s.set_write_timeout(Some(Duration::from_secs(10))).ok()?;
    let mut r = BufReader::new(Deadline { s, until: Instant::now() + READ_TOTAL }).take((MAX_BODY + (64 << 10)) as u64);
    let peer = s.peer_addr().ok()?.ip();
    let mut line = String::new();
    r.read_line(&mut line).ok()?;
    let mut w = line.split_whitespace();
    let (method, path) = (w.next()?.to_string(), w.next()?.to_string());
    let (mut len, mut host, mut origin, mut key, mut cookie) = (0usize, String::new(), None, None, String::new());
    for _ in 0..100 {
        let mut l = String::new();
        r.read_line(&mut l).ok()?;
        if l.trim().is_empty() {
            let mut b = vec![0; len];
            r.read_exact(&mut b).ok()?;
            return Some(Req { method, path, body: String::from_utf8(b).ok()?, host, origin, key, cookie, peer });
        }
        let (k, v) = l.split_once(':')?;
        match k.trim().to_ascii_lowercase().as_str() {
            "content-length" => len = v.trim().parse().ok().filter(|n| *n <= MAX_BODY)?,
            "host" => host = v.trim().to_string(),
            "cookie" => cookie = v.trim().to_string(),
            "origin" => origin = Some(v.trim().to_string()),
            "authorization" => key = v.trim().split_once(' ').filter(|x| x.0.eq_ignore_ascii_case("bearer")).map(|x| x.1.trim().to_string()).or(key),
            "x-api-key" => key = Some(v.trim().to_string()),
            _ => {}
        }
    }
    None
}
impl Req {
    /// API key from `Authorization: Bearer` or `x-api-key`
    pub fn key(&self) -> Option<&str> {
        self.key.as_deref()
    }
    pub fn cookie(&self, name: &str) -> Option<&str> {
        self.cookie.split(';').filter_map(|x| x.trim().split_once('=')).find(|x| x.0 == name).map(|x| x.1)
    }
    /// A request from the own page or not from a browser (no `Origin`)
    pub fn same_origin(&self) -> bool {
        self.origin.as_ref().is_none_or(|o| o.split_once("://").is_some_and(|x| x.1 == self.host))
    }
    /// `own` is the server's local network address. A foreign host name (DNS rebinding) and requests from foreign pages are not accepted
    pub fn local(&self, own: &str) -> bool {
        let name = self.host.rsplit_once(':').map_or(self.host.as_str(), |x| x.0);
        ["localhost", "127.0.0.1", "[::1]", own].contains(&name) && self.origin.as_ref().is_none_or(|o| *o == format!("http://{}", self.host))
    }
}
pub fn send(mut s: &TcpStream, code: &str, kind: &str, body: &str) -> bool {
    write!(s, "HTTP/1.1 {code}\r\nContent-Type: {kind}; charset=utf-8\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n{body}", body.len()).is_ok()
}
/// Response with the sign-in cookie
pub fn send_cookie(mut s: &TcpStream, code: &str, body: &str, cookie: Option<&str>) -> bool {
    let c = cookie.map_or_else(String::new, |c| format!("Set-Cookie: {c}\r\n"));
    write!(s, "HTTP/1.1 {code}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nCache-Control: no-store\r\n{c}Connection: close\r\n\r\n{body}", body.len()).is_ok()
}
pub fn stream(mut s: &TcpStream) -> bool {
    write!(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n").is_ok()
}
/// A comment in the event stream: the client skips it
pub fn note(mut s: &TcpStream, t: &str) -> bool {
    write!(s, ": {t}\n\n").is_ok()
}
pub fn event(mut s: &TcpStream, data: &str) -> bool {
    write!(s, "data: {data}\n\n").is_ok()
}

#[cfg(test)]
impl Req {
    pub(crate) fn test(method: &str, body: &str, cookie: &str, origin: Option<&str>) -> Self {
        Self {
            method: method.into(),
            path: String::new(),
            body: body.into(),
            host: "h:1".into(),
            origin: origin.map(Into::into),
            key: None,
            cookie: cookie.into(),
            peer: std::net::Ipv4Addr::LOCALHOST.into(),
        }
    }
}
