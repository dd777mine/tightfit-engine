//! [tightfit-engine] API keys with settings and statistics, administrator sign-in and its `/admin/api/*` routes.
//! All state is in one JSON file; keys and the password are stored only as hashes.
use crate::{
    disk_cache::{hex_key, sha256_bytes},
    http::Req,
    json::{quote, Json},
};
use std::{
    collections::{HashMap, VecDeque},
    io::{Read, Write},
    net::IpAddr,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tightfit_hip::Res;

/// SHA-256 rounds for the password
const ROUNDS: usize = 50_000;
/// How long a sign-in lasts, seconds
const SESSION_S: u64 = 12 * 3600;
/// This many failed sign-ins in a row cause a pause
const TRIES: u32 = 5;
const LOCK_S: u64 = 60;
/// Days of detailed key statistics
const DAYS: usize = 30;

#[derive(Clone, Default)]
struct Day {
    day: u64,
    requests: u64,
    prompt: u64,
    cached: u64,
    out: u64,
}

#[derive(Clone, Default)]
struct Key {
    name: String,
    hash: String,
    prefix: String,
    note: String,
    enabled: bool,
    created: u64,
    /// Expiry time, seconds; 0 means never
    expires: u64,
    /// Limits, 0 means none: requests per minute, output tokens per request, tokens per day, concurrent requests
    rpm: u64,
    max_tokens: u64,
    daily_tokens: u64,
    parallel: u64,
    /// Reasoning effort that replaces the client's; empty keeps what the client sent
    effort: String,
    /// All models are allowed, including future ones; otherwise only `models`
    all_models: bool,
    models: Vec<String>,
    requests: u64,
    rejected: u64,
    errors: u64,
    prompt: u64,
    cached: u64,
    out: u64,
    last_used: u64,
    days: Vec<Day>,
    // In memory only
    active: u64,
    recent: VecDeque<Instant>,
}

#[derive(Default)]
struct State {
    salt: String,
    pass: String,
    keys: Vec<Key>,
    sessions: Vec<(String, u64)>,
    /// Failed sign-ins and the start of the pause, per client address
    fails: HashMap<IpAddr, (u32, Option<Instant>)>,
}

pub struct Admin {
    path: PathBuf,
    login: String,
    /// Server models: name and context
    models: Vec<(String, usize)>,
    st: Mutex<State>,
}

/// A request admitted by key: holds a place in the concurrency limit and receives the result
pub struct Lease {
    admin: Arc<Admin>,
    name: String,
    pub max_tokens: usize,
    pub effort: Option<&'static str>,
    all_models: bool,
    models: Vec<String>,
}

impl Lease {
    /// Whether this key may use the model
    pub fn allows(&self, model: &str) -> bool {
        self.all_models || self.models.iter().any(|m| m == model)
    }
    /// Request result: prompt tokens, of them from cache, output tokens
    pub fn done(&self, prompt: usize, cached: usize, out: usize) {
        self.admin.update(&self.name, |k| {
            (k.prompt, k.cached, k.out) = (k.prompt + prompt as u64, k.cached + cached as u64, k.out + out as u64);
            let d = today(k);
            (d.prompt, d.cached, d.out) = (d.prompt + prompt as u64, d.cached + cached as u64, d.out + out as u64);
        });
    }
    pub fn failed(&self) {
        self.admin.update(&self.name, |k| k.errors += 1);
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        if let Some(k) = self.admin.st.lock().unwrap().keys.iter_mut().find(|k| k.name == self.name) {
            k.active = k.active.saturating_sub(1);
        }
    }
}

/// Access refusal: HTTP status, error code, text
pub struct Denied(pub &'static str, pub &'static str, pub String);

/// Response of an administrator route
pub struct Reply {
    pub status: &'static str,
    pub body: String,
    pub cookie: Option<String>,
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn today(k: &mut Key) -> &mut Day {
    let day = now() / 86400;
    if k.days.last().is_none_or(|d| d.day != day) {
        k.days.push(Day { day, ..Default::default() });
        if k.days.len() > DAYS {
            k.days.remove(0);
        }
    }
    k.days.last_mut().unwrap()
}

fn hash(text: &str) -> String {
    hex_key(&sha256_bytes(text.as_bytes()))
}

fn password_hash(salt: &str, pass: &str) -> String {
    let mut h = sha256_bytes(format!("{salt}\0{pass}").as_bytes());
    let mut buf = [salt.as_bytes(), &[0u8; 32]].concat();
    let at = salt.len();
    for _ in 0..ROUNDS {
        buf[at..].copy_from_slice(&h);
        h = sha256_bytes(&buf);
    }
    hex_key(&h)
}

/// Comparison whose time does not depend on where the difference is
fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0
}

fn random(n: usize) -> Res<String> {
    let mut b = vec![0u8; n];
    std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b)).map_err(|e| format!("[tightfit-engine] /dev/urandom: {e}"))?;
    Ok(b.iter().map(|x| format!("{x:02x}")).collect())
}

fn effort_of(s: &str) -> Option<&'static str> {
    ["off", "low", "high", "xhigh"].into_iter().find(|x| *x == s)
}

fn obj(fields: Vec<(&str, Json)>) -> Json {
    Json::Obj(fields.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

fn n(x: u64) -> Json {
    Json::Num(x as f64)
}

fn s(x: &str) -> Json {
    Json::Str(x.to_string())
}

fn get_n(j: &Json, k: &str) -> u64 {
    j.get(k).and_then(Json::num).unwrap_or(0.0).max(0.0) as u64
}

fn get_s(j: &Json, k: &str) -> String {
    j.get(k).and_then(Json::str).unwrap_or("").to_string()
}

impl Key {
    fn new(name: &str, key: &str) -> Self {
        Self { name: name.into(), hash: hash(key), prefix: key.chars().take(12).collect(), enabled: true, created: now(), all_models: true, ..Default::default() }
    }

    /// Without the hash for the page; with the hash for the file
    fn json(&self, with_hash: bool) -> Json {
        let day = |d: &Day| obj(vec![("day", n(d.day)), ("requests", n(d.requests)), ("prompt", n(d.prompt)), ("cached", n(d.cached)), ("out", n(d.out))]);
        let mut f = vec![
            ("name", s(&self.name)),
            ("prefix", s(&self.prefix)),
            ("note", s(&self.note)),
            ("enabled", Json::Bool(self.enabled)),
            ("created", n(self.created)),
            ("expires", n(self.expires)),
            ("rpm", n(self.rpm)),
            ("max_tokens", n(self.max_tokens)),
            ("daily_tokens", n(self.daily_tokens)),
            ("parallel", n(self.parallel)),
            ("effort", s(&self.effort)),
            ("all_models", Json::Bool(self.all_models)),
            ("models", Json::Arr(self.models.iter().map(|m| s(m)).collect())),
            ("requests", n(self.requests)),
            ("rejected", n(self.rejected)),
            ("errors", n(self.errors)),
            ("prompt", n(self.prompt)),
            ("cached", n(self.cached)),
            ("out", n(self.out)),
            ("last_used", n(self.last_used)),
            ("days", Json::Arr(self.days.iter().map(day).collect())),
        ];
        f.push(if with_hash { ("hash", s(&self.hash)) } else { ("active", n(self.active)) });
        obj(f)
    }

    fn parse(j: &Json) -> Self {
        let days = j
            .get("days")
            .map_or(&[][..], Json::arr)
            .iter()
            .map(|d| Day { day: get_n(d, "day"), requests: get_n(d, "requests"), prompt: get_n(d, "prompt"), cached: get_n(d, "cached"), out: get_n(d, "out") })
            .collect();
        Self {
            name: get_s(j, "name"),
            hash: get_s(j, "hash"),
            prefix: get_s(j, "prefix"),
            note: get_s(j, "note"),
            enabled: j.get("enabled").and_then(Json::bool) != Some(false),
            created: get_n(j, "created"),
            expires: get_n(j, "expires"),
            rpm: get_n(j, "rpm"),
            max_tokens: get_n(j, "max_tokens"),
            daily_tokens: get_n(j, "daily_tokens"),
            parallel: get_n(j, "parallel"),
            effort: get_s(j, "effort"),
            all_models: j.get("all_models").and_then(Json::bool) != Some(false),
            models: j.get("models").map_or(&[][..], Json::arr).iter().filter_map(Json::str).map(Into::into).collect(),
            requests: get_n(j, "requests"),
            rejected: get_n(j, "rejected"),
            errors: get_n(j, "errors"),
            prompt: get_n(j, "prompt"),
            cached: get_n(j, "cached"),
            out: get_n(j, "out"),
            last_used: get_n(j, "last_used"),
            days,
            ..Default::default()
        }
    }

    fn usable(&self) -> bool {
        self.enabled && (self.expires == 0 || now() < self.expires)
    }
}

impl Admin {
    /// State from `<keys file>.json`; if it does not exist yet, keys from the `name:key` text file
    pub fn open(keys_file: &str, login: &str, models: Vec<(String, usize)>) -> Res<Arc<Self>> {
        let path = PathBuf::from(format!("{keys_file}.json"));
        let mut st = State::default();
        match std::fs::read_to_string(&path) {
            Ok(text) => {
                let j = Json::parse(&text).map_err(|e| format!("[tightfit-engine] {}: {e}", path.display()))?;
                (st.salt, st.pass) = (get_s(&j, "salt"), get_s(&j, "pass"));
                st.keys = j.get("keys").map_or(&[][..], Json::arr).iter().map(Key::parse).collect();
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let text = std::fs::read_to_string(keys_file).map_err(|e| format!("[tightfit-engine] keys {keys_file}: {e}"))?;
                for (i, l) in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')).enumerate() {
                    let (name, key) = l.split_once(':').map_or_else(|| (format!("key {}", i + 1), l), |(a, b)| (a.trim().to_string(), b.trim()));
                    if key.len() >= 16 {
                        st.keys.push(Key::new(&name, key));
                    }
                }
                if st.keys.is_empty() {
                    return Err(format!("[tightfit-engine] {keys_file} has no keys (at least 16 characters)"));
                }
            }
            Err(e) => return Err(format!("[tightfit-engine] {}: {e}", path.display())),
        }
        let a = Self { path, login: login.to_string(), models, st: Mutex::new(st) };
        a.save(&a.st.lock().unwrap())?;
        Ok(Arc::new(a))
    }

    pub fn keys(&self) -> usize {
        self.st.lock().unwrap().keys.len()
    }

    fn save(&self, st: &State) -> Res<()> {
        let j = obj(vec![("salt", s(&st.salt)), ("pass", s(&st.pass)), ("keys", Json::Arr(st.keys.iter().map(|k| k.json(true)).collect()))]);
        let io = |e: std::io::Error| format!("[tightfit-engine] {}: {e}", self.path.display());
        let tmp = self.path.with_extension("tmp");
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create(true).truncate(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
        o.open(&tmp).and_then(|mut f| f.write_all(j.dump().as_bytes())).map_err(io)?;
        std::fs::rename(&tmp, &self.path).map_err(io)
    }

    fn update(&self, name: &str, f: impl FnOnce(&mut Key)) {
        let mut st = self.st.lock().unwrap();
        if let Some(k) = st.keys.iter_mut().find(|k| k.name == name) {
            f(k);
            if let Err(e) = self.save(&st) {
                eprintln!("{e}");
            }
        }
    }

    /// Whether the key is valid: for the model list and metrics, does not count towards limits or statistics
    pub fn check(&self, key: &str) -> bool {
        let h = hash(key);
        self.st.lock().unwrap().keys.iter().any(|k| same(&k.hash, &h) && k.usable())
    }

    /// Whether the key may use the model (for the model list)
    pub fn allows(&self, key: &str, model: &str) -> bool {
        let h = hash(key);
        self.st.lock().unwrap().keys.iter().any(|k| same(&k.hash, &h) && k.usable() && (k.all_models || k.models.iter().any(|m| m == model)))
    }

    /// Admit a chat request by key: expiry, limits, accounting
    pub fn authorize(self: &Arc<Self>, key: &str) -> Result<Lease, Denied> {
        let h = hash(key);
        let mut st = self.st.lock().unwrap();
        let Some(k) = st.keys.iter_mut().find(|k| same(&k.hash, &h)) else {
            return Err(Denied("401 Unauthorized", "invalid_api_key", "unknown key".into()));
        };
        if !k.usable() {
            return Err(Denied("401 Unauthorized", "invalid_api_key", "the key is disabled or expired".into()));
        }
        while k.recent.front().is_some_and(|t| t.elapsed() >= Duration::from_secs(60)) {
            k.recent.pop_front();
        }
        let used = today(k);
        let spent = used.prompt - used.cached.min(used.prompt) + used.out;
        let over = if k.rpm > 0 && k.recent.len() as u64 >= k.rpm {
            Some(format!("more than {} requests per minute", k.rpm))
        } else if k.parallel > 0 && k.active >= k.parallel {
            Some(format!("more than {} concurrent requests", k.parallel))
        } else if k.daily_tokens > 0 && spent >= k.daily_tokens {
            Some(format!("daily limit of {} tokens is used up", k.daily_tokens))
        } else {
            None
        };
        if let Some(why) = over {
            k.rejected += 1;
            if let Err(e) = self.save(&st) {
                eprintln!("{e}");
            }
            return Err(Denied("429 Too Many Requests", "rate_limit_exceeded", why));
        }
        k.recent.push_back(Instant::now());
        (k.requests, k.last_used, k.active) = (k.requests + 1, now(), k.active + 1);
        today(k).requests += 1;
        let lease = Lease {
            admin: Arc::clone(self),
            name: k.name.clone(),
            max_tokens: if k.max_tokens == 0 { usize::MAX } else { k.max_tokens as usize },
            effort: effort_of(&k.effort),
            all_models: k.all_models,
            models: k.models.clone(),
        };
        if let Err(e) = self.save(&st) {
            eprintln!("{e}");
        }
        Ok(lease)
    }

    /// Whether the cookie sign-in is alive
    pub fn session(&self, r: &Req) -> bool {
        let Some(t) = r.cookie("tf") else { return false };
        let (h, at) = (hash(t), now());
        r.same_origin() && self.st.lock().unwrap().sessions.iter().any(|x| same(&x.0, &h) && x.1 > at)
    }

    fn enter(&self, st: &mut State) -> Res<String> {
        let t = random(24)?;
        st.sessions.retain(|x| x.1 > now());
        st.sessions.push((hash(&t), now() + SESSION_S));
        Ok(format!("tf={t}; HttpOnly; SameSite=Strict; Path=/; Max-Age={SESSION_S}"))
    }

    /// Routes `/admin/api/<what>`
    pub fn handle(&self, r: &Req, what: &str) -> Reply {
        let ok = |body: Json, cookie: Option<String>| Reply { status: "200 OK", body: body.dump(), cookie };
        let fail = |status: &'static str, why: &str| Reply { status, body: format!(r#"{{"error":{{"message":{}}}}}"#, quote(why)), cookie: None };
        let authed = self.session(r);
        if r.method == "GET" && what == "state" {
            let st = self.st.lock().unwrap();
            let mut f = vec![("setup", Json::Bool(st.pass.is_empty())), ("authed", Json::Bool(authed))];
            if authed {
                f.push(("login", s(&self.login)));
                f.push(("day", n(now() / 86400)));
                f.push(("models", Json::Arr(self.models.iter().map(|(id, ctx)| obj(vec![("id", s(id)), ("context", n(*ctx as u64))])).collect())));
                f.push(("keys", Json::Arr(st.keys.iter().map(|k| k.json(false)).collect())));
            }
            return ok(obj(f), None);
        }
        if r.method != "POST" || !r.same_origin() {
            return fail("403 Forbidden", "the request is not from this page");
        }
        let Ok(j) = Json::parse(if r.body.is_empty() { "{}" } else { &r.body }) else { return fail("400 Bad Request", "not JSON") };
        let mut st = self.st.lock().unwrap();
        let done = |st: &State, extra: Vec<(&str, Json)>, cookie: Option<String>| match self.save(st) {
            Ok(()) => ok(obj(extra), cookie),
            Err(e) => fail("500 Internal Server Error", &e),
        };
        match what {
            "setup" | "login" => {
                if st.fails.get(&r.peer).and_then(|x| x.1).is_some_and(|t| t.elapsed() < Duration::from_secs(LOCK_S)) {
                    return fail("429 Too Many Requests", "too many attempts, wait a minute");
                }
                let (login, pass) = (get_s(&j, "login"), get_s(&j, "password"));
                let good = if what == "setup" {
                    // Only someone who already has a key sets the first password
                    let h = hash(get_s(&j, "key").trim());
                    st.pass.is_empty() && login == self.login && st.keys.iter().any(|k| same(&k.hash, &h) && k.usable())
                } else {
                    !st.pass.is_empty() && login == self.login && same(&password_hash(&st.salt, &pass), &st.pass)
                };
                if !good {
                    // The table cannot grow without bound: finished pauses are dropped
                    if st.fails.len() > 1000 {
                        st.fails.retain(|_, x| x.1.is_some_and(|t| t.elapsed() < Duration::from_secs(LOCK_S)));
                    }
                    let f = st.fails.entry(r.peer).or_default();
                    f.0 += 1;
                    if f.0 >= TRIES {
                        *f = (0, Some(Instant::now()));
                    }
                    return fail("401 Unauthorized", if what == "setup" { "wrong login or key" } else { "wrong login or password" });
                }
                if what == "setup" {
                    if pass.chars().count() < 8 {
                        return fail("400 Bad Request", "the password must be at least 8 characters");
                    }
                    match random(16) {
                        Ok(salt) => (st.pass, st.salt) = (password_hash(&salt, &pass), salt),
                        Err(e) => return fail("500 Internal Server Error", &e),
                    }
                }
                st.fails.remove(&r.peer);
                match self.enter(&mut st) {
                    Ok(c) => done(&st, vec![], Some(c)),
                    Err(e) => fail("500 Internal Server Error", &e),
                }
            }
            _ if !authed => fail("401 Unauthorized", "sign in required"),
            "logout" => {
                st.sessions.clear();
                done(&st, vec![], Some("tf=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0".into()))
            }
            "password" => {
                let pass = get_s(&j, "password");
                if !same(&password_hash(&st.salt, &get_s(&j, "old")), &st.pass) {
                    return fail("401 Unauthorized", "the old password does not match");
                }
                if pass.chars().count() < 8 {
                    return fail("400 Bad Request", "the password must be at least 8 characters");
                }
                st.pass = password_hash(&st.salt, &pass);
                // Earlier sign-ins become invalid
                st.sessions.clear();
                match self.enter(&mut st) {
                    Ok(c) => done(&st, vec![], Some(c)),
                    Err(e) => fail("500 Internal Server Error", &e),
                }
            }
            "create" => {
                let name = get_s(&j, "name").trim().to_string();
                if name.is_empty() || name.chars().count() > 40 || st.keys.iter().any(|k| k.name == name) {
                    return fail("400 Bad Request", "name: 1 to 40 characters, no duplicates");
                }
                match random(24) {
                    Ok(r) => {
                        let key = format!("sk-tf-{r}");
                        st.keys.push(Key::new(&name, &key));
                        done(&st, vec![("key", s(&key))], None)
                    }
                    Err(e) => fail("500 Internal Server Error", &e),
                }
            }
            "update" | "delete" | "reissue" => {
                let name = get_s(&j, "name");
                let Some(i) = st.keys.iter().position(|k| k.name == name) else { return fail("404 Not Found", "no such key") };
                if what == "delete" {
                    st.keys.remove(i);
                } else if what == "reissue" {
                    // A new secret with the same settings and statistics; the old one stops working
                    return match random(24) {
                        Ok(r) => {
                            let key = format!("sk-tf-{r}");
                            (st.keys[i].hash, st.keys[i].prefix) = (hash(&key), key.chars().take(12).collect());
                            done(&st, vec![("key", s(&key))], None)
                        }
                        Err(e) => fail("500 Internal Server Error", &e),
                    };
                } else {
                    let k = &mut st.keys[i];
                    if let Some(x) = j.get("enabled").and_then(Json::bool) {
                        k.enabled = x;
                    }
                    if let Some(x) = j.get("all_models").and_then(Json::bool) {
                        k.all_models = x;
                    }
                    if let Some(x) = j.get("models") {
                        k.models = x.arr().iter().filter_map(Json::str).filter(|m| self.models.iter().any(|x| x.0 == *m)).map(Into::into).collect();
                    }
                    for (field, v) in [("rpm", &mut k.rpm), ("max_tokens", &mut k.max_tokens), ("daily_tokens", &mut k.daily_tokens), ("parallel", &mut k.parallel), ("expires", &mut k.expires)] {
                        if let Some(x) = j.get(field).and_then(Json::num) {
                            *v = x.max(0.0) as u64;
                        }
                    }
                    if let Some(x) = j.get("note").and_then(Json::str) {
                        k.note = x.chars().take(200).collect();
                    }
                    if let Some(x) = j.get("effort").and_then(Json::str) {
                        k.effort = effort_of(x).unwrap_or("").into();
                    }
                }
                done(&st, vec![], None)
            }
            _ => fail("404 Not Found", "no such page"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sign_in_keys_and_limits() {
        let dir = std::env::temp_dir().join(format!("tf_admin_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("keys").to_string_lossy().into_owned();
        std::fs::write(&file, "main:sk-tf-0123456789abcdef\n").unwrap();
        let a = Admin::open(&file, "boss", vec![("m1".into(), 100)]).unwrap();
        let post = |what: &str, body: &str, cookie: &str| a.handle(&Req::test("POST", body, cookie, None), what);
        // Only a key owner sets the password
        assert_eq!(post("setup", r#"{"login":"boss","password":"longpassword","key":"sk-tf-wrong-key-12345"}"#, "").status, "401 Unauthorized");
        let r = post("setup", r#"{"login":"boss","password":"longpassword","key":"sk-tf-0123456789abcdef"}"#, "");
        assert_eq!(r.status, "200 OK", "{}", r.body);
        let cookie = r.cookie.unwrap();
        let cookie = cookie.split(';').next().unwrap();
        assert_eq!(post("setup", r#"{"login":"boss","password":"other-password","key":"sk-tf-0123456789abcdef"}"#, "").status, "401 Unauthorized");
        assert_eq!(post("login", r#"{"login":"boss","password":"wrong-password"}"#, "").status, "401 Unauthorized");
        assert_eq!(post("login", r#"{"login":"boss","password":"longpassword"}"#, "").status, "200 OK");
        assert_eq!(post("create", r#"{"name":"x"}"#, "").status, "401 Unauthorized");
        // A foreign page does not work even with the cookie
        assert_eq!(a.handle(&Req::test("POST", r#"{"name":"x"}"#, cookie, Some("http://evil")), "create").status, "403 Forbidden");
        let r = post("create", r#"{"name":"x"}"#, cookie);
        let key = Json::parse(&r.body).unwrap().get("key").and_then(Json::str).unwrap().to_string();
        assert_eq!(post("update", r#"{"name":"x","rpm":2,"parallel":1,"max_tokens":7,"effort":"low"}"#, cookie).status, "200 OK");
        let l = a.authorize(&key).ok().unwrap();
        assert_eq!((l.max_tokens, l.effort), (7, Some("low")));
        assert_eq!(a.authorize(&key).err().unwrap().1, "rate_limit_exceeded", "second concurrent");
        l.done(100, 40, 5);
        drop(l);
        drop(a.authorize(&key).ok().unwrap());
        assert_eq!(a.authorize(&key).err().unwrap().0, "429 Too Many Requests", "third per minute");
        // Everything survives a restart, keys are in the file only as hashes
        let b = Admin::open(&file, "boss", vec![("m1".into(), 100)]).unwrap();
        let text = std::fs::read_to_string(format!("{file}.json")).unwrap();
        assert!(b.check(&key) && !text.contains(&key) && !text.contains("longpassword"));
        assert!(text.contains("\"prompt\": 100") && text.contains("\"rejected\": 2"));
        assert_eq!(post("update", r#"{"name":"x","enabled":false}"#, cookie).status, "200 OK");
        assert!(!a.check(&key));
        // Model list and reissue
        assert_eq!(post("update", r#"{"name":"x","enabled":true,"all_models":false,"models":["none"]}"#, cookie).status, "200 OK");
        assert!(a.check(&key) && !a.allows(&key, "m1"));
        assert_eq!(post("update", r#"{"name":"x","models":["m1"]}"#, cookie).status, "200 OK");
        assert!(a.allows(&key, "m1") && !a.allows(&key, "m2"));
        let r = post("reissue", r#"{"name":"x"}"#, cookie);
        let fresh = Json::parse(&r.body).unwrap().get("key").and_then(Json::str).unwrap().to_string();
        assert!(!a.check(&key) && a.allows(&fresh, "m1"));
        assert_eq!(post("delete", r#"{"name":"x"}"#, cookie).status, "200 OK");
        assert_eq!(a.keys(), 1);
        // Failed sign-ins pause only the address they came from
        let wrong = r#"{"login":"boss","password":"wrong-password"}"#;
        for _ in 0..TRIES {
            post("login", wrong, "");
        }
        let right = r#"{"login":"boss","password":"longpassword"}"#;
        assert_eq!(post("login", right, "").status, "429 Too Many Requests");
        let mut other = Req::test("POST", right, "", None);
        other.peer = [192, 0, 2, 7].into();
        assert_eq!(a.handle(&other, "login").status, "200 OK");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
