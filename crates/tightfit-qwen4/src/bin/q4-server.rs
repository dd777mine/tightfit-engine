//! Qwen4 server: OpenAI-compatible /v1/chat/completions with tools, a page with chat and metrics. Listens on 127.0.0.1 and the TIGHTFIT_HOST address.
//! usage: q4-server [model folder] [port]; defaults: TIGHTFIT_MODEL or models/qwen4-gsq; TIGHTFIT_HOST: local network address, TIGHTFIT_CTX: context (up to 262144), TIGHTFIT_CACHE: GB of RAM (active), TIGHTFIT_CACHE_DIR / TIGHTFIT_CACHE_DISK_GB / TIGHTFIT_CACHE_TTL_DAYS: SSD cache, TIGHTFIT_KEYS: API key file (admin at /admin), TIGHTFIT_ADMIN: administrator login, TIGHTFIT_WIDTH and TIGHTFIT_FLOOR: drafter batch and threshold
use std::{
    collections::VecDeque,
    fmt::Write,
    net::{TcpListener, TcpStream},
    path::PathBuf,
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc, Arc, Condvar, Mutex,
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use tightfit_hip::Res;
use tightfit_qwen4::{
    admin::{Admin, Lease},
    chat::{self, Msg},
    disk_cache::DiskStore,
    draft::{Drafter, Weights},
    files,
    gen::{Gen, Prompt, Sampling, Stats},
    heat,
    http::{self, Req},
    json::{quote, Json},
    past::{self, Dialog, Past},
    session::{Cache, Snap},
    tok::{self, Tok},
    vision::{EncodedImg, ImgCache, VisGpuSession, VisPreproc, Vision},
    Engine, Opts,
};

const ADMIN_PAGE: &str = include_str!("../admin.html");
const PAGE: &str = include_str!("../page.html");
const MODEL: &str = "qwen4-35b-a3b";

/// Model name in a request: the name itself or its variant with a quant suffix (`qwen4-35b-a3b-gsq-…`)
fn known(model: &str) -> bool {
    model == MODEL || model.strip_prefix(MODEL).is_some_and(|x| x.starts_with('-'))
}

/// Model card for `/v1/models`
fn model_card(ctx: usize) -> String {
    format!(r#"{{"id":"{MODEL}","object":"model","created":1765497600,"owned_by":"tightfit-engine","context_length":{ctx},"max_model_len":{ctx}}}"#)
}

/// Error in the OpenAI form: clients parse `type` and `code`
fn api_error(s: &TcpStream, status: &str, kind: &str, code: &str, msg: &str) {
    http::send(s, status, "application/json", &format!(r#"{{"error":{{"message":{},"type":"{kind}","code":"{code}"}}}}"#, quote(msg)));
}

/// Limit on concurrent connections: the server may be open to the network
const MAX_CONN: usize = 64;

/// What is shown on the page
#[derive(Default)]
struct Live {
    phase: &'static str,
    read: usize,
    now: Stats,
    info: String,
    past: Vec<Stats>,
    total_in: usize,
    total_out: usize,
    /// Evicted chats in memory and how many bytes they take
    cache: (usize, usize),
    /// Records on SSD and how many bytes they take on disk
    disk: (usize, usize),
    /// Waiting in the queue behind the current answer
    queued: usize,
    /// Active parallel slots on the GPU
    active: usize,
}
struct VisJob {
    pre: VisPreproc,
    done: Arc<(Mutex<Option<Res<EncodedImg>>>, Condvar)>,
}
enum SchedMsg {
    Ready(Prepared),
    Vis(VisJob),
}
struct Shared {
    tk: Arc<Tok>,
    past: Arc<Mutex<Past>>,
    vis: Option<Arc<Vision>>,
    img_cache: Arc<Mutex<ImgCache>>,
    live: Arc<Mutex<Live>>,
    sched_tx: mpsc::Sender<SchedMsg>,
    ctx: usize,
}
struct Prepared {
    s: TcpStream,
    /// Key the request came with: limits and statistics; None for an administrator sign-in or a server without keys
    lease: Option<Lease>,
    msgs: Vec<Msg>,
    tools: Vec<Json>,
    effort: &'static str,
    smp: Sampling,
    streaming: bool,
    has_images: bool,
    head: Vec<i32>,
    head_len: usize,
    open_len: usize,
    alt_heads: Vec<(&'static str, Vec<i32>)>,
    prompt_text: Vec<i32>,
    mm_prompt: Option<Prompt>,
    sys: usize,
    plen: usize,
    max: usize,
    stamp: u128,
    secs: u64,
    id: String,
    alive: bool,
}
impl Prepared {
    /// Where to take shared cache marks: right after the tools (one for all chats with the same set, whatever
    /// the system prompt is) and at the end of the system part
    fn marks(&self) -> [usize; 2] {
        [if self.head_len >= SHARE_MIN { self.head_len } else { 0 }, self.sys]
    }
    /// Tokens by which the beginning of a chat is recognised
    fn key_toks(&self) -> &[i32] {
        match &self.mm_prompt {
            Some(mp) if !mp.cache_tokens.is_empty() => &mp.cache_tokens,
            Some(mp) => &mp.tokens,
            None => &self.prompt_text,
        }
    }
}
enum SlotStage {
    Init,
    Prefill(tightfit_qwen4::gen::PrefillState),
    Decode(tightfit_qwen4::gen::DecState),
}
/// A system beginning shorter than this is cheaper to read again than to wait for
const SHARE_MIN: usize = 512;

/// A taken connection: released on any exit from the handler
struct Slot(Arc<AtomicUsize>);
impl Drop for Slot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

struct ActiveSlot {
    req: Prepared,
    stage: SlotStage,
    parked: Option<tightfit_qwen4::session::ParkedSlot>,
    toks: Vec<i32>,
    part: Vec<u8>,
    thinking: bool,
    call: Option<String>,
    /// [tightfit-engine] Stream of call arguments to the client (stream only)
    cs: Option<chat::CallStream>,
    m: Msg,
    st: Stats,
    last_io: Instant,
    /// [tightfit-engine] Engine slot (an agent on the GPU)
    eslot: Option<usize>,
    /// [tightfit-engine] When it got into the queue or received a slot
    since: Instant,
}
/// How many chats to remember verbatim and how many tokens/batch per slice under contention
const DIALOGS: usize = 16;
const SLICE_DECODE: usize = 16;
const SLICE_PREFILL: usize = 512;

fn stats(s: &Stats) -> String {
    let r = |n: usize, t: f64| if t > 0.0 { n as f64 / t } else { 0.0 };
    format!(
        r#"{{"prompt":{},"cached":{},"prompt_s":{:.3},"prompt_tps":{:.1},"out":{},"out_s":{:.3},"out_tps":{:.1},"steps":{},"drafted":{},"accepted":{},"draft_s":{:.3}}}"#,
        s.prompt,
        s.cached,
        s.prompt_s,
        r(s.prompt - s.cached, s.prompt_s),
        s.out,
        s.out_s,
        r(s.out, s.out_s),
        s.steps,
        s.drafted,
        s.accepted,
        s.draft_s
    )
}
/// Clocks, temperature and power from sysfs
fn gpu() -> String {
    let d = "/sys/class/drm/card0/device";
    let get = |p: String| std::fs::read_to_string(p).ok().and_then(|s| s.trim().parse::<f64>().ok()).unwrap_or(0.0);
    let h = std::fs::read_dir(format!("{d}/hwmon")).ok().and_then(|mut x| x.next()).and_then(|x| x.ok()).map(|x| x.path().display().to_string()).unwrap_or_default();
    let mclk = std::fs::read_to_string(format!("{d}/pp_dpm_mclk"))
        .ok()
        .and_then(|s| s.lines().find(|l| l.contains('*')).and_then(|l| l.split_whitespace().nth(1)).map(|x| x.trim_end_matches("Mhz").to_string()))
        .unwrap_or("0".into());
    format!(
        r#"{{"busy":{},"sclk":{},"mclk":{},"temp":{},"watt":{:.1}}}"#,
        get(format!("{d}/gpu_busy_percent")),
        get(format!("{h}/freq1_input")) / 1e6,
        mclk.parse::<f64>().unwrap_or(0.0),
        get(format!("{h}/temp1_input")) / 1e3,
        get(format!("{h}/power1_average")).max(get(format!("{h}/power1_input"))) / 1e6
    )
}
fn error(s: &TcpStream, code: &str, e: &str) {
    http::send(s, code, "application/json", &format!(r#"{{"error":{{"message":{}}}}}"#, quote(e)));
}

fn prepare(s: TcpStream, r: &Req, sh: &Shared, incoming: &AtomicUsize, lease: Option<Lease>) {
    let (j, msgs) = match Json::parse(&r.body).and_then(|j| chat::messages(&j).map(|m| (j, m))) {
        Ok(x) => x,
        Err(e) => return error(&s, "400 Bad Request", &e),
    };
    if let Some(m) = j.get("model").and_then(Json::str).filter(|m| !m.is_empty() && !known(m)) {
        return api_error(&s, "404 Not Found", "invalid_request_error", "model_not_found", &format!("no model {m}; available: {MODEL}"));
    }
    if lease.as_ref().is_some_and(|l| !l.allows(MODEL)) {
        return api_error(&s, "403 Forbidden", "invalid_request_error", "model_not_allowed", &format!("model {MODEL} is not allowed for this key"));
    }
    let tools = chat::tools(&j);
    let num = |k: &str, d: f64| j.get(k).and_then(Json::num).unwrap_or(d);
    let off = j.get("enable_thinking").or(j.get("chat_template_kwargs").and_then(|k| k.get("enable_thinking"))).and_then(Json::bool) == Some(false);
    let effort = match j.get("reasoning_effort").and_then(Json::str) {
        _ if off => "off",
        Some("none" | "off" | "minimal") => "off",
        Some("low") => "low",
        Some("xhigh" | "max") => "xhigh",
        _ => "high",
    };
    let effort = lease.as_ref().and_then(|l| l.effort).unwrap_or(effort);
    // Which reasoning effort the client asked for and which was applied: an unclear or missing field silently gives high
    // Cut to a short piece: the client controls the length
    let asked = |k: &str| j.get(k).map_or_else(|| "none".into(), Json::dump).chars().take(40).collect::<String>();
    println!("[tightfit-engine] effort: reasoning_effort={} reasoningEffort={} enable_thinking={}, applied {effort}", asked("reasoning_effort"), asked("reasoningEffort"), asked("enable_thinking"));
    let now = || SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    let smp = Sampling {
        temp: num("temperature", 0.6) as f32,
        top_p: num("top_p", 0.95) as f32,
        top_k: num("top_k", 20.0).clamp(1.0, 64.0) as usize,
        seed: j.get("seed").and_then(Json::num).map_or_else(|| now().as_nanos() as u64, |x| x as u64),
    };
    let streaming = j.get("stream").and_then(Json::bool) == Some(true);
    // Whether past reasoning arrives: without it the history after a restart does not match the cache
    let answers = msgs.iter().filter(|m| m.role == "assistant");
    println!(
        "[tightfit-engine] history: messages {}, assistant answers {}, of them with reasoning {} ({} bytes), tools {}",
        msgs.len(),
        answers.clone().count(),
        answers.clone().filter(|m| !m.think.is_empty()).count(),
        answers.map(|m| m.think.len()).sum::<usize>(),
        tools.len()
    );
    let has_images = msgs.iter().any(|m| !m.images.is_empty());
    let head = chat::head(&sh.tk, effort, &tools);
    let open_len = chat::open(&sh.tk, effort).len();
    let mut use_head = head.clone();
    let mut alt_heads = Vec::new();
    let mut prompt_text = Vec::new();
    let mut mm_prompt: Option<Prompt> = None;
    let sys: usize;
    let (stamp, secs) = (now().as_micros(), now().as_secs());
    let id = format!("chatcmpl-{stamp}");
    let mut streamed = false;
    let fail = |s: &TcpStream, streamed: bool, msg: &str| {
        if streamed {
            http::event(s, &format!(r#"{{"error":{{"message":{}}}}}"#, quote(msg)));
        } else {
            error(s, "400 Bad Request", msg);
        }
    };
    // First look for an exact head match, otherwise the same chat under another reasoning effort (so the KV cache is not lost)
    let heads: Vec<(&'static str, Vec<i32>)> = ["off", "low", "high", "xhigh"].into_iter().filter(|&e| e != effort).map(|e| (e, chat::head(&sh.tk, e, &tools))).collect();
    let keys: Vec<past::Key> = msgs.iter().map(past::key).collect();
    let old = {
        let p = sh.past.lock().unwrap();
        p.iter()
            .rev()
            .filter(|d| (d.head == head || heads.iter().any(|(_, h)| *h == d.head)) && keys.len() > d.keys.len() && keys.starts_with(&d.keys))
            .max_by_key(|d| (d.keys.len(), usize::from(d.head == head)))
            .cloned()
    };
    if has_images {
        let Some(v) = sh.vis.as_ref() else {
            return error(&s, "400 Bad Request", "the model was started without mmproj and cannot read images");
        };
        if streaming {
            if !(http::stream(&s)
                && http::event(
                    &s,
                    &format!(r#"{{"id":"{id}","object":"chat.completion.chunk","created":{secs},"model":"{MODEL}","choices":[{{"index":0,"delta":{{"role":"assistant"}},"finish_reason":null}}]}}"#),
                ))
            {
                return;
            }
            streamed = true;
        }
        {
            let mut l = sh.live.lock().unwrap();
            if l.phase == "idle" {
                (l.phase, l.read, l.now) = ("vision", 0, Stats::default());
            }
        }
        let t_v = Instant::now();
        let done_v = std::sync::atomic::AtomicBool::new(false);
        let res_mm = std::thread::scope(|sc| {
            if streamed {
                let (done_r, s_r) = (&done_v, &s);
                sc.spawn(move || {
                    while !done_r.load(Ordering::Relaxed) {
                        std::thread::sleep(std::time::Duration::from_secs(2));
                        if !done_r.load(Ordering::Relaxed) && !http::note(s_r, "vision") {
                            break;
                        }
                    }
                });
            }
            let mut gpu_exec = |pre: VisPreproc| -> Res<EncodedImg> {
                let done = Arc::new((Mutex::new(None), Condvar::new()));
                sh.sched_tx.send(SchedMsg::Vis(VisJob { pre, done: Arc::clone(&done) })).map_err(|_| "[tightfit-engine] the scheduler has stopped".to_string())?;
                let (m, cv) = &*done;
                let mut g = m.lock().unwrap();
                while g.is_none() {
                    g = cv.wait(g).unwrap();
                }
                g.as_ref().unwrap().clone()
            };
            let note = old.as_ref().filter(|d| d.effort != effort && effort != "off").map_or_else(Vec::new, |_| chat::effort_note(&sh.tk, effort));
            let known = old.as_ref().map(|d| (&d.seen, d.keys.len(), &note[..]));
            let r = chat::prompt_mm(&sh.tk, &msgs, effort, &tools, &mut |u| v.encode_url_with(u, &sh.img_cache, Some(&mut gpu_exec)), known);
            done_v.store(true, Ordering::Relaxed);
            r
        });
        {
            let mut l = sh.live.lock().unwrap();
            if l.phase == "vision" {
                l.phase = "idle";
            }
        }
        let (mp, at) = match res_mm {
            Ok(x) => x,
            Err(e) => return fail(&s, streamed, &e),
        };
        if !mp.emb_spans.is_empty() {
            let patches: usize = mp.emb_spans.iter().map(|x| x.1.len() / 2048).sum();
            println!("[tightfit-engine] vision: {} images ({patches} tok) in {:.2} s", mp.emb_spans.len(), t_v.elapsed().as_secs_f64());
        }
        sys = at;
        if let Some(d) = &old {
            use_head = d.head.clone();
        }
        mm_prompt = Some(mp);
    } else {
        let old_hit = old.is_some();
        let (p, at) = match old {
            Some(d) => {
                use_head = d.head.clone();
                let note = if d.effort != effort && effort != "off" { chat::effort_note(&sh.tk, effort) } else { Vec::new() };
                ([&d.seen.tokens[..], &[tok::IM_END], &sh.tk.encode("\n"), &chat::turns(&sh.tk, &msgs[d.keys.len()..]), &note, &chat::open(&sh.tk, effort)].concat(), 0)
            }
            None => chat::prompt(&sh.tk, &msgs, effort, &tools),
        };
        if !old_hit && p.len() >= 128 {
            alt_heads = heads;
        }
        if !old_hit && p.len() >= 1024 {
            let past_g = sh.past.lock().unwrap();
            if !past_g.is_empty() {
                if let Some((k, d)) = past_g.iter().map(|d| (p.iter().zip(&d.seen.tokens).take_while(|(a, b)| a == b).count(), d)).max_by_key(|x| x.0) {
                    let same_m = keys.iter().zip(&d.keys).take_while(|(a, b)| a == b).count();
                    let role = msgs.get(same_m).map_or("?", |m| m.role.as_str());
                    let prev_s = sh.tk.decode(&d.seen.tokens[k.saturating_sub(4)..(k + 8).min(d.seen.tokens.len())]).replace('\n', "\\n");
                    let next_s = sh.tk.decode(&p[k.saturating_sub(4)..(k + 8).min(p.len())]).replace('\n', "\\n");
                    println!(
                        "[tightfit-engine] cache-diag: prompt={} sys={at} head={} old=false head_eq={} same_msg={}/{}vs{} role={role} common={k} prev={prev_s:?} next={next_s:?}",
                        p.len(),
                        head.len(),
                        d.head == head,
                        same_m,
                        msgs.len(),
                        d.keys.len()
                    );
                }
            }
        }
        prompt_text = p;
        sys = at;
    }
    let plen = mm_prompt.as_ref().map_or(prompt_text.len(), |p| p.tokens.len());
    if plen + 32 > sh.ctx {
        return fail(&s, streamed, &format!("the chat is {} tokens, the context is {}", plen, sh.ctx));
    }
    let max = (num("max_completion_tokens", num("max_tokens", 1e9)) as usize).clamp(1, sh.ctx - plen).min(lease.as_ref().map_or(usize::MAX, |l| l.max_tokens)).max(1);
    if streaming
        && !streamed
        && !(http::stream(&s)
            && http::event(
                &s,
                &format!(r#"{{"id":"{id}","object":"chat.completion.chunk","created":{secs},"model":"{MODEL}","choices":[{{"index":0,"delta":{{"role":"assistant"}},"finish_reason":null}}]}}"#),
            ))
    {
        return;
    }
    let job = Prepared {
        s,
        lease,
        msgs,
        tools,
        effort,
        smp,
        streaming,
        has_images,
        head_len: use_head.len(),
        head: use_head,
        open_len,
        alt_heads,
        prompt_text,
        mm_prompt,
        sys,
        plen,
        max,
        stamp,
        secs,
        id,
        alive: true,
    };
    incoming.fetch_add(1, Ordering::Relaxed);
    if sh.sched_tx.send(SchedMsg::Ready(job)).is_err() {
        incoming.fetch_sub(1, Ordering::Relaxed);
    }
}

fn emit_token(sl: &mut ActiveSlot, tk: &Tok, t: i32, st: &Stats, live: &Mutex<Live>, active_n: usize) -> bool {
    {
        let mut l = live.lock().unwrap();
        (l.phase, l.active, l.now) = ("write", active_n, *st);
    }
    sl.toks.push(t);
    sl.last_io = Instant::now();
    let chunk = |delta: &str, fin: &str| {
        format!(r#"{{"id":"{}","object":"chat.completion.chunk","created":{},"model":"{MODEL}","choices":[{{"index":0,"delta":{delta},"finish_reason":{fin}}}]}}"#, sl.req.id, sl.req.secs)
    };
    match t {
        tok::THINK_END => {
            sl.thinking = false;
            return true;
        }
        chat::CALL if !sl.thinking => {
            sl.call = Some(String::new());
            sl.cs = sl.req.streaming.then(chat::CallStream::default);
            return true;
        }
        chat::CALL_END if sl.call.is_some() => {
            let raw = sl.call.take().unwrap();
            if let Some(mut cs) = sl.cs.take().filter(|c| c.started()) {
                // [tightfit-engine] The name and the beginning of the arguments already went to the client: send the rest
                let tail = cs.finish(&raw, &sl.req.tools);
                if !tail.is_empty() {
                    let k = sl.m.calls.len();
                    sl.req.alive = http::event(&sl.req.s, &chunk(&format!(r#"{{"tool_calls":[{{"index":{k},"function":{{"arguments":{}}}}}]}}"#, quote(&tail)), "null"));
                }
                match chat::parse_call(&raw, &sl.req.tools, format!("call_{}_{}", sl.req.stamp, sl.m.calls.len())) {
                    Some(c) => sl.m.calls.push(c),
                    None => sl.m.text += &format!("<tool_call>{raw}</tool_call>"),
                }
                return sl.req.alive;
            }
            let Some(c) = chat::parse_call(&raw, &sl.req.tools, format!("call_{}_{}", sl.req.stamp, sl.m.calls.len())) else {
                let raw = format!("<tool_call>{raw}</tool_call>");
                if sl.req.streaming {
                    sl.req.alive = http::event(&sl.req.s, &chunk(&format!(r#"{{"content":{}}}"#, quote(&raw)), "null"));
                }
                sl.m.text += &raw;
                return sl.req.alive;
            };
            if sl.req.streaming {
                let one = format!(
                    r#"{{"index":{},"id":{},"type":"function","function":{{"name":{},"arguments":{}}}}}"#,
                    sl.m.calls.len(),
                    quote(&c.id),
                    quote(&c.name),
                    quote(&Json::Obj(c.args.clone()).dump())
                );
                sl.req.alive = http::event(&sl.req.s, &chunk(&format!(r#"{{"tool_calls":[{one}]}}"#), "null"));
            }
            sl.m.calls.push(c);
            return sl.req.alive;
        }
        _ => {}
    }
    sl.part.extend_from_slice(tk.bytes(t));
    let ok = match std::str::from_utf8(&sl.part) {
        Ok(_) => sl.part.len(),
        Err(e) if e.error_len().is_none() => e.valid_up_to(),
        Err(_) => sl.part.len(),
    };
    let piece = String::from_utf8_lossy(&sl.part[..ok]).into_owned();
    sl.part.drain(..ok);
    if let Some(c) = &mut sl.call {
        *c += &piece;
        if sl.req.streaming {
            let (name, delta) = match &mut sl.cs {
                Some(cs) => cs.feed(c, &sl.req.tools, false),
                None => (None, String::new()),
            };
            let k = sl.m.calls.len();
            if let Some(n) = name {
                let id = format!("call_{}_{}", sl.req.stamp, k);
                sl.req.alive =
                    http::event(&sl.req.s, &chunk(&format!(r#"{{"tool_calls":[{{"index":{k},"id":{},"type":"function","function":{{"name":{},"arguments":""}}}}]}}"#, quote(&id), quote(&n)), "null"));
            }
            if !delta.is_empty() {
                sl.req.alive = http::event(&sl.req.s, &chunk(&format!(r#"{{"tool_calls":[{{"index":{k},"function":{{"arguments":{}}}}}]}}"#, quote(&delta)), "null"));
            } else {
                sl.req.alive = http::note(&sl.req.s, "call");
            }
        }
    } else if !piece.is_empty() {
        let key = if sl.thinking { "reasoning_content" } else { "content" };
        if sl.thinking { &mut sl.m.think } else { &mut sl.m.text }.push_str(&piece);
        if sl.req.streaming {
            sl.req.alive = http::event(&sl.req.s, &chunk(&format!(r#"{{"{key}":{}}}"#, quote(&piece)), "null"));
        }
    }
    sl.req.alive
}

fn finish_slot(mut sl: ActiveSlot, g: &mut Gen, sh: &Shared, mut st: Stats) {
    if st.out == 0 {
        st.prompt = g.e.pos().max(st.cached);
    }
    if let Some(l) = &sl.req.lease {
        l.done(st.prompt, st.cached, st.out);
    }
    {
        let mut l = sh.live.lock().unwrap();
        l.now = st;
        l.total_in += g.e.pos().min(st.prompt).saturating_sub(st.cached);
        l.total_out += st.out;
        l.past.push(st);
        if l.past.len() > 50 {
            l.past.remove(0);
        }
    }
    if st.out == 0 {
        println!("[tightfit-engine] the client left while reading, read {} of {}", g.e.pos(), sl.req.plen);
        if g.e.pos() >= 128 {
            if let Err(e) = g.persist_tail() {
                eprintln!("[tightfit-engine] {e}");
            }
        }
        let mut l = sh.live.lock().unwrap();
        l.cache = g.cached();
        l.disk = g.disk_cached();
        return;
    }
    // [tightfit-engine] The call was cut off by the token limit. If the name has not reached the client yet, send the raw text rather than lose it;
    // if it has, the arguments stay unclosed: the client sees a broken call and does not save a truncated file.
    if let Some(raw) = sl.call.take() {
        if !sl.cs.as_ref().is_some_and(|c| c.started()) {
            let raw = format!("<tool_call>{raw}");
            if sl.req.streaming && sl.req.alive {
                let e = format!(
                    r#"{{"id":"{}","object":"chat.completion.chunk","created":{},"model":"{MODEL}","choices":[{{"index":0,"delta":{{"content":{}}},"finish_reason":null}}]}}"#,
                    sl.req.id,
                    sl.req.secs,
                    quote(&raw)
                );
                sl.req.alive = http::event(&sl.req.s, &e);
            }
            sl.m.text += &raw;
        }
    }
    let fin = if st.out >= sl.req.max && sl.req.alive {
        r#""length""#
    } else if sl.m.calls.is_empty() {
        r#""stop""#
    } else {
        r#""tool_calls""#
    };
    let one = |k: usize, c: &chat::Call| {
        format!(r#"{{"index":{k},"id":{},"type":"function","function":{{"name":{},"arguments":{}}}}}"#, quote(&c.id), quote(&c.name), quote(&Json::Obj(c.args.clone()).dump()))
    };
    let calls = sl.m.calls.iter().enumerate().map(|(k, c)| one(k, c)).collect::<Vec<_>>().join(",");
    let (text, think) = (sl.m.text.clone(), sl.m.think.clone());
    let mut all = sl.req.msgs;
    all.push(sl.m);
    {
        let mut seen = sl.req.mm_prompt.unwrap_or_else(|| {
            let mut p = Prompt::default();
            p.push_text(&sl.req.prompt_text);
            p
        });
        seen.push_text(&sl.toks);
        let keys = all.iter().map(past::key).collect();
        sh.past.lock().unwrap().push(Dialog { keys, seen, head: sl.req.head, effort: sl.req.effort });
    }
    println!(
        "[tightfit-engine] prompt {} (from cache {}) in {:.1} s, output {} in {:.1} s ({:.1} tok/s), tokens per pass {:.2}",
        st.prompt,
        st.cached,
        st.prompt_s,
        st.out,
        st.out_s,
        st.out as f64 / st.out_s.max(1e-9),
        st.out as f64 / st.steps.max(1) as f64
    );
    let usage = format!(r#"{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{},"prompt_tokens_details":{{"cached_tokens":{}}}}}"#, st.prompt, st.out, st.prompt + st.out, st.cached);
    if sl.req.streaming {
        let e = format!(r#"{{"id":"{}","object":"chat.completion.chunk","created":{},"model":"{MODEL}","choices":[{{"index":0,"delta":{{}},"finish_reason":{fin}}}]"#, sl.req.id, sl.req.secs);
        http::event(&sl.req.s, &format!(r#"{e},"usage":{usage},"timings":{}}}"#, stats(&st)));
        http::event(&sl.req.s, "[DONE]");
    } else {
        let calls = if calls.is_empty() { String::new() } else { format!(r#","tool_calls":[{calls}]"#) };
        http::send(
            &sl.req.s,
            "200 OK",
            "application/json",
            &format!(
                r#"{{"id":"{}","object":"chat.completion","created":{},"model":"{MODEL}","choices":[{{"index":0,"message":{{"role":"assistant","content":{},"reasoning_content":{}{calls}}},"finish_reason":{fin}}}],"usage":{usage},"timings":{}}}"#,
                sl.req.id,
                sl.req.secs,
                quote(&text),
                quote(&think),
                stats(&st)
            ),
        );
    }
    if let Err(e) = g.persist_tail() {
        eprintln!("[tightfit-engine] {e}");
    }
    let mut l = sh.live.lock().unwrap();
    l.cache = g.cached();
    l.disk = g.disk_cached();
}

fn slot_error(sl: ActiveSlot, g: &mut Gen, e: &str) {
    g.forget();
    eprintln!("[tightfit-engine] {e}");
    if let Some(l) = &sl.req.lease {
        l.failed();
    }
    if sl.req.streaming {
        http::event(&sl.req.s, &format!(r#"{{"error":{{"message":{}}}}}"#, quote(e)));
    } else {
        error(&sl.req.s, "500 Internal Server Error", e);
    }
}

struct VisWork {
    sess: VisGpuSession,
    done: Arc<(Mutex<Option<Res<EncodedImg>>>, Condvar)>,
}

fn finish_vis(done: &Arc<(Mutex<Option<Res<EncodedImg>>>, Condvar)>, res: Res<EncodedImg>) {
    let (m, cv) = &**done;
    *m.lock().unwrap() = Some(res);
    cv.notify_all();
}

/// Prompt reading: preparation (cache, place in memory) and one batch. Returns (answer finished, error)
/// Put a chat in place: prefix from the cache and prompt reading state
fn read_init(g: &mut Gen, sh: &Shared, sl: &mut ActiveSlot, active_n: usize) -> Res<()> {
    if matches!(sl.stage, SlotStage::Init) {
        if !sl.req.has_images && !sl.req.alt_heads.is_empty() && sl.req.prompt_text.len() > sl.req.head_len + sl.req.open_len {
            let base_m = g.match_len(&sl.req.prompt_text);
            let body = &sl.req.prompt_text[sl.req.head_len..sl.req.prompt_text.len() - sl.req.open_len];
            let mut best: Option<(&'static str, Vec<i32>, usize)> = None;
            for (ae, ah) in std::mem::take(&mut sl.req.alt_heads) {
                let cand = [&ah[..], body].concat();
                let m = g.match_len(&cand);
                if m > base_m + 256 && best.as_ref().is_none_or(|b| m > b.2) {
                    best = Some((ae, ah, m));
                }
            }
            if let Some((ae, ah, m)) = best {
                let note = if sl.req.effort != "off" { chat::effort_note(&sh.tk, sl.req.effort) } else { Vec::new() };
                let open = &sl.req.prompt_text[sl.req.prompt_text.len() - sl.req.open_len..];
                let body_end = sl.req.prompt_text.len() - sl.req.open_len;
                let new_p = [&ah[..], &sl.req.prompt_text[sl.req.head_len..body_end], &note, open].concat();
                sl.req.sys = (sl.req.sys as isize + ah.len() as isize - sl.req.head_len as isize).max(0) as usize;
                sl.req.head_len = ah.len();
                sl.req.head = ah;
                sl.req.prompt_text = new_p;
                sl.req.plen = sl.req.prompt_text.len();
                sl.req.max = sl.req.max.min(sh.ctx.saturating_sub(sl.req.plen)).max(1);
                sl.st.prompt = sl.req.plen;
                println!("[tightfit-engine] effort-level cache: saved a prefix of {m} tok ({ae} -> {})", sl.req.effort);
            }
        }
        {
            let mut l = sh.live.lock().unwrap();
            (l.phase, l.active, l.read, l.now) = ("load", active_n, 0, sl.st);
        }
        {
            let cached = g.seat(sl.req.key_toks())?;
            sl.st.cached = cached;
            sh.live.lock().unwrap().now.cached = cached;
            let ps = g.prefill_init(sl.req.plen, cached, &sl.req.marks(), &sl.req.smp);
            sl.stage = SlotStage::Prefill(ps);
        }
    }
    Ok(())
}

fn read_step(g: &mut Gen, sh: &Shared, sl: &mut ActiveSlot, active_n: usize, multi: bool) -> (Option<Stats>, Option<String>) {
    if let Err(e) = read_init(g, sh, sl, active_n) {
        return (None, Some(e));
    }
    let mut finished: Option<Stats> = None;
    let mut err: Option<String> = None;
    let SlotStage::Prefill(ps) = &mut sl.stage else { return (None, None) };
    {
        let mut l = sh.live.lock().unwrap();
        (l.phase, l.active, l.read, l.now) = ("read", active_n, ps.at, sl.st);
    }
    let t_step = Instant::now();
    let max_b = if multi { SLICE_PREFILL } else { tightfit_qwen4::engine::BATCH };
    let (toks_sl, ct, cr, emb, cached) = match &sl.req.mm_prompt {
        Some(mp) => {
            (&mp.tokens[ps.cached..], (!mp.cache_tokens.is_empty()).then(|| &mp.cache_tokens[ps.cached..]), (!mp.coords.is_empty()).then(|| &mp.coords[ps.cached..]), &mp.emb_spans[..], ps.cached)
        }
        None => (&sl.req.prompt_text[ps.cached..], None, None, &[][..], ps.cached),
    };
    let mut alive_seen = true;
    let mut seen_cb = |n: usize| {
        let mut l = sh.live.lock().unwrap();
        (l.read, l.now.prompt_s) = (n, sl.st.prompt_s + t_step.elapsed().as_secs_f64());
        let ok = !sl.req.streaming || http::note(&sl.req.s, "reading");
        sl.last_io = Instant::now();
        alive_seen = ok;
        ok
    };
    let marks = sl.req.marks();
    let step = g.prefill_step(toks_sl, ct, cr, emb, cached, ps, max_b, &marks, &mut seen_cb);
    sl.st.prompt_s += t_step.elapsed().as_secs_f64();
    match step {
        Ok(tightfit_qwen4::gen::ReadStep::More) => {}
        Ok(tightfit_qwen4::gen::ReadStep::Aborted) => {
            sl.req.alive = alive_seen;
            finished = Some(sl.st);
        }
        Ok(tightfit_qwen4::gen::ReadStep::Done(Some(top))) => {
            let ds = g.decode_init(&top, sl.st, sl.req.max, &sl.req.smp, &[tok::IM_END, tok::EOT]);
            sl.stage = SlotStage::Decode(ds);
        }
        Ok(tightfit_qwen4::gen::ReadStep::Done(None)) => finished = Some(sl.st),
        Err(e) => err = Some(e),
    }
    (finished, err)
}

/// [tightfit-engine] Save the dialog of chat `j` and delete the chat
fn close(g: &mut Gen, snaps: &mut [Vec<Snap>], j: usize) -> Res<()> {
    enter(g, snaps, j);
    let tokens = g.e.pos();
    g.stash()?;
    g.forget();
    enter(g, snaps, 0);
    g.e.close_chat(j)?;
    println!("[tightfit-engine] chat {j} ({tokens} tok) saved to SSD and closed");
    Ok(())
}

/// [tightfit-engine] Make agent `j` active; chat snapshots move together with it
fn enter(g: &mut Gen, snaps: &mut [Vec<Snap>], j: usize) {
    let c = g.e.active();
    if c != j {
        g.swap_snaps(&mut snaps[c]);
        g.e.activate(j);
        g.swap_snaps(&mut snaps[j]);
    }
}

/// A prompt remainder no longer than this is read as a tile in the shared agent batch, a longer one on the wide path in pieces
const PIGGY_MAX: usize = 64;

/// [tightfit-engine] Chat scheduler. A chat is created on request and lives while memory lasts (TIGHTFIT_KV_GB); it is busy until the answer ends,
/// its state stays in it and is picked up by the continuation of the dialog. Answers of all agents go in one batch
/// (a drafter proposal tree per agent); short prompt remainders go in the same batch, long ones are read in pieces between batches, sharing time equally.
/// A single answering agent with no neighbours answers on the single path with the drafter. If there is no memory and all chats are busy, requests wait.
fn run_multi(mut g: Gen, sh: &Shared, sched_rx: mpsc::Receiver<SchedMsg>, incoming: &AtomicUsize) {
    let ns = g.e.slots().min(g.e.batch_max());
    let budget = (tightfit_hip::config::num("TIGHTFIT_KV_GB", 8.0f64) * 1e9) as usize;
    println!("[tightfit-engine] chats are created on request, up to {:.1} GB of memory for them, chat context up to {}", budget as f64 / 1e9, g.e.ctx);
    // When a chat last received a request: the oldest are freed first
    let mut used = vec![Instant::now(); ns];
    let mut snaps: Vec<Vec<Snap>> = (0..g.e.slots()).map(|_| Vec::new()).collect();
    let mut busy = vec![false; ns];
    let mut active: VecDeque<ActiveSlot> = VecDeque::new();
    let mut vis_queue: VecDeque<VisWork> = VecDeque::new();
    // By how much prompt reading is ahead of answering, seconds
    let mut debt = 0f64;
    let num = |k: &str, d: f64| tightfit_hip::config::var(k).ok().and_then(|x| x.parse().ok()).unwrap_or(d);
    // Preemption quantum, seconds (0 means no preemption), and how many parked states to keep in RAM
    let (quantum, park_ram) = (num("TIGHTFIT_PREEMPT", 20.0), (num("TIGHTFIT_PARK_GB", 4.0) * 1e9) as usize);
    let park_dir = PathBuf::from(tightfit_hip::config::var("TIGHTFIT_CACHE_DIR").ok().filter(|x| !matches!(x.as_str(), "" | "off" | "none" | "0")).unwrap_or_else(|| "cache".into()));
    // Leftovers of the previous run
    for f in std::fs::read_dir(&park_dir).into_iter().flatten().flatten() {
        if f.file_name().to_str().is_some_and(|n| n.starts_with("park-") && n.ends_with(".bin")) {
            let _ = std::fs::remove_file(f.path());
        }
    }
    let mut parks = 0usize;
    // Idle chats do not hold memory: beyond the TIGHTFIT_KEEP freshest (and slot zero), a chat is saved to SSD after TIGHTFIT_IDLE_S seconds
    // and closed together with its state snapshots
    let (idle_after, keep) = (num("TIGHTFIT_IDLE_S", 60.0), num("TIGHTFIT_KEEP", 2.0) as usize);
    let sweep = |g: &mut Gen, snaps: &mut [Vec<Snap>], busy: &[bool], used: &[Instant]| {
        let mut free: Vec<usize> = (1..ns).filter(|&j| !busy[j] && g.e.chat_open(j)).collect();
        free.sort_by_key(|&j| std::cmp::Reverse(used[j]));
        for j in free.into_iter().skip(keep) {
            if used[j].elapsed().as_secs_f64() >= idle_after {
                if let Err(e) = close(g, snaps, j) {
                    eprintln!("[tightfit-engine] chat {j} did not close: {e}");
                }
            }
        }
    };
    let wrap = |req: Prepared| -> ActiveSlot {
        let thinking = req.effort != "off";
        let plen = req.plen;
        ActiveSlot {
            req,
            stage: SlotStage::Init,
            parked: None,
            toks: Vec::new(),
            part: Vec::new(),
            thinking,
            call: None,
            cs: None,
            m: Msg::new("assistant", ""),
            st: Stats { prompt: plen, ..Default::default() },
            last_io: Instant::now(),
            eslot: None,
            since: Instant::now(),
        }
    };
    let push_msg = |msg: SchedMsg, active: &mut VecDeque<ActiveSlot>, vis_queue: &mut VecDeque<VisWork>| match msg {
        SchedMsg::Ready(job) => {
            incoming.fetch_sub(1, Ordering::Relaxed);
            active.push_back(wrap(job));
        }
        SchedMsg::Vis(job) => {
            if let Some(ref v) = sh.vis {
                vis_queue.push_back(VisWork { sess: VisGpuSession::new(Arc::clone(v), job.pre), done: job.done });
            } else {
                finish_vis(&job.done, Err("[tightfit-engine] GPU ViT is unavailable".into()));
            }
        }
    };
    let drain = |active: &mut VecDeque<ActiveSlot>, vis_queue: &mut VecDeque<VisWork>| {
        while let Ok(msg) = sched_rx.try_recv() {
            push_msg(msg, active, vis_queue);
        }
    };
    'main: loop {
        drain(&mut active, &mut vis_queue);
        // Idle time counts from the end of the answer, not from the start
        for j in (0..ns).filter(|&j| busy[j]) {
            used[j] = Instant::now();
        }
        if active.is_empty() && vis_queue.is_empty() {
            {
                let mut l = sh.live.lock().unwrap();
                (l.phase, l.active, l.queued) = ("idle", 0, 0);
            }
            let msg = loop {
                match sched_rx.recv_timeout(std::time::Duration::from_secs(5)) {
                    Ok(msg) => break msg,
                    Err(mpsc::RecvTimeoutError::Timeout) => sweep(&mut g, &mut snaps, &busy, &used),
                    Err(mpsc::RecvTimeoutError::Disconnected) => break 'main,
                }
            };
            push_msg(msg, &mut active, &mut vis_queue);
            drain(&mut active, &mut vis_queue);
        }
        if let Some(mut vw) = vis_queue.pop_front() {
            let has_chat = !active.is_empty();
            let (sc_off, sc_len) = g.e.scratch();
            let sc_ptr = g.e.b(sc_off);
            match vw.sess.step_slice(sc_ptr, sc_len, &|| has_chat) {
                Ok(Some(enc)) => finish_vis(&vw.done, Ok(enc)),
                Ok(None) => vis_queue.push_back(vw),
                Err(e) => finish_vis(&vw.done, Err(e)),
            }
            continue;
        }
        // How many places a slot needs: a parked one has already limited the answer by its slot
        let need = |s: &ActiveSlot| s.req.plen + if s.parked.is_some() { s.req.max } else { s.req.max.min(1024) };
        // Admission: a continued conversation goes to its own chat, a new one to a new chat while memory lasts; otherwise the oldest free
        // chat is saved to RAM or SSD and closed
        let mut broken = None;
        for i in 0..active.len() {
            if active[i].eslot.is_some() {
                continue;
            }
            // Another chat is reading the same system beginning right now: wait for its mark instead of reading it twice.
            // Waiting for this reason evicts nobody (`since` is refreshed)
            let me = &active[i].req;
            let held = active[i].parked.is_none()
                && active.iter().any(|o| {
                    let Some(j) = o.eslot else { return false };
                    let sys = o.req.sys;
                    let unread = match o.stage {
                        SlotStage::Init => true,
                        SlotStage::Decode(_) => false,
                        _ => g.e.slot_tokens(j).len() < sys,
                    };
                    unread && sys >= SHARE_MIN && me.prompt_text.len() > sys && me.prompt_text[..sys] == o.req.prompt_text[..sys]
                });
            if held {
                active[i].since = Instant::now();
                continue;
            }
            let sl = &mut active[i];
            let n = need(sl);
            // Messages with images have an empty `prompt_text`: compare the same tokens that `seat` searches by
            let p = sl.req.key_toks();
            let common = |g: &Gen, j: usize| g.e.slot_cache_tokens(j).iter().zip(p).take_while(|(a, b)| a == b).count();
            // A continuation shares at least 4/5 of what is in the chat (an empty chat always fits; slot zero first)
            let mut pick = (0..ns)
                .filter(|&j| !busy[j] && g.e.chat_open(j) && g.e.slot_room(j) >= n)
                .map(|j| (common(&g, j), j))
                .filter(|&(c, j)| c * 5 >= g.e.slot_cache_tokens(j).len() * 4)
                .max_by_key(|&(c, j)| (c, j == 0))
                .map(|x| x.1);
            if pick.is_none() {
                let extra = g.e.chat_state_bytes() + g.e.kv_bytes(n);
                while g.e.chats_bytes() + extra > budget {
                    let Some(v) = (1..ns).filter(|&j| !busy[j] && g.e.chat_open(j)).min_by_key(|&j| used[j]) else { break };
                    if let Err(e) = close(&mut g, &mut snaps, v) {
                        eprintln!("[tightfit-engine] chat {v} did not close: {e}");
                        break;
                    }
                }
                if g.e.chats_bytes() + extra <= budget {
                    pick = (1..ns).find(|&j| !g.e.chat_open(j));
                    if let Some(j) = pick {
                        if let Err(e) = g.e.open_chat(j) {
                            eprintln!("[tightfit-engine] a new chat was not created: {e}");
                            pick = None;
                        }
                    }
                }
                // No room for a new one: take the oldest free one
                pick = pick.or_else(|| (0..ns).filter(|&j| !busy[j] && g.e.chat_open(j) && g.e.slot_room(j) >= n).min_by_key(|&j| used[j]));
            }
            if let Some(j) = pick {
                busy[j] = true;
                used[j] = Instant::now();
                sl.eslot = Some(j);
                sl.since = Instant::now();
                enter(&mut g, &mut snaps, j);
                if let Some(pk) = sl.parked.take() {
                    let t = Instant::now();
                    let pos = pk.pos;
                    if let Err(e) = g.stash().and_then(|()| g.resume_slot(pk)) {
                        broken = Some((i, e));
                        break;
                    }
                    println!("[tightfit-engine] chat {j}: restored an evicted dialog, {pos} tok in {:.2} s", t.elapsed().as_secs_f64());
                } else {
                    sl.req.max = sl.req.max.min(g.e.slot_room(j).saturating_sub(sl.req.plen)).max(1);
                }
            }
        }
        if let Some((i, e)) = broken {
            let sl = active.remove(i).unwrap();
            busy[sl.eslot.unwrap()] = false;
            slot_error(sl, &mut g, &e);
            continue;
        }
        // Out of slots: a request waiting longer than the quantum evicts the longest answering one (state goes to RAM, beyond TIGHTFIT_PARK_GB to SSD)
        if quantum > 0.0 {
            let waiter = active.iter().find(|s| s.eslot.is_none() && s.req.alive && s.since.elapsed().as_secs_f64() >= quantum);
            let victim = waiter.map(need).and_then(|n| {
                (0..active.len())
                    .filter(|&i| {
                        let s = &active[i];
                        matches!(s.stage, SlotStage::Decode(_)) && s.since.elapsed().as_secs_f64() >= quantum && s.eslot.is_some_and(|j| g.e.slot_room(j) >= n)
                    })
                    .min_by_key(|&i| active[i].since)
            });
            if let Some(i) = victim {
                let mut sl = active.remove(i).unwrap();
                let j = sl.eslot.take().unwrap();
                enter(&mut g, &mut snaps, j);
                busy[j] = false;
                let t = Instant::now();
                match g.park_slot() {
                    Ok(mut pk) => {
                        g.forget();
                        let held: usize = active.iter().filter_map(|s| s.parked.as_ref()).map(|p| p.bytes()).sum();
                        let (bytes, mut disk) = (pk.bytes(), false);
                        if held + bytes > park_ram {
                            parks += 1;
                            std::fs::create_dir_all(&park_dir).ok();
                            match pk.spill(park_dir.join(format!("park-{}-{parks}.bin", std::process::id()))) {
                                Ok(()) => disk = true,
                                Err(e) => eprintln!("{e}"),
                            }
                        }
                        println!(
                            "[tightfit-engine] slot {j}: evicted a dialog ({} tok, {:.0} MB to {}) in {:.2} s",
                            pk.pos,
                            bytes as f64 / 1e6,
                            if disk { "SSD" } else { "RAM" },
                            t.elapsed().as_secs_f64()
                        );
                        sl.parked = Some(pk);
                        sl.since = Instant::now();
                        active.push_back(sl);
                    }
                    Err(e) => slot_error(sl, &mut g, &e),
                }
                continue;
            }
        }
        for p in active.iter_mut().filter(|s| s.eslot.is_none()) {
            if p.req.streaming && p.req.alive && p.last_io.elapsed().as_secs() >= 2 {
                p.req.alive = http::note(&p.req.s, "wait");
                p.last_io = Instant::now();
            }
        }
        let active_n = active.len();
        let piggy_max = tightfit_hip::config::var("TIGHTFIT_PIGGY").ok().and_then(|x| x.parse().ok()).unwrap_or(PIGGY_MAX);
        let readers: Vec<usize> = (0..active.len()).filter(|&i| active[i].eslot.is_some() && !matches!(active[i].stage, SlotStage::Decode(_))).collect();
        let decs: Vec<usize> = (0..active.len()).filter(|&i| active[i].eslot.is_some() && matches!(active[i].stage, SlotStage::Decode(_))).collect();
        // A short prompt remainder goes as a tile in the shared batch with the answers: (index in active, slot, tokens, candidates)
        let mut piggy: Vec<(usize, usize, Vec<i32>, usize)> = Vec::new();
        {
            let mut room = g.e.batch_max().saturating_sub(decs.len());
            // A lone reader with no answers reads on the wide path: it is faster
            let shared = !decs.is_empty() || readers.len() > 1;
            let mut broken = Vec::new();
            for &i in readers.iter().filter(|_| shared) {
                let j = active[i].eslot.unwrap();
                if active[i].req.mm_prompt.is_some() || room == 0 {
                    continue;
                }
                if matches!(active[i].stage, SlotStage::Init) {
                    if active[i].req.plen > piggy_max && active[i].req.alt_heads.is_empty() && g.e.slot_tokens(j).is_empty() && g.cached().1 == 0 {
                        continue;
                    }
                    enter(&mut g, &mut snaps, j);
                    if let Err(e) = read_init(&mut g, sh, &mut active[i], active_n) {
                        broken.push((i, e));
                        continue;
                    }
                }
                let sl = &active[i];
                let SlotStage::Prefill(ps) = &sl.stage else { continue };
                let pos = g.e.slot_tokens(j).len();
                let left = ps.left();
                if left == 0 || left > piggy_max || pos < sl.req.sys {
                    continue;
                }
                let n = left.min(16).min(room);
                let from = ps.cached + ps.at;
                piggy.push((i, j, sl.req.prompt_text[from..from + n].to_vec(), ps.top()));
                room -= n;
            }
            if let Some((i, e)) = broken.pop() {
                let sl = active.remove(i).unwrap();
                busy[sl.eslot.unwrap()] = false;
                enter(&mut g, &mut snaps, sl.eslot.unwrap());
                slot_error(sl, &mut g, &e);
                continue;
            }
        }
        let readers: Vec<usize> = readers.into_iter().filter(|i| !piggy.iter().any(|p| p.0 == *i)).collect();
        // Whether there is work in the shared batch: decides whether to share time with reading long prompts
        let others = !decs.is_empty() || !piggy.is_empty();
        if !others {
            debt = 0.0;
        }
        if !readers.is_empty() && (!others || debt <= 0.0) {
            // A prompt piece of one agent; next time another one's
            let mut sl = active.remove(readers[0]).unwrap();
            let j = sl.eslot.unwrap();
            enter(&mut g, &mut snaps, j);
            let t = Instant::now();
            let multi = active_n > 1 || incoming.load(Ordering::Relaxed) > 0;
            let (fin, err) = read_step(&mut g, sh, &mut sl, active_n, multi);
            if others {
                debt += t.elapsed().as_secs_f64();
            }
            if let Some(e) = err {
                busy[j] = false;
                slot_error(sl, &mut g, &e);
            } else if let Some(st) = fin {
                busy[j] = false;
                finish_slot(sl, &mut g, sh, st);
            } else {
                active.push_back(sl);
            }
            continue;
        }
        if decs.is_empty() && piggy.is_empty() {
            continue;
        }
        if decs.len() == 1 && active_n == 1 && incoming.load(Ordering::Relaxed) == 0 {
            // One agent: the single path with the drafter, yields when a new request arrives
            let mut sl = active.pop_front().unwrap();
            let j = sl.eslot.unwrap();
            enter(&mut g, &mut snaps, j);
            let SlotStage::Decode(ds) = &mut sl.stage else { unreachable!() };
            {
                let mut l = sh.live.lock().unwrap();
                (l.phase, l.active, l.now) = ("write", 1, ds.st);
            }
            let mut ds_work = std::mem::replace(ds, g.decode_init(&[(0, 0.0)], Stats::default(), 1, &sl.req.smp, &[]));
            let yield_now = || incoming.load(Ordering::Relaxed) > 0;
            let smp = sl.req.smp;
            let res = g.decode_slice(&mut ds_work, &smp, SLICE_DECODE, &yield_now, &mut |t, st| emit_token(&mut sl, &sh.tk, t, st, &sh.live, 1));
            let st_end = ds_work.st;
            sl.stage = SlotStage::Decode(ds_work);
            match res {
                Ok(true) => {
                    busy[j] = false;
                    finish_slot(sl, &mut g, sh, st_end);
                }
                Ok(false) => active.push_front(sl),
                Err(e) => {
                    busy[j] = false;
                    slot_error(sl, &mut g, &e);
                }
            }
            continue;
        }
        // Answer batch: one token from every answering agent
        {
            let mut l = sh.live.lock().unwrap();
            (l.phase, l.active) = ("write", active_n);
        }
        let mut items: Vec<(usize, tightfit_qwen4::gen::DecState, Sampling)> = decs
            .iter()
            .map(|&i| {
                let sl = &mut active[i];
                let dummy = g.decode_init(&[(0, 0.0)], Stats::default(), 1, &sl.req.smp, &[]);
                let SlotStage::Decode(ds) = &mut sl.stage else { unreachable!() };
                (sl.eslot.unwrap(), std::mem::replace(ds, dummy), sl.req.smp)
            })
            .collect();
        let t = Instant::now();
        let reads: Vec<(usize, Vec<i32>, usize)> = piggy.iter().map(|p| (p.1, p.2.clone(), p.3)).collect();
        let res = {
            let mut refs: Vec<(usize, &mut tightfit_qwen4::gen::DecState, Sampling)> = items.iter_mut().map(|(j, d, s)| (*j, d, *s)).collect();
            g.decode_multi(&mut refs, &reads, &mut |k, tok, st| emit_token(&mut active[decs[k]], &sh.tk, tok, st, &sh.live, active_n))
        };
        let pass_s = t.elapsed().as_secs_f64();
        debt -= pass_s;
        if readers.is_empty() {
            debt = 0.0;
        }
        let mut done = Vec::new();
        // Pieces read: advance the reading, after the last one choose the first answer token
        let mut read_tops = match &res {
            Ok(t) => t.clone().into_iter(),
            Err(_) => Vec::new().into_iter(),
        };
        for (i, j, toks, _) in &piggy {
            let (i, j) = (*i, *j);
            let Some(top) = read_tops.next() else {
                done.push((i, active[i].st));
                continue;
            };
            enter(&mut g, &mut snaps, j);
            let left = {
                let sl = &mut active[i];
                let SlotStage::Prefill(ps) = &mut sl.stage else { unreachable!() };
                ps.at += toks.len();
                sl.st.prompt_s += pass_s;
                sl.last_io = Instant::now();
                ps.left()
            };
            if left == 0 {
                if let Err(e) = g.finish_read() {
                    eprintln!("[tightfit-engine] {e}");
                }
                let sl = &mut active[i];
                let ds = g.decode_init(&top, sl.st, sl.req.max, &sl.req.smp, &[tok::IM_END, tok::EOT]);
                sl.stage = SlotStage::Decode(ds);
            }
        }
        for (&i, (_, ds, _)) in decs.iter().zip(items) {
            let fin = ds.done;
            let st = ds.st;
            active[i].stage = SlotStage::Decode(ds);
            if fin || res.is_err() {
                done.push((i, st));
            }
        }
        done.sort_by_key(|x| x.0);
        for &(i, st) in done.iter().rev() {
            let sl = active.remove(i).unwrap();
            let j = sl.eslot.unwrap();
            busy[j] = false;
            enter(&mut g, &mut snaps, j);
            match &res {
                Err(e) => slot_error(sl, &mut g, e),
                Ok(_) => finish_slot(sl, &mut g, sh, st),
            }
        }
    }
}

fn metrics(l: &Live, queued: usize) -> String {
    let mut p = String::new();
    for (i, s) in l.past.iter().enumerate() {
        write!(p, "{}{}", if i > 0 { "," } else { "" }, stats(s)).unwrap();
    }
    format!(
        r#"{{"phase":"{}","active":{},"queued":{},"read":{},"now":{},"info":{},"gpu":{},"total_in":{},"total_out":{},"dialogs":{},"cache_gb":{:.2},"disk_dialogs":{},"disk_gb":{:.2},"past":[{p}]}}"#,
        l.phase,
        l.active,
        queued,
        l.read,
        stats(&l.now),
        l.info,
        gpu(),
        l.total_in,
        l.total_out,
        l.cache.0,
        l.cache.1 as f64 / 1e9,
        l.disk.0,
        l.disk.1 as f64 / 1e9
    )
}

fn main() -> Res<()> {
    let a: Vec<String> = std::env::args().collect();
    let def_dir = tightfit_hip::config::var("TIGHTFIT_MODEL").unwrap_or_else(|_| "models/qwen4-gsq".into());
    let (dir, port_arg): (&str, Option<&String>) = match a.get(1) {
        Some(x) if x.parse::<u16>().is_ok() => (&def_dir, Some(x)),
        Some(x) => (x.as_str(), a.get(2)),
        None => (&def_dir, None),
    };
    let port: u16 = port_arg.map_or(8080, |x| x.parse().expect("port"));
    let env = |k: &str, d: f64| tightfit_hip::config::var(k).ok().and_then(|x| x.parse().ok()).unwrap_or(d);
    // Take the port before loading: otherwise the error shows up a minute later
    // Exactly one network address, not 0.0.0.0: a machine may have a public IPv6 and a VPN
    let host = tightfit_hip::config::var("TIGHTFIT_HOST").ok().filter(|h| !h.is_empty() && h != "127.0.0.1");
    if matches!(host.as_deref(), Some("0.0.0.0" | "::" | "[::]")) {
        return Err("[tightfit-engine] TIGHTFIT_HOST must be one address, not all of them".into());
    }
    // A network address without keys is open access for every neighbour: refuse to start
    if host.is_some() && !tightfit_hip::config::var("TIGHTFIT_KEYS").is_ok_and(|p| !p.is_empty()) {
        return Err("[tightfit-engine] TIGHTFIT_HOST is set without TIGHTFIT_KEYS: a network address requires an API key file".into());
    }
    let socks = ["127.0.0.1"].into_iter().chain(host.as_deref()).map(|h| TcpListener::bind((h, port)).map_err(|e| format!("[tightfit-engine] {h}:{port}: {e}"))).collect::<Res<Vec<_>>>()?;
    let host = host.unwrap_or("127.0.0.1".into());
    let (m, t) = files(dir);
    let mut o = Opts { ctx: env("TIGHTFIT_CTX", 262144.0) as usize, heat: heat(dir), ..Default::default() };
    let w = Weights::read(&format!("{dir}/dflash2.safetensors"), &mut o)?;
    let t0 = Instant::now();
    let e = Engine::open(&m, &t, o)?;
    let tk = Tok::new(&e.g)?;
    let d = Drafter::new(&e, w)?;
    let (f, s) = e.memory()?;
    let label = if m.contains("GSQ-RCO") { "Qwen4-35B-A3B GSQ-RCO IQ3_XXS + DFlash2" } else { "Qwen4-35B-A3B IQ3_XXS + DFlash2" };
    let info = format!(
        r#"{{"model":"{label}","gpu":"Vega 8 (gfx90c)","ctx":{},"fast_gb":{:.2},"slow_gb":{:.2},"fast_gbs":{f:.1},"slow_gbs":{s:.1},"hot":{:.1},"slow_hot":{:.1},"fast_exp_gb":{:.2},"slow_exp_gb":{:.2}}}"#,
        e.ctx,
        e.st.fast.len() as f64 / 1e9,
        e.st.slow.as_ref().map_or(0, |b| b.len()) as f64 / 1e9,
        e.st.hot * 100.0,
        (1.0 - e.st.hot) * 100.0,
        e.st.fast_exp_bytes as f64 / 1e9,
        e.st.slow_exp_bytes as f64 / 1e9,
    );
    println!("[tightfit-engine] model ready in {:.0} s, http://{host}:{port}", t0.elapsed().as_secs_f64());
    let model_sig = e.model_sig(true);
    let disk_gb = env("TIGHTFIT_CACHE_DISK_GB", 3.0);
    let ttl_days = env("TIGHTFIT_CACHE_TTL_DAYS", 14.0);
    let cache_dir = tightfit_hip::config::var("TIGHTFIT_CACHE_DIR").ok().unwrap_or_else(|| "cache".into());
    // Remembered dialogs lie next to the disk cache
    let history = (!matches!(cache_dir.as_str(), "" | "off" | "none" | "0")).then(|| PathBuf::from(&cache_dir).join("past"));
    let disk = (!cache_dir.is_empty() && !matches!(cache_dir.as_str(), "off" | "none" | "0") && disk_gb > 0.0)
        .then(|| match DiskStore::open(PathBuf::from(&cache_dir), model_sig, (disk_gb * 1e9) as usize, (ttl_days * 86400.0) as u64) {
            Ok(mut ds) => {
                ds.strides = e.kv_part_strides();
                let (cnt, b) = ds.summary();
                println!("[tightfit-engine] disk cache: folder {cache_dir}, records {cnt} ({:.2}/{disk_gb:.2} GB, TTL {ttl_days:.0} days)", b as f64 / 1e9);
                Some(ds)
            }
            Err(e) => {
                eprintln!("{e}");
                None
            }
        })
        .flatten();
    let mm_path = tightfit_hip::config::var("TIGHTFIT_MMPROJ").ok().filter(|x| !x.is_empty()).or_else(|| {
        std::fs::read_dir(dir)
            .ok()?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.file_name().and_then(|s| s.to_str()).is_some_and(|n| n.starts_with("mmproj") && n.ends_with(".gguf")))
            .min()
            .map(|p| p.to_string_lossy().into_owned())
    });
    let vis = match mm_path {
        Some(ref p) if p != "off" && p != "none" => {
            let tv = Instant::now();
            let v = Vision::open(p, env("TIGHTFIT_IMAGE_MAX_TOKENS", 1024.0) as usize)?;
            println!("[tightfit-engine] vision ready in {:.1} s: {p} ({:.2} GB, up to {} tok/image)", tv.elapsed().as_secs_f64(), v.bytes as f64 / 1e9, v.max_tokens);
            Some(v)
        }
        _ => None,
    };
    let disk_sum = disk.as_ref().map_or((0, 0), DiskStore::summary);
    let ctx = e.ctx;
    let live = Arc::new(Mutex::new(Live { phase: "idle", info, disk: disk_sum, ..Default::default() }));
    let incoming = Arc::new(AtomicUsize::new(0));
    let (sched_tx, sched_rx) = mpsc::channel::<SchedMsg>();
    let sh = Arc::new(Shared {
        tk: Arc::new(tk),
        past: Arc::new(Mutex::new(Past::open(history, model_sig, DIALOGS))),
        vis: vis.map(Arc::new),
        img_cache: Arc::new(Mutex::new(ImgCache::default())),
        live: live.clone(),
        sched_tx: sched_tx.clone(),
        ctx,
    });
    let g = Gen {
        e,
        d: Some(d),
        floor: env("TIGHTFIT_FLOOR", 0.2) as f32,
        width: env("TIGHTFIT_WIDTH", 8.0) as usize,
        cache: Cache::with_disk((env("TIGHTFIT_CACHE", 1.5) * 1e9) as usize, model_sig, disk),
    };
    // With a key file the server requires a key or an administrator sign-in; an empty file means refusing to start, not open access
    let admin = match tightfit_hip::config::var("TIGHTFIT_KEYS").ok().filter(|p| !p.is_empty()) {
        Some(p) => {
            let login = tightfit_hip::config::var("TIGHTFIT_ADMIN").ok().filter(|x| !x.is_empty()).unwrap_or_else(|| "admin".into());
            let a = Admin::open(&p, &login, vec![(MODEL.to_string(), ctx)])?;
            println!("[tightfit-engine] API keys: {} ({p}.json), admin at /admin, login {login}", a.keys());
            Some(a)
        }
        None => {
            println!("[tightfit-engine] API keys are not set (TIGHTFIT_KEYS): access without a key only from this machine");
            None
        }
    };
    let conns = Arc::new(AtomicUsize::new(0));
    // Preparation (JSON, JPEG/bicubic, tokens) runs in connection threads; the GPU scheduler alternates chat and ViT layer by layer
    for sock in socks {
        let (sh, host, incoming, admin, conns) = (sh.clone(), host.clone(), incoming.clone(), admin.clone(), conns.clone());
        std::thread::spawn(move || {
            for s in sock.incoming().flatten() {
                if conns.fetch_add(1, Ordering::SeqCst) >= MAX_CONN {
                    conns.fetch_sub(1, Ordering::SeqCst);
                    api_error(&s, "503 Service Unavailable", "server_error", "too_many_connections", "too many connections");
                    continue;
                }
                let (sh, host, incoming, admin, conns) = (sh.clone(), host.clone(), incoming.clone(), admin.clone(), conns.clone());
                std::thread::spawn(move || {
                    let _slot = Slot(conns);
                    let Some(r) = http::read(&s) else { return };
                    let (get, path) = (r.method == "GET", r.path.split('?').next().unwrap_or(""));
                    let denied = |status: &str, code: &str, msg: &str| api_error(&s, status, "invalid_request_error", code, msg);
                    let need = "a key is required: header Authorization: Bearer <key>";
                    let mut lease = None;
                    match &admin {
                        Some(a) => {
                            if get && path == "/admin" {
                                {
                                    http::send(&s, "200 OK", "text/html", ADMIN_PAGE);
                                    return;
                                }
                            }
                            if let Some(what) = path.strip_prefix("/admin/api/") {
                                let x = a.handle(&r, what);
                                {
                                    http::send_cookie(&s, x.status, &x.body, x.cookie.as_deref());
                                    return;
                                }
                            }
                            // The page and the liveness check give away nothing without a key
                            let open = get && matches!(path, "/" | "/health");
                            if !open && !a.session(&r) {
                                let Some(key) = r.key() else { return denied("401 Unauthorized", "invalid_api_key", need) };
                                if path == "/v1/chat/completions" {
                                    match a.authorize(key) {
                                        Ok(l) => lease = Some(l),
                                        Err(d) => return denied(d.0, d.1, &d.2),
                                    }
                                } else if !a.check(key) {
                                    return denied("401 Unauthorized", "invalid_api_key", need);
                                }
                            }
                        }
                        // Without keys the protection is the basic one: only the own address and the own page
                        None if !r.local(&host) => return error(&s, "403 Forbidden", "open the server by its address"),
                        None => {}
                    }
                    // A key is shown only the models allowed to it
                    let visible = match (&admin, r.key()) {
                        (Some(a), Some(k)) => a.allows(k, MODEL) || a.session(&r),
                        _ => true,
                    };
                    match (r.method.as_str(), path) {
                        ("GET", "/") => _ = http::send(&s, "200 OK", "text/html", PAGE),
                        ("GET", "/health") => _ = http::send(&s, "200 OK", "application/json", r#"{"status":"ok"}"#),
                        ("GET", "/metrics") => {
                            let b = metrics(&sh.live.lock().unwrap(), incoming.load(Ordering::Relaxed));
                            http::send(&s, "200 OK", "application/json", &b);
                        }
                        ("GET", "/v1/models") => {
                            _ = http::send(&s, "200 OK", "application/json", &format!(r#"{{"object":"list","data":[{}]}}"#, if visible { model_card(sh.ctx) } else { String::new() }))
                        }
                        ("GET", p) if p.starts_with("/v1/models/") => match &p["/v1/models/".len()..] {
                            m if visible && known(m) => _ = http::send(&s, "200 OK", "application/json", &model_card(sh.ctx)),
                            m => api_error(&s, "404 Not Found", "invalid_request_error", "model_not_found", &format!("no model {m}; available: {MODEL}")),
                        },
                        ("POST", "/v1/chat/completions") => prepare(s, &r, &sh, &incoming, lease),
                        _ => error(&s, "404 Not Found", "no such page"),
                    }
                });
            }
        });
    }
    drop(sched_tx);
    run_multi(g, &sh, sched_rx, &incoming);
    Ok(())
}
