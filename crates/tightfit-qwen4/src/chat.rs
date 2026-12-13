//! Dialog: OpenAI messages and tools into Qwen4 tokens, and tool calls back. The rules are the chat template from GGUF.
use crate::{
    gen::Prompt,
    json::{Json, Json::*},
    tok::{Tok, IMAGE_PAD, IM_END, IM_START, THINK, THINK_END, VISION_END, VISION_START},
    vision::EncodedImg,
};

pub const CALL: i32 = 248058;
pub const CALL_END: i32 = 248059;
const IMG_MARK: &str = "\x1d<IMG>\x1d";

#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub id: String,
    pub name: String,
    pub args: Vec<(String, Json)>,
}
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Msg {
    pub role: String,
    pub think: String,
    pub text: String,
    pub images: Vec<String>,
    pub calls: Vec<Call>,
    /// Which call the tool answers
    pub reply: String,
}
impl Msg {
    pub fn new(role: &str, text: &str) -> Self {
        Self { role: role.into(), text: text.into(), ..Default::default() }
    }
    /// The same message: the client may not send back reasoning and call ids
    pub fn same(&self, o: &Msg) -> bool {
        self.role == o.role
            && self.text.trim() == o.text.trim()
            && self.images == o.images
            && self.calls.len() == o.calls.len()
            && self.calls.iter().zip(&o.calls).all(|(a, b)| a.name == b.name && a.args == b.args)
    }
}

fn parts(c: &Json) -> Result<(String, Vec<String>), String> {
    match c {
        Str(s) => Ok((s.clone(), Vec::new())),
        Null => Ok((String::new(), Vec::new())),
        Arr(v) => {
            let (mut s, mut imgs) = (String::new(), Vec::new());
            for p in v {
                let ty = p.get("type").and_then(Json::str).unwrap_or("");
                if matches!(ty, "image_url" | "input_image") {
                    let url = p.get("image_url").and_then(|u| u.str().or_else(|| u.get("url").and_then(Json::str))).or_else(|| p.get("url").and_then(Json::str)).ok_or("image_url has no url")?;
                    imgs.push(url.to_string());
                    s.push_str(IMG_MARK);
                } else if let Str(t) = p {
                    s.push_str(t);
                } else if let Some(Str(t)) = p.get("text") {
                    s.push_str(t);
                } else {
                    return Err(format!("message part \"{}\" is not supported", if ty.is_empty() { "?" } else { ty }));
                }
            }
            Ok((s, imgs))
        }
        x => Ok((x.dump(), Vec::new())),
    }
}
fn text(c: &Json) -> Result<String, String> {
    parts(c).map(|(s, _)| s)
}
/// Request messages
pub fn messages(j: &Json) -> Result<Vec<Msg>, String> {
    let v = j.get("messages").ok_or("no messages")?.arr();
    if v.is_empty() {
        return Err("messages is empty".into());
    }
    let mut out: Vec<Msg> = Vec::new();
    for m in v {
        let role = m.get("role").and_then(Json::str).unwrap_or("");
        if !["system", "developer", "user", "assistant", "tool"].contains(&role) {
            return Err(format!("role \"{role}\" is not supported"));
        }
        let mut calls = Vec::new();
        for c in m.get("tool_calls").map_or(&[][..], Json::arr) {
            let f = c.get("function").unwrap_or(c);
            let args = match f.get("arguments") {
                Some(Obj(v)) => v.clone(),
                Some(Str(s)) if !s.trim().is_empty() => match Json::parse(s) {
                    Ok(Obj(v)) => v,
                    _ => return Err("call arguments are not a JSON object".into()),
                },
                _ => Vec::new(),
            };
            calls.push(Call { id: c.get("id").and_then(Json::str).unwrap_or("").into(), name: f.get("name").and_then(Json::str).ok_or("a call has no name")?.into(), args });
        }
        let (content, images) = m.get("content").map_or_else(|| Ok((String::new(), Vec::new())), parts)?;
        out.push(Msg {
            role: if role == "developer" { "system" } else { role }.into(),
            think: m.get("reasoning_content").or(m.get("reasoning")).map_or(Ok(String::new()), text)?,
            text: content,
            images,
            calls,
            reply: m.get("tool_call_id").and_then(Json::str).unwrap_or("").into(),
        });
    }
    // Tool answers go in the order of the calls if all ids are known
    let mut i = 0;
    while i < out.len() {
        let e = (i..out.len()).find(|&j| out[j].role != "tool").unwrap_or(out.len());
        if e > i + 1 && i > 0 {
            let ids: Vec<String> = out[i - 1].calls.iter().map(|c| c.id.clone()).collect();
            if out[i..e].iter().all(|m| ids.contains(&m.reply)) {
                out[i..e].sort_by_key(|m| ids.iter().position(|x| *x == m.reply));
            }
        }
        i = e.max(i + 1);
    }
    Ok(out)
}
/// Request tools; none when tool_choice is "none"
pub fn tools(j: &Json) -> Vec<Json> {
    if j.get("tool_choice").and_then(Json::str) == Some("none") {
        return Vec::new();
    }
    let f = |t: &Json| {
        if t.get("function").is_some() && t.get("type").is_some() {
            t.clone()
        } else {
            Obj(vec![("type".into(), Str("function".into())), ("function".into(), t.get("function").unwrap_or(t).clone())])
        }
    };
    j.get("tools").map_or(&[][..], Json::arr).iter().map(f).collect()
}

/// Tokens are assembled in pieces: special ones by number, the text between them is split as a whole, as in one string
struct Enc<'a> {
    tk: &'a Tok,
    out: Vec<i32>,
    buf: String,
}
impl Enc<'_> {
    fn special(&mut self, t: i32) {
        self.flush();
        self.out.push(t);
    }
    fn flush(&mut self) {
        self.out.extend(self.tk.encode(&self.buf));
        self.buf.clear();
    }
    fn end(mut self) -> Vec<i32> {
        self.flush();
        self.out
    }
}
pub fn turns(tk: &Tok, msgs: &[Msg]) -> Vec<i32> {
    let mut e = Enc { tk, out: Vec::new(), buf: String::new() };
    for m in msgs {
        e.special(IM_START);
        e.buf += &format!("{}\n", m.role);
        match m.role.as_str() {
            "assistant" => {
                e.special(THINK);
                e.buf += m.think.trim();
                e.special(THINK_END);
                e.buf += m.text.trim();
                for c in &m.calls {
                    e.special(CALL);
                    e.buf += &format!("\n<function={}>\n", c.name);
                    for (k, v) in &c.args {
                        e.buf += &format!("<parameter={k}>\n{}\n</parameter>\n", v.str().map_or_else(|| v.dump(), String::from));
                    }
                    e.buf += "</function>\n";
                    e.special(CALL_END);
                }
            }
            "tool" => e.buf += &format!("{}\n", m.text),
            _ => e.buf += &m.text,
        }
        e.special(IM_END);
        e.buf += "\n";
    }
    e.end()
}
/// Beginning of the dialog: reasoning effort and tool descriptions
pub fn head(tk: &Tok, effort: &str, tools: &[Json]) -> Vec<i32> {
    let mut e = Enc { tk, out: Vec::new(), buf: String::new() };
    e.special(IM_START);
    e.buf += &format!("system\nReasoning effort is set to {effort}.");
    if !tools.is_empty() {
        e.buf += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for t in tools {
            e.buf += &t.dump();
            e.buf += "\n";
        }
        e.buf += "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
        e.special(CALL);
        e.buf += "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";
        e.special(CALL_END);
    }
    e.special(IM_END);
    e.buf += "\n";
    e.end()
}
/// Short system notice about a change of reasoning effort (appended at the tail without resetting the KV prefix)
pub fn effort_note(tk: &Tok, effort: &str) -> Vec<i32> {
    turns(tk, &[Msg::new("system", &format!("Reasoning effort is set to {effort}."))])
}
/// Open the model's answer
pub fn open(tk: &Tok, effort: &str) -> Vec<i32> {
    let mut v = vec![IM_START];
    v.extend(tk.encode("assistant\n"));
    v.push(THINK);
    if effort == "off" {
        v.push(THINK_END);
    }
    v
}
/// The whole prompt and where the system part ends: it is the same for all dialogs
pub fn prompt(tk: &Tok, msgs: &[Msg], effort: &str, tools: &[Json]) -> (Vec<i32>, usize) {
    let sys = msgs.iter().take_while(|m| m.role == "system").count();
    let mut v = [head(tk, effort, tools), turns(tk, &msgs[..sys])].concat();
    let at = v.len();
    v.extend(turns(tk, &msgs[sys..]));
    v.extend(open(tk, effort));
    (v, at)
}

/// Multimodal prompt (text + images with 2D/IMRoPE coordinates).
/// `known`: remembered tokens of the dialog beginning (as the model itself emitted them), the number of messages in them and the notice
/// about an effort change: then only new messages are assembled, and the beginning matches the KV token for token
pub fn prompt_mm(
    tk: &Tok,
    msgs: &[Msg],
    effort: &str,
    tools: &[Json],
    enc: &mut dyn FnMut(&str) -> Result<EncodedImg, String>,
    known: Option<(&Prompt, usize, &[i32])>,
) -> Result<(Prompt, usize), String> {
    let mut p = known.map_or_else(Prompt::default, |k| k.0.clone());
    let mut cur_p = p.next_pos();
    let push_1d = |toks: &[i32], p: &mut Prompt, cur_p: &mut i32| {
        for &t in toks {
            p.tokens.push(t);
            p.cache_tokens.push(t);
            p.coords.push([*cur_p; 3]);
            *cur_p += 1;
        }
    };
    match known {
        Some(_) => push_1d(&[&[IM_END][..], &tk.encode("\n")].concat(), &mut p, &mut cur_p),
        None => push_1d(&head(tk, effort, tools), &mut p, &mut cur_p),
    }
    let done = known.map_or(0, |k| k.1);
    let sys_cnt = msgs.iter().take_while(|m| m.role == "system").count();
    let mut sys_at = p.tokens.len();
    for (idx, m) in msgs.iter().enumerate().skip(done) {
        if idx == sys_cnt {
            sys_at = p.tokens.len();
        }
        if m.images.is_empty() {
            push_1d(&turns(tk, std::slice::from_ref(m)), &mut p, &mut cur_p);
            continue;
        }
        let mut e = Enc { tk, out: Vec::new(), buf: String::new() };
        e.special(IM_START);
        e.buf += &format!("{}\n", m.role);
        let mut img_i = 0usize;
        for seg in m.text.split(IMG_MARK) {
            if !seg.is_empty() {
                e.buf += seg;
            }
            push_1d(&e.end(), &mut p, &mut cur_p);
            e = Enc { tk, out: Vec::new(), buf: String::new() };
            if img_i < m.images.len() {
                let img = enc(&m.images[img_i])?;
                img_i += 1;
                push_1d(&[VISION_START], &mut p, &mut cur_p);
                let off = p.tokens.len();
                let n = img.nx * img.ny;
                p.tokens.extend(std::iter::repeat_n(IMAGE_PAD, n));
                p.cache_tokens.push(img.hash_tag);
                p.cache_tokens.extend(std::iter::repeat_n(IMAGE_PAD, n - 1));
                for y in 0..img.ny {
                    for x in 0..img.nx {
                        p.coords.push([cur_p, cur_p + y as i32, cur_p + x as i32]);
                    }
                }
                cur_p += img.nx.max(img.ny) as i32;
                p.emb_spans.push((off, img.embds));
                push_1d(&[VISION_END], &mut p, &mut cur_p);
            }
        }
        if m.role == "tool" {
            e.buf += "\n";
        }
        e.special(IM_END);
        e.buf += "\n";
        push_1d(&e.end(), &mut p, &mut cur_p);
    }
    if sys_cnt == msgs.len() {
        sys_at = p.tokens.len();
    }
    if let Some((_, _, note)) = known {
        // The system part is already inside the remembered beginning
        sys_at = 0;
        push_1d(note, &mut p, &mut cur_p);
    }
    push_1d(&open(tk, effort), &mut p, &mut cur_p);
    Ok((p, sys_at))
}

/// Whether a parameter may be something other than a string, by the tool schema
fn value(tools: &[Json], name: &str, key: &str, raw: &str) -> Json {
    let p = tools.iter().filter_map(|t| t.get("function")).find(|f| f.get("name").and_then(Json::str) == Some(name)).and_then(|f| f.get("parameters")?.get("properties")?.get(key));
    fn kinds(p: &Json, v: &mut Vec<String>) {
        match p.get("type") {
            Some(Str(s)) => v.push(s.clone()),
            Some(Arr(a)) => v.extend(a.iter().filter_map(|x| x.str().map(String::from))),
            _ => {}
        }
        for k in ["anyOf", "oneOf"] {
            p.get(k).map_or(&[][..], Json::arr).iter().for_each(|x| kinds(x, v));
        }
        if p.get("enum").is_some_and(|e| e.arr().iter().all(|x| x.str().is_some())) {
            v.push("string".into());
        }
    }
    let mut k = Vec::new();
    if let Some(p) = p {
        kinds(p, &mut k);
    }
    let text = k.iter().any(|x| x == "string");
    if text && (k.iter().all(|x| x == "string") || !raw.trim_start().starts_with(['{', '['])) {
        return Str(raw.into());
    }
    Json::parse(raw).unwrap_or_else(|_| Str(raw.into()))
}
/// Text between <tool_call> and </tool_call>
pub fn parse_call(s: &str, tools: &[Json], id: String) -> Option<Call> {
    let s = s.trim_start().strip_prefix("<function=")?;
    let (name, mut s) = s.split_once('>')?;
    let mut args = Vec::new();
    while let Some(r) = s.trim_start().strip_prefix("<parameter=") {
        let (key, body) = r.split_once('>')?;
        let body = body.strip_prefix('\n').unwrap_or(body);
        // The value itself may contain </parameter>: the end is the one followed by the next parameter or the end of the call
        const END: &str = "</parameter>";
        let at = body.match_indices(END).map(|x| x.0).find(|&i| {
            let t = body[i + END.len()..].trim_start();
            t.is_empty() || t.starts_with("<parameter=") || t.starts_with("</function>")
        })?;
        let raw = &body[..at];
        args.push((key.to_string(), value(tools, name, key, raw.strip_suffix('\n').unwrap_or(raw))));
        s = &body[at + END.len()..];
    }
    s.trim_start().starts_with("</function>").then(|| Call { id, name: name.to_string(), args })
}

/// [tightfit-engine] Stream of call arguments: the client sees the tool name and the argument text as they are generated,
/// not as one piece at the end. The glued stream means the same as what `parse_call` gives (string values come
/// in pieces, others as a whole once the parameter is closed).
#[derive(Default)]
pub struct CallStream {
    pub name: Option<String>,
    pos: usize,
    open: Option<OpenParam>,
    count: usize,
}
struct OpenParam {
    key: String,
    body: usize,
    text: bool,
    sent: usize,
}
const PARAM_END: &str = "</parameter>";
fn after_decided(t: &str) -> bool {
    let t = t.trim_start();
    t.starts_with("<parameter=") || t.starts_with("</function>")
}
/// The tail after `</parameter>` is not clear yet: empty or the start of the next tag
fn after_undecided(t: &str) -> bool {
    let t = t.trim_start();
    t.is_empty() || "<parameter=".starts_with(t) || "</function>".starts_with(t)
}
fn esc(s: &str) -> String {
    let q = crate::json::quote(s);
    q[1..q.len() - 1].to_string()
}
impl CallStream {
    pub fn started(&self) -> bool {
        self.name.is_some()
    }
    /// Takes the whole call text so far. Returns the name (when it just became known) and a new piece of JSON arguments.
    /// `fin`: the call is finished, an empty tail after the last `</parameter>` counts as the end.
    pub fn feed(&mut self, c: &str, tools: &[Json], fin: bool) -> (Option<String>, String) {
        let mut out = String::new();
        let mut new_name = None;
        if self.name.is_none() {
            let Some(r) = c.trim_start().strip_prefix("<function=") else { return (None, out) };
            let Some((n, rest)) = r.split_once('>') else { return (None, out) };
            self.name = Some(n.to_string());
            new_name = Some(n.to_string());
            self.pos = c.len() - rest.len();
        }
        let name = self.name.clone().unwrap_or_default();
        loop {
            if self.open.is_none() {
                let Some(r) = c[self.pos..].trim_start().strip_prefix("<parameter=") else { break };
                let Some((key, body)) = r.split_once('>') else { break };
                if body.is_empty() && !fin {
                    break; // not known yet whether a line break follows the tag
                }
                let start = c.len() - body.len() + usize::from(body.starts_with('\n'));
                let text = matches!(value(tools, &name, key, "[]"), Str(_));
                out += if self.count == 0 { "{" } else { ", " };
                out += &crate::json::quote(key);
                out += ": ";
                if text {
                    out.push('"');
                }
                self.open = Some(OpenParam { key: key.into(), body: start, text, sent: 0 });
            }
            let Some(o) = self.open.as_mut() else { break };
            let body = &c[o.body..];
            let end = body.match_indices(PARAM_END).map(|x| x.0).find(|&i| {
                let t = &body[i + PARAM_END.len()..];
                after_decided(t) || (fin && t.trim_start().is_empty())
            });
            if let Some(at) = end {
                let raw = &body[..at];
                let raw = raw.strip_suffix('\n').unwrap_or(raw);
                if o.text {
                    out += &esc(raw.get(o.sent..).unwrap_or(""));
                    out.push('"');
                } else {
                    out += &value(tools, &name, &o.key, raw).dump();
                }
                self.pos = o.body + at + PARAM_END.len();
                self.count += 1;
                self.open = None;
                continue;
            }
            if o.text {
                // The tail may hide the end of the value: do not send it and the line break before it yet
                let mut cap = body.len().saturating_sub(PARAM_END.len() + 1);
                if let Some(i) = body.match_indices(PARAM_END).map(|x| x.0).find(|&i| after_undecided(&body[i + PARAM_END.len()..])) {
                    cap = cap.min(i.saturating_sub(1));
                }
                while cap > 0 && !body.is_char_boundary(cap) {
                    cap -= 1;
                }
                if cap > o.sent {
                    out += &esc(&body[o.sent..cap]);
                    o.sent = cap;
                }
            }
            break;
        }
        (new_name, out)
    }
    /// The call is finished (the end arrived): the rest of the arguments and the closing brace
    pub fn finish(&mut self, c: &str, tools: &[Json]) -> String {
        let (_, mut out) = self.feed(c, tools, true);
        if self.open.is_none() {
            out += if self.count == 0 { "{}" } else { "}" };
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn streamed_call_equals_parsed() {
        let t = tools(
            &Json::parse(
                r#"{"tools":[{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"},"n":{"type":"integer"},"body":{"type":"string"}}}}}]}"#,
            )
            .unwrap(),
        );
        let full = "\n<function=write>\n<parameter=path>\né.html\n</parameter>\n<parameter=n>\n3\n</parameter>\n<parameter=body>\nline \"1\"\n</parameter>\ntail\n</parameter>\n</function>\n";
        // Cut at every point: the result does not depend on how the pieces arrived
        for step in [1usize, 2, 3, 7, 1000] {
            let (mut cs, mut got, mut at) = (CallStream::default(), String::new(), 0);
            while at < full.len() {
                at = (at + step).min(full.len());
                while !full.is_char_boundary(at) {
                    at += 1;
                }
                got += &cs.feed(&full[..at], &t, false).1;
            }
            got += &cs.finish(full, &t);
            let want = Obj(parse_call(full, &t, "x".into()).unwrap().args).dump();
            assert_eq!(Json::parse(&got).unwrap().dump(), want, "step {step}: {got}");
        }
        let mut cs = CallStream::default();
        assert_eq!(cs.finish("\n<function=f>\n", &t), "{}");
    }
    #[test]
    fn call_is_parsed_by_schema() {
        let t = tools(&Json::parse(r#"{"tools":[{"type":"function","function":{"name":"edit","parameters":{"type":"object","properties":{"path":{"type":"string"},"n":{"type":"integer"},"all":{"type":"boolean"},"list":{"type":"array"}}}}}]}"#).unwrap());
        let c = parse_call("\n<function=edit>\n<parameter=path>\n12\n</parameter>\n<parameter=n>\n3\n</parameter>\n<parameter=all>\ntrue\n</parameter>\n<parameter=list>\n[\"a\", 1]\n</parameter>\n<parameter=xml>\n<a>\n</parameter>\ntail\n</parameter>\n</function>\n", &t, "x".into()).unwrap();
        assert_eq!(c.name, "edit");
        assert_eq!(Obj(c.args).dump(), r#"{"path": "12", "n": 3, "all": true, "list": ["a", 1], "xml": "<a>\n</parameter>\ntail"}"#);
        assert!(parse_call("<function=edit>\n<parameter=path>\ncut off", &t, "x".into()).is_none());
    }
    #[test]
    fn tool_answers_follow_call_order() {
        let m = messages(&Json::parse(r#"{"messages":[{"role":"user","content":[{"type":"text","text":"a"}]},{"role":"assistant","content":null,"tool_calls":[{"id":"1","type":"function","function":{"name":"f","arguments":"{\"a\":1}"}},{"id":"2","type":"function","function":{"name":"g","arguments":""}}]},{"role":"tool","tool_call_id":"2","content":"second"},{"role":"tool","tool_call_id":"1","content":"first"}]}"#).unwrap()).unwrap();
        assert_eq!((m[0].text.as_str(), m[2].text.as_str(), m[3].text.as_str()), ("a", "first", "second"));
        assert!(messages(&Json::parse(r#"{"messages":[{"role":"user","content":[{"type":"image_url"}]}]}"#).unwrap()).is_err());
    }
    #[test]
    fn image_is_parsed_by_url() {
        let m = messages(
            &Json::parse(r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},{"type":"text","text":"what is this"}]}]}"#).unwrap(),
        )
        .unwrap();
        assert_eq!(m[0].images, ["data:image/png;base64,AA=="]);
        assert!(m[0].text.contains("what is this"));
    }
}
