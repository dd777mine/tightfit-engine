"""[tightfit-engine] Checks a live server: chat, streaming, tools, chat memory, a client that hangs up.
usage: python tests/api/api_check.py [http://127.0.0.1:8090]; TIGHTFIT_API_KEY if the server requires keys"""
import http.client, json, os, sys, time, urllib.error, urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("TIGHTFIT_URL", "http://127.0.0.1:8090")
MODEL = "qwen4-35b-a3b"
HEADERS = {"Content-Type": "application/json"}
if os.environ.get("TIGHTFIT_API_KEY"):
    HEADERS["Authorization"] = "Bearer " + os.environ["TIGHTFIT_API_KEY"]
bad = 0

def ok(name, cond, note=""):
    global bad
    bad += not cond
    print(f"{'ok  ' if cond else 'FAIL'} {name} {note}", flush=True)

def ask(msgs, stream=True, **kw):
    """The answer in the form an OpenAI client assembles it"""
    body = {"model": MODEL, "messages": msgs, "stream": stream, "temperature": 0, "reasoning_effort": "none", "max_tokens": 400, **kw}
    r = urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), HEADERS), timeout=900)
    if not stream:
        j = json.load(r)
        c = j["choices"][0]
        return c["message"], c["finish_reason"], j
    m, fin, last = {"role": "assistant", "content": "", "reasoning_content": ""}, None, {}
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        j = json.loads(line[6:])
        assert "error" not in j, j
        d, fin, last = j["choices"][0]["delta"], j["choices"][0]["finish_reason"], j
        for k in ("content", "reasoning_content"):
            m[k] += d.get(k) or ""
        # A call arrives in pieces: the first one of an index names it, the next ones continue the arguments
        for c in d.get("tool_calls", []):
            calls = m.setdefault("tool_calls", [])
            if c["index"] == len(calls):
                calls.append({k: c[k] for k in ("id", "type", "function")})
            else:
                calls[c["index"]]["function"]["arguments"] += c["function"]["arguments"]
    return m, fin, last

def cached(j):
    return j["usage"]["prompt_tokens_details"]["cached_tokens"], j["usage"]["prompt_tokens"]

TOOLS = [
    {"type": "function", "function": {"name": "read", "description": "Read a file from disk", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "bash", "description": "Run a shell command", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
]
SYS = {"role": "system", "content": "You are a coding agent. " + "Keep answers short and use the tools to look at files before you answer. " * 60}

m, fin, j = ask([{"role": "user", "content": "The capital of France? One word."}], stream=False)
ok("answer without streaming", "Paris" in m["content"] and fin == "stop", repr(m["content"]))

d1 = [SYS, {"role": "user", "content": "How many lines are in /tmp/notes.txt? Read its first 20 lines with the read tool."}]
m, fin, j = ask(d1, tools=TOOLS)
c = m.get("tool_calls", [])
# The model may call several tools at once
a = next((json.loads(x["function"]["arguments"]) for x in c if x["function"]["name"] == "read"), {})
ok("streamed tool call", fin == "tool_calls" and a.get("path") == "/tmp/notes.txt", str(c))
ok("a number stays a number", isinstance(a.get("limit"), int), str(a))
d1 += [m, {"role": "tool", "tool_call_id": c[0]["id"] if c else "x", "content": "alpha\nbeta\ngamma"}]
m, fin, j = ask(d1, tools=TOOLS)
ok("answer from the tool result", fin == "stop" and ("3" in m["content"] or "three" in m["content"].lower()), repr(m["content"]))
ok("prompt taken from memory", cached(j)[0] > 900, str(cached(j)))
d1 += [m, {"role": "user", "content": "Which word was second?"}]

d2 = [SYS, {"role": "user", "content": "Say hello in German."}]
m, fin, j = ask(d2, tools=TOOLS)
ok("a new chat with a shared system part", cached(j)[0] > 900 and fin == "stop", f"{cached(j)} {m['content']!r}")

m, fin, j = ask(d1, tools=TOOLS)
ok("return to the previous chat", "beta" in m["content"].lower() and cached(j)[0] > 1000, f"{cached(j)} {m['content']!r}")

m, fin, j = ask([{"role": "user", "content": "What is 17*23? Think briefly."}], reasoning_effort="low", max_tokens=1500)
ok("reasoning is separate from the answer", "391" in m["content"] and len(m["reasoning_content"]) > 0 and "think>" not in m["content"], f"{len(m['reasoning_content'])} characters, {m['content']!r}")

m, fin, j = ask([{"role": "user", "content": "Count from 1 to 500."}], max_tokens=20)
ok("length limit", fin == "length" and j["usage"]["completion_tokens"] == 20, f"{fin} {j['usage']['completion_tokens']}")

# Hang up: the client leaves while a long prompt is being read, the next request must start quickly
h = http.client.HTTPConnection(URL.split("//")[1], timeout=60)
long = " ".join(f"item {i} is worth {i * 7 % 101}." for i in range(3000))
h.request("POST", "/v1/chat/completions", json.dumps({"model": MODEL, "stream": True, "messages": [{"role": "user", "content": long}]}), HEADERS)
h.getresponse().read(10)
time.sleep(6)
h.sock and h.sock.close(); h.close()
t = time.time()
m, fin, j = ask([{"role": "user", "content": "The capital of Italy? One word."}])
ok("client hangs up during reading", "Rome" in m["content"] and time.time() - t < 25, f"{time.time() - t:.1f} s {m['content']!r}")
try:
    ask([{"role": "robot", "content": "hi"}])
    ok("an invalid request is rejected", False)
except urllib.error.HTTPError as e:
    ok("an invalid request is rejected", e.code == 400, e.read().decode())
print(f"[tightfit-engine] failed: {bad}")
sys.exit(bad > 0)
