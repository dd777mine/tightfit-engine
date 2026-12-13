# Download a large file in several connections, with resume and sha256 check. usage: hf_get.py <url> <file> <size> <sha256> [connections]
import hashlib, os, sys, threading, time, urllib.request
url, path, size, want = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; n = int(sys.argv[5]) if len(sys.argv) > 5 else 12
CH = 32 << 20; mark = path + '.parts'; done = set()
if os.path.exists(mark): done = {int(x) for x in open(mark).read().split()}
elif os.path.exists(path): done = set(range(os.path.getsize(path) // CH))   # beginning already fetched in one stream
f = os.open(path, os.O_RDWR | os.O_CREAT, 0o644); os.ftruncate(f, size); todo = [i for i in range((size + CH - 1) // CH) if i not in done]; lock = threading.Lock(); got = [0]
log = open(mark, 'w'); log.write(' '.join(map(str, done)) + ' '); log.flush()
def work():
    while True:
        with lock:
            if not todo: return
            i = todo.pop(0)
        a, b = i * CH, min(size, (i + 1) * CH); errors = 0
        while a < b:
            try:
                r = urllib.request.urlopen(urllib.request.Request(url, headers={'Range': f'bytes={a}-{b-1}', 'User-Agent': 'curl/8'}), timeout=30)
                if r.status != 206: raise OSError(f'HTTP {r.status}')
                t0, a0 = time.time(), a
                while a < b:
                    d = r.read(min(1 << 20, b - a))
                    if not d: break
                    os.pwrite(f, d, a); a += len(d); got[0] += len(d); errors = 0
                    if time.time() - t0 > 15 and (a - a0) / (time.time() - t0) < 3e5: break      # throttled connection: open a new one
            except Exception as e:
                errors += 1; print('retry', i, e, flush=True); time.sleep(2)
                if errors >= 60: print('giving up: run again to resume', flush=True); os._exit(1)
        with lock: log.write(f'{i} '); log.flush()
ts = [threading.Thread(target=work, daemon=True) for _ in range(n)]; [t.start() for t in ts]; last = 0
while any(t.is_alive() for t in ts):
    time.sleep(10); print(f'{time.strftime("%T")} {got[0]/1e9:.2f} GB, {(got[0]-last)/1e7:.1f} MB/s, chunks left {len(todo)}', flush=True); last = got[0]
h = hashlib.sha256()
with open(path, 'rb') as r:
    while d := r.read(1 << 24): h.update(d)
ok = h.hexdigest() == want; print(path, 'OK' if ok else 'sha256 MISMATCH', flush=True); os.remove(mark)
if not ok: os.replace(path, path + '.bad'); print('the file is kept as', path + '.bad', '- run again to download it anew', flush=True)
sys.exit(not ok)
