#!/usr/bin/env python3
"""Filled-prompt needle test for one served model at one context size (ladder step `ctx`; called by ctx-run.sh).

The prompt is about 90% of the context: real mixed text (ladder/ctx-corpus.txt: documentation, code, legal text,
table data) with N unique facts ("needles") placed at even depths, then one question that can only be answered
from them. Temperature 0, cold (cache_prompt false), streamed. Score = needles recalled. Pass = at least 90%.
The needle wording and the scoring are taken from the earlier campaign's b50-expansion/ctxtest.py.

Records, from the server's own usage and timings: prompt tokens actually sent, prompt-processing tok/s, decode
tok/s; from the client clock: time to the first reasoning token and to the first visible answer token; from the
container (xe fdinfo, cgroup): GPU memory used and system RAM used. A request cut off at the token cap is
counted apart from a wrong answer.

Writes OUT/result.json, OUT/summary.md, OUT/state ("pass" or "fail: reason").
Exit: 0 pass; 20 needles missed; 21 cut off; 22 timed out; 23 request failed or server died; 24 host RAM guard;
25 wrong server (mock where a real one is expected, or the reverse, or another model); 26 prompt could not be
built; 27 the server did not apply the requested context.
  --write-fail REASON   no test: write the three files for a run that failed before or outside the test.
"""
import argparse, hashlib, http.client, json, os, random, re, subprocess, sys, threading, time, urllib.parse, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--base", default=""); ap.add_argument("--model", required=True); ap.add_argument("--conf", required=True)
ap.add_argument("--ctx", type=int, required=True); ap.add_argument("--native", type=int, required=True)
ap.add_argument("--out", required=True); ap.add_argument("--corpus", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "ctx-corpus.txt"))
ap.add_argument("--kv-location", default="gpu"); ap.add_argument("--kv-type", default="f16")
ap.add_argument("--needles", type=int, default=10); ap.add_argument("--fill", type=float, default=0.90); ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--thinking", type=int, default=0); ap.add_argument("--deadline", type=int, default=3600)
ap.add_argument("--container", default=""); ap.add_argument("--mock", type=int, default=0)
ap.add_argument("--min-free-gb", type=float, default=12.0); ap.add_argument("--note", default="")
ap.add_argument("--load-s", type=float, default=None); ap.add_argument("--retried", default="")
ap.add_argument("--write-fail", default=None); ap.add_argument("--loaded", type=int, default=0)
a = ap.parse_args()
MOCK_ID = "ladder-ctx-mock"
os.makedirs(a.out, exist_ok=True)
res = {"conf": a.conf, "ctx": a.ctx, "native_max": a.native, "kv_location": a.kv_location, "kv_type": a.kv_type,
       "loaded": False, "status": "fail", "reason": None, "n_needles": a.needles, "recalled": 0, "mock": bool(a.mock),
       "retried": a.retried, "note": a.note, "load_s": a.load_s, "started": time.strftime("%FT%TZ", time.gmtime())}


def finish(code):
    res["finished"] = time.strftime("%FT%TZ", time.gmtime())
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    g = lambda k, f="%s": (f % res[k]) if res.get(k) is not None else "not measured"
    kv = "on the GPU" if res["kv_location"] == "gpu" else "in system RAM (--no-kv-offload)"
    lines = ["# Context test: %s at %d%s" % (a.conf, a.ctx, " (MOCK SERVER, not a model result)" if a.mock else ""), "",
             "**Result: %s**%s" % (res["status"].upper(), "" if res["status"] == "pass" else " — " + str(res["reason"])), "",
             "| | |", "|---|---|",
             "| Native maximum context (GGUF metadata) | %d |" % a.native,
             "| Context asked for | %d (no context extension flags) |" % a.ctx,
             "| Loaded | %s |" % ("yes" if res["loaded"] else "no"),
             "| KV cache | %s, %s |" % (kv, res["kv_type"]),
             "| Retry | %s |" % (res["retried"] or "none"),
             "| Prompt tokens actually sent | %s (target %s) |" % (g("prompt_tokens"), g("target_tokens")),
             "| Needles recalled | %s of %d |" % (res["recalled"], res["n_needles"]),
             "| Answer cut off at the token cap | %s |" % g("cut_off"),
             "| Time to first visible answer | %s |" % g("first_answer_s", "%.2f s"),
             "| Time to first reasoning token | %s |" % g("first_reasoning_s", "%.2f s"),
             "| Prompt processing (server timings) | %s |" % g("prefill_tps", "%.1f tok/s"),
             "| Decode at this fill (server timings) | %s |" % g("decode_tps", "%.2f tok/s"),
             "| Answer tokens / reasoning characters | %s / %s |" % (g("completion_tokens"), g("reasoning_chars")),
             "| GPU memory used, peak | %s |" % g("gpu_vram_peak_mib", "%.0f MiB"),
             "| GPU memory resident on the card, at that peak | %s |" % g("gpu_vram_resident_mib", "%.0f MiB"),
             "| GPU driver memory held in system RAM, peak | %s |" % g("gpu_system_peak_mib", "%.0f MiB"),
             "| Server process memory in system RAM, peak | %s |" % g("container_anon_peak_mib", "%.0f MiB"),
             "| Spilled to system RAM | %s |" % g("spilled"),
             "| Lowest free system memory during the run | %s |" % g("host_memavail_min_gb", "%.1f GB"),
             "| Load time | %s |" % g("load_s", "%.0f s"),
             "| Wall time of the request | %s |" % g("wall_s", "%.1f s"), ""]
    if res.get("per_needle"):
        lines += ["Needles by depth (fraction of the prompt): " + ", ".join("%.2f %s" % (d, "ok" if ok else "MISSED") for d, ok in res["per_needle"]), ""]
    if res.get("note"): lines += ["Server: " + res["note"], ""]
    if res.get("answer"): lines += ["Answer (first 600 characters):", "", "```", res["answer"][:600], "```", ""]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(lines))
    open(os.path.join(a.out, "state"), "w").write(("pass" if res["status"] == "pass" else "fail: %s" % res["reason"]) + "\n")
    print("CTX_RESULT %s ctx=%d status=%s reason=%s recalled=%s/%d kv=%s" % (a.conf, a.ctx, res["status"], res["reason"], res["recalled"], res["n_needles"], res["kv_location"]), flush=True)
    sys.exit(code)


if a.write_fail is not None:
    try:                                             # keep what an interrupted test already measured
        old = json.load(open(os.path.join(a.out, "result.json")))
        if old.get("ctx") == a.ctx and old.get("kv_location") == a.kv_location: res.update({k: v for k, v in old.items() if k not in ("status", "reason", "retried")})
    except Exception: pass
    res.update({"status": "fail", "reason": a.write_fail, "loaded": bool(a.loaded) or bool(res.get("loaded") and res.get("prompt_tokens"))})
    finish(1)

# ---- scoring, from b50-expansion/ctxtest.py ----
def _key(k): return re.sub(r"[^0-9a-z]", "", re.sub(r"^\s*project\s*", "", str(k), flags=re.I).lower())
def _code(v):
    if isinstance(v, bool): return ""
    if isinstance(v, int): return "%06d" % v if 0 <= v <= 999999 else str(v)
    m = re.search(r"(?<!\d)\d{6}(?!\d)", str(v)); return m.group(0) if m else str(v).strip()
def _flatten(o):
    out = {}
    if isinstance(o, dict):
        if len(o) == 1 and isinstance(next(iter(o.values())), (dict, list)): return _flatten(next(iter(o.values())))
        for k, v in o.items():
            if isinstance(v, (dict, list)): out.update(_flatten(v))
            else: out[_key(k)] = _code(v)
    elif isinstance(o, list):
        for e in o:
            if isinstance(e, dict):
                ks = {_key(k): v for k, v in e.items()}
                nmv = next((ks[k] for k in ("project", "name", "projectname") if k in ks), None)
                cv = next((ks[k] for k in ("code", "vaultcode", "vault") if k in ks), None)
                if nmv is not None and cv is not None: out[_key(nmv)] = _code(cv)
                else: out.update(_flatten(e))
    return out
def score_answer(ans, needles):
    got = {}
    m = re.search(r"[\[{].*[\]}]", ans, re.S)
    if m:
        try: got = _flatten(json.loads(m.group(0)))
        except Exception: got = {}
    ok = []
    for nm, code in needles:
        v = got.get(_key(nm))
        if v is None:
            mm = re.search(re.escape(nm) + r"[^0-9\n]{0,40}?(?<!\d)(\d{6})(?!\d)", ans, re.I)
            v = mm.group(1) if mm else ""
        ok.append(v == code)
    return ok

# ---- server identity: never test a server that is not the one this run started ----
def get(path, timeout=20):
    return json.load(urllib.request.urlopen(a.base + path, timeout=timeout))
def post(path, data, timeout=600):
    req = urllib.request.Request(a.base + path, json.dumps(data).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))
def ntok(s): return len(post("/tokenize", {"content": s, "add_special": False})["tokens"])

try: props = get("/props")
except Exception as e:
    res["reason"] = "did not load (no /props answer: %s)" % repr(e)[:120]; finish(23)
is_mock = props.get("mock_server") == MOCK_ID
if a.mock and not is_mock: res["reason"] = "refused: mock test, but the server on %s does not identify itself as the mock" % a.base; finish(25)
if not a.mock and ("mock_server" in props or props.get("model_alias") != a.model):
    res["reason"] = "refused: the server on %s is not this run's server (alias %r, mock marker %r)" % (a.base, props.get("model_alias"), props.get("mock_server")); finish(25)
n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
res["server_n_ctx"] = n_ctx
if n_ctx != a.ctx: res["reason"] = "did not load at this size (asked for %d, the server reports n_ctx=%s)" % (a.ctx, n_ctx); finish(27)
res["loaded"] = True

# ---- build the prompt ----
rnd = random.Random(a.seed)
corpus = open(a.corpus, encoding="utf-8").read()
allp = [p for p in corpus.split("\n\n") if p.strip()]
adj = "amber quiet northern hidden golden modest crooked silver patient ancient hollow narrow bright distant gentle rugged".split()
subj = "river harbour market library garden bridge orchard station workshop village mountain valley lantern kettle compass ledger window meadow granary tower".split()
names = set(); needles = []
while len(needles) < a.needles:
    nm = rnd.choice(adj).capitalize() + rnd.choice(subj).capitalize(); code = "%06d" % rnd.randint(0, 999999)
    if nm in names or code in corpus or nm in corpus: continue
    names.add(nm); needles.append((nm, code))
HEAD = "Read the material below carefully, then answer the question at the end.\n\n"
Q = ("\n\nQuestion: hidden in the material above are sentences of the form \"the vault code for Project X is NNNNNN\". "
     "List the vault code for every such project as one JSON object that maps the project name to its code. Output only the JSON object.")
# 1536: some models work the list out in visible text before the JSON (LFM3 used all of a 600 cap at 65K, job 0421aa)
max_tokens = 1536 if not a.thinking else max(1024, min(8192, a.ctx - int(a.ctx * a.fill) - 64))
target = min(int(a.ctx * a.fill), a.ctx - max_tokens - 64)
res.update({"target_tokens": target, "max_tokens": max_tokens, "corpus_sha256": hashlib.sha256(corpus.encode()).hexdigest()})

def build(n_par):
    body = [allp[i % len(allp)] for i in range(n_par)]
    pos = [int((i + 0.5) * n_par / a.needles) for i in range(a.needles)]
    for k in reversed(range(a.needles)):
        nm, code = needles[k]; body.insert(pos[k], "Project %s: the vault code for Project %s is %s." % (nm, nm, code))
    return HEAD + "\n\n".join(body) + Q
try:
    sample = "\n\n".join(allp[:400]); cpt = len(sample) / max(1, ntok(sample)); avg = len(sample) / 400.0
    n_par = max(a.needles, int((target - 600) * cpt / avg)); text = build(n_par); n = ntok(text)
    for _ in range(12):                              # land between 98.5% and 100% of the target (the chat template adds a few tokens)
        if target * 0.985 <= n + 40 <= target: break
        n_par = max(a.needles, int(n_par * (target * 0.993 - 40) / max(n, 1))); text = build(n_par); n = ntok(text)
    if n + 40 > target:
        while n + 40 > target and n_par > a.needles: n_par -= max(1, int((n + 40 - target) * cpt / avg) + 1); text = build(n_par); n = ntok(text)
except Exception as e:
    res["reason"] = "prompt could not be built (%s)" % repr(e)[:200]; finish(26)
res.update({"prompt_tokens_planned": n, "corpus_repeats": round(n_par / len(allp), 2), "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "depths": [round(text.index("Project %s:" % nm) / len(text), 3) for nm, _ in needles]})
print("prompt built: %d tokens by /tokenize, target %d, context %d, %d paragraphs (corpus used %.2f times)" % (n, target, a.ctx, n_par, n_par / len(allp)), flush=True)
if n_par > len(allp): print("NOTE: the corpus is shorter than this prompt; text repeats.", flush=True)

# ---- memory sampling and guards ----
def memavail_gb():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"): return int(l.split()[1]) / 1048576.0
peak = {"vram": None, "res": None, "sys": None, "anon": None, "memmin": memavail_gb()}
def gpu_sample():
    if not a.container: return
    try:
        o = subprocess.run(["docker", "exec", a.container, "sh", "-c",
                            "for f in /proc/1/fdinfo/*; do cat $f 2>/dev/null; echo ---; done; echo ===; grep -E '^(anon|shmem) ' /sys/fs/cgroup/memory.stat"],
                           capture_output=True, text=True, timeout=25).stdout
    except Exception: return
    fd, _, cg = o.partition("===")
    seen = {}
    for blk in fd.split("---"):
        kv = dict(l.split(":", 1) for l in blk.splitlines() if l.startswith("drm-") and ":" in l)
        if kv.get("drm-driver", "").strip() != "xe" or "drm-client-id" not in kv: continue
        num = lambda k: int(kv.get(k, "0").split()[0]) / 1024.0
        seen[kv["drm-client-id"].strip()] = (num("drm-total-vram0"), num("drm-resident-vram0"), num("drm-total-system"))
    if seen:
        v = sum(x[0] for x in seen.values()); r = sum(x[1] for x in seen.values()); s = sum(x[2] for x in seen.values())
        if peak["vram"] is None or v > peak["vram"]: peak["vram"], peak["res"] = v, r
        if peak["sys"] is None or s > peak["sys"]: peak["sys"] = s
    m = re.search(r"^anon (\d+)", cg, re.M)
    if m:
        an = int(m.group(1)) / 1048576.0
        if peak["anon"] is None or an > peak["anon"]: peak["anon"] = an
stop = threading.Event(); abort = {"why": None}; conn_box = {}
def watchdog():
    low = 0; t0 = time.monotonic(); last = 0
    while not stop.wait(5):
        m = memavail_gb(); peak["memmin"] = min(peak["memmin"], m)
        low = low + 1 if m < a.min_free_gb else 0
        el = time.monotonic() - t0
        if el - last >= 30:
            last = el; gpu_sample()
            print("... waiting %ds, free system memory %.1f GB, GPU memory %s MiB" % (el, m, "%.0f" % peak["vram"] if peak["vram"] is not None else "n/a"), flush=True)
        if low >= 2: abort["why"] = "ram"
        elif el > a.deadline: abort["why"] = "deadline"
        if abort["why"]:
            try: conn_box["c"].sock.shutdown(2)
            except Exception: pass
            return
gpu_sample()

# ---- the request ----
payload = {"model": a.model, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "temperature": 0, "seed": 1,
           "stream": True, "stream_options": {"include_usage": True}, "cache_prompt": False}
u = urllib.parse.urlparse(a.base); conn = http.client.HTTPConnection(u.hostname, u.port, timeout=a.deadline + 60); conn_box["c"] = conn
th = threading.Thread(target=watchdog, daemon=True); th.start()
start = time.monotonic(); t_reason = t_content = None; usage = {}; timing = {}; finish_reason = None; answer = ""; reasoning = ""; err = None
try:
    conn.request("POST", "/v1/chat/completions", json.dumps(payload).encode(), {"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200: raise RuntimeError("HTTP %d: %s" % (resp.status, resp.read(400).decode("utf-8", "replace")))
    for raw in resp:
        if not raw.startswith(b"data:"): continue
        datum = raw[5:].strip()
        if datum == b"[DONE]": break
        d = json.loads(datum); usage = d.get("usage") or usage; timing = d.get("timings") or timing
        if d.get("error"): raise RuntimeError("server error: %s" % json.dumps(d["error"])[:300])
        for ch in d.get("choices", []):
            delta = ch.get("delta") or {}; c = delta.get("content") or ""; r = delta.get("reasoning_content") or ""
            now = time.monotonic() - start
            if r and t_reason is None: t_reason = now
            if c and t_content is None: t_content = now
            answer += c; reasoning += r; finish_reason = ch.get("finish_reason") or finish_reason
except Exception as e:
    err = repr(e)[:300]
wall = time.monotonic() - start; stop.set(); gpu_sample()
ok = score_answer(answer, needles)
vr, rs_, sy = peak["vram"], peak["res"], peak["sys"]
spill = []
if a.kv_location != "gpu": spill.append("KV cache in system RAM")
if vr is not None and rs_ is not None and vr - rs_ > 256: spill.append("%.0f MiB of GPU buffers not resident on the card" % (vr - rs_))
if sy is not None and sy > 1024: spill.append("%.0f MiB of GPU driver memory in system RAM" % sy)
res.update({"prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "first_answer_s": t_content, "first_reasoning_s": t_reason, "wall_s": round(wall, 1),
            "prefill_tps": timing.get("prompt_per_second"), "decode_tps": timing.get("predicted_per_second"),
            "prompt_n": timing.get("prompt_n"), "prompt_ms": timing.get("prompt_ms"), "cache_n": timing.get("cache_n"),
            "predicted_n": timing.get("predicted_n"), "finish_reason": finish_reason, "cut_off": finish_reason == "length",
            "reasoning_chars": len(reasoning), "recalled": sum(ok), "per_needle": list(zip(res["depths"], ok)),
            "gpu_vram_peak_mib": vr, "gpu_vram_resident_mib": rs_, "gpu_system_peak_mib": sy, "container_anon_peak_mib": peak["anon"],
            "host_memavail_min_gb": round(peak["memmin"], 1), "spilled": "; ".join(spill) if spill else ("no" if vr is not None else "not measured"),
            "answer": answer[:3000], "error": err})
need = -(-a.needles * 9 // 10)                      # 9 of 10
if abort["why"] == "ram":
    res["reason"] = "out of memory (host RAM guard: free system memory fell under %.0f GB)" % a.min_free_gb; finish(24)
if abort["why"] == "deadline":
    res["reason"] = "timed out (no finished answer within %d s)" % a.deadline; finish(22)
if err or not usage.get("prompt_tokens"):
    res["reason"] = "request failed (%s)" % (err or "no usage record from the server"); finish(23)
if sum(ok) >= need:
    res["status"] = "pass"; finish(0)
if finish_reason == "length":
    res["reason"] = "cut off (the answer hit the %d-token cap with %d of %d needles given%s)" % (max_tokens, sum(ok), a.needles, "; no visible answer began" if t_content is None else ""); finish(21)
res["reason"] = "needles missed (%d of %d recalled, %d needed)" % (sum(ok), a.needles, need); finish(20)
