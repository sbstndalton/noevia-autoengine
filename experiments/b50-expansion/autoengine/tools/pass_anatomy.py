#!/usr/bin/env python3
"""Council r5 item 5: 27B pass anatomy without per-op sync (measurement only, no engine code).

usage: pass_anatomy.py run OUTDIR [CTX,...]        (inside an evalq job only: b50.lock; CTX in 4k, 32k; default both)
       pass_anatomy.py analyze VDIR [--prof DIR]    (no GPU: re-analyse a finished result directory)
       pass_anatomy.py report OUTDIR                (markdown for research/R5-PASS-ANATOMY.md, stdout)

run: one llama-server per context with the 27B measured_best config (rules.json measured_best env and the frozen
flags/ctx of state/live/frozen.json) on the master image (rules.json images.ae-llama-master, which carries VTune 2026.4
under /opt/intel/oneapi/vtune). llama-server runs under `vtune -collect xpu-offload -start-paused` (Level Zero host API
and GPU task timing, no per-op queue sync). Warm-up, then the prompt is prefilled with collection paused (n_predict 1,
prompt cached), the collection is resumed, the same prompt is sent again for 256 decode tokens (only the last prompt
token is re-evaluated), and the collection is paused and the server ended with SIGTERM. So the window holds one request whose server timings give the
exact token, draft and target-pass counts. Container ae-pa27 (port 18297), removed on exit. Every wait has a deadline.

analyze: reads the VTune SQLite result (sqlite-db/dicer.db): every GPU task instance (start/end, device, kernel name,
purpose) and every host Level Zero call. Output VDIR/anatomy.json:
  - GPU-busy share per card over the window (union of all task instances on that card);
  - kernel instances and ms per target pass by kernel name, top 20 non-mat-vec kernels;
  - memory copies (count, ms) and host waits (*Synchronize calls: count, ms) per pass;
  - decode segments: runs of GPU work separated by gaps where neither card is busy; the segment kinds per pass
    (clustered by kernel count), their durations and the gaps before them;
  - idle per card inside segments next to a copy (exchange) vs elsewhere;
  - synced (0533 GGML_SYCL_OP_PROFILE, prof-report.md) / unsynced (this run) ms per pass per op class.
Gates (council r5 item 5, written before the run) are evaluated in `report`.
"""
import bisect, json, os, re, sqlite3, statistics, subprocess, sys, time, urllib.request
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

NAME, PORT = "ae-pa27", 18297
MODELS = "/srv/noevia-models"
LIVE = os.path.expanduser("~/noevia-work/autoengine")       # canonical rules.json / frozen.json (lead keeps them current)
FROZEN = os.path.join(LIVE, "state", "live", "frozen.json")
MB_KEY = "Qwen3.8-27B-UD-Q4_K_XL-048b85"
PROF0533 = os.path.expanduser("~/noevia-work/agents/r1-flagsweep-27b-runs/prof")
TARGET = {"4k": 3600, "32k": 32000}
N_DECODE = 256
SEG_GAP_MS = 0.3          # a gap with both cards idle longer than this ends a decode segment
SETVARS = "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1"


def log(*a):
    print(time.strftime("%H:%M:%SZ", time.gmtime()), *a, flush=True)


def sh(args, timeout=120, check=False):
    r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"{args[:4]} rc={r.returncode}: {r.stderr[-400:]}")
    return r


# ------------------------------------------------------------------ run (GPU, evalq only)
def config():
    fz = json.load(open(FROZEN))
    rules = json.load(open(os.path.join(LIVE, "rules.json")))
    mb = rules["measured_best"][MB_KEY]["config"]
    img = rules["images"]["ae-llama-master"]["ref"]
    m = fz["models"]["27b"]
    assert m["gguf"] == mb["gguf"], "frozen 27B and measured_best 27B are different files"
    return img, dict(mb.get("env") or {}), list(m["flags"]), m["gguf"]


def argv(vdir, img, env, flags, gguf):
    gid = sh(["getent", "group", "render"]).stdout.split(":")[2]
    if "--cache-ram" not in flags:
        flags = flags + ["--cache-ram", "2048"]
    a = ["docker", "run", "-d", "--name", NAME, "--device", "/dev/dri/renderD128", "--device", "/dev/dri/renderD129",
         "--group-add", gid, "-u", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", "--cap-add", "SYS_PTRACE",
         "-p", f"127.0.0.1:{PORT}:8080", "-v", f"{MODELS}:/m:ro", "-v", f"{vdir}:/work"]
    for k, v in sorted(env.items()):
        a += ["-e", f"{k}={v}"]
    srv = ["/app/llama-server", "-m", f"/m/{gguf}"] + flags + ["--host", "0.0.0.0", "--port", "8080",
                                                                 "--alias", "ae-candidate"]
    cmd = f"{SETVARS}; exec vtune -collect xpu-offload -start-paused -r /work/vt -- " + " ".join(srv)
    return a + ["--entrypoint", "bash", img, "-c", cmd]


def post(path, body, timeout):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def running():
    return sh(["docker", "inspect", "-f", "{{.State.Running}}", NAME], 30).stdout.strip() == "true"


def healthy(deadline):
    while time.time() < deadline:
        if not running():
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False


def rm():
    sh(["docker", "rm", "-f", NAME], 90)
    end = time.time() + 120
    while time.time() < end and sh(["docker", "ps", "-aq", "--filter", f"name=^{NAME}$"], 30).stdout.strip():
        time.sleep(2)


def vt_cmd(cmd, timeout=180):
    r = sh(["docker", "exec", NAME, "bash", "-c", f"{SETVARS}; vtune -command {cmd} -r /work/vt"], timeout)
    return r.returncode, (r.stdout + r.stderr)[-600:]


def stats(r):
    t = r.get("timings") or {}
    s = {k: t.get(k) for k in ("predicted_n", "predicted_ms", "predicted_per_second", "prompt_n", "prompt_ms",
                               "draft_n", "draft_n_accepted")}
    n, acc, ms = s["predicted_n"] or 0, s["draft_n_accepted"] or 0, s["predicted_ms"] or 0
    s["passes"] = n - acc
    s["pass_ms"] = round(ms / (n - acc), 3) if n - acc > 0 else None
    return s


def fit_prompt(target, seed=9100):
    from ae.bench import synth_text
    words = int(target / 1.17)
    for _ in range(4):
        text = synth_text(words, seed)
        n = len(post("/tokenize", {"content": text}, 300)["tokens"])
        if abs(n - target) / target < 0.02:
            break
        words = int(words * target / n)
    return text, n


def run_ctx(out, ctx):
    from ae.bench import g2_prompts
    vdir = os.path.join(out, f"27b-{ctx}")
    os.makedirs(vdir, exist_ok=True)
    os.chmod(vdir, 0o777)
    img, env, flags, gguf = config()
    res = {"ctx": ctx, "image": img, "env": env, "flags": flags, "target_tokens": TARGET[ctx],
           "loadavg_start": os.getloadavg()[:3]}
    a = argv(vdir, img, env, flags, gguf)
    open(os.path.join(vdir, "launch.txt"), "w").write(" ".join(a) + "\n")
    rm()
    t0 = time.time()
    try:
        sh(a, 300, check=True)
        if not healthy(time.time() + 900):
            raise RuntimeError("not healthy")
        res["load_s"] = round(time.time() - t0, 1)
        post("/completion", {"prompt": "Hello", "n_predict": 8, "temperature": 0.0, "top_k": 1, "seed": 42}, 300)
        post("/completion", {"prompt": g2_prompts(1)[0], "n_predict": 16, "temperature": 0.0, "top_k": 1,
                             "seed": 42, "cache_prompt": False}, 900)
        text, n = fit_prompt(TARGET[ctx])
        res["prompt_tokens"] = n
        res["prefill"] = stats(post("/completion", {"prompt": text, "n_predict": 1, "temperature": 0.0, "top_k": 1,
                                                    "seed": 42, "cache_prompt": True}, 3600))
        log(ctx, "prefill", res["prefill"])
        rc, txt = vt_cmd("resume")
        res["resume"] = {"rc": rc, "out": txt[-200:]}
        log(ctx, "resume rc", rc)
        time.sleep(1.0)
        res["decode"] = stats(post("/completion", {"prompt": text, "n_predict": N_DECODE, "ignore_eos": True,
                                                   "temperature": 0.0, "top_k": 1, "seed": 42,
                                                   "cache_prompt": True}, 1800))
        log(ctx, "decode", res["decode"])
        rc, txt = vt_cmd("pause")
        res["pause"] = {"rc": rc, "out": txt[-200:]}
        # `vtune -command stop` hangs with the target suspended (CPU-only probe 20:56Z): pause, then end the server
        # with SIGTERM; vtune finalises the result and exits with it
        sh(["docker", "exec", NAME, "pkill", "-TERM", "-x", "llama-server"], 60)
        end = time.time() + 900
        while time.time() < end and running():
            time.sleep(5)
        res["finalise_s"] = round(time.time() - t0 - res["load_s"], 1)
        if running():
            res["note"] = "still running 900 s after stop: docker stop"
            sh(["docker", "stop", "-t", "60", NAME], 120)
    except Exception as e:
        res["error"] = repr(e)[:400]
        log("ERROR", ctx, res["error"])
    finally:
        lg = sh(["docker", "logs", "--tail", "3000", NAME], 60)
        open(os.path.join(vdir, "server.log"), "w").write(lg.stdout + lg.stderr)
        rm()
        res["loadavg_end"] = os.getloadavg()[:3]
    # CSV and summary reports for humans (no GPU devices)
    rep = sh(["docker", "run", "--rm", "--name", NAME + "-rep", "--network", "none", "-u",
              f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", "-v", f"{vdir}:/work", "--entrypoint", "bash", img,
              "-c", f"{SETVARS}; vtune -report summary -r /work/vt > /work/summary.txt 2>&1; "
                    "vtune -report hotspots -r /work/vt -group-by computing-task -format csv -csv-delimiter comma "
                    "> /work/tasks.csv 2>/work/report.err; echo rc $?"], 1800)
    res["report"] = rep.stdout.strip()[-200:]
    with open(os.path.join(vdir, "run.json"), "w") as f:
        json.dump(res, f, indent=1)
    if "error" not in res:
        try:
            analyze(vdir)
        except Exception as e:
            log("ERROR analyze", ctx, repr(e)[:400])
    return res


def mode_run(out, ctxs):
    os.makedirs(out, exist_ok=True)
    for c in ctxs:
        r = run_ctx(out, c)
        with open(os.path.join(out, "results.jsonl"), "a") as f:
            f.write(json.dumps(r) + "\n")


# ------------------------------------------------------------------ analyze (no GPU)
STOP = {"sycl", "_V1", "V1", "queue", "handler", "nd_item", "detail", "props_kernel", "lauch_kernel", "launch_kernel",
        "RoundedRangeKernel", "item", "vec", "half_impl", "half", "dpct", "dim3", "ggml_sycl_detail", "oneapi", "mkl",
        "gpu", "ggml_sycl_esimd", "ggml_backend_sycl_context", "ggml_tensor", "access", "mode", "usmMem_t", "kernel_impl", "LEVEL1_API"}


def short_name(raw):
    if not raw.startswith("_Z"):
        return raw
    raw = re.sub(r"L[a-z]n?\d+E", "", raw)              # integer template literals (Li8E) are not names
    toks = []
    i = 0
    while i < len(raw):
        m = re.match(r"(\d+)", raw[i:])
        if m and (i == 0 or not raw[i - 1].isdigit()):
            n = int(m.group(1))
            j = i + len(m.group(1))
            tok = raw[j:j + n]
            if n > 1 and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", tok or "-"):
                toks.append(tok)
                i = j + n
                continue
        i += 1
    toks = [t for t in toks if t not in STOP and not re.fullmatch(r"block_\w+|[A-Z]|[a-z]", t)
            and not t.startswith("vec_dot") and t not in ("handler",)]
    if not toks:
        return raw[:60]
    name = toks[0]
    extra = [t for t in toks[1:] if t.startswith("op_") or t.endswith("_policy") or t.startswith("xmx_traits_")]
    m = re.search(r"block_(iq\d_(?:xxs|xs|nl|s|m)|q\d_(?:K|0|1)|mxfp4)", raw)
    if "mul_mat_vec" in name and m:
        extra.append(m.group(1))
    return name + (f"<{extra[0]}>" if extra else "")


QUANT = re.compile(r"^quantize_|_quantize_row|^quantize")          # activation quantise (not dequantize_)
MATVEC = re.compile(r"mul_mat_vec|xmx_mul_mat|dmmv|esimd_launch|mmvq|gemm|mul_mat_q|dequantize_mul_mat|matmul|gemv", re.I)


def op_class(name, purpose):
    if purpose in (1, 3, 4):
        return "COPY"
    n = name.lower()
    for pat, oc in ((r"flash_attn|fattn", "FLASH_ATTN_EXT"), (r"gated_delta|delta_net", "GATED_DELTA_NET"),
                    (r"quantize_row|quantize_q8|quantize_mmq", "MUL_MAT"), (MATVEC.pattern, "MUL_MAT"),
                    (r"rms_norm", "RMS_NORM"), (r"l2_norm", "L2_NORM"), (r"ssm_conv", "SSM_CONV"),
                    (r"rope", "ROPE"), (r"get_rows", "GET_ROWS"), (r"set_rows", "SET_ROWS"), (r"concat", "CONCAT"),
                    (r"cpy|dup|cont", "CPY"), (r"swiglu|geglu|unary_gated|glu", "GLU"),
                    (r"op_add|add_unary|_add", "ADD"), (r"op_mul|unary_mul", "MUL"), (r"sigmoid|silu|unary", "UNARY"),
                    (r"soft_max|softmax", "SOFT_MAX"), (r"argsort|topk|top_k", "TOPK"), (r"scale", "SCALE"),
                    (r"allreduce|b50link|reduce", "ALLREDUCE")):
        if re.search(pat, n):
            return oc
    return "OTHER"


def union(iv):
    """total length and merged list of [s, e) intervals"""
    iv = sorted(iv)
    out = []
    for s, e in iv:
        if out and s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return sum(e - s for s, e in out), out


def load_db(path):
    c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    freq = c.execute("select sys_frequency from dd_marker_info").fetchone()[0]
    k = 1000.0 / freq                                     # ticks -> ms
    node_dev = {}
    try:
        for b, tile in c.execute("select b.rowid, n.tile from dd_band b join dd_gpu_node n on n.rowid=b.dd_gpu_node"):
            node_dev[b] = tile
    except sqlite3.Error:
        pass
    gpu = []
    q = ("select g.start_tsc, g.end_tsc, g.__bucket_idx, ctt.name, ctt.purpose, cq.device, ctt.global_dim_str, "
         "ctt.local_dim_str from gpu_compute_task_data g join dd_compute_task ct on ct.rowid=g.attr "
         "join dd_compute_task_type ctt on ctt.rowid=ct.type left join dd_compute_queue cq on cq.rowid=ct.queue")
    for s, e, b, name, purpose, qdev, gdim, ldim in c.execute(q):
        dev = node_dev.get(b, qdev)
        gpu.append((s, e, dev, name, purpose, gdim))
    host = []
    q = ("select t.start_tsc, t.end_tsc, tt.name from task_data t join dd_task d on d.rowid=t.attr "
         "join dd_task_type tt on tt.rowid=d.type")
    for s, e, name in c.execute(q):
        host.append((s, e, name))
    return k, gpu, host


def synced_0533(ctx):
    """0533 decode ms per target pass by op class, summed over devices, from the s1/s2 TSV snapshots"""
    vdir = os.path.join(PROF0533, f"27b-{ctx}")
    try:
        res = [json.loads(l) for l in open(os.path.join(PROF0533, "results.jsonl"))]
        passes = next(r["decode"]["passes"] for r in res if r.get("ctx") == ctx)
    except (OSError, StopIteration, KeyError):
        return None
    def tsv(p):
        d = {}
        for line in open(p).read().splitlines()[1:]:
            f = line.split("\t")
            if len(f) >= 6:
                d[f[0]] = (int(f[1]), float(f[4]))
        return d
    try:
        a, b = tsv(os.path.join(vdir, "s1.tsv")), tsv(os.path.join(vdir, "s2.tsv"))
    except OSError:
        return None
    agg, calls = defaultdict(float), defaultdict(int)
    for key, (n, ms) in b.items():
        n0, ms0 = a.get(key, (0, 0.0))
        if n - n0 <= 0:
            continue
        op = key.split("|")[0].split("+")[0]
        agg[op] += ms - ms0
        calls[op] += n - n0
    return {op: {"ms_per_pass": round(v / passes, 3), "calls_per_pass": round(calls[op] / passes, 1)}
            for op, v in agg.items()}, passes


def analyze(vdir, prof_ctx=None):
    run = json.load(open(os.path.join(vdir, "run.json")))
    passes = (run.get("decode") or {}).get("passes")
    k_marker, gpu, host = load_db(os.path.join(vdir, "vt", "sqlite-db", "dicer.db"))
    if not gpu:
        raise SystemExit("no GPU task instances in the result")
    # 0614 finding: -start-paused does not stop the Level Zero task tracing (load, warm-up and prefill are in the
    # result too), and the stored timestamps do not run at dd_marker_info.sys_frequency (1e9): the decode request's
    # cluster lasts 10x its server time at 1 ns/tick. So pick the tick rate and the decode window together: split the
    # timeline at gaps > 0.5 s with both cards idle, and take the (rate, cluster) whose length best matches the
    # decode request's server time (prompt_ms + predicted_ms).
    dec = run.get("decode") or {}
    want_ms = (dec.get("predicted_ms") or 0) + (dec.get("prompt_ms") or 0)
    _, allm0 = union([(g[0], g[1]) for g in gpu])
    best = None
    for hz in (1e9, 1e10, 3.072e9, 1e8):
        kk = 1000.0 / hz
        cl = [[allm0[0][0], allm0[0][1]]]
        for s0, e0 in allm0[1:]:
            if (s0 - cl[-1][1]) * kk > 500:
                cl.append([s0, e0])
            else:
                cl[-1][1] = e0
        for c0, c1 in cl:
            err = abs((c1 - c0) * kk / want_ms - 1) if want_ms else 0
            if best is None or err < best[0]:
                best = (err, hz, c0, c1)
    err, hz, w0, w1 = best
    k = 1000.0 / hz
    gpu = [g for g in gpu if g[0] >= w0 and g[1] <= w1]
    host = [h for h in host if h[0] >= w0 and h[1] <= w1]
    devs = sorted({g[2] for g in gpu if g[2] is not None})
    t0, t1 = w0, w1
    win = (t1 - t0) * k
    P = passes or 1
    A = {"vdir": vdir, "ctx": run.get("ctx"), "tick_hz": hz, "marker_hz": 1000.0 / k_marker,
         "window_vs_server_err_pct": round(100 * err, 2), "server_decode_ms": round(want_ms, 1),
         "window_ms": round(win, 1), "passes": passes,
         "pass_ms_server": (run.get("decode") or {}).get("pass_ms"), "pass_ms_window": round(win / P, 3),
         "decode": run.get("decode"), "n_gpu_instances": len(gpu), "n_host_calls": len(host)}
    # ---- busy share per card
    cards = {}
    per_dev_iv = {}
    for d in devs:
        iv = [(g[0], g[1]) for g in gpu if g[2] == d]
        tot, merged = union(iv)
        per_dev_iv[d] = merged
        kern = union([(g[0], g[1]) for g in gpu if g[2] == d and g[4] not in (1, 3, 4)])[0]
        cop = union([(g[0], g[1]) for g in gpu if g[2] == d and g[4] in (1, 3, 4)])[0]
        cards[f"dev{d}"] = {"busy_pct": round(100 * tot * k / win, 1), "busy_ms_per_pass": round(tot * k / P, 3),
                            "kernel_ms_per_pass": round(kern * k / P, 3), "copy_ms_per_pass": round(cop * k / P, 3),
                            "idle_ms_per_pass": round((win - tot * k) / P, 3),
                            "instances_per_pass": round(sum(1 for g in gpu if g[2] == d) / P, 1)}
    A["cards"] = cards
    # ---- kernels by name
    by = defaultdict(lambda: {"n": 0, "ms": 0.0, "class": None, "devs": set(), "dims": {}})
    cls = defaultdict(lambda: defaultdict(float))
    for s, e, d, name, purpose, gdim in gpu:
        sn = short_name(name or "?")
        x = by[sn]
        x["n"] += 1
        x["ms"] += (e - s) * k
        x["class"] = op_class(sn, purpose)
        x["devs"].add(d)
        dm = x["dims"].setdefault(gdim or "", [0, 0.0])
        dm[0] += 1
        dm[1] += (e - s) * k
        cls[x["class"]][f"dev{d}"] += (e - s) * k
    rows = []
    for sn, x in by.items():
        rows.append({"kernel": sn, "class": x["class"], "per_pass": round(x["n"] / P, 2),
                     "ms_per_pass": round(x["ms"] / P, 4), "us_mean": round(1000 * x["ms"] / x["n"], 2),
                     "matvec": bool(MATVEC.search(sn)) and x["class"] == "MUL_MAT" and not QUANT.search(sn),
                     "dims": [[dd, round(v[0] / P, 2), round(v[1] / P, 4)]
                              for dd, v in sorted(x["dims"].items(), key=lambda kv: -kv[1][1])[:8]]})
    rows.sort(key=lambda r: -r["ms_per_pass"])
    A["kernels"] = rows
    A["top20_non_matvec"] = [r for r in rows if not r["matvec"] and r["class"] != "COPY"][:20]
    A["classes_ms_per_pass"] = {c: {kk: round(v / P, 3) for kk, v in sorted(dv.items())} | {"sum": round(sum(dv.values()) / P, 3)}
                                for c, dv in sorted(cls.items(), key=lambda kv: -sum(kv[1].values()))}
    # ---- copies and host waits
    cp = [g for g in gpu if g[4] in (1, 3, 4)]
    A["copies"] = {"per_pass": round(len(cp) / P, 1), "ms_per_pass": round(sum((g[1] - g[0]) for g in cp) * k / P, 3),
                   "by_kind": {}}
    for g in cp:
        kk = f"{short_name(g[3])}|p{g[4]}|dev{g[2]}"
        e = A["copies"]["by_kind"].setdefault(kk, [0, 0.0])
        e[0] += 1
        e[1] += (g[1] - g[0]) * k
    A["copies"]["by_kind"] = {kk: {"per_pass": round(v[0] / P, 2), "ms_per_pass": round(v[1] / P, 3)}
                              for kk, v in sorted(A["copies"]["by_kind"].items(), key=lambda kv: -kv[1][1])}
    hw = defaultdict(lambda: [0, 0.0])
    hin = host
    for s, e, name in hin:
        hw[name][0] += 1
        hw[name][1] += (e - s) * k
    A["host_calls"] = {n: {"per_pass": round(v[0] / P, 2), "ms_per_pass": round(v[1] / P, 3)}
                       for n, v in sorted(hw.items(), key=lambda kv: -kv[1][1])}
    waits = {n: v for n, v in A["host_calls"].items() if "Synchronize" in n or "QueryStatus" in n}
    A["host_waits"] = {"calls_per_pass": round(sum(v["per_pass"] for v in waits.values()), 2),
                       "ms_per_pass": round(sum(v["ms_per_pass"] for v in waits.values()), 3), "by_call": waits}
    # ---- decode segments (both cards idle > SEG_GAP_MS separates them)
    _, allm = union([(g[0], g[1]) for g in gpu])
    thr = SEG_GAP_MS / k
    segs = []
    cur = [allm[0][0], allm[0][1], 0.0]
    gaps_before = [None]
    for s, e in allm[1:]:
        if s - cur[1] > thr:
            segs.append(cur)
            gaps_before.append((s - cur[1]) * k)
            cur = [s, e, 0.0]
        else:
            cur[1] = e
    segs.append(cur)
    starts = [g[0] for g in gpu]
    order = sorted(range(len(gpu)), key=lambda i: starts[i])
    j = 0
    seginfo = []
    for si, (s, e, _) in enumerate(segs):
        n = 0
        while j < len(order) and gpu[order[j]][0] <= e:
            n += 1
            j += 1
        seginfo.append({"dur_ms": (e - s) * k, "n": n, "gap_before_ms": gaps_before[si]})
    A["segments"] = {"gap_threshold_ms": SEG_GAP_MS, "count": len(seginfo),
                     "per_pass": round(len(seginfo) / P, 2),
                     "between_idle_ms_per_pass": round(sum(x["gap_before_ms"] or 0 for x in seginfo) / P, 3)}
    # gap histogram over every both-cards-idle gap
    hist = defaultdict(lambda: [0, 0.0])
    for (a0, a1), (b0, _) in zip(allm, allm[1:]):
        g = (b0 - a1) * k
        lab = ("<0.01" if g < 0.01 else "0.01-0.05" if g < 0.05 else "0.05-0.3" if g < 0.3 else "0.3-1"
               if g < 1 else "1-5" if g < 5 else ">5")
        hist[lab][0] += 1
        hist[lab][1] += g
    A["both_idle_gaps"] = {lab: {"per_pass": round(v[0] / P, 2), "ms_per_pass": round(v[1] / P, 3)}
                           for lab, v in sorted(hist.items())}
    # segment kinds: cluster by kernel count (sorted, split where the count jumps by > 30 %)
    ns = sorted({x["n"] for x in seginfo})
    groups, g0 = [], [ns[0]]
    for v in ns[1:]:
        if v > g0[-1] * 1.3 + 2:
            groups.append(g0)
            g0 = [v]
        else:
            g0.append(v)
    groups.append(g0)
    kinds = []
    for gi, grp in enumerate(groups):
        mem = [x for x in seginfo if grp[0] <= x["n"] <= grp[-1]]
        gb = [x["gap_before_ms"] for x in mem if x["gap_before_ms"] is not None]
        kinds.append({"kernels": f"{grp[0]}-{grp[-1]}", "count": len(mem), "per_pass": round(len(mem) / P, 2),
                      "dur_ms_median": round(statistics.median(x["dur_ms"] for x in mem), 3),
                      "dur_ms_mean": round(statistics.mean(x["dur_ms"] for x in mem), 3),
                      "gap_before_ms_median": round(statistics.median(gb), 3) if gb else None,
                      "gap_before_ms_mean": round(statistics.mean(gb), 3) if gb else None})
    A["segment_kinds"] = sorted(kinds, key=lambda x: -x["per_pass"])
    A["segment_sample"] = [{kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in x.items()}
                           for x in seginfo[1:25]]
    # ---- idle inside segments per card, next to a copy or not
    seg_iv = [(s, e) for s, e, _ in segs]
    cop_by_dev = defaultdict(list)
    for g in cp:
        cop_by_dev[g[2]].append((g[0], g[1]))
    any_copy = sorted((g[0], g[1]) for g in cp)
    idle = {}
    for d in devs:
        mer = per_dev_iv[d]
        near, other = 0.0, 0.0
        si = 0
        cs = sorted(cop_by_dev[d])
        ends = {e for _, e in cs}
        startset = {s for s, _ in cs}
        cstarts = [s for s, _ in any_copy]
        for (a0, a1), (b0, b1) in zip(mer, mer[1:]):
            g = b0 - a1
            if g <= 0:
                continue
            while si < len(seg_iv) and seg_iv[si][1] < a1:
                si += 1
            inside = si < len(seg_iv) and seg_iv[si][0] <= a1 and b0 <= seg_iv[si][1]
            if not inside:
                continue
            # copy-adjacent: this card's busy run before/after the gap ends/starts with a copy, or any card copies
            # during the gap (the exchange partner)
            i = bisect.bisect_left(cstarts, a1 - (b0 - a1))
            overl = any(cs0 < b0 and ce0 > a1 for cs0, ce0 in any_copy[max(0, i - 4):i + 8])
            adj = overl or a1 in ends or b0 in startset
            if adj:
                near += g
            else:
                other += g
        idle[f"dev{d}"] = {"in_segment_idle_ms_per_pass": round((near + other) * k / P, 3),
                           "next_to_copy_ms_per_pass": round(near * k / P, 3),
                           "other_ms_per_pass": round(other * k / P, 3)}
    A["idle_in_segments"] = idle
    # ---- synced vs unsynced per op class
    sy = synced_0533(prof_ctx or run.get("ctx"))
    if sy:
        syn, sp = sy
        uns = {c: v["sum"] for c, v in A["classes_ms_per_pass"].items()}
        uns_alias = dict(uns)
        uns_alias["ALLREDUCE"] = uns.get("ALLREDUCE", 0) + uns.get("COPY", 0)
        A["synced_vs_unsynced"] = {op: {"synced_ms": v["ms_per_pass"], "synced_calls": v["calls_per_pass"],
                                        "unsynced_ms": round(uns_alias.get(op, 0.0), 3),
                                        "ratio": round(v["ms_per_pass"] / uns_alias[op], 2) if uns_alias.get(op) else None}
                                   for op, v in sorted(syn.items(), key=lambda kv: -kv[1]["ms_per_pass"])}
        A["synced_passes_0533"] = sp
    with open(os.path.join(vdir, "anatomy.json"), "w") as f:
        json.dump(A, f, indent=1, default=list)
    log("analyze", vdir, "window", A["window_ms"], "passes", passes, "busy",
        {d: c["busy_pct"] for d, c in cards.items()}, "segments/pass", A["segments"]["per_pass"])
    return A


# ------------------------------------------------------------------ report
def gates(A):
    busy = min(c["busy_pct"] for c in A["cards"].values())
    between = A["segments"]["between_idle_ms_per_pass"]
    exch = max(v["next_to_copy_ms_per_pass"] for v in A["idle_in_segments"].values())
    q = sum(r["ms_per_pass"] for r in A["kernels"] if QUANT.search(r["kernel"]))
    q8 = sum(r["ms_per_pass"] for r in A["kernels"] if r["matvec"] and "q8_0" in r["kernel"])
    nd = max(1, len(A["cards"]))
    return [("GPU busy >= 90 % on both cards (remainder is kernels; close r1 #5 step 2)", f"{busy:.1f} %", busy >= 90),
            ("idle between decodes > 8 ms/pass (r1 #5 step 2 gate)", f"{between:.2f} ms", between > 8),
            ("idle next to exchange copies > 6 ms/pass on a card (size r4 item 10 for decode)", f"{exch:.2f} ms",
             exch > 6),
            ("item 9: quantise kernels + q8_0 mat-vecs >= 1.0 ms/pass/card", f"{(q + q8) / nd:.2f} ms/card "
             f"(quantise {q / nd:.2f}, q8_0 mat-vec {q8 / nd:.2f}; q8_0 includes every q8_0 mat-vec, see table)",
             (q + q8) / nd >= 1.0)]


def mode_report(out):
    for ctx in TARGET:
        p = os.path.join(out, f"27b-{ctx}", "anatomy.json")
        if not os.path.exists(p):
            continue
        A = json.load(open(p))
        d = A.get("decode") or {}
        print(f"### 27B {ctx}: {d.get('predicted_n')} tokens, {A['passes']} target passes, drafts "
              f"{d.get('draft_n_accepted')}/{d.get('draft_n')}; server {A['pass_ms_server']} ms/pass under VTune, "
              f"GPU window {A['pass_ms_window']} ms/pass (window = the decode request's cluster: "
              f"{A['window_ms']} ms vs server {A['server_decode_ms']} ms, tick rate {A['tick_hz']:.3g} Hz)\n")
        print("| card | busy % | busy ms/pass | kernels ms | copies ms | idle ms/pass | instances/pass |")
        print("|---|---|---|---|---|---|---|")
        for dv, c in A["cards"].items():
            print(f"| {dv} | {c['busy_pct']} | {c['busy_ms_per_pass']} | {c['kernel_ms_per_pass']} | "
                  f"{c['copy_ms_per_pass']} | {c['idle_ms_per_pass']} | {c['instances_per_pass']} |")
        print("\nGates (written before the run):\n")
        for txt, val, ok in gates(A):
            print(f"- {txt}: {val} -> **{'yes' if ok else 'no'}**")
        print(f"\nDecode segments (both cards idle > {A['segments']['gap_threshold_ms']} ms splits them): "
              f"{A['segments']['per_pass']} per pass, idle between them {A['segments']['between_idle_ms_per_pass']} "
              "ms/pass\n")
        print("| kind (kernels) | per pass | dur ms median | mean | gap before ms median | mean |")
        print("|---|---|---|---|---|---|")
        for x in A["segment_kinds"]:
            print(f"| {x['kernels']} | {x['per_pass']} | {x['dur_ms_median']} | {x['dur_ms_mean']} | "
                  f"{x['gap_before_ms_median']} | {x['gap_before_ms_mean']} |")
        print("\nBoth-cards-idle gaps per pass: " + "; ".join(
            f"{k} ms: {v['per_pass']} x, {v['ms_per_pass']} ms" for k, v in A["both_idle_gaps"].items()))
        print("\nIdle inside segments per card: " + "; ".join(
            f"{k} {v['in_segment_idle_ms_per_pass']} ms (next to a copy {v['next_to_copy_ms_per_pass']}, other "
            f"{v['other_ms_per_pass']})" for k, v in A["idle_in_segments"].items()))
        print(f"\nCopies: {A['copies']['per_pass']} per pass, {A['copies']['ms_per_pass']} ms (all cards). "
              f"Host waits: {A['host_waits']['calls_per_pass']} calls, {A['host_waits']['ms_per_pass']} ms per pass: "
              + "; ".join(f"{k} {v['per_pass']} x {v['ms_per_pass']} ms" for k, v in A["host_waits"]["by_call"].items()))
        print("\nTop 20 non-mat-vec kernels (both cards):\n")
        print("| kernel | class | per pass | ms/pass | us mean |")
        print("|---|---|---|---|---|")
        for r in A["top20_non_matvec"]:
            print(f"| {r['kernel']} | {r['class']} | {r['per_pass']} | {r['ms_per_pass']} | {r['us_mean']} |")
        print("\nMat-vec kernels:\n")
        print("| kernel | per pass | ms/pass | us mean | top global dims |")
        print("|---|---|---|---|---|")
        for r in [r for r in A["kernels"] if r["matvec"]][:20]:
            dims = ", ".join(f"[{d}] {n}/pass {ms:.3f} ms" for d, n, ms in r["dims"][:4])
            print(f"| {r['kernel']} | {r['per_pass']} | {r['ms_per_pass']} | {r['us_mean']} | {dims} |")
        if A.get("synced_vs_unsynced"):
            print(f"\nSynced (0533 GGML_SYCL_OP_PROFILE, {A['synced_passes_0533']} passes) vs unsynced (this run), ms "
                  "per target pass summed over cards (ALLREDUCE unsynced = exchange kernels + copies):\n")
            print("| op class | synced ms | synced calls | unsynced ms | synced / unsynced |")
            print("|---|---|---|---|---|")
            for op, v in A["synced_vs_unsynced"].items():
                print(f"| {op} | {v['synced_ms']} | {v['synced_calls']} | {v['unsynced_ms']} | {v['ratio']} |")
        print()


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    mode, out = sys.argv[1], sys.argv[2]
    if mode == "run":
        mode_run(out, (sys.argv[3] if len(sys.argv) > 3 else "4k,32k").split(","))
    elif mode == "analyze":
        pc = sys.argv[sys.argv.index("--prof") + 1] if "--prof" in sys.argv else None
        analyze(out, pc)
    elif mode == "report":
        mode_report(out)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
