#!/usr/bin/env python3
"""Council r1 item 2: 27B profile and flags sweep (measurement only, no engine code).

usage: r1prof.py OUTDIR MODE [ARGS]
  tbo                      test-backend-ops perf MUL_MAT on SYCL0, 27B weight types, n = 1..3, per env cell, 3 reps
  env CELL[,CELL...]       frozen 27B per env cell: warm-up, 3 x the 4K decode probe (pass ms each), CV
  prof MODEL CTX[,CTX...]  GGML_SYCL_OP_PROFILE=1, one server per context: snapshot after warm-up, after the prefill,
                           after the decode (prompt cached), so the TSV diffs split prefill and decode
  trace                    frozen 27B base vs B50LINK_TRACE shim: per-pass host time split (d), 4K probe x 3
  dio                      cold load mmap vs --load-mode dio (drop the page cache first), ABAB, greedy 3 x 512 each
  mtp CELL[,CELL...]       27B MTP draft sweep (cells n2, n3, n4, +p75, +p60; R1P_BASE=mb = rules measured_best image
                           and env): screen 3 x 4K probe + code prompt per cell, ABAB n2 vs the best if >= +1 %
  ab A B                   27B ABAB of two env cells at 4K (C1 style: interleaved A B A B), greedy 3 x 512 per arm
The frozen config is state/live/frozen.json (image + flags + env), launched through tools/live_run.build_run_argv
so the command is the one the live test runs. Containers r1p27-run (port 18298) and r1p27-tbo. Every wait has a
deadline. Results: OUTDIR/<mode>/results.jsonl plus per-server dirs.
"""
import json, os, re, shutil, statistics, subprocess, sys, time, urllib.error, urllib.request

WT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, WT)
sys.path.insert(0, os.path.join(WT, "tools"))
from ae.bench import synth_text, g2_prompts  # noqa: E402
from ae import c1                            # noqa: E402
import live_run                              # noqa: E402
import live_launch                           # noqa: E402

FROZEN = os.path.expanduser("~/noevia-work/autoengine/state/live/frozen.json")
MB27 = "Qwen3.8-27B-UD-Q4_K_XL-048b85"
NAME, PORT, TBO = "r1p27-run", 18298, "r1p27-tbo"
MODELS = "/srv/noevia-models"
SW = os.path.expanduser("~/noevia-work/evals/bin/swapchk.sh")
SHIM_DIR = "/srv/noevia-models/b50-link/shim"
CACHECTL = "/srv/noevia-models/cargo-targets/autoengine-live/release/cachectl"

# env cells (runtime knobs only; frozen env underneath)
CELLS = {
    "base": {},
    "urtrace": {"SYCL_UR_TRACE": "1"},
    "imm0": {"UR_L0_USE_IMMEDIATE_COMMANDLISTS": "0"},
    "imm1": {"UR_L0_USE_IMMEDIATE_COMMANDLISTS": "1"},
    "imm2": {"UR_L0_USE_IMMEDIATE_COMMANDLISTS": "2"},
    "imm0b4": {"UR_L0_USE_IMMEDIATE_COMMANDLISTS": "0", "UR_L0_BATCH_SIZE": "4"},
    "imm0b16": {"UR_L0_USE_IMMEDIATE_COMMANDLISTS": "0", "UR_L0_BATCH_SIZE": "16"},
    "imm0b64": {"UR_L0_USE_IMMEDIATE_COMMANDLISTS": "0", "UR_L0_BATCH_SIZE": "64"},
    "b0": {"UR_L0_BATCH_SIZE": "0"},
    "b4": {"UR_L0_BATCH_SIZE": "4"},
    "b16": {"UR_L0_BATCH_SIZE": "16"},
    "b64": {"UR_L0_BATCH_SIZE": "64"},
    "reuse0": {"UR_L0_REUSE_DISCARDED_EVENTS": "0"},
    "reuse1": {"UR_L0_REUSE_DISCARDED_EVENTS": "1"},
    "v2on": {"UR_LOADER_USE_LEVEL_ZERO_V2": "1"},
    "v2off": {"UR_LOADER_USE_LEVEL_ZERO_V2": "0"},
    "xmx0": {"GGML_SYCL_XMX_MAX_COLS": "0"},
    "xmx2": {"GGML_SYCL_XMX_MAX_COLS": "2"},
    "xmx4": {"GGML_SYCL_XMX_MAX_COLS": "4"},
    "xmx8": {"GGML_SYCL_XMX_MAX_COLS": "8"},
    "glu0": {"GGML_SYCL_XMX_GLU_MAX_COLS": "0"},
    "glu2": {"GGML_SYCL_XMX_GLU_MAX_COLS": "2"},
    "dmmv": {"GGML_SYCL_PRIORITIZE_DMMV": "1"},
    "ub2048": {},
}
# cells that change llama-server flags instead of env (council r2 item 12: prefill at -ub 2048 -b 2048)
FLAG_CELLS = {"ub2048": {"-ub": "2048", "-b": "2048"},
              # lead 20:45Z: MTP n=3 and p-min re-sweep on the current 27B default (measured_best, IQ4_REORDER=1)
              "n2": {}, "n3": {"--spec-draft-n-max": "3"}, "n4": {"--spec-draft-n-max": "4"}}
EXTRA_CELLS = {"p75": ["--spec-draft-p-min", "0.75"], "p60": ["--spec-draft-p-min", "0.6"]}
for _c in ("n2", "n3", "n4", "p75", "p60"):
    CELLS[_c] = {}
# lead 21:40Z: r1 #11 trimmed draft head under tensor split (branch trimts), image via R1P_IMAGE
CELLS["trim"] = {"LLAMA_MTP_DRAFT_VOCAB": "98304"}


def cell_flags(spec):
    f = {}
    for c in spec.split("+"):
        f.update(FLAG_CELLS.get(re.sub(r"\.\d+$", "", c), {}))
    return f


def cell_extra(spec):
    x = []
    for c in spec.split("+"):
        x += EXTRA_CELLS.get(re.sub(r"\.\d+$", "", c), [])
    return x


def cell_env(spec):
    env = {}
    for c in spec.split("+"):
        c = re.sub(r"\.\d+$", "", c)      # base.2 = a repeat of base
        if c not in CELLS:
            raise SystemExit(f"unknown cell {c}")
        env.update(CELLS[c])
    return env


def log(*a):
    print(time.strftime("%H:%M:%SZ", time.gmtime()), *a, flush=True)


def sh(args, timeout=120, check=False):
    r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"{args[:3]} rc={r.returncode}: {r.stderr[-400:]}")
    return r


def rm_wait(name=NAME, deadline=120):
    sh(["docker", "rm", "-f", name], 90)
    end = time.time() + deadline
    while time.time() < end:
        if not sh(["docker", "ps", "-aq", "--filter", f"name=^{name}$"], 30).stdout.strip():
            return
        time.sleep(2)
    raise RuntimeError(f"container {name} not removed")


def post(path, body, timeout):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def healthy(deadline):
    while time.time() < deadline:
        if sh(["docker", "inspect", "-f", "{{.State.Running}}", NAME], 30).stdout.strip() != "true":
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False


def meminfo():
    m = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":", 1)
        m[k] = int(v.split()[0]) * 1024
    return {"cached": m["Cached"], "avail": m["MemAvailable"]}


def stats(r):
    t = r.get("timings") or {}
    s = {k: t.get(k) for k in ("predicted_n", "predicted_ms", "predicted_per_second", "prompt_n", "prompt_ms",
                               "prompt_per_second", "draft_n", "draft_n_accepted")}
    n, acc, ms = s["predicted_n"] or 0, s["draft_n_accepted"] or 0, s["predicted_ms"] or 0
    s["passes"] = n - acc
    s["pass_ms"] = round(ms / (n - acc), 3) if n - acc > 0 else None
    return s


def frozen():
    fz = json.load(open(FROZEN))
    if os.environ.get("R1P_BASE") == "mb":
        rules = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(FROZEN))), "rules.json")))
        mb = rules["measured_best"][MB27]["config"]
        assert fz["models"]["27b"]["gguf"] == mb["gguf"]
        fz["image"] = rules["images"][mb["image"]]["ref"]
        fz["models"]["27b"]["env"] = dict(mb.get("env") or {})
    if os.environ.get("R1P_IMAGE"):
        fz["image"] = os.environ["R1P_IMAGE"]
    return fz


def argv_for(model, env=None, mounts=(), extra=(), ctx=None, flags=None):
    fz = frozen()
    a = live_run.build_run_argv(fz, model, live_run._gid(), name=NAME, port=PORT, ctx=ctx)
    for k, v in (flags or {}).items():
        a[a.index(k, a.index("--entrypoint")) + 1] = v
    a.remove("--alias")
    a.remove("ae-demo")
    ins = []
    for k, v in sorted((env or {}).items()):
        ins += ["-e", f"{k}={v}"]
    for m in mounts:
        ins += ["-v", m]
    i = a.index("--entrypoint")
    a = a[:i] + ins + a[i:] + list(extra)
    a += ["--alias", "ae-candidate"]
    return a


def start(vdir, model, env=None, mounts=(), extra=(), ctx=None, deadline=900, flags=None):
    """launch, wait healthy; returns (ok, load_s)."""
    argv = argv_for(model, env, mounts, extra, ctx, flags)
    with open(os.path.join(vdir, "launch.txt"), "w") as f:
        f.write(" ".join(argv) + "\n")
    rm_wait()
    sh([SW, "start", os.path.join(vdir, "swap"), NAME], 30)
    t0 = time.time()
    sh(argv, 300, check=True)
    ok = healthy(time.time() + deadline)
    return ok, round(time.time() - t0, 2)


def stop(vdir, res, tail=4000):
    logs = sh(["docker", "logs", "--tail", str(tail), NAME], 60)
    with open(os.path.join(vdir, "server.log"), "w") as f:
        f.write(logs.stdout + logs.stderr)
    sh(["docker", "stop", "-t", "60", NAME], 120)       # SIGTERM: atexit writers (prof TSV, trace) run
    rm_wait()
    sh([SW, "end", os.path.join(vdir, "swap")], 30)
    try:
        res["swap"] = open(os.path.join(vdir, "swap")).read().strip()
    except OSError:
        pass
    res["error_lines"] = [l for l in (logs.stdout + logs.stderr).splitlines()
                          if "ERROR" in l or "Compute error" in l or "decode() failed" in l][:12]


def warm():
    post("/completion", {"prompt": "Hello", "n_predict": 8, "temperature": 0.0, "top_k": 1, "seed": 42}, 300)


def k4():
    """the 4K decode probe; adds noise_cores (other work on P-cores 0-15 during the request, ae.c1 rule c4e22a6)"""
    cpus = c1.cpu_list(c1.NOISE_CPUS)
    b0, u0, t0 = c1.cpu_busy_jiffies(cpus), c1.container_cpu_usec(NAME), time.time()
    s = _k4()
    s["noise_cores"] = c1.noise_cores(b0, c1.cpu_busy_jiffies(cpus), u0, c1.container_cpu_usec(NAME),
                                      time.time() - t0, len(cpus))
    s["noisy"] = s["noise_cores"] is None or s["noise_cores"] > c1.NOISY_CORES
    return s


def _k4():
    r = post("/v1/chat/completions", {
        "model": "ae-candidate", "messages": [{"role": "user", "content": synth_text(3100, 9100) +
                                               "\nContinue this text in the same style."}],
        "max_tokens": 128, "ignore_eos": True, "temperature": 0.0, "top_k": 1, "seed": 42, "top_p": 1.0,
        "min_p": 0.0, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}, 1800)
    return stats(r)


def greedy(vdir, tag="greedy"):
    out = []
    for p in g2_prompts(3):
        r = post("/completion", {"prompt": p, "n_predict": 512, "ignore_eos": True, "temperature": 0.0,
                                 "top_k": 1, "seed": 42, "cache_prompt": False, "return_tokens": True}, 900)
        out.append({"text": r.get("content", ""), "tokens": r.get("tokens"),
                    "n": (r.get("timings") or {}).get("predicted_n")})
    with open(os.path.join(vdir, f"{tag}.json"), "w") as f:
        json.dump(out, f)
    return out


def smoke10():
    from ae.quality import SMOKE, check_smoke, strip_think
    ok = 0
    for i, item in enumerate(SMOKE[:10]):
        r = post("/v1/chat/completions", {"model": "ae-candidate", "messages": [{"role": "user", "content": item[0]}],
                                          "max_tokens": 128, "temperature": 0.0, "top_k": 1, "seed": 42,
                                          "chat_template_kwargs": {"enable_thinking": False}}, 600)
        ok += bool(check_smoke(i, strip_think(r["choices"][0]["message"]["content"] or "")))
    return ok


def append(path, res):
    res.setdefault("loadavg_end", os.getloadavg()[:3])     # lead 10:37Z: 1-min load > 6 = noisy, re-measure
    with open(path, "a") as f:
        f.write(json.dumps(res) + "\n")


def cv(xs):
    xs = [x for x in xs if x]
    return round(100 * statistics.pstdev(xs) / statistics.mean(xs), 2) if len(xs) > 1 else None


# ------------------------------------------------------------------ (b) test-backend-ops
TBO_RE = "type_a=(iq4_xs|iq4_nl|q4_K|q5_K|q6_K|q8_0),type_b=f32,m=4096,n=[123],k=14336,"
BPW = {"iq4_xs": 4.25, "iq4_nl": 4.5, "q4_K": 4.5, "q5_K": 5.5, "q6_K": 6.5625, "q8_0": 8.5}
TBO_CELLS = ["base", "xmx0", "xmx2", "xmx4", "xmx8", "glu0", "dmmv"]


def mode_tbo(out):
    fz = frozen()
    img = fz["image"]
    base_env = fz["models"]["27b"]["env"]
    os.makedirs(out, exist_ok=True)
    for cell in TBO_CELLS:
        env = dict(base_env, **cell_env(cell))
        for rep in range(3):
            p = os.path.join(out, f"tbo-{cell}-{rep}.log")
            rm_wait(TBO)
            a = ["docker", "run", "--rm", "--name", TBO, "--network", "none", "--device", "/dev/dri/renderD128",
                 "--device", "/dev/dri/renderD129", "--group-add", live_run._gid()]
            for k, v in sorted(env.items()):
                a += ["-e", f"{k}={v}"]
            a += ["--entrypoint", "/app/test-backend-ops", img, "perf", "-o", "MUL_MAT", "-b", "SYCL0", "-p", TBO_RE]
            try:
                r = sh(a, 900)
                txt = re.sub(r"\x1b\[[0-9;]*m", "", r.stdout + r.stderr)
            except subprocess.TimeoutExpired:
                txt, r = "TIMEOUT", None
            open(p, "w").write(txt)
            rows = []
            for line in txt.splitlines():
                m = re.search(r"MUL_MAT\(type_a=(\w+),type_b=f32,m=(\d+),n=(\d+),k=(\d+).*?(\d+) runs -\s+([\d.]+) us/run", line)
                if m:
                    t, mm, n, k, us = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), float(m.group(6))
                    wbytes = mm * k * BPW[t] / 8          # weight bytes dominate at n <= 3; perf prints FLOPS only
                    rows.append({"type": t, "n": n, "us": us, "gbs": round(wbytes / us / 1e3, 1)})
            append(os.path.join(out, "results.jsonl"), {"cell": cell, "rep": rep, "rc": r.returncode if r else None,
                                                        "rows": rows})
            log("tbo", cell, rep, len(rows), "rows")
    rm_wait(TBO)


# ------------------------------------------------------------------ (c) env matrix
def mode_env(out, cells):
    os.makedirs(out, exist_ok=True)
    fz_env = frozen()["models"]["27b"]["env"]
    for cell in cells:
        vdir = os.path.join(out, cell)
        os.makedirs(vdir, exist_ok=True)
        env = cell_env(cell)
        res = {"cell": cell, "env": env, "load_start": os.getloadavg()[:3]}
        try:
            ok, res["load_s"] = start(vdir, "27b", dict(fz_env, **env), flags=cell_flags(cell))
            if not ok:
                res["error"] = "not healthy"
            else:
                warm()
                if cell.startswith("urtrace"):
                    lg = sh(["docker", "logs", NAME], 120)
                    lines = [l for l in (lg.stdout + lg.stderr).splitlines() if "UR" in l or "dapter" in l][:80]
                    res["ur_lines"] = lines
                else:
                    res["k4"] = [k4() for _ in range(3)]
                    pm = [s["pass_ms"] for s in res["k4"]]
                    res["pass_ms"] = pm
                    res["pass_ms_mean"] = round(statistics.mean([x for x in pm if x]), 3)
                    res["cv_pct"] = cv(pm)
                    res["tps"] = [round(s["predicted_per_second"], 2) for s in res["k4"]]
                    res["prefill_tps"] = [round(s["prompt_per_second"] or 0, 1) for s in res["k4"]]
                    log("env", cell, "pass_ms", pm, "cv", res["cv_pct"], "t/s", res["tps"])
        except Exception as e:
            res["error"] = repr(e)[:400]
            log("ERROR env", cell, res["error"])
        finally:
            res["load_end"] = os.getloadavg()[:3]
            stop(vdir, res)
            append(os.path.join(out, "results.jsonl"), res)


# ------------------------------------------------------------------ (a) per-op profile
def read_tsv(path):
    d = {}
    try:
        for line in open(path).read().splitlines()[1:]:
            f = line.split("\t")
            if len(f) >= 6:
                d[f[0]] = (int(f[1]), float(f[4]))
    except OSError:
        pass
    return d


def snap(vdir, label, after, deadline=90):
    """wait until the profile TSV is rewritten after `after` (writer period 20 s), copy it as <label>.tsv"""
    end = time.time() + deadline
    while time.time() < end:
        fs = [f for f in os.listdir(vdir) if f.startswith("prof-") and f.endswith(".tsv")]
        if fs:
            p = os.path.join(vdir, fs[0])
            if os.path.getmtime(p) > after + 0.5:
                time.sleep(1)
                shutil.copy(p, os.path.join(vdir, f"{label}.tsv"))
                return True
        time.sleep(2)
    log("WARN no TSV rewrite for", label)
    return False


def fit_prompt(target_tokens, seed):
    words = int(target_tokens / 1.17)
    for _ in range(4):
        text = synth_text(words, seed)
        n = len(post("/tokenize", {"content": text}, 300)["tokens"])
        if abs(n - target_tokens) / target_tokens < 0.02:
            return text, n
        words = int(words * target_tokens / n)
    return text, n


def mode_prof(out, model, ctxs):
    os.makedirs(out, exist_ok=True)
    fm = frozen()["models"][model]
    fctx = live_run.ctx_of(fm["flags"])
    for c in ctxs:
        vdir = os.path.join(out, f"{model}-{c}")
        os.makedirs(vdir, exist_ok=True)
        os.chmod(vdir, 0o777)
        target = {"4k": 3600, "32k": 32000, "64k": 62000, "128k": 128000}[c]
        res = {"model": model, "ctx": c, "target_tokens": target}
        env = dict(fm.get("env") or {}, GGML_SYCL_OP_PROFILE="1", B50LINK_OUT="/b50out")
        try:
            if model == "flashnext":
                pre, resid = (live_run.prewarm_for(x, fm) for x in live_launch.warmup_cmds())
                r = sh(pre, 1800)
                res["prewarm"] = (r.returncode, r.stdout[-300:])
            ok, res["load_s"] = start(vdir, model, env, mounts=[f"{vdir}:/b50out"], ctx=fctx)
            if not ok:
                res["error"] = "not healthy"
                continue
            warm()
            text, n = fit_prompt(target, 9100)
            res["prompt_tokens"] = n
            # a short decode first so the warm-up op set (first-pass allocations, JIT) is out of the snapshot
            post("/completion", {"prompt": g2_prompts(1)[0], "n_predict": 16, "temperature": 0.0, "top_k": 1,
                                 "seed": 42, "cache_prompt": False}, 900)
            t = time.time()
            snap(vdir, "s0", t)
            r = post("/completion", {"prompt": text, "n_predict": 1, "temperature": 0.0, "top_k": 1, "seed": 42,
                                     "cache_prompt": True}, 3600)
            res["prefill"] = stats(r)
            log("prof", model, c, "prefill", res["prefill"])
            snap(vdir, "s1", time.time())
            r = post("/completion", {"prompt": text, "n_predict": 64, "ignore_eos": True, "temperature": 0.0,
                                     "top_k": 1, "seed": 42, "cache_prompt": True}, 3600)
            res["decode"] = stats(r)
            log("prof", model, c, "decode", res["decode"])
            snap(vdir, "s2", time.time())
        except Exception as e:
            res["error"] = repr(e)[:400]
            log("ERROR prof", model, c, res["error"])
        finally:
            stop(vdir, res)
            append(os.path.join(out, "results.jsonl"), res)


# ------------------------------------------------------------------ (d) host gap via the trace shim
def mark(vdir, label):
    ack = os.path.join(vdir, "mark.ack")
    if os.path.exists(ack):
        os.remove(ack)
    with open(os.path.join(vdir, "mark"), "w") as f:
        f.write(label)
    end = time.time() + 10
    while time.time() < end and not os.path.exists(ack):
        time.sleep(0.05)


def mode_trace(out):
    os.makedirs(out, exist_ok=True)
    fz_env = frozen()["models"]["27b"]["env"]
    for variant in ("base", "trace"):
        vdir = os.path.join(out, variant)
        os.makedirs(vdir, exist_ok=True)
        os.chmod(vdir, 0o777)
        env, mounts = dict(fz_env), []
        if variant == "trace":
            env.update({"LD_PRELOAD": "/b50link/libb50link.so", "B50LINK_TRACE": "1", "B50LINK_OUT": "/b50out"})
            mounts = [f"{SHIM_DIR}:/b50link:ro", f"{vdir}:/b50out"]
        res = {"variant": variant}
        try:
            ok, res["load_s"] = start(vdir, "27b", env, mounts)
            if not ok:
                res["error"] = "not healthy"
                continue
            warm()
            res["k4"] = []
            for k in range(3):
                if variant == "trace":
                    mark(vdir, f"k4_{k}:start")
                s = k4()
                if variant == "trace":
                    mark(vdir, f"k4_{k}:end:tokens={s['predicted_n']},draft_n={s['draft_n']},draft_acc={s['draft_n_accepted']}")
                res["k4"].append(s)
                log("trace", variant, k, s)
        except Exception as e:
            res["error"] = repr(e)[:400]
            log("ERROR trace", variant, res["error"])
        finally:
            stop(vdir, res)
            append(os.path.join(out, "results.jsonl"), res)


# ------------------------------------------------------------------ (e) dio
def drop_27b():
    g = os.path.join(MODELS, frozen()["models"]["27b"]["gguf"])
    sh([CACHECTL, "drop", "--gguf", g, "--n-cpu-moe", "0"], 300)
    r = sh([CACHECTL, "residency", "--gguf", g, "--n-cpu-moe", "0"], 300)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])["total"]["resident"]
    except Exception:
        return None


def mode_dio(out):
    os.makedirs(out, exist_ok=True)
    fz_env = frozen()["models"]["27b"]["env"]
    g = os.path.join(MODELS, frozen()["models"]["27b"]["gguf"])
    for arm in ("mmap", "dio", "mmap.2", "dio.2"):
        vdir = os.path.join(out, arm)
        os.makedirs(vdir, exist_ok=True)
        extra = ["--load-mode", "dio"] if arm.startswith("dio") else []
        res = {"arm": arm}
        try:
            rm_wait()
            res["resident_after_drop"] = drop_27b()
            res["mem_before"] = meminfo()
            ok, res["load_s"] = start(vdir, "27b", fz_env, extra=extra)
            res["mem_after_load"] = meminfo()
            r = sh([CACHECTL, "residency", "--gguf", g, "--n-cpu-moe", "0"], 300)
            res["residency_after_load"] = r.stdout.strip()[-400:]
            res["cached_growth_gb"] = round((res["mem_after_load"]["cached"] - res["mem_before"]["cached"]) / 2**30, 2)
            if not ok:
                res["error"] = "not healthy"
                continue
            lg = sh(["docker", "logs", NAME], 120)
            res["load_lines"] = [l for l in (lg.stdout + lg.stderr).splitlines()
                                 if "load time" in l or "direct" in l.lower() or "mmap" in l.lower()][:20]
            warm()
            gr = greedy(vdir)
            res["greedy_n"] = [x["n"] for x in gr]
            res["k4"] = k4()
            log("dio", arm, "load_s", res["load_s"], "cached +GB", res["cached_growth_gb"], "k4", res["k4"]["pass_ms"])
        except Exception as e:
            res["error"] = repr(e)[:400]
            log("ERROR dio", arm, res["error"])
        finally:
            stop(vdir, res)
            append(os.path.join(out, "results.jsonl"), res)


# ------------------------------------------------------------------ MTP n / p-min re-sweep (lead 20:45Z)
CODE_PROMPT = "Write a Python function that merges two sorted lists, with a docstring and tests."


def _kcode():
    r = post("/v1/chat/completions", {
        "model": "ae-candidate", "messages": [{"role": "user", "content": CODE_PROMPT}], "max_tokens": 256,
        "ignore_eos": True, "temperature": 0.0, "top_k": 1, "seed": 42, "top_p": 1.0, "min_p": 0.0,
        "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}, 900)
    return stats(r)


def mtp_arm(out, tag, cell, quality=False):
    fz_env = frozen()["models"]["27b"]["env"]
    vdir = os.path.join(out, tag)
    os.makedirs(vdir, exist_ok=True)
    res = {"arm": tag, "cell": cell, "flags": cell_flags(cell), "extra": cell_extra(cell), "image": frozen()["image"]}
    try:
        ok, res["load_s"] = start(vdir, "27b", dict(fz_env, **cell_env(cell)), extra=cell_extra(cell),
                                  flags=cell_flags(cell))
        if not ok:
            res["error"] = "not healthy"
            return res
        warm()
        res["k4"] = [k4() for _ in range(3)]
        res["tps"] = [round(x["predicted_per_second"], 2) for x in res["k4"]]
        res["noisy"] = [x.get("noisy") for x in res["k4"]]
        clean = [x["predicted_per_second"] for x in res["k4"] if not x.get("noisy")]
        res["tps_mean"] = round(statistics.mean(clean), 3) if clean else None
        res["acc_prose"] = [round(x["draft_n_accepted"] / x["draft_n"], 3) if x.get("draft_n") else None
                            for x in res["k4"]]
        c = _kcode()
        res["code"] = c
        res["acc_code"] = round(c["draft_n_accepted"] / c["draft_n"], 3) if c.get("draft_n") else None
        if quality:
            res["greedy_n"] = [x["n"] for x in greedy(vdir)]
            res["smoke10"] = smoke10()
        log("mtp", tag, "t/s", res["tps"], "noisy", res["noisy"], "acc", res["acc_prose"], res["acc_code"],
            "smoke", res.get("smoke10"))
    except Exception as e:
        res["error"] = repr(e)[:400]
        log("ERROR mtp", tag, res["error"])
    finally:
        stop(vdir, res)
        append(os.path.join(out, "results.jsonl"), res)
    return res


def mode_mtp(out, cells):
    """screen every cell once (3 x 4K probe + a code prompt), then ABAB n2 vs the best cell if it is >= +1 % in the
    screen (ship gate: >= +2 % @4K in both pairs, then G2 + smoke)"""
    os.makedirs(out, exist_ok=True)
    scr = {c: mtp_arm(out, f"screen-{c}", c) for c in cells}
    base = (scr.get("n2") or {}).get("tps_mean")
    cand = [(r["tps_mean"] / base - 1, c) for c, r in scr.items() if c != "n2" and r.get("tps_mean") and base]
    log("mtp screen", {c: r.get("tps_mean") for c, r in scr.items()}, "gains", cand)
    if not cand or max(cand)[0] < 0.01:
        log("mtp: no cell >= +1 % over n2 in the screen, ABAB skipped")
        return
    best = max(cand)[1]
    for i, c in enumerate(["n2", best, "n2", best]):
        mtp_arm(out, f"ab{i}-{c}", c, quality=i < 2)


def mode_trim(out):
    """ABAB n2 vs n2+trim on one image (R1P_IMAGE): load log line, greedy 3 x 512 identity, acceptance, smoke"""
    os.makedirs(out, exist_ok=True)
    arms = []
    for i, c in enumerate(["n2", "trim", "n2", "trim"]):
        r = mtp_arm(out, f"ab{i}-{c}", c, quality=i < 2)
        try:
            lg = open(os.path.join(out, f"ab{i}-{c}", "server.log")).read()
            r["trim_lines"] = [l for l in lg.splitlines() if "trimmed to" in l or "requantized" in l][:4]
        except OSError:
            r["trim_lines"] = None
        arms.append(r)
        log("trim", i, c, "trim lines", r["trim_lines"])
    try:
        a, b = (json.load(open(os.path.join(out, f"ab{i}-{c}", "greedy.json"))) for i, c in ((0, "n2"), (1, "trim")))
        first_diff = []
        for x, y in zip(a, b):
            tx, ty = x.get("tokens") or [], y.get("tokens") or []
            d = next((k for k, (u, v) in enumerate(zip(tx, ty)) if u != v), None)
            first_diff.append(d if d is not None else (None if len(tx) == len(ty) else min(len(tx), len(ty))))
        summ = {"greedy_first_diff": first_diff, "greedy_identical": all(d is None for d in first_diff)}
    except Exception as e:
        summ = {"greedy_error": repr(e)[:200]}
    summ["arms"] = [{k: r.get(k) for k in ("arm", "tps_mean", "acc_prose", "acc_code", "smoke10", "trim_lines",
                                           "error")} for r in arms]
    append(os.path.join(out, "summary.jsonl"), summ)
    log("trim summary", summ)


# ------------------------------------------------------------------ env winner ABAB
def mode_ab(out, a, b):
    os.makedirs(out, exist_ok=True)
    fz_env = frozen()["models"]["27b"]["env"]
    for i, cell in enumerate([a, b, a, b]):
        tag = f"{i}-{cell}"
        vdir = os.path.join(out, tag)
        os.makedirs(vdir, exist_ok=True)
        res = {"arm": tag, "cell": cell, "env": cell_env(cell), "flags": cell_flags(cell)}
        try:
            ok, res["load_s"] = start(vdir, "27b", dict(fz_env, **cell_env(cell)), flags=cell_flags(cell))
            if not ok:
                res["error"] = "not healthy"
                continue
            warm()
            res["k4"] = [k4() for _ in range(3)]
            res["pass_ms"] = [s["pass_ms"] for s in res["k4"]]
            res["tps"] = [round(s["predicted_per_second"], 2) for s in res["k4"]]
            if i < 2:
                gr = greedy(vdir)
                res["greedy_n"] = [x["n"] for x in gr]
                res["smoke10"] = smoke10()
            log("ab", tag, res["pass_ms"], res["tps"], res.get("smoke10"))
        except Exception as e:
            res["error"] = repr(e)[:400]
            log("ERROR ab", tag, res["error"])
        finally:
            stop(vdir, res)
            append(os.path.join(out, "results.jsonl"), res)


def main():
    out, mode = sys.argv[1], sys.argv[2]
    out = os.path.join(out, mode)
    os.makedirs(out, exist_ok=True)
    log("start", mode, sys.argv[3:], "loadavg", os.getloadavg())
    if mode == "tbo":
        mode_tbo(out)
    elif mode == "env":
        mode_env(out, sys.argv[3].split(","))
    elif mode == "prof":
        mode_prof(os.path.join(out), sys.argv[3], sys.argv[4].split(","))
    elif mode == "trace":
        mode_trace(out)
    elif mode == "dio":
        mode_dio(out)
    elif mode == "mtp":
        mode_mtp(os.path.join(out, "mtp"), sys.argv[3].split(","))
    elif mode == "trim":
        mode_trim(os.path.join(out, "trim"))
    elif mode == "ab":
        mode_ab(os.path.join(out, f"{sys.argv[3]}-vs-{sys.argv[4]}"), sys.argv[3], sys.argv[4])
    else:
        raise SystemExit(__doc__)
    log("done", mode)


if __name__ == "__main__":
    main()
