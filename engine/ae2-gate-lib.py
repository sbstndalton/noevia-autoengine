#!/usr/bin/env python3
"""AE-2 gate helpers for engine/autoengine-gate-and-promote.sh (stdlib only).

Subcommands (all read LLAMA_PIN.json; none of them names a model, presets come from the pin and INI annotations):
  blackout          exit 3 inside the pin's staging.blackoutUtc window (AE_NOW_UTC=HH:MM overrides the clock)
  plan              print what --staging/--promote would use (ports, project, file hashes, unresolved residents)
  unresolved        exit 1 if a served lane has a resident slot without a residentPreset
  facade-ready      exit 1 unless pin facade.ready is true
  receipt-verify F  exit 1 unless receipt F passed every required gate for exactly the current pin/compose/INI hashes
  staging-run       live-VRAM preflight, staging compose up on the staging ports, gates A-D, teardown, receipt
  staging-down      docker compose down for the staging project (never -v)
  promote           back up, install lane files, stop the single container, start the lanes, health-wait (auto-rollback)
  rollback          stop the lanes, restore compose.b50.yaml + models.ini from the newest backup, start the single container
Docker is called only by staging-run, staging-down, promote and rollback, through $AE_DOCKER (default: docker).
"""
import argparse, concurrent.futures as cf, datetime as dt, hashlib, json, os, re, shutil, subprocess, sys, time
import urllib.error, urllib.request
from urllib.parse import urlparse

LOG_ERR = re.compile(r"SYCL error|ZE_RESULT_ERROR|UR_RESULT_ERROR|GGML_ASSERT|cmdlist_hw\.inl|Segmentation fault|core dumped", re.I)
GATE_A_PROMPTS = [
    "List the first ten prime numbers, separated by commas.",
    "Write one sentence that explains what a hash function does.",
    "Translate to French: The meeting starts at nine tomorrow.",
]
FILLER = "The quick brown fox jumps over the lazy dog while the river keeps flowing past the old mill. "


def log(msg):
    print(f"{dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} {msg}", flush=True)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Ctx:
    def __init__(self, pin_path, root):
        self.pin_path, self.root = pin_path, root
        with open(pin_path) as f:
            self.pin = json.load(f)
        self.lanes = {l["lane"]: l for l in self.pin.get("lanes", []) if isinstance(l, dict) and "lane" in l}
        self.docker = os.environ.get("AE_DOCKER", "docker")
        self.compose_tpl = os.path.join(root, self.pin["compose"]["template"])

    # ---------------------------------------------------------------- data
    def served(self):
        return [ln for ln, l in self.lanes.items() if l.get("service")]

    def shas(self):
        out = {"pin": sha256_file(self.pin_path), "compose": sha256_file(self.compose_tpl), "ini": {}}
        for ln in self.served():
            out["ini"][ln] = sha256_file(os.path.join(self.root, self.lanes[ln]["modelsIniTemplate"]))
        tmpl = self.pin.get("topology", {}).get("modelsIniTemplate")
        if tmpl:
            out["modelsIniTemplate"] = sha256_file(os.path.join(self.root, tmpl))
        return out

    def unresolved(self):
        return [ln for ln in self.served() if self.lanes[ln].get("residentSlot") and not self.lanes[ln].get("residentPreset")]

    def ini_sections(self, ln):
        """[(name, annotations, keys)] of a lane INI (annotations and keys as dicts)."""
        secs, cur = [], None
        with open(os.path.join(self.root, self.lanes[ln]["modelsIniTemplate"])) as f:
            for raw in f:
                line = raw.strip()
                m = re.match(r"^\[([^\]]+)\]$", line)
                if m:
                    cur = (m.group(1), {}, {})
                    secs.append(cur)
                    continue
                if cur is None or not line:
                    continue
                m = re.match(r"^#\s*ae\.([a-z0-9-]+)\s*=\s*(.*?)\s*$", line)
                if m:
                    cur[1][m.group(1)] = m.group(2)
                elif not line.startswith(("#", ";")) and "=" in line:
                    k, v = line.split("=", 1)
                    cur[2][k.strip()] = v.strip()
        return secs

    def box_preset(self):
        presets = [s for s in self.ini_sections("box") if s[0] != "*"]
        tagged = [s for s in presets if s[1].get("slot")]
        return (tagged or presets or [(None,)])[0][0]

    def staging_url(self, ln):
        return self.pin["staging"]["lanes"][ln]

    def staging_env(self, config_dir):
        env = dict(os.environ)
        for ln, var in self.pin["compose"]["portEnv"].items():
            env[var] = str(urlparse(self.staging_url(ln)).port)
        env[self.pin["compose"]["configDirEnv"]] = config_dir
        return env

    # ---------------------------------------------------------------- docker
    def dk(self, *args, env=None, check=True, timeout=900):
        cmd = [self.docker, *args]
        log("+ " + " ".join(cmd))
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
        if check and r.returncode != 0:
            raise RuntimeError(f"{' '.join(cmd)} -> rc {r.returncode}: {r.stderr.strip()[:400]}")
        return r

    def fdinfo_vram(self, container):
        """{pci: MiB} resident VRAM of every DRM client inside a container (read-only cat of /proc fdinfo)."""
        r = self.dk("exec", container, "sh", "-c",
                    "for f in /proc/[0-9]*/fdinfo/*; do cat \"$f\" 2>/dev/null; echo; done", check=False, timeout=60)
        return parse_fdinfo(r.stdout)


def parse_fdinfo(text):
    seen, out = set(), {}
    for block in re.split(r"\n\s*\n", text):
        kv = dict(re.findall(r"^([a-z0-9-]+):\s*(.+?)\s*$", block, re.M))
        pdev, cid = kv.get("drm-pdev"), kv.get("drm-client-id")
        mem = kv.get("drm-resident-vram0")
        if not pdev or mem is None or (pdev, cid) in seen:
            continue
        seen.add((pdev, cid))
        m = re.match(r"^(\d+)\s*(KiB|MiB|GiB|B)?$", mem)
        if not m:
            continue
        n = int(m.group(1)) / {"B": 1 << 20, "KiB": 1 << 10, "MiB": 1, "GiB": 1 / 1024, None: 1 << 20}[m.group(2)]
        out[pdev] = out.get(pdev, 0) + n
    return {k: int(round(v)) for k, v in out.items()}


# -------------------------------------------------------------------- http

def http(method, url, body=None, timeout=600):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return json.loads(raw) if raw.strip() else {}


def loaded(url):
    d = http("GET", url.rstrip("/") + "/models", timeout=30)
    items = d.get("data", d.get("models", [])) if isinstance(d, dict) else d
    out = []
    for it in items or []:
        st = it.get("status")
        st = st.get("value") if isinstance(st, dict) else st
        if st in ("loaded", "loading"):
            out.append(it.get("id") or it.get("name") or it.get("model"))
    return out


def wait_health(url, timeout):
    end = time.time() + timeout
    while time.time() < end:
        try:
            http("GET", url.rstrip("/") + "/health", timeout=5)
            return True
        except (urllib.error.URLError, OSError, ValueError):
            time.sleep(2)
    return False


def chat(url, preset, prompt, max_tokens=64):
    d = http("POST", url.rstrip("/") + "/v1/chat/completions", {
        "model": preset, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "top_k": 1,
        "seed": 42, "max_tokens": max_tokens, "cache_prompt": False, "stream": False})
    msg = (d.get("choices") or [{}])[0].get("message") or {}
    return (msg.get("reasoning_content") or "") + "␞" + (msg.get("content") or "")


def embed(url, preset, text):
    d = http("POST", url.rstrip("/") + "/v1/embeddings", {"model": preset, "input": text})
    return (d.get("data") or [{}])[0].get("embedding") or []


def api(c, url, which, preset):
    return http("POST", url.rstrip("/") + c.pin["api"][which], {"model": preset})


def wait_loaded(url, preset, want, timeout=600):
    end = time.time() + timeout
    while time.time() < end:
        try:
            if (preset in loaded(url)) == want:
                return True
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(1)
    return False


# -------------------------------------------------------------------- gates

def gate_a(c):
    """Temp-0 greedy parity per lane versus the single-container staging baseline on the same preset."""
    base = os.environ.get("AE_BASELINE_URL", c.pin["staging"]["baselineUrl"])
    res = {"baseline": base, "lanes": {}}
    if not wait_health(base, 10):
        return {"status": "fail", "reason": f"baseline {base} not reachable (start the :18088 single-container staging first)", **res}
    ok = True
    for ln in c.served():
        l = c.lanes[ln]
        preset = l.get("residentPreset")
        if not preset:
            continue
        url = c.staging_url(ln)
        mism = []
        try:
            if ln == "cpu":
                a, b = embed(url, preset, GATE_A_PROMPTS[1]), embed(base, preset, GATE_A_PROMPTS[1])
                dot = sum(x * y for x, y in zip(a, b))
                na, nb = sum(x * x for x in a) ** 0.5, sum(x * x for x in b) ** 0.5
                cos = dot / (na * nb) if na and nb else 0.0
                if len(a) != len(b) or cos < 0.9999:
                    mism.append(f"embedding cosine {cos:.6f}")
            else:
                for p in GATE_A_PROMPTS:
                    if chat(url, preset, p) != chat(base, preset, p):
                        mism.append(p[:40])
        except (urllib.error.URLError, OSError, ValueError) as e:
            mism.append(f"error {e}")
        res["lanes"][ln] = {"preset": preset, "mismatches": mism}
        ok = ok and not mism
    return {"status": "pass" if ok else "fail", **res}


def gate_b(c, containers):
    """Both single-card lanes loaded at once under a full-context prompt; fdinfo peak per card < cap."""
    cap = c.pin["vramCapMiB"]
    jobs, peaks = {}, {}
    for ln in ("gpu0", "gpu1"):
        l = c.lanes[ln]
        ctx = next((int(s[2].get("ctx-size", "4096")) for s in c.ini_sections(ln) if s[0] == l["residentPreset"]), 4096)
        words = max(256, int(ctx * 0.7))
        jobs[ln] = (c.staging_url(ln), l["residentPreset"], (FILLER * (words // 18 + 1))[: words * 5] + "\nSummarise in one word.")
    with cf.ThreadPoolExecutor(4) as ex:
        futs = {ln: ex.submit(chat, u, p, t, 8) for ln, (u, p, t) in jobs.items()}
        while not all(f.done() for f in futs.values()):
            for ln in ("gpu0", "gpu1"):
                for pci, mib in c.fdinfo_vram(containers[ln]).items():
                    peaks[pci] = max(peaks.get(pci, 0), mib)
            time.sleep(1)
        errs = {ln: str(f.exception()) for ln, f in futs.items() if f.exception()}
    want = {c.lanes[ln]["pci"] for ln in ("gpu0", "gpu1")}
    ok = not errs and want <= set(peaks) and all(0 < peaks[p] < cap for p in want)
    return {"status": "pass" if ok else "fail", "peakMiB": peaks, "capMiB": cap, "errors": errs}


def gate_c_d(c, project_env):
    """C: 12 interleaved concurrent decode rounds on gpu0 + gpu1, 2 box-lease cycles, clean logs.
    D (lane level): box invariant never violated, residents restored within the deadline; routing via AE_ROUTING_GATE_CMD."""
    events, errs = [], []
    g0, g1, bx = (c.staging_url(x) for x in ("gpu0", "gpu1", "box"))
    p0, p1 = c.lanes["gpu0"]["residentPreset"], c.lanes["gpu1"]["residentPreset"]
    pbox = c.box_preset()
    for i in range(12):
        with cf.ThreadPoolExecutor(2) as ex:
            fs = [ex.submit(chat, g0, p0, f"Round {i}: count from 1 to 20.", 128),
                  ex.submit(chat, g1, p1, f"Round {i}: name five colours.", 128)]
            for f in fs:
                if f.exception() or not f.result().split("␞")[-1].strip():
                    errs.append(f"round {i}: {f.exception() or 'empty reply'}")
    restore_s = []
    for cyc in range(2):
        try:
            api(c, g0, "unload", p0)
            api(c, g1, "unload", p1)
            drained = wait_loaded(g0, p0, False, 120) and wait_loaded(g1, p1, False, 120)
            events.append({"cycle": cyc, "event": "drained", "ok": drained})
            if not drained:
                errs.append(f"box cycle {cyc}: gpu lanes did not drain")
                continue
            api(c, bx, "load", pbox)
            wait_loaded(bx, pbox, True, 900)
            busy = loaded(g0) + loaded(g1)
            events.append({"cycle": cyc, "event": "box_loaded", "gpuLanesLoaded": busy})
            if busy:
                errs.append(f"box cycle {cyc}: invariant violated, gpu lanes loaded {busy}")
            if not chat(bx, pbox, "Say OK.", 16).split("␞")[-1].strip():
                errs.append(f"box cycle {cyc}: empty box reply")
            api(c, bx, "unload", pbox)
            wait_loaded(bx, pbox, False, 120)
            t0 = time.time()
            api(c, g0, "load", p0)
            api(c, g1, "load", p1)
            back = wait_loaded(g0, p0, True, 600) and wait_loaded(g1, p1, True, 600)
            restore_s.append(round(time.time() - t0, 1))
            events.append({"cycle": cyc, "event": "restored", "ok": back, "seconds": restore_s[-1]})
        except (urllib.error.URLError, OSError, ValueError) as e:
            errs.append(f"box cycle {cyc}: {e}")
    logs = c.dk("compose", "-p", c.pin["staging"]["project"], "-f", c.compose_tpl, "logs", "--no-color",
                env=project_env, check=False, timeout=300).stdout
    bad = [ln for ln in logs.splitlines() if LOG_ERR.search(ln)][:20]
    gate_c = {"status": "pass" if not errs and not bad else "fail", "rounds": 12, "boxCycles": 2, "errors": errs, "logErrors": bad}
    rs = c.pin["restore"]
    budget = rs["restoreDeadlineSec"] - rs["residentPairAfterIdleSec"]
    inv_ok = all(not e.get("gpuLanesLoaded") for e in events if e["event"] == "box_loaded") and \
        any(e["event"] == "box_loaded" for e in events)
    restore_ok = len(restore_s) == 2 and max(restore_s) <= budget
    routing = {"status": "fail", "reason": "AE_ROUTING_GATE_CMD not set (slot agreement >= 95 % and <= 1 eviction / 50 prompts "
                                         "need the PR2 slot router)"}
    cmd = os.environ.get("AE_ROUTING_GATE_CMD")
    if cmd:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=3600)
        routing = {"status": "pass" if r.returncode == 0 else "fail", "cmd": cmd, "tail": r.stdout[-2000:]}
    gate_d = {"status": "pass" if inv_ok and restore_ok and routing["status"] == "pass" else "fail",
              "boxInvariant": inv_ok, "restoreSeconds": restore_s, "restoreBudgetSec": budget, "routing": routing, "events": events}
    return gate_c, gate_d


# -------------------------------------------------------------------- modes

def staging_run(c, gate_dir):
    st = c.pin["staging"]
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    os.makedirs(gate_dir, exist_ok=True)
    c.dk("image", "inspect", c.pin["engineTag"], "--format", "{{.Id}}")
    live = c.pin["rollback"]["container"]
    vram = c.fdinfo_vram(live)
    busy = {k: v for k, v in vram.items() if v > st["liveVramMaxMiB"]}
    if busy:
        log(f"REFUSE: live {live} holds {busy} MiB of VRAM (> {st['liveVramMaxMiB']}); staging lanes share the cards. "
            "Wait until the live engine sleeps, then rerun.")
        return 4
    cfg = os.path.join(gate_dir, f"staging-config-{stamp}")
    os.makedirs(cfg)
    live_cfg = c.pin["compose"]["configDir"]
    for ln in c.served():
        src = os.path.join(c.root, c.lanes[ln]["modelsIniTemplate"])
        shutil.copy2(src, cfg)
        for _, _, keys in c.ini_sections(ln):
            for v in keys.values():
                if v.startswith("/config/") and not os.path.exists(os.path.join(cfg, v[len("/config/"):])):
                    shutil.copy2(os.path.join(live_cfg, v[len("/config/"):]), cfg)  # read-only copy of a live side file
    env = c.staging_env(cfg)
    proj = st["project"]
    gates, containers = {}, {}
    try:
        c.dk("compose", "-p", proj, "-f", c.compose_tpl, "up", "-d", env=env)
        for ln in c.served():
            svc = c.lanes[ln]["service"]
            containers[ln] = c.dk("compose", "-p", proj, "-f", c.compose_tpl, "ps", "-q", svc, env=env).stdout.strip()
            if not wait_health(c.staging_url(ln), 300):
                raise RuntimeError(f"staging lane {ln} not healthy within 300 s")
        gates["A"] = gate_a(c)
        gates["B"] = gate_b(c, containers)
        gates["C"], gates["D"] = gate_c_d(c, env)
    except (RuntimeError, urllib.error.URLError, OSError, subprocess.TimeoutExpired) as e:
        gates.setdefault("error", str(e))
    finally:
        if os.environ.get("AE_KEEP_STAGING") != "1":
            c.dk("compose", "-p", proj, "-f", c.compose_tpl, "down", env=env, check=False)
    req = c.pin["gates"]["required"]
    passed = all((gates.get(g) or {}).get("status") == "pass" for g in req)
    receipt = {"schema": c.pin["gates"]["receiptSchema"], "createdAt": stamp, "engineTag": c.pin["engineTag"],
               "shas": c.shas(), "stagingProject": proj, "gates": gates, "pass": passed}
    path = os.path.join(gate_dir, f"receipt-{stamp}.json")
    with open(path, "w") as f:
        json.dump(receipt, f, indent=2)
    log(f"receipt {path}: {'PASS' if passed else 'FAIL'} " + json.dumps({g: (gates.get(g) or {}).get('status') for g in req}))
    return 0 if passed else 1


def receipt_verify(c, path):
    try:
        with open(path) as f:
            r = json.load(f)
    except (OSError, ValueError) as e:
        log(f"REFUSE: receipt {path} unreadable: {e}")
        return 1
    why = []
    if r.get("schema") != c.pin["gates"]["receiptSchema"]:
        why.append("schema")
    if r.get("pass") is not True:
        why.append("pass is not true")
    for g in c.pin["gates"]["required"]:
        if ((r.get("gates") or {}).get(g) or {}).get("status") != "pass":
            why.append(f"gate {g} not pass")
    if r.get("engineTag") != c.pin["engineTag"]:
        why.append("engineTag differs")
    if r.get("shas") != c.shas():
        why.append("pin/compose/INI sha256 differ from the gated files")
    if why:
        log("REFUSE: receipt " + path + ": " + "; ".join(why))
        return 1
    log(f"receipt {path} matches the current pin, compose and lane INIs; gates {c.pin['gates']['required']} passed")
    return 0


def _install(src, dst):
    if os.path.exists(dst):
        if sha256_file(dst) == sha256_file(src):
            return
        raise RuntimeError(f"{dst} exists with different content; refusing to overwrite (remove it deliberately first)")
    tmp = dst + ".ae2-tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def promote(c):
    rb, comp = c.pin["rollback"], c.pin["compose"]
    if c.unresolved():
        log(f"REFUSE: unresolved resident preset on {c.unresolved()}")
        return 1
    for p, want in ((rb["compose"], rb["composeSha256"]), (rb["modelsIni"], rb["modelsIniSha256"])):
        if sha256_file(p) != want:
            log(f"REFUSE: {p} drifted from the pin ({want[:12]}); re-pin before promoting")
            return 1
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    bdir = os.path.join(rb["backupRoot"], stamp)
    os.makedirs(bdir)
    shutil.copy2(rb["compose"], bdir)
    shutil.copy2(rb["modelsIni"], bdir)
    manifest = {"createdAt": stamp, "composeFiles": rb["composeFiles"], "service": rb["service"], "project": comp["project"],
                "files": {rb["compose"]: rb["composeSha256"], rb["modelsIni"]: rb["modelsIniSha256"]}, "installed": []}
    for ln in c.served():
        dst = os.path.join(comp["configDir"], os.path.basename(c.lanes[ln]["modelsIniTemplate"]))
        _install(os.path.join(c.root, c.lanes[ln]["modelsIniTemplate"]), dst)
        manifest["installed"].append(dst)
    _install(c.compose_tpl, comp["liveTarget"])
    manifest["installed"].append(comp["liveTarget"])
    with open(os.path.join(bdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    files = sum((["-f", x] for x in rb["composeFiles"]), [])
    c.dk("compose", "-p", comp["project"], *files, "stop", rb["service"])
    svcs = [c.lanes[ln]["service"] for ln in c.served()]
    c.dk("compose", "-p", comp["project"], "-f", comp["liveTarget"], "up", "-d", *svcs)
    bad = [ln for ln in c.served() if not wait_health(c.lanes[ln]["url"], 300)]
    if bad:
        log(f"lanes {bad} not healthy within 300 s: rolling back")
        rollback(c)
        return 1
    log(f"PROMOTED: lanes {c.served()} healthy; backup {bdir}")
    return 0


def rollback(c):
    rb, comp = c.pin["rollback"], c.pin["compose"]
    root = rb["backupRoot"]
    dirs = sorted(d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "manifest.json"))) if os.path.isdir(root) else []
    if os.path.exists(comp["liveTarget"]):
        svcs = [c.lanes[ln]["service"] for ln in c.served()]
        c.dk("compose", "-p", comp["project"], "-f", comp["liveTarget"], "rm", "-s", "-f", *svcs, check=False)
    if dirs:
        bdir = os.path.join(root, dirs[-1])
        for p, want in ((rb["compose"], rb["composeSha256"]), (rb["modelsIni"], rb["modelsIniSha256"])):
            if not os.path.exists(p) or sha256_file(p) != want:
                src = os.path.join(bdir, os.path.basename(p))
                if sha256_file(src) != want:
                    log(f"REFUSE: backup {src} does not match the pinned sha256; restore by hand")
                    return 1
                shutil.copy2(src, p + ".ae2-tmp")
                os.replace(p + ".ae2-tmp", p)
                log(f"restored {p} from {bdir}")
    files = sum((["-f", x] for x in rb["composeFiles"]), [])
    c.dk("compose", "-p", comp["project"], *files, "up", "-d", rb["service"])
    url = "http://" + c.pin["facade"]["public"]
    ok = wait_health(url, 300)
    log(f"ROLLBACK {'done' if ok else 'started but not healthy within 300 s'}: single container {rb['container']} via {url}")
    return 0 if ok else 1


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pin", default=os.path.join(here, "LLAMA_PIN.json"))
    ap.add_argument("--root", default=os.path.dirname(here))
    ap.add_argument("--gate-dir", default=os.path.expanduser(os.environ.get("AE_GATE_DIR", "~/noevia-work/agents/gate/ae2-lanes")))
    ap.add_argument("cmd", choices=["blackout", "plan", "unresolved", "facade-ready", "receipt-verify", "staging-run",
                                    "staging-down", "promote", "rollback"])
    ap.add_argument("arg", nargs="?")
    a = ap.parse_args(argv)
    c = Ctx(a.pin, a.root)
    if a.cmd == "blackout":
        start, end = (int(x[:2]) * 60 + int(x[3:]) for x in c.pin["staging"]["blackoutUtc"])
        now_s = os.environ.get("AE_NOW_UTC") or dt.datetime.now(dt.timezone.utc).strftime("%H:%M")
        m = re.match(r"^(?:.*T)?(\d\d):(\d\d)", now_s)
        if not m:
            log(f"bad AE_NOW_UTC {now_s!r}")
            return 2
        now = int(m.group(1)) * 60 + int(m.group(2))
        inside = start <= now < end
        log(f"UTC {m.group(1)}:{m.group(2)} {'INSIDE' if inside else 'outside'} blackout {'-'.join(c.pin['staging']['blackoutUtc'])}Z")
        return 3 if inside else 0
    if a.cmd == "plan":
        st = c.pin["staging"]
        print(json.dumps({"stagingProject": st["project"], "stagingLanes": st["lanes"], "baseline": st["baselineUrl"],
                          "liveLanes": {ln: c.lanes[ln].get("url") for ln in c.lanes}, "liveProject": c.pin["compose"]["project"],
                          "facadeReady": c.pin["facade"]["ready"], "unresolvedResidents": c.unresolved(),
                          "boxPreset": c.box_preset(), "shas": c.shas()}, indent=2))
        return 0
    if a.cmd == "unresolved":
        u = c.unresolved()
        for ln in u:
            log(f"unresolved: lane {ln} resident slot {c.lanes[ln]['residentSlot']} has no residentPreset")
        return 1 if u else 0
    if a.cmd == "facade-ready":
        ok = c.pin["facade"].get("ready") is True
        if not ok:
            log(f"REFUSE: facade not ready ({c.pin['facade'].get('owner')}): {c.pin['facade'].get('note')}")
        return 0 if ok else 1
    if a.cmd == "receipt-verify":
        return receipt_verify(c, a.arg or "")
    if a.cmd == "staging-run":
        return staging_run(c, a.gate_dir)
    if a.cmd == "staging-down":
        r = c.dk("compose", "-p", c.pin["staging"]["project"], "-f", c.compose_tpl, "down", env=c.staging_env("/nonexistent"), check=False)
        return r.returncode
    if a.cmd == "promote":
        return promote(c)
    if a.cmd == "rollback":
        return rollback(c)
    return 2


if __name__ == "__main__":
    sys.exit(main())
