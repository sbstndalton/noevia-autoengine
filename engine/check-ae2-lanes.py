#!/usr/bin/env python3
"""AE-2 lane check: LLAMA_PIN.json lanes + engine/compose.dual-b50.yaml + per-lane models.<lane>.ini + gate script.

Stdlib only, read-only, no network, no GPU, no docker. Exit 0 = PASS, 1 = FAIL, 2 = usage/IO error.
Builds on engine/check-ae1-config.py (imported; its pin checks must still pass). Presets are found by their
'# ae.<key>' annotations and by LLAMA_PIN.json residentPreset values (data), never by model or file name.

Checks
  pin      AE-1 pin checks; gpu0/gpu1/box/npu/cpu lanes with loopback urls on unique ports; box needs both gpu
           lanes drained; npu falls back to cpu; resident slots allowed on their lane and bound once; jobs
           displace their lane's resident; restore deadline = idle TTL + 30 s; staging ports never collide with
           live lane ports or :18000; strict HH:MM blackout; realistic reload timeout (> 30 s); maintenance lease
           and model-loader guard configured; rollback names the single-container compose + models.ini.
  compose  exactly one service per served lane; pinned image; --models-preset = the lane's file and
           --models-max 1; render-node isolation (gpu0 = renderD128 only, gpu1 = renderD129 only, box = both,
           cpu = none); ports bound to 127.0.0.1 with the pin's default port; the identical 7 container env
           vars (pin topology.containerEnv, and the live compose.b50.yaml with --live-compose); healthcheck;
           read-only model, library and config mounts; memswap = mem_limit and the lane mem_limit sum within the pin's
           host budget (compose.memLimitBudgetGiB <= hostRamGiB - HOST_RESERVE_GIB, so the host keeps RAM of its own).
  ini      each lane file equals engine/derive-lane-inis.py output (so every key is copied from models.ini);
           placement per lane ([*] inherited): single card = split-mode none + container device index,
           box = multi-card split, cpu = device none / 0 GPU layers / projector on CPU; zero 4-bit KV
           (q4_0 included) anywhere; forbidden env absent; per-card VRAM < cap for every measured preset,
           resident presets measured, unmeasured on-demand presets keep --fit on with headroom; resident
           pair at rest < cap per card; every models.ini preset is on a lane or in pin unplaced[].
  script   engine/autoengine-gate-and-promote.sh exists, is executable, passes bash -n, has every mode.
"""
import argparse, importlib.util, json, os, re, subprocess, sys
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ae1 = _load("check_ae1_config", "check-ae1-config.py")
derive = _load("derive_lane_inis", "derive-lane-inis.py")

LANE_IDS = ("gpu0", "gpu1", "box", "npu", "cpu")
FACADE_PORT = 18000
STAGING_BASELINE_PORT = 18088
BLACKOUT = ["07:20", "09:30"]
BASE_ENV = {"LLAMA_CACHE", "XDG_CACHE_HOME", "LLAMA_ARG_HOST", "LLAMA_ARG_PORT"}
SLOT_LANE = {"box": "both"}  # pin lane id -> ae1.SLOTS placement name
LANE_ANN = {"gpu0": "gpu0", "gpu1": "gpu1", "box": "both", "cpu": "cpu"}
MODES = ("--dry-run", "--staging", "--promote", "--rollback", "--force-override-blocked", "--confirm", "--receipt",
         "--allow-test-clock")
CLOCK_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
MEM_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*([kmg])b?$", re.I)
RELOAD_MIN_SEC = 30
HOST_RESERVE_GIB = 8  # RAM the lane caps never claim: the host and the other MS02 services
Q4_RAW = re.compile(r"^\s*(cache-type-[kv](-draft)?|ctk|ctv|ctkd|ctvd)\s*=\s*q4", re.I | re.M)


# ------------------------------------------------------------------ YAML subset (compose files only)

class YamlError(ValueError):
    pass


def _strip_comment(raw):
    out, q = [], None
    for i, c in enumerate(raw):
        if q:
            if c == q:
                q = None
        elif c in "\"'" and (i == 0 or raw[i - 1] in " \t[,:-"):
            q = c
        elif c == "#" and (i == 0 or raw[i - 1] in " \t"):
            break
        out.append(c)
    return "".join(out).rstrip()


def _split_flow(s, no):
    items, cur, q = [], [], None
    for c in s:
        if q:
            cur.append(c)
            if c == q:
                q = None
        elif c in "\"'":
            q = c
            cur.append(c)
        elif c == ",":
            items.append("".join(cur).strip())
            cur = []
        elif c in "[]{}":
            raise YamlError(f"yaml:{no} nested flow collections are not supported")
        else:
            cur.append(c)
    if q:
        raise YamlError(f"yaml:{no} unterminated quote")
    last = "".join(cur).strip()
    if last or items:
        items.append(last)
    return items


def _scalar(s, no):
    if s == "":
        return None
    if s[0] in "&*!|>%@`":
        raise YamlError(f"yaml:{no} unsupported YAML feature: {s[:20]!r}")
    if s.startswith("["):
        if not s.endswith("]"):
            raise YamlError(f"yaml:{no} unterminated flow sequence")
        return [_scalar(x, no) for x in _split_flow(s[1:-1], no)]
    if s.startswith("{"):
        if s.replace(" ", "") == "{}":
            return {}
        raise YamlError(f"yaml:{no} flow mappings are not supported")
    if s[0] == '"':
        if len(s) < 2 or not s.endswith('"'):
            raise YamlError(f"yaml:{no} bad double-quoted scalar")
        return s[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    if s[0] == "'":
        if len(s) < 2 or not s.endswith("'"):
            raise YamlError(f"yaml:{no} bad single-quoted scalar")
        return s[1:-1].replace("''", "'")
    return s


_KEY = re.compile(r"^([A-Za-z_][A-Za-z0-9_.-]*):(?:\s+(.*))?$")


def parse_yaml(text):
    """Parse the block-style YAML subset compose templates use. Scalars stay strings; unsupported syntax raises."""
    lines = []
    for no, raw in enumerate(text.splitlines(), 1):
        if "\t" in raw[: len(raw) - len(raw.lstrip())]:
            raise YamlError(f"yaml:{no} tab indentation")
        s = _strip_comment(raw)
        if not s.strip():
            continue
        if s.strip() in ("---", "..."):
            raise YamlError(f"yaml:{no} multi-document streams are not supported")
        lines.append([len(s) - len(s.lstrip(" ")), s.strip(), no])
    if not lines:
        return None
    val, i = _block(lines, 0, lines[0][0])
    if i != len(lines):
        raise YamlError(f"yaml:{lines[i][2]} unexpected indentation")
    return val


def _block(lines, i, ind):
    if lines[i][1] == "-" or lines[i][1].startswith("- "):
        return _seq(lines, i, ind)
    return _map(lines, i, ind)


def _seq(lines, i, ind):
    out = []
    while i < len(lines) and lines[i][0] == ind and (lines[i][1] == "-" or lines[i][1].startswith("- ")):
        text, no = lines[i][1], lines[i][2]
        rest = text[1:].lstrip()
        if rest == "":
            if i + 1 < len(lines) and lines[i + 1][0] > ind:
                v, i = _block(lines, i + 1, lines[i + 1][0])
            else:
                v, i = None, i + 1
            out.append(v)
            continue
        if _KEY.match(rest) and rest[0] not in "\"'":
            lines[i] = [ind + (len(text) - len(rest)), rest, no]
            v, i = _map(lines, i, lines[i][0])
            out.append(v)
            continue
        out.append(_scalar(rest, no))
        i += 1
    return out, i


def _map(lines, i, ind):
    out = {}
    while i < len(lines) and lines[i][0] == ind:
        text, no = lines[i][1], lines[i][2]
        m = _KEY.match(text)
        if not m:
            raise YamlError(f"yaml:{no} expected 'key: value', got {text[:40]!r}")
        k, v = m.group(1), m.group(2)
        if k in out:
            raise YamlError(f"yaml:{no} duplicate key {k}")
        i += 1
        if v is None or v == "":
            if i < len(lines) and lines[i][0] > ind:
                out[k], i = _block(lines, i, lines[i][0])
            elif i < len(lines) and lines[i][0] == ind and lines[i][1].startswith("- "):
                out[k], i = _seq(lines, i, ind)
            else:
                out[k] = None
        else:
            out[k] = _scalar(v, no)
    if i < len(lines) and lines[i][0] > ind:
        raise YamlError(f"yaml:{lines[i][2]} unexpected indentation")
    return out, i


# ------------------------------------------------------------------ helpers

def url_port(u):
    try:
        p = urlparse(str(u))
        return p.hostname, p.port
    except ValueError:
        return None, None


def lane_map(pin):
    return {l.get("lane"): l for l in pin.get("lanes", []) if isinstance(l, dict)}


# ------------------------------------------------------------------ pin

def check_pin(pin, root, rep):
    ae1.check_pin(pin, root, rep)
    L = lane_map(pin)
    for ln in LANE_IDS:
        rep.check(ln in L, f"lanes pin has lane {ln}")
    if not all(ln in L for ln in LANE_IDS):
        return L
    gpus = [L["gpu0"], L["gpu1"]]
    ports = {}
    for ln, l in L.items():
        if "url" not in l:
            continue
        host, port = url_port(l["url"])
        rep.check(host == "127.0.0.1", f"lanes {ln} url is loopback (got {l['url']})")
        rep.check(isinstance(port, int) and port != FACADE_PORT, f"lanes {ln} url has its own port (not :{FACADE_PORT})")
        rep.check(port not in ports, f"lanes {ln} port {port} unique (also {ports.get(port)})")
        ports.setdefault(port, ln)
    for ln in ("gpu0", "gpu1", "box", "cpu"):
        l = L[ln]
        rep.check(bool(l.get("service")), f"lanes {ln} has a compose service")
        mi, tpl = str(l.get("modelsIni", "")), str(l.get("modelsIniTemplate", ""))
        rep.check(mi.startswith("/config/") and os.path.basename(mi) == os.path.basename(tpl),
                  f"lanes {ln} modelsIni /config/<template file> (got {mi}, {tpl})")
        rep.check(bool(tpl) and os.path.isfile(os.path.join(root, tpl)), f"lanes {ln} modelsIniTemplate exists ({tpl})")
    for l in gpus:
        rep.check(l.get("kind") == "gpu", f"lanes {l['lane']} kind gpu")
        rep.check(l.get("containerSyclIndex") == 0, f"lanes {l['lane']} containerSyclIndex 0 (one card per container)")
        rep.check(isinstance(l.get("render"), str), f"lanes {l['lane']} has exactly one render node")
    rep.check(L["gpu0"].get("render") != L["gpu1"].get("render"), "lanes gpu0 and gpu1 use different render nodes")
    box = L["box"]
    rep.check(box.get("kind") == "box", "lanes box kind box")
    rep.check(sorted(box.get("render") or []) == sorted(str(l.get("render")) for l in gpus), "lanes box render = both gpu render nodes")
    rep.check(sorted(box.get("pci") or []) == sorted(str(l.get("pci")) for l in gpus), "lanes box pci = both gpu pci addresses")
    rep.check(sorted(box.get("requiresDrained") or []) == ["gpu0", "gpu1"], "lanes box requiresDrained = [gpu0, gpu1]")
    rep.check(not box.get("residentSlot") and not box.get("residentPreset"), "lanes box is idle at boot (no resident slot/preset)")
    npu = L["npu"]
    rep.check(str(npu.get("accel", "")).startswith("/dev/accel/"), "lanes npu accel node")
    fb = npu.get("fallbackLane")
    rep.check(fb in L and L[fb].get("kind") == "cpu", f"lanes npu fallbackLane is the cpu lane (got {fb})")
    rep.check(not npu.get("service"), "lanes npu is not in the AE-2 compose (AE-3)")
    rep.check(L["cpu"].get("kind") == "cpu", "lanes cpu kind cpu")

    seen = {}
    for ln, l in L.items():
        slot = l.get("residentSlot")
        if not slot:
            continue
        place = SLOT_LANE.get(ln, ln)
        if rep.check(slot in ae1.SLOTS, f"lanes {ln} residentSlot {slot} is one of the 9 slots"):
            rep.check(place in ae1.SLOTS[slot], f"lanes {ln} residentSlot {slot} may run on {place}")
        rep.check(slot not in seen, f"lanes residentSlot {slot} on one lane (also {seen.get(slot)})")
        seen.setdefault(slot, ln)
    for ln, want in (("gpu0", "code_rag"), ("gpu1", "fast_worker"), ("npu", "system_one"), ("cpu", "retrieval")):
        rep.check(L[ln].get("residentSlot") == want, f"lanes {ln} residentSlot {want}")

    jobs = pin.get("jobs") or {}
    for j in ("image_gen", "design_3d"):
        rep.check(j in jobs, f"jobs has {j}")
    for j, spec in jobs.items():
        ln = (spec or {}).get("lane")
        if rep.check(j in ae1.SLOTS and ln in L, f"jobs {j} is a slot on a known lane ({ln})"):
            rep.check(SLOT_LANE.get(ln, ln) in ae1.SLOTS[j], f"jobs {j} may run on {ln}")
            rep.check(spec.get("displaces") == L[ln].get("residentSlot"), f"jobs {j} displaces {ln}'s resident slot")

    rs = pin.get("restore") or {}
    idle, dl = rs.get("residentPairAfterIdleSec"), rs.get("restoreDeadlineSec")
    rep.check(isinstance(idle, int) and idle > 0 and dl == idle + 30, f"restore deadline = idle TTL + 30 s (got {idle}, {dl})")
    rt = rs.get("reloadTimeoutSec")
    rep.check(isinstance(rt, int) and not isinstance(rt, bool) and RELOAD_MIN_SEC < rt <= (idle if isinstance(idle, int) else 0),
              f"restore reloadTimeoutSec is a realistic reload budget ({RELOAD_MIN_SEC} s < x <= idle TTL; got {rt})")

    comp = pin.get("compose") or {}
    rep.check(bool(comp.get("template")) and os.path.isfile(os.path.join(root, comp.get("template", ""))), "compose template exists")
    pe = comp.get("portEnv") or {}
    for ln in ("gpu0", "gpu1", "box", "cpu"):
        rep.check(re.match(r"^AE_[A-Z0-9_]+_PORT$", str(pe.get(ln, ""))) is not None, f"compose portEnv.{ln}")
    rep.check(len(set(pe.values())) == len(pe), "compose portEnv names unique")
    host, budget = comp.get("hostRamGiB"), comp.get("memLimitBudgetGiB")
    rep.check(isinstance(host, int) and isinstance(budget, int) and 0 < budget <= host - HOST_RESERVE_GIB,
              f"compose memLimitBudgetGiB <= hostRamGiB - {HOST_RESERVE_GIB} GiB host reserve (got {budget}, {host})")

    st = pin.get("staging") or {}
    rep.check(bool(st.get("project")) and st.get("project") != comp.get("project"), "staging project differs from the live project")
    bh, bp = url_port(st.get("baselineUrl"))
    rep.check(bh == "127.0.0.1" and bp == STAGING_BASELINE_PORT, f"staging baseline is loopback :{STAGING_BASELINE_PORT}")
    sports = {}
    for ln, u in (st.get("lanes") or {}).items():
        h, p = url_port(u)
        rep.check(ln in L, f"staging lane {ln} exists")
        rep.check(h == "127.0.0.1", f"staging {ln} loopback")
        rep.check(p not in ports and p not in (FACADE_PORT, bp), f"staging {ln} port {p} not a live lane, facade or baseline port")
        rep.check(p not in sports, f"staging {ln} port {p} unique")
        sports[p] = ln
    for ln in ("gpu0", "gpu1", "box", "cpu"):
        rep.check(ln in (st.get("lanes") or {}), f"staging has a port for {ln}")
    bo = st.get("blackoutUtc")
    rep.check(bo == BLACKOUT, f"staging blackoutUtc = {BLACKOUT} (got {bo})")
    ok_clock = isinstance(bo, list) and len(bo) == 2 and all(isinstance(x, str) and CLOCK_RE.match(x) for x in bo)
    rep.check(ok_clock and bo[0] != bo[1], f"staging blackoutUtc is two distinct strict HH:MM (00:00-23:59) values (got {bo})")
    rep.check(isinstance(st.get("liveVramMaxMiB"), int), "staging liveVramMaxMiB is an int")

    fa = pin.get("facade") or {}
    rep.check(isinstance(fa.get("ready"), bool), "facade ready is a bool")
    mt = pin.get("maintenance") or {}
    rep.check(str(mt.get("leaseFile", "")).startswith("/") and bool(mt.get("leaseSchema")),
              "maintenance leaseFile (absolute) + leaseSchema for the staging/promote guard")
    ml = pin.get("modelLoader") or {}
    rep.check(bool(ml.get("container")) and isinstance(ml.get("targetsEnv"), list) and bool(ml.get("targetsEnv")),
              "modelLoader container + targetsEnv for the promote quiesce guard")
    rb = pin.get("rollback") or {}
    topo = pin.get("topology") or {}
    rep.check(rb.get("compose") in (rb.get("composeFiles") or []), "rollback composeFiles include the single-container compose")
    rep.check(rb.get("compose") == topo.get("compose"), "rollback compose = topology.compose")
    rep.check(rb.get("composeSha256") == topo.get("composeSha256"), "rollback composeSha256 = topology.composeSha256")
    rep.check(rb.get("modelsIni") == topo.get("modelsIniHost"), "rollback modelsIni = topology.modelsIniHost")
    rep.check(rb.get("modelsIniSha256") == topo.get("modelsIniLiveSha256"), "rollback modelsIniSha256 = topology.modelsIniLiveSha256")
    rep.check(bool(rb.get("service")) and bool(rb.get("backupRoot")), "rollback service + backupRoot")
    nt = rb.get("neverTouch") or []
    rep.check(any(str(x).rstrip("/").endswith("/models") for x in nt), "rollback neverTouch includes the model weights dir")
    for u in pin.get("unplaced") or []:
        rep.check(isinstance(u, dict) and bool(u.get("preset")) and bool(u.get("reason")), "unplaced entries have preset + reason")
    rep.check((pin.get("gates") or {}).get("required") == ["A", "B", "C", "D"], "gates required = A, B, C, D")
    return L


# ------------------------------------------------------------------ compose

def check_compose(doc, pin, rep, live_env=None):
    L = lane_map(pin)
    comp = pin.get("compose") or {}
    env7 = (pin.get("topology") or {}).get("containerEnv") or {}
    rep.check(len(env7) == 7, f"compose pin topology.containerEnv has 7 vars (got {len(env7)})")
    if not rep.check(isinstance(doc, dict) and isinstance(doc.get("services"), dict), "compose has services"):
        return
    svcs = doc["services"]
    want = {l["service"]: ln for ln, l in L.items() if l.get("service")}
    rep.check(set(svcs) == set(want), f"compose services = {sorted(want)} (got {sorted(svcs)})")
    rep.check(isinstance(doc.get("networks"), dict), "compose declares its networks")
    if live_env is not None:
        rep.check(live_env == env7, f"compose live compose.b50.yaml env == pin containerEnv ({len(live_env)} vars)")
    for name, ln in want.items():
        s, l = svcs.get(name), L[ln]
        if not rep.check(isinstance(s, dict), f"compose {name} is a mapping"):
            continue
        rep.check(s.get("image") == pin.get("engineTag"), f"compose {name} image = pin engineTag")
        rep.check(s.get("entrypoint") == ["/app/llama-server"], f"compose {name} entrypoint /app/llama-server")
        rep.check(s.get("restart") == "unless-stopped", f"compose {name} restart unless-stopped (long-running lane)")
        for bad in ("container_name", "network_mode", "privileged", "pid", "ipc"):
            rep.check(bad not in s, f"compose {name} has no {bad}")
        cmd = s.get("command") or []
        rep.check(isinstance(cmd, list) and all(isinstance(x, str) for x in cmd), f"compose {name} command is a list of strings")
        cmd = [str(x) for x in cmd] if isinstance(cmd, list) else []

        def arg(flag):
            return cmd[cmd.index(flag) + 1] if flag in cmd and cmd.index(flag) + 1 < len(cmd) else None
        rep.check(cmd.count("--models-preset") == 1 and arg("--models-preset") == l.get("modelsIni"),
                  f"compose {name} --models-preset {l.get('modelsIni')}")
        rep.check(cmd.count("--models-max") == 1 and arg("--models-max") == "1", f"compose {name} --models-max 1")
        rep.check(not any(c.lower().startswith("q4") for c in cmd), f"compose {name} command sets no 4-bit KV")
        ports = s.get("ports") or []
        ok = isinstance(ports, list) and len(ports) == 1
        m = re.match(r"^(?P<ip>[0-9.]+):\$\{(?P<env>[A-Z0-9_]+):-(?P<port>\d+)\}:8080$", str(ports[0])) if ok else None
        _, upt = url_port(l.get("url"))
        penv = (comp.get("portEnv") or {}).get(ln)
        rep.check(m is not None and m.group("ip") == "127.0.0.1", f"compose {name} port bound to 127.0.0.1 only")
        rep.check(m is not None and m.group("env") == penv and int(m.group("port")) == upt,
                  f"compose {name} port ${{{penv}:-{upt}}} matches the pin url")
        devs = s.get("devices") or []
        got = sorted((str(d.get("source")), str(d.get("target"))) for d in devs if isinstance(d, dict))
        rep.check(len(got) == len(devs), f"compose {name} devices are source/target mappings")
        if l.get("kind") in ("gpu", "box"):
            rend = l["render"] if isinstance(l["render"], list) else [l["render"]]
            pcis = l["pci"] if isinstance(l["pci"], list) else [l["pci"]]
            exp = sorted((f"/dev/dri/by-path/pci-{p}-render", r) for p, r in zip(pcis, rend))
            rep.check(got == exp, f"compose {name} render nodes = {[r for _, r in exp]} only")
        else:
            rep.check(got == [] and not devs, f"compose {name} has no devices (cpu lane)")
        rep.check(not any("/dev/accel" in str(x) for x in devs), f"compose {name} does not take the NPU")
        env = s.get("environment") or {}
        if rep.check(isinstance(env, dict), f"compose {name} environment is a mapping"):
            rep.check({k: env.get(k) for k in env7} == env7, f"compose {name} has the identical 7 container env vars")
            extra = set(env) - set(env7) - BASE_ENV
            rep.check(not extra, f"compose {name} sets no other env (extra: {sorted(extra)})")
        hc = s.get("healthcheck") or {}
        rep.check(isinstance(hc, dict) and any("/health" in str(x) for x in (hc.get("test") or [])),
                  f"compose {name} healthcheck hits /health")
        targets = {}
        for v in (str(x) for x in (s.get("volumes") or [])):
            parts = v.rsplit(":", 2) if v.endswith((":ro", ":rw")) else v.rsplit(":", 1)
            mode = parts[2] if len(parts) == 3 else "rw"
            targets[parts[1] if len(parts) >= 2 else v] = (parts[0], mode)
        for t in ("/models", "/library", "/config"):
            rep.check(targets.get(t, (None, None))[1] == "ro", f"compose {name} {t} mount is read-only")
        want_cfg = f"${{{comp.get('configDirEnv')}:-{comp.get('configDir')}}}"
        rep.check(targets.get("/config", ("", ""))[0] == want_cfg, f"compose {name} /config = {want_cfg}")
        rep.check(bool(s.get("mem_limit")), f"compose {name} has a mem_limit")
        rep.check(str(s.get("memswap_limit")) == str(s.get("mem_limit")), f"compose {name} memswap_limit = mem_limit (no swap)")
    total = 0.0
    for name in want:
        lim = (svcs.get(name) or {}).get("mem_limit", "") if isinstance(svcs.get(name), dict) else ""
        m = MEM_RE.match(str(lim))
        if rep.check(m is not None, f"compose {name} mem_limit parses (got {lim})"):
            total += float(m.group(1)) / {"k": 1 << 20, "m": 1 << 10, "g": 1}[m.group(2).lower()]
    budget = comp.get("memLimitBudgetGiB")
    rep.check(isinstance(budget, int) and total <= budget,
              f"compose lane mem_limit sum {total:g} GiB <= memLimitBudgetGiB {budget} (MS02 host RAM {comp.get('hostRamGiB')} GiB)")


def live_compose_env(path):
    with open(path) as f:
        doc = parse_yaml(f.read())
    env = ((doc or {}).get("services") or {}).get("llama", {}).get("environment") or {}
    return {k: str(v) for k, v in env.items()}


# ------------------------------------------------------------------ lane INIs

def effective(star, sec):
    keys = dict(star["keys"]) if star else {}
    keys.update(sec["keys"])
    return lambda k, d=None: keys[k][1] if k in keys else d


def _mg_norm(line):
    return re.sub(r"^(main-gpu|mg)\s*=.*$", "main-gpu = *", line)


def check_inis(pin, root, rep):
    L = lane_map(pin)
    cap = min(ae1.HARD_CAP_MIB, pin["vramCapMiB"]) if isinstance(pin.get("vramCapMiB"), int) else ae1.HARD_CAP_MIB
    tmpl = (pin.get("topology") or {}).get("modelsIniTemplate", "engine/config/models.ini")
    with open(os.path.join(root, tmpl)) as f:
        src = f.read()
    out, unplaced, _ = derive.derive(src, pin)
    pinned_unplaced = sorted(str(u.get("preset")) for u in pin.get("unplaced") or [] if isinstance(u, dict))
    rep.check(sorted(unplaced) == pinned_unplaced, f"ini unplaced presets {sorted(unplaced)} == pin unplaced[] {pinned_unplaced}")
    _, src_secs = derive.split_ini(src)
    src_lines = {s["name"]: s["lines"] for s in src_secs}
    bound, resident_card = {}, {}
    for ln in ("gpu0", "gpu1", "box", "cpu"):
        l = L.get(ln) or {}
        rel = l.get("modelsIniTemplate")
        if not rel:
            continue
        try:
            with open(os.path.join(root, rel)) as f:
                text = f.read()
        except OSError as e:
            rep.check(False, f"ini {rel} readable ({e})")
            continue
        rep.check(text == out.get(ln), f"ini {rel} == derive-lane-inis.py output (run --write after editing models.ini)")
        rep.check(not Q4_RAW.search(text), f"ini {rel} has zero q4 KV lines")
        sub = ae1.Report()
        glob, secs = ae1.parse_ini(text, sub)
        for m in sub.fail:
            rep.check(False, f"ini {rel}: {m}")
        rep.check(glob.get("version") == "1", f"ini {rel} version = 1")
        stars = [s for s in secs if s["name"] == "*"]
        rep.check(len(stars) == 1, f"ini {rel} has one [*]")
        star = stars[0] if stars else None
        presets = [s for s in secs if s["name"] != "*"]
        rep.check(len(presets) > 0 or ln == "box", f"ini {rel} has presets")
        for s in secs:
            for k, (raw, v, no) in s["keys"].items():
                if k in ae1.CACHE_KEYS:
                    rep.check(not ae1.FOUR_BIT_KV.match(v.lower()), f"kv {rel} [{s['name']}] {raw} = {v}: no 4-bit KV")
        idx = str(l.get("containerSyclIndex", 0))
        for s in presets:
            n, a = s["name"], s["ann"]
            ev = effective(star, s)
            tag = f"{rel} [{n}]"
            rep.check(a.get("lane") == LANE_ANN[ln], f"place {tag} ae.lane = {LANE_ANN[ln]}")
            got_lines = [f"{v[0]} = {v[1]}" for v in sorted(s["keys"].values(), key=lambda x: x[2])]
            rep.check(n in src_lines and [_mg_norm(x) for x in got_lines] == [_mg_norm(x) for x in src_lines.get(n, [])],
                      f"ini {tag} is a models.ini preset with its keys copied verbatim")
            slot, res = a.get("slot"), a.get("residency")
            if slot is not None:
                if rep.check(slot in ae1.SLOTS, f"slot {tag} {slot} is one of the 9 slots"):
                    rep.check(SLOT_LANE.get(ln, ln) in ae1.SLOTS[slot], f"slot {tag} {slot} may run on lane {ln}")
                rep.check(slot not in bound, f"slot {slot} bound once across lanes (also {bound.get(slot)})")
                bound.setdefault(slot, tag)
            if res is not None:
                rep.check(res in ae1.RESIDENCY, f"slot {tag} residency {res}")
            for e in filter(None, (x.strip() for x in a.get("forbid-env", "").split(","))):
                rep.check(ev(f"env.{e}") is None, f"kv {tag} forbidden env {e} not set")
            dev, ngl = (ev("device") or "").lower(), (ev("n-gpu-layers") or "").lower()
            split, mg = (ev("split-mode") or "").lower(), ev("main-gpu")
            if ln == "cpu":
                rep.check(dev == "none", f"place {tag} device = none")
                rep.check(ngl == "0", f"place {tag} n-gpu-layers = 0")
                rep.check(not any(k in s["keys"] for k in ("split-mode", "main-gpu", "tensor-split")),
                          f"place {tag} has no split-mode/main-gpu/tensor-split")
                if ev("mmproj"):
                    rep.check((ev("mmproj-device") or "").lower() == "none", f"place {tag} projector on the CPU")
                continue
            rep.check(dev != "none", f"place {tag} does not set device = none")
            rep.check(ngl != "0", f"place {tag} offloads layers")
            fit_on = (ev("fit") or "on").lower() != "off"
            fl = ae1.int_list(ev("fit-target", str(ae1.DEFAULT_FIT_TARGET_MIB)) or "") or [0]
            vm, vt = a.get("vram-mib"), a.get("vram-mib-total")
            if ln in ("gpu0", "gpu1"):
                rep.check(split == "none", f"place {tag} split-mode = none (single card)")
                rep.check(mg == idx, f"place {tag} main-gpu = {idx} (container device index)")
                phys = l.get("physicalMiB")
                if vm in (None, "unmeasured"):
                    rep.check(res != "resident" and slot is None,
                              f"vram {tag} resident or slot-bound preset needs a measured ae.vram-mib")
                    rep.check(fit_on and isinstance(phys, int) and phys - min(fl) < cap,
                              f"vram {tag} unmeasured: --fit on with fit-target leaving < {cap} MiB on the card")
                    rep.warn.append(f"vram {tag} unmeasured on one card (on-demand, --fit on); Gate B measures")
                else:
                    nums = ae1.int_list(vm)
                    if rep.check(nums is not None and len(nums) == 1, f"vram {tag} ae.vram-mib is one integer"):
                        rep.check(0 < nums[0] < cap, f"vram {tag} {nums[0]} MiB < {cap}")
                        if res == "resident":
                            resident_card.setdefault(ln, []).append((n, nums[0]))
            else:  # box
                rep.check(split in ("layer", "tensor", "row"), f"place {tag} multi-card split-mode")
                rep.check(res != "resident", f"place {tag} box presets are never resident (box is idle at boot)")
                if vm not in (None, "unmeasured"):
                    nums = ae1.int_list(vm)
                    if rep.check(nums is not None and len(nums) == 2, f"vram {tag} ae.vram-mib has 2 integers"):
                        for i, x in enumerate(nums):
                            rep.check(0 < x < cap, f"vram {tag} card {i}: {x} MiB < {cap}")
                elif vt is not None:
                    t = ae1.int_list(vt)
                    rep.check(t is not None and len(t) == 1 and 0 < t[0] < 2 * cap, f"vram {tag} total < 2 x {cap}")
                    rep.warn.append(f"vram {tag} per-card split unmeasured; Gate B confirms per card")
                else:
                    rep.check(slot is None, f"vram {tag} slot-bound box preset needs a measurement")
                    rep.warn.append(f"vram {tag} unmeasured (on-demand under the box lease); Gate B measures")
        rslot, rpre = l.get("residentSlot"), l.get("residentPreset")
        if rslot and ln != "box":
            if rpre is None:
                rep.warn.append(f"lanes {ln} residentPreset unresolved for {rslot}; --staging/--promote refuse until it is set "
                                f"({l.get('residentPresetSource', 'no source recorded')})")
            else:
                sec = next((s for s in presets if s["name"] == rpre), None)
                if rep.check(sec is not None, f"lanes {ln} residentPreset is a section of {rel}"):
                    rep.check(sec["ann"].get("slot") == rslot, f"lanes {ln} residentPreset carries ae.slot = {rslot}")
                    rep.check(sec["ann"].get("residency") == "resident", f"lanes {ln} residentPreset is ae.residency resident")
    for card in ("gpu0", "gpu1"):
        items = resident_card.get(card, [])
        tot = sum(x for _, x in items)
        rep.check(len(items) <= 1, f"vram {card} lane has at most one resident preset (--models-max 1)")
        rep.check(tot < cap, f"vram resident at rest on {card}: {tot} MiB < {cap}")


# ------------------------------------------------------------------ gate script

def check_script(pin, root, rep):
    rel = (pin.get("gates") or {}).get("script", "engine/autoengine-gate-and-promote.sh")
    path = os.path.join(root, rel)
    if not rep.check(os.path.isfile(path), f"script {rel} exists"):
        return
    rep.check(os.access(path, os.X_OK), f"script {rel} is executable")
    with open(path) as f:
        text = f.read()
    rep.check("set -euo pipefail" in text, f"script {rel} uses set -euo pipefail")
    for m in MODES:
        rep.check(m in text, f"script {rel} handles {m}")
    try:
        r = subprocess.run(["bash", "-n", path], capture_output=True, text=True, timeout=30)
        rep.check(r.returncode == 0, f"script {rel} bash -n {r.stderr.strip()[:200]}".rstrip())
    except (OSError, subprocess.TimeoutExpired) as e:
        rep.check(False, f"script {rel} bash -n: {e}")


def main(argv=None):
    root = os.path.dirname(HERE)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pin", default=os.path.join(HERE, "LLAMA_PIN.json"))
    ap.add_argument("--root", default=root)
    ap.add_argument("--compose", default=None, help="default: the pin's compose.template")
    ap.add_argument("--live-compose", default=None, help="read-only: also compare the 7 env vars with this live compose.b50.yaml")
    ap.add_argument("-q", "--quiet", action="store_true", help="print failures and warnings only")
    a = ap.parse_args(argv)
    rep = ae1.Report()
    try:
        with open(a.pin) as f:
            pin = json.load(f)
        if not isinstance(pin, dict):
            raise ValueError("not a JSON object")
    except (OSError, ValueError) as e:
        print(f"ERROR: cannot read pin {a.pin}: {e}")
        return 2
    check_pin(pin, a.root, rep)
    cpath = a.compose or os.path.join(a.root, (pin.get("compose") or {}).get("template", "engine/compose.dual-b50.yaml"))
    try:
        with open(cpath) as f:
            doc = parse_yaml(f.read())
        live = live_compose_env(a.live_compose) if a.live_compose else None
    except (OSError, YamlError) as e:
        print(f"ERROR: compose: {e}")
        return 2
    check_compose(doc, pin, rep, live)
    try:
        check_inis(pin, a.root, rep)
    except OSError as e:
        print(f"ERROR: ini: {e}")
        return 2
    check_script(pin, a.root, rep)
    if not a.quiet:
        for m in rep.ok:
            print(f"ok    {m}")
    for m in rep.warn:
        print(f"WARN  {m}")
    for m in rep.fail:
        print(f"FAIL  {m}")
    print(f"{'PASS' if not rep.fail else 'FAIL'}: {len(rep.ok)} ok, {len(rep.warn)} warn, {len(rep.fail)} fail "
          f"({os.path.relpath(a.pin, a.root)}, {os.path.relpath(cpath, a.root)}, lane INIs)")
    return 0 if not rep.fail else 1


if __name__ == "__main__":
    sys.exit(main())
