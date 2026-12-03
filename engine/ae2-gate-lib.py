#!/usr/bin/env python3
"""AE-2 gate helpers for engine/autoengine-gate-and-promote.sh (stdlib only).

Subcommands (all read LLAMA_PIN.json; none of them names a model, presets come from the pin and INI annotations):
  blackout          exit 3 inside the pin's staging.blackoutUtc window (strict HH:MM, midnight-crossing windows allowed)
  plan              print what --staging/--promote would use (ports, project, file hashes, unresolved residents)
  unresolved        exit 1 if a served lane has a resident slot without a residentPreset
  facade-ready      exit 1 unless pin facade.ready is true
  receipt-verify F  exit 1 unless receipt F passed every required gate for exactly the current pin/compose/INI hashes
  staging-run       guarded preflight, staging compose up on the staging ports, gates A-D, teardown, receipt
  staging-down      docker compose down for the staging project (never -v)
  promote           guarded: back up, install lane files, stop the single container, start the lanes, health-wait;
                    any failure after the stop (error, unhealthy lane, signal) rolls back by itself
  rollback          stop the lanes, snapshot then restore compose.b50.yaml + models.ini from the newest backup, start the
                    single container; refuses (changing nothing) when the backup it needs is missing or wrong
  recover           after an abnormal promote exit: roll back if the run's state says the stop had begun. With --run-id it
                    reads only that run's backup dir (the shell passes the id it gave promote); without, the newest run dir
                    (state.json is written before anything else, so an incomplete newer run never falls back to an older one)
Exit codes of promote: 0 promoted, 3 blackout before the stop, 4 failed after the stop and rolled back, 5 rollback failed
  (ALERT), 6 refused before the stop (nothing stopped). 1 only ever means an uncaught crash: the shell then runs recover.
Guards (re-checked before every staging/promote phase, not only at start):
  blackout          the UTC window from the pin. The clock is the system clock; AE_NOW_UTC is honoured only with
                    --allow-test-clock, and staging-run/promote refuse to run at all while a test clock is in use.
  maintenance lease pin maintenance.leaseFile must hold an unexpired lease for the phase's scope (staging|promote)
                    naming the live single container: the operator's statement that live traffic is held off.
  live idle         (staging) the live container's state and xe fdinfo must be readable and every card under
                    staging.liveVramMaxMiB; unreadable = refuse (fail-closed).
  model-loader      (promote) pin modelLoader.container must be stopped, paused or repointed away from the single
                    container (its name, compose service name or container id in any targetsEnv value counts as a hit);
                    unreadable = refuse.
  phase budget      a phase whose worst case (its own wait timeouts) does not fit before the blackout starts is refused.
Docker is called only by staging-run, staging-down, promote, rollback and recover, through $AE_DOCKER (default: docker).
"""
import argparse, concurrent.futures as cf, datetime as dt, hashlib, json, os, re, shutil, signal, subprocess, sys, time
import urllib.error, urllib.request
from urllib.parse import urlparse

LOG_ERR = re.compile(r"SYCL error|ZE_RESULT_ERROR|UR_RESULT_ERROR|GGML_ASSERT|cmdlist_hw\.inl|Segmentation fault|core dumped", re.I)
GATE_A_PROMPTS = [
    "List the first ten prime numbers, separated by commas.",
    "Write one sentence that explains what a hash function does.",
    "Translate to French: The meeting starts at nine tomorrow.",
]
FILLER = "The quick brown fox jumps over the lazy dog while the river keeps flowing past the old mill. "
CLOCK_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
ISO_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T([01]\d|2[0-3]):([0-5]\d)(?::([0-5]\d)(?:\.\d+)?)?Z$")
FDINFO_SH = 'for f in /proc/[0-9]*/fdinfo/*; do cat "$f" 2>/dev/null; echo; done; echo AE_FDINFO_END'
RELOAD_MIN_SEC = 30          # a reload timeout at or below this is not a realistic two-resident reload budget
ROUTING_MIN_AGREEMENT = 0.95  # slot agreement the PR2 routing eval must report
ROUTING_MAX_EVICTIONS = 1     # evictions per 50 prompts
# 1 is left to Python's own uncaught-exception exit so that it can only mean "crashed" (the shell then runs recover).
PROMOTE_RC = {"ok": 0, "crashed": 1, "blackout": 3, "rolled_back": 4, "rollback_failed": 5, "refused": 6}
RUN_ID_RE = re.compile(r"^\d{8}T\d{6}Z(?:-\d{1,10})?$")
# Worst-case budgets (seconds) built from the waits the code itself uses; a phase that cannot finish before the
# blackout starts is refused up front (N6) instead of overrunning it by one phase.
COMPOSE_UP_SEC, HEALTH_WAIT_SEC, LOAD_WAIT_SEC, UNLOAD_WAIT_SEC, STOP_SEC, ROUND_SEC = 300, 300, 900, 120, 120, 120
LOG_FILE = None  # promote/recover/staging also append every log line here, so the record survives a dead terminal


def _stdout_dead():
    """Point fd 1 at /dev/null after a failed write so later prints and the interpreter's exit flush cannot fail."""
    try:
        fd = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(fd, sys.stdout.fileno())
        finally:
            os.close(fd)
    except (OSError, ValueError, AttributeError):
        pass


def set_log_file(path):
    global LOG_FILE
    LOG_FILE = path


def log(msg):
    """Never raises: an SSH drop leaves stdout on a dead pty (EIO), a closed pipe gives EPIPE. Recovery must go on."""
    line = f"{dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} {msg}"
    try:
        print(line, flush=True)
    except (OSError, ValueError):  # BrokenPipeError is an OSError; ValueError: stdout already closed
        _stdout_dead()
    if LOG_FILE:
        try:
            with open(LOG_FILE, "a") as f:
                f.write(line + "\n")
        except OSError:
            pass


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class ClockError(ValueError):
    pass


class Blocked(RuntimeError):
    """A guard refused a phase. kind: blackout | lease | live | loader | clock."""

    def __init__(self, kind, msg):
        super().__init__(msg)
        self.kind = kind

    @property
    def rc(self):
        return 3 if self.kind == "blackout" else 4


class Interrupted(BaseException):
    pass


# -------------------------------------------------------------------- clock

def parse_hhmm(s):
    """Minutes since 00:00 for a strict 'HH:MM' (00:00-23:59); ClockError otherwise."""
    m = CLOCK_RE.match(s) if isinstance(s, str) else None
    if not m:
        raise ClockError(f"bad UTC clock {s!r}: want HH:MM in 00:00-23:59")
    return int(m.group(1)) * 60 + int(m.group(2))


def parse_iso_z(s):
    m = ISO_RE.match(s) if isinstance(s, str) else None
    if not m:
        raise ClockError(f"bad UTC timestamp {s!r}: want YYYY-MM-DDTHH:MM[:SS]Z")
    try:
        y, mo, d, h, mi = (int(m.group(i)) for i in range(1, 6))
        return dt.datetime(y, mo, d, h, mi, int(m.group(6) or 0), tzinfo=dt.timezone.utc)
    except ValueError as e:
        raise ClockError(f"bad UTC timestamp {s!r}: {e}") from None


def parse_test_now(s, today=None):
    """AE_NOW_UTC value: strict HH:MM (today's date) or an ISO ...Z timestamp."""
    if isinstance(s, str) and CLOCK_RE.match(s):
        base = today or dt.datetime.now(dt.timezone.utc)
        mins = parse_hhmm(s)
        return base.replace(hour=mins // 60, minute=mins % 60, second=0, microsecond=0)
    return parse_iso_z(s)


def parse_window(pair):
    if not (isinstance(pair, (list, tuple)) and len(pair) == 2):
        raise ClockError(f"blackout window {pair!r}: want [start, end]")
    start, end = parse_hhmm(pair[0]), parse_hhmm(pair[1])
    if start == end:
        raise ClockError(f"blackout window {pair!r} is empty (start == end)")
    return start, end


def in_window(now_min, start, end):
    """start <= now < end; a window with start > end crosses midnight."""
    if start < end:
        return start <= now_min < end
    return now_min >= start or now_min < end


class Ctx:
    def __init__(self, pin_path, root, clock=None, allow_test_clock=False, force=False, run_id=None):
        self.pin_path, self.root, self.run_id = pin_path, root, run_id
        with open(pin_path) as f:
            self.pin = json.load(f)
        self.lanes = {l["lane"]: l for l in self.pin.get("lanes", []) if isinstance(l, dict) and "lane" in l}
        self.docker = os.environ.get("AE_DOCKER", "docker")
        self.compose_tpl = os.path.join(root, self.pin["compose"]["template"])
        self._clock, self.allow_test_clock, self.force = clock, allow_test_clock, force

    # ---------------------------------------------------------------- clock + guards
    def now(self):
        if self._clock is not None:
            return self._clock()
        v = os.environ.get("AE_NOW_UTC")
        if v is not None:
            if not self.allow_test_clock:
                raise ClockError("AE_NOW_UTC is set but --allow-test-clock was not given (test-only clock); unset it")
            return parse_test_now(v)
        return dt.datetime.now(dt.timezone.utc)

    def test_clock_in_use(self):
        return self._clock is None and (self.allow_test_clock or "AE_NOW_UTC" in os.environ)

    def blackout_state(self):
        """(inside, 'HH:MM', seconds until the window starts; 0 when inside)."""
        start, end = parse_window(self.pin["staging"]["blackoutUtc"])
        now = self.now()
        mins = now.hour * 60 + now.minute
        inside = in_window(mins, start, end)
        left = 0 if inside else ((start - mins) % 1440) * 60 - now.second
        return inside, f"{now.hour:02d}:{now.minute:02d}", left

    def seconds_to_blackout(self):
        inside, _, left = self.blackout_state()
        if inside and self.force:
            return 3600
        return left

    def phase_worst_sec(self, phase):
        """Worst case of one phase, from the wait timeouts it uses (HTTP request timeouts are not counted)."""
        rt, n = self.reload_timeout(), len(self.served())
        drain = 2 * UNLOAD_WAIT_SEC
        box = drain + LOAD_WAIT_SEC + UNLOAD_WAIT_SEC + rt
        rollback = COMPOSE_UP_SEC + HEALTH_WAIT_SEC
        lanes_up = COMPOSE_UP_SEC + HEALTH_WAIT_SEC * n
        table = {"staging-preflight": 0, "staging-up": lanes_up, "gate-A": ROUND_SEC * n,
                 "gate-A box": box + UNLOAD_WAIT_SEC, "gate-B": ROUND_SEC, "gate-B box": box, "gate-C": ROUND_SEC,
                 "gate-C round": ROUND_SEC, "gate-C box cycle": box, "gate-D routing": 60,
                 "promote-preflight": STOP_SEC + lanes_up + rollback, "promote-stop": STOP_SEC + lanes_up + rollback,
                 "promote-up": lanes_up + rollback}
        return table.get(re.sub(r"\s+\d+$", "", phase), 0)

    def guard(self, phase, lease=None, live=False, loader=False):
        """Re-checked before every staging/promote phase. Raises Blocked."""
        try:
            inside, hhmm, left = self.blackout_state()
        except ClockError as e:
            raise Blocked("clock", f"{phase}: {e}") from None
        win = "-".join(self.pin["staging"]["blackoutUtc"])
        if inside:
            if not self.force:
                raise Blocked("blackout", f"{phase}: UTC {hhmm} is inside the blackout {win}Z")
            log(f"WARN: {phase}: UTC {hhmm} inside blackout {win}Z, continuing on --force-override-blocked")
        else:
            worst = self.phase_worst_sec(phase)
            if worst > left:
                if not self.force:
                    raise Blocked("blackout", f"{phase}: worst case {worst} s does not fit in the {left} s left before "
                                              f"the blackout {win}Z (UTC {hhmm})")
                log(f"WARN: {phase}: worst case {worst} s > {left} s before the blackout, continuing on --force-override-blocked")
        if lease:
            self.require_lease(lease)
        if loader:
            self.require_loader_quiesced()
        if live:
            self.require_live_idle()
        log(f"guard {phase}: ok (UTC {hhmm}, blackout {win}Z{', lease ' + lease if lease else ''}"
            f"{', live idle' if live else ''}{', model-loader quiesced' if loader else ''})")

    def staging_guard(self, phase):
        self.guard(phase, lease="staging", live=True)

    def require_lease(self, scope):
        m = self.pin.get("maintenance") or {}
        path = os.path.expanduser(str(m.get("leaseFile", "")))
        try:
            with open(path) as f:
                lease = json.load(f)
        except (OSError, ValueError) as e:
            raise Blocked("lease", f"no readable maintenance lease {path}: {e}") from None
        why = []
        if not isinstance(lease, dict):
            raise Blocked("lease", f"maintenance lease {path} is not a JSON object")
        if lease.get("schema") != m.get("leaseSchema"):
            why.append(f"schema {lease.get('schema')!r} != {m.get('leaseSchema')!r}")
        if lease.get("container") != self.pin["rollback"]["container"]:
            why.append(f"container {lease.get('container')!r} is not {self.pin['rollback']['container']}")
        if scope not in (lease.get("scopes") or []):
            why.append(f"scope {scope} not in {lease.get('scopes')}")
        try:
            until = parse_iso_z(lease.get("until"))
            if until <= self.now():
                why.append(f"expired at {lease.get('until')}")
        except ClockError as e:
            why.append(str(e))
        if why:
            raise Blocked("lease", f"maintenance lease {path}: " + "; ".join(why))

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

    def preset_ctx(self, ln, preset):
        secs = self.ini_sections(ln)
        star = next((s[2] for s in secs if s[0] == "*"), {})
        sec = next((s[2] for s in secs if s[0] == preset), {})
        try:
            return int(sec.get("ctx-size") or star.get("ctx-size") or 4096)
        except ValueError:
            return 4096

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

    def reload_timeout(self):
        """Pin restore.reloadTimeoutSec. AE_RELOAD_TIMEOUT_SEC may only lower it: it is capped at the pin value (N4)."""
        try:
            pinned = int(self.pin.get("restore", {}).get("reloadTimeoutSec", 120))
        except (TypeError, ValueError):
            return 0
        v = os.environ.get("AE_RELOAD_TIMEOUT_SEC")
        if not v:
            return pinned
        try:
            return min(int(v), pinned)
        except ValueError:
            return 0

    # ---------------------------------------------------------------- docker
    def dk(self, *args, env=None, check=True, timeout=900):
        cmd = [self.docker, *args]
        log("+ " + " ".join(a if len(a) < 120 else a[:60] + "..." for a in cmd))
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
        if check and r.returncode != 0:
            raise RuntimeError(f"{' '.join(cmd)} -> rc {r.returncode}: {r.stderr.strip()[:400]}")
        return r

    def inspect(self, name):
        """(doc or None, CompletedProcess) of `docker inspect name`."""
        r = self.dk("inspect", name, check=False, timeout=60)
        if r.returncode != 0:
            return None, r
        try:
            doc = json.loads(r.stdout)
            doc = doc[0] if isinstance(doc, list) else doc
            if not isinstance(doc, dict) or not isinstance(doc.get("State"), dict):
                return None, r
            return doc, r
        except (ValueError, IndexError):
            return None, r

    def fdinfo_vram(self, container):
        """{pci: MiB} resident VRAM of every DRM client inside a container (read-only cat of /proc fdinfo); lenient."""
        r = self.dk("exec", container, "sh", "-c", FDINFO_SH, check=False, timeout=60)
        return parse_fdinfo(r.stdout or "")

    def fdinfo_vram_strict(self, container):
        r = self.dk("exec", container, "sh", "-c", FDINFO_SH, check=False, timeout=60)
        if r.returncode != 0 or "AE_FDINFO_END" not in (r.stdout or ""):
            raise Blocked("live", f"cannot read fdinfo in {container} (rc {r.returncode}: {(r.stderr or '').strip()[:200]}); "
                                  "refusing (fail-closed)")
        try:
            vram = parse_fdinfo(r.stdout, strict=True)
        except ValueError as e:
            raise Blocked("live", f"fdinfo in {container}: {e}; refusing (fail-closed)") from None
        if not vram:
            raise Blocked("live", f"no DRM client (drm-pdev + drm-resident-vram0) visible in {container}: the router parent "
                                  "holds its SYCL device clients even when idle, so this means fdinfo was not readable; "
                                  "refusing (fail-closed)")
        return vram

    def require_live_idle(self):
        live, cap = self.pin["rollback"]["container"], self.pin["staging"]["liveVramMaxMiB"]
        doc, r = self.inspect(live)
        if doc is None:
            raise Blocked("live", f"cannot read container state of {live} (rc {r.returncode}); refusing (fail-closed)")
        st = doc["State"]
        if not st.get("Running") or st.get("Paused") or st.get("Restarting"):
            raise Blocked("live", f"{live} is {st.get('Status')}: production state is not a running, idle engine; refusing")
        vram = self.fdinfo_vram_strict(live)
        busy = {k: v for k, v in vram.items() if v > cap}
        if busy:
            raise Blocked("live", f"live {live} holds {busy} MiB of VRAM (> {cap}); staging lanes share the cards. "
                                  "Wait until the live engine sleeps, then rerun.")
        return vram

    def require_loader_quiesced(self):
        """model-loader must not be able to drive/restart the single container next to the lanes."""
        ml = self.pin.get("modelLoader") or {}
        name, target = ml.get("container"), self.pin["rollback"]["container"]
        if not name:
            raise Blocked("loader", "pin modelLoader.container missing; refusing (fail-closed)")
        doc, r = self.inspect(name)
        if doc is None:
            if r.returncode != 0 and re.search(r"no such (object|container)", r.stderr or "", re.I):
                return "absent"
            raise Blocked("loader", f"cannot read the state of {name} (rc {r.returncode}); refusing (fail-closed)")
        st = doc["State"]
        if st.get("Paused"):
            return "paused"
        if not st.get("Running") and st.get("Status") in ("exited", "created", "dead"):
            return st.get("Status")
        env = dict(e.split("=", 1) for e in ((doc.get("Config") or {}).get("Env") or []) if "=" in e)
        # The single container may be named by container name, compose service name (DNS on the compose network) or id.
        ldoc, lr = self.inspect(target)
        if ldoc is None and not re.search(r"no such (object|container)", lr.stderr or "", re.I):
            raise Blocked("loader", f"cannot read the id of {target} (rc {lr.returncode}); refusing (fail-closed)")
        live_id = str((ldoc or {}).get("Id") or "").lower()
        names = {target, "/" + target, self.pin["rollback"]["service"]}

        def is_target(tok):
            return tok in names or (len(tok) >= 12 and bool(live_id) and re.fullmatch(r"[0-9a-f]+", tok.lower()) is not None
                                    and live_id.startswith(tok.lower()))
        hits = [k for k in ml.get("targetsEnv") or []
                if any(is_target(t) for t in re.split(r"[,;\s:=/@]+", env.get(k, "")) if t)]
        if hits:
            raise Blocked("loader", f"{name} is {st.get('Status')} and still drives {target} via {hits}: pause it "
                                    f"(docker pause {name}) or repoint it at the lanes before promoting")
        return "repointed"


def parse_fdinfo(text, strict=False):
    seen, out = set(), {}
    for block in re.split(r"\n\s*\n", text):
        kv = dict(re.findall(r"^([a-z0-9-]+):\s*(.+?)\s*$", block, re.M))
        pdev, cid = kv.get("drm-pdev"), kv.get("drm-client-id")
        mem = kv.get("drm-resident-vram0")
        if not pdev:
            continue
        if mem is None:
            if strict:
                raise ValueError(f"DRM client on {pdev} has no drm-resident-vram0")
            continue
        if (pdev, cid) in seen:
            continue
        seen.add((pdev, cid))
        m = re.match(r"^(\d+)\s*(KiB|MiB|GiB|B)?$", mem)
        if not m:
            if strict:
                raise ValueError(f"unreadable drm-resident-vram0 {mem!r} on {pdev}")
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


def model_states(url):
    """{preset: status} from the lane's /models."""
    d = http("GET", url.rstrip("/") + "/models", timeout=30)
    items = d.get("data", d.get("models", [])) if isinstance(d, dict) else d
    out = {}
    for it in items or []:
        st = it.get("status")
        st = st.get("value") if isinstance(st, dict) else st
        out[it.get("id") or it.get("name") or it.get("model")] = st
    return out


def loaded(url):
    """Presets that hold (or are taking) the card: loaded or loading."""
    return [m for m, st in model_states(url).items() if st in ("loaded", "loading")]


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


def unload_quiet(c, url, preset):
    try:
        api(c, url, "unload", preset)
    except urllib.error.HTTPError:
        pass  # not loaded; wait_loaded(False) confirms


def wait_loaded(url, preset, want, timeout=600):
    """want=True: /models reports status 'loaded' (a 'loading' preset is not done). want=False: neither loaded nor loading."""
    end = time.time() + max(0, timeout)
    while True:
        try:
            st = model_states(url).get(preset)
            if (st == "loaded") if want else (st not in ("loaded", "loading")):
                return True
        except (urllib.error.URLError, OSError, ValueError):
            pass
        if time.time() >= end:
            return False
        time.sleep(1)


def long_prompt(ctx):
    words = max(256, int(ctx * 0.7))
    return (FILLER * (words // 18 + 1))[: words * 5] + "\nSummarise in one word."


def drain_gpu_lanes(c):
    g0, g1 = c.staging_url("gpu0"), c.staging_url("gpu1")
    p0, p1 = c.lanes["gpu0"]["residentPreset"], c.lanes["gpu1"]["residentPreset"]
    unload_quiet(c, g0, p0)
    unload_quiet(c, g1, p1)
    return wait_loaded(g0, p0, False, 120) and wait_loaded(g1, p1, False, 120)


def restore_residents(c, timeout):
    """Load both residents; (both reported 'loaded' within timeout, seconds taken)."""
    g0, g1 = c.staging_url("gpu0"), c.staging_url("gpu1")
    p0, p1 = c.lanes["gpu0"]["residentPreset"], c.lanes["gpu1"]["residentPreset"]
    t0 = time.time()
    api(c, g0, "load", p0)
    api(c, g1, "load", p1)
    back = wait_loaded(g0, p0, True, timeout) and wait_loaded(g1, p1, True, t0 + timeout - time.time())
    return back, round(time.time() - t0, 1)


def sample_peaks(c, containers, futs, peaks):
    """fdinfo peaks per card for the given containers until every future is done (at least one sample)."""
    futs = list(futs)
    while True:
        for cid in containers:
            for pci, mib in c.fdinfo_vram(cid).items():
                peaks[pci] = max(peaks.get(pci, 0), mib)
        if all(f.done() for f in futs):
            return peaks
        time.sleep(1)


# -------------------------------------------------------------------- gates

def gate_a(c):
    """Temp-0 greedy parity per lane versus the single-container staging baseline on the same preset (box lane included)."""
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
    if "box" in c.served():
        res["lanes"]["box"] = gate_a_box(c, base)
        ok = ok and not res["lanes"]["box"]["mismatches"]
    return {"status": "pass" if ok else "fail", **res}


def gate_a_box(c, base):
    """Box parity: gpu lanes drained; baseline answers first and unloads; then the staging box lane; never both loaded."""
    pbox, bx = c.box_preset(), c.staging_url("box")
    if not pbox:
        return {"preset": None, "mismatches": ["box lane has no preset"]}
    c.staging_guard("gate-A box")
    mism = []
    try:
        if not drain_gpu_lanes(c):
            mism.append("gpu lanes did not drain")
        else:
            ref = [chat(base, pbox, p) for p in GATE_A_PROMPTS]
            unload_quiet(c, base, pbox)
            if not wait_loaded(base, pbox, False, 120):
                mism.append("baseline did not unload the box preset")
            else:
                api(c, bx, "load", pbox)
                if not wait_loaded(bx, pbox, True, 900):
                    mism.append("box preset not loaded on the box lane")
                else:
                    got = [chat(bx, pbox, p) for p in GATE_A_PROMPTS]
                    mism += [p[:40] for p, a, b in zip(GATE_A_PROMPTS, got, ref) if a != b]
                unload_quiet(c, bx, pbox)
                if not wait_loaded(bx, pbox, False, 120):
                    mism.append("box lane did not unload")
    except (urllib.error.URLError, OSError, ValueError) as e:
        mism.append(f"error {e}")
    try:
        back, _ = restore_residents(c, c.reload_timeout())
        if not back:
            mism.append("residents not restored after the box parity check")
    except (urllib.error.URLError, OSError, ValueError) as e:
        mism.append(f"restore error {e}")
    return {"preset": pbox, "mismatches": mism}


def gate_b(c, containers):
    """Both single-card lanes loaded at once under a full-context prompt, then the box lease alone: fdinfo peak per card < cap."""
    cap = c.pin["vramCapMiB"]
    jobs, peaks = {}, {}
    for ln in ("gpu0", "gpu1"):
        p = c.lanes[ln]["residentPreset"]
        jobs[ln] = (c.staging_url(ln), p, long_prompt(c.preset_ctx(ln, p)))
    with cf.ThreadPoolExecutor(4) as ex:
        futs = {ln: ex.submit(chat, u, p, t, 8) for ln, (u, p, t) in jobs.items()}
        sample_peaks(c, [containers["gpu0"], containers["gpu1"]], futs.values(), peaks)
        errs = {ln: str(f.exception()) for ln, f in futs.items() if f.exception()}
    want = {c.lanes[ln]["pci"] for ln in ("gpu0", "gpu1")}
    pair_ok = not errs and want <= set(peaks) and all(0 < peaks[p] < cap for p in want)
    box = gate_b_box(c, containers, cap) if "box" in c.served() else {"status": "pass", "reason": "no box lane"}
    ok = pair_ok and box["status"] == "pass"
    return {"status": "pass" if ok else "fail", "peakMiB": peaks, "capMiB": cap, "errors": errs, "box": box}


def gate_b_box(c, containers, cap):
    """Per-card VRAM split of the box preset under the lease (gpu lanes drained), measured with fdinfo on each card."""
    pbox, bx = c.box_preset(), c.staging_url("box")
    out = {"status": "fail", "preset": pbox, "peakMiB": {}, "capMiB": cap}
    if not pbox:
        out["reason"] = "box lane has no preset"
        return out
    c.staging_guard("gate-B box")
    try:
        if not drain_gpu_lanes(c):
            out["reason"] = "gpu lanes did not drain"
        else:
            api(c, bx, "load", pbox)
            if not wait_loaded(bx, pbox, True, 900):
                out["reason"] = "box preset not loaded"
            else:
                peaks = {}
                with cf.ThreadPoolExecutor(1) as ex:
                    fut = ex.submit(chat, bx, pbox, long_prompt(c.preset_ctx("box", pbox)), 8)
                    sample_peaks(c, [containers["box"]], [fut], peaks)
                    err = fut.exception()
                want = set(c.lanes["box"]["pci"])
                out["peakMiB"] = peaks
                ok = not err and want <= set(peaks) and all(0 < peaks[p] < cap for p in want)
                out["status"] = "pass" if ok else "fail"
                if err:
                    out["reason"] = f"box prompt: {err}"
                elif not ok:
                    out["reason"] = f"per-card peaks {peaks} must cover {sorted(want)}, each 0 < MiB < {cap}"
            unload_quiet(c, bx, pbox)
            if not wait_loaded(bx, pbox, False, 120):
                out["status"], out["reason"] = "fail", "box lane did not unload"
    except (urllib.error.URLError, OSError, ValueError) as e:
        out["status"], out["reason"] = "fail", f"error {e}"
    try:
        back, _ = restore_residents(c, c.reload_timeout())
    except (urllib.error.URLError, OSError, ValueError) as e:
        back = False
        out["restoreError"] = str(e)
    if not back:
        out["status"], out["reason"] = "fail", out.get("reason") or "residents not restored after the box measurement"
    return out


def parse_routing_verdict(stdout):
    for line in reversed((stdout or "").strip().splitlines()):
        if line.strip():
            try:
                v = json.loads(line)
            except ValueError:
                return None
            return v if isinstance(v, dict) else None
    return None


def routing_gate(c):
    """PR2 routing eval: AE_ROUTING_GATE_CMD must exit 0 AND print a JSON verdict as its last stdout line:
    {"verdict": "pass", "slotAgreement": >= 0.95, "evictionsPer50": <= 1, "routerCommit": "<git sha>", "routerBuild": "..."}"""
    cmd = os.environ.get("AE_ROUTING_GATE_CMD")
    if not cmd:
        return {"status": "fail", "reason": "AE_ROUTING_GATE_CMD not set (slot agreement >= 95 % and <= 1 eviction / 50 prompts "
                                            "need the PR2 slot router)"}
    c.staging_guard("gate-D routing")
    timeout = min(3600, c.seconds_to_blackout() - 60)
    if timeout < 60:
        raise Blocked("blackout", f"gate-D routing: only {timeout + 60} s left before the blackout")
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"status": "fail", "cmd": cmd, "reason": f"timed out after {timeout} s"}
    v = parse_routing_verdict(r.stdout)
    why = []
    if r.returncode != 0:
        why.append(f"rc {r.returncode}")
    if v is None:
        why.append("no JSON verdict object on the last stdout line")
    else:
        if v.get("verdict") != "pass":
            why.append(f"verdict {v.get('verdict')!r}")
        sa, ev = v.get("slotAgreement"), v.get("evictionsPer50")
        if not isinstance(sa, (int, float)) or isinstance(sa, bool) or sa < ROUTING_MIN_AGREEMENT:
            why.append(f"slotAgreement {sa!r} < {ROUTING_MIN_AGREEMENT}")
        if not isinstance(ev, (int, float)) or isinstance(ev, bool) or ev > ROUTING_MAX_EVICTIONS:
            why.append(f"evictionsPer50 {ev!r} > {ROUTING_MAX_EVICTIONS}")
        if not re.match(r"^[0-9a-f]{7,40}$", str(v.get("routerCommit", ""))):
            why.append("routerCommit is not a git sha")
        if not str(v.get("routerBuild") or "").strip():
            why.append("routerBuild missing")
    return {"status": "pass" if not why else "fail", "cmd": cmd, "rc": r.returncode, "verdict": v, "reasons": why,
            "routerCommit": (v or {}).get("routerCommit"), "routerBuild": (v or {}).get("routerBuild"),
            "tail": r.stdout[-2000:]}


def gate_c_d(c, project_env):
    """C: 12 interleaved concurrent decode rounds on gpu0 + gpu1, 2 box-lease cycles, clean logs.
    D (lane level): box invariant never violated, residents reported 'loaded' by /models within the reload timeout;
    routing via a structured AE_ROUTING_GATE_CMD verdict. Guards run before every round and cycle."""
    events, errs = [], []
    g0, g1, bx = (c.staging_url(x) for x in ("gpu0", "gpu1", "box"))
    p0, p1 = c.lanes["gpu0"]["residentPreset"], c.lanes["gpu1"]["residentPreset"]
    pbox = c.box_preset()
    reload_s = c.reload_timeout()
    for i in range(12):
        c.staging_guard(f"gate-C round {i}")
        with cf.ThreadPoolExecutor(2) as ex:
            fs = [ex.submit(chat, g0, p0, f"Round {i}: count from 1 to 20.", 128),
                  ex.submit(chat, g1, p1, f"Round {i}: name five colours.", 128)]
            for f in fs:
                if f.exception() or not f.result().split("␞")[-1].strip():
                    errs.append(f"round {i}: {f.exception() or 'empty reply'}")
    restores = []
    for cyc in range(2):
        c.staging_guard(f"gate-C box cycle {cyc}")
        try:
            api(c, g0, "unload", p0)
            api(c, g1, "unload", p1)
            drained = wait_loaded(g0, p0, False, 120) and wait_loaded(g1, p1, False, 120)
            events.append({"cycle": cyc, "event": "drained", "ok": drained})
            if not drained:
                errs.append(f"box cycle {cyc}: gpu lanes did not drain")
                continue
            api(c, bx, "load", pbox)
            if not wait_loaded(bx, pbox, True, 900):
                errs.append(f"box cycle {cyc}: box preset not loaded within 900 s")
            busy = loaded(g0) + loaded(g1)
            events.append({"cycle": cyc, "event": "box_loaded", "gpuLanesLoaded": busy})
            if busy:
                errs.append(f"box cycle {cyc}: invariant violated, gpu lanes loaded {busy}")
            if not chat(bx, pbox, "Say OK.", 16).split("␞")[-1].strip():
                errs.append(f"box cycle {cyc}: empty box reply")
            api(c, bx, "unload", pbox)
            if not wait_loaded(bx, pbox, False, 120):
                errs.append(f"box cycle {cyc}: box lane did not unload")
            back, secs = restore_residents(c, reload_s)
            restores.append({"ok": back, "seconds": secs})
            events.append({"cycle": cyc, "event": "restored", "ok": back, "seconds": secs})
        except (urllib.error.URLError, OSError, ValueError) as e:
            errs.append(f"box cycle {cyc}: {e}")
    logs = c.dk("compose", "-p", c.pin["staging"]["project"], "-f", c.compose_tpl, "logs", "--no-color",
                env=project_env, check=False, timeout=300).stdout or ""
    bad = [ln for ln in logs.splitlines() if LOG_ERR.search(ln)][:20]
    gate_c = {"status": "pass" if not errs and not bad else "fail", "rounds": 12, "boxCycles": 2, "errors": errs, "logErrors": bad}
    inv_ok = all(not e.get("gpuLanesLoaded") for e in events if e["event"] == "box_loaded") and \
        any(e["event"] == "box_loaded" for e in events)
    why = []
    if reload_s <= RELOAD_MIN_SEC:
        why.append(f"reload timeout {reload_s} s is not realistic (must be > {RELOAD_MIN_SEC} s)")
    restore_ok = len(restores) == 2 and all(r["ok"] is True for r in restores) and \
        max(r["seconds"] for r in restores) <= reload_s and not why
    routing = routing_gate(c)
    gate_d = {"status": "pass" if inv_ok and restore_ok and routing["status"] == "pass" else "fail",
              "boxInvariant": inv_ok, "restores": restores, "restoreSeconds": [r["seconds"] for r in restores],
              "reloadTimeoutSec": reload_s, "reasons": why, "routing": routing, "events": events}
    return gate_c, gate_d


# -------------------------------------------------------------------- modes

def staging_run(c, gate_dir):
    st = c.pin["staging"]
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    try:
        c.staging_guard("staging-preflight")
    except Blocked as e:
        log(f"REFUSE: {e}")
        return e.rc
    os.makedirs(gate_dir, exist_ok=True)
    c.dk("image", "inspect", c.pin["engineTag"], "--format", "{{.Id}}")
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
    set_log_file(os.path.join(gate_dir, f"staging-{stamp}.log"))
    gates, containers, blocked, interrupted, abnormal = {}, {}, None, None, True
    # SIGTERM/SIGHUP/SIGINT (an SSH drop, systemd stop, Ctrl-C) raise Interrupted so the finally below always tears the
    # staging lanes down; before AE-2c a signal ended Python without it and the lanes kept their VRAM next to live (N2).
    old = _signals(_raise_interrupted)
    try:
        c.staging_guard("staging-up")
        c.dk("compose", "-p", proj, "-f", c.compose_tpl, "up", "-d", env=env)
        for ln in c.served():
            svc = c.lanes[ln]["service"]
            containers[ln] = c.dk("compose", "-p", proj, "-f", c.compose_tpl, "ps", "-q", svc, env=env).stdout.strip()
            if not wait_health(c.staging_url(ln), 300):
                raise RuntimeError(f"staging lane {ln} not healthy within 300 s")
        c.staging_guard("gate-A")
        gates["A"] = gate_a(c)
        c.staging_guard("gate-B")
        gates["B"] = gate_b(c, containers)
        c.staging_guard("gate-C")
        gates["C"], gates["D"] = gate_c_d(c, env)
        abnormal = False
    except Blocked as e:
        blocked = e
        gates["error"] = f"blocked ({e.kind}): {e}"
        log(f"ABORT: {e}; tearing staging down")
    except Interrupted as e:
        interrupted = e
        gates["error"] = f"interrupted ({e})"
        log(f"ABORT: interrupted ({e}); tearing staging down")
    except (RuntimeError, urllib.error.URLError, OSError, subprocess.TimeoutExpired) as e:
        abnormal = False  # an ordinary gate failure: AE_KEEP_STAGING=1 may keep the lanes up for debugging
        gates.setdefault("error", str(e))
    finally:
        _ignore_signals(old)  # a second signal must not cut the teardown short
        try:
            if os.environ.get("AE_KEEP_STAGING") != "1" or blocked is not None or abnormal:
                c.dk("compose", "-p", proj, "-f", c.compose_tpl, "down", env=env, check=False)
        finally:
            _restore_signals(old)
    req = c.pin["gates"]["required"]
    passed = blocked is None and all((gates.get(g) or {}).get("status") == "pass" for g in req)
    routing = ((gates.get("D") or {}).get("routing") or {})
    receipt = {"schema": c.pin["gates"]["receiptSchema"], "createdAt": stamp, "engineTag": c.pin["engineTag"],
               "shas": c.shas(), "stagingProject": proj, "gates": gates, "pass": passed,
               "router": {"commit": routing.get("routerCommit"), "build": routing.get("routerBuild")}}
    path = os.path.join(gate_dir, f"receipt-{stamp}.json")
    with open(path, "w") as f:
        json.dump(receipt, f, indent=2)
    log(f"receipt {path}: {'PASS' if passed else 'FAIL'} " + json.dumps({g: (gates.get(g) or {}).get('status') for g in req}))
    if blocked is not None:
        return blocked.rc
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
    if "D" in c.pin["gates"]["required"] and not re.match(r"^[0-9a-f]{7,40}$", str((r.get("router") or {}).get("commit") or "")):
        why.append("no router commit bound to gate D")
    if "D" in c.pin["gates"]["required"]:
        rt = ((r.get("gates") or {}).get("D") or {}).get("reloadTimeoutSec")
        pinned = c.pin.get("restore", {}).get("reloadTimeoutSec")
        if not (isinstance(rt, int) and not isinstance(rt, bool) and isinstance(pinned, int) and RELOAD_MIN_SEC < rt <= pinned):
            why.append(f"gate D reloadTimeoutSec {rt!r} is not within ({RELOAD_MIN_SEC}, pin {pinned}] s")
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


def _state(bdir, phase, **extra):
    tmp = os.path.join(bdir, "state.json.tmp")
    with open(tmp, "w") as f:
        json.dump({"phase": phase, "at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), **extra}, f)
    os.replace(tmp, os.path.join(bdir, "state.json"))


def _backups(rb):
    root = rb["backupRoot"]
    if not os.path.isdir(root):
        return []
    return sorted(d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "manifest.json")))


def _signals(handler):
    old = {}
    for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        try:
            old[s] = signal.signal(s, handler)
        except (ValueError, OSError):  # not the main thread (tests)
            pass
    return old


def _restore_signals(old):
    for s, h in old.items():
        try:
            signal.signal(s, h)
        except (ValueError, OSError):
            pass


def _ignore_signals(old):
    for s in old:
        try:
            signal.signal(s, signal.SIG_IGN)
        except (ValueError, OSError):
            pass


def _raise_interrupted(signum, _frame):
    raise Interrupted(f"signal {signum}")


def _runs(rb):
    """Promote run dirs (any content), oldest first; pre-rollback snapshots are not runs."""
    root = rb["backupRoot"]
    if not os.path.isdir(root):
        return []
    return sorted(d for d in os.listdir(root) if RUN_ID_RE.match(d) and os.path.isdir(os.path.join(root, d)))


def promote(c):
    """Exit codes: PROMOTE_RC. Every refusal before the stop returns 'refused' (6) or 'blackout' (3), so an exit 1 can
    only be an uncaught crash, which the shell answers with `recover --run-id` (N1)."""
    rb, comp = c.pin["rollback"], c.pin["compose"]
    if c.unresolved():
        log(f"REFUSE: unresolved resident preset on {c.unresolved()}")
        return PROMOTE_RC["refused"]
    for p, want in ((rb["compose"], rb["composeSha256"]), (rb["modelsIni"], rb["modelsIniSha256"])):
        if not os.path.exists(p) or sha256_file(p) != want:
            log(f"REFUSE: {p} drifted from the pin ({want[:12]}); re-pin before promoting")
            return PROMOTE_RC["refused"]
    try:
        c.guard("promote-preflight", lease="promote", loader=True)
    except Blocked as e:
        log(f"REFUSE: {e}")
        return PROMOTE_RC["blackout"] if e.kind == "blackout" else PROMOTE_RC["refused"]
    stamp = c.run_id or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    bdir = os.path.join(rb["backupRoot"], stamp)
    os.makedirs(bdir)
    # state.json is the first file of the run (N3): recover bound to this run (or picking the newest run dir) reads
    # "preparing" and does nothing, instead of falling back to an older run's state.json.
    _state(bdir, "preparing")
    set_log_file(os.path.join(bdir, "promote.log"))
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
    _state(bdir, "installed")
    files = sum((["-f", x] for x in rb["composeFiles"]), [])
    svcs = [c.lanes[ln]["service"] for ln in c.served()]
    old = _signals(_raise_interrupted)
    began = False
    try:
        c.guard("promote-stop", lease="promote", loader=True)
        began = True
        _state(bdir, "stopping")
        c.dk("compose", "-p", comp["project"], *files, "stop", rb["service"])
        _state(bdir, "starting")
        c.guard("promote-up", lease="promote", loader=True)
        c.dk("compose", "-p", comp["project"], "-f", comp["liveTarget"], "up", "-d", *svcs)
        bad = [ln for ln in c.served() if not wait_health(c.lanes[ln]["url"], 300)]
        if bad:
            raise RuntimeError(f"lanes {bad} not healthy within 300 s")
        c.require_loader_quiesced()
        doc, r = c.inspect(rb["container"])
        if doc is None:
            raise RuntimeError(f"cannot read the state of {rb['container']} after the lanes came up (rc {r.returncode})")
        if doc["State"].get("Running"):
            raise RuntimeError(f"{rb['container']} is running again next to the lanes (model-loader or restart policy)")
        _state(bdir, "promoted")
        log(f"PROMOTED: lanes {c.served()} healthy; backup {bdir}. Keep {c.pin['modelLoader']['container']} paused or "
            "repointed at the lanes; resuming it unchanged would restart the single container.")
        return PROMOTE_RC["ok"]
    except BaseException as e:  # noqa: B902 - any failure after the stop must bring the single container back
        if not began:
            log(f"REFUSE: {e}; nothing stopped, live {rb['container']} untouched")
            try:
                _state(bdir, "refused", reason=str(e))
            except OSError:
                pass
            kind = getattr(e, "kind", None)
            return PROMOTE_RC["blackout"] if kind == "blackout" else PROMOTE_RC["refused"]
        _ignore_signals(old)  # let the recovery finish
        log(f"PROMOTE FAILED after stopping {rb['container']}: {type(e).__name__}: {e}; rolling back")
        return PROMOTE_RC["rolled_back"] if recover_live(c, bdir, str(e)) else PROMOTE_RC["rollback_failed"]
    finally:
        _restore_signals(old)


def recover_live(c, bdir, reason):
    rb = c.pin["rollback"]
    try:
        ok = rollback(c, auto=True) == 0
    except Exception as e:  # last ditch: the single container must not stay down
        log(f"ALERT: auto-rollback raised {e}; last-ditch compose up of {rb['service']}")
        files = sum((["-f", x] for x in rb["composeFiles"]), [])
        try:
            c.dk("compose", "-p", c.pin["compose"]["project"], *files, "up", "-d", rb["service"], check=False)
            ok = wait_health("http://" + c.pin["facade"]["public"], 300)
        except Exception as e2:
            log(f"ALERT: last-ditch start failed: {e2}")
            ok = False
    try:
        _state(bdir, "rolled-back" if ok else "rollback-failed", reason=reason)
    except OSError as e:  # e.g. ENOSPC: the container state matters more than the record
        log(f"WARN: could not record the rollback state in {bdir}: {e}")
    if not ok:
        log(f"ALERT: {rb['container']} is not healthy after the auto-rollback; run --rollback --confirm and check by hand")
    return ok


def rollback(c, auto=False):
    """Stop the lanes, restore compose.b50.yaml + models.ini (snapshotting the current files first), start the single container.
    Manual: refuses, changing nothing, when no promote backup exists or a needed backup file is missing or wrong.
    auto (promote recovery): restores what it safely can and always starts the single container."""
    rb, comp = c.pin["rollback"], c.pin["compose"]
    pinned = ((rb["compose"], rb["composeSha256"]), (rb["modelsIni"], rb["modelsIniSha256"]))
    drift = [(p, w) for p, w in pinned if not os.path.exists(p) or sha256_file(p) != w]
    dirs, restores, why = _backups(rb), [], None
    if not dirs:
        why = f"no promote backup (*/manifest.json) under {rb['backupRoot']}"
    else:
        bdir = os.path.join(rb["backupRoot"], dirs[-1])
        for p, want in drift:
            src = os.path.join(bdir, os.path.basename(p))
            if not os.path.isfile(src):
                why = f"backup {src} is missing"
                break
            if sha256_file(src) != want:
                why = f"backup {src} does not match the pinned sha256 {want[:12]}"
                break
            restores.append((p, src))
    if why:
        if not auto:
            log(f"REFUSE: rollback: {why}; nothing changed (restore by hand)")
            return 1
        log(f"ALERT: auto-rollback: {why}; starting the single container with the files as they are")
        restores = []
    if os.path.exists(comp["liveTarget"]):
        svcs = [c.lanes[ln]["service"] for ln in c.served()]
        c.dk("compose", "-p", comp["project"], "-f", comp["liveTarget"], "rm", "-s", "-f", *svcs, check=False)
    if restores:
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        snap = os.path.join(rb["backupRoot"], f"pre-rollback-{stamp}")
        os.makedirs(snap, exist_ok=True)
        saved = {}
        for p, _ in restores:
            if os.path.exists(p):
                shutil.copy2(p, snap)
                saved[p] = sha256_file(p)
            else:
                saved[p] = None
        with open(os.path.join(snap, "snapshot.json"), "w") as f:
            json.dump({"createdAt": stamp, "reason": "files as found before rollback", "files": saved}, f, indent=2)
        log(f"saved the current files to {snap} before restoring")
        for p, src in restores:
            shutil.copy2(src, p + ".ae2-tmp")
            os.replace(p + ".ae2-tmp", p)
            log(f"restored {p} from {os.path.dirname(src)}")
    files = sum((["-f", x] for x in rb["composeFiles"]), [])
    c.dk("compose", "-p", comp["project"], *files, "up", "-d", rb["service"])
    url = "http://" + c.pin["facade"]["public"]
    ok = wait_health(url, 300)
    log(f"ROLLBACK {'done' if ok else 'started but not healthy within 300 s'}: single container {rb['container']} via {url}")
    return 0 if ok else 1


def recover(c):
    """Abnormal promote exit: roll back when the run's state shows the stop had begun and was not resolved.
    Bound to c.run_id when given (the shell passes the id it gave promote); otherwise the newest run dir, whatever it
    holds, so an incomplete newer run never falls back to an older run's state.json (N3)."""
    rb = c.pin["rollback"]
    if c.run_id:
        bdir = os.path.join(rb["backupRoot"], c.run_id)
        if not os.path.isdir(bdir):
            log(f"recover: run {c.run_id} made no backup dir; nothing was stopped, nothing to do")
            return 0
    else:
        runs = _runs(rb)
        if not runs:
            log("recover: no promote run; nothing to do")
            return 0
        bdir = os.path.join(rb["backupRoot"], runs[-1])
    set_log_file(os.path.join(bdir, "promote.log"))
    try:
        with open(os.path.join(bdir, "state.json")) as f:
            phase = json.load(f).get("phase")
    except (OSError, ValueError):
        phase = None
    if phase in ("stopping", "starting"):
        log(f"recover: {bdir} stopped in phase {phase}; rolling back")
        return 0 if recover_live(c, bdir, f"recover after phase {phase}") else 5
    log(f"recover: {bdir} phase {phase}; nothing to do")
    return 0


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pin", default=os.path.join(here, "LLAMA_PIN.json"))
    ap.add_argument("--root", default=os.path.dirname(here))
    ap.add_argument("--gate-dir", default=os.path.expanduser(os.environ.get("AE_GATE_DIR", "~/noevia-work/agents/gate/ae2-lanes")))
    ap.add_argument("--allow-test-clock", action="store_true", help="tests only: honour AE_NOW_UTC")
    ap.add_argument("--force-override-blocked", action="store_true", help="owner's word only: continue inside the blackout")
    ap.add_argument("--run-id", help="promote/recover: the run's backup dir name (YYYYMMDDTHHMMSSZ[-N]); the shell sets it")
    ap.add_argument("cmd", choices=["blackout", "plan", "unresolved", "facade-ready", "receipt-verify", "staging-run",
                                    "staging-down", "promote", "rollback", "recover"])
    ap.add_argument("arg", nargs="?")
    a = ap.parse_args(argv)
    if a.run_id is not None and not RUN_ID_RE.match(a.run_id):
        log(f"REFUSE: --run-id {a.run_id!r}: want YYYYMMDDTHHMMSSZ[-N]")
        return 2
    c = Ctx(a.pin, a.root, allow_test_clock=a.allow_test_clock, force=a.force_override_blocked, run_id=a.run_id)
    if a.cmd in ("staging-run", "promote") and c.test_clock_in_use():
        log(f"REFUSE: {a.cmd} uses the system clock only; unset AE_NOW_UTC and drop --allow-test-clock (tests only)")
        return 2
    if a.cmd == "blackout":
        try:
            inside, hhmm, _ = c.blackout_state()
        except ClockError as e:
            log(f"blackout check: {e}")
            return 2
        log(f"UTC {hhmm} {'INSIDE' if inside else 'outside'} blackout {'-'.join(c.pin['staging']['blackoutUtc'])}Z")
        return 3 if inside else 0
    if a.cmd == "plan":
        st = c.pin["staging"]
        print(json.dumps({"stagingProject": st["project"], "stagingLanes": st["lanes"], "baseline": st["baselineUrl"],
                          "liveLanes": {ln: c.lanes[ln].get("url") for ln in c.lanes}, "liveProject": c.pin["compose"]["project"],
                          "facadeReady": c.pin["facade"]["ready"], "unresolvedResidents": c.unresolved(),
                          "boxPreset": c.box_preset(), "reloadTimeoutSec": c.reload_timeout(),
                          "maintenanceLease": c.pin["maintenance"]["leaseFile"], "modelLoader": c.pin["modelLoader"]["container"],
                          "shas": c.shas()}, indent=2))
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
        try:
            return rollback(c)
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as e:
            log(f"ROLLBACK FAILED: {e}")
            return 1
    if a.cmd == "recover":
        return recover(c)
    return 2


if __name__ == "__main__":
    sys.exit(main())
