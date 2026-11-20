#!/usr/bin/env python3
"""Engine view: read-only live page for the 2x Arc Pro B50 research engine. Standard library only.
Binds 127.0.0.1:18771. Never touches noevia-* or cowork-* containers; only GETs eval-srv-* llama-server ports."""
import glob, json, os, re, subprocess, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.expanduser("~/noevia-work")
EVALQ = f"{HOME}/evals/logs/evalq.log"
RUNNING = f"{HOME}/evals/running"
HOST, PORT = "127.0.0.1", 18771
CARDS = {"gpu0": "card0", "gpu1": "card1"}
_lock = threading.Lock()
_prev = {}      # previous counters for rate maths
_last_known = {}  # last live eval-srv snapshot, for the "idle" view


def rd(path, default=None):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def num(path, scale=1.0):
    v = rd(path)
    try:
        return float(v) / scale
    except (TypeError, ValueError):
        return None


def gpu_info(name, card):
    dev = f"/sys/class/drm/{card}/device"
    out = {"name": name, "vendor_device": f"{rd(dev + '/vendor')}:{rd(dev + '/device')}", "driver": os.path.basename(os.path.realpath(dev + "/driver"))}
    # total VRAM = the large PCI BAR (16 GiB on the B50); real number, no privileges needed
    best = 0
    try:
        for line in open(dev + "/resource"):
            a, b, _ = line.split()
            a, b = int(a, 16), int(b, 16)
            if b > a:
                best = max(best, (b - a + 1) // 1048576)
    except OSError:
        pass
    out["vram_total_mib"] = best or None
    out["vram_used_mib"] = None  # xe exposes no unprivileged VRAM-used counter (debugfs/xpu-smi not available)
    hw = glob.glob(dev + "/hwmon/hwmon*")
    temps, power = {}, None
    if hw:
        h = hw[0]
        for lab in glob.glob(h + "/temp*_label"):
            t = num(lab.replace("_label", "_input"), 1000)
            if t is not None:
                temps[rd(lab)] = t
        e = num(h + "/energy1_input")  # card energy, microjoules
        now = time.time()
        k = name + ":e"
        p = _prev.get(k)
        if e is not None:
            if p and now - p[0] > 0.3 and e >= p[1]:
                power = (e - p[1]) / 1e6 / (now - p[0])
            if not p or now - p[0] > 0.3:
                _prev[k] = (now, e)
        out["power_cap_w"] = num(h + "/power1_cap", 1e6)
    if power is None:
        power = _prev.get(name + ":pv")
    else:
        _prev[name + ":pv"] = power
    out["temp_c"] = temps.get("pkg")
    out["temp_vram_c"] = temps.get("vram")
    out["power_w"] = round(power, 1) if power is not None else None
    # utilisation proxy: 1 - RC6 idle residency delta (gt0)
    idle = num(dev + "/tile0/gt0/gtidle/idle_residency_ms")
    now = time.time()
    util = None
    k = name + ":i"
    if idle is not None:
        p = _prev.get(k)
        if p and now - p[0] > 0.3:
            util = max(0.0, min(100.0, 100.0 * (1 - (idle - p[1]) / ((now - p[0]) * 1000))))
        if not p or now - p[0] > 0.3:
            _prev[k] = (now, idle)
    if util is None:
        util = _prev.get(name + ":uv")
    else:
        _prev[name + ":uv"] = util
    out["util_pct"] = round(util, 0) if util is not None else None
    out["pcie"] = {"speed": rd(dev + "/current_link_speed"), "width": rd(dev + "/current_link_width"),
                   "max_speed": rd(dev + "/max_link_speed"), "max_width": rd(dev + "/max_link_width")}
    out["freq_mhz"] = num(dev + "/tile0/gt0/freq0/act_freq")
    return out


def meminfo():
    d = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":", 1)
        d[k] = int(v.split()[0]) // 1024
    return {"total_mib": d["MemTotal"], "available_mib": d["MemAvailable"], "used_mib": d["MemTotal"] - d["MemAvailable"],
            "cached_mib": d.get("Cached", 0)}


def cpu_disk():
    """CPU % and disk read MB/s from /proc deltas (whole machine)."""
    now = time.time()
    f = open("/proc/stat").readline().split()[1:]
    vals = list(map(int, f)); idle = vals[3] + vals[4]; tot = sum(vals)
    sect = 0
    for line in open("/proc/diskstats"):
        p = line.split()
        if re.fullmatch(r"(nvme\d+n\d+|sd[a-z]+|vd[a-z]+)", p[2]):
            sect += int(p[5])
    p = _prev.get("cpu")
    cpu = rd_mb = None
    if p and now - p[0] > 0.3:
        if tot > p[2]:
            cpu = round(100 * (1 - (idle - p[1]) / (tot - p[2])), 1)
        rd_mb = round((sect - p[3]) * 512 / 1e6 / (now - p[0]), 1)
    if not p or now - p[0] > 0.3:
        _prev["cpu"] = (now, idle, tot, sect)
    if cpu is None:
        cpu, rd_mb = _prev.get("cpuv", (None, None))
    else:
        _prev["cpuv"] = (cpu, rd_mb)
    model = ""
    for l in open("/proc/cpuinfo"):
        if l.startswith("model name"):
            model = l.split(":", 1)[1].strip(); break
    return {"cpu_pct": cpu, "disk_read_mbs": rd_mb, "cpu_model": model, "ncpu": os.cpu_count(), "load1": os.getloadavg()[0]}


def sh(args, t=5):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=t).stdout
    except Exception:
        return ""


def get(url, t=2):
    try:
        with urllib.request.urlopen(url, timeout=t) as r:
            return r.read(2_000_000).decode("utf-8", "replace")
    except Exception:
        return None


def prom(text):
    d = {}
    for line in (text or "").splitlines():
        if line and not line.startswith("#"):
            p = line.split()
            if len(p) == 2:
                try:
                    d[p[0].replace("llamacpp:", "")] = float(p[1])
                except ValueError:
                    pass
    return d


def eval_servers():
    out = []
    for line in sh(["docker", "ps", "--format", "{{.Names}}|{{.Ports}}"]).splitlines():
        name, _, ports = line.partition("|")
        if not name.startswith("eval-srv"):   # hard filter: never noevia-*, cowork-*, anything else
            continue
        m = re.search(r"127\.0\.0\.1:(\d+)->8080", ports) or re.search(r":(\d+)->8080", ports)
        s = {"container": name, "conf": name[len("eval-srv-"):], "port": int(m.group(1)) if m else None, "metrics": None}
        if s["port"]:
            base = f"http://127.0.0.1:{s['port']}"
            mt = prom(get(base + "/metrics"))
            sl = get(base + "/slots")
            try:
                slots = json.loads(sl) if sl else None
            except ValueError:
                slots = None
            now = time.time()
            if mt:
                pv = _prev.get(name)
                dec = pre = None
                if pv:
                    dt = mt.get("tokens_predicted_seconds_total", 0) - pv["ps"]
                    if dt > 0:
                        dec = (mt.get("tokens_predicted_total", 0) - pv["pt"]) / dt
                    dp = mt.get("prompt_seconds_total", 0) - pv["pps"]
                    if dp > 0:
                        pre = (mt.get("prompt_tokens_total", 0) - pv["ppt"]) / dp
                    dd = mt.get("spec_decode_num_draft_tokens_total", 0) - pv["dr"]
                    da = mt.get("spec_decode_num_accepted_tokens_total", 0) - pv["ac"]
                    s["draft_accept_recent_pct"] = round(100 * da / dd, 1) if dd > 0 else None
                _prev[name] = {"ps": mt.get("tokens_predicted_seconds_total", 0), "pt": mt.get("tokens_predicted_total", 0),
                               "pps": mt.get("prompt_seconds_total", 0), "ppt": mt.get("prompt_tokens_total", 0),
                               "dr": mt.get("spec_decode_num_draft_tokens_total", 0), "ac": mt.get("spec_decode_num_accepted_tokens_total", 0)}
                dr, ac = mt.get("spec_decode_num_draft_tokens_total"), mt.get("spec_decode_num_accepted_tokens_total")
                tp, tps = mt.get("tokens_predicted_total", 0), mt.get("tokens_predicted_seconds_total", 0)
                pp, pps = mt.get("prompt_tokens_total", 0), mt.get("prompt_seconds_total", 0)
                s["metrics"] = {
                    "decode_tps": round(dec, 2) if dec is not None else None,
                    "prefill_tps": round(pre, 1) if pre is not None else None,
                    "decode_tps_avg": round(tp / tps, 2) if tps > 0 else None,
                    "prefill_tps_avg": round(pp / pps, 1) if pps > 0 else None,
                    "gauge_decode_tps": mt.get("predicted_tokens_seconds"), "gauge_prefill_tps": mt.get("prompt_tokens_seconds"),
                    "draft_total": dr, "draft_accepted": ac,
                    "draft_accept_pct": round(100 * ac / dr, 1) if dr else None,
                    "busy": mt.get("requests_processing"), "deferred": mt.get("requests_deferred"),
                    "tokens_predicted_total": tp, "prompt_tokens_total": pp, "n_tokens_max": mt.get("n_tokens_max"),
                }
            if isinstance(slots, list):
                s["slots_total"] = len(slots)
                s["slots_busy"] = sum(1 for x in slots if x.get("is_processing"))
                s["n_ctx"] = slots[0].get("n_ctx") if slots else None
                s["slot_list"] = [{"id": x.get("id"), "busy": bool(x.get("is_processing")), "n_ctx": x.get("n_ctx"),
                                   "n_prompt": x.get("n_prompt_tokens"), "n_decoded": (x.get("next_token") or [{}])[0].get("n_decoded")} for x in slots]
        s["log"] = _logs(name)
        s["requests"] = _requests(name, s)
        out.append(s)
    return out


_lc = {}
_req = {}   # name -> {"start": counters at busy start or None, "done": [...]}


def _requests(name, s):
    """Per-request token counts: a request = busy period; deltas of the cumulative counters between busy start and idle."""
    m = s.get("metrics")
    st = _req.setdefault(name, {"start": None, "done": []})
    if m:
        cur = (m["prompt_tokens_total"], m["tokens_predicted_total"])
        if (s.get("slots_busy") or 0) > 0 and st["start"] is None:
            st["start"] = _prev.get(name + ":c", cur)
        elif not s.get("slots_busy") and st["start"] is not None:
            p, o = cur[0] - st["start"][0], cur[1] - st["start"][1]
            if p + o > 0:
                st["done"].append({"prompt": int(p), "output": int(o), "at": time.time()})
            st["start"] = None
            del st["done"][:-12]
        _prev[name + ":c"] = cur
    return st["done"]


def _logs(name):
    c = _lc.get(name)
    if c and time.time() - c[0] < 3:
        return c[1]
    r = subprocess.run(["docker", "logs", "--tail", "40", name], capture_output=True, text=True, timeout=6)
    lines = (r.stdout + r.stderr).splitlines()[-40:]
    _lc[name] = (time.time(), lines)
    return lines


_hbc = [0, {}]


def hb_gpu0():
    if time.time() - _hbc[0] < 15:
        return _hbc[1]
    _hbc[1] = _hb_gpu0()
    _hbc[0] = time.time()
    return _hbc[1]


def _hb_gpu0():
    """Latest GPU0 numbers from the ladder guard heartbeat in the running job log (real, but a few minutes old)."""
    res = {}
    logs = sorted(glob.glob(f"{HOME}/evals/logs/*.log"), key=os.path.getmtime, reverse=True)[:6]
    for p in logs:
        if p.endswith("evalq.log"):
            continue
        try:
            tail = open(p, errors="replace").read()[-6000:]
        except OSError:
            continue
        try:
            full = open(p, errors="replace").read()
        except OSError:
            continue
        free = re.findall(r"^(\S+) \[gpu2 \w+ \S+\] production healthy .*?GPU0 free (\d+) MiB; research", full, re.M)
        mine = re.findall(r"^(\S+) \[gpu2 heartbeat\] mine_gpu0=(\d+)MiB", tail, re.M)
        if free and "free" not in res:
            res["free"] = {"at": free[-1][0], "mib": int(free[-1][1])}
        if mine and "mine" not in res:
            res["mine"] = {"at": mine[-1][0], "mib": int(mine[-1][1])}
        if len(res) == 2:
            break
    return res


def evalq_rows(n=14):
    try:
        lines = open(EVALQ, errors="replace").read().splitlines()[-1500:]
    except OSError:
        return []
    rows = []
    for l in lines:
        m = re.match(r"(\S+) \[evalq\] DONE (\S+) rc=(\d+) (\d+)s", l)
        if m:
            rows.append({"at": m.group(1), "job": m.group(2), "rc": int(m.group(3)), "secs": int(m.group(4))})
    return rows[-n:][::-1]


def running_jobs():
    return [os.path.basename(p)[:-4] for p in glob.glob(RUNNING + "/*.job")]


def live():
    with _lock:
        gpus = [gpu_info(n, c) for n, c in CARDS.items()]
        servers = eval_servers()
        mem = meminfo()
        hb = hb_gpu0()
        data = {"sys": cpu_disk(), "ts": time.time(), "gpus": gpus, "ram": mem, "servers": servers, "gpu0_heartbeat": hb,
                "running_jobs": running_jobs(), "recent": evalq_rows(), "idle": not servers}
        # production's GPU0 share, derived: total - free(heartbeat) - research's own (heartbeat)
        g0 = gpus[0]
        if g0["vram_total_mib"] and "free" in hb:
            mine = hb.get("mine", {}).get("mib", 0) if servers else 0
            g0["production_mib"] = g0["vram_total_mib"] - hb["free"]["mib"]
            g0["vram_used_mib"] = g0["production_mib"] + mine
            g0["vram_source"] = f"production = total - GPU0 free measured by the ladder guard before the job ({hb['free']['at']}); research = guard heartbeat"
        if servers:
            _last_known.clear()
            _last_known.update({"conf": servers[0]["conf"], "at": data["ts"]})
        data["last_known"] = dict(_last_known)
        data["evalq_log"] = evalq_tail()
        _hist.append({"ts": data["ts"], "gpus": [{"util": g["util_pct"], "power": g["power_w"], "temp": g["temp_c"]} for g in gpus],
                      "cpu": data["sys"]["cpu_pct"], "ram": mem["used_mib"], "disk": data["sys"]["disk_read_mbs"],
                      "tps": [x["metrics"]["decode_tps"] if x["metrics"] else None for x in servers[:1]],
                      "pps": [x["metrics"]["prefill_tps"] if x["metrics"] else None for x in servers[:1]],
                      "ctx": [x["metrics"].get("n_tokens_max") if x["metrics"] else None for x in servers[:1]]})
        del _hist[:-300]
        data["history_len"] = len(_hist)
        return data


_hist = []


def evalq_tail(n=8):
    try:
        return open(EVALQ, errors="replace").read().splitlines()[-n:]
    except OSError:
        return []


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        host = (self.headers.get("Host") or "").split(":")[0]
        if host not in ("127.0.0.1", "localhost"):   # DNS-rebinding guard
            return self._send(403, b"forbidden", "text/plain")
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            return self._send(200, open(os.path.join(HERE, "index.html"), "rb").read(), "text/html; charset=utf-8")
        if path == "/api/live":
            return self._send(200, json.dumps(live()).encode(), "application/json")
        if path == "/api/history":
            return self._send(200, json.dumps(_hist).encode(), "application/json")
        if path == "/api/placement":
            try:
                return self._send(200, open(os.path.join(HERE, "placement.json"), "rb").read(), "application/json")
            except OSError:
                return self._send(404, b"{}", "application/json")
        self._send(404, b"not found", "text/plain")

    do_POST = do_PUT = do_DELETE = lambda self: self._send(405, b"read-only", "text/plain")


if __name__ == "__main__":
    srv = ThreadingHTTPServer((HOST, PORT), H)
    print(f"engine view on http://{HOST}:{PORT}", flush=True)
    srv.serve_forever()
