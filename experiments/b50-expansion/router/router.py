#!/usr/bin/env python3
"""noevia-router: one OpenAI-compatible endpoint in front of several inference engines, ONE model loaded at a time.

    python3 router.py --config router.toml [--host 127.0.0.1] [--port 18090]

The request's "model" picks a [[models]] entry of the config (by name or alias). When that model is not the one
loaded, the router waits for in-flight requests to finish, stops the loaded backend (its stop command, then SIGTERM /
SIGKILL of its process group, then `docker rm -f` of its named containers until they are gone), starts the requested
one and polls its health check, then proxies the request (streamed or not) to it. Stdlib only (Python >= 3.11).

Routes: GET /health, GET /v1/models, POST /v1/* (chat/completions, completions, embeddings, ...: proxied),
GET /router/status (loaded model, swap history with timings), POST /router/unload.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
import tomllib
import urllib.parse
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOP = {"connection", "keep-alive", "proxy-connection", "transfer-encoding", "te", "trailer", "upgrade", "content-length"}


def now() -> float:
    return time.monotonic()


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


@dataclass
class Model:
    name: str
    engine: str                      # llamacpp | strata | other (informational: routing is by name)
    cmd: str                         # start command (foreground; the router owns the process)
    proxy: str                       # upstream base URL, e.g. http://127.0.0.1:18190
    health: str = "/health"
    health_expect: str = ""          # substring the health body must contain ("" = any 200)
    stop: str = ""                   # optional stop command run before signalling the process
    containers: list[str] = field(default_factory=list)   # docker containers that must be gone after a stop
    aliases: list[str] = field(default_factory=list)
    upstream_model: str = ""         # rewrite the request's "model" to this ("" = leave it)
    ready_timeout: float = 600.0
    stop_timeout: float = 60.0
    ttl: float = 0.0                 # unload after this many idle seconds (0 = never)
    env: dict = field(default_factory=dict)
    cwd: str = ""
    enabled: bool = True
    notes: str = ""
    devices: str = ""


def load_config(path: str) -> tuple[dict, dict[str, Model], dict[str, str]]:
    raw = tomllib.loads(Path(path).read_text())
    base = Path(path).resolve().parent
    rcfg = raw.get("router", {})
    defaults = raw.get("defaults", {})
    models: dict[str, Model] = {}
    names: dict[str, str] = {}
    known = set(Model.__dataclass_fields__)
    for m in raw.get("models", []):
        d = {**defaults, **m}
        bad = set(d) - known
        if bad:
            raise ValueError(f"model {d.get('name')!r}: unknown keys {sorted(bad)}")
        mod = Model(**d)
        if not mod.enabled:
            continue
        mod.cmd = mod.cmd.replace("{dir}", str(base))
        mod.stop = mod.stop.replace("{dir}", str(base))
        mod.cwd = (mod.cwd or str(base)).replace("{dir}", str(base))
        for n in [mod.name, *mod.aliases]:
            if n in names:
                raise ValueError(f"model name {n!r} used twice")
            names[n] = mod.name
        models[mod.name] = mod
    return rcfg, models, names


class Backend:
    """One running engine process."""

    def __init__(self, m: Model, logdir: Path):
        self.m = m
        self.log = open(logdir / f"backend-{m.name}.log", "ab", buffering=0)
        self.log.write(f"\n=== {utc()} start: {m.cmd}\n".encode())
        env = {**os.environ, **{k: str(v) for k, v in m.env.items()}}
        self.proc = subprocess.Popen(m.cmd, shell=True, cwd=m.cwd, env=env, stdin=subprocess.DEVNULL,
                                     stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)

    def alive(self) -> bool:
        return self.proc.poll() is None

    def healthy(self) -> bool:
        u = urllib.parse.urlsplit(self.m.proxy)
        try:
            c = http.client.HTTPConnection(u.hostname, u.port, timeout=3)
            c.request("GET", self.m.health)
            r = c.getresponse()
            body = r.read().decode("utf-8", "replace")
            c.close()
            return r.status == 200 and (self.m.health_expect in body)
        except (OSError, http.client.HTTPException):
            return False

    def wait_ready(self) -> tuple[bool, str]:
        t0 = now()
        while now() - t0 < self.m.ready_timeout:
            if not self.alive():
                return False, f"backend exited with code {self.proc.returncode} before it was ready"
            if self.healthy():
                return True, ""
            time.sleep(0.25)
        return False, f"backend not ready after {self.m.ready_timeout:.0f}s"

    def stop(self) -> dict:
        t0 = now()
        out = {"stop_cmd_rc": None}
        if self.m.stop and self.alive():
            try:
                out["stop_cmd_rc"] = subprocess.run(self.m.stop, shell=True, cwd=self.m.cwd, timeout=self.m.stop_timeout,
                                                    stdout=self.log, stderr=subprocess.STDOUT).returncode
            except subprocess.TimeoutExpired:
                out["stop_cmd_rc"] = "timeout"
        for sig, wait in ((signal.SIGTERM, self.m.stop_timeout), (signal.SIGKILL, 10)):
            if not self.alive():
                break
            try:
                os.killpg(self.proc.pid, sig)
            except ProcessLookupError:
                break
            try:
                self.proc.wait(wait)
            except subprocess.TimeoutExpired:
                pass
        try:   # the shell exited; anything else left in its process group goes too
            os.killpg(self.proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        out["containers_left"] = remove_containers(self.m.containers)
        out["stop_s"] = round(now() - t0, 2)
        self.log.write(f"=== {utc()} stopped {json.dumps(out)}\n".encode())
        self.log.close()
        return out


def remove_containers(names: list[str]) -> list[str]:
    left = []
    for n in names:
        if n.startswith("noevia-") or "inference" in n:   # production containers are never ours to remove
            continue
        for _ in range(6):
            q = subprocess.run(["docker", "ps", "-aq", "--filter", f"name=^{n}$"], capture_output=True, text=True)
            if q.returncode != 0 or not q.stdout.strip():
                break
            subprocess.run(["docker", "rm", "-f", n], capture_output=True)
            time.sleep(1)
        else:
            left.append(n)
    return left


class Router:
    def __init__(self, models: dict[str, Model], names: dict[str, str], logdir: Path):
        self.models, self.names, self.logdir = models, names, logdir
        self.cv = threading.Condition()
        self.active: Backend | None = None
        self.swapping = False
        self.inflight = 0
        self.last_used = now()
        self.history: list[dict] = []
        self.events = open(logdir / "router-events.jsonl", "a", buffering=1)

    def event(self, **kw):
        kw = {"t": utc(), **kw}
        self.events.write(json.dumps(kw) + "\n")
        self.history = (self.history + [kw])[-50:]

    def resolve(self, name: str | None) -> Model | None:
        if name in self.names:
            return self.models[self.names[name]]
        return None

    def acquire(self, m: Model) -> tuple[Backend | None, str]:
        """Blocks until model m is loaded and healthy; counts the caller as in flight. (backend, error)."""
        with self.cv:
            while True:
                cur = self.active
                if not self.swapping and cur is not None and cur.m.name == m.name:
                    if cur.alive():
                        self.inflight += 1
                        return cur, ""
                    self.event(kind="died", model=m.name, rc=cur.proc.returncode)
                    self.active = None
                    cur.log.close()
                    continue
                if not self.swapping and self.inflight == 0:
                    self.swapping = True
                    break
                self.cv.wait()
        # this thread swaps; others wait on cv
        err, be = "", None
        try:
            be, err = self._swap_to(m)
        finally:
            with self.cv:
                self.swapping = False
                if be is not None:
                    self.inflight += 1
                self.cv.notify_all()
        return be, err

    def _swap_to(self, m: Model | None) -> tuple[Backend | None, str]:
        t0 = now()
        prev = self.active
        rec = {"kind": "swap", "from": prev.m.name if prev else None, "to": m.name if m else None}
        if prev is not None:
            rec.update({f"stop_{k}": v for k, v in prev.stop().items()})
            self.active = None
        if m is None:
            rec["total_s"] = round(now() - t0, 2)
            self.event(**rec)
            return None, ""
        t1 = now()
        be = Backend(m, self.logdir)
        ok, why = be.wait_ready()
        rec["ready_s"] = round(now() - t1, 2)
        rec["total_s"] = round(now() - t0, 2)
        if not ok:
            rec["error"] = why
            rec["failed_stop"] = be.stop()
            self.event(**rec)
            return None, why
        self.active = be
        self.last_used = now()
        self.event(**rec)
        return be, ""

    def release(self):
        with self.cv:
            self.inflight -= 1
            self.last_used = now()
            self.cv.notify_all()

    def unload(self, reason: str = "request") -> dict:
        with self.cv:
            while self.swapping or self.inflight:
                self.cv.wait()
            self.swapping = True
        try:
            name = self.active.m.name if self.active else None
            if self.active:
                self._swap_to(None)
            return {"unloaded": name, "reason": reason}
        finally:
            with self.cv:
                self.swapping = False
                self.cv.notify_all()

    def ttl_loop(self):
        while True:
            time.sleep(1)
            with self.cv:
                a = self.active
                idle = a is not None and not self.swapping and self.inflight == 0 and a.m.ttl > 0 \
                    and now() - self.last_used > a.m.ttl
            if idle:
                self.unload("ttl")

    def status(self) -> dict:
        a = self.active
        return {"loaded": a.m.name if a else None, "engine": a.m.engine if a else None, "swapping": self.swapping,
                "inflight": self.inflight, "history": self.history[-20:],
                "models": [{"id": m.name, "engine": m.engine, "aliases": m.aliases, "devices": m.devices} for m in self.models.values()]}


def make_handler(router: Router):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "noevia-router/0.1"

        def log_message(self, fmt, *args):
            sys.stderr.write(f"{utc()} {self.address_string()} {fmt % args}\n")

        def _json(self, code: int, obj: dict):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _err(self, code: int, msg: str, typ: str = "invalid_request_error"):
            self._json(code, {"error": {"message": msg, "type": typ, "code": code}})

        def do_GET(self):
            p = self.path.split("?")[0].rstrip("/")
            if p == "/health":
                return self._json(200, {"status": "ok", "loaded": router.active.m.name if router.active else None})
            if p == "/v1/models":
                a = router.active
                return self._json(200, {"object": "list", "data": [
                    {"id": n, "object": "model", "owned_by": router.models[t].engine,
                     "status": {"value": "loaded" if a and a.m.name == t else "unloaded"}} for n, t in router.names.items()]})
            if p == "/router/status":
                return self._json(200, router.status())
            self._err(404, f"no route {p}")

        def do_POST(self):
            p = self.path.split("?")[0].rstrip("/")
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n else b""
            if p == "/router/unload":
                return self._json(200, router.unload())
            if not p.startswith("/v1/"):
                return self._err(404, f"no route {p}")
            try:
                req = json.loads(body or b"{}")
            except ValueError:
                return self._err(400, "body is not JSON")
            m = router.resolve(req.get("model"))
            if m is None:
                return self._err(404, f"unknown model {req.get('model')!r}; GET /v1/models lists them", "model_not_found")
            if m.upstream_model:
                req["model"] = m.upstream_model
                body = json.dumps(req).encode()
            be, why = router.acquire(m)
            if be is None:
                return self._err(503, f"{m.name}: {why}", "backend_unavailable")
            try:
                self._proxy(be.m, p, body)
            finally:
                router.release()

        def _proxy(self, m: Model, path: str, body: bytes):
            u = urllib.parse.urlsplit(m.proxy)
            c = http.client.HTTPConnection(u.hostname, u.port, timeout=3600)
            hdr = {k: v for k, v in self.headers.items() if k.lower() not in HOP | {"host"}}
            hdr["Content-Length"] = str(len(body))
            try:
                c.request("POST", (u.path.rstrip("/") + path), body=body, headers=hdr)
                r = c.getresponse()
            except (OSError, http.client.HTTPException) as e:
                return self._err(502, f"{m.name}: upstream error {e}", "backend_error")
            self.send_response(r.status)
            for k, v in r.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            length = r.getheader("Content-Length")
            if length is not None:
                self.send_header("Content-Length", length)
                self.end_headers()
                self.wfile.write(r.read())
            else:                                  # streamed (SSE): re-chunk as it arrives
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                try:
                    while True:
                        chunk = r.read1(65536)
                        if not chunk:
                            break
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass                            # client went away; closing the upstream cancels the request
            c.close()

    return H


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(Path(__file__).with_name("router.toml")))
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    ap.add_argument("--logdir")
    ap.add_argument("--preload", help="load this model at start")
    a = ap.parse_args(argv)
    rcfg, models, names = load_config(a.config)
    host = a.host or rcfg.get("host", "127.0.0.1")
    port = a.port or int(rcfg.get("port", 18090))
    if host not in ("127.0.0.1", "localhost", "::1") and not rcfg.get("allow_non_loopback"):
        sys.exit(f"refusing to bind {host}: loopback only unless [router] allow_non_loopback = true")
    logdir = Path(a.logdir or rcfg.get("logdir") or Path(a.config).resolve().parent / "logs")
    logdir.mkdir(parents=True, exist_ok=True)
    router = Router(models, names, logdir)
    srv = ThreadingHTTPServer((host, port), make_handler(router))
    srv.daemon_threads = True
    done = threading.Event()

    def shutdown(signum, _frame):
        if done.is_set():
            return
        done.set()
        sys.stderr.write(f"{utc()} signal {signum}: stopping the loaded backend\n")
        threading.Thread(target=srv.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    threading.Thread(target=router.ttl_loop, daemon=True).start()
    sys.stderr.write(f"{utc()} noevia-router on http://{host}:{port} models={list(models)}\n")
    if a.preload:
        m = router.resolve(a.preload)
        if m:
            be, why = router.acquire(m)
            if be:
                router.release()
            else:
                sys.stderr.write(f"preload failed: {why}\n")
    try:
        srv.serve_forever(poll_interval=0.5)
    finally:
        if router.active is not None:
            router.event(kind="shutdown", **{f"stop_{k}": v for k, v in router.active.stop().items()},
                         model=router.active.m.name)
            router.active = None
        srv.server_close()


if __name__ == "__main__":
    main()
