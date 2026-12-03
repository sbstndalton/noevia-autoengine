#!/usr/bin/env python3
"""Test-only stand-in for engine/ae2-gate-lib.py, used through AE_GATE_LIB by the shell-level tests in
tests/test_ae2_lanes.py. It runs the REAL gate library (main(), promote(), recover(), staging_run()) with:
  - the harness pin from AE_SHIM_PIN instead of --pin (temp rollback/backup/config paths, facade ready),
  - a fixed UTC clock (12:00, so the shell's own blackout check passes without a test clock),
  - docker answered from a JSON state file (AE_SHIM_STATE) shared by every process of one test, so the recovery
    handler (a second process) sees what promote (the first) left behind,
  - HTTP answered in process (every lane and the :18000 facade healthy; no socket is ever opened),
  - a virtual time.time()/time.sleep() so health waits end at once.
AE_SHIM_MODE picks the fault: sshdrop (at the lane `up`: wait for the test to close the pty, then SIGHUP the whole
process group, like an SSH drop), crash-recovery (lane `up` fails and the in-process recovery raises EIO, so promote
exits 1), crash-before-manifest (promote crashes before the stop), staging-kill (SIGKILL during gate A).
No docker, no network, no GPU, no live file."""
import datetime as dt
import errno
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time as real_time

ENGINE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "engine")
spec = importlib.util.spec_from_file_location("ae2_gate_lib_shim", os.path.join(ENGINE, "ae2-gate-lib.py"))
gl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gl)

STATE = os.environ["AE_SHIM_STATE"]
MODE = os.environ.get("AE_SHIM_MODE", "")
CMD = next((a for a in sys.argv[1:] if a in ("blackout", "plan", "unresolved", "facade-ready", "receipt-verify",
                                               "staging-run", "staging-down", "promote", "rollback", "recover")), "")
NOW = dt.datetime(2026, 12, 3, 12, 0, tzinfo=dt.timezone.utc)


def load():
    with open(STATE) as f:
        return json.load(f)


def save(st):
    tmp = STATE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f)
    os.replace(tmp, STATE)


def fd_block(pci, cid, mib):
    return f"drm-driver:\txe\ndrm-pdev:\t{pci}\ndrm-client-id:\t{cid}\ndrm-resident-vram0:\t{mib * 1024} KiB\n\n"


class FileDocker:
    def __init__(self, ctx):
        self.c = ctx

    def __call__(self, *args, env=None, check=True, timeout=900):
        st = load()
        st["calls"].append(" ".join(args))
        st["procs"].append(CMD)
        rc, out, err = self.respond(st, args)
        save(st)
        self.fault(args)
        if check and rc != 0:
            raise RuntimeError(f"docker {' '.join(args)} -> rc {rc}: {err}")
        return subprocess.CompletedProcess(["docker", *args], rc, out, err)

    def respond(self, st, args):
        rb, live = self.c.pin["rollback"], st["live"]
        lanes_up = "up" in args and any(self.c.lanes[ln]["service"] in args for ln in self.c.served())
        if args[0] == "image":
            return 0, "sha256:fake\n", ""
        if args[0] == "inspect":
            if args[1] == rb["container"]:
                return 0, json.dumps([{"Id": "ab" * 32, "State": live, "Config": {"Env": []}}]), ""
            if args[1] == self.c.pin["modelLoader"]["container"]:
                return 0, json.dumps([{"State": {"Status": "paused", "Running": True, "Paused": True}, "Config": {"Env": []}}]), ""
            return 1, "", f"Error: No such object: {args[1]}"
        if args[0] == "exec":
            l0, l1 = self.c.lanes["gpu0"]["pci"], self.c.lanes["gpu1"]["pci"]
            return 0, fd_block(l0, 1, 200) + fd_block(l1, 2, 150) + "AE_FDINFO_END\n", ""
        if args[0] == "compose":
            if "ps" in args:
                return 0, "cid-" + args[-1] + "\n", ""
            if "stop" in args and rb["service"] in args:
                live.update(Status="exited", Running=False)
            elif "up" in args and rb["service"] in args:
                live.update(Status="running", Running=True)
            elif lanes_up and MODE == "crash-recovery" and CMD == "promote":
                return 1, "", "port is already allocated"
        return 0, "", ""

    def fault(self, args):
        lanes_up = "up" in args and "-p" in args and self.c.pin["compose"]["project"] in args and \
            any(self.c.lanes[ln]["service"] in args for ln in self.c.served())
        if MODE == "sshdrop" and CMD == "promote" and lanes_up:
            marker = STATE + ".up"
            open(marker, "w").close()
            end = real_time.time() + 30
            while not os.path.exists(STATE + ".closed") and real_time.time() < end:
                real_time.sleep(0.05)
            os.killpg(os.getpgrp(), signal.SIGHUP)  # the SSH drop: the whole foreground group gets SIGHUP
            end = real_time.time() + 10
            while real_time.time() < end:  # the handler raises Interrupted in here
                real_time.sleep(0.05)


class World:
    def http(self, method, url, body=None, timeout=600):
        path = url.split("://", 1)[-1].split("/", 1)[-1]
        path = "/" + path if not path.startswith("/") else path
        if path.endswith("/health") or path == "/health":
            return {"status": "ok"}
        if path.endswith("/models"):
            return {"data": []}
        return {}


class FakeTime:
    t = 1_000_000.0

    def time(self):
        return self.t

    def sleep(self, s):
        self.t += s


class ShimCtx(gl.Ctx):
    def __init__(self, pin_path, root, clock=None, allow_test_clock=False, force=False, run_id=None):
        super().__init__(os.environ["AE_SHIM_PIN"], root, clock=lambda: NOW, allow_test_clock=allow_test_clock,
                         force=force, run_id=run_id)
        self.dk = FileDocker(self)


gl.Ctx = ShimCtx
gl.http = World().http
gl.time = FakeTime()

if MODE == "crash-recovery" and CMD == "promote":
    def _crash(*_a, **_k):
        raise OSError(errno.EIO, "Input/output error")  # the old unguarded log() on a dead pty, or any other crash
    gl.recover_live = _crash
if MODE == "crash-before-manifest" and CMD == "promote":
    def _crash_install(*_a, **_k):
        raise OSError(errno.ENOSPC, "No space left on device")
    gl._install = _crash_install
if MODE == "staging-kill" and CMD == "staging-run":
    def _die(*_a, **_k):
        os.kill(os.getpid(), signal.SIGKILL)  # nothing in process can catch this; the shell must tear down
    gl.gate_a = _die

if __name__ == "__main__":
    sys.exit(gl.main())
