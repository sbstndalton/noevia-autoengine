#!/usr/bin/env python3
"""Production KV flip for noevia-inference-llama-1 (b50-cutover, manager li104 GO): compose command only,
`--no-kv-offload` -> `--kv-offload --cache-type-k f16 --cache-type-v f16`. models.ini, image, ports, binds and every other
container stay untouched. The router overlays its CLI on every models.ini preset (b11610 server-models.cpp:746), so this
is an all-models change by construction (measured: state/e4bprod, state/e4bprod2, state/otherprod).

  python3 tools/prod_kvflip.py check       # read-only: idle check + compose hash == running label + the planned diff
  python3 tools/prod_kvflip.py apply       # check, backup, edit, `compose up -d --no-deps llama`, health <= 180 s else auto-rollback
  python3 tools/prod_kvflip.py rollback    # ONE COMMAND: restore the backup compose.models.yaml + up -d --no-deps llama
  python3 tools/prod_kvflip.py verify before|after   # synthetic QA requests to production (E4B): spawn args + TTFT/decode/prefill
                                           # (a fresh `verify before` lets the idle check ignore our own QA requests)

Only the compose `llama` service is (re)created. Never prints .env values (hashes and the llama command only).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request

DIR = "/srv/noevia-inference"
FILES = ["compose.yaml", "compose.models.yaml", "compose.extra.json"]
TARGET = os.path.join(DIR, "compose.models.yaml")
BACKUP = os.path.join(DIR, "compose.models.yaml.bak-before-b50-kvflip")
CONTAINER = "noevia-inference-llama-1"
PROD = "http://10.69.0.133:18000"
OLD = "--no-kv-offload,"
NEW = "--kv-offload, --cache-type-k, f16, --cache-type-v, f16,"
SERVICES = ["llama", "model-loader", "embed", "laya", "kev", "rerank", "docling", "ocr"]
LOG = os.path.expanduser("~/noevia-work/agents/b50-cutover-files/kvflip.log")
VERIFY = os.path.expanduser("~/noevia-work/agents/b50-cutover-files/verify-{}.json")
E4B = "gemma-4-E4B-it-qat-UD-Q4_K_XL"


def log(s: str) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {s}"
    print(line, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def sh(argv, timeout=300):
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout)


def compose(*args, timeout=300):
    return sh(["docker", "compose", "-p", "noevia-inference", "--project-directory", DIR]
              + [x for f in FILES for x in ("-f", os.path.join(DIR, f))] + list(args), timeout=timeout)


def hashes() -> dict:
    out = {}
    for s in SERVICES:
        r = compose("config", "--hash", s)
        if r.returncode == 0 and r.stdout.strip():
            out[s] = r.stdout.split()[-1]
    return out


def label(name: str) -> str:
    return sh(["docker", "inspect", "-f", '{{index .Config.Labels "com.docker.compose.config-hash"}}', name]).stdout.strip()


def flipped(text: str) -> str:
    if text.count(OLD) != 1:
        raise SystemExit(f"expected exactly one '{OLD}' in {TARGET}, found {text.count(OLD)}: refusing")
    return text.replace(OLD, NEW)


def running_cmd() -> list[str]:
    return json.loads(sh(["docker", "inspect", "-f", "{{json .Config.Cmd}}", CONTAINER]).stdout or "[]")


def get(path: str, timeout=10) -> dict:
    with urllib.request.urlopen(PROD + path, timeout=timeout) as r:
        return json.loads(r.read())


def idle_check(minutes: int = 10, own_since: int | None = None) -> list[str]:
    """Problems that block a swap: a model loaded or loading, or any proxied request in the last `minutes`.
    own_since (epoch s, from `verify before`): requests after it are ours (QA), so look at the `minutes` before it and
    allow E4B (our measurement) to be loaded."""
    bad = []
    try:
        for m in get("/models").get("data", []):
            st = (m.get("status") or {}).get("value")
            if st not in ("unloaded", "sleeping", None) and not (own_since and m.get("id") == E4B):
                bad.append(f"model {m.get('id')} is {st}")
    except Exception as e:  # noqa: BLE001
        bad.append(f"/models failed: {e}")
    if own_since:
        lg = sh(["docker", "logs", "--since", str(own_since - 60 * minutes), "--until", str(own_since), CONTAINER], timeout=60)
    else:
        lg = sh(["docker", "logs", "--since", f"{minutes}m", CONTAINER], timeout=60)
    n = sum(1 for l in (lg.stdout + lg.stderr).splitlines() if "proxying request" in l)
    if n:
        bad.append(f"{n} proxied requests in the last {minutes} min")
    return bad


def own_since() -> int | None:
    try:
        d = json.load(open(VERIFY.format("before")))
        return int(d["t_start"]) if time.time() - d["t_end"] < 900 else None    # only a fresh before-measure counts
    except (OSError, ValueError, KeyError):
        return None


def check() -> int:
    probs = []
    h = hashes()
    if h.get("llama") != label(CONTAINER):
        probs.append(f"compose hash {h.get('llama')} != running label {label(CONTAINER)} (compose drift: stop)")
    for s, v in h.items():
        if s != "llama" and label(f"noevia-inference-{s}-1") not in ("", v):
            log(f"note: {s} already differs from its compose hash (not ours, untouched by --no-deps)")
    text = open(TARGET).read()
    if os.path.exists(BACKUP):
        log(f"note: backup {BACKUP} exists")
    if OLD in text:
        flipped(text)
        log(f"planned: '{OLD}' -> '{NEW}' in {TARGET}")
    elif NEW in text:
        log("compose already flipped")
    own = own_since()
    if own:
        log(f"idle check looks at the 10 min before our QA measurement ({time.strftime('%H:%M:%SZ', time.gmtime(own))})")
    probs += [f"busy: {b}" for b in idle_check(own_since=own)]
    log(f"running Cmd: {running_cmd()}")
    for p in probs:
        log(f"CHECK FAIL: {p}")
    log("CHECK " + ("PASS" if not probs else "FAIL"))
    return 0 if not probs else 1


def wait_healthy(deadline_s: int = 180) -> bool:
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        st = sh(["docker", "inspect", "-f", "{{.State.Status}} {{if .State.Health}}{{.State.Health.Status}}{{end}}", CONTAINER]).stdout.split()
        try:
            ok = get("/health", timeout=5).get("status") == "ok"
        except Exception:  # noqa: BLE001
            ok = False
        if st[:1] == ["running"] and ok:
            log(f"healthy after {time.time() - t0:.0f} s ({' '.join(st)})")
            return True
        time.sleep(3)
    return False


def up() -> bool:
    r = compose("up", "-d", "--no-deps", "llama", timeout=600)
    log(f"compose up rc={r.returncode} {(r.stderr or '').strip()[-300:]}")
    return r.returncode == 0


def rollback() -> int:
    if not os.path.exists(BACKUP):
        log("ROLLBACK: no backup file; nothing to restore")
        return 1
    shutil.copy2(BACKUP, TARGET)
    log("ROLLBACK: restored compose.models.yaml from backup")
    ok = up() and wait_healthy(300)
    cmd = running_cmd()
    log(f"ROLLBACK {'OK' if ok and '--no-kv-offload' in cmd else 'FAILED'}: Cmd {cmd}; label {label(CONTAINER)} hash {hashes().get('llama')}")
    return 0 if ok else 1


def apply() -> int:
    if check():
        log("APPLY refused: check failed")
        return 1
    before = hashes()
    text = open(TARGET).read()
    new = flipped(text)
    if not os.path.exists(BACKUP):
        shutil.copy2(TARGET, BACKUP)
    with open(TARGET, "w") as f:
        f.write(new)
    after = hashes()
    changed = [s for s in before if before[s] != after.get(s)]
    if changed != ["llama"]:
        log(f"APPLY abort: hashes changed for {changed} (want only llama); restoring the file")
        shutil.copy2(BACKUP, TARGET)
        return 1
    log(f"edited compose.models.yaml; llama hash {before['llama'][:12]} -> {after['llama'][:12]}")
    if not (up() and wait_healthy(180)):
        log("APPLY: not healthy within 180 s -> automatic rollback")
        rollback()
        return 2
    cmd = running_cmd()
    if "--kv-offload" not in cmd or "--no-kv-offload" in cmd:
        log(f"APPLY: running Cmd lacks the flip {cmd} -> rollback")
        rollback()
        return 2
    log(f"APPLY OK: Cmd {cmd}")
    return 0


def stream(content: str, max_tokens: int, timeout=900, ignore_eos=False) -> dict:
    body = {"model": E4B, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0.0,
            "top_k": 1, "seed": 42, "cache_prompt": False, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}, "ignore_eos": ignore_eos}
    req = urllib.request.Request(PROD + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0, t1, tim, use = time.time(), None, {}, {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            try:
                ev = json.loads(line[5:].strip())
            except ValueError:
                continue
            tim, use = ev.get("timings") or tim, ev.get("usage") or use
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if (d.get("content") or d.get("reasoning_content")) and t1 is None:
                    t1 = time.time()
    return {"ttft_s": round(t1 - t0, 3) if t1 else None, "prompt_tokens": use.get("prompt_tokens"),
            "pp": tim.get("prompt_per_second"), "tg": tim.get("predicted_per_second")}


def verify(label: str = "after") -> int:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from ae import bench
    txt = lambda n, s: bench.synth_text(int(n / 1.3), s) + "\nIn one sentence, what is this text about?"  # noqa: E731
    t0 = time.time()
    res = {"label": label, "t_start": t0, "cmd": running_cmd()}
    cold = stream(txt(32, 11), 16)
    res["cold"] = dict(cold, total_s=round(time.time() - t0, 2))
    log(f"verify cold first request (QA synthetic): {round(time.time() - t0, 2)} s {cold}")
    lg = sh(["docker", "logs", "--since", "5m", CONTAINER], timeout=60)
    spawn = [l.split("load:", 1)[1].strip() for l in (lg.stdout + lg.stderr).splitlines() if re.search(r"srv +load: +-", l)]
    kv = [x for x in spawn if "kv-offload" in x or "cache-type" in x]
    log(f"verify spawn args (kv): {kv}")
    res.update({"ttft": {}, "kv_args": kv})
    for n in (32, 128, 1024):
        res["ttft"][n] = [stream(txt(n, 100 + 10 * n + i), 16)["ttft_s"] for i in range(3)]
    res["short"] = [stream(f"Write a long, detailed story about {t}.", 256, ignore_eos=True)["tg"] for t in ("a lighthouse keeper", "a desert caravan")]
    res["at4k"] = stream(txt(4000, 7000), 256, ignore_eos=True)
    res["at16k"] = stream(txt(16000, 7100), 128, ignore_eos=True)
    res["t_end"] = time.time()
    with open(VERIFY.format(label), "w") as f:
        json.dump(res, f)
    log(f"verify {label} numbers: {json.dumps({k: v for k, v in res.items() if k not in ('cmd',)})}")
    if label == "before":
        return 0
    ok = bool(spawn) and "--no-kv-offload" not in kv           # the renderer may omit a default-valued --kv-offload
    log("VERIFY " + ("PASS" if ok else "FAIL (spawn args still carry --no-kv-offload, or none logged)"))
    return 0 if ok else 1


def main(argv=None) -> int:
    a = argv or sys.argv[1:] or ["check"]
    if a[0] == "verify":
        return verify(a[1] if len(a) > 1 else "after")
    return {"check": check, "apply": apply, "rollback": rollback}[a[0]]()


if __name__ == "__main__":
    sys.exit(main())
