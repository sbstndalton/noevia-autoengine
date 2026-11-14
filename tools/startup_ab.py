"""Council r4 item 1 GPU check: Level Zero-only device init and the persistent driver cache (one job, <= 20 min).

  python3 tools/startup_ab.py OUT_DIR [--rounds 6] [--kcache DIR] [--skip-devices] [--skip-flashnext]

Part (a): `llama-server --list-devices` in fresh containers, interleaved, ONEAPI_DEVICE_SELECTOR unset (A) vs
level_zero:gpu (B). Per start: seconds from `docker run` to the first output line and to exit; the device lines of
every start (they must be byte-identical across all starts).
Part (b): the frozen Flash-Next config (state/live/frozen.json, as tools/live_run.py launches it) three times, each after a
C1 drop + prewarm of the whole GGUF: an emptied driver cache, the kept cache, no cache mount. Per start: seconds to
"model loaded" (server clock) and to /health, then request 1 = the 58-token prompt of the 0565 logs (synth_text(40, 900),
32 greedy tokens) with its prompt ms and wall seconds, then the same request again. Writes OUT_DIR/startup-ab.json.
Gates (the plan): (a) device lines identical, median first-line time lower by >= 0.2 s with the selector;
(b) the first-request extra cost (request 1 - request 2 prompt ms; lead 20:45Z) with the kept cache <= 0.4x of the
no-cache start, greedy text identical across the three starts.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import live_run as lr    # noqa: E402
from ae.bench import Client, synth_text    # noqa: E402
from ae.launch import kcache_gc    # noqa: E402

NAME, PORT = "ae-run", 18295
SELECTOR = "level_zero:gpu"
DEFAULT_KCACHE = "/srv/noevia-models/cache/ae-kcache-r4"
FREE = re.compile(r"\d+ MiB free")
LOADED = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+) .*model loaded")


def sh(argv, timeout=120):
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout)


def rm():
    sh(["docker", "rm", "-f", NAME], 60)


def list_devices(image: str, gid: str, selector: str | None) -> dict:
    a = ["docker", "run", "--rm", "--name", NAME] + (["-e", f"ONEAPI_DEVICE_SELECTOR={selector}"] if selector else [])
    a += ["--device", "/dev/dri/renderD128", "--device", "/dev/dri/renderD129", "--group-add", gid,
          "--entrypoint", "/app/llama-server", image, "--list-devices"]
    t0 = time.monotonic()
    p = subprocess.Popen(a, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    first, lines = None, []
    for ln in p.stdout:
        if first is None:
            first = time.monotonic() - t0
        lines.append(ln.rstrip("\n"))
    rc = p.wait(timeout=120)
    total = time.monotonic() - t0
    # every output line, with free-memory figures masked (they are the only field that may move between starts)
    dev = [FREE.sub("N MiB free", x) for x in lines]
    return {"selector": selector, "rc": rc, "t_first_line_s": round(first or total, 3), "t_exit_s": round(total, 3),
            "device_lines": dev, "raw": lines}


def part_devices(image: str, gid: str, rounds: int) -> dict:
    runs = []
    for i in range(rounds):
        for sel in ((None, SELECTOR) if i % 2 == 0 else (SELECTOR, None)):     # ABBA order, interleaved
            rm()
            r = list_devices(image, gid, sel)
            r["round"] = i
            runs.append(r)
            print(f"devices round {i} {'B' if sel else 'A'}: first {r['t_first_line_s']} s exit {r['t_exit_s']} s rc {r['rc']}",
                  flush=True)
    med = {k: statistics.median(r["t_first_line_s"] for r in runs if (r["selector"] is not None) == (k == "B"))
           for k in ("A", "B")}
    medx = {k: statistics.median(r["t_exit_s"] for r in runs if (r["selector"] is not None) == (k == "B")) for k in ("A", "B")}
    same = len({json.dumps(r["device_lines"]) for r in runs}) == 1 and all(r["rc"] == 0 for r in runs)
    return {"runs": runs, "median_first_line_s": med, "median_exit_s": medx, "device_lines_identical": same,
            "gate_a": bool(same and med["A"] - med["B"] >= 0.2)}


def c1_prepare(cachectl: str, gguf: str, rank: str | None) -> dict:
    t0 = time.monotonic()
    d = sh([cachectl, "drop", "--gguf", gguf, "--n-cpu-moe", "42"], 600)
    pre = [cachectl, "prewarm", "--gguf", gguf, "--n-cpu-moe", "42"] + (["--rank", rank] if rank else [])
    w = sh(pre, 900)
    return {"drop_rc": d.returncode, "prewarm_rc": w.returncode, "secs": round(time.monotonic() - t0, 1),
            "prewarm_out": w.stdout.strip()[-400:]}


def server_secs(stamp: re.Match) -> float:
    m, s, ms, us = (int(x) for x in stamp.groups())
    return m * 60 + s + ms / 1000 + us / 1e6


def flashnext_start(frozen: dict, gid: str, kcache: str | None, label: str, cachectl: str, rank: str | None) -> dict:
    fz = json.loads(json.dumps(frozen))
    m = fz["models"]["flashnext"]
    if kcache:
        m["kcache"] = kcache
    else:
        m.pop("kcache", None)
    res: dict = {"label": label, "kcache": kcache}
    res["c1"] = c1_prepare(cachectl, f"{lr.MODELS_DIR}/{m['gguf']}", rank)
    if kcache:
        res["kcache_before"] = kcache_gc(kcache, fz["image"])
    rm()
    argv = lr.build_run_argv(fz, "flashnext", gid, name=NAME, port=PORT)
    res["argv"] = " ".join(argv)
    t0 = time.monotonic()
    r = sh(argv, 120)
    if r.returncode != 0:
        res["error"] = f"docker run: {r.stderr.strip()[:300]}"
        return res
    c = Client(f"http://127.0.0.1:{PORT}", timeout=600)

    def alive():
        return sh(["docker", "inspect", "-f", "{{.State.Running}}", NAME], 30).stdout.strip() == "true"

    try:
        c.wait_healthy(900, alive)
        res["t_healthy_s"] = round(time.monotonic() - t0, 2)
        logs = sh(["docker", "logs", NAME], 60)
        for ln in (logs.stdout + logs.stderr).splitlines():
            mm = LOADED.match(ln)
            if mm:
                res["t_model_loaded_s"] = round(server_secs(mm), 2)
                break
        prompt = synth_text(40, 900)
        for k in ("req1", "req2"):
            t1 = time.monotonic()
            out = c.completion(prompt, 32, ignore_eos=True)
            t = out.get("timings") or {}
            res[k] = {"wall_s": round(time.monotonic() - t1, 3), "prompt_n": t.get("prompt_n"),
                      "prompt_ms": t.get("prompt_ms"), "predicted_per_second": t.get("predicted_per_second"),
                      "text": out.get("content")}
            print(f"flashnext {label} {k}: wall {res[k]['wall_s']} s prompt {t.get('prompt_n')} tok {t.get('prompt_ms')} ms",
                  flush=True)
    except (RuntimeError, TimeoutError, OSError) as e:
        res["error"] = f"{type(e).__name__}: {e}"
    finally:
        logs = sh(["docker", "logs", NAME], 60)
        res["log_tail"] = (logs.stdout + logs.stderr)[-1500:]
        rm()
    if kcache:
        res["kcache_after"] = kcache_gc(kcache, fz["image"])
    return res


def part_flashnext(frozen: dict, gid: str, kcache: str, cachectl: str, rank: str | None) -> dict:
    os.environ["AE_KCACHE_MAX_MB"] = "0"          # empty it first (root-owned files go through the image)
    cleared = kcache_gc(kcache, frozen["image"])
    os.environ.pop("AE_KCACHE_MAX_MB")
    starts = [flashnext_start(frozen, gid, kcache, "empty-cache", cachectl, rank),
              flashnext_start(frozen, gid, kcache, "kept-cache", cachectl, rank),
              flashnext_start(frozen, gid, None, "no-cache", cachectl, rank)]
    by = {s["label"]: s for s in starts}
    out = {"cleared_first": cleared, "starts": starts}
    try:
        # first-request extra cost = request 1 - request 2 (lead 20:45Z, council r5: hygiene cut request 1 to ~3 s)
        for st in starts:
            st["req1_extra_ms"] = round(st["req1"]["prompt_ms"] - st["req2"]["prompt_ms"], 1)
            st["req1_extra_wall_s"] = round(st["req1"]["wall_s"] - st["req2"]["wall_s"], 3)
        kept, nov = by["kept-cache"]["req1_extra_ms"], by["no-cache"]["req1_extra_ms"]
        texts = {s["req1"]["text"] for s in starts} | {s["req2"]["text"] for s in starts}
        out["req1_ratio_kept_vs_none"] = round(by["kept-cache"]["req1"]["prompt_ms"] / by["no-cache"]["req1"]["prompt_ms"], 3)
        out["extra_ms"] = {s["label"]: s["req1_extra_ms"] for s in starts}
        out["extra_ratio_kept_vs_none"] = round(kept / nov, 3) if nov > 0 else None
        out["greedy_identical"] = len(texts) == 1
        out["gate_b"] = bool(nov > 0 and kept <= 0.4 * nov and len(texts) == 1)
    except (KeyError, TypeError, ZeroDivisionError) as e:
        out["gate_b"] = False
        out["error"] = f"incomplete: {type(e).__name__}: {e}"
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--frozen", default=os.path.join(ROOT, "state", "live", "frozen.json"))
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--kcache", default=DEFAULT_KCACHE)
    ap.add_argument("--rank", default=os.path.join(ROOT, "state", "hotx", "flashnext-0300-hot.tsv"))
    ap.add_argument("--skip-devices", action="store_true")
    ap.add_argument("--skip-flashnext", action="store_true")
    a = ap.parse_args(argv)
    if (a.kcache + "/").startswith(f"{lr.MODELS_DIR}/models/"):
        sys.exit("--kcache must not be under models/")
    os.makedirs(a.out, exist_ok=True)
    frozen = lr.load_frozen(a.frozen)
    gid = lr._gid()
    cachectl = os.environ.get("AE_CACHECTL") or "cachectl"
    res: dict = {"t_start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "image": frozen["image"]}
    path = os.path.join(a.out, "startup-ab.json")
    try:
        if not a.skip_devices:
            res["devices"] = part_devices(frozen["image"], gid, a.rounds)
            json.dump(res, open(path, "w"), indent=1)
        if not a.skip_flashnext:
            res["flashnext"] = part_flashnext(frozen, gid, a.kcache, cachectl, a.rank if os.path.exists(a.rank) else None)
    finally:
        rm()
        json.dump(res, open(path, "w"), indent=1)
    d, f = res.get("devices") or {}, res.get("flashnext") or {}
    print(json.dumps({"median_first_line_s": d.get("median_first_line_s"), "device_lines_identical": d.get("device_lines_identical"),
                      "gate_a": d.get("gate_a"), "extra_ms": f.get("extra_ms"), "extra_ratio_kept_vs_none": f.get("extra_ratio_kept_vs_none"),
                      "greedy_identical": f.get("greedy_identical"), "gate_b": f.get("gate_b")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
