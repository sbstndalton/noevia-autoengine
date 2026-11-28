#!/usr/bin/env python3
"""128K context fit probe (lead 23:56Z, li69): does each frozen-candidate config load and run at -c 135168?

Per model: the measured_best config with ctx 135168 (Flash-Next: the live cap 50g), load, one ~128K-token prefill
+ 160 decoded tokens (ignore_eos, greedy), then record per-card VRAM (xe fdinfo of our process), MemAvailable (min
over the run), container RAM peak, prefill and decode t/s. If the 27B fails to load or OOMs, retry once with the KV
in host RAM (--no-kv-offload; owner rule: KV offload before KV quantisation). Writes state/fit128k/result.json.
Synthetic text only. stdlib only. Usage: fit128k.py [--long] [27b|flashnext ...]
--long (council r5 item 7): replace the random-word "Summarise" prompt by the ae-speed v1.1 `long` probe on natural
text (bench.long_probe: frozen corpus v1 at 64K and 128K, story + summary instruction + needle on one cached prefix);
results go to state/fit128k/result-long.json.
"""
import json, os, subprocess, sys, threading, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ae.rules import Rules                                  # noqa: E402
from ae.launch import server_argv                           # noqa: E402
from ae.bench import long_probe, synth_text                 # noqa: E402
from ae.runner import container_mem_peak_gb, vram_fdinfo_gib  # noqa: E402

NAME, PORT = "ae-run", 18295
BASE = f"http://127.0.0.1:{PORT}"
OUT = os.path.join(ROOT, "state", "fit128k")
CTX = 135168
TARGET = 128 * 1024          # prompt tokens (fits CTX with the generated tokens)
NGEN = 160
MODELS = {
    "27b": {"key": "Qwen3.8-27B-UD-Q4_K_XL-048b85", "set": {}},
    "flashnext": {"key": "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-061599", "set": {"mem_limit_gb": 50}},
}


def sh(argv, t=120):
    return subprocess.run(argv, capture_output=True, text=True, timeout=t)


def http(path, body=None, timeout=30):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def memavail_gb():
    return int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) / 1e6


class MinMem:
    def __enter__(self):
        self.min, self.run = memavail_gb(), True
        self.vram = {}

        def loop():
            while self.run:
                self.min = min(self.min, memavail_gb())
                v = vram_fdinfo_gib(NAME) or {}
                for k, x in v.items():
                    self.vram[k] = max(self.vram.get(k, 0), x)
                time.sleep(5)
        self.th = threading.Thread(target=loop, daemon=True)
        self.th.start()
        return self

    def __exit__(self, *a):
        self.run = False
        self.th.join(15)


def wait_healthy(deadline_s=900):
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        if sh(["docker", "inspect", "-f", "{{.State.Running}}", NAME]).stdout.strip() != "true":
            raise RuntimeError("container exited before healthy")
        try:
            if http("/health", timeout=5).get("status") == "ok":
                return round(time.time() - t0, 1)
        except Exception:  # noqa: BLE001
            pass
        time.sleep(3)
    raise TimeoutError(f"not healthy after {deadline_s} s")


def long_prompt():
    nw = int(TARGET * 0.75)
    for _ in range(5):
        txt = "Summarise in plain words: " + synth_text(nw, 11) + "\nSummary:"
        n = len(http("/tokenize", {"content": txt}, 300)["tokens"])
        if TARGET - 600 <= n <= TARGET:
            return txt, n
        nw = int(nw * (TARGET - 300) / n)
    return txt, n


def probe(rules, tag, spec, kv_host=False, long=False):
    cfg = json.loads(json.dumps(rules.data["measured_best"][spec["key"]]["config"]))
    cfg.update(spec["set"])
    cfg["ctx"] = CTX
    if kv_host:
        cfg["kv_offload"] = False
    argv = server_argv(cfg, rules.images, NAME, PORT, detach=True)
    if kv_host and "--no-kv-offload" not in argv and "-nkvo" not in argv:
        argv += ["--no-kv-offload"]
    res = {"argv": argv, "kv_host": kv_host, "mem_before_gb": round(memavail_gb(), 1)}
    sh(["docker", "rm", "-f", NAME])
    try:
        with MinMem() as mm:
            r = sh(argv)
            if r.returncode:
                raise RuntimeError("docker run failed: " + r.stderr[-400:])
            res["load_s"] = wait_healthy()
            res["vram_after_load_gib"] = vram_fdinfo_gib(NAME)
            print(tag, "healthy", res["load_s"], res["vram_after_load_gib"], flush=True)
            if long:
                res["long"] = long_probe(BASE, log=lambda m: print(tag, m, flush=True))
                res["tg_n"] = res["long"]["128k"]["story"]["tg_n"]
            else:
                txt, n = long_prompt()
                res["prompt_tokens_target"] = n
                t0 = time.time()
                d = http("/completion", {"prompt": txt, "n_predict": NGEN, "temperature": 0.0, "top_k": 1, "seed": 42,
                                         "ignore_eos": True, "cache_prompt": False}, timeout=3000)
                t = d.get("timings") or {}
                res.update({"wall_s": round(time.time() - t0, 1), "prompt_n": t.get("prompt_n"),
                            "pp_tps": round(t.get("prompt_per_second", 0), 1), "tg_n": t.get("predicted_n"),
                            "tg_tps": round(t.get("predicted_per_second", 0), 2),
                            "draft_n": t.get("draft_n"), "draft_acc": t.get("draft_n_accepted"),
                            "text_head": (d.get("content") or "")[:160]})
                print(tag, "128K", res["prompt_n"], "pp", res["pp_tps"], "tg", res["tg_tps"], flush=True)
        res["mem_min_gb"] = round(mm.min, 1)
        res["vram_peak_gib"] = mm.vram
        res["vram_headroom_gib"] = {k: round(16.0 - v, 2) for k, v in mm.vram.items()}
        res["ram_peak_gb"] = container_mem_peak_gb(NAME)
        res["ok"] = bool(res.get("tg_n"))
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
        res["ok"] = False
        print(tag, "error", res["error"], flush=True)
    finally:
        lg = sh(["docker", "logs", NAME])
        log = (lg.stdout + lg.stderr)
        res["oom_or_alloc_fail"] = any(s in log for s in ("cannot allocate", "out of memory", "failed to allocate",
                                                          "OOM", "failed to fit"))
        with open(os.path.join(OUT, f"server-{tag}.log"), "w") as f:
            f.write(log[-300000:])
        sh(["docker", "rm", "-f", NAME])
    return res


def main():
    if memavail_gb() < 30:
        sys.exit(f"MemAvailable {memavail_gb():.1f} GB < 30 GB")
    os.makedirs(OUT, exist_ok=True)
    rules = Rules.load(os.path.join(ROOT, "rules.json"))
    args = sys.argv[1:]
    long = "--long" in args
    args = [x for x in args if x != "--long"]
    path = os.path.join(OUT, "result-long.json" if long else "result.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    for tag in (args or list(MODELS)):
        if out.get(tag, {}).get("ok"):
            continue                                          # resumable
        r = probe(rules, tag, MODELS[tag], long=long)
        if not r["ok"] and tag == "27b":
            out[tag + "-gpu-kv"] = r
            r = probe(rules, tag, MODELS[tag], kv_host=True, long=long)
        out[tag] = r
        with open(path, "w") as f:
            json.dump(out, f, indent=1)
    print(json.dumps({k: {x: v.get(x) for x in ("ok", "kv_host", "load_s", "prompt_n", "pp_tps", "tg_tps",
                                                 "vram_peak_gib", "vram_headroom_gib", "mem_min_gb", "ram_peak_gb",
                                                 "oom_or_alloc_fail", "error")} for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
