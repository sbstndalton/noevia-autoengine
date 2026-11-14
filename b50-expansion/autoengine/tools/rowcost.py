#!/usr/bin/env python3
"""S2.0 row-cost curve: target-model decode pass time vs rows per pass (k concurrent slots), 27B, draft head OFF.

Server: measured-best 27B config, spec=None, -np 6, ctx 6*4608 (each slot >= 4K + room for the long-prompt arm).
Per k in 1,2,3,4,6: k concurrent streaming generations (256 tokens, ignore_eos, greedy, cache_prompt off).
Per-stream decode rate is taken over the window where all k streams are decoding (max first-token .. min last-token),
so staggered prefill does not pollute it. pass ms ~= 1000 / per-stream t/s.
Long arm: ~3600-token prompt per slot, k=1 and k=3 (960 generated tokens so the streams overlap).
Writes state/rowcost/result.json and server.log. Synthetic text only. stdlib only.
"""
import json, os, statistics, subprocess, sys, threading, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ae.rules import Rules          # noqa: E402
from ae.launch import server_argv   # noqa: E402
from ae.bench import synth_text, _TOPICS  # noqa: E402

NAME, PORT = "ae-run", 18295
BASE = f"http://127.0.0.1:{PORT}"
OUT = os.path.join(ROOT, "state", "rowcost")
SLOT_CTX = 4608
KS = [1, 2, 3, 4, 6]
REPS = 3


def sh(argv, **kw):
    return subprocess.run(argv, capture_output=True, text=True, timeout=120, **kw)


def rm_container():
    sh(["docker", "rm", "-f", NAME])


def http(path, body=None, timeout=30):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def stream(content, max_tokens, res, i):
    body = {"model": "ae-candidate", "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0.0, "top_k": 1, "seed": 42, "top_p": 1.0, "min_p": 0.0, "stream": True,
            "ignore_eos": True, "cache_prompt": False, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    ts, usage, timings = [], {}, {}
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                d = line[5:].strip()
                if d == "[DONE]":
                    break
                try:
                    ev = json.loads(d)
                except ValueError:
                    continue
                usage = ev.get("usage") or usage
                timings = ev.get("timings") or timings
                for ch in ev.get("choices") or []:
                    dl = ch.get("delta") or {}
                    if (dl.get("content") or "") + (dl.get("reasoning_content") or ""):
                        ts.append(time.time())
    except Exception as e:  # noqa: BLE001
        res[i] = {"error": repr(e)}
        return
    res[i] = {"ts": ts, "t0": t0, "usage": usage, "timings": timings}


def run_k(prompts, max_tokens):
    res = [None] * len(prompts)
    th = [threading.Thread(target=stream, args=(p, max_tokens, res, i)) for i, p in enumerate(prompts)]
    [t.start() for t in th]
    [t.join(1200) for t in th]
    return res


def summarize(res):
    ok = [r for r in res if r and r.get("ts") and len(r["ts"]) > 8]
    if len(ok) != len(res):
        return {"error": "failed streams", "raw": [r.get("error") if r else "none" for r in res]}
    lo = max(r["ts"][0] for r in ok)
    hi = min(r["ts"][-1] for r in ok)
    rates, whole, srv = [], [], []
    for r in ok:
        w = [t for t in r["ts"] if lo <= t <= hi]
        if len(w) > 8 and w[-1] > w[0]:
            rates.append((len(w) - 1) / (w[-1] - w[0]))
        whole.append((len(r["ts"]) - 1) / (r["ts"][-1] - r["ts"][0]))
        if r["timings"].get("predicted_per_second"):
            srv.append(r["timings"]["predicted_per_second"])
    return {"overlap_s": hi - lo, "tps_overlap": rates, "tps_whole": whole, "tps_server": srv,
            "n_tokens": [r["usage"].get("completion_tokens") for r in ok],
            "prompt_tokens": [r["usage"].get("prompt_tokens") for r in ok]}


def med(x):
    return statistics.median(x) if x else None


def short_prompt(i):
    return f"Write a detailed, flowing story about {_TOPICS[i % len(_TOPICS)]}. Begin:\n"


def long_prompt(n_words, seed):
    return f"Summarise in plain words: {synth_text(n_words, seed)}\nSummary:"


def tokens_of(text):
    return len(http("/tokenize", {"content": text}, 60)["tokens"])


def main():
    rules = Rules.load(os.path.join(ROOT, "rules.json"))
    cfg = json.loads(json.dumps(rules.data["measured_best"]["Qwen3.8-27B-UD-Q4_K_XL-048b85"]["config"]))
    cfg["spec"] = None
    cfg["ctx"] = 6 * SLOT_CTX
    argv = server_argv(cfg, rules.images, NAME, PORT, detach=True)
    i = argv.index("-np")
    argv[i + 1] = "6"
    memav = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) / 1e6
    print(f"MemAvailable {memav:.1f} GB", flush=True)
    if memav < 30:
        sys.exit("MemAvailable < 30 GB")
    os.makedirs(OUT, exist_ok=True)
    result = {"argv": argv, "cfg": cfg, "ts_start": time.time(), "short": {}, "long": {}}
    rm_container()
    try:
        r = sh(argv)
        if r.returncode:
            sys.exit("docker run failed: " + r.stderr[-500:])
        t0 = time.time()
        last = t0
        while True:
            if time.time() - t0 > 900:
                sys.exit("not healthy after 900 s")
            if time.time() - last > 60:
                print(f"waiting for health {time.time() - t0:.0f} s", flush=True)
                last = time.time()
            if sh(["docker", "inspect", "-f", "{{.State.Running}}", NAME]).stdout.strip() != "true":
                sys.exit("container exited before healthy")
            try:
                if http("/health", timeout=5).get("status") == "ok":
                    break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(3)
        print(f"healthy after {time.time() - t0:.0f} s", flush=True)
        for w in range(2):
            run_k([short_prompt(w)], 32)
        for k in KS:
            reps = [summarize(run_k([short_prompt(j + 3 * rep) for j in range(k)], 256)) for rep in range(REPS)]
            result["short"][str(k)] = reps
            print("short k", k, [med(x.get("tps_overlap", [])) for x in reps], flush=True)
        # calibrate the long prompt to ~3600 tokens
        nw = 2600
        for _ in range(4):
            n = tokens_of(long_prompt(nw, 7))
            if abs(n - 3600) < 80:
                break
            nw = int(nw * 3600 / n)
        result["long_words"] = nw
        print("long prompt words", nw, "tokens", n, flush=True)
        for k in (1, 3):
            reps = [summarize(run_k([long_prompt(nw, 7 + j + 10 * rep) for j in range(k)], 960)) for rep in range(2)]
            result["long"][str(k)] = reps
            print("long k", k, [med(x.get("tps_overlap", [])) for x in reps], flush=True)
        table = {}
        for grp in ("short", "long"):
            for k, reps in result[grp].items():
                allr = [v for x in reps for v in x.get("tps_overlap", [])]
                srv = [v for x in reps for v in x.get("tps_server", [])]
                table[f"{grp}_k{k}"] = {"tps_stream_median": med(allr), "pass_ms": 1000 / med(allr) if allr else None,
                                        "server_pps_median": med(srv),
                                        "pass_ms_server": 1000 / med(srv) if srv else None,
                                        "prompt_tokens": med([p for x in reps for p in x.get("prompt_tokens", [])])}
        result["table"] = table
        print(json.dumps(table, indent=1), flush=True)
    finally:
        try:
            with open(os.path.join(OUT, "server.log"), "w") as f:
                lg = subprocess.run(["docker", "logs", NAME], capture_output=True, text=True, timeout=120)
                f.write((lg.stdout + lg.stderr)[-400000:])
        except Exception as e:  # noqa: BLE001
            print("log capture failed", e)
        rm_container()
        result["ts_end"] = time.time()
        with open(os.path.join(OUT, "result.json"), "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
