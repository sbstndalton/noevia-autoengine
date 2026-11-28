#!/usr/bin/env python3
"""li75 D1 / D2 client (research/D1-D2-PLAN.md): N concurrent streams against one llama-server, and the shared
system-prompt prefix check. Talks to a running server only; it starts, stops and loads nothing.

  multislot.py parallel --n 4 --arm d1c [--base URL] [--prompt-words 3100] [--max-tokens 512] [--out DIR]
  multislot.py prefix   --arm d2b [--base URL] [--system-words 4500] [--prefixes 1] [--rounds 2] [--out DIR]

parallel: N streams start together, each an ae-speed-v1-style 4K prompt with its own story topic, so no two share
more than the filler. It records per-stream tg / TTFT, aggregate output t/s (all completion tokens over the span
from the first stream's start to the last stream's end), stream 0's greedy text hash (the byte-identity gate
between -np 1 and -np N), and /metrics draft lines before and after.
prefix: per round and prefix, one request with a fixed synthetic system prompt plus a new question. Round 0 is
cold; later rounds should hit the --cache-ram prompt cache. It records TTFT and the server's prompt_n (tokens
actually evaluated). With --prefixes K > 1 the prefixes rotate, which tests the cache capacity (d2d).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, ROOT)
from live_test import DEFAULT_BASE, Live, utc  # noqa: E402
from ae.bench import synth_text, _TOPICS  # noqa: E402

DEFAULT_OUT = os.path.join(ROOT, "state", "multislot")


def draft_metrics(c: Live) -> dict:
    """The /metrics counters about drafts (names differ between builds, so keep every 'draft' line)."""
    try:
        with urllib.request.urlopen(c.base + "/metrics", timeout=30) as r:
            text = r.read().decode("utf-8", "replace")
    except (urllib.error.URLError, OSError, ValueError):
        return {}
    out = {}
    for line in text.splitlines():
        if line.startswith("#") or "draft" not in line:
            continue
        name, _, val = line.rpartition(" ")
        try:
            out[name] = float(val)
        except ValueError:
            pass
    return out


def run_parallel(c: Live, n: int, prompt_words: int, max_tokens: int, timeout: float) -> dict:
    results: list[dict | None] = [None] * n
    errors: list[str | None] = [None] * n
    start = threading.Barrier(n)

    def one(i: int) -> None:
        msg = synth_text(prompt_words, 9100 + i) + \
            f"\n\nIgnore the text above. Write a long, detailed story about {_TOPICS[(5 + i) % len(_TOPICS)]}."
        start.wait()
        t0 = time.time()
        try:
            r = c.stream([{"role": "user", "content": msg}], max_tokens, timeout, cache_prompt=False, ignore_eos=True)
            r["t0"], r["t1"] = t0, time.time()
            results[i] = r
        except (TimeoutError, urllib.error.URLError, OSError, ValueError) as e:
            errors[i] = f"{type(e).__name__}: {e}"

    before = draft_metrics(c)
    th = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    for t in th:
        t.start()
    for t in th:
        t.join(timeout + 60)
    after = draft_metrics(c)
    ok = [r for r in results if r]
    streams = []
    for i, r in enumerate(results):
        if r is None:
            streams.append({"i": i, "error": errors[i] or "no result (thread did not finish)"})
            continue
        streams.append({"i": i, "tg": r.get("tg"), "tg_server": r.get("tg_server"), "ttft_s": r.get("ttft_s"),
                        "prompt_tokens": r.get("prompt_tokens"), "completion_tokens": r.get("completion_tokens"),
                        "wall_s": r.get("wall_s"), "text_sha256": hashlib.sha256(r["text"].encode()).hexdigest()})
    agg = None
    if len(ok) == n:
        span = max(r["t1"] for r in ok) - min(r["t0"] for r in ok)
        agg = sum(r.get("completion_tokens") or 0 for r in ok) / span if span > 0 else None
    tgs = [s["tg"] for s in streams if s.get("tg")]
    return {"n": n, "prompt_words": prompt_words, "max_tokens": max_tokens, "streams": streams,
            "aggregate_tg": agg, "min_stream_tg": min(tgs) if tgs else None,
            "stream0_sha256": streams[0].get("text_sha256"),
            "draft_metrics_delta": {k: after[k] - before.get(k, 0.0) for k in after}, "complete": len(ok) == n}


def system_prompt(words: int, k: int) -> str:
    return ("You are Noevia, a local assistant. Follow the workspace rules and use the tools below when needed.\n\n"
            + synth_text(words, 7700 + k))


QUESTIONS = ["Summarise the rules above in three bullet points.", "Which tool would you use to look up a QA ticket?",
             "Write a two-line status note for QA-1042.", "List three risks mentioned in the rules above.",
             "Reply with a one-sentence greeting.", "What should happen before a release?"]


def run_prefix(c: Live, system_words: int, prefixes: int, rounds: int, max_tokens: int, timeout: float) -> dict:
    rows = []
    for rnd in range(rounds):
        for k in range(prefixes):
            q = QUESTIONS[(rnd * prefixes + k) % len(QUESTIONS)]
            msgs = [{"role": "system", "content": system_prompt(system_words, k)}, {"role": "user", "content": q}]
            try:
                r = c.stream(msgs, max_tokens, timeout, cache_prompt=True)
            except (TimeoutError, urllib.error.URLError, OSError, ValueError) as e:
                rows.append({"round": rnd, "prefix": k, "error": f"{type(e).__name__}: {e}"})
                continue
            rows.append({"round": rnd, "prefix": k, "ttft_s": r.get("ttft_s"), "prompt_tokens": r.get("prompt_tokens"),
                         "prompt_n": (r.get("timings") or {}).get("prompt_n"),
                         "cache_n": (r.get("timings") or {}).get("cache_n"), "pp_server": r.get("pp_server"),
                         "text_sha256": hashlib.sha256(r["text"].encode()).hexdigest()})
    cold = [x["ttft_s"] for x in rows if x.get("round") == 0 and x.get("ttft_s")]
    warm = [x["ttft_s"] for x in rows if x.get("round", 0) > 0 and x.get("ttft_s")]
    return {"system_words": system_words, "prefixes": prefixes, "rounds": rounds, "rows": rows,
            "ttft_cold_max": max(cold) if cold else None, "ttft_warm_max": max(warm) if warm else None,
            "complete": all("error" not in x for x in rows)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=["parallel", "prefix"])
    ap.add_argument("--arm", required=True)
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--prompt-words", type=int, default=3100)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--system-words", type=int, default=4500)
    ap.add_argument("--prefixes", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    if a.n < 1 or a.prefixes < 1 or a.rounds < 1:
        ap.error("--n, --prefixes and --rounds must be >= 1")
    c = Live(a.base, timeout=a.timeout)
    t0 = utc()
    if a.mode == "parallel":
        res = run_parallel(c, a.n, a.prompt_words, a.max_tokens, a.timeout)
    else:
        res = run_prefix(c, a.system_words, a.prefixes, a.rounds, min(a.max_tokens, 64), a.timeout)
    res.update({"arm": a.arm, "mode": a.mode, "base": a.base, "started_utc": t0, "ended_utc": utc()})
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.arm}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in res if k not in ("streams", "rows")}))
    print(path)
    return 0 if res["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
