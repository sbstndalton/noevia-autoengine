"""Measurement client for one running candidate (stdlib HTTP only; deadlines on every wait).

Speed protocol (identical for every candidate):
  warm-up  2 short requests (tiered models: page cache fill)
  decode   3 synthetic prompts, 256 tokens greedy, ignore_eos -> median predicted t/s (+ draft acceptance)
  prefill  2 fresh ~4K-token synthetic prompts (cache_prompt off) -> median prompt t/s
Quality samples:
  G2       24 synthetic prompts x 32 greedy tokens with top-8 logprobs
  smoke    10 exact-answer chat items (quality.SMOKE)
Synthetic data only (QA-named, generated from a fixed seed).
"""
from __future__ import annotations

import json
import random
import statistics
import time
import urllib.error
import urllib.request

from .quality import SMOKE, check_smoke, steps_from_completion

_WORDS = ("the a an QA-Tester engine river garden window market lantern pilot morning signal copper "
          "harbor quiet bright careful measured silver north station paper ladder orchard winter "
          "builds carries notices repairs follows records opens gathers explains reaches checks "
          "under over beside after before while because although slowly gently clearly often").split()
_TOPICS = ["a lighthouse keeper", "a small bakery", "a train station at night", "a mountain village",
           "a robot learning to paint", "a library in the rain", "a ship's navigator", "a desert market",
           "a clockmaker's workshop", "a winter orchard", "a radio operator", "a city garden"]


def synth_text(n_words: int, seed: int) -> str:
    rng = random.Random(seed)
    out, sent = [], []
    for _ in range(n_words):
        sent.append(rng.choice(_WORDS))
        if len(sent) >= rng.randint(8, 16):
            s = " ".join(sent)
            out.append(s[0].upper() + s[1:] + ".")
            sent = []
    return " ".join(out)


def g2_prompts(n: int = 24) -> list[str]:
    rng = random.Random(4242)
    ps = []
    for i in range(n):
        t = _TOPICS[i % len(_TOPICS)]
        kind = i % 4
        if kind == 0:
            ps.append(f"Write a short story about {t}. Begin:\n")
        elif kind == 1:
            a, b = rng.randint(10, 99), rng.randint(10, 99)
            ps.append(f"Question: QA-Tester has {a} apples and buys {b} more, then gives away {a // 2}. "
                      f"Explain step by step how many remain.\nAnswer:")
        elif kind == 2:
            ps.append(f"def qa_tester_{i}(values):\n    \"\"\"Return the running total of values, "
                      f"used by {t}.\"\"\"\n")
        else:
            ps.append(f"Summarise in plain words: {synth_text(60, 100 + i)}\nSummary:")
    return ps


class Client:
    def __init__(self, base: str, timeout: float = 600):
        self.base = base.rstrip("/")
        self.timeout = timeout

    def _req(self, path: str, body: dict | None = None, timeout: float | None = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data,
                                     headers={"Content-Type": "application/json"} if data else {})
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
            raw = r.read()
        try:
            return json.loads(raw)
        except ValueError:
            return {"raw": raw.decode("utf-8", "replace")}

    def wait_healthy(self, deadline_s: float, alive=lambda: True) -> float:
        t0 = last = time.time()
        while time.time() - t0 < deadline_s:
            if time.time() - last > 60:
                print(f"  waiting for health: {time.time() - t0:.0f} s", flush=True)    # evalq idle watchdog
                last = time.time()
            if not alive():
                raise RuntimeError("server process exited before becoming healthy")
            try:
                h = self._req("/health", timeout=5)
                if h.get("status") == "ok":
                    return time.time() - t0
            except (urllib.error.URLError, OSError, ValueError):
                pass
            time.sleep(3)
        raise TimeoutError(f"not healthy after {deadline_s:.0f} s")

    def completion(self, prompt: str, n_predict: int, n_probs: int = 0, ignore_eos: bool = False,
                   timeout: float | None = None) -> dict:
        body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "seed": 42,
                "cache_prompt": False, "ignore_eos": ignore_eos, "stream": False}
        if n_probs:
            body["n_probs"] = n_probs
            body["post_sampling_probs"] = False
        return self._req("/completion", body, timeout)

    def chat(self, content: str, max_tokens: int = 384) -> str:
        body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
                "temperature": 0.0, "top_k": 1, "seed": 42, "cache_prompt": False,
                "chat_template_kwargs": {"enable_thinking": False}}
        r = self._req("/v1/chat/completions", body)
        msg = (r.get("choices") or [{}])[0].get("message", {})
        return msg.get("content") or ""


def measure(base_url: str, log=print, tiered: bool = False, quick: bool = False) -> dict:
    c = Client(base_url)
    res: dict = {"t_start": time.time()}
    log("warm-up")
    for i in range(3 if tiered else 2):
        c.completion(synth_text(40, 900 + i), 32, ignore_eos=True)
    # decode
    tg, acc = [], []
    for i in range(1 if quick else 3):
        r = c.completion(f"Write a long, detailed story about {_TOPICS[i]}.\n", 256, ignore_eos=True)
        t = r.get("timings", {})
        tg.append(t.get("predicted_per_second", 0.0))
        if t.get("draft_n"):
            acc.append(t.get("draft_n_accepted", 0) / t["draft_n"])
        log(f"decode {i}: {tg[-1]:.2f} t/s  draft {t.get('draft_n_accepted')}/{t.get('draft_n')}")
    res["tg"] = statistics.median(tg)
    res["tg_all"] = tg
    res["draft_acceptance"] = statistics.median(acc) if acc else None
    # prefill: ~4K tokens (about 1.3 tokens per synthetic word)
    pp, pn = [], []
    for i in range(1 if quick else 2):
        r = c.completion(synth_text(3100, 7000 + i) + "\nIn one sentence, what is this text about?", 8)
        t = r.get("timings", {})
        pp.append(t.get("prompt_per_second", 0.0))
        pn.append(t.get("prompt_n", 0))
        log(f"prefill {i}: {pp[-1]:.1f} t/s over {pn[-1]} tokens")
    res["pp"] = statistics.median(pp)
    res["pp_all"] = pp
    res["pp_tokens"] = pn
    # G2 samples
    steps = []
    for p in g2_prompts(8 if quick else 24):
        r = c.completion(p, 32, n_probs=8)
        steps.append(steps_from_completion(r))
    res["g2_steps"] = steps
    res["g2_has_probs"] = any(s and s[0].get("top") for s in steps)
    log(f"G2: {len(steps)} prompts, probs={'yes' if res['g2_has_probs'] else 'NO'}")
    # smoke
    answers, score = [], 0
    for i, (q, _) in enumerate(SMOKE):
        try:
            a = c.chat(q)
        except (urllib.error.URLError, OSError, ValueError) as e:
            a = f"<error {e}>"
        ok = check_smoke(i, a)
        score += ok
        answers.append({"q": i, "ok": ok, "a": a[-300:]})
    res["smoke"] = {"score": score, "answers": answers}
    log(f"smoke {score}/10")
    res["t_end"] = time.time()
    return res
