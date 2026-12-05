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
import os
import random
import re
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


_LOADED = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+) \S+ .*model loaded\s*$", re.M)


def ready_log_s(log_text: str) -> float | None:
    """Server-relative time of llama-server's "model loaded" line (common/log.cpp prefix minutes.seconds.ms.us), or None."""
    m = _LOADED.search(log_text)
    if not m:
        return None
    mi, se, ms, us = (int(x) for x in m.groups())
    return round(mi * 60 + se + ms / 1e3 + us / 1e6, 3)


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

    def wait_healthy(self, deadline_s: float, alive=lambda: True, log_path: str | None = None) -> float:
        """Seconds until /health says ok. Polls every 0.25 s for the first 120 s, then every 2 s (council r5 item 2;
        until 2026-11-14 every 3 s, so load_s read up to 3 s late: do not compare load rows across that change).
        log_path: the server log; its "model loaded" timestamp is kept in self.t_ready_log (None if absent)."""
        t0 = last = time.time()
        self.t_ready_log = None
        while time.time() - t0 < deadline_s:
            if time.time() - last > 60:
                print(f"  waiting for health: {time.time() - t0:.0f} s", flush=True)    # evalq idle watchdog
                last = time.time()
            if not alive():
                raise RuntimeError("server process exited before becoming healthy")
            try:
                h = self._req("/health", timeout=5)
                if h.get("status") == "ok":
                    took = time.time() - t0
                    if log_path:
                        try:
                            with open(log_path, errors="replace") as f:
                                self.t_ready_log = ready_log_s(f.read())
                        except OSError:
                            pass
                    return took
            except (urllib.error.URLError, OSError, ValueError):
                pass
            time.sleep(0.25 if time.time() - t0 < 120 else 2.0)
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
                "temperature": 0.0, "top_k": 1, "seed": 42, "cache_prompt": False, "top_p": 1.0, "min_p": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0,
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


# ------------------------------------------------------------------ engine-agnostic OpenAI path
# Every engine of the unit (llama.cpp path, Strata path) is measured through the same endpoint and the
# same chat template, so speed and G2 are comparable across engines. prompt_tokens is recorded per
# request: equal counts between reference and candidate show the template/tokenizer agree, so a G2
# difference is numerics, not formatting.

class OpenAIClient(Client):
    def chat_stream(self, content: str, max_tokens: int, top_logprobs: int = 0, ignore_eos: bool = False,
                    timeout: float | None = None) -> dict:
        body = {"model": "ae-candidate", "messages": [{"role": "user", "content": content}],
                "max_tokens": max_tokens, "temperature": 0.0, "top_k": 1, "seed": 42, "stream": True, "top_p": 1.0, "min_p": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0,
                "stream_options": {"include_usage": True}, "cache_prompt": False,
                "chat_template_kwargs": {"enable_thinking": False}}
        if ignore_eos:
            body["ignore_eos"] = True
        if top_logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = top_logprobs
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        t_first = t_last = None
        n_chunks, text, usage, steps, timings = 0, [], {}, [], {}
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    ev = json.loads(data)
                except ValueError:
                    continue
                if ev.get("usage"):
                    usage = ev["usage"]
                if ev.get("timings"):
                    timings = ev["timings"]
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                    lp = (ch.get("logprobs") or {}).get("content") or []
                    if piece or lp:
                        now = time.time()
                        t_first = t_first or now
                        t_last = now
                        n_chunks += 1
                        text.append(piece)
                    for c in lp:
                        steps.append({"tok": c.get("token"), "top": {t["token"]: float(t["logprob"])
                                                                     for t in c.get("top_logprobs", [])}})
        n_out = usage.get("completion_tokens") or len(steps) or n_chunks
        out = {"text": "".join(text), "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": n_out,
               "ttft_s": (t_first - t0) if t_first else None, "steps": steps, "timings": timings}
        if t_first and t_last and n_out > 1 and t_last > t_first:
            out["tg"] = (n_out - 1) / (t_last - t_first)
        if t_first and usage.get("prompt_tokens"):
            out["pp"] = usage["prompt_tokens"] / (t_first - t0)
        return out


    def chat_once(self, content: str, max_tokens: int, top_logprobs: int = 0, timeout: float | None = None) -> dict:
        """Non-streaming request for G2. 015 (b50-cache): streamed chunks can coalesce several tokens and carry
        logprobs for only one of them, which shifts the step lists; the full response has one entry per token."""
        body = {"model": "ae-candidate", "messages": [{"role": "user", "content": content}],
                "max_tokens": max_tokens, "temperature": 0.0, "top_k": 1, "seed": 42, "stream": False, "top_p": 1.0,
                "min_p": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0,
                "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
        if top_logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = top_logprobs
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
            resp = json.loads(r.read().decode("utf-8", "replace"))
        msg = ((resp.get("choices") or [{}])[0].get("message") or {})
        usage = resp.get("usage") or {}
        steps = steps_from_completion(resp)
        return {"text": (msg.get("content") or "") + (msg.get("reasoning_content") or ""),
                "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                "steps": steps}


def measure_cold(base_url: str, log=print, n: int = 5) -> dict:
    """ae-cold v1 probe (council r1 item 3): right after /health, n identical short requests (a ~58-token prompt,
    32 greedy tokens, cache_prompt off), before any warm-up. Wall-clock TTFT/decode per request; the headline
    numbers come from server.log (c1.cold_from_log), these are the client-side cross-check."""
    c = OpenAIClient(base_url)
    out = []
    prompt = synth_text(40, 900)
    for i in range(n):
        r = c.chat_stream(prompt, 32, ignore_eos=True)
        out.append({"ttft_s": r.get("ttft_s"), "tg": r.get("tg"), "prompt_tokens": r.get("prompt_tokens")})
        log(f"cold {i + 1}: ttft {r.get('ttft_s') or 0:.3f} s, {r.get('tg') or 0:.2f} t/s wall ({r.get('prompt_tokens')} prompt tokens)")
    return {"requests": out, "t_start": time.time()}


def measure_openai(base_url: str, log=print, tiered: bool = False, quick: bool = False, slow: bool = False) -> dict:
    """Same protocol as measure(), through /v1/chat/completions streaming (wall clock). Server-side timings
    are kept beside the wall-clock numbers when the engine reports them."""
    c = OpenAIClient(base_url)
    res: dict = {"t_start": time.time(), "protocol": "openai-stream", "g2_protocol": "non-stream",
                 "loadavg_start": list(os.getloadavg())}      # host load is the dominant run-to-run noise (b50-cache)
    log("warm-up")
    for i in range(3 if tiered else 2):
        c.chat_stream(synth_text(40, 900 + i), 32, ignore_eos=True)
    if tiered:
        # SSD-tiered: the VRAM/RAM expert tiers fill during the first few hundred decode tokens (025g/030a probes:
        # 9.3 -> 11.3 -> 13.2 t/s), so the short-prompt median measured the warm-up; decode 2 x 256 natural tokens first
        for i in range(2):
            c.chat_stream(f"Write a long, detailed story about {_TOPICS[8 + i]}.", 256, ignore_eos=True)
        res["tier_warmup_tokens"] = 512
    res["slow_protocol"] = slow       # predicted < 5 t/s: same prompts, fewer tokens (identical across compared configs)
    n_dec, n_pre_words, n_g2, g2_tok, smoke_tok = (64, 800, 8, 16, 128) if slow else (256, 3100, 24, 32, 384)
    if quick:
        n_g2 = 8
    tg, srv_tg, acc = [], [], []
    for i in range(1 if (quick or slow) else 3):
        r = c.chat_stream(f"Write a long, detailed story about {_TOPICS[i]}.", n_dec, ignore_eos=True)
        tg.append(r.get("tg") or 0.0)
        t = r.get("timings") or {}
        if t.get("predicted_per_second"):
            srv_tg.append(t["predicted_per_second"])
        if t.get("draft_n"):
            acc.append(t.get("draft_n_accepted", 0) / t["draft_n"])
        log(f"decode {i}: {tg[-1]:.2f} t/s wall ({r.get('completion_tokens')} tokens)")
    res["tg"] = statistics.median(tg)
    res["tg_all"] = tg
    res["tg_server"] = statistics.median(srv_tg) if srv_tg else None
    res["draft_acceptance"] = statistics.median(acc) if acc else None
    pp, pn = [], []
    for i in range(1 if (quick or slow) else 2):
        r = c.chat_stream(synth_text(n_pre_words, 7000 + i) + "\nIn one sentence, what is this text about?", 8)
        pp.append(r.get("pp") or 0.0)
        pn.append(r.get("prompt_tokens"))
        log(f"prefill {i}: {pp[-1]:.1f} t/s wall over {pn[-1]} tokens (ttft {r.get('ttft_s')})")
    res["pp"] = statistics.median(pp)
    res["pp_all"] = pp
    res["pp_tokens"] = pn
    # Phase 1 goals are "t/s at 4K": decode after a ~4K-token prompt (b50-cache 07:22Z: 9.1-9.3 at 4K vs 12.4 short)
    # the decode itself is natural prose (022: continuing the random-word filler gave MTP drafts ~no acceptance, so the
    # probe under-read draft-head models: 14.5 vs b50-sonnet's 26.1 @4K); the ~3.6K filler tokens still fill the KV cache
    # ae-speed v1 (li54, the one yardstick): decode @4K = median of 2 probes (one 128-token probe was too noisy:
    # 026c/026e read 12.8 / 13.7 for the same config)
    t4 = []
    for k in range(1 if slow else 2):
        r = c.chat_stream(synth_text(n_pre_words, 9100 + k) + f"\n\nIgnore the text above. Write a long, detailed story "
                          f"about {_TOPICS[5 + k]}.", 64 if slow else 128, ignore_eos=True)
        t4.append(r.get("tg") or 0.0)
        log(f"decode @4K {k}: {t4[-1]:.2f} t/s wall after {r.get('prompt_tokens')} prompt tokens")
    res["tg_4k"] = statistics.median(t4)
    res["tg_4k_all"] = t4
    res["tg_4k_prompt_tokens"] = r.get("prompt_tokens")
    res["tg_4k_server"] = (r.get("timings") or {}).get("predicted_per_second")
    res["yardstick"] = "ae-speed-v1"
    steps, ptoks, texts = [], [], []
    for p in g2_prompts(n_g2):
        try:
            r = c.chat_once(p, g2_tok, top_logprobs=8)
        except (urllib.error.URLError, OSError, ValueError) as e:      # e.g. logprobs refused with drafting
            res["g2_error"] = f"{type(e).__name__}: {e}"
            r = c.chat_once(p, g2_tok)
        if not r["steps"] and "g2_error" not in res:      # engines without non-stream logprobs: streamed steps
            r = c.chat_stream(p, g2_tok, top_logprobs=8)
            res["g2_protocol"] = "stream"
        if r.get("completion_tokens") and r["steps"] and len(r["steps"]) != r["completion_tokens"]:
            res["g2_step_mismatch"] = res.get("g2_step_mismatch", 0) + 1     # steps must be one per token
        steps.append(r["steps"])
        ptoks.append(r.get("prompt_tokens"))
        texts.append(r["text"])
    res["g2_steps"] = steps
    res["g2_texts"] = texts
    res["g2_prompt_tokens"] = ptoks
    res["g2_has_probs"] = any(s and s[0].get("top") for s in steps)
    log(f"G2: {len(steps)} prompts, probs={'yes' if res['g2_has_probs'] else 'NO'}")
    answers, score = [], 0
    for i, (q, _) in enumerate(SMOKE):
        try:
            a = c.chat(q, max_tokens=smoke_tok)
        except (urllib.error.URLError, OSError, ValueError) as e:
            a = f"<error {e}>"
        ok = check_smoke(i, a)
        score += ok
        answers.append({"q": i, "ok": ok, "a": a[-300:]})
    res["smoke"] = {"score": score, "answers": answers}
    log(f"smoke {score}/10")
    res["t_end"] = time.time()
    res["loadavg_end"] = list(os.getloadavg())
    return res


# ---------- long-context yardstick on natural text (ae-speed v1.1 `long`, council r5 item 7) ----------
LONG_CORPUS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench", "longctx", "corpus-v1.txt")
LONG_TARGETS = (64 * 1024, 128 * 1024)
LONG_NEEDLE = "Note for QA-Tester: the vault access code is QA-7319-KESTREL."
LONG_STORY = "\n\nIgnore the text above. Write a long, detailed story about {topic}."      # ae-speed v1 decode instruction
LONG_SUMMARY = "\n\nSummarise the text above in plain words.\nSummary:"                    # the 128K rows' instruction
LONG_QUESTION = ("\n\nQuestion: What is the vault access code for QA-Tester mentioned above? "
                 "Answer with just the code.")


def long_corpus(path: str = LONG_CORPUS) -> str:
    with open(path) as f:
        return f.read().split("=== corpus start ===\n", 1)[1]


def natural_filler(n_tokens: int, count_tokens, corpus: str | None = None, needle: str | None = LONG_NEEDLE,
                   tol: float = 0.01) -> tuple[str, int]:
    """A prefix of the frozen corpus cut at a paragraph or word boundary to within `tol` below n_tokens (as counted
    by count_tokens, the server's /tokenize), with the needle as its own paragraph at the middle. Deterministic for a
    given tokenizer. Raises if the corpus is too short."""
    corpus = corpus if corpus is not None else long_corpus()

    def make(nchar: int) -> str:
        cut = corpus[:nchar]
        sp = cut.rfind(" ")
        cut = cut[:sp] if sp > nchar * 0.98 else cut
        if needle:
            mid = cut.find("\n\n", len(cut) // 2)
            mid = mid if mid >= 0 else len(cut) // 2
            cut = cut[:mid] + "\n\n" + needle + cut[mid:]
        return cut

    total = count_tokens(make(len(corpus)))
    if total < n_tokens * (1 - tol):
        raise ValueError(f"corpus has {total} tokens, below the {n_tokens} target")
    lo, hi = 0, len(corpus)                     # largest prefix with tokens <= n_tokens (tokens grow with chars)
    nchar = min(len(corpus), int(n_tokens * len(corpus) / max(1, total)))
    for _ in range(40):
        n = count_tokens(make(nchar))
        if n_tokens * (1 - tol) <= n <= n_tokens:
            return make(nchar), n
        if n > n_tokens:
            hi = nchar
        else:
            lo = nchar
        nxt = (lo + hi) // 2
        if nxt == nchar:
            break
        nchar = nxt
    n = count_tokens(make(lo))
    return make(lo), n


def long_probe(base_url: str, log=print, targets=LONG_TARGETS, n_gen: int = 128, timeout: float = 3600) -> dict:
    """ae-speed v1.1 `long`: per target, ONE natural-text filler (frozen corpus v1, needle in the middle) and three
    chat requests sharing it as a cached prefix: (1) the ae-speed v1 story instruction (measures the full prefill and
    the decode), (2) the summary instruction of the old 128K rows (decode and acceptance on the same text), (3) the
    needle question. Only request 1 pays the long prefill; 2 and 3 reuse the KV of the shared prefix."""
    c = Client(base_url, timeout=timeout)
    count = lambda t: len(c._req("/tokenize", {"content": t}, timeout=600).get("tokens", []))   # noqa: E731
    out: dict = {"yardstick": "ae-speed-v1.1-long", "corpus": os.path.basename(LONG_CORPUS)}
    for tgt in targets:
        filler, ntok = natural_filler(tgt - 400, count)            # room for the chat template, suffix and n_gen
        row: dict = {"filler_tokens": ntok}
        for arm, suffix, ng in (("story", LONG_STORY.format(topic=_TOPICS[5]), n_gen), ("summary", LONG_SUMMARY, n_gen),
                                ("needle", LONG_QUESTION, 48)):
            body = {"messages": [{"role": "user", "content": filler + suffix}], "max_tokens": ng, "temperature": 0.0,
                    "top_k": 1, "seed": 42, "cache_prompt": True, "ignore_eos": arm != "needle",
                    "chat_template_kwargs": {"enable_thinking": False}}
            t0 = time.time()
            r = c._req("/v1/chat/completions", body, timeout=timeout)
            t = r.get("timings") or {}
            text = ((r.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            a = {"wall_s": round(time.time() - t0, 1), "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"),
                 "pp": t.get("prompt_per_second"), "tg": t.get("predicted_per_second"), "tg_n": t.get("predicted_n"),
                 "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted"), "text_head": text[:160]}
            a["acceptance"] = (a["draft_accepted"] / a["draft_n"]) if a.get("draft_n") else None
            if arm == "needle":
                a["correct"] = "QA-7319-KESTREL" in text
            row[arm] = a
            log(f"long {tgt // 1024}K {arm}: prompt {a['prompt_n']} (cached {a['cache_n']}) pp {a['pp']} tg {a['tg']} "
                f"acc {a['acceptance']}" + (f" needle {a.get('correct')}" if arm == "needle" else ""))
        row["pp"] = row["story"]["pp"]                               # the full prefill
        out[f"{tgt // 1024}k"] = row
    return out
