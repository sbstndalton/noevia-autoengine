#!/usr/bin/env python3
"""Scripted live-test runner (b50-sonnet-live, li69): one command per model, checks run in order, record written to
state/live/<UTC>-<model>/{result.json,record.md}.

  python3 tools/live_test.py run --model 27b [--base http://127.0.0.1:18300]
  python3 tools/live_test.py prebuild --model 27b      (pay the 128K prefill once, save the slot; refuses before 10:00Z,
                                                        when the GPUs are not free; --allow-early overrides, for tests)
  ae live-test run --model flashnext

Checks: a 8-turn chat, b speed (3 short + 3 @4K), c tool call, d needles (default 3 @128K via slot save/restore),
e threshold table + MemAvailable before/after every check. Stdlib only; every request has a deadline; synthetic QA data only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ae.bench import OpenAIClient, synth_text, _TOPICS  # noqa: E402

DEFAULT_BASE = "http://127.0.0.1:18300"
GIB = 1024 ** 3

# li69 thresholds. value None = not a threshold for that model. "floor" is the soft floor (reported, counts as WARN).
THRESHOLDS = {
    "27b": {"tg_4k": 20.0, "tg_short": 21.0, "ttft_warm": 2.0, "needles": 3, "tg_128k": 15.0},
    "flashnext": {"tg_4k": 15.0, "tg_4k_floor": 10.0, "tg_short": 16.0, "tg_128k": 10.0},
}
MEM_AVAILABLE_FLOOR_GB = 18.0
VRAM_HEADROOM_FLOOR_GIB = 0.4
CARD_VRAM_GIB = 16.0            # Arc Pro B50 (ae/probe.py GPU_SPECS); override with --card-gib
MIN_DECODE_TOKENS = 64          # a decode figure from fewer generated tokens is INFO-invalid (lead, 2026-11-14T00:39Z)
LONG_DECODE_TOKENS = 192        # long-context decode run: >= 128 generated tokens with ignore_eos

CHAT_TURNS = [
    "Hi! I'm QA-Tester. We're running a fictional project called Lantern-QA, codename 'Harbor Owl'. Please just acknowledge in one sentence.",
    "The project has three milestones: M1 'Intake form', M2 'Report export', M3 'Audit log'. List them back in one line.",
    "M2 'Report export' is blocked by ticket QA-1042. Who should I ask about it? Suggest a role, not a name, in two sentences.",
    "Draft a two-sentence status update for the team about M1 being done and M2 being blocked.",
    "Give me a three-item checklist for testing the 'Intake form' with synthetic data only.",
    "What is 17 times 23? Answer with the number and one short sentence.",
    "Rewrite the status update from earlier in a more formal tone, still two sentences.",
    "Without me repeating it: what is the project's codename and which ticket blocks M2? Answer in one line.",
]
CHAT_RECALL = ("harbor owl", "qa-1042")        # turn 8 must still know both facts from turns 1 and 3

TOOLS = [
    {"type": "function", "function": {
        "name": "qa_ticket_status", "description": "Look up the status of a synthetic QA ticket.",
        "parameters": {"type": "object", "properties": {"ticket_id": {"type": "string", "description": "e.g. QA-1042"}},
                       "required": ["ticket_id"]}}},
    {"type": "function", "function": {
        "name": "qa_sum_estimates", "description": "Add up a list of task estimates in hours.",
        "parameters": {"type": "object", "properties": {"hours": {"type": "array", "items": {"type": "number"}}},
                       "required": ["hours"]}}},
]
TOOL_PROMPT = "Please check the status of ticket QA-1042 with your tool, then tell me what it says."
TOOL_RESULT = {"ticket_id": "QA-1042", "status": "blocked", "owner_role": "integration lead"}

LC_FILLER = [
    "The ferry timetable was printed on grey card and pinned beside the harbour office door.",
    "Rain came in from the west in the early afternoon and stayed until the tide turned.",
    "A clerk wrote each figure into the ledger twice, once in pencil and once in ink.",
    "The bakery on the corner sold out of rye bread before the second bell rang.",
    "Nobody in the village could remember when the old footbridge had last been painted.",
    "The survey crew marked the depth of the channel every fifty metres along the quay.",
    "Children carried baskets of mussels up the steps while the gulls argued overhead.",
    "The council agreed to move the market stalls closer to the station next spring.",
    "A long table in the library held maps, almanacs and three cups of cold tea.",
    "The lamp keeper logged the wind speed each hour and sent the log to the port authority.",
    "Thick fog delayed the morning boats, so the fishmonger opened his shutters late.",
    "Someone had left a red umbrella on the bench, and it was still there the next day.",
    "The orchard behind the school produced more plums than the teachers could give away.",
    "Repairs to the sea wall were scheduled for the dry weeks in late summer.",
    "The bus driver knew every passenger by name and waited for the slow ones at the gate.",
    "Weather notes from the hill station were copied onto a board outside the post office.",
]
NEEDLE_RESERVE = 1024
NEEDLE_DEPTHS = {1: [0.5], 3: [0.1, 0.5, 0.9]}
NEEDLE_VAULTS = {1: [23], 3: [11, 23, 58]}


# ------------------------------------------------------------------ small helpers
def utc() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def mem_available_gb() -> float | None:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024 / GIB
    except OSError:
        pass
    return None


def gpu_error_lines() -> int | None:
    """Best effort count of GPU error lines in the kernel log (None when unreadable)."""
    try:
        out = subprocess.run(["dmesg"], capture_output=True, text=True, timeout=20)
        if out.returncode != 0:
            return None
        return sum(1 for ln in out.stdout.splitlines() if re.search(r"(i915|xe ).*(error|hang|reset|fail)", ln, re.I))
    except (OSError, subprocess.SubprocessError):
        return None


def vram_resident_gib(container: str) -> dict | None:
    """Resident VRAM per card of the container's main process from the xe driver's DRM fdinfo (same source as
    ae.runner.vram_fdinfo_gib); None when unreadable."""
    try:
        out = subprocess.run(["docker", "exec", container, "sh", "-c",
                              "for f in /proc/1/fdinfo/*; do grep -E 'drm-pdev|drm-resident-vram0' $f; done"],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    per, dev = {}, None
    for line in out.splitlines():
        k, _, v = line.partition(":")
        if k == "drm-pdev":
            dev = v.strip()
        elif k == "drm-resident-vram0" and dev:
            try:
                per[dev] = max(per.get(dev, 0), int(v.split()[0]))
            except (ValueError, IndexError):
                pass
    return {d: round(x / 1048576, 2) for d, x in sorted(per.items())} or None


def vram_headroom(peaks: dict | None, card_gib: float) -> float | None:
    """Smallest per-card headroom (card total minus the peak resident VRAM seen)."""
    return min(card_gib - v for v in peaks.values()) if peaks else None


class Live(OpenAIClient):
    """OpenAIClient plus message-list streaming, tools and the /slots calls."""
    model_name = "ae-demo"

    def stream(self, messages: list, max_tokens: int, timeout: float, cache_prompt: bool = True,
               ignore_eos: bool = False, tools: list | None = None) -> dict:
        body = {"model": self.model_name, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0,
                "top_k": 1, "seed": 42, "stream": True, "stream_options": {"include_usage": True},
                "cache_prompt": cache_prompt, "chat_template_kwargs": {"enable_thinking": False}}
        if ignore_eos:
            body["ignore_eos"] = True
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        t_first = t_last = None
        text, usage, timings = [], {}, {}
        with urllib.request.urlopen(req, timeout=timeout) as r:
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
                usage = ev.get("usage") or usage
                timings = ev.get("timings") or timings
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                    if piece:
                        now = time.time()
                        t_first = t_first or now
                        t_last = now
                        text.append(piece)
            if time.time() - t0 > timeout:
                raise TimeoutError(f"request exceeded {timeout:.0f} s")
        n_out = usage.get("completion_tokens") or len(text)
        out = {"text": "".join(text), "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": n_out,
               "ttft_s": (t_first - t0) if t_first else None, "timings": timings,
               "wall_s": time.time() - t0}
        if t_first and t_last and n_out > 1 and t_last > t_first:
            out["tg"] = (n_out - 1) / (t_last - t_first)
        if t_first and usage.get("prompt_tokens"):
            out["pp"] = usage["prompt_tokens"] / (t_first - t0)
        out["tg_server"] = timings.get("predicted_per_second")
        out["pp_server"] = timings.get("prompt_per_second")
        return out

    def chat_json(self, messages: list, max_tokens: int, timeout: float, tools: list | None = None) -> dict:
        body = {"model": self.model_name, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0,
                "top_k": 1, "seed": 42, "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
        if tools:
            body["tools"] = tools
        return self._req("/v1/chat/completions", body, timeout)

    def slot(self, action: str, filename: str, timeout: float) -> dict:
        return self._req(f"/slots/0?action={action}", {"filename": filename}, timeout)

    def count_tokens(self, text: str) -> int:
        return len(self._req("/tokenize", {"content": text}, 120)["tokens"])

    def n_ctx(self) -> int:
        p = self._req("/props", timeout=30)
        return int(p["default_generation_settings"]["n_ctx"])


# ------------------------------------------------------------------ check a: multi-turn chat
def check_chat(c: Live, turn_timeout: float, th: dict) -> dict:
    msgs, turns = [], []
    for i, q in enumerate(CHAT_TURNS):
        msgs.append({"role": "user", "content": q})
        r = c.stream(msgs, 160, turn_timeout, cache_prompt=True)
        msgs.append({"role": "assistant", "content": r["text"]})
        turns.append({"turn": i + 1, "ttft_s": r["ttft_s"], "tg": r.get("tg"), "tg_server": r.get("tg_server"),
                      "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
                      "text": r["text"]})
    last = turns[-1]["text"].lower()
    recall = all(k in last for k in CHAT_RECALL)
    warm = [t["ttft_s"] for t in turns[1:] if t["ttft_s"] is not None]
    return {"turns": turns, "history_recall": recall, "ttft_warm_median": statistics.median(warm) if warm else None,
            "ttft_warm_max": max(warm) if warm else None}


# ------------------------------------------------------------------ check b: speed
def check_speed(c: Live, req_timeout: float) -> dict:
    short, long4 = [], []
    for i in range(3):
        r = c.stream([{"role": "user", "content": f"Write a long, detailed story about {_TOPICS[i]}."}], 256,
                     req_timeout, cache_prompt=False, ignore_eos=True)
        short.append({"tg": r.get("tg"), "tg_server": r.get("tg_server"), "ttft_s": r["ttft_s"],
                      "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"]})
    for k in range(3):
        r = c.stream([{"role": "user", "content": synth_text(3100, 9100 + k)
                       + f"\n\nIgnore the text above. Write a long, detailed story about {_TOPICS[5 + k]}."}],
                     128, req_timeout, cache_prompt=False, ignore_eos=True)
        long4.append({"tg": r.get("tg"), "tg_server": r.get("tg_server"), "pp": r.get("pp"),
                      "pp_server": r.get("pp_server"), "ttft_s": r["ttft_s"], "prompt_tokens": r["prompt_tokens"],
                      "completion_tokens": r["completion_tokens"]})
    med = lambda rows, k: statistics.median([x[k] for x in rows if x.get(k)]) if any(x.get(k) for x in rows) else None  # noqa: E731
    return {"short": short, "at_4k": long4, "tg_short": med(short, "tg"), "tg_4k": med(long4, "tg"),
            "pp_4k": med(long4, "pp"), "ttft_4k": med(long4, "ttft_s")}


# ------------------------------------------------------------------ check c: tool call
def parse_tool_call(msg: dict, tools: list) -> tuple[bool, str, dict | None]:
    """Well-formed = a tool_call for a declared function, arguments valid JSON, required keys present with a type match."""
    calls = msg.get("tool_calls") or []
    if not calls:
        return False, "no tool_calls in the response", None
    fn = calls[0].get("function") or {}
    declared = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    name = fn.get("name")
    if name not in declared:
        return False, f"unknown function {name!r}", None
    raw = fn.get("arguments")
    try:
        args = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
    except (ValueError, TypeError):
        return False, f"arguments are not valid JSON: {raw!r}", None
    schema = declared[name]
    types = {"string": str, "number": (int, float), "array": list, "object": dict, "boolean": bool}
    for key in schema.get("required", []):
        if key not in args:
            return False, f"missing required argument {key!r}", args
    for key, spec in schema["properties"].items():
        if key in args and not isinstance(args[key], types.get(spec.get("type"), object)):
            return False, f"argument {key!r} has the wrong type", args
    return True, "ok", args


def check_tools(c: Live, timeout: float) -> dict:
    msgs = [{"role": "user", "content": TOOL_PROMPT}]
    r = c.chat_json(msgs, 200, timeout, tools=TOOLS)
    msg = (r.get("choices") or [{}])[0].get("message") or {}
    ok, why, args = parse_tool_call(msg, TOOLS)
    out = {"call_ok": ok, "detail": why, "arguments": args, "tool_call": (msg.get("tool_calls") or [None])[0]}
    if not ok:
        out.update(followup_ok=False, final_text=msg.get("content"))
        return out
    call = msg["tool_calls"][0]
    msgs.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": msg["tool_calls"]})
    msgs.append({"role": "tool", "tool_call_id": call.get("id", "call_0"), "content": json.dumps(TOOL_RESULT)})
    r2 = c.chat_json(msgs, 200, timeout, tools=TOOLS)
    final = ((r2.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    out["final_text"] = final
    out["followup_ok"] = "blocked" in final.lower()
    return out


# ------------------------------------------------------------------ check d: needles with slot save/restore
def build_needle_prompt(target_tokens: int, n_needles: int, tok_per_sentence: float) -> tuple[str, dict[str, str]]:
    """Deterministic haystack of about target_tokens (minus reserve) with n needles at 50% (1) or 10/50/90% (3)."""
    rng = random.Random(f"b50live-haystack-{target_tokens}")
    vaults, depths = NEEDLE_VAULTS[n_needles], NEEDLE_DEPTHS[n_needles]
    crng = random.Random(f"b50live-code-{target_tokens}-{n_needles}")
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    codes = ["".join(crng.choice(letters) for _ in range(3)) + "-" + str(crng.randint(1000, 9999)) for _ in vaults]
    n = int((target_tokens - NEEDLE_RESERVE - 40 * n_needles) // tok_per_sentence)
    sents = [rng.choice(LC_FILLER) for _ in range(n)]
    expected = {}
    for depth, v, code in sorted(zip(depths, vaults, codes), reverse=True):
        sents.insert(int(n * depth), f"Vault {v} access code: {code}.")
        expected[str(v)] = code
    names = ", ".join(f"vault {v}" for v in vaults)
    q = (f"Above is a long archive of synthetic QA notes. Somewhere in it are {n_needles} vault access code(s). "
         f"Report the access code for {names} exactly as written. Output one line per vault in the form "
         f"'Vault N: CODE' and nothing else.")
    return "\n".join(sents) + "\n\n" + q, expected


def needle_recall(answer: str, expected: dict[str, str]) -> tuple[float, list[str]]:
    missed = [v for v, code in expected.items()
              if not re.search(rf"(?<![A-Za-z0-9-]){re.escape(code)}(?![A-Za-z0-9-])", answer)]
    return (len(expected) - len(missed)) / len(expected), missed


def fit_prompt(c: Live, target: int, n_needles: int, tries: int = 4, tol: float = 0.02) -> tuple[str, dict, int]:
    """Scale the filler sentence count until the server tokenizer reports target within tol."""
    tps = c.count_tokens(" ".join(LC_FILLER)) / len(LC_FILLER)
    for _ in range(tries):
        prompt, exp = build_needle_prompt(target, n_needles, tps)
        got = c.count_tokens(prompt)
        if abs(got - target) / target <= tol:
            return prompt, exp, got
        tps *= got / target
    return prompt, exp, got      # best effort; the caller records the real count


def slot_name(tag: str, ctx: int, n: int, prompt: str) -> str:
    return f"live-{re.sub(r'[^A-Za-z0-9_.-]', '_', tag)}-{ctx}-{n}n-{hashlib.sha1(prompt.encode()).hexdigest()[:8]}.bin"


def needle_estimate(ctx: int, restorable: bool, pp_4k: float | None) -> str:
    if restorable:
        return "slot restore (seconds to ~1 min) + one question; no prefill"
    if pp_4k:
        return (f"full prefill: >= {ctx / pp_4k / 60:.0f} min at the 4K prefill rate ({pp_4k:.0f} t/s), "
                f"likely 2-4x longer at depth (the one past 128K run on the 27B took ~6900 s = 115 min)")
    return "full prefill: unknown rate; the one past 128K run on the 27B took ~6900 s (115 min)"


def check_needles(c: Live, ctx: int, n_needles: int, timeout: float, slot_tag: str, pp_4k: float | None,
                  slot_dir: str | None, log=print, prebuild: bool = False) -> dict:
    n_ctx = c.n_ctx()
    if ctx + NEEDLE_RESERVE > n_ctx:
        return {"skipped": f"skipped (n_ctx {n_ctx})", "ctx": ctx}
    prompt, expected, tokens = fit_prompt(c, ctx, n_needles)
    fname = slot_name(slot_tag, ctx, n_needles, prompt)
    host_file = os.path.join(slot_dir, fname) if slot_dir else None
    restorable = bool(host_file and os.path.exists(host_file))
    est = needle_estimate(ctx, restorable, pp_4k)
    log(f"  needles: {n_needles} @ {tokens} tokens (target {ctx}), slot file {fname} "
        f"{'present' if restorable else 'not on disk (will try restore, else prefill and save)'}")
    log(f"  time estimate: {est}; per-check timeout {timeout:.0f} s")
    res = {"ctx": ctx, "needles": n_needles, "prompt_tokens": tokens, "slot_file": fname, "estimate": est,
           "mode": "prefill"}
    t0 = time.time()
    if not prebuild:
        try:
            r = c.slot("restore", fname, min(timeout, 600))
            res["mode"] = "restored"
            res["restore_s"] = time.time() - t0
            res["restore_reply"] = {k: r.get(k) for k in ("n_restored", "n_read", "timings") if k in r}
        except (urllib.error.URLError, OSError, ValueError) as e:
            res["restore_error"] = f"{type(e).__name__}: {e}"
    msgs = [{"role": "user", "content": prompt}]
    r = c.stream(msgs, 96, max(1.0, timeout - (time.time() - t0)), cache_prompt=True)
    res.update(answer=r["text"], ttft_s=r["ttft_s"], tg=r.get("tg"), tg_server=r.get("tg_server"),
               prompt_tokens_server=r["prompt_tokens"], wall_s=time.time() - t0,
               cached_tokens=(r.get("timings") or {}).get("cache_n"))
    res["recall"], res["missed"] = needle_recall(r["text"], expected)
    # decode speed at depth needs >= 128 generated tokens: the answer is ~13 tokens (and a ~100% draft acceptance), so
    # continue the same conversation (prompt cached) with a long free-form request, ignore_eos
    try:
        msgs += [{"role": "assistant", "content": r["text"]},
                 {"role": "user", "content": "Ignore the archive. Write a long, detailed story about a lighthouse keeper."}]
        d = c.stream(msgs, LONG_DECODE_TOKENS, max(1.0, timeout - (time.time() - t0)), cache_prompt=True,
                     ignore_eos=True)
        res["decode_long"] = {"tg": d.get("tg"), "tg_server": d.get("tg_server"),
                              "completion_tokens": d["completion_tokens"],
                              "valid": (d["completion_tokens"] or 0) >= MIN_DECODE_TOKENS}
    except (TimeoutError, urllib.error.URLError, OSError, ValueError) as e:
        res["decode_long"] = {"error": f"{type(e).__name__}: {e}", "valid": False}
    if res["mode"] == "prefill":
        try:
            s = c.slot("save", fname, 600)
            res["saved"] = bool(s)
        except (urllib.error.URLError, OSError, ValueError) as e:
            res["save_error"] = f"{type(e).__name__}: {e}"
    return res


# ------------------------------------------------------------------ e: threshold table
def row(name: str, value, op: str, limit, unit: str = "", soft_floor=None) -> dict:
    if value is None:
        status = "SKIP"
    elif op == ">=":
        status = "PASS" if value >= limit else ("WARN" if soft_floor is not None and value >= soft_floor else "FAIL")
    else:
        status = "PASS" if value <= limit else "FAIL"
    return {"name": name, "value": value, "op": op, "limit": limit, "unit": unit, "status": status}


def threshold_table(model: str, res: dict, ctx: int) -> list[dict]:
    th, rows = THRESHOLDS[model], []
    ck = res["checks"]
    sp, ch, nd = ck.get("speed", {}), ck.get("chat", {}), ck.get("needles", {})
    rows.append(row("decode @4K", sp.get("tg_4k"), ">=", th["tg_4k"], "t/s", th.get("tg_4k_floor")))
    rows.append(row("decode short", sp.get("tg_short"), ">=", th["tg_short"], "t/s"))
    if "ttft_warm" in th:
        rows.append(row("warm TTFT (chat turns 2-8, median)", ch.get("ttft_warm_median"), "<=", th["ttft_warm"], "s"))
    t = ck.get("tools", {})
    rows.append({"name": "tool call well-formed + follow-up", "value": None if not t else bool(t.get("call_ok") and t.get("followup_ok")),
                 "op": "==", "limit": True, "unit": "", "status": "SKIP" if not t else ("PASS" if t.get("call_ok") and t.get("followup_ok") else "FAIL")})
    rows.append({"name": "chat history recall (turn 8)", "value": ch.get("history_recall"), "op": "==", "limit": True, "unit": "",
                 "status": "SKIP" if not ch else ("PASS" if ch.get("history_recall") else "FAIL")})
    full = ctx >= 131072
    if nd and not nd.get("skipped"):
        if "needles" in th and nd.get("needles") == th["needles"] and full:
            rows.append(row(f"needles {nd['needles']}/{nd['needles']} @{ctx // 1024}K", round(nd["recall"] * nd["needles"]), ">=", th["needles"]))
        else:
            rows.append({"name": f"needles @{ctx // 1024}K ({nd['needles']} needle)", "value": round(nd["recall"] * nd["needles"]),
                         "op": ">=", "limit": nd["needles"], "unit": "",
                         "status": "PASS" if nd["recall"] == 1 else "FAIL"})
        dl = nd.get("decode_long") or {}
        tg = dl.get("tg_server") or dl.get("tg")
        if not dl.get("valid"):
            toks = dl.get("completion_tokens")
            rows.append({"name": f"decode @{ctx // 1024}K (INFO-invalid: {toks if toks is not None else 'no'} generated "
                                 f"tokens, need >= {MIN_DECODE_TOKENS})", "value": tg, "op": "info", "limit": None,
                         "unit": "t/s", "status": "INFO"})
        elif full:
            rows.append(row(f"decode @{ctx // 1024}K ({dl['completion_tokens']} tokens)", tg, ">=", th["tg_128k"], "t/s"))
        else:
            rows.append({"name": f"decode @{ctx // 1024}K (info; threshold is for 128K)", "value": tg, "op": "info",
                         "limit": None, "unit": "t/s", "status": "INFO"})
    else:
        rows.append({"name": "needles", "value": None, "op": "", "limit": None, "unit": "", "status": "SKIP"})
    rows.append({"name": "crashes", "value": res["crashes"], "op": "==", "limit": 0, "unit": "",
                 "status": "PASS" if res["crashes"] == 0 else "FAIL"})
    mins = [m["min_gb"] for m in res["mem"] if m.get("min_gb") is not None]
    rows.append(row("MemAvailable minimum", min(mins) if mins else None, ">=", MEM_AVAILABLE_FLOOR_GB, "GB"))
    hr = vram_headroom(res.get("vram_peak_gib"), res.get("card_gib", CARD_VRAM_GIB))
    rows.append(row("VRAM headroom per card (min)", None if hr is None else round(hr, 2), ">=", VRAM_HEADROOM_FLOOR_GIB, "GiB"))
    return rows


def render_md(res: dict, rows: list[dict]) -> str:
    out = [f"# Live test {res['model']} @ {res['started']}", "",
           f"Base `{res['base']}`, ctx check {res['needle_ctx']}, needles {res['needles']}. Overall: **{res['overall']}**", "",
           "| check | value | threshold | status |", "|---|---|---|---|"]
    for r in rows:
        v = "-" if r["value"] is None else (f"{r['value']:.2f}" if isinstance(r["value"], float) else str(r["value"]))
        lim = "-" if r["limit"] is None else f"{r['op']} {r['limit']} {r['unit']}".strip()
        out.append(f"| {r['name']} | {v} {r['unit'] if r['value'] is not None else ''} | {lim} | {r['status']} |")
    out += ["", "## MemAvailable (GB) before / after each check", ""]
    for m in res["mem"]:
        out.append(f"- {m['check']}: {m['before_gb'] if m['before_gb'] is None else round(m['before_gb'], 1)} -> "
                   f"{m['after_gb'] if m['after_gb'] is None else round(m['after_gb'], 1)}")
    w = res.get("warmup")
    if w:
        out += ["", "## Flash-Next warm-up (host)", "", f"- `{w['prewarm_cmd']}` rc={w['prewarm']['rc']}",
                f"- `{w['residency_cmd']}` rc={w['residency']['rc']}", "", "```", w["residency"]["out"].strip(), "```"]
    out += ["", "## Peak resident VRAM per card (GiB, xe fdinfo; card total %.0f)" % res.get("card_gib", CARD_VRAM_GIB), ""]
    out += [f"- {d}: {g}" for d, g in sorted((res.get("vram_peak_gib") or {}).items())] or ["- unreadable (docker exec fdinfo failed)"]
    if res["errors"]:
        out += ["", "## Errors", ""] + [f"- {k}: {v}" for k, v in res["errors"].items()]
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ driver
def run_checks(c: Live, model: str, needle_ctx: int, needles: int, needle_timeout: float, slot_dir: str | None,
               only: list[str] | None, log=print, req_timeout: float = 900.0, vram_fn=None,
               card_gib: float = CARD_VRAM_GIB) -> dict:
    vram_fn = vram_fn or (lambda: None)
    res = {"card_gib": card_gib, "vram_peak_gib": {}, "model": model, "base": c.base, "started": utc(), "needle_ctx": needle_ctx, "needles": needles,
           "checks": {}, "mem": [], "errors": {}, "crashes": 0, "thresholds": THRESHOLDS[model]}
    try:
        info = c._req("/props", timeout=30)
        tag = os.path.basename(str(info.get("model_path") or model)) or model
    except Exception:  # noqa: BLE001
        tag = model
    gpu0 = gpu_error_lines()

    def guarded(name: str, fn):
        if only and name not in only:
            return
        before = mem_available_gb()
        log(f"== check {name}")
        t0 = time.time()
        try:
            res["checks"][name] = fn()
        except (TimeoutError, OSError, urllib.error.URLError, ValueError, KeyError) as e:
            res["errors"][name] = f"{type(e).__name__}: {e}"
            log(f"  {name} failed: {res['errors'][name]}")
            try:
                if c._req("/health", timeout=10).get("status") != "ok":
                    res["crashes"] += 1
            except Exception:  # noqa: BLE001
                res["crashes"] += 1
        after = mem_available_gb()
        for dev, gib in (vram_fn() or {}).items():       # peak resident VRAM per card across the checks
            res["vram_peak_gib"][dev] = max(res["vram_peak_gib"].get(dev, 0), gib)
        pair = [x for x in (before, after) if x is not None]
        res["mem"].append({"check": name, "before_gb": before, "after_gb": after, "min_gb": min(pair) if pair else None,
                           "seconds": round(time.time() - t0, 1)})

    guarded("chat", lambda: check_chat(c, req_timeout, THRESHOLDS[model]))
    guarded("speed", lambda: check_speed(c, req_timeout))
    guarded("tools", lambda: check_tools(c, 300))
    pp = res["checks"].get("speed", {}).get("pp_4k")
    guarded("needles", lambda: check_needles(c, needle_ctx, needles, needle_timeout, tag, pp, slot_dir, log))
    g1 = gpu_error_lines()
    res["gpu_error_lines_delta"] = None if gpu0 is None or g1 is None else g1 - gpu0
    if res["gpu_error_lines_delta"]:
        res["crashes"] += 1
    rows = threshold_table(model, res, needle_ctx)
    res["table"] = rows
    bad = [r for r in rows if r["status"] == "FAIL"]
    res["overall"] = "FAIL" if bad or res["errors"] else "PASS"
    return res


def write_record(res: dict, out_root: str) -> str:
    d = os.path.join(out_root, f"{res['started']}-{res['model']}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "result.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    with open(os.path.join(d, "record.md"), "w") as f:
        f.write(render_md(res, res["table"]))
    return d


def run_warmup(timeout: float = 1800.0) -> dict:
    """Flash-Next page-cache warm-up (cachectl prewarm) then the residency record, both from live_launch.warmup_cmds."""
    import live_launch
    pre, resi = live_launch.warmup_cmds()
    out = {"prewarm_cmd": " ".join(pre), "residency_cmd": " ".join(resi)}
    for key, cmd, tmo in (("prewarm", pre, timeout), ("residency", resi, 300)):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=tmo)
            out[key] = {"rc": p.returncode, "out": (p.stdout + p.stderr)[-2000:]}
        except (OSError, subprocess.SubprocessError) as e:
            out[key] = {"rc": None, "out": f"{type(e).__name__}: {e}"}
    return out


def prebuild_allowed(t: time.struct_time) -> bool:
    """The 128K prebuild needs both cards: only from 10:00Z (UTC clock) on."""
    return (t.tm_hour, t.tm_min) >= (10, 0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "prebuild"])
    ap.add_argument("--model", choices=sorted(THRESHOLDS), required=True)
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--needles", type=int, choices=[1, 3], default=3, help="3 (default) or the 1-needle fallback")
    ap.add_argument("--needle-ctx", type=int, default=131072, help="haystack tokens (default 128K = 131072)")
    ap.add_argument("--needle-timeout", type=float, default=600,
                    help="seconds for the whole needle check (27B 600; Flash-Next callers pass 1000)")
    ap.add_argument("--slot-dir", help="host path of the dir mounted at the container's --slot-save-path (existence check only)")
    ap.add_argument("--only", help="comma list of checks: chat,speed,tools,needles")
    ap.add_argument("--out", default=os.path.join(ROOT, "state", "live"))
    ap.add_argument("--health-wait", type=float, default=900)
    ap.add_argument("--model-name", default="ae-demo")
    ap.add_argument("--allow-early", action="store_true", help="let prebuild run before 10:00Z (tests only)")
    ap.add_argument("--warmup", action="store_true",
                    help="Flash-Next: run the host cachectl prewarm before the checks and record `cachectl residency` (the engine "
                         "must already be up; the prewarm touches the page cache only)")
    ap.add_argument("--container", default="ae-live", help="container whose DRM fdinfo gives per-card resident VRAM")
    ap.add_argument("--card-gib", type=float, default=CARD_VRAM_GIB, help="VRAM per card (Arc Pro B50 = 16)")
    a = ap.parse_args(argv)
    if a.cmd == "prebuild" and not a.allow_early and not prebuild_allowed(time.gmtime()):
        print("prebuild refused: before 10:00Z the GPUs are not free (live window 10:00-13:00Z); 09:00-09:30Z is banned",
              file=sys.stderr)
        return 3
    c = Live(a.base)
    c.model_name = a.model_name
    print(f"live-test {a.cmd} {a.model} @ {a.base}", flush=True)
    c.wait_healthy(a.health_wait)
    if a.cmd == "prebuild":
        # pay the prefill once and save the slot so the live window only pays restore + question
        tag = os.path.basename(str(c._req("/props", timeout=30).get("model_path") or a.model))
        t0 = time.time()
        r = check_needles(c, a.needle_ctx, a.needles, a.needle_timeout, tag, None, a.slot_dir, prebuild=True)
        print(json.dumps({k: r.get(k) for k in ("skipped", "mode", "slot_file", "saved", "save_error", "recall", "wall_s")}))
        print(f"prebuild done in {time.time() - t0:.0f} s")
        return 0 if r.get("saved") or r.get("skipped") else 1
    warm = run_warmup() if a.warmup else None
    res = run_checks(c, a.model, a.needle_ctx, a.needles, a.needle_timeout, a.slot_dir,
                     a.only.split(",") if a.only else None,
                     vram_fn=lambda: vram_resident_gib(a.container), card_gib=a.card_gib)
    if warm:
        res["warmup"] = warm
    d = write_record(res, a.out)
    print(render_md(res, res["table"]))
    print(f"record: {d}")
    return 0 if res["overall"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
