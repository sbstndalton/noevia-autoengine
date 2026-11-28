#!/usr/bin/env python3
"""Streaming timing run for one served model (ladder copy of flint-gpu1ram-stream.py, with its gaps fixed).

Fixes over the old script:
  - real mixed text (ladder/timing-corpus.txt), a different part of it for every run, not one repeated sentence;
  - records BOTH first-token times: first reasoning token and first visible answer token;
  - max_tokens high enough to reach an answer (default 2048), and requests cut off at the cap are counted
    separately (capped with no answer / capped after the answer began) instead of failing or being mixed in;
  - records prefill speed, decode speed, reasoning tokens and cache_n (must be 0: cold, cache_prompt false).
usage: stream-timing.py --model ALIAS --out DIR [--base URL] [--corpus FILE] [--sizes 1024,4096,14336] [--runs 3] [--max-tokens 2048]
Optional, used by the mtptune step (defaults leave the timing step unchanged):
  --question TEXT   another question after the material;  --temperature T (default 0);
  --full-answers    keep the whole generated text and its sha256 in every row (for a same-text check).
Every row also records the prompt's sha256 and the server's draft counters (draft_n, draft_n_accepted) when it reports them.
Exit 0 if every request produced a first token and a server usage record; exit 1 otherwise.
"""
import argparse, hashlib, json, os, statistics, sys, time, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--base", default="http://127.0.0.1:18095")
ap.add_argument("--corpus", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "timing-corpus.txt"))
ap.add_argument("--sizes", default="1024,4096,14336"); ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--max-tokens", type=int, default=2048); ap.add_argument("--note", default="")
ap.add_argument("--question", default=None); ap.add_argument("--temperature", type=float, default=0.0)
ap.add_argument("--full-answers", action="store_true")
a = ap.parse_args()
QUESTION = "\n\nQuestion: in three sentences, say what kinds of material appear above and name two specific topics it covers."
if a.question: QUESTION = "\n\n" + a.question
INTRO = "Read the material below, then answer the question at the end.\n\n"

def post(path, data, timeout=1800):
    req = urllib.request.Request(a.base + path, json.dumps(data).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)
def ntok(s):
    if not s: return 0
    with post("/tokenize", {"content": s, "add_special": False}, 300) as r: return len(json.load(r)["tokens"])

corpus = open(a.corpus, encoding="utf-8").read()
sizes = [int(x) for x in a.sizes.split(",")]
cpt = len(corpus[:40000]) / ntok(corpus[:40000])          # characters per token for this tokenizer
os.makedirs(a.out, exist_ok=True)
meta = {"model": a.model, "corpus_sha256": hashlib.sha256(corpus.encode()).hexdigest(), "chars_per_token": round(cpt, 3),
        "max_tokens": a.max_tokens, "sizes": sizes, "runs": a.runs, "cache_prompt": False, "temperature": a.temperature,
        "started": time.strftime("%FT%TZ", time.gmtime()), "note": a.note}
rows = []; bad = 0; offset = 0

def save():
    summary = []
    for t in sizes:
        rs = [r for r in rows if r["target"] == t and r["status"] != "error"]
        med = lambda k: (round(statistics.median([r[k] for r in rs if r.get(k) is not None]), 3) if any(r.get(k) is not None for r in rs) else None)
        summary.append({"target": t, "n": len(rs), "prompt_tokens": med("prompt_tokens"),
                        "first_reasoning_s": med("ttft_reasoning_s"), "first_answer_s": med("ttft_content_s"),
                        "prefill_tps": med("prefill_tps"), "decode_tps": med("decode_tps"),
                        "reasoning_tokens": med("reasoning_tokens"), "completion_tokens": med("completion_tokens"),
                        "capped_no_answer": sum(r["status"] == "capped_no_answer" for r in rs),
                        "capped_after_answer": sum(r["status"] == "capped_after_answer" for r in rs),
                        "errors": sum(r["status"] == "error" for r in rows if r["target"] == t)})
    json.dump({"meta": meta, "summary": summary, "rows": rows}, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write(f"# Timing: {a.model}\n\nCold requests (cache_prompt false), medians of {a.runs} runs, max_tokens {a.max_tokens}. "
                "First answer = first visible token. Capped = the request hit max_tokens.\n\n"
                "| prompt tokens | first reasoning s | first answer s | prefill t/s | decode t/s | reasoning tokens | capped, no answer | capped after answer | errors |\n|---|---|---|---|---|---|---|---|---|\n")
        for s in summary:
            f.write("| {prompt_tokens} | {first_reasoning_s} | {first_answer_s} | {prefill_tps} | {decode_tps} | {reasoning_tokens} | {capped_no_answer} | {capped_after_answer} | {errors} |\n".format(**s))

for target in sizes:
    for run in range(a.runs):
        body_target = target - 60                      # room for the intro, the question and the chat template
        chars = int(body_target * cpt)
        if offset + chars > len(corpus): offset = 0
        for _ in range(4):                             # trim or grow until within 1.5% of the target
            n = ntok(corpus[offset:offset + chars])
            if abs(n - body_target) <= 0.015 * body_target: break
            chars = max(200, int(chars * body_target / max(n, 1)))
        text = INTRO + corpus[offset:offset + chars] + QUESTION
        offset += chars                                # the next run reads the next part of the corpus
        payload = {"model": a.model, "messages": [{"role": "user", "content": text}], "max_tokens": a.max_tokens, "temperature": a.temperature,
                   "seed": 42, "stream": True, "stream_options": {"include_usage": True}, "cache_prompt": False}
        row = {"target": target, "run": run + 1, "status": "error", "prompt_sha256": hashlib.sha256(text.encode()).hexdigest()}
        start = time.monotonic(); t_reason = t_content = None; usage = {}; timing = {}; finish = None; answer = ""; reasoning = ""
        try:
            with post("/v1/chat/completions", payload) as resp:
                for raw in resp:
                    if not raw.startswith(b"data:"): continue
                    datum = raw[5:].strip()
                    if datum == b"[DONE]": break
                    d = json.loads(datum); usage = d.get("usage") or usage; timing = d.get("timings") or timing
                    for ch in d.get("choices", []):
                        delta = ch.get("delta") or {}; c = delta.get("content") or ""; r = delta.get("reasoning_content") or ""
                        if delta.get("tool_calls") and not c: c = " "
                        now = time.monotonic() - start
                        if r and t_reason is None: t_reason = now
                        if c and t_content is None: t_content = now
                        answer += c; reasoning += r; finish = ch.get("finish_reason") or finish
            wall = time.monotonic() - start
            capped = finish == "length"
            status = "ok" if not capped else ("capped_after_answer" if t_content is not None else "capped_no_answer")
            if not usage.get("prompt_tokens") or (t_reason is None and t_content is None): status = "error"; row["error"] = "no usage record or no first token"
            row.update({"status": status, "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                        "ttft_reasoning_s": t_reason, "ttft_content_s": t_content, "wall_s": round(wall, 3), "finish_reason": finish,
                        "prefill_tps": timing.get("prompt_per_second"), "decode_tps": timing.get("predicted_per_second"),
                        "prompt_ms": timing.get("prompt_ms"), "cache_n": timing.get("cache_n"),
                        "reasoning_tokens": ntok(reasoning), "answer_tokens": ntok(answer), "answer": answer[:200],
                        "predicted_n": timing.get("predicted_n"), "predicted_ms": timing.get("predicted_ms"),
                        "draft_n": timing.get("draft_n"), "draft_n_accepted": timing.get("draft_n_accepted")})
            if a.full_answers:
                full = reasoning + "\x00" + answer    # reasoning and answer, kept apart
                row.update({"text_sha256": hashlib.sha256(full.encode()).hexdigest(), "text_full": full})
        except Exception as e:                         # keep going: one bad request must not hide the others
            row["error"] = repr(e)[:300]
        if row["status"] == "error": bad += 1
        rows.append(row); save()
        print(json.dumps({k: row.get(k) for k in ("target", "run", "status", "prompt_tokens", "ttft_reasoning_s", "ttft_content_s", "prefill_tps", "decode_tps", "reasoning_tokens", "completion_tokens", "cache_n", "error")}), flush=True)
meta["finished"] = time.strftime("%FT%TZ", time.gmtime()); save()
print(open(os.path.join(a.out, "summary.md")).read())
sys.exit(1 if bad else 0)
