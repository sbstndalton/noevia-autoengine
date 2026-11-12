"""Quality gate: a candidate is rejected if it changes output beyond crit's 'preserve' budgets.

G1  teacher-forced, llama.cpp images that ship `perplexity`: --kl-divergence against base logits made
    once per job with the fidelity config; parse mean/p99 KLD, PPL ratio, top-1 agreement.
G2  engine-agnostic, any OpenAI/llama-server endpoint: greedy continuations of fixed synthetic prompts
    with top-k logprobs; compared position by position against the reference candidate up to (and
    including) the first divergence; top-1 agreement + partial KL(ref||cand) over the ref top-k with
    a remainder bucket (a lower bound, as crit-eval's partial_kl).
S   10-item deterministic smoke (exact answers): candidate may lose at most `smoke_drop_max` items vs
    the reference.
"""
from __future__ import annotations

import json
import math
import re

# ------------------------------------------------------------------ G1


def parse_kld(text: str) -> dict:
    """Parse the statistics block printed by `llama perplexity --kl-divergence`."""
    pats = {
        "ppl_q": r"Mean PPL\(Q\)\s*:\s*([\d.]+)",
        "ppl_base": r"Mean PPL\(base\)\s*:\s*([\d.]+)",
        "ppl_ratio": r"Mean PPL\(Q\)/PPL\(base\)\s*:\s*([\d.]+)",
        "kld_mean": r"Mean\s+KLD:\s*(-?[\d.]+)",
        "kld_max": r"Maximum KLD:\s*([\d.]+)",
        "kld_p99": r"99\.0%\s+KLD:\s*([\d.]+)",
        "kld_p999": r"99\.9%\s+KLD:\s*([\d.]+)",
        "top1": r"Same top p:\s*([\d.]+)",
    }
    out = {}
    for k, p in pats.items():
        m = re.search(p, text)
        if m:
            out[k] = float(m.group(1))
    if "top1" in out:
        out["top1"] /= 100.0
    if "ppl_ratio" not in out and out.get("ppl_q") and out.get("ppl_base"):
        out["ppl_ratio"] = out["ppl_q"] / out["ppl_base"]
    return out


# ------------------------------------------------------------------ G2


def steps_from_completion(resp: dict) -> list[dict]:
    """Normalise llama-server /completion probabilities (new and old formats) and OpenAI logprobs to
    [{id|tok, top: {key: logprob}}]."""
    steps = []
    probs = resp.get("completion_probabilities")
    if probs:
        for p in probs:
            if "top_logprobs" in p:
                top = {str(t.get("id", t.get("token"))): float(t["logprob"]) for t in p["top_logprobs"]}
                steps.append({"tok": str(p.get("id", p.get("token"))), "top": top})
            elif "probs" in p:          # old format: probabilities, token strings
                top = {t["tok_str"]: math.log(max(t["prob"], 1e-12)) for t in p["probs"]}
                steps.append({"tok": p.get("content", ""), "top": top})
        return steps
    ch = (resp.get("choices") or [{}])[0]
    lp = (ch.get("logprobs") or {})
    if lp.get("content"):
        for c in lp["content"]:
            top = {t["token"]: float(t["logprob"]) for t in c.get("top_logprobs", [])}
            steps.append({"tok": c["token"], "top": top})
    elif lp.get("top_logprobs"):
        for tok, top in zip(lp.get("tokens", []), lp["top_logprobs"]):
            steps.append({"tok": tok, "top": {k: float(v) for k, v in top.items()}})
    return steps


def partial_kl(ref_top: dict, cand_top: dict) -> float:
    """KL(ref || cand) on the partition {ref top-k tokens, rest}; missing cand probabilities are bounded
    above by the cand's smallest listed probability, so the result is a lower bound."""
    if not ref_top or not cand_top:
        return float("nan")
    q_floor = min(math.exp(v) for v in cand_top.values())
    kl = 0.0
    p_sum = q_sum = 0.0
    for t, lp in ref_top.items():
        p = math.exp(lp)
        q = math.exp(cand_top[t]) if t in cand_top else q_floor
        p_sum += p
        q_sum += q
        if p > 0:
            kl += p * (math.log(p) - math.log(max(q, 1e-12)))
    p_rest = max(0.0, 1.0 - p_sum)
    q_rest = max(1e-12, 1.0 - min(q_sum, 1.0))
    if p_rest > 1e-9:
        kl += p_rest * (math.log(p_rest) - math.log(q_rest))
    return max(0.0, kl)


def compare_g2(ref: list[list[dict]], cand: list[list[dict]]) -> dict:
    """ref/cand: per prompt, the list of steps. Returns aligned-position statistics."""
    kls, agree, positions, prefix = [], 0, 0, []
    exact = 0
    for r_steps, c_steps in zip(ref, cand):
        n = 0
        for r, c in zip(r_steps, c_steps):
            positions += 1
            rt = max(r["top"], key=r["top"].get) if r["top"] else r["tok"]
            ct = max(c["top"], key=c["top"].get) if c["top"] else c["tok"]
            agree += rt == ct
            k = partial_kl(r["top"], c["top"])
            if not math.isnan(k):
                kls.append(k)
            if r["tok"] != c["tok"]:
                break
            n += 1
        prefix.append(n)
        exact += int(n == len(r_steps) == len(c_steps))
    kls.sort()
    return {"positions": positions, "top1": agree / positions if positions else float("nan"),
            "kl_mean": sum(kls) / len(kls) if kls else float("nan"),
            "kl_p99": kls[min(len(kls) - 1, int(0.99 * len(kls)))] if kls else float("nan"),
            "kl_max": kls[-1] if kls else float("nan"),
            "mean_prefix": sum(prefix) / len(prefix) if prefix else 0.0,
            "exact_prompts": exact, "prompts": len(prefix)}


# ------------------------------------------------------------------ smoke

SMOKE = [
    ("What is 17*23? Answer with just the number.", r"\b391\b"),
    ("Compute (48/6) + 7*3. Answer with just the number.", r"\b29\b"),
    ("List the first five prime numbers separated by commas and nothing else.", r"2\s*,\s*3\s*,\s*5\s*,\s*7\s*,\s*11"),
    ("Reverse the string 'autoengine'. Output only the reversed string.", r"enigneotua"),
    ('Return a JSON object with key "name" set to "QA-Tester" and key "count" set to 3. Output only the JSON.', "json"),
    ("What does this Python code print?\nprint(sum(i*i for i in range(5)))\nAnswer with just the output.", r"\b30\b"),
    ("Write exactly three words, all in uppercase letters, and nothing else.", "three_upper"),
    ("What is the chemical symbol for gold? Answer with just the symbol.", r"\bAu\b"),
    ("If all bloops are razzies and all razzies are lazzies, are all bloops lazzies? Answer yes or no.", r"(?i)\byes\b"),
    ("How many minutes are in 3.5 hours? Answer with just the number.", r"\b210\b"),
]


def strip_think(text: str) -> str:
    text = re.sub(r"(?s)<think>.*?</think>", "", text)
    text = text.split("</think>")[-1]
    return text.strip()


def check_smoke(i: int, text: str) -> bool:
    _, chk = SMOKE[i]
    t = strip_think(text)
    if chk == "json":
        m = re.search(r"\{.*\}", t, re.S)
        if not m:
            return False
        try:
            o = json.loads(m.group(0))
        except ValueError:
            return False
        return o.get("name") == "QA-Tester" and o.get("count") == 3
    if chk == "three_upper":
        words = re.findall(r"[A-Za-z']+", t)
        return len(words) == 3 and all(w.isupper() for w in words)
    return re.search(chk, t) is not None


# ------------------------------------------------------------------ gate


def gate(result: dict, ref_result: dict | None, thresholds: dict, is_reference: bool) -> dict:
    checks, reasons = {}, []
    g1 = result.get("g1")
    if g1 and g1.get("kld_mean") is not None:
        ok = (g1["kld_mean"] <= thresholds["kld_mean"] and g1.get("kld_p99", 0) <= thresholds["kld_p99"]
              and g1.get("ppl_ratio", 1) <= thresholds["ppl_ratio"] and g1.get("top1", 1) >= thresholds["top1_min"])
        checks["g1"] = ok
        if not ok:
            reasons.append(f"G1 KLD {g1}")
    if not is_reference:
        if ref_result and ref_result.get("g2_steps") and result.get("g2_steps"):
            g2 = compare_g2(ref_result["g2_steps"], result["g2_steps"])
            rp, cp = ref_result.get("g2_prompt_tokens"), result.get("g2_prompt_tokens")
            if rp and cp:
                g2["prompt_tokens_match"] = sum(1 for a, b in zip(rp, cp) if a == b) / max(1, len(rp))
            result["g2_vs_ref"] = g2
            if g2["positions"] < 50:
                checks["g2"] = False
                reasons.append(f"G2 too few aligned positions ({g2['positions']})")
            else:
                ok = g2["top1"] >= thresholds["g2_top1_min"] and (
                    math.isnan(g2["kl_mean"]) or g2["kl_mean"] <= thresholds["g2_kl_mean"])
                checks["g2"] = ok
                if not ok:
                    reasons.append(f"G2 top1 {g2['top1']:.3f} kl {g2['kl_mean']:.4f}")
        else:
            checks["g2"] = False
            reasons.append("G2 missing (no reference or no candidate samples)")
        rs = (ref_result or {}).get("smoke", {}).get("score")
        cs = result.get("smoke", {}).get("score")
        if rs is not None and cs is not None:
            ok = cs >= rs - thresholds.get("smoke_drop_max", 1)
            checks["smoke"] = ok
            if not ok:
                reasons.append(f"smoke {cs}/10 vs reference {rs}/10")
        else:
            checks["smoke"] = False
            reasons.append("smoke missing")
    else:
        cs = result.get("smoke", {}).get("score")
        checks["smoke"] = cs is not None and cs >= 7
        if not checks["smoke"]:
            reasons.append(f"reference smoke {cs}/10 < 7: model or server broken")
    return {"pass": all(checks.values()) and bool(checks), "checks": checks, "reasons": reasons}
