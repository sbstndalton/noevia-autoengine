#!/usr/bin/env python3
"""b50-cache step verdict: candidate result.json vs base result.json (both from tools/cache-profile.py, bench on).

Speed: keep if decode (bench tg or the 4K probe) is > 3 % faster and prefill is not > 3 % slower (ae/iterate.py rule).
Quality: G2 with each prompt's steps re-aligned by token offset (the InferSSD server's streamed chunks coalesce tokens
and carry logprobs for only one of them, so step i is not position i), then ae.quality thresholds (>= 50 positions,
top-1 >= 0.90, partial KL mean <= 0.05); smoke may lose at most 1 item. A run that swapped (lead 06:30Z: system pswpout
> 50k pages during the run; pswpin is a note) or tripped the memory watchdog fails. Offline analysis script (stdlib).

usage: cache-gate.py BASE/result.json CAND/result.json  -> prints one JSON verdict line
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ae.quality import partial_kl  # noqa: E402

NOISE = 0.03


def g2_aligned(ref, cand):
    positions = agree = 0
    kls = []
    for r, c in zip(ref, cand):
        rt = [s["tok"] for s in r]
        ct = [s["tok"] for s in c]
        best = (0, -1.0)
        for gap in range(0, 16):
            n = max(0, min(len(ct), len(rt) - gap) - 1)
            if not n:
                continue
            m = sum(1 for k in range(1, n + 1) if ct[k] == rt[k + gap])
            if m / n > best[1]:
                best = (gap, m / n)
        gap = best[0]
        pairs = [(0, 0)] + [(k + gap, k) for k in range(1, len(ct)) if k + gap < len(rt)]
        for i, j in pairs:
            x, y = r[i], c[j]
            positions += 1
            if x["top"] and y["top"]:
                agree += max(x["top"], key=x["top"].get) == max(y["top"], key=y["top"].get)
                k = partial_kl(x["top"], y["top"])
                if not math.isnan(k):
                    kls.append(k)
            if x["tok"] != y["tok"]:
                break
    return {"positions": positions, "top1": agree / positions if positions else float("nan"),
            "kl_mean": sum(kls) / len(kls) if kls else float("nan"), "kl_max": max(kls) if kls else float("nan")}


def main():
    base, cand = (json.load(open(p)) for p in sys.argv[1:3])
    b, c = base.get("bench") or base, cand.get("bench") or cand
    out = {"base": sys.argv[1], "cand": sys.argv[2]}
    if cand.get("error"):
        out.update(verdict="revert", reason="candidate error: " + str(cand["error"])[:160])
        print(json.dumps(out))
        return
    r = lambda k, a, z: (z.get(k) or 0) / (a.get(k) or 1)  # noqa: E731
    out["tg"] = [b.get("tg"), c.get("tg")]
    out["pp"] = [b.get("pp"), c.get("pp")]
    out["tg4k"] = [base.get("tg4k"), cand.get("tg4k")]
    out["pp4k"] = [base.get("pp4k"), cand.get("pp4k")]
    rtg, rpp, r4k = r("tg", b, c), r("pp", b, c), r("tg4k", base, cand)
    # the 4K probes use the same seeded prompts in the same order in every run, and alternate fast/slow request by
    # request: compare probe i with probe i (paired), reported beside the median of the warm probes
    pa, pc = base.get("tg4k_all") or [], cand.get("tg4k_all") or []
    if pa and pc and len(pa) == len(pc):
        ratios = [y / x for x, y in zip(pa, pc) if x]
        out["tg4k_paired"] = [round(x, 3) for x in ratios]
        out["tg4k_paired_mean"] = round(sum(ratios) / len(ratios), 3)
    out["ratio"] = {"tg": round(rtg, 3), "pp": round(rpp, 3), "tg4k": round(r4k, 3)}
    speeds = [rtg] + ([r4k] if base.get("tg4k") and cand.get("tg4k") else [])
    faster = max(speeds) > 1 + NOISE and rpp > 1 - NOISE and min(speeds) > 1 - NOISE
    g2 = g2_aligned(b.get("g2_steps") or [], c.get("g2_steps") or [])
    out["g2"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in g2.items()}
    g2_ok = g2["positions"] >= 50 and g2["top1"] >= 0.90 and (math.isnan(g2["kl_mean"]) or g2["kl_mean"] <= 0.05)
    sb, sc = (b.get("smoke") or {}).get("score"), (c.get("smoke") or {}).get("score")
    out["smoke"] = [sb, sc]
    smoke_ok = sb is None or (sc is not None and sc >= sb - 1)
    sw = cand.get("swapchk") or []
    pswpout = int(sw[3]) if len(sw) >= 4 and sw[3].lstrip("-").isdigit() else 0
    out["swap_out_mb"] = round(pswpout * 4096 / 2**20, 1)
    # lead 06:30Z: SWAPPED = container memory.swap.current > 200 MB (our runs use --memory-swap = --memory: 0) or system
    # pswpout > 50k pages during the run; system pswpin (other sessions' old swap faulting back) is a note only
    peak_mb = int(sw[4]) if len(sw) >= 6 and sw[4].isdigit() else 0  # new swapchk format: container swap peak
    out["container_swap_peak_mb"] = peak_mb
    swapped = pswpout > 50000 or peak_mb > 200
    out["swap_in_note_mb"] = cand.get("swap_in_mb")
    out["host_mem_min_gb"] = cand.get("host_mem_min_gb")
    quality = g2_ok and smoke_ok
    out["quality"] = "pass" if quality else "fail"
    if swapped:
        out.update(verdict="revert", reason="swapped: failed run, lower the memory plan")
    elif quality and faster:
        out.update(verdict="keep", reason="faster at the same quality")
    else:
        out.update(verdict="revert", reason=("quality fail" if not quality else "not faster than noise"))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
