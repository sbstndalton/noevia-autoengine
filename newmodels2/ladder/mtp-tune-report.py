#!/usr/bin/env python3
"""Report and verdict for the mtptune ladder step (see mtp-tune.sh).

usage: mtp-tune-report.py report --out DIR --model CONF [--min-gain 3] [--min-tokens 256]
       mtp-tune-report.py has-builtin MODEL.gguf      exit 0 if the model file carries its own MTP head

Reads DIR/arms/<arm>/{arm.json, t<temp>/results.json, metrics-*.txt} and writes DIR/results.json, DIR/summary.md
and DIR/verdict.txt (one line).

The rule. A draft depth wins only if all of these hold, at temperature 0, with the default greedy draft:
  - the arm ran with no failed request;
  - every generated text is identical to the no-drafting text for the same prompt (no mismatch);
  - the no-drafting text itself was repeatable (the closing baseline matches the first one);
  - decode speed is not below no-drafting at any prompt size, and the mean gain (geometric mean over the prompt
    sizes of median decode tokens/s against no-drafting) is above the bar (3 percent);
  - the baseline generated at least 256 tokens per request.
If two baselines ran, the faster one is the bar. The highest gain wins; a tie goes to the smaller depth.
Otherwise the verdict is "no drafting". The sampling-temperature table is extra information, not part of the rule.
"""
import argparse, glob, json, math, os, re, statistics, struct, sys


def has_builtin(path):
    T = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def rs(f):
        n, = struct.unpack("<Q", f.read(8)); return f.read(n).decode("utf-8", "replace")

    def rv(f, t):
        if t == 8: return rs(f)
        if t == 9:
            et, n = struct.unpack("<IQ", f.read(12))
            if et in T:
                f.seek(struct.calcsize(T[et]) * n, 1); return None
            for _ in range(n): rv(f, et)
            return None
        return struct.unpack(T[t], f.read(struct.calcsize(T[t])))[0]
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF": return False
            _ver, _nt, nkv = struct.unpack("<IQQ", f.read(20))
            for _ in range(nkv):
                k = rs(f); t, = struct.unpack("<I", f.read(4)); v = rv(f, t)
                if k.endswith(".nextn_predict_layers"): return bool(v and v > 0)
    except Exception:
        return False
    return False


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def metric_counters(path):
    out = {"per_pos": {}}
    try:
        for line in open(path, encoding="utf-8", errors="replace"):
            m = re.match(r'llamacpp:spec_decode_num_accepted_tokens_per_pos_total\{position="(\d+)"\}\s+([0-9.eE+-]+)', line)
            if m: out["per_pos"][int(m.group(1))] = float(m.group(2)); continue
            m = re.match(r"llamacpp:(spec_decode_num_draft_tokens_total|spec_decode_num_accepted_tokens_total|spec_decode_num_drafts_total)\s+([0-9.eE+-]+)", line)
            if m: out[m.group(1)] = float(m.group(2))
    except OSError:
        return None
    return out


def metric_delta(adir, temp):
    b = metric_counters(os.path.join(adir, f"metrics-before-t{temp}.txt")); a = metric_counters(os.path.join(adir, f"metrics-after-t{temp}.txt"))
    if not a or not b or "spec_decode_num_drafts_total" not in a: return None
    steps = a["spec_decode_num_drafts_total"] - b.get("spec_decode_num_drafts_total", 0)
    if steps <= 0: return None
    pos = [a["per_pos"][i] - b["per_pos"].get(i, 0) for i in sorted(a["per_pos"])]
    return {"verify_steps": int(steps), "accept_per_pos": [round(p / steps, 4) for p in pos],
            "mean_accepted_per_step": round((a.get("spec_decode_num_accepted_tokens_total", 0) - b.get("spec_decode_num_accepted_tokens_total", 0)) / steps, 3)}


def load_arm(adir):
    try: arm = json.load(open(os.path.join(adir, "arm.json")))
    except Exception: arm = {"arm": os.path.basename(adir), "depth": None, "mode": "?", "status": "no_arm_record"}
    arm["temps"] = {}
    for rj in sorted(glob.glob(os.path.join(adir, "t*", "results.json"))):
        temp = os.path.basename(os.path.dirname(rj))[1:]
        try: data = json.load(open(rj))
        except Exception: continue
        rows = data.get("rows", []); sizes = {}
        for target in data.get("meta", {}).get("sizes", []):
            rs = [r for r in rows if r["target"] == target and r["status"] != "error"]
            wall = []
            for r in rs:
                first = min([x for x in (r.get("ttft_reasoning_s"), r.get("ttft_content_s")) if x is not None], default=None)
                if first is not None and r.get("completion_tokens") and r["wall_s"] > first:
                    wall.append((r["completion_tokens"] - 1) / (r["wall_s"] - first))
            dn = sum(r.get("draft_n") or 0 for r in rs); da = sum(r.get("draft_n_accepted") or 0 for r in rs)
            sizes[str(target)] = {"n": len(rs), "errors": sum(r["status"] == "error" for r in rows if r["target"] == target),
                                  "prompt_tokens": med([r.get("prompt_tokens") for r in rs]),
                                  "completion_tokens": med([r.get("completion_tokens") for r in rs]),
                                  "min_completion_tokens": min([r.get("completion_tokens") or 0 for r in rs], default=0),
                                  "decode_tps": med([r.get("decode_tps") for r in rs]), "wall_decode_tps": med(wall),
                                  "draft_n": dn, "draft_n_accepted": da, "accept_rate": round(da / dn, 4) if dn else None}
        dn = sum(s["draft_n"] for s in sizes.values()); da = sum(s["draft_n_accepted"] for s in sizes.values())
        arm["temps"][temp] = {"sizes": sizes, "errors": sum(s["errors"] for s in sizes.values()), "requests": len(rows),
                              "draft_n": dn, "draft_n_accepted": da, "accept_rate": round(da / dn, 4) if dn else None,
                              "per_pos": metric_delta(adir, temp),
                              "texts": {f'{r["target"]}/{r["run"]}': {"prompt": r.get("prompt_sha256"), "text": r.get("text_sha256"), "full": r.get("text_full"),
                                                                     "tokens": r.get("completion_tokens")} for r in rows if r["status"] != "error"}}
    return arm


def text_check(base, other):
    """Compare temperature-0 texts of one arm with the baseline. Returns counts and the first difference."""
    out = {"compared": 0, "mismatch": 0, "prompt_differs": 0, "missing": 0, "details": []}
    bt = base["temps"].get("0", {}).get("texts", {}); ot = other["temps"].get("0", {}).get("texts", {})
    for key, b in sorted(bt.items()):
        o = ot.get(key)
        if o is None or o.get("text") is None or b.get("text") is None: out["missing"] += 1; continue
        if o["prompt"] != b["prompt"]: out["prompt_differs"] += 1; continue
        out["compared"] += 1
        if o["text"] != b["text"]:
            out["mismatch"] += 1
            x, y = b.get("full") or "", o.get("full") or ""
            i = next((k for k in range(min(len(x), len(y))) if x[k] != y[k]), min(len(x), len(y)))
            out["details"].append({"prompt": key, "first_diff_char": i, "base_chars": len(x), "arm_chars": len(y),
                                   "base_at": x[max(0, i - 30):i + 30], "arm_at": y[max(0, i - 30):i + 30]})
    return out


def gain(arm, temp, bar):
    """Per-size ratio and geometric-mean gain of an arm against the no-drafting bar at one temperature."""
    sizes = arm["temps"].get(temp, {}).get("sizes", {}); ratios = {}
    for size, b in bar.items():
        v = sizes.get(size, {}).get("decode_tps")
        if v is None or not b: return None
        ratios[size] = v / b
    if not ratios: return None
    g = math.exp(sum(math.log(r) for r in ratios.values()) / len(ratios))
    return {"ratios": {k: round(v, 4) for k, v in ratios.items()}, "gain_pct": round((g - 1) * 100, 2), "min_ratio": round(min(ratios.values()), 4)}


def pct(x): return "n/a" if x is None else f"{x * 100:.1f}%"
def num(x, d=1): return "n/a" if x is None else f"{x:.{d}f}"
def sgn(x): return "n/a" if x is None else f"{x:+.1f}%"


def report(a):
    arms = {}
    for adir in sorted(glob.glob(os.path.join(a.out, "arms", "*"))):
        if os.path.isdir(adir):
            arm = load_arm(adir); arms[arm["arm"]] = arm
    base, base2 = arms.get("base"), arms.get("base2")
    temps = sorted({t for arm in arms.values() for t in arm["temps"]}, key=float)
    res = {"model": a.model, "min_gain_pct": a.min_gain, "min_tokens": a.min_tokens, "temps": temps, "problems": []}
    lines = [f"# MTP depth tuning: {a.model}", ""]
    cfg = os.path.join(a.out, "run-config.txt")
    if os.path.exists(cfg): lines += ["Run: `" + open(cfg).read().strip() + "`", ""]
    verdict = None; winner = None
    if not base or base.get("status") != "ok" or "0" not in base["temps"]:
        verdict = "no drafting (the no-drafting baseline did not finish, so nothing was compared)"; res["problems"].append("baseline_failed")
    bars = {}
    if verdict is None:
        for t in temps:
            bars[t] = {}
            for size, s in base["temps"].get(t, {}).get("sizes", {}).items():
                v = [s.get("decode_tps")]
                if base2 and base2.get("status") == "ok": v.append(base2["temps"].get(t, {}).get("sizes", {}).get(size, {}).get("decode_tps"))
                v = [x for x in v if x]; bars[t][size] = max(v) if v else None
        sizes0 = list(base["temps"]["0"]["sizes"])
        short = [s for s in sizes0 if (base["temps"]["0"]["sizes"][s]["completion_tokens"] or 0) < a.min_tokens]
        if short: res["problems"].append("baseline_generated_under_%d_tokens_at_%s" % (a.min_tokens, ",".join(short)))
        control = text_check(base, base2) if base2 and "0" in base2.get("temps", {}) else None
        res["control"] = control
        if control is None: res["problems"].append("no_closing_baseline")
        elif control["mismatch"] or control["prompt_differs"] or not control["compared"]: res["problems"].append("baseline_text_not_repeatable")
        drift = gain(base2, "0", {k: base["temps"]["0"]["sizes"][k]["decode_tps"] for k in sizes0}) if base2 and "0" in base2.get("temps", {}) else None
        res["baseline_drift_pct"] = drift["gain_pct"] if drift else None

        # ---- temperature 0: the rule
        lines += ["## Temperature 0 (this decides)", "",
                  "Decode tokens/s is the median of the runs, from the server's own timing. Gain is against no drafting. "
                  "Acceptance is accepted draft tokens / drafted tokens. Same text = generated text identical to no drafting for the same prompt.", "",
                  "| arm | draft depth | " + " | ".join(f"decode t/s at {base['temps']['0']['sizes'][s]['prompt_tokens']} prompt tokens" for s in sizes0) +
                  " | mean gain | acceptance | accepted per position | tokens per verify step | same text | failed requests | status |",
                  "|---|---|" + "---|" * (len(sizes0) + 7)]
        cands = []
        for name in sorted(arms, key=lambda n: (n.startswith("p"), arms[n].get("depth") or 0, n)):
            arm = arms[name]; t0 = arm["temps"].get("0")
            if t0 is None: continue
            g = gain(arm, "0", bars["0"]) if name not in ("base", "base2") else None
            tc = text_check(base, arm) if name != "base" else None
            arm["text_check"] = tc; arm["gain_t0"] = g
            pp = t0.get("per_pos")
            same = "reference" if name == "base" else ("not compared" if not tc or not tc["compared"] else f"{tc['compared'] - tc['mismatch']}/{tc['compared']}")
            lines.append(f"| {name} | {arm.get('depth')} | " + " | ".join(num(t0["sizes"].get(s, {}).get("decode_tps")) for s in sizes0) +
                         f" | {sgn(g['gain_pct']) if g else ('reference' if name == 'base' else sgn(res['baseline_drift_pct']) + ' (drift)')} | {pct(t0['accept_rate'])} | "
                         f"{', '.join(pct(p) for p in pp['accept_per_pos']) if pp else 'n/a'} | {num(1 + pp['mean_accepted_per_step'], 2) if pp else 'n/a'} | "
                         f"{same} | {t0['errors']} | {arm.get('status')} |")
            if name.startswith("g") and g:
                ok = (arm.get("status") == "ok" and t0["errors"] == 0 and tc and tc["compared"] > 0 and tc["mismatch"] == 0 and tc["prompt_differs"] == 0
                      and tc["missing"] == 0 and g["min_ratio"] >= 1.0 and g["gain_pct"] > a.min_gain)
                cands.append((ok, g["gain_pct"], -arm["depth"], name))
        lines.append("")
        mism = [(n, arms[n]["text_check"]) for n in arms if arms[n].get("text_check") and arms[n]["text_check"]["mismatch"]]
        for n, tc in mism:
            for d in tc["details"]:
                lines.append(f"- Text mismatch, arm {n}, prompt {d['prompt']}: first difference at character {d['first_diff_char']} of {d['base_chars']}. "
                             f"No drafting: `{d['base_at']!r}`. With drafting: `{d['arm_at']!r}`.")
        if mism: lines.append("")
        good = sorted([c for c in cands if c[0]], key=lambda c: (c[1], c[2]), reverse=True)
        best_any = max(cands, key=lambda c: c[1], default=None)
        blocking = [p for p in res["problems"] if p.startswith("baseline_")]
        if blocking:
            verdict = "no drafting (check not valid: " + ", ".join(blocking).replace("_", " ") + ")"
        elif good:
            winner = arms[good[0][3]]
            tc = winner["text_check"]
            verdict = (f"depth {winner['depth']} (greedy draft): {sgn(winner['gain_t0']['gain_pct'])} decode at temperature 0, "
                       f"same text {tc['compared']}/{tc['compared']}, acceptance {pct(winner['temps']['0']['accept_rate'])}")
        elif best_any:
            b = arms[best_any[3]]; tc = b["text_check"]
            why = (f"{tc['mismatch']} of {tc['compared']} texts differ" if tc and tc["mismatch"] else
                   "the arm did not run cleanly" if b.get("status") != "ok" or b["temps"]["0"]["errors"] else
                   f"under the {a.min_gain:g}% bar" if best_any[1] <= a.min_gain else "slower than no drafting at one prompt size")
            verdict = f"no drafting (best was depth {b['depth']} at {sgn(best_any[1])}: {why})"
        else:
            verdict = "no drafting (no draft arm produced a result)"

        # ---- sampling temperature: information only
        for t in [x for x in temps if x != "0"]:
            lines += [f"## Temperature {t} (information, not part of the rule)", "",
                      "Greedy draft: the head proposes its top token; it is kept only if the target samples the same token. "
                      "Probabilistic draft: the head samples a token; the target keeps it with probability min(1, p/q) and resamples from the remainder otherwise. "
                      "Both give the target's own distribution. Texts are not compared here: sampled text differs by design.", "",
                      "| arm | draft depth | draft sampling | " + " | ".join(f"decode t/s at about {s}" for s in bars[t]) + " | mean gain | acceptance | accepted per position | failed requests |",
                      "|---|---|---|" + "---|" * (len(bars[t]) + 4)]
            best = None
            for name in sorted(arms, key=lambda n: (n.startswith("p"), arms[n].get("depth") or 0, n)):
                arm = arms[name]; tt = arm["temps"].get(t)
                if tt is None: continue
                g = gain(arm, t, bars[t]) if name not in ("base", "base2") else None
                arm.setdefault("gain_sampling", {})[t] = g
                pp = tt.get("per_pos")
                lines.append(f"| {name} | {arm.get('depth')} | {arm.get('mode')} | " + " | ".join(num(tt["sizes"].get(s, {}).get("decode_tps")) for s in bars[t]) +
                             f" | {sgn(g['gain_pct']) if g else 'reference'} | {pct(tt['accept_rate'])} | {', '.join(pct(p) for p in pp['accept_per_pos']) if pp else 'n/a'} | {tt['errors']} |")
                if g and arm.get("status") == "ok" and tt["errors"] == 0 and (best is None or g["gain_pct"] > best[0]): best = (g["gain_pct"], name)
            lines.append("")
            if best:
                b = arms[best[1]]; res.setdefault("best_at_sampling_temp", {})[t] = {"arm": best[1], "gain_pct": best[0]}
                if best[0] > a.min_gain: verdict += f"; at temperature {t} the best is depth {b['depth']} {b['mode']} at {sgn(best[0])}"
                else: verdict += f"; at temperature {t} no depth clears the bar (best {sgn(best[0])})"
                if winner is not None:
                    wg = (winner.get("gain_sampling") or {}).get(t)
                    if wg and wg["gain_pct"] < 0: verdict += f" (the temperature-0 winner is {sgn(wg['gain_pct'])} there)"
    verdict = f"{a.model}: {verdict}"
    res["verdict"] = verdict; res["winning_depth"] = winner["depth"] if winner else 0
    for arm in arms.values():
        for tt in arm["temps"].values():
            for v in tt["texts"].values(): v.pop("full", None)          # the full texts stay in arms/<arm>/t0/results.json
    res["arms"] = arms
    notes = ["## How to read this", "",
             f"- A depth wins only if it is more than {a.min_gain:g}% faster than no drafting at temperature 0, is not slower at any prompt size, "
             "and every text is identical to the no-drafting text. Otherwise: no drafting.",
             "- base2 is the same no-drafting run again at the end. If its text differs from base, the text check is not valid. If two baselines ran, the faster one is the bar.",
             "- One kind of task only (a long prose report on mixed text). Acceptance changes with the task: code and copied text accept more, free prose less.",
             "- A text mismatch does not have to mean wrong output. The verify pass scores several tokens in one batch; tiny rounding differences can flip a near tie. The rule still rejects the depth."]
    if res["problems"]: notes.append("- Problems found: " + ", ".join(res["problems"]).replace("_", " ") + ".")
    notrun = [f"{n} ({arms[n].get('status')})" for n in sorted(arms) if arms[n].get("status") != "ok"]
    if notrun: notes.append("- Arms that did not run cleanly, so they cannot win: " + ", ".join(notrun) + ". See arms/<arm>/server.log.")
    out = [lines[0], "", "**Verdict: " + verdict + "**", ""] + lines[2:] + notes
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(out) + "\n")
    open(os.path.join(a.out, "verdict.txt"), "w").write(verdict + "\n")
    print("\n".join(out))
    return 0 if "baseline_failed" not in res["problems"] else 1


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "has-builtin":
        sys.exit(0 if has_builtin(sys.argv[2]) else 1)
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["report"])
    ap.add_argument("--out", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--min-gain", type=float, default=3.0); ap.add_argument("--min-tokens", type=int, default=256)
    sys.exit(report(ap.parse_args()))
