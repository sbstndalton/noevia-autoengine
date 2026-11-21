#!/usr/bin/env python3
"""Usage burn tracker (owner 2026-11-20). Run at every check-in by B50 and Noevia threads.
Appends a sample to agents/usage-log.tsv, computes burn per hour between samples for Claude weekly
and Codex weekly (Codex has no 5h window), projects to each reset, prints a recommended model level.
Usage: usage-burn.py [--no-log]"""
import datetime as dt, glob, json, os, re, subprocess, sys
WORK = os.path.expanduser("~/noevia-work"); LOG = f"{WORK}/agents/usage-log.tsv"
CLAUDE_RESET = dt.datetime(2026, 11, 23, 23, 0, tzinfo=dt.timezone.utc)
STOP = 0.97
now = dt.datetime.now(dt.timezone.utc)
def claude_u():
    sys.path.insert(0, f"{WORK}/agents/bin")
    import importlib.machinery, importlib.util
    l = importlib.machinery.SourceFileLoader("router", f"{WORK}/agents/bin/agent-router.py")
    s = importlib.util.spec_from_loader("router", l); m = importlib.util.module_from_spec(s); l.exec_module(m)
    return m.utilization()
def codex_u():
    fs = sorted(glob.glob(os.path.expanduser("~/.codex/sessions/*/*/*/*.jsonl")), key=os.path.getmtime, reverse=True)[:3]
    for f in fs:
        txt = open(f, "rb").read()[-400000:].decode("utf8", "ignore")
        m = re.findall(r'"used_percent":([0-9.]+),"window_minutes":(\d+),"resets_at":(\d+)', txt)
        if m:
            u, w, r = m[-1]
            return float(u) / 100, dt.datetime.fromtimestamp(int(r), dt.timezone.utc)
    return None, None
cu = claude_u(); xu, xr = codex_u()
if "--codex-pct" in sys.argv:  # owner-supplied real figure (Mac-side agents are invisible to the MS02 session files)
    xu = float(sys.argv[sys.argv.index("--codex-pct")+1]) / 100
    xr = xr or dt.datetime(2026, 11, 27, 1, 48, tzinfo=dt.timezone.utc)
rows = []
if os.path.exists(LOG):
    for ln in open(LOG):
        p = ln.rstrip("\n").split("\t")
        if len(p) >= 3:
            try: rows.append((dt.datetime.fromisoformat(p[0]), float(p[1]) if p[1] != "-" else None, float(p[2]) if p[2] != "-" else None))
            except ValueError: pass
def burn(idx, u):
    # rate per hour vs the newest sample at least 25 min old and not older than 4 h; ignores drops (resets)
    if u is None: return None
    for t, *v in reversed(rows):
        age = (now - t).total_seconds() / 3600
        if 25 / 60 <= age <= 4 and v[idx] is not None:
            d = u - v[idx]
            return d / age if d >= 0 else None
    return None
LAD = {"claude": ["Opus 5.5 medium (high only when needed)", "Opus 5.5 low", "Sonnet 5.5 medium", "Sonnet 5.5 low", "Haiku 5.5 only"],
       "codex": ["Sol 6.2 high", "Sol 6.2 medium", "Sol 6.2 low", "Luna", "pause Codex agents (health only)"]}
def level(u, rate, reset):
    if u is None: return None, None, None
    hrs = max(0.1, (reset - now).total_seconds() / 3600)
    proj = u + (rate or 0) * hrs
    allowed = max(0.0, (STOP - u) / hrs)
    ratio = proj / STOP
    lv = 0 if ratio < 0.80 else 1 if ratio < 0.95 else 2 if ratio < 1.10 else 3 if ratio < 1.40 else 4
    if u >= 0.90: lv = max(lv, 3)
    if u >= STOP: lv = 4
    return lv, proj, allowed
out = []
for name, idx, u, reset in (("claude", 0, cu, CLAUDE_RESET), ("codex", 1, xu, xr)):
    if u is None or reset is None: out.append(f"{name}: no reading"); continue
    r = burn(idx, u); lv, proj, allowed = level(u, r, reset)
    rs = "n/a (first sample)" if r is None else f"{r*100:+.2f}%/h"
    out.append(f"{name}: used {u*100:.1f}% burn {rs} allowed {allowed*100:.2f}%/h projected at reset {proj*100:.0f}% -> L{lv}: {LAD[name][lv]}")
    out.append(f"  _lv_{name}={lv}")
lv = {k: int(v) for k, v in re.findall(r"_lv_(\w+)=(\d)", "\n".join(out))}
print(f"USAGE {now:%Y-%m-%dT%H:%MZ}"); [print(o) for o in out if "_lv_" not in o]
if len(lv) == 2:
    if lv["claude"] - lv["codex"] >= 1: print("SHIFT: Claude is hotter than Codex -> give new work to Sol where possible")
    elif lv["codex"] - lv["claude"] >= 1: print("SHIFT: Codex is hotter than Claude -> give new work to Claude where possible")
    else: print("SHIFT: none (balanced)")
print("Floor: security/auth/data reviews never below Opus medium / Sol medium; downgrade applies to NEW launches only, never stop running work.")
if "--no-log" not in sys.argv:
    with open(LOG, "a") as f:
        f.write(f"{now.isoformat()}\t{cu if cu is not None else '-'}\t{xu if xu is not None else '-'}\n")
