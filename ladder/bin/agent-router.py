#!/usr/bin/env python3
"""Agent router for MS02 (owner order 2026-11-18 ~14:45Z).

Counts the Claude and Codex agents that run, reads the Claude weekly usage,
and hands out agent slots: Noevia (the Rust port) gets as many as possible,
B50 gets at most 1 Opus + 1 Sonnet, Codex is one slot shared by everyone.
Usage must last until the weekly reset (2026-11-23 23:00Z), so the total
Claude slot count shrinks when usage runs ahead of the pace line. It only
decides NEW launches: running Noevia work is never paused or killed.

  agent-router.py            print the allocation (and write agents/ROUTER.state)
  agent-router.py report TEAM "opus=N sonnet=N haiku=N note"
                             a team (b50 / noevia-mac) reports agents that run
                             off MS02, e.g. Mac subagents; kept 45 min
  agent-router.py may TEAM MODEL   exit 0 if TEAM may start one more MODEL agent
"""
import datetime as dt, glob, json, os, re, subprocess, sys

WORK = os.path.expanduser("~/noevia-work")
STATE = f"{WORK}/agents/ROUTER.state"
REPORTS = f"{WORK}/agents/ROUTER.reports.json"
PACE_START = dt.datetime(2026, 11, 18, 10, 22, tzinfo=dt.timezone.utc)
RESET = dt.datetime(2026, 11, 23, 23, 0, tzinfo=dt.timezone.utc)
B50_CAP = {"opus": 1, "sonnet": 1, "haiku": 0}
CODEX_CAP = 5  # owner 2026-11-20: Sol 6.2 is the main agent model (planner, area builders, council, reviewers); Codex reset + higher plan
BASE_TOTAL = 10  # total concurrent Claude sessions at or under the pace line


def now():
    return dt.datetime.now(dt.timezone.utc)


def pace_line(t):
    return min(0.97, 0.25 + 0.0055 * (t - PACE_START).total_seconds() / 3600)


def utilization():
    best = None
    for f in sorted(glob.glob(f"{WORK}/agents/*.log"), key=os.path.getmtime, reverse=True)[:5]:
        try:
            with open(f, "rb") as fh:
                fh.seek(max(0, os.path.getsize(f) - 400_000))
                m = re.findall(rb'"seven_day":\{"utilization":([0-9.]+)', fh.read())
            if m:
                v = float(m[-1])
                best = v if best is None else max(best, v)
        except OSError:
            pass
    return best


def model_kind(args):
    m = re.search(r"--model\s+(\S+)", args)
    name = m.group(1) if m else "claude-opus-5-5"
    for k in ("opus", "sonnet", "haiku", "fable"):
        if k in name:
            return k
    return "opus"


def ms02_agents():
    out = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True).stdout
    counts = {"noevia": {}, "b50": {}}
    codex = 0
    for line in out.splitlines():
        pid, _, args = line.strip().partition(" ")
        if re.match(r"(\S*/)?claude\s+-p\b", args):
            team = "b50" if ("NOEVIA_TEAM=b50" in args or re.search(r"\bB50\b|newmodels2|ladder", args[:120])) and "AREA BUILDER" not in args[:200] else "noevia"
            k = model_kind(args)
            counts[team][k] = counts[team].get(k, 0) + 1
        elif re.match(r"(\S*/)?codex\s+exec\b", args):
            codex += 1
    return counts, codex


def load_reports():
    try:
        with open(REPORTS) as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        data = {}
    # Counts expire after 45 min; the entry and its "at" stay so peer checks
    # can always read each team's last report time (B50 request 2026-11-19 14:42Z).
    cutoff = (now() - dt.timedelta(minutes=45)).isoformat()
    for v in data.values():
        if v.get("at", "") < cutoff:
            v["counts"] = {}
            v["stale"] = True
    return data


def allocation():
    t = now()
    util, line = utilization(), pace_line(t)
    over = (util - line) if util is not None else 0.0
    total = BASE_TOTAL if over <= 0.03 else 9 if over <= 0.06 else 8 if over <= 0.10 else 7
    if util is not None and util >= 0.97:
        total = 0
    counts, codex = ms02_agents()
    reps = load_reports()
    b50 = dict(counts["b50"])
    for k, v in reps.get("b50", {}).get("counts", {}).items():
        b50[k] = b50.get(k, 0) + v
    noevia = dict(counts["noevia"])
    for k, v in reps.get("noevia-mac", {}).get("counts", {}).items():
        noevia[k] = noevia.get(k, 0) + v
    b50_n = sum(b50.values())
    noevia_cap = max(0, total - min(b50_n, sum(B50_CAP.values())))
    return {
        "at": t.strftime("%Y-%m-%dT%H:%MZ"), "util": util, "pace_line": round(line, 3),
        "over_line": round(over, 3), "total_claude_slots": total,
        "noevia": {"running": noevia, "n": sum(noevia.values()), "cap": noevia_cap},
        "b50": {"running": b50, "n": b50_n, "cap": B50_CAP},
        "codex": {"running": codex, "cap": CODEX_CAP},
        "hours_to_reset": round((RESET - t).total_seconds() / 3600, 1),
    }


def may(team, kind):
    a = allocation()
    if a["total_claude_slots"] == 0:
        return False, "97% stop line"
    if kind == "codex":
        return a["codex"]["running"] < CODEX_CAP, f"codex running {a['codex']['running']}/{CODEX_CAP}"
    if kind == "fable":
        return False, "no Fable (owner 2026-11-18)"
    if team == "b50":
        have = a["b50"]["running"].get(kind, 0)
        return have < B50_CAP.get(kind, 0), f"b50 {kind} {have}/{B50_CAP.get(kind, 0)}"
    n, cap = a["noevia"]["n"], a["noevia"]["cap"]
    return n < cap, f"noevia {n}/{cap}"


def main():
    args = sys.argv[1:]
    if args[:1] == ["report"] and len(args) >= 3:
        reps = load_reports()
        c = {k: int(v) for k, v in re.findall(r"(opus|sonnet|haiku)=(\d+)", args[2])}
        reps[args[1]] = {"at": now().isoformat(), "counts": c, "note": args[2][:200]}
        tmp = REPORTS + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(reps, fh)
        os.replace(tmp, REPORTS)
        print("reported", args[1], c)
        return
    if args[:1] == ["may"] and len(args) == 3:
        ok, why = may(args[1], args[2])
        print(("YES " if ok else "NO ") + why)
        sys.exit(0 if ok else 1)
    a = allocation()
    msg = (f"ROUTER {a['at']} claude7d={a['util']} line={a['pace_line']} slots={a['total_claude_slots']} | "
           f"noevia {a['noevia']['n']}/{a['noevia']['cap']} {a['noevia']['running']} | "
           f"b50 {a['b50']['n']}/2 {a['b50']['running']} | codex {a['codex']['running']}/{CODEX_CAP} | "
           f"reset in {a['hours_to_reset']} h")
    flags = []
    if a["b50"]["n"] > 2 or any(a["b50"]["running"].get(k, 0) > v for k, v in B50_CAP.items()):
        flags.append("B50 OVER CAP")
    if a["noevia"]["n"] > a["noevia"]["cap"]:
        flags.append("noevia over cap: launch nothing new until under (do not stop running work)")
    if a["codex"]["running"] > CODEX_CAP:
        flags.append("CODEX OVER CAP")
    if flags:
        msg += " | " + "; ".join(flags)
    print(msg)
    with open(STATE + ".tmp", "w") as fh:
        json.dump(a, fh, indent=1)
    os.replace(STATE + ".tmp", STATE)


if __name__ == "__main__":
    main()
