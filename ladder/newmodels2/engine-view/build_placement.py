#!/usr/bin/env python3
"""Build placement.json: static placement per ladder conf, parsed from llama-server load logs.
Read-only on everything outside this folder. Standard library only."""
import glob, json, os, re, sys, time

HOME = os.path.expanduser("~/noevia-work")
MODELS = f"{HOME}/evals/models"
RUNS = f"{HOME}/evals/results/runs"
STATE = f"{HOME}/agents/newmodels2/ladder/state"
LOGS = f"{HOME}/evals/logs"
GGUF_ROOTS = ["/srv/noevia-models", f"{HOME}"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "placement.json")

BUF = re.compile(r"(?:load_tensors|llama_kv_cache|llama_context|sched_reserve|llama_memory_recurrent)\S*:?\s+([A-Za-z_]+\d*)(?:_Mapped)?\s+(model|KV|RS|compute)\s+buffer size\s*=\s*([\d.]+)\s*MiB")
BUF2 = re.compile(r"^\S+\s+\w\s+(\w+):\s+(\S+?)\s+(model|KV|RS|compute) buffer size\s*=\s*([\d.]+) MiB")
HB = re.compile(r"mine_gpu0=(\d+)MiB")
SMOKE = re.compile(r"research budget on GPU0 (\d+) MiB \(plan (\d+)\); args \[(.*?)\]")


def parse_conf(path):
    d = {}
    for line in open(path, errors="replace"):
        m = re.match(r'^([A-Z_0-9]+)=(.*)$', line.strip())
        if m:
            d[m.group(1)] = m.group(2).strip().strip('"')
    return d


def dev_name(raw):
    r = raw.upper()
    if r.startswith("CPU") or "HOST" in r:
        return "host"
    m = re.search(r"(\d+)$", r)
    return f"gpu{m.group(1)}" if m else r.lower()


def parse_log(path):
    w, kv, comp, rs = {}, {}, {}, {}
    found = False
    for line in open(path, errors="replace"):
        m = BUF2.match(line)
        if not m:
            continue
        dev, kind, mib = dev_name(m.group(2)), m.group(3), float(m.group(4))
        tgt = {"model": w, "KV": kv, "compute": comp, "RS": rs}[kind]
        tgt[dev] = round(tgt.get(dev, 0) + mib, 1)
        found = True
    return (found, w, kv, comp, rs)


def find_logs(conf):
    pats = [f"{RUNS}/*/{conf}/server-*.log", f"{RUNS}/*/*/server-*.log" if False else None,
            f"{STATE}/{conf}*.server.log", f"{HOME}/agents/newmodels2/*/{conf}/server*.log"]
    out = []
    for p in pats:
        if p:
            out += glob.glob(p)
    return sorted(out, key=os.path.getmtime, reverse=True)


def gguf_size(rel):
    for root in GGUF_ROOTS:
        p = os.path.join(root, rel)
        if os.path.exists(p):
            return round(os.path.getsize(p) / 1048576, 1)
    return None


def measured_gpu0(conf):
    """Max 'mine_gpu0' MiB heartbeat seen in this conf's job logs (real measurement, GPU0 only)."""
    best, plan = None, None
    for p in glob.glob(f"{LOGS}/*-{conf}-*.log"):
        try:
            txt = open(p, errors="replace").read()
        except OSError:
            continue
        for m in HB.finditer(txt):
            v = int(m.group(1))
            if v > 100 and (best is None or v > best):
                best = v
        m = SMOKE.search(txt)
        if m:
            plan = {"gpu0_budget_mib": int(m.group(1)), "gpu0_plan_mib": int(m.group(2)), "args": m.group(3)}
    return best, plan


def estimate_placement(e):
    """No measured per-device bytes: split the GGUF file size by the requested ratio (illustrative, labelled as such)."""
    size = e["gguf_mib"]
    ts = e.get("requested_ts") or [1, 1]
    two = e["devices"] in ("both", "01") or e["split_mode"] in ("tensor",) or len(ts) > 1 and e["devices"] != "0"
    w = {}
    if not two:
        dev = "gpu1" if e["devices"] == "1" else "gpu0"
        w[dev] = size
    else:
        t = sum(ts[:2]) or 2
        w = {"gpu0": round(size * ts[0] / t, 1), "gpu1": round(size * ts[1] / t, 1)}
    return {"status": "estimated", "weights_mib": w, "kv_mib": {},
            "note": "Estimate: GGUF file size split by the requested split ratio (even split if none). The ladder keeps no 'buffer size' lines for this conf, so real per-device bytes (and any spill to RAM) are unknown."}


def build():
    confs = {}
    names = sorted(os.path.basename(p)[:-5] for p in glob.glob(f"{MODELS}/ladder-*.conf"))
    # also any conf that has a log with buffer lines (flint camps etc.)
    for p in glob.glob(f"{RUNS}/*/*/server-buffers.txt"):
        n = os.path.basename(os.path.dirname(p))
        if n not in names and os.path.exists(f"{MODELS}/{n}.conf"):
            names.append(n)
    for n in sorted(set(names)):
        c = parse_conf(f"{MODELS}/{n}.conf")
        extra = c.get("EXTRA", "")
        ctk = re.search(r"-ctk\s+(\S+)", extra)
        ctv = re.search(r"-ctv\s+(\S+)", extra)
        entry = {
            "conf": n, "gguf": c.get("GGUF"), "gguf_mib": gguf_size(c["GGUF"]) if c.get("GGUF") else None,
            "devices": c.get("DEV"), "split_mode": c.get("SPLIT"), "ctx": c.get("CTX"),
            "kv_type": f"{ctk.group(1) if ctk else 'f16'}/{ctv.group(1) if ctv else 'f16'}",
            "mtp": "draft-mtp" in extra, "extra": extra,
            "status": "no-placement-lines", "weights_mib": {}, "kv_mib": {}, "compute_mib": {}, "log": None,
        }
        for lg in find_logs(n):
            found, w, kv, comp, rs = parse_log(lg)
            if found:
                entry.update(status="parsed", weights_mib=w, kv_mib=kv, compute_mib=comp, log=lg)
                break
        best, plan = measured_gpu0(n)
        if best:
            entry["measured_gpu0_mib_peak"] = best
        if plan:
            entry["plan"] = plan
        m = re.search(r"-ts\s+([\d.,]+)", (plan or {}).get("args", "") + " " + extra)
        if m:
            entry["requested_ts"] = [float(x) for x in m.group(1).split(",")]
        if entry["status"] != "parsed" and entry["gguf_mib"]:
            entry.update(estimate_placement(entry))
        confs[n] = entry
    notes = {}
    for n, e in confs.items():
        if e["status"] == "no-placement-lines":
            e["note"] = ("No 'buffer size' lines in the kept server log (ladder logs keep a filtered view), "
                         "so per-device weights/KV are not known. Shown: file size, split mode, context and measured GPU0 peak where available.")
    return {"generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "confs": confs}


if __name__ == "__main__":
    data = build()
    json.dump(data, open(OUT, "w"), indent=1)
    parsed = [n for n, e in data["confs"].items() if e["status"] == "parsed"]
    print(f"wrote {OUT}: {len(data['confs'])} confs, {len(parsed)} with parsed placement")
