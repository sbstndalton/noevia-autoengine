#!/usr/bin/env python3
"""GGML_SCHED_TIMELINE=N log lines (engine/llama/ggml/src/ggml-backend.cpp) to JSON (council r5 item 4).

The engine prints, per scheduler and row count, one line per N passes:
  sched_timeline: sched=0 rows=1 graphs=64 final=0 unsynced=0 splits=86 cpu_splits=42 wall=... gpu_wait=... d2h=... ...
  sched_timeline_splits: sched=0 rows=1 graphs=64 med_us 3@L0:12.0/45.1 5@L1:...
Values are us per pass (upload_bytes: bytes per pass); split items are <split>@L<layer>:<gpu_wait median>/<d2h median>.
A pass runs from the first split to the end of the next ggml_backend_sched_synchronize (tail_wait).

Output: per (sched, rows) the pass-weighted means of every field, `sum` (all categories), `coverage` (sum / wall), the
per-split medians of the last splits line (layer, gpu_wait_us, d2h_us), and with --token-ms the share of that per-token
wall the pass wall covers. Usage: sched_timeline.py LOG [LOG...] [--token-ms 1=12.5,3=20.1] [-o out.json]. stdlib only.
"""
import argparse, json, re, sys

CATS = ["gpu_wait", "d2h", "h2d", "d2d", "cpu", "launch", "upload", "pf_wait", "pf_issue", "host_gap", "tail_wait"]
INT_KEYS = {"sched", "rows", "graphs", "final", "unsynced", "splits", "cpu_splits"}
KV = re.compile(r"(\w+)=(-?[0-9.]+)")
SPLIT = re.compile(r"(\d+)@L(-?\d+):([0-9.]+)/([0-9.]+)")


def parse_lines(lines):
    """Returns {(sched, rows): {"lines": [summary dicts], "splits": [split items of the last splits line]}}."""
    out = {}
    for line in lines:
        i = line.find("sched_timeline")
        if i < 0:
            continue
        line = line[i:]
        if line.startswith("sched_timeline_splits:"):
            head, _, items = line.partition(" med_us")
            kv = {k: int(float(v)) for k, v in KV.findall(head)}
            key = (kv["sched"], kv["rows"])
            out.setdefault(key, {"lines": [], "splits": []})["splits"] = [
                {"split": int(s), "layer": int(l), "gpu_wait_us": float(g), "d2h_us": float(d)}
                for s, l, g, d in SPLIT.findall(items)]
        elif line.startswith("sched_timeline:"):
            kv = {k: (int(float(v)) if k in INT_KEYS else float(v)) for k, v in KV.findall(line)}
            out.setdefault((kv["sched"], kv["rows"]), {"lines": [], "splits": []})["lines"].append(kv)
    return out


def summarize(parsed, token_ms=None):
    token_ms = token_ms or {}
    res = []
    for (sched, rows), d in sorted(parsed.items()):
        lines = d["lines"]
        graphs = sum(l["graphs"] for l in lines)
        rec = {"sched": sched, "rows": rows, "graphs": graphs, "lines": len(lines),
               "unsynced": sum(l.get("unsynced", 0) for l in lines),
               "splits": lines[-1]["splits"] if lines else None,
               "cpu_splits": lines[-1]["cpu_splits"] if lines else None}
        if graphs:
            for k in ["wall"] + CATS + ["other", "upload_bytes", "n_d2h", "n_h2d"]:
                rec[k] = round(sum(l.get(k, 0.0) * l["graphs"] for l in lines) / graphs, 2)
            rec["sum"] = round(sum(rec[c] for c in CATS), 2)
            rec["coverage"] = round(rec["sum"] / rec["wall"], 4) if rec["wall"] > 0 else None
            if rows in token_ms:
                rec["token_wall_us"] = token_ms[rows] * 1e3
                rec["pass_share_of_token"] = round(rec["wall"] / rec["token_wall_us"], 4)
        sp = d["splits"]
        rec["split_medians"] = sp
        if sp:
            g = sorted(s["gpu_wait_us"] for s in sp)
            h = sorted(s["d2h_us"] for s in sp)
            rec["median_gpu_wait_per_cpu_split_us"] = g[len(g) // 2]
            rec["median_d2h_per_cpu_split_us"] = h[len(h) // 2]
        res.append(rec)
    return res


def parse_token_ms(s):
    out = {}
    for part in filter(None, (s or "").split(",")):
        r, ms = part.split("=")
        out[int(r)] = float(ms)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--token-ms", default="", help="per-token wall per row count, e.g. 1=12.5,3=20.1")
    ap.add_argument("-o", "--out")
    a = ap.parse_args(argv)
    lines = []
    for p in a.logs:
        with open(p, errors="replace") as f:
            lines.extend(f)
    res = summarize(parse_lines(lines), parse_token_ms(a.token_ms))
    text = json.dumps(res, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0 if res else 1


if __name__ == "__main__":
    sys.exit(main())
