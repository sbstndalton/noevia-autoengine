#!/usr/bin/env python3
"""Summarise r1prof.py results as markdown tables (stdout).

usage: report.py OUTDIR [tbo|env|prof|dio|ab ...]   (default: every mode present)
"""
import glob, json, math, os, re, statistics, sys
from collections import defaultdict


def jl(p):
    try:
        return [json.loads(l) for l in open(p) if l.strip()]
    except OSError:
        return []


def cv(xs):
    xs = [x for x in xs if x]
    return 100 * statistics.pstdev(xs) / statistics.mean(xs) if len(xs) > 1 else float("nan")


def tbo(out):
    rows = jl(os.path.join(out, "tbo", "results.jsonl"))
    if not rows:
        return
    g = defaultdict(list)
    cells = []
    for r in rows:
        if r["cell"] not in cells:
            cells.append(r["cell"])
        for x in r["rows"]:
            g[(r["cell"], x["type"], x["n"])].append(x["gbs"])
    keys = sorted({(t, n) for (_, t, n) in g})
    print("### (b) test-backend-ops MUL_MAT, SYCL0, m=4096 k=14336, GB/s of weights (mean of 3, CV %)\n")
    print("| type | n | " + " | ".join(cells) + " |")
    print("|---|---|" + "---|" * len(cells))
    for t, n in keys:
        base = statistics.mean(g[("base", t, n)]) if g.get(("base", t, n)) else None
        cols = []
        for c in cells:
            v = g.get((c, t, n))
            if not v:
                cols.append("-")
                continue
            m = statistics.mean(v)
            d = f" ({100 * (m / base - 1):+.0f} %)" if base and c != "base" else ""
            cols.append(f"{m:.0f}{d} cv{cv(v):.1f}")
        print(f"| {t} | {n} | " + " | ".join(cols) + " |")
    print()


def env(out):
    rows = jl(os.path.join(out, "env", "results.jsonl"))
    if not rows:
        return
    base = [x for r in rows if re.sub(r"\.\d+$", "", r["cell"]) == "base" for x in (r.get("pass_ms") or []) if x]
    bm = statistics.mean(base) if base else None
    print("### (c) runtime env matrix, frozen 27B, 4K probe (128 tokens) x 3, pass ms\n")
    print(f"base (both base runs pooled): {bm:.2f} ms, CV {cv(base):.1f} %\n" if bm else "")
    print("| cell | env | pass ms (3) | mean | CV % | vs base | t/s | prefill t/s | P-core noise max | load s | note |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        pm = r.get("pass_ms") or []
        m = r.get("pass_ms_mean")
        d = f"{100 * (bm / m - 1):+.1f} %" if m and bm else "-"
        note = r.get("error", "")
        if r.get("ur_lines"):
            note = "; ".join(r["ur_lines"][:6])[:300]
        if r.get("error_lines"):
            note += " ERR: " + r["error_lines"][0][:120]
        envs = ",".join(f"{k}={v}" for k, v in (r.get("env") or {}).items())
        nz = [x.get("noise_cores") for x in r.get("k4") or [] if x.get("noise_cores") is not None]
        print(f"| {r['cell']} | {envs} | {pm} | {m or '-'} | {r.get('cv_pct', '-')} | {d} | {r.get('tps', '-')} | "
              f"{r.get('prefill_tps', '-')} | {max(nz) if nz else '-'} | {r.get('load_s', '-')} | {note} |")
    print()


def tsv(p):
    d = {}
    try:
        for line in open(p).read().splitlines()[1:]:
            f = line.split("\t")
            if len(f) >= 6:
                d[f[0]] = (int(f[1]), float(f[4]))
    except OSError:
        pass
    return d


def diff(a, b):
    return {k: (v[0] - a.get(k, (0, 0))[0], v[1] - a.get(k, (0, 0))[1]) for k, v in b.items()
            if v[0] - a.get(k, (0, 0))[0] > 0}


def opclass(key):
    op, dev, rows, det = (key.split("|") + ["", "", ""])[:4]
    t = det.split(" ")[0] if det else ""
    if op.startswith("FLASH_ATTN") or op.startswith("ALLREDUCE"):
        t = ""
    return f"{op} {t}".strip(), dev


def prof(out):
    rows = jl(os.path.join(out, "prof", "results.jsonl"))
    if not rows:
        return
    print("### (a) per-op GPU time (GGML_SYCL_OP_PROFILE=1, queue synced after every op: net of sync overhead)\n")
    for r in rows:
        vdir = os.path.join(out, "prof", f"{r['model']}-{r['ctx']}")
        s0, s1, s2 = (tsv(os.path.join(vdir, f"s{i}.tsv")) for i in range(3))
        if not s1 or not s2 or "error" in r:
            print(f"{r['model']} {r['ctx']}: incomplete ({r.get('error', 'missing snapshot')})\n")
            continue
        pre, dec = diff(s0, s1), diff(s1, s2)
        pn = (r.get("prefill") or {}).get("prompt_n") or r.get("prompt_tokens")
        ub = math.ceil(pn / 1024) if pn else None
        dp = (r.get("decode") or {}).get("passes")
        print(f"#### {r['model']} {r['ctx']}: prompt {pn} tokens ({ub} ubatches), "
              f"prefill {r['prefill'].get('prompt_ms', 0):.0f} ms profiled / {r['prefill'].get('prompt_per_second', 0):.0f} t/s; "
              f"decode {r['decode']['predicted_n']} tokens in {dp} target passes, "
              f"{r['decode'].get('pass_ms')} ms/pass profiled\n")
        for label, d, div, unit in (("prefill", pre, ub, "ms/ubatch"), ("decode", dec, dp, "ms/target pass")):
            agg = defaultdict(float)
            devtot = defaultdict(float)
            for k, (c, ms) in d.items():
                oc, dev = opclass(k)
                agg[oc] += ms
                devtot[dev] += ms
            tot = sum(agg.values())
            print(f"{label}: GPU total {tot / div:.2f} {unit} (summed over devices: "
                  + ", ".join(f"{k} {v / div:.2f}" for k, v in sorted(devtot.items())) + ")\n")
            print(f"| op ({label}) | {unit} | share |")
            print("|---|---|---|")
            for oc, ms in sorted(agg.items(), key=lambda x: -x[1])[:14]:
                print(f"| {oc} | {ms / div:.3f} | {100 * ms / tot:.1f} % |")
            print()
        fa = {k: v for k, v in dec.items() if k.startswith("FLASH_ATTN")}
        if fa:
            print("decode FLASH_ATTN_EXT by key: " + "; ".join(
                f"{k} {v[1] / v[0] * 1000:.0f} us x {v[0]}" for k, v in sorted(fa.items(), key=lambda x: -x[1][1])[:6]) + "\n")


def dio(out):
    rows = jl(os.path.join(out, "dio", "results.jsonl"))
    if not rows:
        return
    print("### (e) cold load, mmap vs --load-mode dio (page cache dropped before each arm)\n")
    print("| arm | resident after drop B | load s (docker run -> healthy) | page cache growth GB | 4K pass ms | greedy n | note |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['arm']} | {r.get('resident_after_drop')} | {r.get('load_s')} | {r.get('cached_growth_gb')} | "
              f"{(r.get('k4') or {}).get('pass_ms')} | {r.get('greedy_n')} | {r.get('error', '')} |")
    g = {}
    for r in rows:
        p = os.path.join(out, "dio", r["arm"], "greedy.json")
        if os.path.exists(p):
            g[r["arm"]] = [x["tokens"] for x in json.load(open(p))]
    if "mmap" in g:
        print("\ngreedy 3 x 512 byte-identical to mmap: " + ", ".join(f"{a} {g[a] == g['mmap']}" for a in g if a != "mmap"))
    print()


def ab(out):
    for d in sorted(glob.glob(os.path.join(out, "ab", "*"))):
        rows = jl(os.path.join(d, "results.jsonl"))
        if not rows:
            continue
        print(f"### ABAB {os.path.basename(d)}\n")
        for r in rows:
            nz = [x.get("noise_cores") for x in r.get("k4") or []]
            print(f"- {r['arm']}: noise {nz} pass ms {r.get('pass_ms')} t/s {r.get('tps')} smoke10 {r.get('smoke10', '-')} {r.get('error', '')}")
        g = {}
        for r in rows[:2]:
            p = os.path.join(d, r["arm"], "greedy.json")
            if os.path.exists(p):
                g[r["arm"]] = [x["tokens"] for x in json.load(open(p))]
        if len(g) == 2:
            a, b = list(g.values())
            print(f"- greedy 3 x 512 byte-identical A vs B: {a == b}")
        m = [statistics.mean([x for x in (r.get("pass_ms") or []) if x] or [float('nan')]) for r in rows]
        if len(m) == 4:
            print(f"- pair 1 B vs A: {100 * (m[0] / m[1] - 1):+.2f} %, pair 2: {100 * (m[2] / m[3] - 1):+.2f} % (speed-up of B)")
        print()


def main():
    out = sys.argv[1]
    modes = sys.argv[2:] or ["tbo", "env", "prof", "dio", "ab"]
    for m in modes:
        globals()[m](out)


if __name__ == "__main__":
    main()
