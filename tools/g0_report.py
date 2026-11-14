#!/usr/bin/env python3
"""G0 / S0 run report (b50-opus-s0; vendored from agents/b50-opus-s0-files for council r1 item 3). Per run: speed, smoke, G2 vs a reference result, the S0.4 lock line, and from the
cachectl sampler (2 s) the major faults and per-class residency change inside the measured window (first short decode
start .. last @4K decode end, from the job log), MemAvailable min over the run.

  g0_report.py --tree G0_TREE --joblog LOG --sample SAMPLE.jsonl --ref REF_RESULT.json RUN_JSON... [--json OUT]
               [--expert-pages-per-fault 32] [--expert-fault-budget 0] [--ple-heads H] [--window-tokens N]
RUN_JSON = a result json written by ae (its server.log sits in the sibling dir named like the run, see find_log()).

Fault split (council r1 item 3, opus-3 #5): the window's major faults are attributed per tensor class from the
residency the sampler records, summed per interval (gross). G0 gates on the CPU-expert faults only. The n-gram table
(cpu_lookup) pages are printed separately: opus-3 expected tokens x ple_n_heads faults there, but G0 try 2 (0508) shows
its WILLNEED row prefetch brings them in without faulting, while CPU-expert pages added = 0.81-0.997 x the faults.
The split is checked against the measured count (within 10 %).
"""
import argparse, datetime, json, os, re, sys

GB = 1e9


def load_jsonl(p):
    out = []
    for l in open(p):
        try:
            out.append(json.loads(l))
        except Exception:
            pass
    return out


def windows(joblog, day):
    """[(run_label, t_start, t_end)] from the job log: a run starts at 'run X' / 'step', its measured window spans the
    first 'decode 0:' (minus that decode's duration) to the last 'decode @4K 1:'."""
    runs, cur = [], None
    for l in open(joblog, errors="replace"):
        m = re.match(r"(\d\d):(\d\d):(\d\d) (.*)", l)
        if not m:
            continue
        t = day.replace(hour=int(m[1]), minute=int(m[2]), second=int(m[3])).timestamp()
        msg = m[4]
        if re.match(r"(abab \S+ \S+ run \S+|step \S+ )", msg):
            cur = {"label": msg, "start": None, "end": None}
            runs.append(cur)
        elif cur is not None:
            d = re.match(r"decode 0: ([\d.]+) t/s wall \((\d+) tokens\)", msg)
            if d and cur["start"] is None:
                cur["start"] = t - int(d[2]) / max(float(d[1]), 0.1)
            if msg.startswith("decode @4K 1:"):
                cur["end"] = t
    return runs


def at(samples, t, before=True):
    c = [s for s in samples if (s["at"] <= t if before else s["at"] >= t)]
    if not c:
        return None
    return c[-1] if before else c[0]


def cls(s, k):
    return ((s or {}).get("classes") or {}).get(k) or {}


PAGE = 4096
CLASSES = ("dense", "gpu_experts", "cpu_experts", "cpu_lookup")


def fault_split(seq, majflt, expert_ppf=1, ple_heads=None, tokens=None, ngram_faults=False):
    """Attribute `majflt` (window delta) to tensor classes from the sampler snapshots `seq` (window start .. end).
    Pages added are summed per sampling interval (gross), so pages evicted and read again inside the window count.
    Measured on G0 try 2 (0508, S0.4 tail MADV_RANDOM): CPU-expert pages added = 0.81 / 0.997 / 0.997 / 0.90 of the
    major faults, one page per fault (`expert_ppf` 1; plain mmap reads around: 32). The n-gram table's pages arrive
    mostly through its WILLNEED row prefetch, without a fault, so they are an upper bound and are not counted unless
    `ngram_faults`."""
    if not seq or len(seq) < 2:
        return None
    pages = {c: sum(max(0, cls(y, c).get("resident", 0) - cls(x, c).get("resident", 0)) for x, y in zip(seq, seq[1:])) // PAGE
             for c in CLASSES}
    est = {c: -(-p // max(1, expert_ppf)) for c, p in pages.items() if c != "cpu_lookup"}
    est["cpu_lookup"] = pages["cpu_lookup"] if ngram_faults else 0
    total = sum(est.values())
    out = {"pages_added": pages, "faults_est": est, "faults_est_total": total, "expert_faults": est["cpu_experts"],
           "ngram_pages": pages["cpu_lookup"], "majflt": majflt, "samples": len(seq)}
    if isinstance(majflt, int):
        out["unattributed"] = majflt - total
        if majflt > 0:
            out["split_vs_majflt"] = round(total / majflt, 3)
        out["split_within_10pct"] = abs(total - majflt) <= 0.10 * majflt
    if ple_heads and tokens:
        out["ngram_expected"] = int(ple_heads * tokens)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--joblog", required=True)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--json")
    ap.add_argument("--expert-pages-per-fault", type=int, default=1,
                    help="pages per fault outside the n-gram table: 1 with the S0.4 tail MADV_RANDOM, 32 on plain mmap")
    ap.add_argument("--ngram-faults", action="store_true", help="count n-gram pages added as faults (no WILLNEED prefetch)")
    ap.add_argument("--expert-fault-budget", type=int, default=0, help="G0: CPU-expert faults allowed in the window")
    ap.add_argument("--ple-heads", type=float, help="ple_n_heads of the model (expected n-gram faults per token)")
    ap.add_argument("--window-tokens", type=int, help="tokens processed in one measured window")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    sys.path.insert(0, a.tree)
    from ae.quality import gate
    from ae.rules import Rules
    thr = Rules.load(os.path.join(a.tree, "rules.json")).fact("quality_gate")
    ref = json.load(open(a.ref))
    samples = load_jsonl(a.sample)
    day = datetime.datetime.fromtimestamp(os.path.getmtime(a.joblog), datetime.timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0)
    wins = [w for w in windows(a.joblog, day) if "leadin" not in w["label"] and "27b" not in w["label"].lower()]
    rows = []
    for i, p in enumerate(a.runs):
        r = json.load(open(p))
        q = gate(r, ref, thr, is_reference=False)
        g2 = r.get("g2_vs_ref") or {}
        logp = find_log(p)
        lock = None
        if logp:
            for l in open(logp, errors="replace"):
                if "ae_ram_experts:" in l:
                    lock = l.strip().split("ae_ram_experts:", 1)[1].strip()
        w = wins[i] if i < len(wins) else {}
        s0 = at(samples, w.get("start") or 0, True) if w.get("start") else None
        s1 = at(samples, w.get("end") or 0, False) if w.get("end") else None
        mf = (s1["majflt"] - s0["majflt"]) if s0 and s1 and isinstance(s0.get("majflt"), int) and isinstance(s1.get("majflt"), int) else None
        run_s = [s for s in samples if w.get("start") and s["at"] >= w["start"] - 600 and s["at"] <= (w.get("end") or 0) + 5]
        row = {
            "run": os.path.basename(p), "tg": r.get("tg"), "tg_4k": r.get("tg_4k"), "pp": r.get("pp"),
            "smoke": (r.get("smoke") or {}).get("score"), "g2_pass": q.get("checks", {}).get("g2"),
            "g2_top1": g2.get("top1"), "quality_pass": q.get("pass"), "quality_reasons": q.get("reasons"),
            "error": r.get("error"), "load_s": r.get("load_s"), "loadavg_start": (r.get("loadavg_start") or [None])[0],
            "ram_peak_gb": r.get("ram_peak_gb"), "host_mem_min_gb": r.get("host_mem_min_gb"),
            "c1_majflt_window": (r.get("c1") or {}).get("majflt_window"),
            "window_s": round(w["end"] - w["start"], 1) if w.get("start") and w.get("end") else None,
            "majflt_measured": mf,
            "cpu_experts_resident_gb": [round(cls(s, "cpu_experts").get("resident", 0) / GB, 2) for s in (s0, s1) if s],
            "cpu_lookup_resident_gb": [round(cls(s, "cpu_lookup").get("resident", 0) / GB, 3) for s in (s0, s1) if s],
            "mem_available_min_gb": round(min(s["mem_available"] for s in run_s) / GB, 1) if run_s else None,
            "mlocked_max_gb": round(max(s.get("mlocked", 0) for s in run_s) / GB, 2) if run_s else None,
            "lock": lock,
            "loadavg_end": (r.get("loadavg_end") or [None])[0],
            "faults": fault_split(([s0] + [s for s in samples if s0["at"] < s["at"] < s1["at"]] + [s1]) if s0 and s1 else None,
                                  mf, a.expert_pages_per_fault, a.ple_heads, a.window_tokens, a.ngram_faults),
        }
        rows.append(row)
    out = {"rows": rows}
    for m in ("tg", "tg_4k"):
        v = [x[m] for x in rows if isinstance(x.get(m), (int, float))]
        if len(v) == len(rows) and v:
            out[f"{m}_spread"] = round((max(v) - min(v)) / min(v), 4)
    out["g0"] = {
        "within_3pct": all(out.get(f"{m}_spread", 1) <= 0.03 for m in ("tg", "tg_4k")),
        # CACHE-UNSTABLE only for CPU-expert faults (the n-gram table faults by design); all faults stay in the rows
        "expert_faults_within_budget": all((x["faults"] or {}).get("expert_faults", 1 << 62) <= a.expert_fault_budget
                                           for x in rows),
        "fault_split_within_10pct": all((x["faults"] or {}).get("split_within_10pct") for x in rows),
        "mem_available_ge_18": all((x["mem_available_min_gb"] or 0) >= 18 for x in rows),
        "smoke_ge_8": all((x["smoke"] or 0) >= 8 for x in rows),
        "g2_pass": all(x["g2_pass"] for x in rows),
    }
    out["g0"]["pass"] = all(out["g0"].values())
    out["g0"]["zero_majflt_measured"] = all(x["majflt_measured"] == 0 for x in rows)    # the old rule, info only
    for x in rows:
        f = x["faults"] or {}
        print(f"{x['run']}: majflt {x['majflt_measured']} = experts {f.get('expert_faults')}"
              f" + other {(f.get('faults_est_total') or 0) - (f.get('expert_faults') or 0)} + unattributed {f.get('unattributed')}"
              f" (split/measured {f.get('split_vs_majflt')}); n-gram pages {f.get('ngram_pages')}"
              f" (expected {f.get('ngram_expected')})", file=sys.stderr)
    print(json.dumps(out, indent=1))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


def find_log(result_json):
    d, b = os.path.split(result_json)
    stem = b[:-5]
    mk, _, tag = stem.partition(".")
    for c in (os.path.join(d, mk, tag, "server.log"), os.path.join(d, mk, "server.log")):
        if os.path.exists(c):
            return c
    return None


if __name__ == "__main__":
    main()
