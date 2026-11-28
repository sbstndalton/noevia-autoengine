#!/usr/bin/env python3
"""Early abort for speed5 screen arms (owner rule 2026-11-24: end a test the moment it shows no gain).

Watches the live log of OUR eval container (eval-srv-<conf>) and compares early signals with the
baseline arm's server.log:
  prefill: cumulative prompt rate at the same n_tokens (llama-server print_timing lines)
  decode:  median wall of the first N main-model decode passes (GGML_SCHED_TIMELINE lines, rows<=8, splits>=100)
If the arm is not faster than the baseline by --margin, it writes EARLY-ABORT.txt into --out and removes
the container (only the container named by --name, which run-arm owns). Exits 0 when the container ends.
"""
import argparse, calendar, json, re, statistics, subprocess, sys, time

PP = re.compile(r"prompt processing, n_tokens =\s*(\d+), progress = [0-9.]+, t =\s*[0-9.]+ s /\s*([0-9.]+) tokens per second")
TL = re.compile(r"sched_timeline: sched=\d+ rows=(\d+) .*?splits=(\d+) .*?wall=([0-9.]+)")


def parse(text):
    pp, dec = {}, []
    for line in text.splitlines():
        m = PP.search(line)
        if m:
            pp.setdefault(int(m.group(1)), float(m.group(2)))
            continue
        m = TL.search(line)
        if m and int(m.group(1)) <= 8 and int(m.group(2)) >= 100:
            dec.append(float(m.group(3)) / 1000.0)  # ms per pass
    return pp, dec


def container_started(name):
    r = subprocess.run(["docker", "inspect", "-f", "{{.State.StartedAt}} {{.State.Running}}", name],
                       capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--base-log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="decode", choices=["decode", "prefill", "both"])
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--pp-at", type=int, default=12288)
    ap.add_argument("--not-before", type=float, default=0.0, help="epoch: ignore a container started earlier")
    a = ap.parse_args()

    base_pp, base_dec = parse(open(a.base_log, errors="replace").read())
    if len(base_dec) < a.passes and a.mode != "prefill":
        print(f"early-abort: baseline has {len(base_dec)} decode timeline rows, decode check off", flush=True)
        if a.mode == "decode":
            return 0
        a.mode = "prefill"
    base_ms = statistics.median(base_dec[:a.passes]) if len(base_dec) >= a.passes else None

    # wait for this arm's container (not the previous arm's)
    seen = False
    while True:
        st = container_started(a.name)
        if st:
            started = st.split()[0]
            try:
                t0 = calendar.timegm(time.strptime(started[:19], "%Y-%m-%dT%H:%M:%S"))
            except ValueError:
                t0 = time.time()
            if t0 >= a.not_before - 5:
                seen = True
                break
        time.sleep(5)
    pp_checked = a.mode == "decode"
    while seen:
        st = container_started(a.name)
        if not st or st.endswith("false"):
            return 0
        r = subprocess.run(["docker", "logs", a.name], capture_output=True, text=True, errors="replace")
        pp, dec = parse(r.stdout + r.stderr)
        reason = None
        if not pp_checked:
            ks = [k for k in pp if k >= a.pp_at]
            bk = [k for k in base_pp if k >= a.pp_at]
            if ks and bk:
                k = min(ks)
                kb = min(bk, key=lambda x: abs(x - k))
                pp_checked = True
                if pp[k] <= base_pp[kb] * (1 + a.margin):
                    reason = f"prefill {pp[k]:.2f} tok/s at {k} vs baseline {base_pp[kb]:.2f} at {kb} (no gain > {a.margin:.0%})"
                elif a.mode == "prefill":
                    print(f"early-abort: prefill gain {pp[k]:.2f} vs {base_pp[kb]:.2f}, keep running", flush=True)
                    return 0
        if reason is None and a.mode != "prefill" and base_ms is not None and len(dec) >= a.passes:
            ms = statistics.median(dec[:a.passes])
            if ms >= base_ms * (1 - a.margin):
                reason = f"decode {ms:.1f} ms/pass (first {a.passes}) vs baseline {base_ms:.1f} (no gain > {a.margin:.0%})"
            else:
                print(f"early-abort: decode gain {ms:.1f} vs {base_ms:.1f} ms/pass, keep running", flush=True)
                return 0
        if reason:
            with open(f"{a.out}/EARLY-ABORT.txt", "w") as f:
                f.write(json.dumps({"reason": reason, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
            print(f"early-abort: {reason}; removing {a.name}", flush=True)
            subprocess.run(["docker", "logs", a.name], stdout=open(f"{a.out}/server-early.log", "w"), stderr=subprocess.STDOUT)
            subprocess.run(["docker", "rm", "-f", a.name], capture_output=True)
            return 0
        time.sleep(10)
    return 0


if __name__ == "__main__":
    sys.exit(main())
