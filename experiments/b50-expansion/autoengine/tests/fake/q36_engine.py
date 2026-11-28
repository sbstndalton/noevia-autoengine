#!/usr/bin/env python3
"""Fake q36 engine for CPU tests of the Strata path: the serve protocol (READY / PP / T / LP / DONE) with the LP
lines our q36 patch prints. Token ids are fixed ASCII-ish ids; it logs its argv to $FAKE_ENGINE_LOG."""
import os, sys, time
log = os.environ.get("FAKE_ENGINE_LOG")
if log:
    with open(log, "a") as f:
        f.write(" ".join(sys.argv) + "\n")
if "--help" in sys.argv:
    sys.stderr.write("usage: --serve --model GGUF --layer-split K --max-context N --mtp D\n"); sys.exit(0)
ctx = 32768
for i, a in enumerate(sys.argv):
    if a == "--max-context":
        ctx = int(sys.argv[i + 1])
out = sys.stdout
out.write(f"READY {ctx} stop\n"); out.flush()
IDS = [9707, 11, 1879, 0, 1096, 374, 264, 1273, 13]          # GPT-2-style ids that decode to plain text in Qwen vocab
for raw in sys.stdin:
    line = raw.strip()
    if line == "QUIT":
        break
    if log:
        with open(log, "a") as fl:
            fl.write("LINE " + line[:200] + "\n")
    if not line.startswith("GEN"):
        continue
    f = line.split()
    max_new = int(f[1]); keys = dict(x.split("=", 1) for x in f[2:-1] if "=" in x)
    n = len(f[-1].split(","))
    lp = int(keys.get("logprobs", -1))
    out.write(f"PP {n} {n} 10.0 {n * 100.0}\n")
    t0 = time.time()
    for i in range(max_new):
        t = IDS[i % len(IDS)]
        out.write(f"T {t}\n")
        if lp >= 0:
            out.write("LP -0.105361" + "".join(f" {x}:{-0.105361 - 2 * j:.6f}" for j, x in
                                                 enumerate([t] + [y for y in IDS if y != t][:max(0, lp - 1)])) + "\n")
        out.flush(); time.sleep(0.005)
    out.write(f"DONE {max_new} {n} 10.0 {(time.time() - t0) * 1000:.1f} length 0 0 0 0 0 0 0 0.0 {n} 0\n"); out.flush()
