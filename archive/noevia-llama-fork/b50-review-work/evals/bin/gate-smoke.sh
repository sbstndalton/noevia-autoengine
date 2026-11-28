#!/bin/bash
# Gate for the full pass: succeed only if the smoke run of MODEL (default q36-35b-a3b) produced a successful
# Inspect log for every suite task and at least one non-zero score. Full-pass jobs run "bin/gate-smoke.sh && ...".
cd "$(dirname "$0")/.." || exit 1
# on failure the queue pauses itself (touch queue/PAUSE) so later eval jobs do not burn through as failures
fail(){ touch queue/PAUSE; exit 1; }
M=${1:-q36-35b-a3b}; D=results/runs/smoke/$M
[ -f done/.smoke-ok ] && exit 0
grep -q '"status":"ok"' $D/server-status.json 2>/dev/null || { echo "gate: smoke server not ok"; fail; }
.venv/bin/python - "$D" <<'PY' || fail
import sys, glob, os
from inspect_ai.log import read_eval_log
d = sys.argv[1]; ids = [l.split("|")[1].strip() for l in open("suite.conf") if l.strip() and not l.startswith("#")]
bad, nz = [], 0
for t in ids:
    logs = sorted(glob.glob(f"{d}/{t}/*.eval"), key=os.path.getmtime)
    if not logs: bad.append(f"{t}: no log"); continue
    l = read_eval_log(logs[-1], header_only=True)
    if l.status != "success": bad.append(f"{t}: {l.status}"); continue
    v = next(iter(l.results.scores[0].metrics.values())).value if l.results and l.results.scores else 0
    nz += v > 0
if bad or nz == 0:
    print("gate: smoke failed:", bad, "nonzero tasks:", nz); sys.exit(1)
print("gate: smoke ok, nonzero tasks", nz)
PY
touch done/.smoke-ok
