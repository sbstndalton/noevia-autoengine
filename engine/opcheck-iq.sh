#!/bin/bash
# Model-free GPU op check before the IQ3_XXS A/B (one evalq job; loads no model). On the host:
#  1. expert shape of Qwen3.8-Flash-Next from its GGUF header (ae/gguf.py, read-only; never reads weights)
#  2. build-opcheck.sh in container ae-build-opcheck (no GPU): test-backend-ops + test-ae-tier-iq-decode
#  3. opcheck-run.sh in container ae-opcheck (both B50 render nodes, --network none)
#  4. per-type OK/FAIL summary of every test-backend-ops output + the tier test's SUMMARY lines -> $OUT/summary.txt
# OUT (default /home/sebastian/noevia-work/autoengine/state/opcheck-iq) gets every full output.
set -uo pipefail
here=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)          # engine/
repo=$(cd "$here/.." && pwd)
llama=$here/llama
out=${OUT:-/home/sebastian/noevia-work/autoengine/state/opcheck-iq}
img=dfd8e9bfdc67
gguf=/srv/noevia-models/candidates/hf-downloads/qwen3.8-flash-next-q4/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
budget=${BUDGET:-5200}                  # seconds, under the job's evalq timeout
# ggml type names checked (tier formats whose roles are all listed; test-backend-ops type_a). Default: the expert
# formats of the A/B target, Flash-Next GSQ-RCO IQ3_XXS (IQ3_XXS/IQ3_S/IQ2_XS/IQ2_S/IQ2_XXS up/gate, IQ4_NL/Q2_0 down).
types=${OPCHECK_TYPES:-"iq3_xxs iq3_s iq2_xs iq2_s iq2_xxs iq4_nl q2_0"}
t_start=$(date +%s); deadline=$(( t_start + budget ))
mkdir -p "$out"
rm -f "$out"/*.rc "$out"/tbo-*.txt "$out"/tier-decode.txt "$out"/summary.txt   # no stale results of an earlier run
cleanup() { docker rm -f ae-build-opcheck ae-opcheck >/dev/null 2>&1; }
trap cleanup EXIT
cleanup
echo "== opcheck-iq $(git -C "$repo" rev-parse HEAD) $(date -u +%FT%TZ) out=$out"
git -C "$repo" rev-parse HEAD > "$out/sha.txt"

dims=$(timeout 120 python3 -I - "$repo" "$gguf" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from ae.gguf import read_gguf
g = read_gguf(sys.argv[2])
kv = g.kv if hasattr(g, "kv") else g.metadata
arch = kv["general.architecture"]
print(kv[arch + ".embedding_length"], kv[arch + ".expert_feed_forward_length"])
PY
) || dims=""
if [ -z "$dims" ]; then dims="2560 640"; echo "WARN: GGUF header unreadable, using 2560 640" | tee "$out/shape.txt"; fi
read -r latent hidden <<< "$dims"
echo "qwen3.8-flash-next latent=$latent hidden=$hidden (from $gguf)" | tee -a "$out/shape.txt"

echo "== build"
timeout -k 30 2400 nice -n 10 docker run --rm --name ae-build-opcheck --network none -e HOME=/tmp --cpus 8 -u 1000:1000 \
  -v "$llama:/src" -v "$here/build-opcheck.sh:/build-opcheck.sh:ro" --entrypoint bash $img /build-opcheck.sh \
  2>&1 | tee "$out/build.txt"   # full build progress in the job log too (evalq idle watchdog)
docker rm -f ae-build-opcheck >/dev/null 2>&1
[ -x "$llama/build-opcheck/bin/test-backend-ops" ] || [ -x "$llama/build-opcheck/bin/test-ae-tier-iq-decode" ] || {
  echo "BUILD FAILED: no test binary"; tail -40 "$out/build.txt"; exit 1; }

echo "== run (deadline in $(( deadline - $(date +%s) ))s)"
render=$(getent group render | cut -d: -f3)
timeout -k 30 $(( deadline - $(date +%s) + 30 )) nice -n 10 docker run --rm --name ae-opcheck --network none \
  --device /dev/dri/renderD128 --device /dev/dri/renderD129 --group-add "$render" -u "$(id -u):$(id -g)" -e HOME=/tmp \
  --cpus 8 -e ONEAPI_DEVICE_SELECTOR=level_zero:gpu -e ZES_ENABLE_SYSMAN=1 -e SYCL_CACHE_PERSISTENT=0 \
  -v "$llama:/src:ro" -v "$here/opcheck-run.sh:/opcheck-run.sh:ro" -v "$out:/out" \
  --entrypoint bash $img /opcheck-run.sh "$deadline" "$latent" "$hidden" "$types" 2>&1 | tee "$out/run.txt"
docker rm -f ae-opcheck >/dev/null 2>&1

python3 -I - "$out" "$types" <<'PY' | tee "$out/summary.txt"
import collections, glob, os, re, sys
out = sys.argv[1]
ansi = re.compile(r"\x1b\[[0-9;]*m")
line_re = re.compile(r"^\s+(MUL_MAT(?:_ID)?)\((.*)\):\s*(.*)$")
care = sys.argv[2].split()   # requested types: each must have OK cases and no FAIL in every run
def rc(name):
    p = os.path.join(out, name + ".rc")
    return open(p).read().strip() if os.path.exists(p) else "missing"
any_fail = False
for path in sorted(glob.glob(os.path.join(out, "tbo-*.txt"))):
    name = os.path.basename(path)[:-4]
    counts = collections.defaultdict(collections.Counter)
    fails = collections.defaultdict(list)
    for raw in open(path, errors="replace"):
        m = line_re.match(ansi.sub("", raw.rstrip("\n")))
        if not m:
            continue
        op, params, rest = m.groups()
        t = re.search(r"type_a=([A-Za-z0-9_]+)", params)
        t = t.group(1) if t else "?"
        if "not supported" in rest: st = "NS"
        elif rest.startswith("skipping"): st = "SKIP"
        elif rest.endswith("FAIL") or "FAIL" in rest: st = "FAIL"
        elif rest.endswith("OK"): st = "OK"
        else: st = "INCOMPLETE"
        counts[t][st] += 1
        if st in ("FAIL", "INCOMPLETE"):
            fails[t].append(f"{op}({params}): {rest}")
    tail = [l for l in open(path, errors="replace") if "tests passed" in l or "backends passed" in l]
    r = rc(name)
    run_bad = r != "0" or not tail
    any_fail |= run_bad
    print(f"### {name} rc={r} {ansi.sub('', tail[-1]).strip() if tail else '(no final summary line)'}{'  -> RUN FAIL' if run_bad else ''}")
    for t in sorted(counts, key=lambda x: (x.lower() not in [c.lower() for c in care], x.lower())):
        c = counts[t]
        verdict = "FAIL" if c["FAIL"] or c["INCOMPLETE"] else ("OK" if c["OK"] else "NOT_SUPPORTED")
        any_fail |= verdict == "FAIL"
        print(f"  {t:10s} {verdict:13s} ok={c['OK']} fail={c['FAIL']} not_supported={c['NS']} skip={c['SKIP']} incomplete={c['INCOMPLETE']}")
        for f in fails[t][:8]:
            print(f"      {f}")
    missing = [t for t in care if t.lower() not in [x.lower() for x in counts]]
    no_ok = [t for t in care if t.lower() in [x.lower() for x in counts] and not counts[[x for x in counts if x.lower() == t.lower()][0]]["OK"]]
    if missing or no_ok:
        any_fail = True
        print(f"  FAIL no cases for: {' '.join(missing)}; no OK case for: {' '.join(no_ok)}")
p = os.path.join(out, "tier-decode.txt")
tr = rc("tier-decode")
tier_total = os.path.exists(p) and any(l.startswith("TOTAL") for l in open(p, errors="replace"))
any_fail |= tr != "0" or not tier_total
print(f"### tier-decode rc={tr}{'' if tr == '0' and tier_total else '  -> RUN FAIL'}")
if os.path.exists(p):
    for l in open(p, errors="replace"):
        if l.startswith(("SUMMARY", "TOTAL", "SKIP", "MISSING", "DEVICE")) or (l.startswith("RESULT") and "status=FAIL" in l):
            print("  " + l.rstrip())
            any_fail |= "status=FAIL" in l or l.startswith(("SKIP", "MISSING"))
print("OVERALL", "FAIL" if any_fail else "OK")
PY
echo "== done in $(( $(date +%s) - t_start ))s; outputs in $out"
# the job's exit code is the verdict too (evalq records it): non-zero unless the summary says OVERALL OK
grep -q "^OVERALL OK" "$out/summary.txt"
