#!/usr/bin/env python3
"""r3-27bfuse verdict: test-backend-ops (FAIL count, hash identity flag 0 vs 1), greedy identity vs `off`, op profile.

usage: verdict.py OUTDIR      exit 0 = tbo clean and `on` greedy byte-identical to `off`, else 1
"""
import collections, csv, json, os, re, sys

out = sys.argv[1]
ok = True
ANSI = re.compile(r"\x1b\[[0-9;]*m")

# --- test-backend-ops: tbo-<backend>-flag<f>.log
hashes = {}
for fn in sorted(os.listdir(os.path.join(out, "tbo"))) if os.path.isdir(os.path.join(out, "tbo")) else []:
    m = re.match(r"tbo-(SYCL\d)-flag(\d)\.log$", fn)
    if not m:
        continue
    txt = ANSI.sub("", open(os.path.join(out, "tbo", fn), errors="replace").read())
    n_ok = len(re.findall(r"^\s+\S+\(.*\):.*\bOK\s*$", txt, re.M))
    n_fail = len(re.findall(r"\bFAIL\s*$", txt, re.M))
    print(f"tbo {m[1]} flag={m[2]}: OK={n_ok} FAIL={n_fail}")
    if n_fail or not n_ok:
        ok = False
    for line in txt.splitlines():
        if "[hash " in line and line.strip().startswith(("ADD_RMS_NORM_MUL_RESID2", "RMS_NORM_MUL_SILU_GATE",
                                                         "GATED_DELTA_NET_STATE_GATHER")):
            case = line.split(":")[0].strip()
            hashes.setdefault((m[1], case), {})[m[2]] = tuple(re.findall(r"\[hash (\S+) (\w+)\]", line))
diff = [(k, v) for k, v in hashes.items() if len(v) == 2 and v["0"] != v["1"]]
print(f"tbo hash identity flag 0 vs 1: {sum(len(v) == 2 for v in hashes.values())} cases compared, {len(diff)} differ")
for k, v in diff:
    print("  DIFFERS", k, v)
if diff:
    ok = False

# --- greedy identity
res = {}
for line in open(os.path.join(out, "results.jsonl")):
    r = json.loads(line)
    res[r["arm"]] = r


def greedy(arm):
    p = os.path.join(out, arm, "greedy.json")
    return json.load(open(p)) if os.path.exists(p) else None


ref = greedy("off")
for arm in res:
    if arm.endswith("-prof") or arm == "off":
        continue
    g = greedy(arm)
    if ref is None or g is None:
        print(f"greedy {arm}: missing ({res[arm].get('error')})")
        ok = ok and arm != "on"
        continue
    same = [a["tokens"] == b["tokens"] and a["text"] == b["text"] for a, b in zip(ref, g)]
    first = []
    for a, b in zip(ref, g):
        ta, tb = a["tokens"] or [], b["tokens"] or []
        first.append(next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), None))
    print(f"greedy {arm} vs off: identical {sum(same)}/{len(same)} first-diff {first} "
          f"acc {[o['acc'] for o in g]} vs {[o['acc'] for o in ref]}")
    if arm == "on" and not all(same):
        ok = False
for arm, r in res.items():
    print(f"  {arm}: switches {r.get('switch_lines')} accept {r.get('accept')} err {r.get('error')}")

# --- op profile: calls per key (summed over cards) for the ops the fusions remove
KEYS = ("ADD|rows3", "ADD+fused2|rows3", "RMS_NORM+fused1|rows3", "RMS_NORM+fused1|rows24", "UNARY+fused1|rows24",
        "RMS_NORM+fused4|rows24", "UNARY|rows24", "GET_ROWS|rows1", "ARANGE|rows1", "SCALE|rows1", "CPY|rows1",
        "GATED_DELTA_NET|rows3")
for arm in ("off-prof", "on-prof"):
    d = os.path.join(out, arm, "prof")
    tsvs = [f for f in os.listdir(d) if f.startswith("prof-")] if os.path.isdir(d) else []
    if not tsvs:
        print(f"profile {arm}: none")
        continue
    calls, ms = collections.Counter(), collections.Counter()
    with open(os.path.join(d, tsvs[0])) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            parts = row["key"].split("|")
            if len(parts) < 3 or not parts[1].startswith("dev") or parts[1] == "dev2":
                continue
            k = f"{parts[0]}|{parts[2]}"
            calls[k] += int(row["calls"])
            ms[k] += float(row["net_ms"])
    tot = sum(ms.values())
    print(f"profile {arm}: total net {tot:.1f} ms over both cards; " +
          ", ".join(f"{k} {calls[k]} ({ms[k]:.1f} ms)" for k in calls
                    if k in KEYS or k.endswith("|rows24") or k.startswith("GATED_DELTA_NET")))
    print(f"  ({arm}, {res.get(arm, {}).get('prof_req')})")

print("VERDICT", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
