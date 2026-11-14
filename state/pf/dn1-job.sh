#!/bin/bash
# b50-prefetch dn1 (ONE evalq job, ~45 min, lead 11:51Z): quiet-host ae-speed C1 ABAB on live Flash-Next
# (049z config: 51da580-live, ncm42 -ts 26,22, 50g, MTP n=2), A = oneDNN on (default), B = GGML_SYCL_ENABLE_DNN=0.
# Before every run: wait <= 7 min for 1-min load < 6, then cachectl drop + prewarm (as 050a/049z). Gate: @4K both pairs,
# prefill (~3.6K) secondary; DNN=0 ships (Flash-Next rules entry) only if within noise or faster.
set -uo pipefail
WT=/home/sebastian/noevia-work/autoengine-prefetch
cd "$WT" || exit 1
A=dn1a-flashnext-live-dnn-on; B=dn1b-flashnext-live-dnn0; STEP=dn1-flashnext-live-dnn-abab
python3 - "$A" "$B" <<'PY' || exit 1
import json, os, sys, time, copy
base = json.load(open("state/iterations/049z-live-flashnext-ncm42/plan.json"))
for step, env, note in ((sys.argv[1], {}, "oneDNN on (default)"), (sys.argv[2], {"GGML_SYCL_ENABLE_DNN": "0"}, "GGML_SYCL_ENABLE_DNN=0")):
    p = copy.deepcopy(base)
    p.update(step=step, feature="b50-prefetch-dnn", created=time.time(), baseline_step=None, note=f"b50-prefetch dn1: live Flash-Next, {note}")
    for m in p["models"]:
        m["config"]["env"] = {**(m["config"].get("env") or {}), **env}
    d = os.path.join("state/iterations", step); os.makedirs(d, exist_ok=True)
    json.dump(p, open(os.path.join(d, "plan.json"), "w"), indent=1)
    print("wrote", d, p["models"][0]["config"]["env"])
PY
G=/srv/noevia-models/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
C=/home/sebastian/noevia-work/agents/b50-opus-s0-files/cachectl
PRE="timeout 420 bash -c 'until [ \$(cut -d. -f1 /proc/loadavg) -lt 6 ]; do sleep 15; done'; echo load \$(cat /proc/loadavg); $C drop --gguf $G; timeout 600 $C prewarm --gguf $G --rank $WT/state/hotx/flashnext-0300-hot.tsv --n-cpu-moe 42"
python3 -m ae.cli iter-abab $A $B --step $STEP --metric tg_4k --pre "$PRE" || exit 1
python3 -m ae.cli iter-abab $A $B --step $STEP --metric tg_4k --run
rc=$?
python3 - "$STEP" <<'PY'
import json, sys
d = f"state/iterations/{sys.argv[1]}"
r = json.load(open(f"{d}/abab.json"))["models"][0]
print(json.dumps({k: v for k, v in r.items() if k not in ("learned",)}, indent=1, default=str)[:3000])
mk = r["model"]
for t in ("A1", "B1", "A2", "B2"):
    x = json.load(open(f"{d}/{mk}.{t}.json"))
    print(t, "tg", x.get("tg"), "tg_4k", x.get("tg_4k"), "pp", x.get("pp"), "pp_all", x.get("pp_all"), "acc", x.get("draft_acceptance"),
          "smoke", (x.get("smoke") or {}).get("score"), "load", x.get("loadavg_start"), "majflt", (x.get("c1") or {}).get("majflt_window"))
PY
docker rm -f ae-run >/dev/null 2>&1
echo "dn1: done rc=$rc ($(date -u +%FT%TZ))"
exit $rc
