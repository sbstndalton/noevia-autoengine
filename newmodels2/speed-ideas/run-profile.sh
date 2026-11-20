#!/bin/bash
# Collect one cached 4K-context decode with the exact g1bias/MTP configuration.
set -euo pipefail
W=$HOME/noevia-work
LAD=$W/agents/newmodels2/ladder
DIR=$W/agents/newmodels2/speed-ideas
OUT=$DIR/results/dense-vtune-4k
CONF=ladder-speed-dense-mtp
NAME=eval-srv-$CONF
REPORT=eval-speed-dense-vtune-report
PORT=18095
[[ ${EVALQ_LOCK_HELD:-0} == 1 ]]
[[ -s $DIR/results/$CONF/smoke-passed ]] || exit 91
now=$((10#$(date -u +%H%M)))
if (( (now >= 858 && now < 930) || now >= 1117 )); then exit 75; fi
[[ -z $(docker ps -q --filter name=^eval-srv-) ]]
if docker ps --format '{{.Names}}' | grep -qx noevia-inference-llama-sycl-1; then exit 90; fi
mkdir "$OUT"
. "$W/evals/models/$CONF.conf"
GPU2_TAG="vtune $CONF"
. "$LAD/gpu2.sh"
gpu2_args
G2STOP=$OUT/gpu2stop
render=$(getent group render | cut -d: -f3)
cleanup() {
    rc=$?
    touch "$G2STOP.done"
    wait "$guard" || true
    docker logs "$NAME" > "$OUT/server.log" 2>&1 || true
    if [[ -s $G2STOP ]]; then cat "$G2STOP" >&2; exit 96; fi
    exit "$rc"
}
gpu2_watch "$NAME" "$G2STOP" $$ & guard=$!
trap cleanup EXIT
docker run -d --name "$NAME" $DENV $DEVA --group-add "$render" --cap-add SYS_PTRACE \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -p 127.0.0.1:$PORT:8080 \
    -v /srv/noevia-models:/m:ro -v "$OUT:/speedtrace" --entrypoint /bin/bash "$IMG" \
    -c 'source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; exec vtune -collect xpu-offload -start-paused -r /speedtrace/vt -- /app/llama-server "$@"' speed-vtune \
    -m "/m/$GGUF" --alias "$CONF" --n-gpu-layers auto -fa on -ub 1024 -np 1 -c "$CTX" --jinja --reasoning off \
    --metrics --no-webui --host 0.0.0.0 --port 8080 $EXTRA $X2 > "$OUT/container-id"
ready=0
for ((i = 0; i < 150; ++i)); do
    if curl -fsS --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok"'; then ready=1; break; fi
    [[ -n $(docker ps -q --filter "name=^$NAME\$") ]] || break
    if (( i % 10 == 0 )); then echo "waiting for profiled server"; fi
    sleep 2
done
if (( ready == 0 )); then exit 6; fi
python3 -B - "$PORT" "$NAME" "$OUT" "$LAD/timing-corpus.txt" <<'PY'
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

port, name, out, corpus_path = sys.argv[1:]


def request(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def command(action):
    subprocess.run(["docker", "exec", name, "/opt/intel/oneapi/vtune/latest/bin64/vtune",
                    "-command", action, "-r", "/speedtrace/vt"], check=True, timeout=120)


corpus = Path(corpus_path).read_text(encoding="utf-8")
prompt = request("tokenize", {"content": corpus[:60000], "add_special": True})["tokens"][:4096]
assert len(prompt) == 4096
payload = {"prompt": prompt, "temperature": 0, "top_k": 1, "seed": 42,
           "cache_prompt": True, "ignore_eos": True}
prefill = request("completion", payload | {"n_predict": 1})["timings"]
command("resume")
time.sleep(2)
decode = request("completion", payload | {"n_predict": 160})["timings"]
command("pause")
assert decode["cache_n"] > 4000 and decode["draft_n"] > 0 and decode["predicted_n"] == 160, decode
decode["passes"] = decode["predicted_n"] - decode["draft_n_accepted"]
decode["pass_ms"] = decode["predicted_ms"] / decode["passes"]
data = {"ctx": "4k", "image": "autoengine-llama:5f60181-master", "prefill": prefill, "decode": decode}
(Path(out) / "run.json").write_text(json.dumps(data, indent=2) + "\n")
print(json.dumps(data), flush=True)
PY
final_mib=$(gpu2_mine_gpu0_mib "$NAME")
echo "profiled GPU0 VRAM $final_mib MiB"
(( final_mib <= GPU2_GPU0_BUDGET_MIB )) || exit 96
# The request is complete. Graceful exit flushes the trace in the profiler.
docker exec "$NAME" pkill -TERM -x llama-server
for ((i = 0; i < 90; ++i)); do
    [[ -n $(docker ps -q --filter "name=^$NAME\$") ]] || break
    sleep 2
done
[[ -z $(docker ps -q --filter "name=^$NAME\$") ]]
docker run --name "$REPORT" --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$OUT:/speedtrace" --entrypoint /bin/bash "$IMG" -c \
    'exec /opt/intel/oneapi/vtune/latest/bin64/vtune -report summary -r /speedtrace/vt' \
    > "$OUT/vtune-summary.txt" 2>&1
python3 -B "$W/wt/speed-ideas/tools/pass_anatomy.py" analyze "$OUT"
python3 - "$OUT/anatomy.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
assert d["window_vs_server_err_pct"] < 8, d["window_vs_server_err_pct"]
n = d["decode"]["predicted_n"]
passes = d["passes"]
kernels = d["n_gpu_instances"] - d["copies"]["per_pass"] * passes
by_call = d["host_calls"].items()
launches = [v for k, v in by_call if "zeCommandListAppendLaunch" in k]
assert launches, "trace contains no Level Zero kernel launches"
print(f"GPU kernel instances per output token: {kernels/n:.1f}")
print(f"Level Zero launch calls per output token: {sum(v['per_pass'] for v in launches)*passes/n:.1f}")
print(f"Aggregate Level Zero launch API ms per output token: {sum(v['ms_per_pass'] for v in launches)*passes/n:.3f}")
PY
