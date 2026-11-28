#!/bin/bash
# Guarded load, 48K greedy parity, and long-context recall on Qwen3.8-27B.
set -euo pipefail
work=$HOME/noevia-work
here=$(cd "$(dirname "$0")" && pwd)
ladder=$work/agents/newmodels2/ladder
conf=${1:?configuration}
[[ $conf =~ ^ladder-kvhost-[a-z0-9-]+$ && ${EVALQ_LOCK_HELD:-0} == 1 ]]
# Evalq passes the locked file description as FD 9. lslocks can show any inheriting process.
[[ /proc/$$/fd/9 -ef "$work/b50.lock" ]] || { echo "missing inherited evalq lock"; exit 93; }
lslocks --notruncate --noheadings -o TYPE,MODE,PATH |
    awk -v path="$work/b50.lock" '$1 == "FLOCK" && $2 == "WRITE" && $3 == path { held = 1 } END { exit !held }' ||
    { echo "evalq lock is not held"; exit 93; }
now=$((10#$(date -u +%H%M)))
if (( now >= 905 && now < 925 )); then exit 75; fi
. "$work/evals/models/$conf.conf"
[[ $GGUF == candidates/hf-downloads/qwen3.8-27b-v31/Qwen3.8-27B-UD-Q4_K_XL.gguf && $DEV == both ]]
[[ -f /srv/noevia-models/$GGUF ]]
mem_args=()
free_gib() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
if [[ -n ${KVHOST_SMOKE_CTX:-} ]]; then
    [[ ${KVHOST_SMOKE_ONLY:-0} == 1 && $KVHOST_SMOKE_CTX =~ ^(57344|131072|241664|262144)$ ]]
    CTX=$KVHOST_SMOKE_CTX
fi
if [[ ${KVHOST_RECALL:-0} == 1 ]]; then
    [[ ${KVHOST_SMOKE_ONLY:-0} != 1 && $CTX =~ ^(57344|131072|241664|262144)$ ]]
    [[ ${KVHOST_DEADLINE:?recall deadline} =~ ^[1-9][0-9]*$ ]]
    [[ " $EXTRA " == *" -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 "* ]]
fi
case "$CTX" in
    32768|57344) ;;
    131072|241664|262144)
        [[ ${KVHOST_SMOKE_ONLY:-0} == 1 || ${KVHOST_RECALL:-0} == 1 || ${KVHOST_SCREEN_DEEP:-0} == 1 ]]
        free=$(free_gib)
        (( free >= 14 )) || exit 4
        cap=$((free - 12))
        mem_args=(--memory="${cap}g" --memory-swap="${cap}g")
        ;;
    *) exit 2 ;;
esac
if docker ps --format '{{.Names}}' | grep -qx noevia-inference-llama-sycl-1; then exit 90; fi
[[ -z $(docker ps -q --filter name=^eval-srv-) ]]
name=eval-srv-$conf
port=18095
GPU2_TAG="kvhost $CTX $conf"
. "$ladder/gpu2.sh"
gpu2_args
out=$here/results/$conf/$CTX
if [[ ${KVHOST_SMOKE_ONLY:-0} == 1 ]]; then
    out="$out-smoke"
elif [[ ${KVHOST_COMBINED:-0} != 1 ]]; then
    smoke_job=${KVHOST_REQUIRE_SMOKE_JOB:?name the prior evalq smoke job}
    [[ $smoke_job =~ ^1000-kvhost-[a-z0-9-]+$ && -f $work/evals/done/$smoke_job.job && -s $out-smoke/smoke.rc ]] || exit 91
fi
mkdir -p "$(dirname "$out")"
mkdir "$out"
stop=$out/gpu2stop
watcher=
cleanup() {
    local rc=$?
    touch "$stop.done"
    if [[ -n $watcher ]]; then wait "$watcher" || true; fi
    docker logs "$name" > "$out/server.log" 2>&1 || true
    if [[ -s $stop ]]; then cat "$stop" >&2; exit 96; fi
    exit "$rc"
}
trap cleanup EXIT
gpu2_watch "$name" "$stop" $$ & watcher=$!
render_group=$(getent group render | cut -d: -f3)
echo "img=$IMG gguf=$GGUF ctx=$CTX cap=$GPU2_GPU0_BUDGET_MIB env=[$DENV] extra=[$EXTRA] split=[$X2]" | tee "$out/config"
docker run -d --name "$name" "${mem_args[@]}" $DENV $DEVA --group-add "$render_group" -p 127.0.0.1:$port:8080 \
    -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server "$IMG" \
    -m "/m/$GGUF" --alias "$conf" --n-gpu-layers auto -fa on -np 1 -c "$CTX" --jinja --reasoning off \
    --no-webui --host 0.0.0.0 --port 8080 --cache-ram 0 --no-context-shift $EXTRA $X2 >/dev/null
ready=0
for ((i = 0; i < 90; i++)); do
    if curl -fsS --max-time 3 "http://127.0.0.1:$port/health" 2>/dev/null | grep -q '"ok"'; then ready=1; break; fi
    [[ -n $(docker ps -q --filter "name=^$name\$") ]] || break
    if (( ${#mem_args[@]} > 0 && $(free_gib) < 12 )); then exit 4; fi
    sleep 2
done
if (( ready == 0 )); then
    docker logs --tail 45 "$name" >&2 || true
    exit 6
fi
gpu0_mib=$(gpu2_mine_gpu0_mib "$name")
echo "ready GPU0 VRAM $gpu0_mib MiB"
if (( gpu0_mib > GPU2_GPU0_BUDGET_MIB )); then exit 96; fi
curl -fsS --max-time 5 "http://127.0.0.1:$port/props" > "$out/props.json"
python3 -B - "$out/props.json" "$conf" "$CTX" <<'VALIDATE_PROPS'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as file:
    props = json.load(file)
actual = (props.get("model_alias"), props.get("default_generation_settings", {}).get("n_ctx"))
expected = (sys.argv[2], int(sys.argv[3]))
if actual != expected:
    raise SystemExit(f"server identity/context {actual!r} != {expected!r}")
VALIDATE_PROPS

if [[ ${KVHOST_RECALL:-0} == 1 && ${KVHOST_SCREEN48:-0} == 1 ]]; then
    # Same allocated context and host count as the depth test; each request is uncached.
    python3 -B "$here/engine-token-check.py" capture --port "$port" --label "$conf/49152" --out "$out/tokens48.json" \
        --corpus "$ladder/ctx-corpus.txt" --sizes 49152 --runs 1 --tokens 64 --timeout 2400 --require-draft
fi

if [[ ${KVHOST_RECALL:-0} == 1 ]]; then
    native=$(python3 -B "$ladder/ctx-plan.py" native "/srv/noevia-models/$GGUF")
    (( CTX <= native ))
    python3 -B "$ladder/ctx-test.py" --base "http://127.0.0.1:$port" --model "$conf" --conf "$conf" \
        --ctx "$CTX" --native "$native" --out "$out" --kv-location mixed --kv-type q8_0 \
        --deadline "$KVHOST_DEADLINE" --container "$name" --min-free-gb 12 \
        --note "q8_0 target and draft KV, depth-two MTP; exact launch in config"
elif [[ ${KVHOST_SCREEN_DEEP:-0} == 1 ]]; then
    [[ $CTX =~ ^(131072|241664|262144)$ ]]
    python3 -B "$here/engine-token-check.py" capture --port "$port" --label "$conf/deep" --out "$out/tokens-deep.json" \
        --corpus "$ladder/ctx-corpus.txt" --sizes 49152 102400 --runs 1 --tokens 64 --timeout 3600 --require-draft
elif [[ ${KVHOST_SMOKE_ONLY:-0} != 1 ]]; then
    [[ $CTX == 57344 ]]
    python3 -B "$here/engine-token-check.py" capture --port "$port" --label "$conf/49152" --out "$out/tokens.json" \
        --corpus "$ladder/ctx-corpus.txt" --sizes 49152 --runs 1 --tokens 64 --timeout 1800 --require-draft
fi
gpu0_mib=$(gpu2_mine_gpu0_mib "$name")
echo "final GPU0 VRAM $gpu0_mib MiB"
if (( gpu0_mib > GPU2_GPU0_BUDGET_MIB )) || [[ -s $stop ]]; then exit 96; fi
echo "0" > "$out/smoke.rc"
