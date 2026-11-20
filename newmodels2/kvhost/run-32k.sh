#!/bin/bash
# One guarded 32K smoke and greedy parity capture on Qwen3.8-27B.
set -euo pipefail
work=$HOME/noevia-work
here=$(cd "$(dirname "$0")" && pwd)
ladder=$work/agents/newmodels2/ladder
conf=${1:?configuration}
[[ $conf =~ ^ladder-kvhost-[a-z0-9-]+$ && ${EVALQ_LOCK_HELD:-0} == 1 ]]
lslocks -o COMMAND,PATH --noheadings | awk -v path="$work/b50.lock" '$1 == "evalq" && $2 == path { held = 1 } END { exit !held }'
now=$((10#$(date -u +%H%M)))
if (( now >= 905 && now < 925 )); then exit 75; fi
. "$work/evals/models/$conf.conf"
[[ $GGUF == candidates/hf-downloads/qwen3.8-27b-v31/Qwen3.8-27B-UD-Q4_K_XL.gguf && $DEV == both && $CTX == 32768 ]]
[[ -f /srv/noevia-models/$GGUF ]]
if docker ps --format '{{.Names}}' | grep -qx noevia-inference-llama-sycl-1; then exit 90; fi
[[ -z $(docker ps -q --filter name=^eval-srv-) ]]
name=eval-srv-$conf
port=18095
GPU2_TAG="kvhost 32K $conf"
. "$ladder/gpu2.sh"
gpu2_args
out=$here/results/$conf/32k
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
docker run -d --name "$name" $DENV $DEVA --group-add "$render_group" -p 127.0.0.1:$port:8080 \
    -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server "$IMG" \
    -m "/m/$GGUF" --alias "$conf" --n-gpu-layers auto -fa on -np 1 -c "$CTX" --jinja --reasoning off \
    --no-webui --host 0.0.0.0 --port 8080 --cache-ram 0 --no-context-shift $EXTRA $X2 >/dev/null
ready=0
for ((i = 0; i < 90; i++)); do
    if curl -fsS --max-time 3 "http://127.0.0.1:$port/health" 2>/dev/null | grep -q '"ok"'; then ready=1; break; fi
    [[ -n $(docker ps -q --filter "name=^$name\$") ]] || break
    sleep 2
done
if (( ready == 0 )); then
    docker logs --tail 45 "$name" >&2 || true
    exit 6
fi
echo "ready GPU0 VRAM $(gpu2_mine_gpu0_mib "$name") MiB"
python3 -B "$here/engine-token-check.py" capture --port "$port" --label "$conf/smoke" --out "$out/smoke.json" --tokens 24 --require-draft
echo "0" > "$out/smoke.rc"
if [[ ${KVHOST_SMOKE_ONLY:-0} != 1 ]]; then
    python3 -B "$here/engine-token-check.py" capture --port "$port" --label "$conf/32k" --out "$out/tokens.json" \
        --corpus "$ladder/ctx-corpus.txt" --sizes 1024 4096 14336 30000 --runs 1 --tokens 64 --timeout 1200 --require-draft
fi
echo "final GPU0 VRAM $(gpu2_mine_gpu0_mib "$name") MiB"
