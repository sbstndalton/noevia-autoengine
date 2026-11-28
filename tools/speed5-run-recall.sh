#!/bin/bash
# Production-safe guarded native max-context recall runner for speed-ideas-5 (27B & Flash-Next).
# Usage: bash tools/speed5-run-recall.sh <conf> <run_tag> [kv_location] [deadline_s]
set -euo pipefail
CONF=${1:?conf}
RUN=${2:?run_tag}
KVLOC=${3:-gpu}
DEADLINE=${4:-7200}
W=$HOME/noevia-work
LAD=$W/agents/newmodels2/ladder
DIR=/srv/noevia-models/b50-scratch/speed5
[[ ${EVALQ_LOCK_HELD:-0} == 1 ]] || { echo "must run under evalq" >&2; exit 93; }
[[ /proc/$$/fd/9 -ef "$W/b50.lock" ]] || { echo "missing inherited evalq lock" >&2; exit 93; }
now=$((10#$(date -u +%H%M)))
if (( now >= 858 && now < 930 )); then exit 75; fi

. "$W/evals/models/$CONF.conf"
[[ -f "/srv/noevia-models/$GGUF" ]]
# Enforce no YaRN / RoPE scaling; allow f16 or q8_0 KV (f16 is owner default)
ALL_EXTRA=" $EXTRA ${SPEED5_EXTRA_ARGS:-} "
case "$ALL_EXTRA" in
  *" --rope-scaling "*|*" --yarn-"*) echo "REFUSING: YaRN/RoPE scaling forbidden" >&2; exit 2;;
esac
KV_TYPE="${SPEED5_KV_TYPE:-}"
if [[ -z "$KV_TYPE" ]]; then
  case "$ALL_EXTRA" in
    *" -ctk f16 "*) KV_TYPE=f16 ;;
    *" -ctk q8_0 "*) KV_TYPE=q8_0 ;;
    *) echo "REFUSING: require f16 or q8_0 KV" >&2; exit 2;;
  esac
fi
native=$(python3 -B "$LAD/ctx-plan.py" native "/srv/noevia-models/$GGUF")
(( CTX <= native )) || { echo "REFUSING: CTX=$CTX > native=$native" >&2; exit 2; }

if docker ps --format "{{.Names}}" | grep -qx noevia-inference-llama-sycl-1; then
  echo "GPU1 in use by production" >&2; exit 90
fi
[[ -z $(docker ps -q --filter name=^eval-srv-) ]]

OUT=$DIR/results/$CONF/recall-$RUN
rm -rf "$OUT"
mkdir -p "$OUT"
NAME=eval-srv-$CONF
PORT=18096
GPU2_TAG="recall $CTX $CONF/$RUN"
. "$LAD/gpu2.sh"
gpu2_args
G2STOP=$OUT/gpu2stop
R=$(getent group render | cut -d: -f3)
G2PID=
cleanup() {
  rc=$?
  touch "$G2STOP.done"
  if [[ -n $G2PID ]]; then wait "$G2PID" || true; fi
  docker logs "$NAME" > "$OUT/server.log" 2>&1 || true
  if (( rc != 0 )) && [[ -s "$OUT/server.log" ]]; then
    echo "=== server.log tail ($CONF/$RUN, rc=$rc) ===" >&2
    tail -n 30 "$OUT/server.log" >&2 || true
  fi
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  if [[ -s $G2STOP ]]; then cat "$G2STOP" >&2; exit 96; fi
  exit "$rc"
}
trap cleanup EXIT
gpu2_watch "$NAME" "$G2STOP" $$ & G2PID=$!

EXTRA_DENV="${SPEED5_EXTRA_DENV:-}"
EXTRA_ARGS="${SPEED5_EXTRA_ARGS:-}"
echo "img=$IMG gguf=$GGUF ctx=$CTX native=$native cap=$GPU2_GPU0_BUDGET_MIB env=[$DENV $EXTRA_DENV] extra=[$EXTRA $EXTRA_ARGS] split=[$X2]" | tee "$OUT/config"
docker run -d --name "$NAME" $DENV $EXTRA_DENV $DEVA --group-add "$R" -p 127.0.0.1:$PORT:8080 \
  -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server "$IMG" \
  -m "/m/$GGUF" --alias "$CONF" --n-gpu-layers auto -fa on -np 1 -c "$CTX" --jinja --reasoning off \
  --metrics --no-webui --host 0.0.0.0 --port 8080 --cache-ram 0 --no-context-shift $EXTRA $EXTRA_ARGS $X2 >/dev/null

ready=0
for ((i = 0; i < 150; i++)); do
  if curl -fsS --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok"'; then ready=1; break; fi
  [[ -n $(docker ps -q --filter "name=^$NAME\$") ]] || break
  if (( i % 10 == 0 )); then echo "waiting for $CONF health"; fi
  sleep 2
done
if (( ready == 0 )); then docker logs --tail 45 "$NAME" >&2 || true; exit 6; fi
m0=$(gpu2_mine_gpu0_mib "$NAME")
echo "ready GPU0 VRAM $m0 MiB"
if (( m0 > GPU2_GPU0_BUDGET_MIB )); then exit 96; fi

python3 -B "$LAD/ctx-test.py" --base "http://127.0.0.1:$PORT" --model "$CONF" --conf "$CONF" \
  --ctx "$CTX" --native "$native" --out "$OUT" --kv-location "$KVLOC" --kv-type "$KV_TYPE" \
  --deadline "$DEADLINE" --container "$NAME" --min-free-gb 8 \
  --note "native max ctx $CTX (no YaRN), $KV_TYPE KV, speed-ideas-5 $RUN"

m=$(gpu2_mine_gpu0_mib "$NAME")
echo "final GPU0 VRAM $m MiB"
if (( m > GPU2_GPU0_BUDGET_MIB )) || [[ -s $G2STOP ]]; then exit 96; fi
