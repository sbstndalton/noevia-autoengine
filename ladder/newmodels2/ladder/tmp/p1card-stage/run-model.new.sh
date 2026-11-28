#!/bin/bash
# usage: bin/run-model.sh MODEL SELECT [RUN_TAG]
#   MODEL   name of models/MODEL.conf
#   SELECT  comma list of suite groups and/or task ids, e.g. "A", "A,B", "math,math_tools"
#   RUN_TAG results subdir (default "pass1"; SIZE=smoke defaults to "smoke")
# Brings up ONE scratch llama-server (container eval-srv-MODEL, 127.0.0.1:$PORT), runs the selected
# Inspect tasks against it one after another, then removes the server. Does NOT take the b50 lock:
# run it through evalq (which holds the lock), or wrap it: flock -w 7200 ~/noevia-work/b50.lock bin/run-model.sh ...
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
MODEL=$1; SELECT=$2; SIZE=${SIZE:-full}
TAG=${3:-$([ "$SIZE" = smoke ] && echo smoke || echo pass1)}
PORT=${PORT:-18095}; IMG=${IMG:-dfd8e9bfdc67}; SMOKE_LIMIT=${SMOKE_LIMIT:-3}
CONF=models/$MODEL.conf; [ -f "$CONF" ] || { echo "no $CONF"; exit 2; }
GGUF= DEV= SPLIT=none DENV= CTX=32768 EXTRA= REASONING=off MMPROJ= VISION=no
. "$CONF"
# per-run overrides from the environment (pass 2 = thinking on): REASONING_OVERRIDE=on, EXTRA_INSPECT="--max-tokens 12288"
[ -n "${REASONING_OVERRIDE:-}" ] && REASONING=$REASONING_OVERRIDE
# CTX_OVERRIDE: per-run context (ladder p1card: thinking answers need the prompt plus up to 32K tokens of output)
[ -n "${CTX_OVERRIDE:-}" ] && CTX=$CTX_OVERRIDE
MMA=""; [ -n "$MMPROJ" ] && [ "${USE_MMPROJ:-0}" = 1 ] && MMA="--mmproj /m/$MMPROJ"
OUT=results/runs/$TAG/$MODEL; mkdir -p "$OUT"
# per-model card sampling (conf: SAMPLE="--temperature 1.0 --top-p 0.95 --top-k 64"); default stays greedy. settings.txt records card|old-greedy
echo "${SAMPLE:+card: }${SAMPLE:-old-greedy}" > "$OUT/settings.txt"
NAME=eval-srv-$MODEL
log(){ echo "$(date -u +%FT%TZ) [run-model $MODEL] $*"; }

case $DEV in 0) DA="--device /dev/dri/renderD128";; 1) DA="--device /dev/dri/renderD129";; *) DA="--device /dev/dri/renderD128 --device /dev/dri/renderD129";; esac
SPA=""; [ "$DEV" = "01" ] && SPA="-sm $SPLIT"
R=$(getent group render | cut -d: -f3)

D(){ timeout -k 10 "${DOCKER_TMO:-60}" docker "$@"; }   # no docker call may hang the job (and the lock) forever
stop_server(){
  bin/swapchk.sh end "$OUT/swap.txt"
  D logs "$NAME" > "$OUT/server-$(date -u +%H%M%S).log" 2>&1 || true
  for i in 1 2 3 4 5; do
    D rm -f "$NAME" >/dev/null 2>&1
    D ps -a -q --filter "name=^${NAME}\$" | grep -q . || { log "server removed"; return 0; }
    sleep 5
  done
  log "ERROR: $NAME still present after rm -f x5"; return 1
}
trap stop_server EXIT; bin/swapchk.sh start "$OUT/swap.txt" "$NAME"

# other eval servers of ours must not be running (one server at a time)
if docker ps -q --filter name=^eval-srv- | grep -q .; then log "another eval-srv container is running:"; docker ps --filter name=^eval-srv-; exit 3; fi
# a stopped leftover of our own name (previous run SIGKILLed) would make docker run fail on the name clash
D ps -a -q --filter "name=^${NAME}\$" | grep -q . && { log "removing stale $NAME"; D rm -f "$NAME" >/dev/null 2>&1; }
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
[ "$avail" -lt 12 ] && { log "MemAvailable ${avail}G < 12G, refusing"; exit 4; }

RKW="--reasoning $REASONING"
log "start $GGUF dev=$DEV split=$SPLIT ctx=$CTX reasoning=$REASONING extra=[$EXTRA]"
echo "$(date -u +%FT%TZ) img=$IMG gguf=$GGUF dev=$DEV split=$SPLIT ctx=$CTX denv=[$DENV] reasoning=$REASONING mmproj=[$MMA] extra=[$EXTRA ${EXTRA_SERVER:-}] inspect_extra=[${EXTRA_INSPECT:-}]" >> "$OUT/server-config.txt"
# shellcheck disable=SC2086
docker run -d --name "$NAME" $DENV $DA --group-add "$R" -p 127.0.0.1:$PORT:8080 \
  -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server "$IMG" \
  -m "/m/$GGUF" --alias "$MODEL" -ngl 99 $SPA -fa on -ub 1024 -np 1 -c "$CTX" --jinja $RKW $MMA \
  --metrics --no-webui --host 0.0.0.0 --port 8080 $EXTRA ${EXTRA_SERVER:-} >/dev/null || { log "docker run failed"; exit 5; }
T0=$(date +%s); ok=0
for i in $(seq 1 200); do
  # "failed to fit params" is fatal except the informational "llama_params_fit is not implemented for SPLIT_MODE_TENSOR"
  if docker logs "$NAME" 2>&1 | grep -iE "failed to fit|out of memory|failed to load model|error loading model" | grep -qv "not implemented for"; then log "load error"; docker logs "$NAME" 2>&1 | grep -iE "failed|error|memory" | head -10; break; fi
  curl -s -m2 "localhost:$PORT/health" | grep -q '"ok"' && ok=1 && break
  docker ps -q --filter "name=^${NAME}\$" | grep -q . || { log "server exited"; docker logs "$NAME" 2>&1 | tail -15; break; }
  sleep 3
done
LOAD_S=$(( $(date +%s) - T0 ))
[ $ok = 1 ] || { echo "{\"model\":\"$MODEL\",\"status\":\"server_failed\",\"load_s\":$LOAD_S}" > "$OUT/server-status.json"; exit 6; }
docker logs "$NAME" 2>&1 | grep -iE "SYCL[0-9]+ .*(model|KV|compute) buffer|n_ctx|split|fallback" | head -20 > "$OUT/server-buffers.txt"
log "server healthy after ${LOAD_S}s"

# probe: does the model answer without a reasoning block? Sent twice; the second (warm) answer is the one
# judged, because the first request after load is slow (e.g. ornith-122b 5.9 t/s cold vs 15.3 t/s warm).
for _ in 1 2; do
curl -s -m 300 "localhost:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"'"$MODEL"'","temperature":0,"max_tokens":400,"messages":[{"role":"user","content":"What is 17*23? Answer with just the number."}]}' > "$OUT/probe.json"
done
python3 - "$OUT/probe.json" <<'EOF'
import json,sys,os
d=json.load(open(sys.argv[1])); m=d["choices"][0]["message"]
rc=m.get("reasoning_content") or ""
tps=(d.get("timings") or {}).get("predicted_per_second")
print("probe content=%r reasoning_chars=%d think_tag=%s decode_tps=%s" % (m.get("content","")[:80], len(rc), "<think>" in (m.get("content") or ""), tps))
# a crawl (xe VRAM over-allocation spilling into host RAM, seen at 11 t/s for a 35B) is recorded; < 4 t/s aborts
if tps is not None and tps < float(os.environ.get("PROBE_MIN_TPS","4")): print("probe: decode below PROBE_MIN_TPS (default 4) t/s, aborting (VRAM spill?)"); sys.exit(9)
# PROBE_REQUIRE_REASONING=1 (ladder p1card, thinking on): a model that does not think here makes the whole run void, so stop now
if os.environ.get("PROBE_REQUIRE_REASONING") == "1" and not rc and "<think>" not in (m.get("content") or ""): print("probe: thinking was asked for but the answer has no reasoning; aborting (the run would be void)"); sys.exit(10)
EOF
prc=$?
[ $prc != 0 ] && [ $prc != 9 ] && [ $prc != 10 ] && log "WARN: probe unreadable (rc=$prc), see $OUT/probe.json"
[ $prc = 10 ] && { echo "{\"model\":\"$MODEL\",\"status\":\"no_reasoning\",\"load_s\":$LOAD_S}" > "$OUT/server-status.json"; exit 10; }
[ $prc = 9 ] && { echo "{\"model\":\"$MODEL\",\"status\":\"too_slow\",\"load_s\":$LOAD_S}" > "$OUT/server-status.json"; exit 8; }
echo "{\"model\":\"$MODEL\",\"status\":\"ok\",\"load_s\":$LOAD_S}" > "$OUT/server-status.json"

export LLAMACPP_BASE_URL="http://127.0.0.1:$PORT/v1" LLAMACPP_API_KEY=none
export INSPECT_LOG_LEVEL=warning INSPECT_PY_LOGGER_LEVEL=warning
. .venv/bin/activate
metrics(){ curl -s -m5 "localhost:$PORT/metrics" | grep -E '^llamacpp:(prompt_tokens_total|prompt_seconds_total|tokens_predicted_total|tokens_predicted_seconds_total|n_decode_total)' ; }

IFS=, read -ra SEL <<< "$SELECT"
rc_all=0
while IFS='|' read -r grp id target args <&3; do
  grp=$(echo $grp); id=$(echo $id); [ -z "$id" ] && continue; case $grp in \#*) continue;; esac
  want=0; IFS=, read -ra GRPS <<< "$grp"
  for s in "${SEL[@]}"; do [ "$s" = "$id" ] || [ "$s" = all ] && want=1; for g in "${GRPS[@]}"; do [ "$s" = "$g" ] && want=1; done; done
  [ $want = 1 ] || continue
  if [ "$SIZE" = smoke ]; then args=$(echo "$args" | sed -E "s/--limit [0-9]+/--limit $SMOKE_LIMIT/"); fi
  if ! curl -s -m5 "localhost:$PORT/health" | grep -q '"ok"'; then log "server unhealthy before $id; abort"; rc_all=7; break; fi
  LD=$OUT/$id; mkdir -p "$LD"
  metrics > "$LD/metrics-before.txt"; t0=$(date +%s)
  log "task $id: inspect eval $target $args"
  # shellcheck disable=SC2086
  timeout -k 30 ${TASK_TIMEOUT:-5400} inspect eval $target --model "openai-api/llamacpp/$MODEL" \
    ${SAMPLE:---temperature 0} --seed 42 --sample-shuffle 42 --epochs 1 --max-connections 1 --timeout ${REQ_TIMEOUT:-2400} --max-retries 1 \
    --no-fail-on-error --display plain --log-dir "$LD" $args ${EXTRA_INSPECT:-} > "$LD/inspect.out" 2>&1 < /dev/null
  rc=$?; t1=$(date +%s); metrics > "$LD/metrics-after.txt"
  echo "{\"task\":\"$id\",\"rc\":$rc,\"wall_s\":$((t1-t0)),\"start\":$t0}" > "$LD/run.json"
  log "task $id rc=$rc wall=$((t1-t0))s"; tail -3 "$LD/inspect.out"
  [ $rc = 0 ] || rc_all=1
done 3< suite.conf
exit $rc_all
