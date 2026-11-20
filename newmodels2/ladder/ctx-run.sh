#!/bin/bash
# ladder/ctx-run.sh CONF SIZE      one long-context run: load CONF's model at context SIZE on GPU1, filled needle test
# ladder/ctx-run.sh CONF walk      walk the planned sizes in order in one process, stop at the first failure
# ladder/ctx-run.sh --plan CONF [SIZES]   print the planned sizes (or the comma list SIZES) with time estimates (no GPU, nothing started)
#
# Owner rule (CONTEXT-GOAL.md): at least 128K, better the native maximum, never YaRN or any other context
# extension. What one run does:
#   1. reads the native maximum from the GGUF header and refuses a SIZE above it;
#   2. starts the server on GPU1 with -c SIZE, KV on the GPU at the conf's type (f16). If that load fails for
#      lack of GPU memory it retries ONCE with the KV cache in system RAM (--no-kv-offload). It never changes the
#      KV type. A conf with "--fit on" keeps it (run-step.sh passes --n-gpu-layers auto);
#   3. runs ctx-test.py: a prompt of about 90% of SIZE, 10 needles, temperature 0;
#   4. writes results/ctx/CONF/SIZE/{summary.md,result.json,state,server-*.log}.
# Exit 0 only for a pass (loaded AND at least 9 of 10 needles). Every other end is a non-zero exit with the
# reason in the state file: a server that did not start can never look like a finished test.
# A SIZE is skipped (exit 91) when a smaller size already failed for this conf (CTX_FORCE=1 overrides).
#
# Real runs only from an evalq job through run-step.sh (LADDER_RUN_STEP=1, EVALQ_LOCK_HELD=1), GPU1 only (DEV=1), or both
# cards (DEV=both: only under run-step.sh's two-card guard, GPU2_OK=1; fit/split args are measured again per server start).
# Test with no GPU: CTX_MOCK=1 [CTX_MOCK_MODE=ok|miss|capped|think|die|slow|notmock|wrongctx] [CTX_MOCK_LOAD=fail|oom|oom-unless-ram|oom-on-die]
#   bash ctx-run.sh CONF SIZE     -> fake server (mock-ctx-server.py) on a free port, results in results/ctx-mock/.
#   The mock port is never 18095 and never a port in use; the test refuses a server that does not say it is the mock.
set -uo pipefail
LAD=$(cd "$(dirname "$0")" && pwd); EV=$HOME/noevia-work/evals
PLAN=0; [ "${1:-}" = --plan ] && { PLAN=1; shift; }
MODEL=${1:?usage: ctx-run.sh CONF SIZE|walk   or   ctx-run.sh --plan CONF}; SIZE=${2:-}
log(){ echo "$(date -u +%FT%TZ) [ladder ctx $MODEL ${SIZE:-plan}] $*"; }
CONF=$EV/models/$MODEL.conf; [ -f "$CONF" ] || { log "no $CONF"; exit 2; }
GGUF= DEV= SPLIT=none DENV= CTX=32768 EXTRA= REASONING=off IMG=
. "$CONF"
. ~/noevia-work/agents/newmodels2/ladder/mtp-resolve.sh 2>/dev/null && mtp_resolve  # 2026-11-20: find the MTP head or fall back to no MTP
[ "$DEV" = 1 ] || [ "$DEV" = both ] || { log "conf DEV=$DEV; the ladder runs on GPU1 only (DEV=1) or on both cards (DEV=both). Refusing."; exit 92; }
GPU2_TAG="ctx $MODEL"; . "$LAD/gpu2.sh"; DEVA="--device /dev/dri/renderD129"; X2=""
if [ "$DEV" = both ] && [ $PLAN = 0 ] && [ "${CTX_MOCK:-0}" != 1 ] && [ "${GPU2_OK:-0}" != 1 ]; then log "DEV=both runs only under run-step.sh's two-card guard. Refusing."; exit 93; fi
[ -n "$IMG" ] || { log "conf sets no IMG. Refusing."; exit 2; }
FILE=/srv/noevia-models/$GGUF; [ -f "$FILE" ] || { log "model file missing: $GGUF"; exit 2; }
case " $EXTRA $DENV " in *rope*|*yarn*|*grp-attn*|*override-kv*|*ROPE*|*YARN*) log "the conf carries a context-extension or metadata-override flag. Refusing (owner rule: no YaRN, no extension)."; exit 94;; esac
PF=""; [ "$REASONING" != off ] && PF="$PF --thinking"
case " $EXTRA " in *" --fit on "*) PF="$PF --big";; esac
# shellcheck disable=SC2086
if [ $PLAN = 1 ]; then exec python3 "$LAD/ctx-plan.py" plan "$MODEL" "$FILE" $PF ${SIZE:+--sizes $SIZE}; fi
[ -n "$SIZE" ] || { log "no SIZE"; exit 2; }
MOCK=${CTX_MOCK:-0}
if [ "$SIZE" = walk ]; then
  mkdir -p "$LAD/tmp" "$LAD/state"
  # shellcheck disable=SC2086
  python3 "$LAD/ctx-plan.py" plan "$MODEL" "$FILE" $PF > "$LAD/tmp/.ctxplan.$$" || { rm -f "$LAD/tmp/.ctxplan.$$"; exit 2; }
  rc=0
  while IFS=$'\t' read -r s est _ _ note <&3; do
    case $s in \#*) echo "$s $est"; continue;; esac
    log "walk: size $s, estimate $est min"
    bash "$0" "$MODEL" "$s"; rc=$?
    [ ${LADDER_RUN_STEP:-0} = 1 ] && echo "$rc" > "$LAD/state/$MODEL.ctx-$s.rc"
    [ $rc = 0 ] || { log "walk: stopped at $s (rc=$rc); larger sizes are not run"; break; }
  done 3< "$LAD/tmp/.ctxplan.$$"
  rm -f "$LAD/tmp/.ctxplan.$$"; exit $rc
fi
case $SIZE in ''|*[!0-9]*) log "SIZE must be a number of tokens or 'walk'"; exit 2;; esac
if [ "$MOCK" != 1 ]; then
  [ "${LADDER_RUN_STEP:-0}" = 1 ] && [ "${EVALQ_LOCK_HELD:-0}" = 1 ] || { log "a real run must come from an evalq job through run-step.sh (use CTX_MOCK=1 to test). Refusing."; exit 93; }
fi
RES=$LAD/results/ctx; [ "$MOCK" = 1 ] && RES=$LAD/results/ctx-mock
OUT=$RES/$MODEL/$SIZE; mkdir -p "$RES/$MODEL" "$LAD/tmp"
if [ -e "$OUT/state" ] || [ -e "$OUT/result.json" ]; then mkdir -p "$RES/$MODEL/previous"; mv "$OUT" "$RES/$MODEL/previous/$SIZE-$(date -u +%Y%m%dT%H%M%SZ)"; fi
mkdir -p "$OUT"
NATIVE=$(python3 "$LAD/ctx-plan.py" native "$FILE") || { log "could not read the native maximum from $GGUF"; exit 2; }
echo "$NATIVE" > "$RES/$MODEL/native-max.txt"
KVT=f16; case " $EXTRA " in *" -ctk "*) KVT=$(echo " $EXTRA " | sed -E 's/.* -ctk ([^ ]+).*/\1/');; esac
KV=gpu; RETRIED=""; LOADED=0; NAME=eval-srv-$MODEL; MPID=""; LOAD_S=""
NOTE="img=$IMG gguf=$GGUF reasoning=$REASONING extra=[$EXTRA]"
T(){ python3 "$LAD/ctx-test.py" --model "$MODEL" --conf "$MODEL" --ctx "$SIZE" --native "$NATIVE" --out "$OUT" --kv-location "$KV" --kv-type "$KVT" --retried "$RETRIED" --note "$NOTE" --mock "$MOCK" "$@"; }
fail(){ local code=$1; shift; T --write-fail "$*" --loaded "$LOADED" >/dev/null; log "FAIL: $*"; cat "$OUT/state"; exit "$code"; }

[ "$SIZE" -le "$NATIVE" ] || fail 94 "refused: $SIZE is above the native maximum $NATIVE (no context extension)"
if [ "${CTX_FORCE:-0}" != 1 ]; then
  for st in "$RES/$MODEL"/*/state; do
    [ -e "$st" ] || continue; s=$(basename "$(dirname "$st")")
    case $s in *[!0-9]*) continue;; esac
    if [ "$s" -lt "$SIZE" ] && grep -q '^fail' "$st"; then
      echo "skipped: the smaller size $s failed ($(cat "$st"))" > "$OUT/state"; log "$(cat "$OUT/state")"; exit 91
    fi
  done
fi
if [ "$MOCK" = 1 ]; then
  PORT=${CTX_MOCK_PORT:-$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')}
  [ "$PORT" != 18095 ] || { log "mock test refuses port 18095 (the live eval server port)"; exit 2; }
else
  PORT=18095
  if docker ps -q --filter name=^eval-srv- | grep -q .; then fail 3 "refused: another eval-srv container is running"; fi
fi
if ss -ltn | awk '{print $4}' | grep -qE "[:.]$PORT\$"; then [ "$MOCK" = 1 ] && { log "port $PORT is in use. Refusing."; exit 2; }; fail 3 "refused: port $PORT is in use"; fi
MINFREE=${CTX_MIN_FREE_GB:-12}
memavail(){ awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
AV=$(memavail); [ "$AV" -ge $(( MINFREE + 2 )) ] || fail 4 "refused: free system memory is ${AV} GB, the run needs at least $(( MINFREE + 2 )) GB (floor $MINFREE GB)"
read -r _ EST TMO _ <<< "$(python3 "$LAD/ctx-plan.py" est "$MODEL" "$FILE" "$SIZE" $PF)"
DEADLINE=${CTX_DEADLINE:-$(( TMO - 600 ))}
OOMRE='failed to allocate|alloc FAILED|unable to allocate|out of memory|OUT_OF_(DEVICE|HOST)_MEMORY|bad_alloc'
is_oom(){ grep -qiE "$OOMRE" "$OUT/server-$KV.log" 2>/dev/null; }
stop_server(){
  if [ "$MOCK" = 1 ]; then [ -n "$MPID" ] && { kill "$MPID" 2>/dev/null; wait "$MPID" 2>/dev/null; MPID=""; }; return 0; fi
  timeout 30 docker ps -a -q --filter "name=^${NAME}\$" | grep -q . || return 0
  timeout 60 docker logs "$NAME" > "$OUT/server-$KV.log" 2>&1
  for _ in 1 2 3 4 5; do timeout -k 10 60 docker rm -f "$NAME" >/dev/null 2>&1; timeout 30 docker ps -a -q --filter "name=^${NAME}\$" | grep -q . || return 0; sleep 3; done
  log "ERROR: $NAME still present"; return 1
}
trap 'stop_server' EXIT
trap 'LOADED=$LOADED; T --write-fail "timed out (the job was stopped from outside before the test finished)" --loaded "$LOADED" >/dev/null; exit 143' TERM INT HUP
start_server(){   # 0 = healthy
  local kva="" t0 ok=0; [ "$KV" = ram ] && kva="--no-kv-offload"; t0=$(date +%s)
  if [ "$MOCK" = 1 ]; then
    python3 "$LAD/mock-ctx-server.py" "$PORT" --n-ctx "$SIZE" --alias "$MODEL" --mode "${CTX_MOCK_MODE:-ok}" --kv "$KV" --load "${CTX_MOCK_LOAD:-ok}" > "$OUT/server-$KV.log" 2>&1 &
    MPID=$!
    for _ in $(seq 1 30); do curl -s -m2 "localhost:$PORT/health" | grep -q '"ok"' && { ok=1; break; }; kill -0 "$MPID" 2>/dev/null || break; sleep 0.3; done
  else
    local cap=$(( $(memavail) - MINFREE )) mema ngl=${CTX_NGL:--ngl 99} r
    mema="--memory=${cap}g --memory-swap=${cap}g"; case " $DENV " in *--memory*) mema="";; esac
    r=$(getent group render | cut -d: -f3)
    if [ "$DEV" = both ]; then gpu2_args || { log "two-card start check refused (see the line above)"; return 1; }; fi
    echo "$(date -u +%FT%TZ) img=$IMG gguf=$GGUF dev=$DEV ctx=$SIZE kv=$KV/$KVT denv=[$DENV $mema] reasoning=$REASONING ngl=[$ngl] extra=[$EXTRA $kva]$([ -n "$X2" ] && echo " two-gpu=[$DEVA $X2]")" >> "$OUT/server-config.txt"
    timeout 60 docker rm -f "$NAME" >/dev/null 2>&1
    # same server flags as run-step.sh timing, plus: no prompt cache in RAM, no context shift, a memory cap that keeps $MINFREE GB of system RAM free
    # shellcheck disable=SC2086
    docker run -d --name "$NAME" $DENV $mema $DEVA --group-add "$r" -p 127.0.0.1:$PORT:8080 \
      -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server "$IMG" \
      -m "/m/$GGUF" --alias "$MODEL" $ngl -fa on -ub 1024 -np 1 -c "$SIZE" --jinja --reasoning "$REASONING" \
      --metrics --no-webui --host 0.0.0.0 --port 8080 --cache-ram 0 --no-context-shift $EXTRA $kva $X2 >/dev/null || { log "docker run failed"; return 1; }
    for _ in $(seq 1 300); do
      curl -s -m2 "localhost:$PORT/health" | grep -q '"ok"' && { ok=1; break; }
      timeout 30 docker ps -q --filter "name=^${NAME}\$" | grep -q . || { log "server exited during load"; break; }
      [ "$(memavail)" -ge "$MINFREE" ] || { log "free system memory fell under $MINFREE GB during load"; break; }
      sleep 3
    done
  fi
  LOAD_S=$(( $(date +%s) - t0 ))
  [ $ok = 1 ]
}
log "native maximum $NATIVE, size $SIZE, estimate $EST min, request deadline $DEADLINE s, free memory $AV GB, port $PORT$([ "$MOCK" = 1 ] && echo ' (MOCK)')"
while :; do
  log "starting the server, KV cache on: $KV ($KVT)"
  if ! start_server; then
    stop_server; tail -8 "$OUT/server-$KV.log" 2>/dev/null
    if is_oom && [ "$KV" = gpu ]; then
      log "load failed for lack of GPU memory; one retry with the KV cache in system RAM (--no-kv-offload)"
      RETRIED="KV on the GPU did not load (out of GPU memory); retried once with the KV cache in system RAM"; KV=ram
      AV=$(memavail); [ "$AV" -ge $(( MINFREE + 2 )) ] || fail 4 "out of memory (KV on the GPU did not fit; no RAM retry: free system memory is ${AV} GB)"
      continue
    fi
    if is_oom; then fail 6 "out of memory (did not load with the KV cache in system RAM either)"; fi
    [ "$(memavail)" -ge "$MINFREE" ] || fail 6 "out of memory (free system memory fell under $MINFREE GB during load; KV cache on: $KV)"
    fail 6 "did not load (the server did not become healthy; see server-$KV.log)"
  fi
  LOADED=1; log "server healthy after ${LOAD_S}s"
  timeout -k 30 $(( DEADLINE + 300 )) python3 "$LAD/ctx-test.py" --base "http://127.0.0.1:$PORT" --model "$MODEL" --conf "$MODEL" --ctx "$SIZE" --native "$NATIVE" \
    --out "$OUT" --kv-location "$KV" --kv-type "$KVT" --retried "$RETRIED" --note "$NOTE" --mock "$MOCK" --thinking "$([ "$REASONING" != off ] && echo 1 || echo 0)" \
    --deadline "$DEADLINE" --container "$([ "$MOCK" = 1 ] || echo "$NAME")" --min-free-gb "$MINFREE" --load-s "$LOAD_S"
  trc=$?
  stop_server
  case $trc in
    0) break;;
    124|137) fail 22 "timed out (the test did not end within $(( DEADLINE + 300 )) s)";;
    23|27)
      if is_oom && [ "$KV" = gpu ]; then
        log "the server ran out of GPU memory after loading; one retry with the KV cache in system RAM"
        RETRIED="KV on the GPU ran out of GPU memory during the test; retried once with the KV cache in system RAM"; KV=ram; LOADED=0
        AV=$(memavail); [ "$AV" -ge $(( MINFREE + 2 )) ] || fail 4 "out of memory (KV on the GPU did not fit; no RAM retry: free system memory is ${AV} GB)"
        continue
      fi
      is_oom && fail 6 "out of memory (during the test, KV cache on: $KV)"
      break;;
    *) break;;
  esac
done
[ -s "$OUT/state" ] || fail 1 "no result was written (test exit $trc)"
log "result: $(cat "$OUT/state")  (summary: $OUT/summary.md)"
grep -q '^pass' "$OUT/state" && [ "$trc" = 0 ] && exit 0
[ "$trc" = 0 ] && trc=1
exit "$trc"
