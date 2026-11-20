#!/bin/bash
# ladder/run-step.sh STEP CONF      STEP = smoke | p1 | timing | know100 | mtptune
# One step of the standard ladder set for one model conf (evals/models/CONF.conf). Called from evalq jobs
# written by queue-model.sh; it does not take the b50 lock itself (evalq holds it). GPU1 only.
set -uo pipefail
STEP=$1; MODEL=$2
LAD=$(cd "$(dirname "$0")" && pwd); EV=$HOME/noevia-work/evals; cd "$EV"
STATE=$LAD/state; mkdir -p "$STATE" "$LAD/tmp"
log(){ echo "$(date -u +%FT%TZ) [ladder $STEP $MODEL] $*"; }
CONF=models/$MODEL.conf; [ -f "$CONF" ] || { log "no $CONF"; exit 2; }
GGUF= DEV= SPLIT=none DENV= CTX=32768 EXTRA= REASONING=off IMG=
. "$CONF"
[ "$DEV" = 1 ] || { log "conf DEV=$DEV; the ladder runs on GPU1 only (DEV=1). Refusing."; exit 92; }
[ -n "$IMG" ] || { log "conf sets no IMG. Refusing."; exit 2; }
[ -f "/srv/noevia-models/$GGUF" ] || { log "model file missing: $GGUF"; exit 2; }
# GPU1 guard (same rule as the held campaign jobs): if the P2 container owns GPU1, stop and pause the queue.
docker ps --format '{{.Names}}'
if docker ps --format '{{.Names}}' | grep -qx noevia-inference-llama-sycl-1; then log "GPU1_BUSY_STOP: noevia-inference-llama-sycl-1 is running"; touch queue/PAUSE; exit 90; fi
# Models that spill into system RAM use --fit, which must not meet an explicit -ngl. bin/run-model.sh passes
# -ngl 99, so (method of job 0300) run a temporary copy with --n-gpu-layers auto instead.
NGL="-ngl 99"; RUNNER=bin/run-model.sh
case " $EXTRA " in *" --fit on "*)
  NGL="--n-gpu-layers auto"; RUNNER=$LAD/tmp/run-model-$MODEL-$STEP.sh
  sed -e "s/-ngl 99 \$SPA/--n-gpu-layers auto \$SPA/" -e "s|^ROOT=.*|ROOT=$EV; cd \"\$ROOT\"|" bin/run-model.sh > "$RUNNER"
  grep -q -- "--n-gpu-layers auto" "$RUNNER" && ! grep -q -- "-ngl 99" "$RUNNER" || { log "could not rewrite -ngl in the runner copy"; exit 2; }
  trap 'rm -f "$RUNNER"' EXIT;;
esac
need_smoke(){ [ "$(cat "$STATE/$MODEL.smoke.rc" 2>/dev/null)" = 0 ] || { log "smoke has not passed for $MODEL (state/$MODEL.smoke.rc); skipping $STEP"; exit 91; }; }
rc=0
case $STEP in
  smoke)   SIZE=smoke bash "$RUNNER" "$MODEL" P1 ladder-smoke; rc=$?;;
  p1)      need_smoke; bash "$RUNNER" "$MODEL" P1 ladder-p1; rc=$?;;
  know100) need_smoke; EXTRA_INSPECT='--limit 100' bash "$RUNNER" "$MODEL" mmlu_pro,gpqa ladder-know100; rc=$?;;
  # MTP draft-depth tuner: no drafting against draft depths 1 to 4, same-text check at temperature 0 (mtp-tune.sh)
  mtptune) need_smoke; LADDER_RUN_STEP=1 bash "$LAD/mtp-tune.sh" "$MODEL" "$NGL"; rc=$?;;
  timing)
    need_smoke
    OUT=$LAD/results/timing/$MODEL; mkdir -p "$OUT"; NAME=eval-srv-$MODEL; PORT=18095
    [ -f "$LAD/timing-corpus.txt" ] || python3 "$LAD/build-corpus.py" "$LAD/timing-corpus.txt" || exit 2
    if docker ps -q --filter name=^eval-srv- | grep -q .; then log "another eval-srv container is running"; exit 3; fi
    timeout 60 docker rm -f "$NAME" >/dev/null 2>&1
    trap 'timeout 60 docker logs "$NAME" > "$OUT/server.log" 2>&1; timeout 60 docker rm -f "$NAME" >/dev/null 2>&1; rm -f "$LAD/tmp/run-model-$MODEL-$STEP.sh"' EXIT
    R=$(getent group render | cut -d: -f3)
    echo "$(date -u +%FT%TZ) img=$IMG gguf=$GGUF dev=$DEV ctx=$CTX denv=[$DENV] reasoning=$REASONING ngl=[$NGL] extra=[$EXTRA]" >> "$OUT/server-config.txt"
    # same server flags as bin/run-model.sh
    # shellcheck disable=SC2086
    docker run -d --name "$NAME" $DENV --device /dev/dri/renderD129 --group-add "$R" -p 127.0.0.1:$PORT:8080 \
      -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server "$IMG" \
      -m "/m/$GGUF" --alias "$MODEL" $NGL -fa on -ub 1024 -np 1 -c "$CTX" --jinja --reasoning "$REASONING" \
      --metrics --no-webui --host 0.0.0.0 --port 8080 $EXTRA >/dev/null || { log "docker run failed"; exit 5; }
    ok=0
    for i in $(seq 1 200); do
      curl -s -m2 "localhost:$PORT/health" | grep -q '"ok"' && { ok=1; break; }
      docker ps -q --filter "name=^${NAME}\$" | grep -q . || { log "server exited"; docker logs "$NAME" 2>&1 | tail -15; break; }
      sleep 3
    done
    [ $ok = 1 ] || { log "server did not become healthy"; echo 6 > "$STATE/$MODEL.$STEP.rc"; exit 6; }
    log "server healthy"
    # one short warm-up so the first timed request does not pay first-request start-up cost
    curl -s -m 300 "localhost:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
      -d '{"model":"'"$MODEL"'","temperature":0,"max_tokens":16,"cache_prompt":false,"messages":[{"role":"user","content":"Say hi."}]}' >/dev/null
    python3 "$LAD/stream-timing.py" --model "$MODEL" --out "$OUT" --note "img=$IMG gguf=$GGUF ctx=$CTX reasoning=$REASONING extra=[$EXTRA]"; rc=$?;;
  *) log "unknown step $STEP"; exit 2;;
esac
echo "$rc" > "$STATE/$MODEL.$STEP.rc"
log "step finished rc=$rc"
exit $rc
