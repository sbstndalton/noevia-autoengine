#!/bin/bash
# ladder/run-step.sh STEP CONF [SIZE]     STEP = smoke | p1 | timing | know100 | know100g | mtptune | ctx SIZE | ctxwalk | p1card [TASKS]
# One step of the standard ladder set for one model conf (evals/models/CONF.conf). Called from evalq jobs
# written by queue-model.sh; it does not take the b50 lock itself (evalq holds it). GPU1 only (DEV=1), or both cards
# (DEV=both, gpu2.sh and TWO-GPU.md: GPU0 reserve for production, guard that stops this run, exit 96).
set -uo pipefail
STEP=$1; MODEL=$2; ARG=${3:-}; SFX=$STEP
LAD=$(cd "$(dirname "$0")" && pwd); EV=$HOME/noevia-work/evals; cd "$EV"
STATE=$LAD/state; mkdir -p "$STATE" "$LAD/tmp"
# p1card mock test (p1card-mock-test.sh): fake docker first on PATH, fake server on a free port, state and results
# kept apart. It can never start a real container: the docker it finds must say it is the fake one.
MOCK=${P1CARD_MOCK:-0}
if [ "$MOCK" = 1 ]; then
  [ "$STEP" = p1card ] || { echo "P1CARD_MOCK=1 is for the p1card step only"; exit 2; }
  [ "$(docker mock-ident 2>/dev/null)" = p1card-mock-docker ] || { echo "P1CARD_MOCK=1 needs the fake docker of p1card-mock-test.sh first on PATH. Refusing."; exit 2; }
  STATE=$LAD/results/p1card-mock/state; mkdir -p "$STATE"
fi
log(){ echo "$(date -u +%FT%TZ) [ladder $STEP $MODEL] $*"; }
CONF=models/$MODEL.conf; [ -f "$CONF" ] || { log "no $CONF"; exit 2; }
GGUF= DEV= SPLIT=none DENV= CTX=32768 EXTRA= REASONING=off IMG=
. "$CONF"
. ~/noevia-work/agents/newmodels2/ladder/mtp-resolve.sh 2>/dev/null && mtp_resolve  # 2026-11-20: find the MTP head or fall back to no MTP
[ "$DEV" = 1 ] || [ "$DEV" = both ] || { log "conf DEV=$DEV; the ladder runs on GPU1 only (DEV=1) or on both cards (DEV=both). Refusing."; exit 92; }
[ -n "$IMG" ] || { log "conf sets no IMG. Refusing."; exit 2; }
[ -f "/srv/noevia-models/$GGUF" ] || { log "model file missing: $GGUF"; exit 2; }
# GPU1 guard (same rule as the held campaign jobs): if the P2 container owns GPU1, stop and pause the queue.
docker ps --format '{{.Names}}'
if docker ps --format '{{.Names}}' | grep -qx noevia-inference-llama-sycl-1; then log "GPU1_BUSY_STOP: noevia-inference-llama-sycl-1 is running"; touch queue/PAUSE; exit 90; fi
# Models that spill into system RAM use --fit, which must not meet an explicit -ngl. bin/run-model.sh passes
# -ngl 99, so (method of job 0300) run a temporary copy with --n-gpu-layers auto instead.
NGL="-ngl 99"; RUNNER=bin/run-model.sh
# two-card mode: device args (DEVA) and fit/split args (X2); for DEV=1 DEVA is renderD129 and X2 is empty
GPU2_TAG="$STEP $MODEL"; . "$LAD/gpu2.sh"
if [ "$MOCK" = 1 ] && [ "$DEV" = both ]; then GPU2_MOCK=1; fi
gpu2_args; g2rc=$?; [ $g2rc = 0 ] || { echo "$g2rc" > "$STATE/$MODEL.$SFX.rc"; exit $g2rc; }
G2STOP=""
if [ "$DEV" = both ]; then
  export GPU2_OK=1 GPU2_PROD0 GPU2_MOCK
  G2STOP=$STATE/$MODEL.$SFX.gpu2stop; rm -f "$G2STOP" "$G2STOP.done"
  gpu2_watch "eval-srv-$MODEL" "$G2STOP" $$ & G2PID=$!
fi
case " $EXTRA " in *" --fit on "*)
  NGL="--n-gpu-layers auto"; RUNNER=$LAD/tmp/run-model-$MODEL-$STEP.sh
  sed -e "s/-ngl 99 \$SPA/--n-gpu-layers auto \$SPA/" -e "s|^ROOT=.*|ROOT=$EV; cd \"\$ROOT\"|" bin/run-model.sh > "$RUNNER"
  grep -q -- "--n-gpu-layers auto" "$RUNNER" && ! grep -q -- "-ngl 99" "$RUNNER" || { log "could not rewrite -ngl in the runner copy"; exit 2; }
  trap 'rm -f "$RUNNER"' EXIT;;
esac
# card-settings.tsv row for a conf: "SAMPLE|EXTRA_SERVER|REASONING" (first matching prefix), or exit 1
card_row(){ local p cs cx cr; while IFS='|' read -r p cs cx cr; do p=$(echo $p); case $p in ''|\#*) continue;; esac
  case $1 in "$p"*) echo "$(echo $cs)|$(echo $cx)|$(echo $cr)"; return 0;; esac; done < "$LAD/card-settings.tsv"; return 1; }
need_smoke(){ [ "$(cat "$STATE/$MODEL.smoke.rc" 2>/dev/null)" = 0 ] || { log "smoke has not passed for $MODEL (state/$MODEL.smoke.rc); skipping $STEP"; exit 91; }; }
[ -n "$X2" ] && export EXTRA_SERVER="$X2"
rc=0
case $STEP in
  smoke)   SMOKE_LIMIT=1 SIZE=smoke bash "$RUNNER" "$MODEL" P1 ladder-smoke; rc=$?;;
  p1)      need_smoke; bash "$RUNNER" "$MODEL" P1 ladder-p1; rc=$?;;
  know100) need_smoke; TASK_TIMEOUT=9600 EXTRA_INSPECT='--limit 100' bash "$RUNNER" "$MODEL" mmlu_pro,gpqa ladder-know100; rc=$?;;
  # know100g: GPQA-100 only, for a know100 whose GPQA hit the old 5400 s task cap (job 0454)
  know100g) need_smoke; TASK_TIMEOUT=9600 EXTRA_INSPECT='--limit 100' bash "$RUNNER" "$MODEL" gpqa ladder-know100; rc=$?;;
  # MTP draft-depth tuner: no drafting against draft depths 1 to 4, same-text check at temperature 0 (mtp-tune.sh)
  mtptune) need_smoke; LADDER_RUN_STEP=1 bash "$LAD/mtp-tune.sh" "$MODEL" "$NGL"; rc=$?;;
  # long-context filled needle test (ctx-run.sh, CONTEXT-GOAL.md): one size, or the whole walk in one job. No smoke
  # gate: the run proves the load itself, and exits non-zero unless the model loaded AND passed the needle test.
  ctx)     case $ARG in ''|*[!0-9]*) log "usage: run-step.sh ctx CONF SIZE"; exit 2;; esac; SFX=ctx-$ARG
           LADDER_RUN_STEP=1 CTX_NGL="$NGL" bash "$LAD/ctx-run.sh" "$MODEL" "$ARG"; rc=$?;;
  # p1card: one P1 run with the model card's sampling and thinking mode (CARD-SETTINGS.md). Results go to the tag
  # ladder-p1card, apart from the greedy ladder-p1. top_k/min_p/repeat penalty are llama-server flags (inspect drops
  # them). ARG = optional comma list of P1 task ids: one part of a split run (queue-model.sh --steps p1cardsplit).
  # Conf overrides for slow (GPU1 + RAM) models: P1CARD_CTX, P1CARD_MAX_TOKENS, P1CARD_REQ_TIMEOUT, P1CARD_TIME_LIMIT,
  # P1CARD_TASK_TIMEOUT. With thinking on, the probe must show reasoning or the run stops (rc 10: it would be void).
  p1card)
    need_smoke
    SEL=P1; [ -n "$ARG" ] && { SEL=$ARG; SFX=p1card-${ARG//,/+}; }
    grep -qE '^[[:space:]]*SAMPLE=' "$CONF" && { log "$CONF sets SAMPLE, which would override the card settings. Refusing."; exit 2; }
    row=$(card_row "$MODEL") || { log "no row for $MODEL in card-settings.tsv. Refusing."; echo 2 > "$STATE/$MODEL.$SFX.rc"; exit 2; }
    IFS='|' read -r CS CX CR <<< "$row"
    CTXC=${P1CARD_CTX:-65536}; MAXT=${P1CARD_MAX_TOKENS:-32768}; REQT=${P1CARD_REQ_TIMEOUT:-3600}
    TLIM=${P1CARD_TIME_LIMIT:-3600}; TASKT=${P1CARD_TASK_TIMEOUT:-21600}
    TAG=ladder-p1card; PRT=18095
    if [ "$MOCK" = 1 ]; then
      TAG=ladder-p1card-mock; PRT=${PORT:?the mock needs PORT}
      [ "$PRT" != 18095 ] || { log "mock refuses port 18095 (the live eval server port)"; exit 2; }
    else
      [ "${EVALQ_LOCK_HELD:-0}" = 1 ] || { log "a real p1card run must come from an evalq job (EVALQ_LOCK_HELD=1). Refusing."; exit 93; }
    fi
    # llama-server's own read/write timeout (default 3600 s) must outlast the longest request
    CXS="$CX --timeout $(( REQT + 600 ))"; [ -n "$X2" ] && CXS="$CXS $X2"
    OUTD=$EV/results/runs/$TAG/$MODEL; mkdir -p "$OUTD"
    echo "$(date -u +%FT%TZ) sel=$SEL sample=[$CS] server=[$CXS] reasoning=$CR ctx=$CTXC max_tokens=$MAXT req_timeout=$REQT time_limit=$TLIM task_timeout=$TASKT" >> "$OUTD/card.txt"
    log "card settings: sample=[$CS] server=[$CXS] reasoning=$CR ctx=$CTXC max_tokens=$MAXT tasks=$SEL tag=$TAG"
    PORT=$PRT SAMPLE="$CS" EXTRA_SERVER="$CXS" REASONING_OVERRIDE="$CR" CTX_OVERRIDE=$CTXC \
      PROBE_REQUIRE_REASONING=$([ "$CR" = on ] && echo 1 || echo 0) TASK_TIMEOUT=$TASKT REQ_TIMEOUT=$REQT \
      EXTRA_INSPECT="--max-tokens $MAXT --time-limit $TLIM" bash "$RUNNER" "$MODEL" "$SEL" "$TAG"; rc=$?;;
  ctxwalk) LADDER_RUN_STEP=1 CTX_NGL="$NGL" bash "$LAD/ctx-run.sh" "$MODEL" walk; rc=$?;;
  timing)
    need_smoke
    OUT=$LAD/results/timing/$MODEL; mkdir -p "$OUT"; NAME=eval-srv-$MODEL; PORT=18095
    [ -f "$LAD/timing-corpus.txt" ] || python3 "$LAD/build-corpus.py" "$LAD/timing-corpus.txt" || exit 2
    if docker ps -q --filter name=^eval-srv- | grep -q .; then log "another eval-srv container is running"; exit 3; fi
    timeout 60 docker rm -f "$NAME" >/dev/null 2>&1
    trap 'timeout 60 docker logs "$NAME" > "$OUT/server.log" 2>&1; timeout 60 docker rm -f "$NAME" >/dev/null 2>&1; rm -f "$LAD/tmp/run-model-$MODEL-$STEP.sh"' EXIT
    R=$(getent group render | cut -d: -f3)
    echo "$(date -u +%FT%TZ) img=$IMG gguf=$GGUF dev=$DEV ctx=$CTX denv=[$DENV] reasoning=$REASONING ngl=[$NGL] extra=[$EXTRA]$([ -n "$X2" ] && echo " two-gpu=[$DEVA $X2]")" >> "$OUT/server-config.txt"
    # same server flags as bin/run-model.sh
    # shellcheck disable=SC2086
    docker run -d --name "$NAME" $DENV $DEVA --group-add "$R" -p 127.0.0.1:$PORT:8080 \
      -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server "$IMG" \
      -m "/m/$GGUF" --alias "$MODEL" $NGL -fa on -ub 1024 -np 1 -c "${TIMING_CTX:-57344}" --jinja --reasoning "$REASONING" \
      --metrics --no-webui --host 0.0.0.0 --port 8080 $EXTRA $X2 >/dev/null || { log "docker run failed"; exit 5; }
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
    python3 "$LAD/stream-timing.py" --model "$MODEL" --out "$OUT" --sizes "${TIMING_SIZES:-49152}" --note "img=$IMG gguf=$GGUF ctx=$CTX reasoning=$REASONING extra=[$EXTRA]"; rc=$?;;
  *) log "unknown step $STEP"; exit 2;;
esac
if [ -n "$G2STOP" ]; then
  touch "$G2STOP.done"; kill "$G2PID" 2>/dev/null; wait "$G2PID" 2>/dev/null
  if [ -s "$G2STOP" ]; then log "GPU2_GUARD_STOP: $(cat "$G2STOP") (step rc was $rc; the run is void)"; rc=96; fi
  rm -f "$G2STOP.done"
fi
echo "$rc" > "$STATE/$MODEL.$SFX.rc"
log "step finished rc=$rc"
exit $rc
