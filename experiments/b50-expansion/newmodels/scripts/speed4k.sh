#!/bin/bash
# usage: speed4k.sh MODEL   -- run ONLY inside an evalq job (evalq holds ~/noevia-work/b50.lock)
# Starts the same scratch server bin/run-model.sh would (container eval-srv-MODEL, models/MODEL.conf, image $IMG),
# runs a smoke chat + short decode + two ~4K-token prefills, and takes decode/prefill t/s from /metrics deltas of the
# SECOND (warm) 4K request. Output: ~/noevia-work/newmodels/runs/MODEL/{speed.json,server.log,buffers.txt}
# exit 6 = server failed to load (caller should skip P1).
set -uo pipefail
EV=~/noevia-work/evals; NM=~/noevia-work/newmodels; cd $EV
MODEL=$1; PORT=${PORT:-18095}; IMG=${IMG:-dfd8e9bfdc67}
GGUF= DEV= SPLIT=none DENV= CTX=32768 EXTRA= REASONING=off MMPROJ= VISION=no
. models/$MODEL.conf
EXTRA="$EXTRA ${XEXTRA:-}"   # XEXTRA/OUTSUF: draft-head speed run (owner inbox 2026-11-12 03:20Z)
OUT=$NM/runs/$MODEL${OUTSUF:-}; mkdir -p $OUT; NAME=eval-srv-$MODEL
case $DEV in 0) DA="--device /dev/dri/renderD128";; 1) DA="--device /dev/dri/renderD129";; *) DA="--device /dev/dri/renderD128 --device /dev/dri/renderD129";; esac
SPA=""; [ "$DEV" = "01" ] && SPA="-sm $SPLIT"
R=$(getent group render | cut -d: -f3)
D(){ timeout -k 10 60 docker "$@"; }
stop(){ ~/noevia-work/evals/bin/swapchk.sh end $OUT/swap.txt; D logs $NAME > $OUT/server.log 2>&1; D rm -f $NAME >/dev/null 2>&1; kill ${MON:-0} 2>/dev/null; true; }
trap stop EXIT; ~/noevia-work/evals/bin/swapchk.sh start $OUT/swap.txt $NAME
D ps -q --filter name=^eval-srv- | grep -q . && { echo "another eval-srv running"; exit 3; }
D rm -f $NAME >/dev/null 2>&1
echo "$(date -u +%FT%TZ) img=$IMG gguf=$GGUF dev=$DEV split=$SPLIT ctx=$CTX denv=[$DENV] extra=[$EXTRA]" | tee $OUT/speed-config.txt
# shellcheck disable=SC2086
docker run -d --name $NAME $DENV $DA --group-add $R -p 127.0.0.1:$PORT:8080 -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server $IMG \
  -m /m/$GGUF --alias $MODEL -ngl 99 $SPA -fa on -ub 1024 -np 1 -c $CTX --jinja --reasoning $REASONING \
  --metrics --no-webui --host 0.0.0.0 --port 8080 $EXTRA >/dev/null || exit 5
( while sleep 2; do echo "$(date +%s) $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) $(docker stats --no-stream --format '{{.MemUsage}}' $NAME 2>/dev/null)"; done ) > $OUT/mem.txt & MON=$!
T0=$(date +%s); ok=0
for i in $(seq 1 ${LOAD_POLLS:-300}); do
  if docker logs $NAME 2>&1 | grep -iE "failed to fit|out of memory|failed to load model|error loading model" | grep -v "already set by user" | grep -qv "not implemented for"; then echo "load error"; docker logs $NAME 2>&1 | grep -iE "failed|error|memory" | head; break; fi
  curl -s -m2 localhost:$PORT/health | grep -q '"ok"' && ok=1 && break
  docker ps -q --filter "name=^$NAME\$" | grep -q . || { echo "server exited"; docker logs $NAME 2>&1 | tail -15; break; }
  sleep 3
done
LOAD_S=$(( $(date +%s)-T0 )); echo "load_s=$LOAD_S ok=$ok"
docker logs $NAME 2>&1 | grep -iE "SYCL[0-9]+ .*(model|KV|compute) buffer|CPU_Mapped|CPU .*buffer|n_ctx|fallback|fit" | head -30 > $OUT/buffers.txt
[ $ok = 1 ] || { echo "{\"model\":\"$MODEL\",\"status\":\"server_failed\",\"load_s\":$LOAD_S}" > $OUT/speed.json; exit 6; }
timeout -k 10 ${SPEED_TMO:-1500} python3 $NM/scripts/speed4k.py $PORT $MODEL $LOAD_S $OUT/speed.json
