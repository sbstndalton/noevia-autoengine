#!/bin/bash
# KV hot/cold step (a) bench, GPU1 only (renderD129), run as ONE evalq job (lock=yes). Arms, same prompt token ids:
#   stock  autoengine-llama:5f60181-master, KV on GPU      (control for the swapped libllama)
#   gpu    kvhot image, KV on GPU                           (flag off)
#   ram    kvhot image, --no-kv-offload (all KV in RAM)
#   hc2    kvhot image, LLAMA_KV_HOST_LAYERS=2 (2 KV layers in RAM, rest on GPU)
#   hc4    kvhot image, LLAMA_KV_HOST_LAYERS=4
# usage: kvhot-bench.sh IMG GGUF CTX NTOK NPRED OUTDIR [ARMS]
set -uo pipefail
IMG=$1 GGUF=$2 CTX=$3 NTOK=$4 NPRED=$5 OUT=$6 ARMS=${7:-stock gpu ram hc2 hc4}
STOCK=autoengine-llama:5f60181-master
PORT=18197 NAME=eval-kvhot
HERE=$(cd "$(dirname "$0")" && pwd)
CORPUS=$HOME/noevia-work/agents/newmodels2/ladder/ctx-corpus.txt
R=$(getent group render | cut -d: -f3)
mkdir -p "$OUT"
log(){ echo "$(date -u +%FT%TZ) [kvhot] $*"; }
[ "$(ls ~/noevia-work/evals/running/*.job 2>/dev/null | grep -v kvhot)" = "" ] || { log "another job is running; refusing"; exit 3; }
ss -ltn | grep -q ":$PORT " && { log "port $PORT busy"; exit 3; }
for arm in $ARMS; do
  img=$IMG env="" extra=""
  case $arm in
    stock) img=$STOCK;;
    gpu) ;;
    ram) extra="--no-kv-offload";;
    hc*) env="-e LLAMA_KV_HOST_LAYERS=${arm#hc}";;
  esac
  docker rm -f $NAME >/dev/null 2>&1
  log "arm $arm img=$img env=[$env] extra=[$extra] mem_avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)MiB"
  # shellcheck disable=SC2086
  docker run -d --name $NAME $env --device /dev/dri/renderD129 --group-add "$R" -p 127.0.0.1:$PORT:8080 \
    -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server "$img" -m "/m/$GGUF" --alias kvhot -ngl 99 -fa on \
    -b 2048 -ub 1024 -np 1 -c "$CTX" -ctk f16 -ctv f16 --no-webui --host 0.0.0.0 --port 8080 --cache-ram 0 $extra >/dev/null \
    || { log "docker run failed"; continue; }
  ok=0
  for i in $(seq 1 120); do
    curl -s -m2 localhost:$PORT/health | grep -q '"ok"' && { ok=1; break; }
    docker ps -q --filter name=^$NAME\$ | grep -q . || break
    sleep 3
  done
  docker logs $NAME > "$OUT/server-$arm.log" 2>&1
  if [ $ok = 1 ]; then
    timeout 3000 python3 "$HERE/kvhot-bench.py" $PORT "$CORPUS" "$NTOK" "$NPRED" "$OUT/$arm.json" || log "arm $arm bench failed rc $?"
  else
    log "arm $arm: server did not start"; tail -5 "$OUT/server-$arm.log"
  fi
  docker logs $NAME > "$OUT/server-$arm.log" 2>&1
  grep -E "KV buffer size|KV_HOST|kv_self|llama_kv_cache: +(CPU|SYCL)" "$OUT/server-$arm.log" | head -6
  docker rm -f $NAME >/dev/null 2>&1
done
log "done"
python3 "$HERE/kvhot-summary.py" "$OUT" "${LABEL:-$(basename $OUT)}"
