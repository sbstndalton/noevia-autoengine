#!/bin/bash
# ladder/prodcheck.sh CAND [CHECK]   CAND = sycl | vk12429 | base11610; CHECK = prodcheck (default) | prodcheck2   (GPU1 only; see ladder/PRODCHECK.md)
# Production-compatibility check of one engine image: router mode with production's own args and a copy of
# production's models.ini (ladder/prodcheck/models.ini), on GPU1 (/dev/dri/renderD129), port 127.0.0.1:18096
# (18095 is the live eval server; never used here). The checks themselves are in prodcheck.py.
# Called from evalq jobs only (evalq holds the b50 lock). Touches no noevia-* container and no production file.
set -uo pipefail
CAND=${1:?usage: prodcheck.sh sycl|vk12429|base11610 [prodcheck|prodcheck2]}; CHECK=${2:-prodcheck}
case $CHECK in prodcheck|prodcheck2) ;; *) echo "unknown check $CHECK"; exit 2;; esac
LAD=$(cd "$(dirname "$0")" && pwd)
log(){ echo "$(date -u +%FT%TZ) [prodcheck $CAND] $*"; }
case $CAND in
  sycl)      IMG=autoengine-llama:5f60181-master;;
  vk12429)   IMG=ghcr.io/ggml-org/llama.cpp@sha256:2d9c3250035f658f5b3e67ee8d3919dbac0979248bf5a1323998ec376af5d749;;
  base11610) IMG=noevia-embed:b11610-n5;;
  *) log "unknown candidate"; exit 2;;
esac
[ "${EVALQ_LOCK_HELD:-0}" = 1 ] || { log "not started by evalq with the b50 lock. Refusing."; exit 93; }
PORT=18096; NAME=eval-prodcheck-$CAND; OUT=$LAD/results/$CHECK/$CAND; CACHE=$LAD/tmp/prodcheck-cache-$CAND
mkdir -p "$OUT" "$CACHE"
docker image inspect "$IMG" >/dev/null 2>&1 || { log "image $IMG not present"; exit 2; }
[ -f "$LAD/prodcheck/models.ini" ] || { log "no ladder/prodcheck/models.ini"; exit 2; }
if docker ps --format '{{.Names}}' | grep -qx noevia-inference-llama-sycl-1; then log "GPU1_BUSY_STOP: noevia-inference-llama-sycl-1 is running"; exit 90; fi
if docker ps -q --filter name=^eval-srv- | grep -q . || docker ps -q --filter name=^eval-prodcheck- | grep -q .; then log "another eval server container is running"; exit 3; fi
if ss -ltnH "sport = :$PORT" | grep -q .; then log "port $PORT is in use"; exit 4; fi
FREE=$(df -BG --output=avail /srv/noevia-models | tail -1 | tr -dc 0-9); [ "$FREE" -ge 130 ] || { log "only ${FREE}G free on /srv/noevia-models"; exit 4; }
timeout 60 docker rm -f "$NAME" >/dev/null 2>&1
trap 'timeout 60 docker logs "$NAME" > "$OUT/server.log" 2>&1; timeout 60 docker rm -f "$NAME" >/dev/null 2>&1; rm -rf "$CACHE"' EXIT
R=$(getent group render | cut -d: -f3)
# production's args, read from `docker inspect noevia-inference-llama-1` on 2026-11-17 (unchanged)
ARGS="--models-preset /config/models.ini --models-max 1 --metrics --kv-offload --cache-type-k f16 --cache-type-v f16 --n-gpu-layers auto --fit on --fit-target 1024 --threads 8 --threads-batch 16 --host 0.0.0.0 --port 8080"
echo "$(date -u +%FT%TZ) img=$IMG imgid=$(docker image inspect -f '{{.Id}}' "$IMG") args=[$ARGS] ini_sha256=$(sha256sum "$LAD/prodcheck/models.ini" | cut -c1-64)" >> "$OUT/server-config.txt"
# production mounts: /models (ro), /config (ro), /cache with LLAMA_CACHE=/cache. Here /config is the copy and /cache a scratch dir.
# shellcheck disable=SC2086
docker run -d --name "$NAME" --device /dev/dri/renderD129 --group-add "$R" -p 127.0.0.1:$PORT:8080 \
  -e LLAMA_CACHE=/cache -e XDG_CACHE_HOME=/tmp/cache \
  -v /srv/noevia-models/models:/models:ro -v "$LAD/prodcheck":/config:ro -v "$CACHE":/cache \
  --entrypoint /app/llama-server "$IMG" $ARGS >/dev/null || { log "docker run failed"; exit 5; }
ok=0
for i in $(seq 1 100); do
  curl -s -m2 "localhost:$PORT/health" | grep -q '"ok"' && { ok=1; break; }
  docker ps -q --filter "name=^${NAME}\$" | grep -q . || { log "server exited"; docker logs "$NAME" 2>&1 | tail -30; break; }
  sleep 3
done
if [ $ok != 1 ]; then
  log "router did not become healthy"
  { echo "# prodcheck: $CAND"; echo; echo "Image: \`$IMG\`"; echo; echo "FAIL: the router did not start. Last log lines:"; echo; echo '```'; docker logs "$NAME" 2>&1 | tail -30; echo '```'; } > "$OUT/summary.md"
  exit 6
fi
log "router healthy"
python3 "$LAD/$CHECK.py" --base "http://127.0.0.1:$PORT" --out "$OUT" --cand "$CAND" --img "$IMG" --args "$ARGS"; rc=$?
docker logs "$NAME" 2>&1 | grep -iE "build:|version|ggml_(sycl|vulkan)|Vulkan0|SYCL|n_ctx|type_k|type_v|offload|flash|n_ubatch|n_batch|mmproj|fit|spawn|args|error|warn" | head -200 > "$OUT/server-key-lines.txt"
log "finished rc=$rc"
exit $rc
