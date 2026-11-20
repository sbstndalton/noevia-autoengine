#!/bin/bash
# ladder/xe-run.sh CONF        (CONF = ladder/xe-confs/CONF.conf)       XeStrata / XeMaya gate, see XESTRATA-GATE.md
# One timed run of one engine configuration, called from an evalq job (evalq holds the b50 lock).
#   KIND=xemaya  XeMaya's server (image ladder-xemaya) with the engine config tmp/xe/home/configs/$CFG
#   KIND=llama   our llama.cpp SYCL image with the same prompts (the reference for the answer comparison)
# The container has NO network (--network none); the timing client runs inside it (docker exec), so no host
# port is opened and the engine cannot call out. DEVS=1 is GPU1 only; DEVS=01 is both cards (stage 2), which
# then also watches production once a minute and stops THIS container if production fails or slows badly.
# It never touches a noevia-* container, a compose file, models.ini or queue/PAUSE.
set -uo pipefail
CONF=${1:?usage: xe-run.sh CONF}
LAD=$(cd "$(dirname "$0")" && pwd)
log(){ echo "$(date -u +%FT%TZ) [xe-run $CONF] $*"; }
[ "${EVALQ_LOCK_HELD:-0}" = 1 ] || { log "not started by evalq with the b50 lock. Refusing."; exit 93; }
F=$LAD/xe-confs/$CONF.conf; [ -f "$F" ] || { log "no $F"; exit 2; }
KIND=xemaya IMG= DEVS=1 MEM_G=30 CFG= GGUF= CTX=32768 LLAMA_ARGS= ENVX= SIZES=1024,4096,14336 RUNS=3 MAXTOK=2048 WAIT=1500
PROD_URL=http://10.69.0.133:18000 PROD_MODEL= PROD_SLOW_S=30 MIN_FREE_G=12 NOTE= GPU0_MAX_MIB=9000 GPU0_PCI=0000:04:00.0
. "$F"
[ -n "$IMG" ] && docker image inspect "$IMG" >/dev/null 2>&1 || { log "image missing: $IMG"; exit 2; }
NAME=eval-ladder-xe-$KIND
OUT=$LAD/results/xestrata/$CONF
if [ -e "$OUT/results.json" ] || [ -e "$OUT/server.log" ]; then mkdir -p "$OUT.previous"; mv "$OUT" "$OUT.previous/$(date -u +%Y%m%dT%H%M%SZ)"; fi
mkdir -p "$OUT"; STATE=$LAD/state; mkdir -p "$STATE"
fin(){ echo "$1" > "$STATE/xe-$CONF.rc"; log "finished rc=$1 ${2:-}"; exit "$1"; }
memavail_g(){ awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }

# ---- guards
if docker ps --format '{{.Names}}' | grep -qx noevia-inference-llama-sycl-1; then log "GPU1_BUSY_STOP: noevia-inference-llama-sycl-1 is running"; fin 90; fi
if docker ps --format '{{.Names}}' | grep -q '^eval-'; then log "another eval- container is running: $(docker ps --format '{{.Names}}' | grep '^eval-' | tr '\n' ' ')"; fin 3; fi
A=$(memavail_g); [ $(( A - MEM_G )) -ge "$MIN_FREE_G" ] || { log "MemAvailable ${A}G minus this run's cap ${MEM_G}G is under ${MIN_FREE_G}G. Refusing."; fin 94; }
case $DEVS in 1) DEVARGS="--device /dev/dri/renderD129";; 01) DEVARGS="--device /dev/dri/renderD128 --device /dev/dri/renderD129";;
  *) log "DEVS=$DEVS not allowed (1 or 01; GPU0 alone is production's)"; fin 92;; esac
prod_health(){ curl -s -m 5 "$PROD_URL/health" | grep -q '"ok"'; }
prod_tiny(){ # prints seconds, returns 1 on failure
  local t0 t1 r; t0=$(date +%s.%N)
  r=$(curl -s -m 120 "$PROD_URL/v1/chat/completions" -H 'Content-Type: application/json' \
      -d '{"model":"'"$PROD_MODEL"'","temperature":0,"max_tokens":8,"messages":[{"role":"user","content":"Reply with the word ok."}]}') || return 1
  t1=$(date +%s.%N); echo "$r" | grep -q '"choices"' || return 1
  awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f\n", b-a}'; }
BASE_S=
if [ "$DEVS" = 01 ]; then
  [ -n "$PROD_MODEL" ] || { log "DEVS=01 needs PROD_MODEL (the production model used for the health request)"; fin 2; }
  docker ps --format '{{.Names}} {{.Status}}' | grep -q '^noevia-inference-llama-1 .*healthy' || { log "production container is not healthy. Refusing."; fin 95; }
  prod_health || { log "production /health failed before the start. Refusing."; fin 95; }
  prod_tiny >/dev/null || { log "production tiny request failed before the start. Refusing."; fin 95; }   # this also loads its model
  BASE_S=$(prod_tiny) || { log "production tiny request failed before the start. Refusing."; fin 95; }
  log "production healthy before the start; tiny request ${BASE_S}s (model loaded: $PROD_MODEL)"
fi

# ---- start
R=$(getent group render | cut -d: -f3)
ENVARGS=; for kv in $ENVX; do ENVARGS="$ENVARGS -e $kv"; done
IMGID=$(docker image inspect -f '{{.Id}}' "$IMG")
echo "$(date -u +%FT%TZ) kind=$KIND img=$IMG imgid=$IMGID devs=$DEVS mem=${MEM_G}g cfg=$CFG gguf=$GGUF ctx=$CTX envx=[$ENVX] llama_args=[$LLAMA_ARGS] sizes=$SIZES runs=$RUNS note=[$NOTE]" >> "$OUT/server-config.txt"
timeout 60 docker rm -f "$NAME" >/dev/null 2>&1
T0=$(date +%s)
if [ "$KIND" = xemaya ]; then
  [ -f "$LAD/tmp/xe/home/configs/$CFG" ] || { log "no engine config $CFG"; fin 2; }
  cp "$LAD/tmp/xe/home/configs/$CFG" "$OUT/engine-config.json"
  PY=/opt/xemaya/.venv/bin/python; BASE=http://127.0.0.1:8095
  # shellcheck disable=SC2086
  docker run -d --name "$NAME" --network none $DEVARGS --group-add "$R" --memory "${MEM_G}g" --memory-swap "${MEM_G}g" \
    --ulimit memlock=-1:-1 -u "$(id -u):$(id -g)" -e HOME=/xhome -e XEMAYA_HOME=/xhome -e ZES_ENABLE_SYSMAN=1 \
    -e SYCL_CACHE_PERSISTENT=1 -e XESTRATA_UPDATE_CHECK=0 -e STRATA_UPDATE_CHECK=0 -e PYTHONUNBUFFERED=1 \
    -e LD_LIBRARY_PATH=/opt/xemaya/engine/lib:/opt/xemaya/.venv/lib $ENVARGS \
    -v /srv/noevia-models:/m:ro -v "$LAD/tmp/xe/home:/xhome" -v "$LAD:/lad:ro" -v "$OUT:/out" \
    --entrypoint $PY "$IMG" /opt/xemaya/serve/server.py --engine strata --config "/xhome/configs/$CFG" \
    --host 127.0.0.1 --port 8095 --no-api-key >/dev/null || { log "docker run failed"; fin 5; }
else
  [ -f "/srv/noevia-models/$GGUF" ] || { log "model file missing: $GGUF"; fin 2; }
  PY=python3; BASE=http://127.0.0.1:8080
  # shellcheck disable=SC2086
  docker run -d --name "$NAME" --network none $DEVARGS --group-add "$R" --memory "${MEM_G}g" --memory-swap "${MEM_G}g" $ENVARGS \
    -u "$(id -u):$(id -g)" -e HOME=/tmp -v /srv/noevia-models:/m:ro -v "$LAD:/lad:ro" -v "$OUT:/out" --entrypoint /app/llama-server "$IMG" \
    -m "/m/$GGUF" --alias "$CONF" -fa on -ub 1024 -np 1 -c "$CTX" --jinja --reasoning off --metrics --no-webui \
    --host 127.0.0.1 --port 8080 $LLAMA_ARGS >/dev/null || { log "docker run failed"; fin 5; }
fi
STOPWHY=$OUT/.stop-reason; rm -f "$STOPWHY"
stop_mine(){ echo "$1" > "$STOPWHY"; log "STOP: $1"; timeout 60 docker logs "$NAME" > "$OUT/server.log" 2>&1; timeout 60 docker rm -f "$NAME" >/dev/null 2>&1; }
gpumem(){ # per card (pci address): MiB this container holds, from the xe driver's fdinfo
  timeout 30 docker exec "$NAME" sh -c 'for f in /proc/[0-9]*/fdinfo/*; do cat "$f" 2>/dev/null; echo ---; done' 2>/dev/null | python3 -c '
import sys
seen = {}
for blk in sys.stdin.read().split("---"):
    kv = dict(l.split(":", 1) for l in blk.splitlines() if l.startswith("drm-") and ":" in l)
    if kv.get("drm-driver", "").strip() != "xe" or "drm-client-id" not in kv: continue
    num = lambda k: int((kv.get(k) or "0").split()[0])
    seen[(kv.get("drm-pdev", "?").strip(), kv["drm-client-id"].strip())] = (num("drm-total-vram0"), num("drm-resident-vram0"), num("drm-total-system"))
tot = {}
for (pdev, _), v in seen.items():
    t = tot.setdefault(pdev, [0, 0, 0])
    for i in range(3): t[i] += v[i]
print(" ".join(f"{p}:vram_total={t[0]//1024}MiB,vram_resident={t[1]//1024}MiB,system={t[2]//1024}MiB" for p, t in sorted(tot.items())) or "none")'; }
# RAM watchdog + heartbeat (evalq's idle watchdog reads the job log), GPU memory samples
( n=0; low=0
  while docker ps -q --filter "name=^${NAME}\$" | grep -q .; do
    a=$(memavail_g); if [ "$a" -lt "$MIN_FREE_G" ]; then low=$((low+1)); else low=0; fi
    [ $low -ge 2 ] && { stop_mine "free RAM ${a}G under ${MIN_FREE_G}G"; break; }
    # both cards: this container may hold at most GPU0_MAX_MIB on GPU0 (production's card), checked every 15 s
    if [ "$DEVS" = 01 ] && [ $((n % 3)) = 2 ]; then
      g0=$(gpumem | tr ' ' '\n' | sed -n "s/^${GPU0_PCI}:vram_total=\([0-9]*\)MiB.*/\1/p")
      [ -n "$g0" ] && [ "$g0" -gt "$GPU0_MAX_MIB" ] && { stop_mine "this run holds ${g0} MiB on GPU0, over the cap ${GPU0_MAX_MIB} MiB"; break; }
    fi
    n=$((n+1)); if [ $((n % 12)) = 0 ]; then
      line="$(date -u +%FT%TZ) memavail=${a}G container_rss=$(docker stats --no-stream --format '{{.MemUsage}}' "$NAME" 2>/dev/null | tr -d ' ') gpu=[$(gpumem)]"
      echo "$line" >> "$OUT/mem-samples.log"; echo "[heartbeat] $line"; fi
    sleep 5
  done ) &
WD=$!
PW=
if [ "$DEVS" = 01 ]; then
  ( bad=0
    while docker ps -q --filter "name=^${NAME}\$" | grep -q .; do
      sleep 55
      docker ps -q --filter "name=^${NAME}\$" | grep -q . || break
      h=ok; prod_health || h=FAIL
      s=$(prod_tiny) || s=FAIL
      slow=0; [ "$s" != FAIL ] && awk -v s="$s" -v b="$BASE_S" -v m="$PROD_SLOW_S" 'BEGIN{lim=(5*b>m)?5*b:m; exit !(s>lim)}' && slow=1
      echo "$(date -u +%FT%TZ) health=$h tiny_s=$s base_s=$BASE_S slow=$slow" >> "$OUT/prod-watch.log"
      if [ "$h" = FAIL ] || [ "$s" = FAIL ] || [ $slow = 1 ]; then bad=$((bad+1)); else bad=0; fi
      # a failed health check stops at once; a slow or failed tiny request stops on the second in a row
      if [ "$h" = FAIL ] || [ $bad -ge 2 ]; then stop_mine "production check failed (health=$h tiny_s=$s base_s=$BASE_S)"; break; fi
    done ) &
  PW=$!
fi
trap 'timeout 60 docker logs "$NAME" > "$OUT/server.log" 2>&1; timeout 60 docker rm -f "$NAME" >/dev/null 2>&1; kill $WD $PW 2>/dev/null' EXIT

# ---- measure
log "container started; waiting for the model (up to ${WAIT}s)"
timeout $(( WAIT + 14400 )) docker exec "$NAME" $PY /lad/xe-timing.py --base "$BASE" --model "$CONF" --out /out \
  --corpus /lad/timing-corpus.txt --sizes "$SIZES" --runs "$RUNS" --max-tokens "$MAXTOK" --wait "$WAIT" --sanity \
  --note "kind=$KIND img=$IMG devs=$DEVS cfg=$CFG gguf=$GGUF ctx=$CTX envx=[$ENVX] llama_args=[$LLAMA_ARGS] $NOTE"
rc=$?
echo "load_to_end_s=$(( $(date +%s) - T0 ))" >> "$OUT/server-config.txt"
g=$(gpumem); echo "$(date -u +%FT%TZ) end memavail=$(memavail_g)G gpu=[$g]" >> "$OUT/mem-samples.log"; log "GPU memory at the end: $g"
if [ "$DEVS" = 01 ]; then
  h=ok; prod_health || h=FAIL; s=$(prod_tiny) || s=FAIL
  echo "$(date -u +%FT%TZ) END health=$h tiny_s=$s base_s=$BASE_S" >> "$OUT/prod-watch.log"; log "production at the end: health=$h tiny request ${s}s (before: ${BASE_S}s)"
fi
[ -f "$STOPWHY" ] && { log "stopped early: $(cat "$STOPWHY")"; rc=96; }
timeout 60 docker logs "$NAME" > "$OUT/server.log" 2>&1
fin $rc
