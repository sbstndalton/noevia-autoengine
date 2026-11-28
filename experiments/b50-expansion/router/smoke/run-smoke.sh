#!/usr/bin/env bash
# Queued GPU smoke for noevia-router (run ONLY via evalq, which holds ~/noevia-work/b50.lock):
#   evalq add router-smoke --timeout 1800 --est 25 --idle 900 --containers nrouter-llama,nrouter-strata -- \
#     'timeout -k 30 1500 bash ~/noevia-work/router/smoke/run-smoke.sh'
# Starts the router on 127.0.0.1:18090, runs smoke.py (dense -> Strata -> dense), and ALWAYS stops the router and
# removes nrouter-* containers before it exits.
set -uo pipefail
D=~/noevia-work/router; TS=$(date -u +%Y%m%dT%H%MZ); OUT=$D/smoke/results-$TS; mkdir -p "$OUT"
MODELS=${MODELS:-"qwen3.5-9b qwen3.8-flash-next-iq2xs qwen3.5-9b"}
log(){ echo "$(date -u +%FT%TZ) [router-smoke] $*" | tee -a "$OUT/smoke.log"; }
case $(date -u +%H%M) in 07[3-5]?|08[0-2]?) log "backup window near/active, refusing"; exit 9;; esac
RPID=""
cleanup(){
  if [ -n "$RPID" ] && kill -0 "$RPID" 2>/dev/null; then
    log "stopping router pid $RPID"; kill -TERM "$RPID"
    for i in $(seq 1 90); do kill -0 "$RPID" 2>/dev/null || break; sleep 1; done
    kill -0 "$RPID" 2>/dev/null && { log "router still up after 90 s, SIGKILL"; kill -KILL "$RPID"; }
  fi
  for c in nrouter-llama nrouter-strata; do docker rm -f "$c" >/dev/null 2>&1; done
  left=$(docker ps -aq --filter name=^nrouter-); [ -n "$left" ] && log "ERROR containers left: $left" || log "no nrouter-* containers left"
  ss -ltn | grep -qE "127.0.0.1:(18090|18190|18191) " && log "ERROR a router/backend port is still open" || log "ports 18090/18190/18191 closed"
}
trap cleanup EXIT
{ echo "PRECHECK $(uptime)"; free -g | sed 's/^/PRECHECK /'; docker ps --format '{{.Names}}' | sed 's/^/PRECHECK container /'
  echo "PRECHECK production llama children: $(pgrep -P "$(pgrep -f '[m]odels-preset /config/models.ini' | head -1)" 2>/dev/null | wc -l)"; } >> "$OUT/smoke.log"
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ "$avail" -lt 36 ] && { log "MemAvailable ${avail}G < 36G, refusing"; exit 4; }
docker ps -q --filter name=^eval-srv- | grep -q . && { log "an eval-srv container is running, refusing"; exit 3; }
log "start router; models: $MODELS"
python3 -u $D/router.py --config $D/router.toml --logdir "$OUT" > "$OUT/router.err" 2>&1 & RPID=$!
for i in $(seq 1 40); do curl -s -m2 127.0.0.1:18090/health | grep -q ok && break; sleep 0.5; done
curl -s -m5 127.0.0.1:18090/v1/models > "$OUT/models.json"
python3 -u $D/smoke/smoke.py 18090 "$OUT/smoke.json" $MODELS 2>&1 | tee -a "$OUT/smoke.log"; rc=${PIPESTATUS[0]}
curl -s -m600 -X POST 127.0.0.1:18090/router/unload -H 'Content-Type: application/json' -d '{}' >> "$OUT/smoke.log"; echo >> "$OUT/smoke.log"
log "smoke rc=$rc"; exit $rc
