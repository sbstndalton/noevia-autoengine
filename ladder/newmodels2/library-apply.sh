#!/bin/bash
# Owner order 2026-11-30: mount model library into llama-1 and clear PAUSE once healthy. Rolls back on failure.
set -u
TS=$(date -u +%Y%m%dT%H%M%SZ)
LOG=$HOME/noevia-work/agents/newmodels2/library-apply-$TS.log
exec >>"$LOG" 2>&1
echo "start $(date -u +%FT%TZ)"
while ps -p 4006905 >/dev/null 2>&1; do sleep 15; done
echo "pb29 runner finished $(date -u +%FT%TZ)"
C=/srv/noevia-models/config/llamacpp; I=/srv/noevia-inference; Q=$HOME/noevia-work/evals/queue
BK=$C/models.ini.before-library-apply-$TS
cp -p $C/models.ini $BK && cp -p $C/models.ini.library-prep $C/models.ini || { echo "preset swap failed"; exit 1; }
cd $I
up() { docker compose -p noevia-inference -f compose.yaml -f compose.models.yaml -f compose.extra.json $1 up -d --no-deps llama; }
up "-f compose.library.yaml"
st=starting
for i in $(seq 1 30); do st=$(docker inspect -f "{{.State.Health.Status}}" noevia-inference-llama-1 2>/dev/null); [ "$st" = healthy ] && break; sleep 10; done
echo "health=$st"
if [ "$st" = healthy ] && docker exec noevia-inference-llama-1 sh -c "ls /library >/dev/null 2>&1"; then
  n=$(docker exec noevia-inference-llama-1 sh -c "curl -s -m 10 localhost:8080/models" | python3 -c "import sys,json;print(len(json.load(sys.stdin)[\"data\"]))" 2>/dev/null)
  echo "models listed=$n"
  if [ -f $Q/PAUSE ]; then mv $Q/PAUSE $Q/PAUSE.cleared-$(date -u +%H%M); echo "PAUSE cleared"; fi
  echo DONE_OK
else
  echo "ROLLBACK: health not reached, restoring preset and compose without library"
  cp -p $BK $C/models.ini
  up ""
  echo DONE_ROLLED_BACK
fi
echo "end $(date -u +%FT%TZ)"
