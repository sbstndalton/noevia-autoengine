#!/bin/bash
# ladder/vkprod-timing.sh CONF     (CONF = ladder-vkprod-*; GPU1 only)
# Vulkan prompt-processing test (VULKAN-FA-TEST.md). Same server start and the same stream-timing.py run as the
# `timing` step of run-step.sh, with two differences:
#   1. no smoke gate: these confs differ only in engine image and batch flags, so the full smoke set is not run.
#      Instead three fixed temperature-0 prompts are sent and their answers saved (sanity.json), and the timing
#      run keeps every full answer (--full-answers) so the builds can be compared text for text.
#   2. it never touches queue/PAUSE.
# Called from evalq jobs (evalq holds the b50 lock). Port 18095 is the eval server port, used only under that lock.
set -uo pipefail
MODEL=$1
LAD=$(cd "$(dirname "$0")" && pwd); EV=$HOME/noevia-work/evals; cd "$EV"
STATE=$LAD/state; mkdir -p "$STATE"
log(){ echo "$(date -u +%FT%TZ) [vkprod $MODEL] $*"; }
case $MODEL in ladder-vkprod-*) ;; *) log "conf name must start with ladder-vkprod-"; exit 2;; esac
[ "${EVALQ_LOCK_HELD:-0}" = 1 ] || { log "not started by evalq with the b50 lock. Refusing."; exit 93; }
CONF=models/$MODEL.conf; [ -f "$CONF" ] || { log "no $CONF"; exit 2; }
GGUF= DEV= SPLIT=none DENV= CTX=32768 EXTRA= REASONING=off IMG=
. "$CONF"
[ "$DEV" = 1 ] || { log "conf DEV=$DEV; GPU1 only (DEV=1). Refusing."; exit 92; }
[ -n "$IMG" ] || { log "conf sets no IMG. Refusing."; exit 2; }
[ -f "/srv/noevia-models/$GGUF" ] || { log "model file missing: $GGUF"; exit 2; }
if docker ps --format '{{.Names}}' | grep -qx noevia-inference-llama-sycl-1; then log "GPU1_BUSY_STOP: noevia-inference-llama-sycl-1 is running"; exit 90; fi
OUT=$LAD/results/timing/$MODEL; mkdir -p "$OUT"; NAME=eval-srv-$MODEL; PORT=18095; NGL="-ngl 99"
if docker ps -q --filter name=^eval-srv- | grep -q .; then log "another eval-srv container is running"; exit 3; fi
timeout 60 docker rm -f "$NAME" >/dev/null 2>&1
trap 'timeout 60 docker logs "$NAME" > "$OUT/server.log" 2>&1; timeout 60 docker rm -f "$NAME" >/dev/null 2>&1' EXIT
R=$(getent group render | cut -d: -f3)
echo "$(date -u +%FT%TZ) img=$IMG imgid=$(docker image inspect -f '{{.Id}}' "$IMG") gguf=$GGUF dev=$DEV ctx=$CTX denv=[$DENV] reasoning=$REASONING ngl=[$NGL] extra=[$EXTRA]" >> "$OUT/server-config.txt"
# same server flags as bin/run-model.sh and run-step.sh timing; a later flag wins, so EXTRA sets -ub and -b
# shellcheck disable=SC2086
docker run -d --name "$NAME" $DENV --device /dev/dri/renderD129 --group-add "$R" -p 127.0.0.1:$PORT:8080 \
  -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server "$IMG" \
  -m "/m/$GGUF" --alias "$MODEL" $NGL -fa on -ub 1024 -np 1 -c "$CTX" --jinja --reasoning "$REASONING" \
  --metrics --no-webui --host 0.0.0.0 --port 8080 $EXTRA >/dev/null || { log "docker run failed"; echo 5 > "$STATE/$MODEL.timing.rc"; exit 5; }
ok=0
for i in $(seq 1 200); do
  curl -s -m2 "localhost:$PORT/health" | grep -q '"ok"' && { ok=1; break; }
  docker ps -q --filter "name=^${NAME}\$" | grep -q . || { log "server exited"; docker logs "$NAME" 2>&1 | tail -15; break; }
  sleep 3
done
[ $ok = 1 ] || { log "server did not become healthy"; echo 6 > "$STATE/$MODEL.timing.rc"; exit 6; }
log "server healthy"
curl -s -m 20 "localhost:$PORT/props" > "$OUT/props.json"
docker logs "$NAME" 2>&1 | grep -iE "build|Vulkan|n_batch|n_ubatch|offloaded|flash|KV|n_ctx " | head -40 > "$OUT/server-load-lines.txt"
# warm-up (as run-step.sh), then the sanity prompts
curl -s -m 300 "localhost:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"'"$MODEL"'","temperature":0,"max_tokens":16,"cache_prompt":false,"messages":[{"role":"user","content":"Say hi."}]}' >/dev/null
python3 - "$MODEL" "$PORT" "$OUT/sanity.json" <<'PY'
import json, sys, urllib.request
model, port, out = sys.argv[1:4]
prompts = ["What is 17*23? Answer with just the number.",
           "Explain in two sentences why the sky is blue.",
           "Write a Python function is_prime(n) that returns True for prime numbers. Code only."]
res = []
for p in prompts:
    body = {"model": model, "temperature": 0, "seed": 42, "max_tokens": 300, "cache_prompt": False, "messages": [{"role": "user", "content": p}]}
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        d = json.load(urllib.request.urlopen(req, timeout=300)); m = d["choices"][0]["message"]
        res.append({"prompt": p, "answer": m.get("content"), "reasoning_chars": len(m.get("reasoning_content") or ""), "finish": d["choices"][0].get("finish_reason"), "timings": d.get("timings")})
    except Exception as e:
        res.append({"prompt": p, "error": repr(e)[:300]})
    print("sanity:", json.dumps(res[-1])[:400], flush=True)
json.dump(res, open(out, "w"), indent=1)
PY
python3 "$LAD/stream-timing.py" --model "$MODEL" --out "$OUT" --full-answers --note "img=$IMG gguf=$GGUF ctx=$CTX reasoning=$REASONING extra=[$EXTRA]"; rc=$?
echo "$rc" > "$STATE/$MODEL.timing.rc"
log "step finished rc=$rc"
exit $rc
