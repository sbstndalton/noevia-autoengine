#!/bin/bash
# engine/bench/xtier-debug.sh VARIANT PASS: correctness probe (off/empty/one/layer/full) instead of one arm of the expert-tiers ABAB (research/EXPERT-TIERS.md) on Qwen3.6-35B-A3B
# Q8_0 (37.8 GB, spills to RAM), both B50s through the ladder's two-card guard (agents/newmodels2/ladder/gpu2.sh: GPU0
# research share GPU2_GPU0_BUDGET_MIB, production checked and never touched). Called from evalq jobs (lock=yes).
#   ARM  a = plain --fit layer split (the ladder conf, current)        o = --cpu-moe, flag off (correctness reference)
#        b = --cpu-moe + hotx static pin on GPU1 (ranking = the heat dump of arm d pass 1)
#        c = --cpu-moe + expert tiers, main = GPU0                     d = --cpu-moe + expert tiers, main = GPU1
#        e = --cpu-moe + expert tiers, main = auto (from AE_PCIE_GBS)
# The model file's page cache is dropped before every arm (posix_fadvise DONTNEED). Each arm: the server's own
# "Say hi" warm-up plus one 1K-token warm-up request with 256 decode tokens (the tiers fill), then
# stream-timing.py --full-answers at 1K/4K/14K x 3 runs (temperature 0; texts kept for the same-output check).
# Results: engine/bench/xtier-results/ARM-PASS/{results.json,summary.md,server.log,server-config.txt}.
set -uo pipefail
ARM=$1; PASS=$2
LAD=$HOME/noevia-work/agents/newmodels2/ladder
XT=$(cd "$(dirname "$0")/../.." && pwd)
RES=$XT/engine/bench/xtier-results; OUT=$RES/$ARM-$PASS; mkdir -p "$OUT"
log(){ echo "$(date -u +%FT%TZ) [xtier $ARM-$PASS] $*"; }
IMG=autoengine-llama:5f60181-xtier-a
GGUF=candidates/hf-downloads/ladder-qwen36-mtp/Qwen3.6-35B-A3B-Q8_0.gguf
MODEL=ladder-qwen36-35b-q8-2gpu-xt$ARM
DEV=both; SPLIT=layer; CTX=32768; REASONING=off
EXTRA="-b 2048 --fit on --threads 8 --threads-batch 16 -ctk f16 -ctv f16"
TIERS="-e AE_EXPERT_TIERS=1 -e AE_EXPERT_GPU_TOTAL_MIB=3900,0 -e AE_PCIE_GBS=26.6,6.9 -e AE_EXPERT_REPORT_TOKENS=2048"
DENV="-v $RES:/xt"
case $ARM in
  off) EXTRA="$EXTRA --cpu-moe";;
  empty) EXTRA="$EXTRA --cpu-moe"; DENV="$DENV $TIERS -e AE_EXPERT_MAIN_GPU=1 -e AE_EXPERT_FILL_MAX=0 -e AE_EXPERT_SWAP_MAX=0";;
  one) EXTRA="$EXTRA --cpu-moe"; DENV="$DENV -e AE_EXPERT_TIERS=1 -e AE_EXPERT_GPU_TOTAL_MIB=1,0 -e AE_EXPERT_MAIN_GPU=1";;
  layer) EXTRA="$EXTRA --cpu-moe"; DENV="$DENV $TIERS -e AE_EXPERT_LAYOUT=layer";;
  full) EXTRA="$EXTRA --cpu-moe"; DENV="$DENV $TIERS -e AE_EXPERT_MAIN_GPU=1";;
  zempty) EXTRA="$EXTRA --cpu-moe"; DENV="$DENV $TIERS -e AE_EXPERT_MAIN_GPU=1 -e AE_EXPERT_ZERO_SLOT=1 -e AE_EXPERT_FILL_MAX=0 -e AE_EXPERT_SWAP_MAX=0";;
  zfull) EXTRA="$EXTRA --cpu-moe"; DENV="$DENV $TIERS -e AE_EXPERT_MAIN_GPU=1 -e AE_EXPERT_ZERO_SLOT=1";;
  *) log "unknown variant"; exit 2;;
esac
# owner rule for this campaign: no starts 09:05-09:25Z
now=$((10#$(date -u +%H%M))); if [ $now -ge 905 ] && [ $now -lt 925 ]; then
  w=$(( $(date -u -d 'today 09:25' +%s) - $(date -u +%s) )); log "09:05-09:25Z: waiting ${w}s"; sleep "$w"; fi
if docker ps --format '{{.Names}}' | grep -qx noevia-inference-llama-sycl-1; then log "GPU1_BUSY_STOP"; exit 90; fi
if docker ps -q --filter name=^eval-srv- | grep -q .; then log "another eval-srv container is running"; exit 3; fi
# cold page cache for the model file
python3 -c 'import os,sys; fd=os.open(sys.argv[1], os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)' \
  "/srv/noevia-models/$GGUF" && log "page cache dropped for the model file"
GPU2_TAG="xtier $ARM-$PASS"; . "$LAD/gpu2.sh"
gpu2_args; g2rc=$?; [ $g2rc = 0 ] || exit $g2rc
NAME=eval-srv-$MODEL; PORT=18095
G2STOP=$OUT/gpu2stop; rm -f "$G2STOP" "$G2STOP.done"
export GPU2_OK=1 GPU2_PROD0 GPU2_MOCK
gpu2_watch "$NAME" "$G2STOP" $$ & G2PID=$!
timeout 60 docker rm -f "$NAME" >/dev/null 2>&1
trap 'timeout 60 docker logs "$NAME" > "$OUT/server.log" 2>&1; timeout 60 docker rm -f "$NAME" >/dev/null 2>&1; touch "$G2STOP.done"; kill $G2PID 2>/dev/null' EXIT
R=$(getent group render | cut -d: -f3)
echo "$(date -u +%FT%TZ) arm=$ARM pass=$PASS img=$IMG gguf=$GGUF denv=[$DENV] extra=[$EXTRA] two-gpu=[$DEVA $X2]" >> "$OUT/server-config.txt"
# shellcheck disable=SC2086
docker run -d --name "$NAME" $DENV $DEVA --group-add "$R" -p 127.0.0.1:$PORT:8080 \
  -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server "$IMG" \
  -m "/m/$GGUF" --alias "$MODEL" --n-gpu-layers auto -fa on -ub 1024 -np 1 -c "$CTX" --jinja --reasoning "$REASONING" \
  --metrics --no-webui --host 0.0.0.0 --port 8080 $EXTRA $X2 >/dev/null || { log "docker run failed"; exit 5; }
ok=0
for i in $(seq 1 200); do
  curl -s -m2 "localhost:$PORT/health" | grep -q '"ok"' && { ok=1; break; }
  docker ps -q --filter "name=^${NAME}\$" | grep -q . || { log "server exited"; docker logs "$NAME" 2>&1 | tail -25; break; }
  sleep 3
done
[ $ok = 1 ] || { log "server did not become healthy"; exit 6; }
log "server healthy"
for q in "What is the capital of France? Answer in one sentence." "Say hi." "What is the capital of France? Answer in one sentence." "Count from 1 to 10."; do
  curl -s -m 300 "localhost:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
    -d "{\"model\":\"$MODEL\",\"temperature\":0,\"max_tokens\":40,\"cache_prompt\":false,\"messages\":[{\"role\":\"user\",\"content\":\"$q\"}]}" \
    | python3 -c 'import json,sys; d=json.load(sys.stdin); print("ANSWER:", repr(d["choices"][0]["message"]["content"][:200]))'
done
docker logs "$NAME" 2>&1 | grep -E "llama_expert_tiers|error" | tail -8
rc=0
touch "$G2STOP.done"; kill "$G2PID" 2>/dev/null; wait "$G2PID" 2>/dev/null
if [ -s "$G2STOP" ]; then log "GPU2_GUARD_STOP: $(cat "$G2STOP") (the run is void)"; rc=96; fi
log "done rc=$rc"
exit $rc
