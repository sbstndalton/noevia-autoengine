#!/bin/bash
# ladder/xe-probe.sh     XeStrata / XeMaya gate: what the engine sees. Called from an evalq job (b50 lock held).
#  1. the shipped kernel parity tests on the OpenCL CPU device (no GPU);
#  2. GPU1 only: doctor and the engine's device self-test (seconds, a few MiB);
#  3. both cards: the device list and the engine's bandwidth bench (RAM, PCIe link of each card, SSD). This opens
#     GPU0 for a small copy test while production runs there, so production is checked before and after.
# No network in the containers. Nothing is loaded. It never touches a noevia-* container.
set -uo pipefail
LAD=$(cd "$(dirname "$0")" && pwd); IMG=ladder-xemaya:0.1.0-beta.1; NAME=eval-ladder-xe-probe
OUT=$LAD/results/xestrata/probe; mkdir -p "$OUT"; L=$OUT/probe-$(date -u +%Y%m%dT%H%M%SZ).log
log(){ echo "$(date -u +%FT%TZ) [xe-probe] $*" | tee -a "$L"; }
[ "${EVALQ_LOCK_HELD:-0}" = 1 ] || { log "not started by evalq with the b50 lock. Refusing."; exit 93; }
if docker ps --format '{{.Names}}' | grep -q '^eval-'; then log "another eval- container is running"; exit 3; fi
PROD_URL=http://10.69.0.133:18000; PROD_MODEL=${PROD_MODEL:-gemma-4-E4B-it-qat-UD-Q4_K_XL}
prod(){ local h=ok t0 t1 r s; curl -s -m 5 "$PROD_URL/health" | grep -q '"ok"' || h=FAIL; t0=$(date +%s.%N)
  r=$(curl -s -m 120 "$PROD_URL/v1/chat/completions" -H 'Content-Type: application/json' -d '{"model":"'"$PROD_MODEL"'","temperature":0,"max_tokens":8,"messages":[{"role":"user","content":"Reply with the word ok."}]}')
  t1=$(date +%s.%N); s=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f", b-a}'); echo "$r" | grep -q '"choices"' || s="FAIL($s)"
  log "production $1: health=$h tiny_request_s=$s"; [ "$h" = ok ] && [ "${s#FAIL}" = "$s" ]; }
R=$(getent group render | cut -d: -f3)
run(){ # devargs... -- command
  local dev=(); while [ "$1" != -- ]; do dev+=("$1"); shift; done; shift
  timeout 600 docker run --rm --name "$NAME" --network none "${dev[@]}" --group-add "$R" --memory 12g --memory-swap 12g --cpus 12 \
    -u "$(id -u):$(id -g)" -e HOME=/xhome -e XEMAYA_HOME=/xhome -e ZES_ENABLE_SYSMAN=1 -e XESTRATA_UPDATE_CHECK=0 \
    -v /srv/noevia-models:/m:ro -v "$LAD/tmp/xe/home:/xhome" "$IMG" -c "$1" 2>&1 | tee -a "$L"; }
log "1. CPU-device parity tests (no GPU)"
run -- 'cd /opt/xemaya && ./xemaya.sh selftest --cpu; echo "rc=$?"'
log "2. GPU1 only: doctor, selftest"
run --device /dev/dri/renderD129 -- 'cd /opt/xemaya && ./xemaya.sh doctor; echo "doctor rc=$?"; ./xemaya.sh selftest; echo "selftest rc=$?"'
prod "before the both-card probe (this request also loads its model)" || { log "production not healthy; skipping the both-card probe"; exit 95; }
prod "before, warm" || exit 95
log "3. both cards: device list, bandwidth bench"
run --device /dev/dri/renderD128 --device /dev/dri/renderD129 -- 'cd /opt/xemaya && export LD_LIBRARY_PATH=/opt/xemaya/engine/lib:/opt/xemaya/.venv/lib && engine/strata-device --list-devices; echo "list rc=$?"; engine/strata --hw-bench --native /m/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf; echo "hw-bench rc=$?"'
prod "after the both-card probe"; rc=$?
timeout 60 docker rm -f "$NAME" >/dev/null 2>&1
cp "$L" "$OUT/probe-latest.log"; log "done rc=$rc"; exit $rc
