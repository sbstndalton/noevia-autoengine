#!/bin/bash
# ladder/gpu2.sh: two-card mode (DEV=both) for the ladder. Sourced by run-step.sh, ctx-run.sh and mtp-tune.sh after
# the model conf. See TWO-GPU.md for the numbers behind the GPU0 reserve.
#
# DEV=1 (the GPU1-only ladder): gpu2_args sets DEVA="--device /dev/dri/renderD129" and X2="" and nothing else
# happens, so every docker command stays byte-identical to the GPU1-only scripts.
#
# DEV=both: binds renderD128 (GPU0, production's card) and renderD129 (GPU1). In the container SYCL0 = GPU0 and
# SYCL1 = GPU1 (checked with --list-devices). The conf must carry "--fit on" and must NOT set --fit-target, -ts,
# -sm or --device: this file owns them.
#   SPLIT=layer : -sm layer --fit on --fit-target T0,1024. llama.cpp's fit takes a per-device margin list
#                 (MiB0,MiB1), so T0 makes the fit leave production's reserve free on GPU0. Experts/layers that
#                 do not fit go to system RAM (--n-gpu-layers auto, run-step.sh).
#   SPLIT=tensor: llama.cpp's fit is not implemented for -sm tensor (it says so and changes nothing), so a
#                 margin cannot protect GPU0. Instead -ts gives GPU0 a share no larger than its budget, sized
#                 against the model file; the guard below still enforces the budget. Not used by any conf yet.
# The research budget on GPU0: GPU2_GPU0_BUDGET_MIB (default 4500) = 16303 MiB total - 11803 MiB reserve.
#
# Guard (gpu2_watch, started by run-step.sh, every GPU2_POLL_S seconds while the job runs):
#   - production container noevia-inference-llama-1: must stay running and healthy, with the same RestartCount
#     and StartedAt as at the start (a restart or "unhealthy" trips the guard). Read-only docker inspect only.
#   - production /health on 10.69.0.133:18000: two failures in a row trip the guard.
#   - this run's own GPU0 memory (xe fdinfo of OUR container, drm-total-vram0 on 0000:04:00.0) must stay at or
#     under the budget, i.e. the room left for production (total minus our use) stays at or over the reserve.
#   - GPU0 free memory (whole card, all processes) must stay at or over GPU2_FREE_FLOOR_MIB (768); read every
#     GPU2_FREE_EVERY_S (300) seconds with a 2-second --list-devices probe container.
# A trip removes OUR container only (eval-srv-<conf>, exact name), writes the reason to state/<conf>.<step>.gpu2stop
# and run-step.sh then exits 96 with a GPU2_GUARD_STOP log line. Production is never stopped or touched.
GPU2_TOTAL_MIB=${GPU2_TOTAL_MIB:-16303}
GPU2_GPU0_BUDGET_MIB=${GPU2_GPU0_BUDGET_MIB:-4500}
GPU2_CUSHION_MIB=${GPU2_CUSHION_MIB:-512}
GPU2_FREE_FLOOR_MIB=${GPU2_FREE_FLOOR_MIB:-768}
GPU2_POLL_S=${GPU2_POLL_S:-10}
GPU2_FREE_EVERY_S=${GPU2_FREE_EVERY_S:-300}
GPU2_PROD=noevia-inference-llama-1
GPU2_PROD_URL=http://10.69.0.133:18000
GPU2_GPU0_PCI=0000:04:00.0
GPU2_MOCK=${GPU2_MOCK:-0}
# Owner 2026-11-21: "Nobody is using noevia. Just take its engine offline." While this flag file exists, production llama-1 is
# stopped on purpose: the guard skips every production check and the GPU0 research budget is raised to the whole card.
GPU2_PROD_OFFLINE_FLAG=${GPU2_PROD_OFFLINE_FLAG:-$HOME/noevia-work/agents/PROD-LLAMA-OFFLINE}
gpu2_prod_offline(){ [ -e "$GPU2_PROD_OFFLINE_FLAG" ]; }

gpu2_log(){ echo "$(date -u +%FT%TZ) [gpu2 ${GPU2_TAG:-}] $*"; }

# GPU0 free MiB as SYCL sees it (whole card), from a short --list-devices probe on renderD128. Prints a number or fails.
gpu0_free_mib(){
  if [ "$GPU2_MOCK" = 1 ]; then echo "${GPU2_MOCK_FREE0:-15840}"; return 0; fi
  local r out; r=$(getent group render | cut -d: -f3)
  out=$(timeout 60 docker run --rm --name "gpu2probe-$$-$RANDOM" -e ZES_ENABLE_SYSMAN=1 --device /dev/dri/renderD128 \
        --group-add "$r" --entrypoint /app/llama-server "${IMG:?}" --list-devices 2>&1) || return 1
  echo "$out" | sed -n 's/.*SYCL0: .*(\([0-9]*\) MiB, \([0-9]*\) MiB free).*/\2/p' | head -1 | grep -E '^[0-9]+$'
}
# MiB OUR container holds on GPU0 (sum of drm-total-vram0 over its xe clients on GPU0's PCI address)
gpu2_mine_gpu0_mib(){
  if [ "$GPU2_MOCK" = 1 ]; then echo "${GPU2_MOCK_MINE0:-3000}"; return 0; fi
  timeout 20 docker exec "$1" sh -c 'for f in /proc/[0-9]*/fdinfo/*; do cat "$f" 2>/dev/null; echo ---; done' 2>/dev/null | python3 -c '
import sys
seen = {}
for blk in sys.stdin.read().split("---"):
    kv = dict(l.split(":", 1) for l in blk.splitlines() if l.startswith("drm-") and ":" in l)
    if kv.get("drm-driver", "").strip() != "xe" or "drm-client-id" not in kv: continue
    if kv.get("drm-pdev", "").strip() != sys.argv[1]: continue
    seen[kv["drm-client-id"].strip()] = int((kv.get("drm-total-vram0") or "0").split()[0])
print(sum(seen.values()) // 1024)' "$GPU2_GPU0_PCI"
}
gpu2_prod_state(){ # "running health restarts startedat"
  if gpu2_prod_offline; then echo "offline"; return 0; fi
  if [ "$GPU2_MOCK" = 1 ]; then echo "${GPU2_MOCK_PROD:-true healthy 0 2026-11-15T05:57:55Z}"; return 0; fi
  timeout 30 docker inspect -f '{{.State.Running}} {{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}} {{.RestartCount}} {{.State.StartedAt}}' "$GPU2_PROD" 2>/dev/null
}
gpu2_prod_http(){ gpu2_prod_offline && return 0; [ "$GPU2_MOCK" = 1 ] && return 0; curl -s -m 5 "$GPU2_PROD_URL/health" | grep -q '"ok"'; }

# Sets DEVA (docker device args) and X2 (extra llama-server args). For DEV=both also checks production and GPU0
# before the start. Returns 92 for a bad conf, 95 when production or GPU0 does not allow a start.
gpu2_args(){
  if [ "$DEV" = 1 ]; then DEVA="--device /dev/dri/renderD129"; X2=""; return 0; fi
  [ "$DEV" = both ] || { gpu2_log "conf DEV=$DEV: the ladder takes DEV=1 (GPU1 only) or DEV=both (two cards). Refusing."; return 92; }
  case " $EXTRA " in *" --fit on "*) ;; *) gpu2_log "DEV=both needs --fit on in EXTRA. Refusing."; return 92;; esac
  case " $EXTRA " in *" --fit-target "*|*" -fitt "*|*" -ts "*|*" --tensor-split "*|*" -sm "*|*" --split-mode "*|*" --device "*|*" -dev "*|*" -mg "*|*" --main-gpu "*)
    gpu2_log "DEV=both: EXTRA must not set --fit-target, -ts, -sm, --device or -mg (gpu2.sh sets them). Refusing."; return 92;; esac
  DEVA="--device /dev/dri/renderD128 --device /dev/dri/renderD129"
  local ps f0 t0 plan
  if gpu2_prod_offline && [ "$GPU2_GPU0_BUDGET_MIB" -lt 15500 ]; then GPU2_GPU0_BUDGET_MIB=15500; GPU2_CUSHION_MIB=512; fi
  ps=$(gpu2_prod_state) || { gpu2_log "cannot read the production container state. Refusing."; return 95; }
  set -- $ps; [ "$ps" = offline ] || { [ "${1:-}" = true ] && [ "${2:-}" = healthy ]; } || { gpu2_log "production $GPU2_PROD is not running and healthy ($ps). Refusing."; return 95; }
  gpu2_prod_http || { gpu2_log "production /health failed. Refusing."; return 95; }
  GPU2_PROD0="$ps"
  f0=$(gpu0_free_mib) || { gpu2_log "could not read GPU0 free memory. Refusing."; return 95; }
  plan=$(( GPU2_GPU0_BUDGET_MIB - GPU2_CUSHION_MIB ))
  t0=$(( f0 - plan ))
  if [ "$t0" -lt 1024 ]; then
    gpu2_log "GPU0 free is ${f0} MiB: production already holds more than its reserve allows a ${plan} MiB research share (fit target would be ${t0} < 1024). Refusing."; return 95
  fi
  case $SPLIT in
    layer) X2="-sm layer --fit-target $t0,1024";;
    tensor)
      local sz g1 ts0 ts1; sz=$(( $(stat -c %s "/srv/noevia-models/$GGUF" 2>/dev/null || echo 0) / 1048576 ))
      g1=$(( GPU2_TOTAL_MIB - 2048 )); ts0=$plan; ts1=$g1
      [ "$sz" -gt 0 ] && [ $(( sz * 110 / 100 )) -le $(( ts0 + ts1 )) ] || { gpu2_log "SPLIT=tensor: the model (${sz} MiB + 10%) does not fit GPU0 budget ${ts0} + GPU1 ${ts1} MiB, and tensor split cannot spill to RAM under fit. Refusing."; return 92; }
      # A model may shift weight to GPU1 to leave room for GPU0 KV/cache and scratch buffers.
      # The capacity check above and the runtime guard still use the original budget.
      if [ -n "${GPU2_TENSOR_GPU0_WEIGHT:-}" ]; then
        if [[ ! $GPU2_TENSOR_GPU0_WEIGHT =~ ^[1-9][0-9]{0,4}$ ]] || [ "$GPU2_TENSOR_GPU0_WEIGHT" -gt "$plan" ]; then
          gpu2_log "GPU2_TENSOR_GPU0_WEIGHT must be a positive integer at most $plan. Refusing."
          return 92
        fi
        ts0=$GPU2_TENSOR_GPU0_WEIGHT
      fi
      # Gemma's external MTP head shares KV with the target. Matching head partitions
      # may require equal split weights. A placement weight does not change either guard budget.
      if [ -n "${GPU2_TENSOR_GPU1_WEIGHT:-}" ]; then
        if [[ ! $GPU2_TENSOR_GPU1_WEIGHT =~ ^[1-9][0-9]{0,4}$ ]] || [ "$GPU2_TENSOR_GPU1_WEIGHT" -gt "$g1" ]; then
          gpu2_log "GPU2_TENSOR_GPU1_WEIGHT must be a positive integer at most $g1. Refusing."
          return 92
        fi
        ts1=$GPU2_TENSOR_GPU1_WEIGHT
      fi
      X2="-sm tensor -ts $ts0,$ts1 --fit-target $t0,1024";;
    *) gpu2_log "DEV=both needs SPLIT=layer or SPLIT=tensor (conf has SPLIT=$SPLIT). Refusing."; return 92;;
  esac
  GPU2_FREE0=$f0
  gpu2_log "production healthy ($ps); GPU0 free ${f0} MiB; research budget on GPU0 ${GPU2_GPU0_BUDGET_MIB} MiB (plan ${plan}); args [$X2]"
  return 0
}

# gpu2_watch NAME STOPFILE PARENTPID: background guard; see the header. Ends when STOPFILE.done appears, when
# PARENTPID is gone, or on a trip.
gpu2_watch(){
  local name=$1 stop=$2 parent=$3 n=0 bad_http=0 bad_exec=0 ps m f last_free=$(date +%s) why=
  rm -f "$stop"
  while [ ! -e "$stop.done" ] && kill -0 "$parent" 2>/dev/null; do
    sleep "$GPU2_POLL_S"; n=$((n+1)); why=
    [ -e "$stop.done" ] && break
    ps=$(gpu2_prod_state) || ps="unreadable"
    if [ "$ps" != "$GPU2_PROD0" ]; then why="production $GPU2_PROD changed: was [$GPU2_PROD0], now [$ps]"; fi
    if [ -z "$why" ]; then if gpu2_prod_http; then bad_http=0; else bad_http=$((bad_http+1)); [ $bad_http -ge 2 ] && why="production /health failed twice in a row"; fi; fi
    if [ -z "$why" ] && { [ "$GPU2_MOCK" = 1 ] || timeout 20 docker ps -q --filter "name=^${name}\$" | grep -q .; }; then
      if m=$(gpu2_mine_gpu0_mib "$name") && [ -n "$m" ]; then
        bad_exec=0
        [ "$m" -gt "$GPU2_GPU0_BUDGET_MIB" ] && why="this run holds ${m} MiB on GPU0, over its budget ${GPU2_GPU0_BUDGET_MIB} MiB (room for production would be $(( GPU2_TOTAL_MIB - m )) MiB, under the reserve $(( GPU2_TOTAL_MIB - GPU2_GPU0_BUDGET_MIB )) MiB)"
      else bad_exec=$((bad_exec+1)); [ $bad_exec -ge 6 ] && why="could not read this run's GPU0 memory 6 times in a row (fail-safe stop)"; fi
      [ $((n % 6)) = 0 ] && echo "$(date -u +%FT%TZ) [gpu2 heartbeat] mine_gpu0=${m:-?}MiB prod=[$ps]"
    fi
    if [ -z "$why" ] && [ $(( $(date +%s) - last_free )) -ge "$GPU2_FREE_EVERY_S" ]; then
      last_free=$(date +%s)
      if f=$(gpu0_free_mib); then
        echo "$(date -u +%FT%TZ) [gpu2 heartbeat] gpu0_free=${f}MiB"
        [ "$f" -lt "$GPU2_FREE_FLOOR_MIB" ] && why="GPU0 free memory ${f} MiB is under the floor ${GPU2_FREE_FLOOR_MIB} MiB"
      fi
    fi
    if [ -n "$why" ]; then
      echo "$why" > "$stop"
      gpu2_log "GPU2_GUARD_STOP: $why. Removing $name (this run's container only)."
      if [ "$GPU2_MOCK" != 1 ]; then
        case $name in eval-srv-ladder-*) timeout 60 docker logs "$name" > "$stop.server.log" 2>&1; timeout -k 10 60 docker rm -f "$name" >/dev/null 2>&1;; esac
      fi
      return 1
    fi
  done
  return 0
}
