#!/usr/bin/env bash
# Router's Strata SYCL engine launcher: the `exe` of the Strata server's config (serve/server.py --engine strata).
# Same protocol as Strata/sycl/serve/strata-sycl.sh (stdin/stdout lines, stderr to the server's log), adapted to MS02:
#   - image dfd8e9bfdc67 (llama.cpp SYCL; has the oneAPI runtime the AOT build links against), setvars sourced
#   - ~/noevia-work/strata (packs, mtp, Strata repo) and the GGUF folder (read-only) mounted at their HOST paths, so the
#     config names host paths and the server's on-host checks (drafting.mtp_ready, engine_binary) see the same files
#   - --network none, our uid, render group, memlock unlimited, a fixed container name the router can remove
# It is named strata-sycl.sh and sits two levels below a folder whose build-sycl-aot/strata is the engine (a symlink),
# so serve/server.py's engine_binary() feature checks read the real binary (server.py: p.resolve().parents[2]/rel).
set -euo pipefail
name=${STRATA_SYCL_NAME:-nrouter-strata}
root=${STRATA_SYCL_ROOT:-$HOME/noevia-work/strata}
models=${STRATA_SYCL_MODELS:-/srv/noevia-models/candidates/strata-flash-next}
img=${STRATA_SYCL_IMAGE:-dfd8e9bfdc67}
bin=${STRATA_SYCL_BIN:-build-sycl-aot/strata}
docker rm -f "$name" >/dev/null 2>&1 || true
args=""
for a in "$@"; do args+=" $(printf '%q' "$a")"; done
declare -A setting=([STRATA_VERIFY_DEVICE_PLAN]=1 [STRATA_VERIFY_NO_HOST]=1 [STRATA_STAGER_THREADS]=12
                    [STRATA_CACHE_DIR]=$root/.strata-cache [SYCL_CACHE_PERSISTENT]=0 [ZES_ENABLE_SYSMAN]=1
                    [STRATA_UPDATE_CHECK]=0 [ONEAPI_DEVICE_SELECTOR]=level_zero:*)
while IFS= read -r k; do
  case "$k" in
    STRATA_SYCL_*) ;;
    STRATA_*|ONEAPI_*|UR_*|IGC_*|SYCL_*|ZES_*) setting[$k]=${!k} ;;
  esac
done < <(compgen -e)
envs=()
for k in "${!setting[@]}"; do case "${setting[$k]}" in 0|"") ;; *) envs+=(-e "$k=${setting[$k]}") ;; esac; done
render=$(getent group render | cut -d: -f3)
exec docker run --rm -i --name "$name" --device /dev/dri --group-add "$render" -u "$(id -u):$(id -g)" -e HOME=/tmp \
  --network none --ulimit memlock=-1 --oom-score-adj 1000 --stop-timeout 30 --no-healthcheck \
  -v "$root:$root" -v "$models:$models:ro" "${envs[@]}" \
  --entrypoint bash "$img" -c "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; cd $root/Strata && exec $bin$args"
