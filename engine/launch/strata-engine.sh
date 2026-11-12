#!/usr/bin/env bash
# autoengine: the Strata path's engine launcher (the `exe` of the Strata server's run config).
# Adapted from router/engines/strata/sycl/serve/strata-sycl.sh (same protocol: stdin/stdout lines, stderr to the log).
# The sealed config's engine flags (AE_STRATA_ARGS) are authoritative: any --model/--layer-split/--mtp/--max-context/--kv
# the server generated is dropped and ours are appended, so the engine always runs exactly the measured config.
#   AE_STRATA_ARGS   engine flags of the sealed config        AE_STRATA_NAME  container name (exact; removed on exit)
#   AE_STRATA_BIN    engine binary, relative to engine/strata  AE_STRATA_IMAGE runtime image (oneAPI runtime of the AOT build)
#   AE_STRATA_MODELS model folder (mounted read-only)
set -euo pipefail
here=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)        # engine/
name=${AE_STRATA_NAME:-ae-strata}
img=${AE_STRATA_IMAGE:-dfd8e9bfdc67}
bin=${AE_STRATA_BIN:-build-sycl-aot/strata-q36}
models=${AE_STRATA_MODELS:-/srv/noevia-models}
docker rm -f "$name" >/dev/null 2>&1 || true
drop=" --model --layer-split --mtp --max-context --kv --spec "
args=(); skip=0
for a in "$@"; do
  if [ $skip = 1 ]; then skip=0; continue; fi
  case "$drop" in *" $a "*) skip=1; continue;; esac
  args+=("$a")
done
read -r -a forced <<< "${AE_STRATA_ARGS:-}"
q=""; for a in "${args[@]}" "${forced[@]}"; do q+=" $(printf '%q' "$a")"; done
echo "[autoengine] engine argv:$q" >&2
render=$(getent group render | cut -d: -f3)
exec docker run --rm -i --name "$name" --device /dev/dri/renderD128 --device /dev/dri/renderD129 --group-add "$render" \
  -u "$(id -u):$(id -g)" -e HOME=/tmp --network none --ulimit memlock=-1 --stop-timeout 30 --no-healthcheck \
  -e STRATA_UPDATE_CHECK=0 -e ONEAPI_DEVICE_SELECTOR=level_zero:gpu -e ZES_ENABLE_SYSMAN=1 -e SYCL_CACHE_PERSISTENT=0 \
  -v "$here/strata:$here/strata:ro" -v "$models:$models:ro" \
  --entrypoint bash "$img" -c "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; cd $here/strata && exec $bin$q"
