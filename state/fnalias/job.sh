#!/bin/bash
# evalq job body (r2-fnalias, council r2 item 1): test-alias-merge on SYCL0 and SYCL1 (merged [a | b] MUL_MAT rows
# bitwise equal to the separate products at n = 1), then the Flash-Next sweep state/fnalias/SPEC.json only if both pass.
#   usage: job.sh IMAGE SPEC
set -uo pipefail
WT=$(cd "$(dirname "$0")/../.." && pwd)
IMG=${1:?image}; SPEC=${2:?spec}
OUT=$WT/state/fnalias/tam; mkdir -p "$OUT"
fail=0
# TAM_CFGS: "default" (oneDNN as shipped) and/or "dnn0" (GGML_SYCL_ENABLE_DNN=0, as the ab2 ident arms run)
for cfg in ${TAM_CFGS:-default}; do for b in SYCL0 SYCL1; do
  envarg=(); sfx=""
  [ "$cfg" = dnn0 ] && { envarg=(-e GGML_SYCL_ENABLE_DNN=0); sfx=-dnn0; }
  log=$OUT/tam-$b$sfx.log
  docker rm -f ae-tam >/dev/null 2>&1
  timeout -k 10 900 docker run --rm --name ae-tam --device /dev/dri/renderD128 --device /dev/dri/renderD129 \
    --group-add 993 --network none "${envarg[@]}" --entrypoint /app/test-alias-merge $IMG -b $b > $log 2>&1
  rc=$?
  echo "test-alias-merge $b $cfg rc=$rc $(grep -c ' OK$' $log) OK $(grep -c ' FAIL$' $log) FAIL; $(tail -1 $log)"
  grep -E "n=(2|3) seed=1" $log
  [ $rc -eq 0 ] || fail=1
done; done
docker rm -f ae-tam >/dev/null 2>&1
[ $fail = 0 ] || { echo "test-alias-merge failed: no model runs"; exit 1; }
cd "$WT" && python3 state/fnalias/fasweep.py "state/fnalias/$SPEC.json"
