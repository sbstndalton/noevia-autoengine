#!/bin/bash
# evalq job body (r2-topkmask, council r2 item 3): test-backend-ops TOP_K_MASK on SYCL0/SYCL1 (switch 1; switch 0 must
# report not supported), then the Flash-Next sweep state/topkmask/SPEC.json only if every tbo case is OK.
#   usage: job.sh IMAGE SPEC
set -uo pipefail
WT=$(cd "$(dirname "$0")/../.." && pwd)
IMG=${1:?image}; SPEC=${2:?spec}
OUT=$WT/state/topkmask/tbo; mkdir -p "$OUT"
fail=0
for f in 1 0; do
  for b in SYCL0 SYCL1; do
    [ $f = 0 ] && [ $b = SYCL1 ] && continue
    log=$OUT/tbo-$b-flag$f.log
    docker rm -f ae-tbo >/dev/null 2>&1
    timeout -k 10 1200 docker run --rm --name ae-tbo -e GGML_SYCL_TOP_K_MASK=$f --device /dev/dri/renderD128 --device /dev/dri/renderD129 \
      --group-add 993 --network none --entrypoint /app/test-backend-ops $IMG -o TOP_K_MASK -b $b > $log 2>&1
    rc=$?
    ok=$(sed 's/\x1b\[[0-9;]*m//g' $log | grep -c ': OK'); bad=$(sed 's/\x1b\[[0-9;]*m//g' $log | grep -c ': FAIL')
    ns=$(sed 's/\x1b\[[0-9;]*m//g' $log | grep -c 'not supported')
    echo "tbo flag=$f backend=$b rc=$rc OK=$ok FAIL=$bad not_supported=$ns"
    if [ $f = 1 ] && { [ $rc -ne 0 ] || [ $bad -ne 0 ] || [ $ok -lt 42 ]; }; then fail=1; fi
  done
done
docker rm -f ae-tbo >/dev/null 2>&1
[ $fail = 0 ] || { echo "tbo failed: no model runs"; exit 1; }
cd "$WT" && python3 state/topkmask/tksweep.py "state/topkmask/$SPEC.json"
