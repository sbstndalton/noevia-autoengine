#!/bin/bash
# evalq job body (r3-mmidq2, council r3 item 3): test-backend-ops MUL_MAT_ID q2_0 cases on SYCL0/SYCL1 at
# GGML_SYCL_MMID_Q2_0 0 and 1, perf n = 32/1024 on SYCL0 at 0 and 1, then the Flash-Next sweep SPEC (step 0 stats
# + C1 ABAB) only if every eval case is OK.
#   usage: job.sh IMAGE SPEC
set -uo pipefail
WT=$(cd "$(dirname "$0")/../.." && pwd)
IMG=${1:?image}; SPEC=${2:?spec}
OUT=$WT/state/mmidq2/tbo; mkdir -p "$OUT"
R=$(getent group render | cut -d: -f3)
fail=0
run_tbo(){ # mode flag backend log
  docker rm -f ae-mmidq2-tbo >/dev/null 2>&1
  timeout -k 10 1200 docker run --rm --name ae-mmidq2-tbo -e GGML_SYCL_MMID_Q2_0=$2 --device /dev/dri/renderD128 --device /dev/dri/renderD129 \
    --group-add $R --network none --entrypoint /app/test-backend-ops $IMG $1 -o MUL_MAT_ID -p 'type_a=q2_0' -b $3 > $4 2>&1
}
for f in 0 1; do
  for b in SYCL0 SYCL1; do
    log=$OUT/tbo-$b-q2_0-$f.log
    run_tbo test $f $b $log; rc=$?
    ok=$(sed 's/\x1b\[[0-9;]*m//g' $log | grep -c ': OK'); bad=$(sed 's/\x1b\[[0-9;]*m//g' $log | grep -c ': FAIL')
    ns=$(sed 's/\x1b\[[0-9;]*m//g' $log | grep -c 'not supported')
    echo "tbo q2_0=$f backend=$b rc=$rc OK=$ok FAIL=$bad not_supported=$ns"
    if [ $rc -ne 0 ] || [ $bad -ne 0 ] || [ $ok -lt 6 ]; then fail=1; fi
  done
done
for f in 0 1; do
  log=$OUT/perf-SYCL0-q2_0-$f.log
  run_tbo perf $f SYCL0 $log; echo "perf q2_0=$f rc=$?"
  sed 's/\x1b\[[0-9;]*m//g' $log | grep 'MUL_MAT_ID' | grep 'us/run' | sed 's/^ *//' | cut -c1-220
done
docker rm -f ae-mmidq2-tbo >/dev/null 2>&1
[ $fail = 0 ] || { echo "tbo failed: no model runs"; exit 1; }
cd "$WT" && python3 state/mmidq2/mqsweep.py "state/mmidq2/$SPEC.json"
