#!/usr/bin/env bash
# Op correctness check (lead 02:48Z): SYCL vs CPU via test-backend-ops for the ops the deepseek4 decode path uses.
# No model. Runs inside evalq (GPU). Container ae-opcheck (exact name). Output: state/opcheck/*.txt
set -uo pipefail
OUT=$HOME/noevia-work/autoengine/state/opcheck; mkdir -p $OUT; IMG=autoengine-sycl:49472d7-b50; R=$(getent group render | cut -d: -f3)
trap 'docker rm -f ae-opcheck >/dev/null 2>&1' EXIT
for op in CONCAT FILL DSV4_HC_PRE DSV4_HC_COMB DSV4_HC_POST GLU MUL_MAT_ID MUL_MAT GET_ROWS SET_ROWS ROPE SOFT_MAX SUM_ROWS TOP_K ARGSORT RMS_NORM CPY FLASH_ATTN_EXT; do
  docker rm -f ae-opcheck >/dev/null 2>&1
  timeout 900 docker run --rm --name ae-opcheck --network none --device /dev/dri/renderD128 --group-add $R -u $(id -u):$(id -g) -e HOME=/tmp \
    --entrypoint bash $IMG -c "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; /app/test-backend-ops test -b SYCL0 -o $op 2>&1" > $OUT/$op.txt 2>&1
  echo "$op: $(grep -c ' OK' $OUT/$op.txt) ok, $(grep -c 'FAIL' $OUT/$op.txt) fail"
done
grep -h "FAIL" $OUT/*.txt | head -40
