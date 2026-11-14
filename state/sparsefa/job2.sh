#!/bin/bash
# evalq job body (r1-sparsefa item 7): test-backend-ops FLASH_ATTN_EXT sparse cases (n_kv_max > 0) at
# SPARSE_FA 0 / 1 / 1+MAX_ROWS=4, a perf look at the new nb 1-4 cases, then (only if every op test passes) the s1 ABAB.
set -uo pipefail
WT=$(cd "$(dirname "$0")/../.." && pwd)
IMG=autoengine-llama:ec8246a-sparsefa
OUT=$WT/state/sparsefa/tbo
mkdir -p $OUT
fail=0
run_tbo() {   # name mode backend env... -- args
  local name=$1 mode=$2 b=$3; shift 3
  local envs=()
  while [ "$1" != "--" ]; do envs+=(-e "$1"); shift; done; shift
  local log=$OUT/$name.log
  docker rm -f ae-tbo >/dev/null 2>&1
  timeout -k 10 1200 docker run --rm --name ae-tbo "${envs[@]}" --device /dev/dri/renderD128 --device /dev/dri/renderD129 \
    --group-add 993 --network none --entrypoint /app/test-backend-ops $IMG $mode -o FLASH_ATTN_EXT -b $b "$@" > $log 2>&1
  local rc=$?
  local ok=$(sed 's/\x1b\[[0-9;]*m//g' $log | grep -c ': OK') bad=$(sed 's/\x1b\[[0-9;]*m//g' $log | grep -c ': FAIL')
  echo "$name rc=$rc $ok OK $bad FAIL"
  if [ $mode = test ] && { [ $rc -ne 0 ] || [ $bad -ne 0 ] || [ $ok -eq 0 ]; }; then fail=1; fi
}
run_tbo t-fa0-SYCL0      test SYCL0 GGML_SYCL_SPARSE_FA=0 -- -p 'n_kv_max=[1-9]'
for b in SYCL0 SYCL1; do
  run_tbo t-fa1-$b     test $b GGML_SYCL_SPARSE_FA=1 -- -p 'n_kv_max=[1-9]'
  run_tbo t-fa1-mr4-$b test $b GGML_SYCL_SPARSE_FA=1 GGML_SYCL_SPARSE_FA_MAX_ROWS=4 -- -p 'n_kv_max=[1-9]'
done
P='hsk=256,hsv=256,nh=2,nr23=\[12,1\],kv=(8192|32768),nb=[1-4],.*type_K=f16.*n_kv_max=2048'
run_tbo p-fa1-SYCL0      perf SYCL0 GGML_SYCL_SPARSE_FA=1 -- -p "$P"
run_tbo p-fa1-mr4-SYCL0  perf SYCL0 GGML_SYCL_SPARSE_FA=1 GGML_SYCL_SPARSE_FA_MAX_ROWS=4 -- -p "$P"
docker rm -f ae-tbo >/dev/null 2>&1
[ $fail -eq 0 ] || { echo "op tests FAILED: no ABAB"; exit 1; }
cd "$WT" && python3 state/sparsefa/sfsweep.py state/sparsefa/s1.json
