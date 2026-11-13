#!/bin/bash
# Runs INSIDE the oneAPI image with both B50 render nodes, /src = engine/llama (build-opcheck built), /out = results.
# $1 = deadline (epoch s): every step gets min(its cap, time left - 60 s). Order: tier decode test, then
# test-backend-ops MUL_MAT_ID / MUL_MAT on SYCL0 and SYCL1 (default kernels, i.e. the reorder paths where ggml-sycl
# takes them), then SYCL0 with GGML_SYCL_ENABLE_OPT=0 (the plain, non-reordered kernels the tier's IQ path uses),
# IQ and K types only. A step's exit code goes to /out/<step>.rc; a timeout is rc 124.
set -u
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
deadline=$1; shift
latent=$1 hidden=$2; shift 2
bin=/src/build-opcheck/bin
step() { # name cap cmd...
  local name=$1 cap=$2; shift 2
  local left=$(( deadline - $(date +%s) - 60 ))
  if [ "$left" -lt 60 ]; then echo "== $name SKIPPED (no time left)"; echo skipped > /out/$name.rc; return; fi
  [ "$cap" -gt "$left" ] && cap=$left
  echo "== $name (cap ${cap}s): $*"
  local t0=$(date +%s)
  timeout -k 20 "$cap" "$@" > /out/$name.txt 2>&1
  local rc=$?
  echo "$rc" > /out/$name.rc
  echo "== $name rc=$rc in $(( $(date +%s) - t0 ))s"
  grep -E "^(SUMMARY|TOTAL|DEVICE)|FAIL|tests passed|backends passed" /out/$name.txt | tail -60
}
step tier-decode 1200 $bin/test-ae-tier-iq-decode --threads 8 \
  --shape qwen3.8-flash-next:$latent:$hidden --shape deepseek-v4-flash-like:4096:2048
for dev in SYCL0 SYCL1; do
  for op in MUL_MAT_ID MUL_MAT; do
    step tbo-$dev-$op 1200 $bin/test-backend-ops test -b $dev -o $op
  done
done
for op in MUL_MAT_ID MUL_MAT; do
  step tbo-SYCL0-$op-opt0 900 env GGML_SYCL_ENABLE_OPT=0 $bin/test-backend-ops test -b SYCL0 -o $op -p 'type_a=(iq|q[2-6]_k)'
done
