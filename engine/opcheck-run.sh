#!/bin/bash
# Runs INSIDE the oneAPI image with both B50 render nodes, /src = engine/llama (build-opcheck built), /out = results.
# $1 = deadline (epoch s), $2 $3 = Qwen3.8-Flash-Next latent/hidden, $4 = space-separated ggml type names (lowercase).
# Every step gets min(its cap, time left - 60 s); its exit code goes to /out/<step>.rc (timeout = 124).
# Order: tier decode test (formats whose up/gate and down types are both listed), then test-backend-ops MUL_MAT_ID /
# MUL_MAT on SYCL0 and SYCL1 restricted to type_a in the list (default kernels = the reorder paths where ggml-sycl
# takes them; then GGML_SYCL_ENABLE_OPT=0 = the plain kernels the tier's per-expert IQ path uses).
# The type filter also keeps test-backend-ops off f8_e4m3, which this ggml-sycl claims for MUL_MAT but aborts on
# (convert.cpp: "unsupport data type=f8_e4m3"; 0042-0416).
set -u
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
deadline=$1 latent=$2 hidden=$3 types=$4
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
  grep -E "^(SUMMARY|TOTAL|DEVICE|MISSING|SKIP)|FAIL|fatal|GGML_ASSERT|tests passed|backends passed" /out/$name.txt | tail -60
}
targs=(); for t in $types; do targs+=(--type "$t"); done
step tier-decode 1500 $bin/test-ae-tier-iq-decode --threads 8 "${targs[@]}" \
  --shape qwen3.8-flash-next:$latent:$hidden --shape deepseek-v4-flash-like:4096:2048
re="type_a=($(echo $types | tr ' ' '|')),"
for mode in default opt0; do
  for dev in SYCL0 SYCL1; do
    for op in MUL_MAT_ID MUL_MAT; do
      if [ $mode = opt0 ]; then
        step tbo-$dev-$op-opt0 600 env GGML_SYCL_ENABLE_OPT=0 $bin/test-backend-ops test -b $dev -o $op -p "$re"
      else
        step tbo-$dev-$op 600 $bin/test-backend-ops test -b $dev -o $op -p "$re"
      fi
    done
  done
done
