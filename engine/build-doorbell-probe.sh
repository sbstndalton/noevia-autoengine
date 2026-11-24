#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(cd "$here/.." && pwd)
build=${TMPDIR:-/tmp}/noevia-speed5-sycl
sdk=${SPEED5_ONEAPI_SDK:-${TMPDIR:-/tmp}/noevia-speed3-sycl/sdk}
out=$work/out/speed5-sycl
mkdir -p "$out" "$build/bin-v2"
export ONEAPI_ROOT=$sdk/opt/intel/oneapi
compiler=$ONEAPI_ROOT/compiler/2026.1
export PATH="$build/bin-v2:$compiler/bin:$PATH"
export LD_LIBRARY_PATH="$compiler/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="$compiler/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
icpx -fsycl -fsycl-targets=spir64_gen -Xs "-device bmg_g21" -O2 -std=c++20 \
    "$here/sycl-doorbell-probe.cpp" -o "$out/sycl-doorbell-probe" -L$compiler/lib -shared-intel -lpthread
ls -la "$out/sycl-doorbell-probe"
