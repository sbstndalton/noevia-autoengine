#!/bin/bash
# Runs INSIDE the oneAPI build image (dfd8e9bfdc67), with engine/llama mounted at /src.
# Model-free op check (opcheck-iq.sh): builds test-backend-ops and tests/ssd/test-ae-tier-iq-decode into /src/build-opcheck.
# Flags = build-ssdport.sh (SYCL, bmg_g21 AOT, LLAMA_SSD_STORE=ON -> GGML_SYCL_SSD_TIER=ON); libllama is not needed.
# Each target is built on its own so a failure of one still leaves the other; exit 1 if any failed.
set -o pipefail
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
cd /src
cmake -B build-opcheck -DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
  -DGGML_SYCL_F16=ON -DGGML_SYCL_DEVICE_ARCH=bmg_g21 -DGGML_NATIVE=ON -DGGML_BACKEND_DL=OFF \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_SSD_STORE=ON > build-opcheck-configure.log 2>&1 || { tail -80 build-opcheck-configure.log; exit 1; }
grep -E "^(LLAMA_SSD_STORE|GGML_SYCL_SSD_TIER|GGML_SYCL_DEVICE_ARCH|GGML_SYCL_F16)[:=]" build-opcheck/CMakeCache.txt
rc=0
for t in "${@:-test-backend-ops test-ae-tier-iq-decode}"; do
  for target in $t; do
    echo "== build $target"
    cmake --build build-opcheck --config Release -j 8 --target "$target" || { echo "BUILD_FAILED $target"; rc=1; }
  done
done
ls -la build-opcheck/bin | head -20
exit $rc
