#!/bin/bash
# Runs INSIDE the oneAPI build image (dfd8e9bfdc67), engine/llama mounted at /src: a CPU-only build (no SYCL) of the
# model-free verify-batch test (tests/ssd/test-ae-verify-batch.cpp) into /src/build-vbatch-test, then runs it with
# its fixture in /src/build-vbatch-test/tmp (O_DIRECT needs a real filesystem). Start the container with --memory
# so the RAM cache has a finite cgroup v2 envelope (else the test exits 77 = skipped).
set -eo pipefail
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
cd /src
cmake -B build-vbatch-test -DGGML_SYCL=OFF -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DGGML_NATIVE=ON \
  -DGGML_BACKEND_DL=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DCMAKE_BUILD_TYPE=Release > build-vbatch-test-configure.log 2>&1 || { tail -60 build-vbatch-test-configure.log; exit 1; }
cmake --build build-vbatch-test --config Release -j 8 --target test-ae-verify-batch
mkdir -p build-vbatch-test/tmp
TMPDIR=/src/build-vbatch-test/tmp ./build-vbatch-test/bin/test-ae-verify-batch
