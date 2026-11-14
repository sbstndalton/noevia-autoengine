#!/bin/bash
# Runs INSIDE the oneAPI build image (dfd8e9bfdc67), with engine/llama mounted at /src.
# Builds the combo tree (flags = build-hotx.sh: SSD sink + SYCL tier + verify batches + hot-expert pin) with the
# INTEGRATION-PLAN S0.3 / S0.4 load hooks (src/llama-model-loader.cpp: AE_LOAD_HYGIENE, AE_RAM_EXPERTS -> dlopen
# /app/libcachectl.so; both off unless set) into /src/build-s0: llama-server, llama-bench (S0 step profile) + test-hot-experts (regression, CPU),
# test-sycl-get2d (GPU, run on request) and test-server-component (CPU, run here).
# libcachectl.so is built on the host (engine/build-cachectl.sh) into build-s0/bin before the image build.
# Needs /src/vendor and /src/build-ae-rust (engine/build-vbatch-prep.sh).
set -eo pipefail
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
cd /src
cmake -B build-s0 -DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
  -DGGML_SYCL_F16=ON -DGGML_SYCL_DEVICE_ARCH=bmg_g21 -DGGML_NATIVE=ON -DGGML_BACKEND_DL=OFF \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_SSD_STORE=ON -DLLAMA_AE_VERIFY_BATCH=ON -DLLAMA_AE_PROMPT_SPILL=ON > build-s0-configure.log 2>&1 || { tail -80 build-s0-configure.log; exit 1; }
grep -E "^(LLAMA_SSD_STORE|LLAMA_AE_VERIFY_BATCH|LLAMA_AE_PROMPT_SPILL|GGML_SYCL_SSD_TIER|GGML_SYCL_DEVICE_ARCH)[:=]" build-s0/CMakeCache.txt
cmake --build build-s0 --config Release -j 8 --target llama-server llama-bench test-hot-experts test-backend-ops \
  test-sycl-get2d test-server-component
ls -la build-s0/bin | head -40
echo "== test-hot-experts (SYCL build, CPU backend)"
set +e
timeout 600 ./build-s0/bin/test-hot-experts > build-s0-test.log 2>&1
rc=$?
set -e
tail -5 build-s0-test.log
if grep -q "^FAIL\|failure(s)" build-s0-test.log; then echo "== test-hot-experts: FAIL (rc $rc)"; exit 1; fi
echo "== test-hot-experts: rc $rc (non-zero without a failure line = no GPU in the build container)"
echo "== test-server-component (CPU, no model)"
timeout 300 ./build-s0/bin/test-server-component > build-s0-server-test.log 2>&1 || { tail -40 build-s0-server-test.log; echo "== test-server-component: FAIL"; exit 1; }
tail -3 build-s0-server-test.log
