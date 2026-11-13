#!/bin/bash
# Runs INSIDE the oneAPI build image (dfd8e9bfdc67), with engine/llama mounted at /src.
# Builds the combo tree (flags = build-vbatch.sh: SSD sink + SYCL tier + verify batches) with the static hot-expert
# pin (HOTX.md) into /src/build-hotx: llama-server + test-hot-experts, then runs test-hot-experts (CPU only, no GPU in
# the build container). If the SYCL build's test binary cannot start without a GPU, a CPU-only build of the test
# (/src/build-hotx-cpu) runs it instead. Needs /src/vendor and /src/build-ae-rust (engine/build-vbatch-prep.sh).
set -eo pipefail
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
cd /src
cmake -B build-hotx -DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
  -DGGML_SYCL_F16=ON -DGGML_SYCL_DEVICE_ARCH=bmg_g21 -DGGML_NATIVE=ON -DGGML_BACKEND_DL=OFF \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_SSD_STORE=ON -DLLAMA_AE_VERIFY_BATCH=ON > build-hotx-configure.log 2>&1 || { tail -80 build-hotx-configure.log; exit 1; }
grep -E "^(LLAMA_SSD_STORE|LLAMA_AE_VERIFY_BATCH|GGML_SYCL_SSD_TIER|GGML_SYCL_DEVICE_ARCH)[:=]" build-hotx/CMakeCache.txt
targets=("$@")
[ ${#targets[@]} -eq 0 ] && targets=(llama-server test-hot-experts)
cmake --build build-hotx --config Release -j 8 --target "${targets[@]}"
ls -la build-hotx/bin | head -40

echo "== test-hot-experts (SYCL build, CPU backend)"
set +e
timeout 600 ./build-hotx/bin/test-hot-experts > build-hotx-test.log 2>&1
rc=$?
set -e
if [ $rc -eq 0 ]; then
  cat build-hotx-test.log
  echo "== test-hot-experts: PASS (SYCL build)"
  exit 0
fi
tail -40 build-hotx-test.log
if grep -q "^FAIL\|failure(s)" build-hotx-test.log; then
  echo "== test-hot-experts: FAIL (rc $rc)"
  exit 1
fi
echo "== test-hot-experts did not run in the SYCL build (rc $rc, no GPU here?): CPU-only build of the test"
cmake -B build-hotx-cpu -DGGML_SYCL=OFF -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DGGML_NATIVE=ON \
  -DGGML_BACKEND_DL=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_TOOLS=OFF -DCMAKE_BUILD_TYPE=Release > build-hotx-cpu-configure.log 2>&1 || { tail -80 build-hotx-cpu-configure.log; exit 1; }
cmake --build build-hotx-cpu --config Release -j 8 --target test-hot-experts
timeout 600 ./build-hotx-cpu/bin/test-hot-experts 2>&1 | tee build-hotx-cpu-test.log
echo "== test-hot-experts: PASS (CPU-only build)"
