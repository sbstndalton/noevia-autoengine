#!/bin/bash
# Runs INSIDE the oneAPI build image (dfd8e9bfdc67), with engine/llama mounted at /src.
# Builds the combo tree with the InferSSD SSD sink + SYCL VRAM tier (LLAMA_SSD_STORE=ON) into /src/build-ssd.
# Flags = engine/llama/build-ae (master) configure + LLAMA_SSD_STORE=ON. $@ = cmake --build targets.
set -eo pipefail
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
cd /src
cmake -B build-ssd -DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
  -DGGML_SYCL_F16=ON -DGGML_SYCL_DEVICE_ARCH=bmg_g21 -DGGML_NATIVE=ON -DGGML_BACKEND_DL=OFF \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_SSD_STORE=ON > build-ssd-configure.log 2>&1 || { tail -80 build-ssd-configure.log; exit 1; }
grep -E "SYCL|SSD|AOT" build-ssd-configure.log | head -20 || true
grep -E "^(LLAMA_SSD_STORE|GGML_SYCL_SSD_TIER|GGML_SYCL_DEVICE_ARCH)[:=]" build-ssd/CMakeCache.txt
targets=("$@")
[ ${#targets[@]} -eq 0 ] && targets=(llama-server)
cmake --build build-ssd --config Release -j 8 --target "${targets[@]}"
ls -la build-ssd/bin | head -40
