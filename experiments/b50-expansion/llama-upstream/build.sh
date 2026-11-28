#!/bin/bash
# runs INSIDE the dfd8e9bfdc67 container; $1 = source dir under /work
set -eo pipefail
cd /work/$1
cmake -B build-b50 -DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
  -DGGML_SYCL_F16=ON -DGGML_SYCL_DEVICE_ARCH=bmg_g21 -DGGML_NATIVE=ON -DGGML_BACKEND_DL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DCMAKE_BUILD_TYPE=Release 2>&1 | grep -E "SYCL|AOT|XMX|Error|error|oneDNN|DNNL" || true
cmake --build build-b50 --config Release -j 12 --target llama-app llama-server llama-bench
ls -la build-b50/bin
