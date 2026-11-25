#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=${TMPDIR:-/tmp}/noevia-speed5-srv
out=$here/../out/speed5-lib
mkdir -p "$out"
rm -rf "$build/tools/ui/dist"
cmake -S "$here/llama" -B "$build" -DGGML_SYCL=OFF -DGGML_NATIVE=OFF -DGGML_AVX_VNNI=ON -DGGML_BACKEND_DL=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF \
    -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release -DLLAMA_SSD_STORE=ON -DLLAMA_AE_VERIFY_BATCH=ON
cmake --build "$build" -j 8 --target llama-server-impl
source=$(readlink -f "$build/bin/libllama-server-impl.so")
cp "$source" "$out/${source##*/}.next"
mv "$out/${source##*/}.next" "$out/${source##*/}"
sha256sum "$out/libllama-server-impl.so"*
