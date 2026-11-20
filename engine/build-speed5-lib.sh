#!/bin/bash
# Run with n5run from wt/speed-ideas-5. Builds libllama.so.0.9.0 and runs CPU unit tests.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=${TMPDIR:-/tmp}/noevia-speed5-lib
out=$here/../out/speed5-lib
test -s "$here/llama/build-ae-rust/libverify_batch.a"
mkdir -p "$out"
cmake -S "$here/llama" -B "$build" -DGGML_SYCL=OFF -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=OFF \
    -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF \
    -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release -DLLAMA_SSD_STORE=ON -DLLAMA_AE_VERIFY_BATCH=ON
cmake --build "$build" -j 8 --target llama test-hot-experts
"$build/bin/test-hot-experts"
source=$(readlink -f "$build/bin/libllama.so")
cp "$source" "$out/${source##*/}.next"
mv "$out/${source##*/}.next" "$out/${source##*/}"
sha256sum "$out/"libllama.so.*
