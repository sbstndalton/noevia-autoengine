#!/bin/bash
# Run with n5run from the isolated worktree. Only libllama is copied into the image.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=${TMPDIR:-/tmp}/noevia-speed-ideas-lib
out=$here/../out
test -s "$here/llama/build-ae-rust/libverify_batch.a"
mkdir -p "$out"
cmake -S "$here/llama" -B "$build" -DGGML_SYCL=OFF -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=OFF \
    -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF \
    -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release -DLLAMA_SSD_STORE=ON -DLLAMA_AE_VERIFY_BATCH=ON
cmake --build "$build" -j 8 --target llama test-hot-experts
"$build/bin/test-hot-experts"
cp -L "$build/bin/libllama.so.0" "$out/libllama.so.0.next"
mv "$out/libllama.so.0.next" "$out/libllama.so.0"
sha256sum "$out/libllama.so.0"
