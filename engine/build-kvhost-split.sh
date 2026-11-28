#!/bin/bash
# Use n5run from the kvhost-split worktree.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=${TMPDIR:-/tmp}/noevia-kvhost-split
out=$here/../out/kvhost-split
test -s "$here/llama/build-ae-rust/libverify_batch.a"
mkdir -p "$out"
cmake -S "$here/llama" -B "$build" -DGGML_SYCL=OFF -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=OFF \
    -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF \
    -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release -DLLAMA_SSD_STORE=ON -DLLAMA_AE_VERIFY_BATCH=ON
cmake --build "$build" -j 8 --target llama ggml-base test-hot-experts
"$build/bin/test-hot-experts"
"${CXX:-c++}" -std=c++17 -O2 -I "$here/llama/ggml/include" -I "$here/llama/ggml/src" \
    "$here/test-kvhost-split.cpp" -L "$build/bin" -Wl,-rpath,"$build/bin" \
    -lggml -lggml-base -lggml-cpu -o "$build/bin/test-kvhost-split"
GGML_CPU_FA_Q8_TILED=1 GGML_CPU_FA_Q8_GROUPED_DECODE=1 "$build/bin/test-kvhost-split"
for lib in libllama libggml-base libggml-cpu; do
    source=$(readlink -f "$build/bin/$lib.so")
    cp "$source" "$out/${source##*/}.next"
    mv "$out/${source##*/}.next" "$out/${source##*/}"
done
sha256sum "$out/"*.so.*
