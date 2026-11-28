#!/bin/bash
# Run with n5run from wt/speed-ideas-5. Builds libllama.so.0.9.0 and runs CPU unit tests.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=${TMPDIR:-/tmp}/noevia-speed5-lib
out=$here/../out/speed5-lib
test -s "$here/llama/build-ae-rust/libverify_batch.a"
mkdir -p "$out"
cmake -S "$here/llama" -B "$build" -DGGML_SYCL=OFF -DGGML_NATIVE=OFF -DGGML_AVX_VNNI=ON -DGGML_BACKEND_DL=OFF \
    -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF \
    -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release -DLLAMA_SSD_STORE=ON -DLLAMA_AE_VERIFY_BATCH=ON
cmake --build "$build" -j 8 --target llama ggml-base ggml-cpu test-hot-experts test-moe-cpu-mr test-moe-cpu-glu-fused
"$build/bin/test-hot-experts"
"$build/bin/test-moe-cpu-mr"
"$build/bin/test-moe-cpu-glu-fused"
"${CXX:-c++}" -std=c++17 -O2 -I "$here/llama/ggml/include" -I "$here/llama/ggml/src"     "$here/test-kvhost-split.cpp" -L "$build/bin" -Wl,-rpath,"$build/bin"     -lggml -lggml-base -lggml-cpu -o "$build/bin/test-kvhost-split"
GGML_CPU_FA_Q8_TILED=1 GGML_CPU_FA_Q8_GROUPED_DECODE=1 GGML_CPU_FA_F16_GROUPED_DECODE=1 GGML_CPU_FA_F16_FAST_DECODE=1 GGML_META_SHARD_FA_ALLOC=1 "$build/bin/test-kvhost-split"
GGML_CPU_FA_Q8_TILED=1 GGML_CPU_FA_Q8_GROUPED_DECODE=1 GGML_CPU_FA_F16_GROUPED_DECODE=1 GGML_CPU_FA_F16_FAST_DECODE=1 GGML_CPU_FA_F16_FAST_V2=1 GGML_META_SHARD_FA_ALLOC=1 "$build/bin/test-kvhost-split"
for lib in libllama libggml-base libggml-cpu; do
    source=$(readlink -f "$build/bin/$lib.so")
    cp "$source" "$out/${source##*/}.next"
    mv "$out/${source##*/}.next" "$out/${source##*/}"
done
sha256sum "$out/"*.so.*
