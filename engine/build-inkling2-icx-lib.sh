#!/bin/bash
# Run with n5run from wt/speed-ideas-5. Builds libggml-base, libggml-cpu, libllama, libllama-server-impl
# with Intel oneAPI icx/icpx 2026.1 (matching 5f60181-master libiomp5/libsvml/libimf ABI & codegen)
# and runs CPU unit tests.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=${TMPDIR:-/tmp}/noevia-inkling2-icx-lib
sdk=${SPEED5_ONEAPI_SDK:-${TMPDIR:-/tmp}/noevia-speed3-sycl/sdk}
out=$here/../out/speed5-lib
test -s "$here/llama/build-ae-rust/libverify_batch.a"
test -f "$sdk/.unpacked" && test -f "$sdk/.compiler-link-unpacked"
mkdir -p "$out"

export ONEAPI_ROOT=$sdk/opt/intel/oneapi
compiler=$ONEAPI_ROOT/compiler/2026.1
export PATH="$compiler/bin:$PATH"
export LD_LIBRARY_PATH="$compiler/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="$compiler/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LDFLAGS="-L$compiler/lib -shared-intel ${LDFLAGS:-}"

icx --version
rm -rf "$build/tools/ui/dist"
cmake -S "$here/llama" -B "$build" \
    -DCMAKE_C_COMPILER="$compiler/bin/icx" -DCMAKE_CXX_COMPILER="$compiler/bin/icpx" \
    -DCMAKE_PREFIX_PATH="$compiler" -DCMAKE_SKIP_RPATH=ON \
    -DGGML_SYCL=OFF -DGGML_NATIVE=OFF -DGGML_AVX_VNNI=ON -DGGML_OPENMP=ON -DGGML_BACKEND_DL=OFF \
    -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
    -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_SSD_STORE=ON -DLLAMA_AE_VERIFY_BATCH=ON
cmake --build "$build" -j 8 --target llama ggml-base ggml-cpu mtmd llama-server-impl test-hot-experts test-moe-cpu-mr llama-common test-moe-cpu-glu-fused
LD_LIBRARY_PATH="$build/bin:$LD_LIBRARY_PATH" "$build/bin/test-hot-experts"
LD_LIBRARY_PATH="$build/bin:$LD_LIBRARY_PATH" "$build/bin/test-moe-cpu-mr"
LD_LIBRARY_PATH="$build/bin:$LD_LIBRARY_PATH" "$build/bin/test-moe-cpu-glu-fused"
"$compiler/bin/icpx" -std=c++17 -O2 -I "$here/llama/ggml/include" -I "$here/llama/ggml/src" \
    "$here/test-kvhost-split.cpp" -L "$build/bin" -L "$compiler/lib" -shared-intel -Wl,-rpath,"$build/bin:$compiler/lib" \
    -lggml -lggml-base -lggml-cpu -o "$build/bin/test-kvhost-split"
LD_LIBRARY_PATH="$build/bin:$LD_LIBRARY_PATH" GGML_CPU_FA_Q8_TILED=1 GGML_CPU_FA_Q8_GROUPED_DECODE=1 GGML_CPU_FA_F16_GROUPED_DECODE=1 GGML_CPU_FA_F16_FAST_DECODE=1 GGML_META_SHARD_FA_ALLOC=1 "$build/bin/test-kvhost-split"
LD_LIBRARY_PATH="$build/bin:$LD_LIBRARY_PATH" GGML_CPU_FA_Q8_TILED=1 GGML_CPU_FA_Q8_GROUPED_DECODE=1 GGML_CPU_FA_F16_GROUPED_DECODE=1 GGML_CPU_FA_F16_FAST_DECODE=1 GGML_CPU_FA_F16_FAST_V2=1 GGML_META_SHARD_FA_ALLOC=1 "$build/bin/test-kvhost-split"
LD_LIBRARY_PATH="$build/bin:$LD_LIBRARY_PATH" GGML_CPU_FA_Q8_TILED=1 GGML_CPU_FA_Q8_GROUPED_DECODE=1 GGML_CPU_FA_F16_GROUPED_DECODE=1 GGML_CPU_FA_F16_FAST_DECODE=1 GGML_CPU_FA_F16_FAST_V2=1 GGML_META_SHARD_FA_ALLOC=1 GGML_KV_SPLIT_ASYNC_OVERLAP=1 "$build/bin/test-kvhost-split"
common_libs=$(find "$build" -maxdepth 3 \( -name "libllama-common*.so*" -o -name "libllama-common*.a" \) | sort | tr "\n" " ")
echo "Linking test-preset-scoping with: $common_libs"
"$compiler/bin/icpx" -std=c++17 -O2 -I "$here/llama/common" -I "$here/llama/include" -I "$here/llama/ggml/include" -I "$here/llama/vendor" \
    "$here/test-preset-scoping.cpp" -L "$build/bin" -L "$build/common" -L "$compiler/lib" -shared-intel -Wl,-rpath,"$build/bin:$build/common:$compiler/lib" \
    -lllama-common -lllama -lggml -lggml-base -lggml-cpu -lpthread -o "$build/bin/test-preset-scoping"
LD_LIBRARY_PATH="$build/bin:$LD_LIBRARY_PATH" "$build/bin/test-preset-scoping"
"$compiler/bin/icpx" -std=c++17 -O2 -I "$here/llama/ggml/include" -I "$here/llama/ggml/src" \
    "$here/test-hadamard-meta.cpp" -L "$build/bin" -L "$compiler/lib" -shared-intel -Wl,-rpath,"$build/bin:$compiler/lib" \
    -lggml -lggml-base -lggml-cpu -o "$build/bin/test-hadamard-meta"
LD_LIBRARY_PATH="$build/bin:$LD_LIBRARY_PATH" "$build/bin/test-hadamard-meta"
for lib in libllama libllama-common libmtmd libggml-base libggml-cpu; do
    source=$(readlink -f "$build/bin/$lib.so")
    cp "$source" "$out/${source##*/}.next"
    mv "$out/${source##*/}.next" "$out/${source##*/}"
done
source=$(readlink -f "$build/bin/libllama-server-impl.so")
cp "$source" "$out/${source##*/}.next"
mv "$out/${source##*/}.next" "$out/${source##*/}"
ldd "$out/libggml-cpu.so.0.29.0"
sha256sum "$out/"lib*.so*
