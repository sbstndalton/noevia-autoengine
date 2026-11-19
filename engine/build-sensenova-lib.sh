#!/bin/bash
# SenseNova Loop arch (sensenova_loop, port of OpenSenseNova/llama.cpp 24ea7bb): build ONLY libllama.so of this tree with g++ on the N5 builder (n5run; no oneAPI there) and
# drop it into a copy of autoengine-llama:5f60181-master (engine/images/sensenova.Dockerfile). Same sources and the same
# libllama compile switches as build-s0.sh (LLAMA_SSD_STORE, LLAMA_AE_VERIFY_BATCH); ggml stays the image's own.
#   cd engine && n5run --pull --timeout 1800 -- bash build-sensenova-lib.sh      -> ../out/libllama.so.0
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# llama/build-ae-rust/libverify_batch.a is copied from an engine worktree built at the same rust/verify-batch commit
# (2d20622a): the builder's cargo slots are shared with the port, so no cargo run here.
[ -f "$here/llama/build-ae-rust/libverify_batch.a" ] || { echo "prepare llama/build-ae-rust first"; exit 1; }
B=/tmp/sensenova-build
cmake -S "$here/llama" -B $B -DGGML_SYCL=OFF -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF \
  -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release -DLLAMA_SSD_STORE=ON -DLLAMA_AE_VERIFY_BATCH=ON > /tmp/sensenova-cfg.log 2>&1 \
  || { tail -40 /tmp/sensenova-cfg.log; exit 1; }
cmake --build $B -j 8 --target llama 2>&1 | { grep -E "error|Linking" || true; } | head -30
mkdir -p "$here/../out"
so=$(find $B -name 'libllama.so.0.*' | head -1)
cp -L "$so" "$here/../out/libllama.so.0"
ls -la "$here/../out"
nm -D --defined-only "$here/../out/libllama.so.0" | wc -l
nm -D --undefined-only "$here/../out/libllama.so.0" | awk '{print $2}' | sort > "$here/../out/undef.txt"
nm -D --defined-only "$here/../out/libllama.so.0" | awk '{print $3}' | sort > "$here/../out/def.txt"
