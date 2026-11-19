#!/bin/bash
# Expert tiers (research/EXPERT-TIERS.md): build ONLY libllama.so of this tree with g++ on the N5 builder (n5run; no
# oneAPI there) for a copy-only image layer over autoengine-llama:5f60181-master (engine/images/xtier.Dockerfile), plus
# the model-free CPU test test-hot-experts (two-pass, three-pass, re-rank planner). Same libllama switches as
# build-kvhot-lib.sh; ggml in the image stays the image own.
#   cd engine && n5run --timeout 2400 -- bash build-xtier-lib.sh      -> ../out/libllama.so.0, test output
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
[ -f "$here/llama/build-ae-rust/libverify_batch.a" ] || { echo "prepare llama/build-ae-rust first"; exit 1; }
B=/tmp/xtier-build
cmake -S "$here/llama" -B $B -DGGML_SYCL=OFF -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=OFF -DLLAMA_BUILD_TESTS=ON \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF \
  -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release -DLLAMA_SSD_STORE=ON -DLLAMA_AE_VERIFY_BATCH=ON > /tmp/xtier-cfg.log 2>&1 \
  || { tail -40 /tmp/xtier-cfg.log; exit 1; }
cmake --build $B -j 8 --target llama test-hot-experts 2>&1 | grep -E "error|warning: .*(hot-experts|llama-graph|llama-context)|Linking" | head -60 || true
mkdir -p "$here/../out"
so=$(find $B -name "libllama.so.0.*" | head -1)
cp -L "$so" "$here/../out/libllama.so.0"
ls -la "$here/../out"
nm -D --undefined-only "$here/../out/libllama.so.0" | awk "{print \$2}" | sort > "$here/../out/undef.txt"
echo "== test-hot-experts"
t=$(find $B -name test-hot-experts -type f | head -1)
"$t" 2>&1 | tail -80
