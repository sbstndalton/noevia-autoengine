#!/bin/bash
# Build the default engine image from a clean worktree of one master commit (HOST side; run it as an evalq job):
# build-s0.sh inside the oneAPI image (combo tree + SSD sink + SYCL tier + verify batches + hot-expert pin + S0 load
# hooks + IQ4_NL ncols + b50-link S2.1 exchange; llama-server, llama-bench, test-hot-experts, test-backend-ops),
# then libcachectl.so and libb50link.so into the build context, then the image.
#   usage: build-live-image.sh WORKTREE TAG     e.g. build-live-image.sh ~/noevia-work/autoengine-live autoengine-llama:51da580-live
# The worktree needs engine/llama/vendor (git-ignored) and engine/llama/build-ae-rust (engine/build-vbatch-prep.sh).
set -uo pipefail
WT=$(cd "${1:?worktree}" && pwd)
TAG="${2:?image tag}"
NAME=ae-build-live
export CARGO_TARGET_DIR=/srv/noevia-models/cargo-targets/$(basename "$WT")
[ -d "$WT/engine/llama/vendor" ] && [ -f "$WT/engine/llama/build-ae-rust/libverify_batch.a" ] || { echo "worktree not prepared"; exit 1; }
docker rm -f $NAME >/dev/null 2>&1
timeout -k 30 5000 nice -n 10 docker run --rm --name $NAME --network none -e HOME=/tmp --cpus 8 -u 1000:1000 \
  -v "$WT/engine/llama:/src" -v "$WT/engine/build-s0.sh:/build-s0.sh:ro" --entrypoint bash dfd8e9bfdc67 /build-s0.sh
rc=$?
docker rm -f $NAME >/dev/null 2>&1
[ $rc -eq 0 ] || { echo "engine build failed rc $rc"; exit $rc; }
BIN="$WT/engine/llama/build-s0/bin"
bash "$WT/engine/build-cachectl.sh" "$BIN" || exit 1
bash "$WT/engine/build-b50link.sh" "$BIN" || exit 1
nm -D --defined-only "$BIN/libb50link.so" | grep -c ' b50l_xchg_' | xargs echo "b50l_xchg_ symbols:"
DOCKER_BUILDKIT=1 timeout -k 30 1500 nice -n 10 docker build --network none -t "$TAG" \
  -f "$WT/engine/images/llama-ae.Dockerfile" "$BIN/.." || exit 1
docker image inspect "$TAG" --format '{{.Id}} {{.Size}}'
docker run --rm --network none --entrypoint ls "$TAG" -la /app/llama-server /app/test-backend-ops /app/libb50link.so /app/libcachectl.so
