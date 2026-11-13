#!/bin/bash
# Runs on the HOST (needs cargo; the oneAPI build image has none). Builds rust/verify-batch (staticlib, release) and
# copies libverify_batch.a + verify_batch.h into engine/llama/build-ae-rust/ (git-ignored), which the
# -DLLAMA_AE_VERIFY_BATCH=ON build (engine/build-vbatch.sh, inside the image) links. Run through ~/bin/devrun.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
crate="$here/../rust/verify-batch"
out="$here/llama/build-ae-rust"
# the host cargo shim (~/bin/cargo) puts targets under /srv/noevia-models/cargo-targets/<repo dir>; be explicit
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/srv/noevia-models/cargo-targets/$(basename "$(git -C "$crate" rev-parse --show-toplevel)")}"
(cd "$crate" && cargo build --release --lib)
mkdir -p "$out"
cp "$CARGO_TARGET_DIR/release/libverify_batch.a" "$out/libverify_batch.a"
cp "$crate/include/verify_batch.h" "$out/verify_batch.h"
ls -la "$out"
