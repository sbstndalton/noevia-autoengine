#!/bin/bash
# Runs on the HOST (needs cargo; the oneAPI build image has none). Builds rust/verify-batch and rust/prompt-spill
# (staticlibs, release) and copies libverify_batch.a + verify_batch.h + libprompt_spill.a + prompt_spill.h into
# engine/llama/build-ae-rust/ (git-ignored), which the -DLLAMA_AE_VERIFY_BATCH=ON / -DLLAMA_AE_PROMPT_SPILL=ON build (engine/build-vbatch.sh, inside the image) links. Run through ~/bin/devrun.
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
# autoengine (council r3 item 6): rust/prompt-spill for -DLLAMA_AE_PROMPT_SPILL=ON (the prompt cache disk tier)
spill="$here/../rust/prompt-spill"
(cd "$spill" && cargo build --release --lib)
cp "$CARGO_TARGET_DIR/release/libprompt_spill.a" "$out/libprompt_spill.a"
cp "$spill/include/prompt_spill.h" "$out/prompt_spill.h"
ls -la "$out"
