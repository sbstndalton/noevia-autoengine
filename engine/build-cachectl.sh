#!/bin/bash
# Build rust/cachectl (libcachectl.so for the engine's AE_RAM_EXPERTS hook + the cachectl CLI) and copy the .so into
# the image build context (`COPY bin/ /app/` ships it as /app/libcachectl.so). Runs on the host (cargo via devrun).
#   usage: build-cachectl.sh DEST_BIN_DIR
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CRATE="$HERE/../rust/cachectl"
DEST="${1:?dest bin dir}"
ROOT=$(git -C "$HERE" rev-parse --show-toplevel 2>/dev/null || dirname "$HERE")
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/srv/noevia-models/cargo-targets/$(basename "$ROOT")}"
( cd "$CRATE" && ~/bin/devrun cargo test --release --offline && ~/bin/devrun cargo build --release --offline ) || { echo "cargo failed"; exit 1; }
mkdir -p "$DEST"
cp -f "$CARGO_TARGET_DIR/release/libcachectl.so" "$DEST/libcachectl.so"
nm -D "$DEST/libcachectl.so" | grep -q ae_cachectl_ram_cache && echo "copied libcachectl.so -> $DEST (ae_cachectl_ram_cache exported)"
