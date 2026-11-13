#!/bin/bash
# Build the b50-link ring library (libb50link.so, step-2e SSD->pinned->GPU upload ring, ring-only default
# build) and drop it into the image build context so the Dockerfile's `COPY bin/ /app/` ships it; the SSD
# tier dlopens /app/libb50link.so when GGML_SYCL_B50LINK_RING=1.
#   usage: build-b50link.sh [DEST_BIN_DIR]   (default engine/llama/build-vbatch/bin)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CRATE="$HERE/../rust/b50-link"
DEST="${1:-$HERE/llama/build-vbatch/bin}"
( cd "$CRATE" && ~/bin/devrun cargo build --release --offline ) || { echo "cargo build failed"; exit 1; }
# locate the built cdylib (the ~/bin/cargo shim may redirect CARGO_TARGET_DIR to /srv/noevia-models/cargo-targets/<root>)
# only this checkout's own target dirs (another branch's build could carry the opt-in trace/relay features)
ROOT=$(git -C "$HERE" rev-parse --show-toplevel 2>/dev/null || dirname "$HERE")
SO=$(find "${CARGO_TARGET_DIR:-$CRATE/target}" "/srv/noevia-models/cargo-targets/$(basename "$ROOT")" -name libb50link.so \
     -path '*/release/*' 2>/dev/null | xargs -r ls -t 2>/dev/null | head -1)
[ -n "$SO" ] || { echo "libb50link.so not found after build"; exit 1; }
mkdir -p "$DEST"
cp -f "$SO" "$DEST/libb50link.so"
echo "copied $SO -> $DEST/libb50link.so"
nm -D "$DEST/libb50link.so" | grep -oE 'b50l_ring_[a-z_]+' | sort | tr '\n' ' '; echo
