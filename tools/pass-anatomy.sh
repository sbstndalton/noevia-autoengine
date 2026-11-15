#!/usr/bin/env bash
# Council r5 item 5: 27B pass anatomy without per-op sync (from tools/moe-profile.sh). VTune xpu-offload on the live
# server path: llama-server with the 27B measured_best env + frozen flags on the master image (rules.json
# images.ae-llama-master; VTune 2026.4 is in that image), collection started paused and resumed only for one cached
# 256-token decode request at 3.6K and at 32K. Run ONLY inside an evalq job (b50.lock). Container ae-pa27 (exact name),
# removed on exit. Then: tools/pass_anatomy.py report OUT > the tables of research/R5-PASS-ANATOMY.md.
set -uo pipefail
OUT=${1:-$HOME/noevia-work/agents/r1-flagsweep-27b-runs/anatomy}; CTX=${2:-4k,32k}
cd "$(dirname "$0")/.."
trap 'docker rm -f ae-pa27 ae-pa27-rep >/dev/null 2>&1' EXIT
mkdir -p "$OUT"
python3 tools/pass_anatomy.py run "$OUT" "$CTX"
python3 tools/pass_anatomy.py report "$OUT" > "$OUT/report.md"
echo done
