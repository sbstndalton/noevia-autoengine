#!/bin/bash
# b50-prefetch pf1 (ONE evalq job, after 13:10Z): build the image from this worktree, then the router-hint prefetch
# ABAB on the 040a SSD-tier Flash-Next config: A = GGML_AE_PREFETCH unset (today), B = GGML_AE_PREFETCH=0 (no decode
# hint, no next-layer router kernels). Cold = the tier warm-up's own decode (tg_tier_warmup), warm = ae-speed v1.
# Then tools/pf_abab.py report (verdict, A1-A2 floor vs A-B top-1, smoke, sink prefetch stats per run).
set -uo pipefail
WT=/home/sebastian/noevia-work/autoengine-prefetch
cd "$WT" || exit 1
SHA=$(git rev-parse --short HEAD)
IMG=autoengine-llama:$SHA-pf
echo "pf1: image $IMG ($(date -u +%FT%TZ))"
if ! docker image inspect "$IMG" >/dev/null 2>&1; then
  bash "$WT/engine/build-live-image.sh" "$WT" "$IMG" || { echo "pf1: image build failed"; exit 1; }
fi
python3 tools/pf_abab.py plan "$IMG" || exit 1
python3 -m ae.cli iter-abab pf1a-flashnext-ssd-hint-on pf1b-flashnext-ssd-hint-off --step pf1-flashnext-ssd-hint-abab --metric tg_4k || exit 1
python3 -m ae.cli iter-abab pf1a-flashnext-ssd-hint-on pf1b-flashnext-ssd-hint-off --step pf1-flashnext-ssd-hint-abab --metric tg_4k --run
rc=$?
python3 tools/pf_abab.py report > "$WT/state/pf/pf1-report.txt" 2>&1
tail -60 "$WT/state/pf/pf1-report.txt"
docker rm -f ae-run >/dev/null 2>&1
echo "pf1: done rc=$rc ($(date -u +%FT%TZ))"
exit $rc
