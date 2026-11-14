#!/usr/bin/env bash
# b50-ssd li78 Stage 0c (evalq job): the P3 reads only ~1 GB/s random, so a 4:3 stripe is capped at ~2.2 GB/s (s0a/s0b).
# Best case: match the share to the speeds (5:1, P3 holds 1/6 of units). Replace the 4:3 side file (own file) with a
# 5:1 one, byte gate, uring A/B at expert sizes, cold replay ABAB.
set -uo pipefail
L=$HOME/noevia-work/ssd-lab; B=$L/bin; R=$L/results
SRC=/srv/noevia-models/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
TR=$HOME/noevia-work/ssd-lab/traces/flashnext-0300-trace.bin
guard(){ local now; now=$(date -u +%H%M); (( 10#$now < 840 )) || { echo "$(date -u +%TZ) past 08:40Z: stopping (demo window rule)"; exit 0; }; }
echo "$(date -u +%TZ) start; root free: $(df -BG --output=avail / | tail -1)"
guard
rm -f $L/fn-iq3-1.stripe $L/fn-iq3-1.side
[ -f $L/fn-iq3-1-r51.stripe ] || $B/stripe-copy "$SRC" $L/fn-iq3-1-r51.side $L/fn-iq3-1-r51.stripe --unit 131072 --ratio 5:1 --max-mbps 1200 || exit 1
echo "$(date -u +%TZ) copy done; root free: $(df -BG --output=avail / | tail -1)"
guard
$B/stripe-verify $L/fn-iq3-1-r51.stripe --samples 1500 | tee -a $R/verify.jsonl || exit 1
guard
$B/ssd-matrix --stripe $L/fn-iq3-1-r51.stripe --modes uring --sizes 524288,1048576 --depths 4,8,16,32 --secs 3 --tag s0c-r51 --out $R/s0c.jsonl
guard
$B/trace-replay --trace $TR --experts $L/fn-iq3-experts.json --stripe $L/fn-iq3-1-r51.stripe --tokens 120 --skip 400 --budget-gb 0 \
  --modes plain,striped,plain,striped --tag s0c-replay-r51 --out $R/replay.jsonl
echo "$(date -u +%TZ) done"
