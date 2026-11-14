#!/usr/bin/env bash
# b50-ssd li78 Stage 0a (evalq job, holds the B50 lock): side file for Flash-Next IQ3 part 1 on the root P3 (4:3, 128 KiB),
# byte gate, then the raw + concurrent + striped matrix. Read-only on /srv/noevia-models; writes only under ssd-lab.
set -uo pipefail
L=$HOME/noevia-work/ssd-lab; B=$L/bin; R=$L/results
SRC=/srv/noevia-models/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
guard(){ local now; now=$(date -u +%H%M); (( 10#$now < 840 )) || { echo "$(date -u +%TZ) past 08:40Z: stopping (demo window rule)"; exit 0; }; }
echo "$(date -u +%TZ) start; root free: $(df -BG --output=avail / | tail -1)"
guard
[ -f $L/fn-iq3-1.stripe ] || $B/stripe-copy "$SRC" $L/fn-iq3-1.side $L/fn-iq3-1.stripe --unit 131072 --ratio 4:3 --max-mbps 1200 || exit 1
echo "$(date -u +%TZ) copy done; root free: $(df -BG --output=avail / | tail -1)"
guard
$B/stripe-verify $L/fn-iq3-1.stripe --samples 3000 | tee -a $R/verify.jsonl || exit 1
guard
$B/ssd-matrix --disk p310="$SRC" --disk p3=$L/fn-iq3-1.side --concurrent --stripe $L/fn-iq3-1.stripe --secs 2.5 --tag s0a --out $R/s0a.jsonl
echo "$(date -u +%TZ) done"
