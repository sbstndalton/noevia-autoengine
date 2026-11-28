#!/usr/bin/env bash
# NVMe expert-read throughput (owner 21:20Z, step 1: measure first). Runs on the host (no container), read-only, O_DIRECT.
# Inside evalq (the model drive is shared with model loads). Results: state/nvme-bench.jsonl
set -uo pipefail
B=$HOME/noevia-work/autoengine/rust/nvme-bench/target/release/nvme-bench
D=/srv/noevia-models/candidates/hf-downloads/deepseek-v4-flash/UD-IQ3_XXS
F="$D/DeepSeek-V4-Flash-0731-UD-IQ3_XXS-00002-of-00004.gguf $D/DeepSeek-V4-Flash-0731-UD-IQ3_XXS-00003-of-00004.gguf"
OUT=$HOME/noevia-work/autoengine/state/nvme-bench.jsonl
for size in 2097152 4194304; do
  for mode in ${MODES:-pool uring}; do
    for depth in 4 16 64; do
      r=$(timeout 300 nice -n 10 $B $F --size $size --total 6 --mode $mode --depth $depth 2>&1 | tail -1)
      echo "$r" | tee -a $OUT
    done
  done
done
