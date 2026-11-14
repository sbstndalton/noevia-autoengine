#!/usr/bin/env bash
# b50-ssd li78 Stage 0b (evalq job). s0a showed the root P3 (QLC, DRAM-less) at only ~0.2-1.0 GB/s random reads right
# after a 20 GB write. Check whether that is post-write folding or structural: random reads on long-settled data
# (largest file >30 days old on the root fs, read-only, outside ssd-lab), then the fresh side file again; then a short
# cold replay A/B (part 1 striped, part 2 plain). No part-2 copy until the P3 is shown to keep up.
set -uo pipefail
L=$HOME/noevia-work/ssd-lab; B=$L/bin; R=$L/results
TR=$HOME/noevia-work/autoengine-cache/state/cache/0300-profile/out/trace/trace.bin
guard(){ local now; now=$(date -u +%H%M); (( 10#$now < 840 )) || { echo "$(date -u +%TZ) past 08:40Z: stopping (demo window rule)"; exit 0; }; }
echo "$(date -u +%TZ) start; root free: $(df -BG --output=avail / | tail -1)"
OLD=$(find $HOME -xdev -type f -size +8G -mtime +30 -not -path "$L/*" -printf '%s %p\n' 2>/dev/null | sort -rn | head -1 | cut -d' ' -f2-)
echo "settled P3 file: ${OLD:-none} $(stat -c '%s bytes, mtime %y' "$OLD" 2>/dev/null)"
guard
if [ -n "$OLD" ]; then
  $B/ssd-matrix --disk p3old="$OLD" --modes uring --sizes 131072,524288,1048576 --depths 1,4,16,32,64 --secs 3 --tag s0b-p3-settled --out $R/s0b.jsonl
fi
guard
$B/ssd-matrix --disk p3new=$L/fn-iq3-1.side --modes uring --sizes 131072,524288,1048576 --depths 1,4,16,32,64 --secs 3 --tag s0b-p3-fresh --out $R/s0b.jsonl
guard
$B/trace-replay --trace $TR --experts $L/fn-iq3-experts.json --stripe $L/fn-iq3-1.stripe --tokens 120 --skip 400 --budget-gb 0 \
  --modes plain,striped,plain,striped --tag s0b-replay --out $R/replay.jsonl
echo "$(date -u +%TZ) done"
