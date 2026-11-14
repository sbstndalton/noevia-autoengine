#!/bin/bash
# Freeze acceptance (lead 01:18Z): ONE evalq job, est <= 40 min, on the frozen-image candidate.
#  1. test-backend-ops on SYCL0: MUL_MAT (iq4_nl, the new default-on ncols path) and MUL_MAT_ID, 600 s each
#  2. 27B: ae iter-run 048a-live-27b (041a + IQ4NL_NCOLS=1 + B50LINK=2): ae-speed v1 short / @4K / prefill, smoke, G2
#  3. Flash-Next: drop the GGUF's page cache (fadvise, no sudo), cachectl prewarm, ae iter-run 048b-live-flashnext (50g)
# Results: state/accept-live/ (tbo logs, summary.txt) + the two steps' ITERATIONS rows.
#   usage: accept_live.sh IMAGE
set -uo pipefail
IMG="${1:?image}"
AE=$(cd "$(dirname "$0")/.." && pwd)
OUT="$AE/state/accept-live"
mkdir -p "$OUT"
: > "$OUT/summary.txt"
CACHECTL=/home/sebastian/noevia-work/agents/b50-opus-s0-files/cachectl
FN=/srv/noevia-models/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
RANK=$AE/state/hotx/flashnext-0300-hot.tsv

for p in "MUL_MAT iq4_nl" "MUL_MAT_ID"; do
  set -- $p
  tag="$1${2:+-$2}"
  docker rm -f ae-tbo >/dev/null 2>&1
  timeout -k 10 600 docker run --rm --name ae-tbo --device /dev/dri/renderD128 --device /dev/dri/renderD129 \
    --group-add 993 --network none --entrypoint /app/test-backend-ops "$IMG" -o "$1" -b SYCL0 ${2:+-p $2} \
    > "$OUT/tbo-$tag.log" 2>&1
  rc=$?
  echo "test-backend-ops $tag rc=$rc $(grep -c ' OK' "$OUT/tbo-$tag.log") OK $(grep -c 'FAIL' "$OUT/tbo-$tag.log") FAIL" | tee -a "$OUT/summary.txt"
done
docker rm -f ae-tbo >/dev/null 2>&1

cd "$AE" || exit 1
python3 -m ae.cli iter-run 048a-live-27b > "$OUT/048a.json" 2>&1; echo "048a rc=$?" | tee -a "$OUT/summary.txt"

"$CACHECTL" drop --gguf "$FN" > "$OUT/drop.txt" 2>&1 || echo "drop rc=$? (continuing)" | tee -a "$OUT/summary.txt"
timeout 600 "$CACHECTL" prewarm --gguf "$FN" --rank "$RANK" --n-cpu-moe 42 > "$OUT/prewarm.txt" 2>&1
echo "prewarm rc=$? $(tail -1 "$OUT/prewarm.txt")" | tee -a "$OUT/summary.txt"
python3 -m ae.cli iter-run 048b-live-flashnext > "$OUT/048b.json" 2>&1; echo "048b rc=$?" | tee -a "$OUT/summary.txt"
"$CACHECTL" residency --gguf "$FN" --n-cpu-moe 42 > "$OUT/residency-after.txt" 2>&1
grep -c FAIL "$OUT"/tbo-*.log | grep -v ':0$' && { echo "test-backend-ops FAIL" | tee -a "$OUT/summary.txt"; exit 4; }
exit 0
