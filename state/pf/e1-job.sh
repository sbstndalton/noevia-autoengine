#!/bin/bash
# b50-prefetch E1 (ONE evalq job, ~30 min, lead-approved 09:57Z): Flash-Next run-to-run noise vs oneDNN on the live
# image and the 50g ncm42 config: fn-rep (DNN on, G2 repeated in the same server), fn-dnn0 + fn-dnn0-2
# (GGML_SYCL_ENABLE_DNN=0, across launches, one with the same-server repeat); each with a ~3.6K-token prefill probe.
set -uo pipefail
WT=/home/sebastian/noevia-work/autoengine-prefetch
cd "$WT" || exit 1
mkdir -p state/pf/e1
echo "e1: start $(date -u +%FT%TZ) load $(cut -d' ' -f1 /proc/loadavg)"
python3 -u tools/demo_quality.py run --arms e1 --out "$WT/state/pf/e1" 2>&1 | tee state/pf/e1/run.log | grep --line-buffered -v "^ *[\[{}\]]"
rc=${PIPESTATUS[0]}
python3 tools/pf_e1.py "$WT/state/pf/e1" | tail -60
docker rm -f ae-run >/dev/null 2>&1
echo "e1: done rc=$rc load $(cut -d' ' -f1 /proc/loadavg) $(date -u +%FT%TZ)"
exit $rc
