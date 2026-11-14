#!/bin/bash
# b50-prefetch pf1r (ONE evalq job, ~45 min): pf1 re-run on a quiet host. pf1 (0529) was noisy: host load 10-25 from
# builds outside evalq, C1 cache-unstable. Same image (f136898-pf, already built), same two steps; before every run
# wait (<= 7 min) for the 1-min load average < 6 and log it; any run still above 6 is reported as noisy.
set -uo pipefail
WT=/home/sebastian/noevia-work/autoengine-prefetch
cd "$WT" || exit 1
IMG=autoengine-llama:f136898-pf
docker image inspect "$IMG" >/dev/null 2>&1 || { echo "pf1r: $IMG missing (rebuild with master's build-live-image.sh)"; exit 1; }
export PF_ABAB_STEP=pf1r-flashnext-ssd-hint-abab
PRE='timeout 420 bash -c "until [ \$(cut -d. -f1 /proc/loadavg) -lt 6 ]; do sleep 15; done"; echo "load $(cat /proc/loadavg)"'
python3 -m ae.cli iter-abab pf1a-flashnext-ssd-hint-on pf1b-flashnext-ssd-hint-off --step $PF_ABAB_STEP --metric tg_4k --pre "$PRE" || exit 1
python3 -m ae.cli iter-abab pf1a-flashnext-ssd-hint-on pf1b-flashnext-ssd-hint-off --step $PF_ABAB_STEP --metric tg_4k --run
rc=$?
python3 tools/pf_abab.py report > "$WT/state/pf/pf1r-report.txt" 2>&1
tail -40 "$WT/state/pf/pf1r-report.txt"
docker rm -f ae-run >/dev/null 2>&1
echo "pf1r: done rc=$rc ($(date -u +%FT%TZ))"
exit $rc
