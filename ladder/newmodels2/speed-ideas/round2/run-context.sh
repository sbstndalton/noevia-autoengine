#!/bin/bash
set -euo pipefail
[[ ${EVALQ_LOCK_HELD:-0} == 1 ]]
now=$((10#$(date -u +%H%M)))
if (( now >= 905 && now < 925 )); then exit 75; fi
conf=${1:?selected Flash-Next conf}
[[ $conf =~ ^ladder-speed2-flash-[a-z0-9-]+$ ]]
root=$HOME/noevia-work/agents/newmodels2
[[ -s $root/speed-ideas/round2/results/$conf/smoke-passed ]] || exit 91
exec bash "$root/ladder/run-step.sh" ctx "$conf" 131072

