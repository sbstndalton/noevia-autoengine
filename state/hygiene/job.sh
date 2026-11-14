#!/bin/bash
# evalq job body (r2-hygiene, council r2 item 2): Flash-Next AE_LOAD_HYGIENE 0 vs 1, C1 ABAB (state/hygiene/SPEC.json).
#   usage: job.sh SPEC
set -uo pipefail
docker image inspect autoengine-llama:f24220c-hygiene >/dev/null 2>&1 || { echo "image autoengine-llama:f24220c-hygiene missing"; exit 1; }
WT=$(cd "$(dirname "$0")/../.." && pwd)
SPEC=${1:?spec}
cd "$WT" && timeout -k 30 3900 python3 state/hygiene/hysweep.py "state/hygiene/$SPEC.json"
