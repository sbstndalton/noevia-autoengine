#!/bin/bash
# evalq job body: bash state/sparsefa/job.sh SPEC   (council r1 item 7, r1-sparsefa)
set -uo pipefail
WT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$WT" || exit 1
python3 state/sparsefa/sfsweep.py "state/sparsefa/$1.json"
