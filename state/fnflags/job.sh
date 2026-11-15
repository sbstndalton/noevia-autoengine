#!/bin/bash
# evalq job body: bash state/fnflags/job.sh SPEC   (council r1 item 1, Flash-Next flags sweep)
set -uo pipefail
WT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$WT" || exit 1
python3 state/fnflags/fnsweep.py "state/fnflags/$1.json"
