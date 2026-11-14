#!/bin/bash
# evalq job body (r5-gpulayers, council r5 item 6): glsweep SPEC (C1 ABAB frozen vs cell, or the fit128k cell)
#   usage: job.sh SPEC
set -uo pipefail
WT=$(cd "$(dirname "$0")/../.." && pwd)
SPEC=${1:?spec}
cd "$WT" && python3 state/gpulayers/glsweep.py "state/gpulayers/$SPEC.json"
