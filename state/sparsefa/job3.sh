#!/bin/bash
# evalq job body (r1-sparsefa item 7 ship check): s2 = off / fa1 / mr4 interleaved x 2 at 64K (needles + 512-token decode)
set -uo pipefail
WT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$WT" && python3 state/sparsefa/sfsweep.py state/sparsefa/s2.json
