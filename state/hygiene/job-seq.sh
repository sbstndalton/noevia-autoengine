#!/bin/bash
# evalq job body (r2-hygiene, council r2 item 2 (b)+(c)): 27B -> Flash-Next switch sequence, AE_LOAD_HYGIENE 0 vs 1.
set -uo pipefail
docker image inspect autoengine-llama:f24220c-hygiene >/dev/null 2>&1 || { echo "image autoengine-llama:f24220c-hygiene missing"; exit 1; }
WT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$WT" && timeout -k 30 3900 python3 state/hygiene/seq.py state/hygiene/seq.json
