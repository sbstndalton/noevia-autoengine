#!/bin/bash
set -euo pipefail
W=$HOME/noevia-work
SRC=$W/wt/speed-ideas/tools/b50-gemv-bench.py
IMG=autoengine-llama:5f60181-master
DIR=$W/agents/newmodels2/speed-ideas/results/gemv-first
[[ ${EVALQ_LOCK_HELD:-0} == 1 ]]
now=$((10#$(date -u +%H%M)))
if (( now >= 858 && now < 930 )); then exit 75; fi
lslocks -o COMMAND,PATH --noheadings | awk -v path="$W/b50.lock" '$1 == "evalq" && $2 == path { held=1 } END { exit !held }'
if docker ps --format '{{.Names}}' | grep -qx noevia-inference-llama-sycl-1; then exit 90; fi
mkdir -p "$(dirname "$DIR")"
mkdir "$DIR"
render=$(getent group render | cut -d: -f3)

arm() {
    local id=$1 opt=$2
    shift 2
    echo "GEMV $id opt=$opt $*"
    docker run --name "eval-speed-gemv-$id" --network none --device /dev/dri/renderD129 \
        --group-add "$render" -e GGML_SYCL_ENABLE_OPT="$opt" -v "$SRC:/bench.py:ro" \
        --entrypoint /usr/bin/python3 "$IMG" -B /bench.py "$@" \
        2>"$DIR/$id.stderr" | tee "$DIR/$id.jsonl"
}

arm smoke 1 --rows 256 --samples 3 q4_k q8_0 q6_k
for spec in a:0 b:1 c:1 d:0; do
    IFS=: read -r id opt <<< "$spec"
    arm "$id" "$opt" q4_k q8_0
    sleep 5
done
for spec in early-a late-a late-b early-b; do
    args=()
    [[ $spec != late-* ]] || args+=(--late)
    arm "$spec" 1 --rows 124160 --ballast-mib 7000 "${args[@]}" q6_k
    sleep 5
done
