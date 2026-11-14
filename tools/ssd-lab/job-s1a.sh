#!/usr/bin/env bash
# b50-ssd li78 Stage 1a (evalq job): io_uring in a TEST container only (names b50-ssd-s1-*), custom seccomp
# (Docker default + io_uring_setup/enter/register). Read-only mounts. Never touches noevia-* containers.
set -uo pipefail
L=$HOME/noevia-work/ssd-lab; R=$L/results
D=/srv/noevia-models/candidates/hf-downloads/qwen3.8-flash-next-iq3xxs/IQ3_XXS
F1=Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
guard(){ local now; now=$(date -u +%H%M); (( 10#$now < 840 )) || { echo "$(date -u +%TZ) past 08:40Z: stopping (demo window rule)"; exit 0; }; }
IMG=eval-sandbox:1
run(){ local name=$1; shift; docker run --rm --name $name --network none -u 1000:1000 --entrypoint /b/ssd-matrix-static \
  -v $L/bin:/b:ro -v $D:/m:ro -v $L:/lab:ro "$@"; }
M="--disk p310=/m/$F1 --disk p3=/lab/fn-iq3-1.side"
guard
echo "== default seccomp (expect io_uring refused)"
run b50-ssd-s1-default $M --modes uring --sizes 524288 --depths 8 --secs 1 2>&1 | tail -2
echo "== custom seccomp b50-io_uring.json"
guard
run b50-ssd-s1-uring --security-opt seccomp=$L/seccomp/b50-io_uring.json $M --concurrent --modes pool,uring \
  --sizes 131072,524288,1048576 --depths 4,16,32 --secs 3 --tag s1a-container > $R/s1a-container.jsonl; grep -c gbs $R/s1a-container.jsonl
guard
echo "== host, same matrix"
$L/bin/ssd-matrix --disk p310=$D/$F1 --disk p3=$L/fn-iq3-1.side --concurrent --modes pool,uring --sizes 131072,524288,1048576 \
  --depths 4,16,32 --secs 3 --tag s1a-host --out $R/s1a-host.jsonl | grep -c gbs
echo "$(date -u +%TZ) done"
