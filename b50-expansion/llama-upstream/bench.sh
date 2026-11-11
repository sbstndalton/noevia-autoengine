#!/bin/bash
# copy of b50-expansion/bench.sh WITHOUT its own flock: run it only through evalq (which holds b50.lock).
# usage: IMG=.. [MNT=..] [TMO=..] bench.sh LABEL "DOCKER_ENV_ARGS" "DEVICES(0,1,01)" MODEL_REL [llama-bench args...]
L=$1; ENVA=$2; DEV=$3; M=$4; shift 4
R=$(getent group render | cut -d: -f3); IMG=${IMG:-dfd8e9bfdc67}
docker image inspect $IMG >/dev/null 2>&1 || { echo "image $IMG missing"; exit 3; }
case $DEV in 0) DA="--device /dev/dri/renderD128";; 1) DA="--device /dev/dri/renderD129";; *) DA="--device /dev/dri/renderD128 --device /dev/dri/renderD129";; esac
OUT=~/noevia-work/llama-upstream/sweeps/$L.md
date -u +%FT%TZ > $OUT; echo "img=$IMG env=[$ENVA] dev=$DEV model=$M args=$*" >> $OUT
C=b50-up-bench-$L; docker rm -f $C >/dev/null 2>&1
timeout -k 30 ${TMO:-1500} docker run --rm --name $C --network none $ENVA $DA --group-add $R -v ${MNT:-/srv/noevia-models/models}:/models:ro --entrypoint /app/llama $IMG bench -m /models/$M "$@" -o md 2>&1 | tee ~/noevia-work/llama-upstream/logs/$L.raw /dev/stderr | grep -E "^\| |rror|ailed|abort|out of memory" | grep -v "^| ---" >> $OUT
date -u +%FT%TZ >> $OUT
docker rm -f $C >/dev/null 2>&1; true
