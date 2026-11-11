#!/bin/bash
# usage: bench.sh LABEL "DOCKER_ENV_ARGS" "DEVICES(0,1,01)" MODEL_REL [llama-bench args...]
# synthetic llama-bench only; scratch container b50-bench-LABEL, removed on exit
L=$1; ENVA=$2; DEV=$3; M=$4; shift 4
R=$(getent group render | cut -d: -f3); IMG=${IMG:-dfd8e9bfdc67}
case $DEV in 0) DA="--device /dev/dri/renderD128";; 1) DA="--device /dev/dri/renderD129";; *) DA="--device /dev/dri/renderD128 --device /dev/dri/renderD129";; esac
OUT=~/noevia-work/b50-expansion/sweeps/$L.md
date -u +%FT%TZ > $OUT; echo "img=$IMG env=[$ENVA] dev=$DEV model=$M args=$*" >> $OUT
flock -w 7200 ~/noevia-work/b50.lock timeout ${TMO:-1500} docker run --rm --name b50-bench-$L $ENVA $DA --group-add $R -v ${MNT:-/srv/noevia-models/models}:/models:ro --entrypoint /app/llama $IMG bench -m /models/$M "$@" -o md 2>&1 | grep -E "^\| |rror|ailed|abort|out of memory" | grep -v "^| ---" >> $OUT
date -u +%FT%TZ >> $OUT
