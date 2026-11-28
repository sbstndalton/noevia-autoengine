#!/bin/bash
# usage: bench.sh LABEL "DOCKER_ENV_ARGS" "DEVICES(0,1,01)" MODEL_REL [llama-bench args...]
# synthetic llama-bench only; scratch container b50-bench-LABEL, removed (and the removal verified) before
# the b50 lock is released. Takes the lock itself unless EVALQ_LOCK_HELD=1 (an evalq job already holds it;
# a nested flock on the same file would wait on our own parent for 2 h).
L=$1; ENVA=$2; DEV=$3; M=$4; shift 4
. "$(dirname "$0")/bwguard.sh"
R=$(getent group render | cut -d: -f3); IMG=${IMG:-dfd8e9bfdc67}; TMO=${TMO:-1500}; NAME=b50-bench-$L
case $DEV in 0) DA="--device /dev/dri/renderD128";; 1) DA="--device /dev/dri/renderD129";; *) DA="--device /dev/dri/renderD128 --device /dev/dri/renderD129";; esac
H=${B50_HOME:-$HOME/noevia-work/b50-expansion}; OUT=$H/sweeps/$L.md
date -u +%FT%TZ > $OUT; echo "img=$IMG env=[$ENVA] dev=$DEV model=$M args=$*" >> $OUT
if [ "${EVALQ_LOCK_HELD:-0}" != 1 ]; then
  exec 8>>"${B50_LOCK:-$HOME/noevia-work/b50.lock}"
  flock -w 7200 8 || { echo "LOCK BUSY 7200s" >> $OUT; exit 1; }
fi
# checked after the lock wait: the wait itself can run into the window
if bw_overlaps $(( TMO / 60 + 2 )); then echo "BACKUP WINDOW (${BW_START:-0800}-${BW_END:-0830} UTC within $(( TMO / 60 + 2 )) min), refusing" >> $OUT; exit 1; fi
rm_wait $NAME || exit 1
trap 'rm_wait $NAME' EXIT; trap 'exit 143' TERM INT HUP
# --init: llama-bench as PID 1 ignores SIGTERM, so the docker CLI's forwarded signal did nothing and the
# container (and the lock) hung on; -k: SIGKILL the CLI if it still has not exited 30 s after SIGTERM.
timeout -k 30 $TMO docker run --rm --init --name $NAME $ENVA $DA --group-add $R -v ${MNT:-/srv/noevia-models/models}:/models:ro --entrypoint /app/llama $IMG bench -m /models/$M "$@" -o md 2>&1 | grep -E "^\| |rror|ailed|abort|out of memory" | grep -v "^| ---" >> $OUT
rc=${PIPESTATUS[0]}; [ $rc = 124 ] || [ $rc = 137 ] && echo "TIMEOUT ${TMO}s" >> $OUT
rm_wait $NAME
date -u +%FT%TZ >> $OUT
