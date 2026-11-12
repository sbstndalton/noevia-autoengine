#!/bin/bash
# usage: djob.sh N  -- run ONLY inside an evalq job. Waits (deadline WAIT_S) for ~/noevia-work/newmodels/TOP2 (one model
# name per line, written by the agent after pass 1), then runs group D for line N with the image that model used in pass 1.
NM=~/noevia-work/newmodels; N=$1; WAIT_S=${WAIT_S:-21600}; t0=$(date +%s)
until [ -s $NM/TOP2 ] && [ "$(wc -l < $NM/TOP2)" -ge 2 ]; do
  [ $(( $(date +%s)-t0 )) -gt $WAIT_S ] && { echo "TOP2 not written after ${WAIT_S}s"; exit 7; }
  echo "$(date -u +%FT%TZ) waiting for TOP2"; sleep 120
done
M=$(sed -n "${N}p" $NM/TOP2); echo "group D for $M"
exec $NM/scripts/nmjob.sh $M D
