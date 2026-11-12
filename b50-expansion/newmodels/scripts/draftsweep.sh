#!/bin/bash
# usage: draftsweep.sh MODEL TAG "XEXTRA" [TAG "XEXTRA"]...  -- run ONLY inside an evalq job. Speed-only draft variants (b50-sonnet, lead 18:47Z).
# Baseline = existing runs/MODEL/speed.json; each variant runs speed4k.sh with XEXTRA into runs/MODEL/draft-TAG/ + draftcmp.py compare.json.
NM=~/noevia-work/newmodels; cd ~/noevia-work/evals; M=$1; shift
IMG=$(head -1 $NM/runs/$M/image.txt 2>/dev/null | grep -v FAILED || cat $NM/IMAGE); export IMG
while [ $# -ge 2 ]; do
  TAG=$1; X=$2; shift 2
  XEXTRA="$X" OUTSUF=/draft-$TAG $NM/scripts/speed4k.sh $M; echo "$M $TAG rc=$? [$X]"
  python3 $NM/scripts/draftcmp.py $M draft-$TAG || true
done
