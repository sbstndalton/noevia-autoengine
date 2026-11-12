#!/bin/bash
# usage: draftspeed.sh MODEL... -- run ONLY inside an evalq job. Speed-only: speed4k without and with the conf's DRAFT, then
# draftcmp.py (acceptance + greedy-output identity). Image = runs/MODEL/image.txt if present, else newmodels/IMAGE.
NM=~/noevia-work/newmodels; cd ~/noevia-work/evals
for M in "$@"; do
  IMG=$(head -1 $NM/runs/$M/image.txt 2>/dev/null | grep -v FAILED || cat $NM/IMAGE); export IMG; mkdir -p $NM/runs/$M; echo $IMG > $NM/runs/$M/image.txt
  DRAFT=$(sed -n 's/^DRAFT="\(.*\)"$/\1/p' models/$M.conf)
  $NM/scripts/speed4k.sh $M; echo "$M base rc=$?"
  XEXTRA="$DRAFT" OUTSUF=/draft $NM/scripts/speed4k.sh $M; echo "$M draft rc=$? [$DRAFT]"
  python3 $NM/scripts/draftcmp.py $M || true
done
