#!/bin/bash
# usage: nmjob.sh MODEL [GROUP]   -- run ONLY inside an evalq job (evalq holds ~/noevia-work/b50.lock)
# Pass 1 for one new model (GROUP defaults to P1): wait for its verified download, then speed4k.sh (smoke + 4K speed
# from /metrics of the second request) with the image in ~/noevia-work/newmodels/IMAGE; if the server fails to load,
# one fix: retry once with the other image. Then bin/run-model.sh MODEL GROUP pass1 with the image that worked.
# The image used is recorded in ~/noevia-work/newmodels/runs/MODEL/image.txt.
set -uo pipefail
NM=~/noevia-work/newmodels; EV=~/noevia-work/evals; cd $EV
MODEL=$1; GROUP=${2:-P1}; WAIT_S=${WAIT_S:-14400}
COMBO=llama-sycl:459ab1cd-combo-b50
IMG=${IMG_FORCE:-$(cat $NM/IMAGE 2>/dev/null)}; [ -n "$IMG" ] || { echo "no IMAGE decided yet"; exit 7; }
GGUF=$(sed -n 's/^GGUF=//p' models/$MODEL.conf); NSH=$(echo "$GGUF" | sed -n 's/.*-of-0*\([0-9]*\)\.gguf$/\1/p'); NSH=${NSH:-1}
done_ok(){ grep -q "^ALLDONE $MODEL\$" $NM/logs/dl.log && return 0
  [ "$(grep -c "^DONE $MODEL " $NM/logs/dl.log)" -ge "$NSH" ] && [ -f "/srv/noevia-models/$GGUF" ]; }
t0=$(date +%s)
until done_ok; do
  [ $(( $(date +%s)-t0 )) -gt $WAIT_S ] && { echo "download of $MODEL not verified after ${WAIT_S}s"; exit 7; }
  echo "$(date -u +%FT%TZ) waiting for download of $MODEL ($(tail -1 $NM/logs/dl.log))"; sleep 120
done
mkdir -p $NM/runs/$MODEL
if [ "$GROUP" = P1 ]; then
  IMG=$IMG $NM/scripts/speed4k.sh $MODEL; rc=$?; echo "speed4k rc=$rc img=$IMG"
  if [ $rc = 6 ] || [ $rc = 5 ]; then
    cp $NM/runs/$MODEL/server.log $NM/runs/$MODEL/server-fail-$(echo $IMG | tr ':/' '__').log 2>/dev/null
    ALT=$COMBO; [ "$IMG" = "$COMBO" ] && ALT=$(cat $NM/IMAGE.new 2>/dev/null)
    [ -n "$ALT" ] || { echo "$IMG FAILED (no alternative image)" > $NM/runs/$MODEL/image.txt; exit $rc; }
    echo "fix attempt: retry with $ALT"; IMG=$ALT
    IMG=$IMG $NM/scripts/speed4k.sh $MODEL; rc=$?; echo "speed4k (retry) rc=$rc img=$IMG"
    [ $rc = 6 ] || [ $rc = 5 ] && { echo "FAILED on both images (last $IMG)" > $NM/runs/$MODEL/image.txt; exit $rc; }
  fi
  echo "$IMG" > $NM/runs/$MODEL/image.txt
  # one draft-head speed run if the conf names one (DRAFT="--spec-type draft-mtp ..."); P1 itself always runs without it
  DRAFT=$(sed -n 's/^DRAFT="\(.*\)"$/\1/p' models/$MODEL.conf)
  DF=$(echo "$DRAFT" | sed -n 's#.*--model-draft /m/\([^ ]*\).*#\1#p')
  if [ -n "$DF" ] && [ ! -f "/srv/noevia-models/$DF" ]; then echo "draft file $DF missing: no draft run"; mkdir -p $NM/runs/$MODEL/draft; echo "{\"status\":\"draft file missing\"}" > $NM/runs/$MODEL/draft/compare.json; DRAFT=""; fi
  if [ -n "$DRAFT" ]; then
    XEXTRA="$DRAFT" OUTSUF=/draft IMG=$IMG $NM/scripts/speed4k.sh $MODEL; echo "draft speed4k rc=$? draft=[$DRAFT]"
    python3 $NM/scripts/draftcmp.py $MODEL || true
  fi
else
  IMG=$(cat $NM/runs/$MODEL/image.txt 2>/dev/null || echo $IMG)
fi
export IMG
bin/run-model.sh $MODEL $GROUP pass1
