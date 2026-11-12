#!/bin/bash
# usage: flagship-job.sh MODEL -- SSD-tiered flagship (run ONLY inside an evalq job). 1) wait for the verified download (dl.log
# ALLDONE), 2) speed4k (smoke + warm 4K speed; image IMAGE.new = upstream, which has the newest arches, else IMAGE),
# 3) warm decode >= 8 t/s: full P1; 3..8 t/s: reduced P1 (mmlu_pro, gpqa, ifeval, humaneval; "too slow for daily use");
#    < 3 t/s: 3 sample answers only. Owner inbox 2026-11-12 00:05Z speed rules.
set -uo pipefail
NM=~/noevia-work/newmodels; EV=~/noevia-work/evals; cd $EV; M=$1; WAIT_S=${WAIT_S:-57600}; t0=$(date +%s)
until grep -q "^ALLDONE $M\$" $NM/logs/dl.log; do
  grep -q "^SKIP-DISK $M\$" $NM/logs/dl.log && { echo "download skipped (disk)"; exit 7; }
  [ $(( $(date +%s)-t0 )) -gt $WAIT_S ] && { echo "download not verified after ${WAIT_S}s"; exit 7; }
  echo "$(date -u +%FT%TZ) waiting for download ($(tail -1 $NM/logs/dl.log)) $(df -h --output=avail /srv/noevia-models | tail -1)"; sleep 120
done
[ -f models/$M.conf ] || { echo "no conf"; exit 7; }
mkdir -p $NM/runs/$M
for IMG in ${IMGS:-$(cat $NM/IMAGE.new) $(cat $NM/IMAGE)}; do
  export IMG; LOAD_POLLS=1200 SPEED_TMO=10800 $NM/scripts/speed4k.sh $M; rc=$?; echo "speed4k rc=$rc img=$IMG"
  [ $rc = 0 ] && break
  cp $NM/runs/$M/server.log $NM/runs/$M/server-fail-$(echo $IMG | tr ':/' '__').log 2>/dev/null
done
[ $rc = 0 ] || { echo "FAILED on both images (last $IMG)" > $NM/runs/$M/image.txt; exit $rc; }
echo $IMG > $NM/runs/$M/image.txt
TG=$(python3 -c "import json;print(json.load(open('$NM/runs/$M/speed.json'))['tg4k_tps'])"); echo "warm 4K decode $TG t/s"
if python3 -c "import sys;sys.exit(0 if float('$TG')>=8 else 1)"; then
  REQ_TIMEOUT=7200 bin/run-model.sh $M P1 pass1
elif python3 -c "import sys;sys.exit(0 if float('$TG')>=3 else 1)"; then
  echo "3..8 t/s: reduced P1"; PROBE_MIN_TPS=2 REQ_TIMEOUT=7200 bin/run-model.sh $M mmlu_pro,gpqa,ifeval,humaneval pass1
else
  echo "below 3 t/s: 3 sample answers only"
  . models/$M.conf; NAME=eval-srv-$M; R=$(getent group render | cut -d: -f3)
  docker rm -f $NAME >/dev/null 2>&1
  docker run -d --name $NAME $DENV --device /dev/dri/renderD128 --device /dev/dri/renderD129 --group-add $R -p 127.0.0.1:18095:8080 \
    -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server $IMG -m /m/$GGUF --alias $M -ngl 99 -sm $SPLIT -fa on -np 1 -c $CTX \
    --jinja --reasoning off --metrics --no-webui --host 0.0.0.0 --port 8080 $EXTRA >/dev/null
  for i in $(seq 1 1200); do curl -s -m2 localhost:18095/health | grep -q '"ok"' && break; sleep 3; done
  timeout -k 10 14400 python3 $NM/scripts/samples.py 18095 $M $NM/runs/$M/samples.json
  docker logs $NAME > $NM/runs/$M/samples-server.log 2>&1; docker rm -f $NAME >/dev/null 2>&1
fi
