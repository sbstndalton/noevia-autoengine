#!/bin/bash
# DeepSeek-V4.1-Flash-1017 UD-IQ1_S (748B / ~16B active, 233 GB), tiered: experts mmapped from NVMe, container capped at
# 31 GB, --no-warmup. Run ONLY inside an evalq job. 1) wait for the verified download, 2) speed4k (smoke + 4K speed),
# 3) if warm 4K decode >= 8 t/s (owner inbox 2026-11-12): reduced P1 (mmlu_pro, gpqa, ifeval, humaneval); else 3 sample answers.
set -uo pipefail
NM=~/noevia-work/newmodels; EV=~/noevia-work/evals; cd $EV; M=deepseek-v41-flash; WAIT_S=${WAIT_S:-57600}; t0=$(date +%s)
until grep -q "^ALLDONE $M\$" $NM/logs/dl.log; do
  grep -q "^SKIP-DISK $M\$" $NM/logs/dl.log && { echo "download skipped (disk)"; exit 7; }
  [ $(( $(date +%s)-t0 )) -gt $WAIT_S ] && { echo "download not verified after ${WAIT_S}s"; exit 7; }
  echo "$(date -u +%FT%TZ) waiting for download ($(tail -1 $NM/logs/dl.log)) $(df -h --output=avail /srv/noevia-models | tail -1)"; sleep 120
done
IMG=$(cat $NM/IMAGE.new 2>/dev/null || cat $NM/IMAGE); export IMG; mkdir -p $NM/runs/$M; echo $IMG > $NM/runs/$M/image.txt
[ -f models/$M.conf ] || { echo "no conf"; exit 7; }
LOAD_POLLS=1200 SPEED_TMO=10800 $NM/scripts/speed4k.sh $M; rc=$?; echo "speed4k rc=$rc"
[ $rc = 0 ] || { echo "FAILED rc=$rc" >> $NM/runs/$M/image.txt; exit $rc; }
TG=$(python3 -c "import json;print(json.load(open('$NM/runs/$M/speed.json'))['tg4k_tps'])"); echo "warm 4K decode $TG t/s"
if python3 -c "import sys;sys.exit(0 if float('$TG')>=8 else 1)"; then
  REQ_TIMEOUT=7200 bin/run-model.sh $M mmlu_pro,gpqa,ifeval,humaneval pass1
else
  echo "below 8 t/s: 3 sample answers only"
  # same server settings as speed4k.sh / the conf; samples.py records answers + timings
  . models/$M.conf; NAME=eval-srv-$M; R=$(getent group render | cut -d: -f3)
  docker rm -f $NAME >/dev/null 2>&1
  docker run -d --name $NAME $DENV --device /dev/dri/renderD128 --device /dev/dri/renderD129 --group-add $R -p 127.0.0.1:18095:8080 \
    -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server $IMG -m /m/$GGUF --alias $M -ngl 99 -sm $SPLIT -fa on -np 1 -c $CTX \
    --jinja --reasoning off --metrics --no-webui --host 0.0.0.0 --port 8080 $EXTRA >/dev/null
  for i in $(seq 1 1200); do curl -s -m2 localhost:18095/health | grep -q '"ok"' && break; sleep 3; done
  timeout -k 10 14400 python3 $NM/scripts/samples.py 18095 $M $NM/runs/$M/samples.json
  docker logs $NAME > $NM/runs/$M/samples-server.log 2>&1; docker rm -f $NAME >/dev/null 2>&1
fi
