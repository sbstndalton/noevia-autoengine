#!/bin/bash
# usage: bm.sh LABEL MEMCAP_G DEV(0|1|01) MODEL_REL [llama-server args...]  -- run ONLY through evalq (it holds b50.lock)
# scratch llama-server bm-srv-LABEL on 127.0.0.1:18097, container memory cap MEMCAP_G (incl. page cache = the RAM tier),
# aborts if host MemAvailable < 18 GiB for 10 s. results in runs/LABEL.{txt,json}
L=$1; CAP=$2; DEV=$3; M=$4; shift 4
B=~/noevia-work/bigmodel; IMG=${IMG:-dfd8e9bfdc67}; FILLS=${FILLS:-4096,32768}; PORT=18097; NAME=bm-srv-$L
R=$(getent group render | cut -d: -f3); OUT=$B/runs/$L
case $DEV in 0) DA="--device /dev/dri/renderD128";; 1) DA="--device /dev/dri/renderD129";; *) DA="--device /dev/dri/renderD128 --device /dev/dri/renderD129";; esac
case $(date -u +%H%M) in 07[3-5]?|08??|09[0-2]?) echo "backup window (08:00-08:30Z or 09:00-09:30Z), refusing"; exit 1;; esac
echo "$(date -u +%FT%TZ) img=$IMG cap=${CAP}g dev=$DEV model=$M args=$*" | tee $OUT.txt
docker rm -f $NAME >/dev/null 2>&1
cleanup(){ docker logs $NAME > $OUT.server.log 2>&1; docker rm -f $NAME >/dev/null 2>&1; kill $MON 2>/dev/null; }
trap cleanup EXIT
docker run -d --name $NAME ${DENV:-} --memory=${CAP}g --memory-swap=${CAP}g $DA --group-add $R -p 127.0.0.1:$PORT:8080 -v /srv/noevia-models:/m:ro \
  --entrypoint /app/llama-server $IMG -m /m/$M --host 0.0.0.0 --port 8080 --jinja -np 1 --no-webui --metrics "$@" >/dev/null || exit 5
( low=0; while sleep 2; do a=$(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo); if [ $a -lt 18 ]; then low=$((low+2)); else low=0; fi
  [ $low -ge 10 ] && { echo "ABORT MemAvailable ${a}G" | tee -a $OUT.txt; docker rm -f $NAME >/dev/null; exit; }
  echo "$(date +%s) memavail=$a cg=$(docker stats --no-stream --format "{{.MemUsage}}" $NAME 2>/dev/null)" >> $OUT.mem; done ) & MON=$!
T0=$(date +%s); ok=0
for i in $(seq 1 400); do curl -s -m2 localhost:$PORT/health | grep -q "\"ok\"" && ok=1 && break; docker ps -q --filter "name=^$NAME\$" | grep -q . || break; sleep 3; done
echo "load_s=$(( $(date +%s)-T0 )) ok=$ok" | tee -a $OUT.txt
[ $ok = 1 ] || { docker logs $NAME 2>&1 | tail -25 | tee -a $OUT.txt; exit 6; }
timeout 3000 python3 $B/bin/bmtest.py $PORT $OUT.json $FILLS ${NPRED:-128} 2>&1 | tee -a $OUT.txt
docker logs $NAME 2>&1 | grep -iE "buffer size|moe.cache|KV|n_ctx|offload|fallback|error|failed" | head -40 >> $OUT.txt
echo "$(date -u +%FT%TZ) end" >> $OUT.txt
