#!/bin/bash
# usage: srv.sh LABEL "DOCKER_ENV_ARGS" DEV MODEL_ARGS...   (scratch llama-server on 127.0.0.1:18082, synthetic prompts, removed after)
L=$1; ENVA=$2; DEV=$3; shift 3
R=$(getent group render | cut -d: -f3); IMG=${IMG:-dfd8e9bfdc67}
case $DEV in 0) DA="--device /dev/dri/renderD128";; 1) DA="--device /dev/dri/renderD129";; *) DA="--device /dev/dri/renderD128 --device /dev/dri/renderD129";; esac
OUT=~/noevia-work/b50-expansion/sweeps/$L.txt; date -u +%FT%TZ > $OUT; echo "img=$IMG env=[$ENVA] dev=$DEV args=$*" >> $OUT
docker rm -f b50-srv-$L >/dev/null 2>&1
docker run -d --rm --name b50-srv-$L $ENVA $DA --group-add $R -p 127.0.0.1:18082:8080 -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server $IMG --host 0.0.0.0 --port 8080 --jinja "$@" >/dev/null
ok=0; for i in $(seq 1 100); do curl -s -m2 localhost:18082/health | grep -q "\"ok\"" && ok=1 && break; docker ps -q --filter name=b50-srv-$L | grep -q . || break; sleep 3; done
if [ $ok = 1 ]; then timeout 600 python3 ~/noevia-work/b50-expansion/srvtest.py 18082 >> $OUT 2>&1; else echo "FAILED TO START" >> $OUT; docker logs b50-srv-$L 2>&1 | tail -15 >> $OUT; fi
docker logs b50-srv-$L 2>&1 | grep -iE "SYCL[0-9]+ .*(MiB|buffer)|KV buffer|compute buffer|draft|mtp|acceptance" | head -14 >> $OUT
docker stop b50-srv-$L >/dev/null 2>&1; date -u +%FT%TZ >> $OUT
