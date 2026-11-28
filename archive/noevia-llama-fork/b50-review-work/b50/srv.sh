#!/bin/bash
# usage: srv.sh LABEL "DOCKER_ENV_ARGS" DEV MODEL_ARGS...   (scratch llama-server on 127.0.0.1:18082, synthetic prompts, removed after)
# Takes no lock: run it through evalq or under flock -w 7200 ~/noevia-work/b50.lock.
L=$1; ENVA=$2; DEV=$3; shift 3
H=${B50_HOME:-$HOME/noevia-work/b50-expansion}; . "$(dirname "$0")/bwguard.sh"
R=$(getent group render | cut -d: -f3); IMG=${IMG:-dfd8e9bfdc67}
case $DEV in 0) DA="--device /dev/dri/renderD128";; 1) DA="--device /dev/dri/renderD129";; *) DA="--device /dev/dri/renderD128 --device /dev/dri/renderD129";; esac
NAME=b50-srv-$L; PORT=18082
OUT=$H/sweeps/$L.txt; date -u +%FT%TZ > $OUT; echo "img=$IMG env=[$ENVA] dev=$DEV args=$*" >> $OUT
# worst case: 300 s load + 600 s test + teardown
if bw_overlaps "${EST_MIN:-17}"; then echo "BACKUP WINDOW (${BW_START:-0800}-${BW_END:-0830} UTC within ${EST_MIN:-17} min), refusing" >> $OUT; exit 1; fi
rm_wait $NAME || exit 1
trap 'rm_wait $NAME' EXIT; trap 'exit 143' TERM INT HUP
# a failed docker run (port held by a stale server, name clash) must not fall through to benchmarking whatever answers on the port
if ! docker run -d --rm --name $NAME $ENVA $DA --group-add $R -p 127.0.0.1:$PORT:8080 -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server $IMG --host 0.0.0.0 --port 8080 --jinja "$@" >/dev/null; then
  echo "FAILED TO START (docker run)" >> $OUT; exit 1
fi
ok=0; for i in $(seq 1 100); do running $NAME || break; curl -s -m2 localhost:$PORT/health | grep -q "\"ok\"" && ok=1 && break; sleep 3; done
if [ $ok = 1 ]; then timeout -k 30 600 python3 $H/srvtest.py $PORT >> $OUT 2>&1; else echo "FAILED TO START" >> $OUT; timeout 60 docker logs $NAME 2>&1 | tail -15 >> $OUT; fi
timeout 60 docker logs $NAME 2>&1 | grep -iE "SYCL[0-9]+ .*(MiB|buffer)|KV buffer|compute buffer|draft|mtp|acceptance" | head -14 >> $OUT
timeout -k 10 60 docker stop $NAME >/dev/null 2>&1; date -u +%FT%TZ >> $OUT
