#!/bin/bash
# usage: flock -w 7200 ~/noevia-work/b50.lock ./ctxrun.sh LABEL "DOCKER_ENV" DEV MODEL_REL CTX FILL KVK KVV SPLIT [extra server args...]
L=$1; ENVA=$2; DEV=$3; M=$4; CTX=$5; FILL=$6; KK=$7; KV=$8; SP=$9; shift 9
R=$(getent group render | cut -d: -f3); IMG=${IMG:-dfd8e9bfdc67}
case $DEV in 0) DA="--device /dev/dri/renderD128";; 1) DA="--device /dev/dri/renderD129";; *) DA="--device /dev/dri/renderD128 --device /dev/dri/renderD129";; esac
D=~/noevia-work/b50-expansion/sweeps; OUT=$D/ctx-$L; NAME=b50-ctx-$L
echo "$(date -u +%FT%TZ) img=$IMG env=[$ENVA] dev=$DEV model=$M ctx=$CTX fill=$FILL kv=$KK/$KV split=$SP extra=$*" > $OUT.txt
case $(date -u +%H%M) in 080[5-9]|08[12]?) echo "BACKUP WINDOW, refusing" >> $OUT.txt; exit 1;; esac
docker rm -f $NAME >/dev/null 2>&1
SPA=""; [ "$DEV" = "01" ] && SPA="-sm $SP"
docker run -d --rm --name $NAME $ENVA $DA --group-add $R -p 127.0.0.1:18083:8080 -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server $IMG -m /m/$M -ngl 99 $SPA -fa on -c $CTX -ub 1024 -b 2048 -np 1 --no-context-shift --cache-ram 0 -ctk $KK -ctv $KV --jinja --host 0.0.0.0 --port 8080 "$@" >/dev/null
ok=0; for i in $(seq 1 300); do curl -s -m2 localhost:18083/health | grep -q "\"ok\"" && ok=1 && break; docker ps -q --filter name=$NAME | grep -q . || break; sleep 3; done
if [ $ok = 1 ]; then T0=$(date +%s); timeout 3000 python3 ~/noevia-work/b50-expansion/ctxtest.py 18083 $FILL 10 ${SEED:-1} $OUT.json >> $OUT.txt 2>&1; echo "run_s=$(( $(date +%s)-T0 ))" >> $OUT.txt; else echo "FAILED TO START" >> $OUT.txt; fi
docker logs $NAME 2>&1 | grep -iE "KV buffer|compute buffer|model buffer|SYCL[0-9]+ (KV|compute|model|output)|flash|swa|n_ctx|fallback|error|failed|abort" | head -24 >> $OUT.txt
docker stop $NAME >/dev/null 2>&1; echo "$(date -u +%FT%TZ) end" >> $OUT.txt
