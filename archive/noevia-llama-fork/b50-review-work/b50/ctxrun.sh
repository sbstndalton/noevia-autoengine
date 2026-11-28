#!/bin/bash
# usage: flock -w 7200 ~/noevia-work/b50.lock ./ctxrun.sh LABEL "DOCKER_ENV" DEV MODEL_REL CTX FILL KVK KVV SPLIT [extra server args...]
# (under evalq the job already holds the lock: call it directly)
L=$1; ENVA=$2; DEV=$3; M=$4; CTX=$5; FILL=$6; KK=$7; KV=$8; SP=$9; shift 9
H=${B50_HOME:-$HOME/noevia-work/b50-expansion}; . "$(dirname "$0")/bwguard.sh"
R=$(getent group render | cut -d: -f3); IMG=${IMG:-dfd8e9bfdc67}
case $DEV in 0) DA="--device /dev/dri/renderD128";; 1) DA="--device /dev/dri/renderD129";; *) DA="--device /dev/dri/renderD128 --device /dev/dri/renderD129";; esac
D=$H/sweeps; OUT=$D/ctx-$L; NAME=b50-ctx-$L; PORT=18083
echo "$(date -u +%FT%TZ) img=$IMG env=[$ENVA] dev=$DEV model=$M ctx=$CTX fill=$FILL kv=$KK/$KV split=$SP extra=$*" > $OUT.txt
# worst case: 900 s load + 3000 s test + teardown
if bw_overlaps "${EST_MIN:-66}"; then echo "BACKUP WINDOW (${BW_START:-0800}-${BW_END:-0830} UTC within ${EST_MIN:-66} min), refusing" >> $OUT.txt; exit 1; fi
rm_wait $NAME || exit 1
trap 'rm_wait $NAME' EXIT; trap 'exit 143' TERM INT HUP
SPA=""; [ "$DEV" = "01" ] && SPA="-sm $SP"
# a failed docker run (port still held by a stale server, name clash) must not fall through to testing whatever answers on the port
if ! docker run -d --rm --name $NAME $ENVA $DA --group-add $R -p 127.0.0.1:$PORT:8080 -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server $IMG -m /m/$M -ngl 99 $SPA -fa on -c $CTX -ub 1024 -b 2048 -np 1 --no-context-shift --cache-ram 0 -ctk $KK -ctv $KV --jinja --host 0.0.0.0 --port 8080 "$@" >/dev/null; then
  echo "FAILED TO START (docker run)" >> $OUT.txt; exit 1
fi
ok=0; for i in $(seq 1 300); do running $NAME || break; curl -s -m2 localhost:$PORT/health | grep -q "\"ok\"" && ok=1 && break; sleep 3; done
# progress line: evalq's idle watchdog counts writes under sweeps/, and load (<=900 s) + test (<=3000 s) exceeds idle=3600
if [ $ok = 1 ]; then echo "$(date -u +%FT%TZ) healthy after $((i*3))s" >> $OUT.txt; T0=$(date +%s); timeout -k 30 3000 python3 $H/ctxtest.py $PORT $FILL 10 ${SEED:-1} $OUT.json >> $OUT.txt 2>&1; echo "run_s=$(( $(date +%s)-T0 ))" >> $OUT.txt; else echo "FAILED TO START" >> $OUT.txt; fi
timeout 60 docker logs $NAME 2>&1 | grep -iE "KV buffer|compute buffer|model buffer|SYCL[0-9]+ (KV|compute|model|output)|flash|swa|n_ctx|fallback|error|failed|abort" | head -24 >> $OUT.txt
timeout -k 10 60 docker stop $NAME >/dev/null 2>&1; echo "$(date -u +%FT%TZ) end" >> $OUT.txt
