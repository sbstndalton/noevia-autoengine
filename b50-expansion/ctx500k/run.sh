#!/bin/bash
# ctx500k runner (run ONLY via evalq, which holds ~/noevia-work/b50.lock).
# usage: run.sh LABEL "DOCKER_ENV" DEV MODEL_REL CTX FILL KVK KVV [extra llama-server args...]
#   DEV: 0 | 1 | 01.  No -ngl / -sm is forced: pass them in extra args (omit -ngl to let --fit place MoE/layers).
#   env: TEST_TMO (s, default 6600)  MINTPS (spill guard: abort if prefill rate over 5 min < MINTPS, default 30)
#        SEED (default 1)  NCH (multi-hop chains, default 6)  FITONLY=1 (load, snapshot memory, exit)
set -u
L=$1; ENVA=$2; DEV=$3; M=$4; CTX=$5; FILL=$6; KK=$7; KV=$8; shift 8
W=~/noevia-work/ctx500k; RD=$W/results; mkdir -p $RD; OUT=$RD/$L
NAME=ctx500k-$L; PORT=18085; IMG=${IMG:-dfd8e9bfdc67}; MINTPS=${MINTPS:-30}
R=$(getent group render | cut -d: -f3)
case $DEV in 0) DA="--device /dev/dri/renderD128";; 1) DA="--device /dev/dri/renderD129";; *) DA="--device /dev/dri/renderD128 --device /dev/dri/renderD129";; esac
hm=$((10#$(date -u +%H%M))); if [ $hm -ge 750 ] && [ $hm -lt 835 ]; then echo "backup window near, refusing"; exit 3; fi
echo "$(date -u +%FT%TZ) label=$L img=$IMG env=[$ENVA] dev=$DEV model=$M ctx=$CTX fill=$FILL kv=$KK/$KV extra=$*" | tee $OUT.txt
snap(){ # memory snapshot: per-region drm fdinfo totals of the server process + host MemAvailable
  echo "--- snap $1 $(date -u +%T) MemAvailable=$(awk '/MemAvailable/{printf "%.1fG",$2/1048576}' /proc/meminfo)"
  docker exec $NAME sh -c 'for f in /proc/1/fdinfo/*; do grep -q "^drm-client-id" $f 2>/dev/null && { grep -h "^drm-pdev" $f; grep -hE "^drm-(total|resident)-" $f; }; done' 2>/dev/null \
   | awk '/^drm-pdev/{d=$2;next}{gsub(":","",$1); v=$2; u=$3; if(u=="KiB")v/=1048576; else if(u=="MiB")v/=1024; else if(u=="")v/=1073741824; s[d" "$1]+=v} END{for(k in s) if(s[k]>0.01) printf "  %s %.2f GiB\n",k,s[k]}' | sort
}
fin(){
  trap - EXIT INT TERM
  [ -n "${HB:-}" ] && kill $HB 2>/dev/null
  snap end >> $OUT.txt 2>&1
  docker stop -t 30 $NAME >/dev/null 2>&1           # graceful stop prints the memory breakdown
  docker logs $NAME > $OUT.log 2>&1
  docker rm -f $NAME >/dev/null 2>&1
  { grep -E "memory breakdown|SYCL[0-9].*\||Host.*\||CPU.*\||fit|failed|error|abort|n_ctx|swa|KV buffer|model buffer|compute buffer|rope|yarn|offload" $OUT.log | grep -v "prompt processing progress" | head -60; } >> $OUT.txt
  echo "$(date -u +%FT%TZ) end" | tee -a $OUT.txt
}
trap fin EXIT; trap 'exit 143' INT TERM
docker rm -f $NAME >/dev/null 2>&1
docker run -d --name $NAME $ENVA $DA --group-add $R --network bridge -p 127.0.0.1:$PORT:8080 -v /srv/noevia-models:/m:ro \
  --entrypoint /app/llama-server $IMG -m /m/$M -fa on -c $CTX -ub ${UB:-1024} -b ${BB:-2048} -np 1 --no-context-shift --cache-ram 0 \
  -ctk $KK -ctv $KV --jinja --host 0.0.0.0 --port 8080 "$@" >/dev/null || { echo "docker run failed"; exit 1; }
ok=0; for i in $(seq 1 400); do curl -s -m2 localhost:$PORT/health | grep -q '"ok"' && ok=1 && break; docker ps -q --filter name=^$NAME\$ | grep -q . || break; sleep 3; done
if [ $ok != 1 ]; then echo "FAILED TO START" | tee -a $OUT.txt; exit 1; fi
echo "loaded after $((i*3))s" | tee -a $OUT.txt
docker logs $NAME 2>&1 | grep -iE "fit|failed|n_gpu_layers|cpu_moe|override|tensor split|offload" | grep -v progress | head -20 >> $OUT.txt
snap loaded | tee -a $OUT.txt
if docker logs $NAME 2>&1 | grep -q "failed to fit params to free device memory" && ! printf '%s\n' "$@" | grep -qx -- "-ngl"; then
  echo "SPILL-RISK: fit failed with --fit in charge; aborting" | tee -a $OUT.txt; exit 2; fi
[ "${FITONLY:-0}" = 1 ] && exit 0
# heartbeat + spill guard (prefill rate from the server's progress lines)
( last=0; lt=$(date +%s); while sleep 60; do
    p=$(docker logs --tail 400 $NAME 2>&1 | grep -oE "prompt processing progress, n_tokens = [0-9]+" | tail -1 | grep -oE "[0-9]+$")
    now=$(date +%s); p=${p:-0}; echo "hb $(date -u +%T) n_tokens=$p MemAvail=$(awk '/MemAvailable/{printf "%.1fG",$2/1048576}' /proc/meminfo)"
    if [ $(( now - lt )) -ge 300 ]; then
      if [ "$last" -gt 0 ] && [ "$p" -lt $((FILL*95/100)) ] && [ $(( (p - last) / (now - lt) )) -lt $MINTPS ]; then
        echo "SPILL-GUARD: prefill $(( (p - last) / (now - lt) )) t/s < $MINTPS over $((now-lt))s, killing" | tee -a $OUT.txt; docker rm -f $NAME >/dev/null 2>&1; fi
      last=$p; lt=$now; fi
    [ "$p" -gt $((FILL/2)) ] && [ -z "${done_mid:-}" ] && { done_mid=1; snap mid >> $OUT.txt; }
  done ) &
HB=$!
T0=$(date +%s)
timeout -k 30 ${TEST_TMO:-6600} python3 $W/ctxtest_mh.py $PORT $FILL 10 ${SEED:-1} $OUT.json ${NCH:-6} 2>&1 | tee -a $OUT.txt
echo "run_s=$(( $(date +%s)-T0 ))" | tee -a $OUT.txt
