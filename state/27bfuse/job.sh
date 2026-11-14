#!/bin/bash
# r3-27bfuse GPU pass (evalq job body): image autoengine-llama:$1-27bfuse, 27B frozen config.
# 1. test-backend-ops on SYCL0 and SYCL1, every r3-27bfuse switch 0 and then 1, TEST_BACKEND_OPS_HASH=1: the new
#    fusion cases plus the existing norm / GDN cases; all OK and the new cases' output hashes equal at 0 and 1.
# 2. fuse-ab.py: off, on (greedy 3 x 512 MTP on + acceptance), then off-prof, on-prof (per-op profile);
#    if `on` is not byte-identical to `off`, the four single-switch arms (bisect), and no ABAB.
# 3. only if 1 and 2 pass: ae iter-abab r3fuse-27b-off vs r3fuse-27b-on @4K (tg / tg_4k / pp / smoke, noise_cores).
set -uo pipefail
SHA=${1:?sha}
IMG=autoengine-llama:$SHA-27bfuse
WT=/home/sebastian/noevia-work/autoengine-r3-27bfuse
OUT=$WT/state/27bfuse/p1-$SHA
mkdir -p $OUT/tbo
exec > >(tee -a $OUT/job.txt) 2>&1
echo "== start $(date -u +%FT%TZ)"; uptime
docker image inspect $IMG >/dev/null || { echo "image missing"; exit 1; }
OPS=ADD_RMS_NORM_MUL_RESID2,RMS_NORM_MUL_SILU_GATE,GATED_DELTA_NET_STATE_GATHER,GATED_DELTA_NET,GATED_DELTA_NET_CACHE_FUSION,RMS_NORM_MUL_ADD,ADD_RMS_NORM,SILU_MUL
for f in 0 1; do
  for b in SYCL0 SYCL1; do
    log=$OUT/tbo/tbo-$b-flag$f.log
    docker rm -f r3fuse-tbo >/dev/null 2>&1
    timeout -k 10 900 docker run --rm --name r3fuse-tbo -e TEST_BACKEND_OPS_HASH=1 \
      -e GGML_SYCL_FUSE_RESID2=$f -e GGML_SYCL_FUSE_GATED_NORM=$f -e GGML_SYCL_FUSE_GDN_GATHER=$f \
      --device /dev/dri/renderD128 --device /dev/dri/renderD129 --group-add 993 --network none \
      --entrypoint /app/test-backend-ops $IMG -o $OPS -b $b > $log 2>&1
    echo "tbo flag=$f backend=$b rc=$? $(sed 's/\x1b\[[0-9;]*m//g' $log | grep -cE 'OK\s*$') OK $(sed 's/\x1b\[[0-9;]*m//g' $log | grep -cE 'FAIL\s*$') FAIL"
  done
done
docker rm -f r3fuse-tbo >/dev/null 2>&1
echo "== 27B arms $(date -u +%FT%TZ)"
cd $WT && timeout -k 30 1500 python3 state/27bfuse/fuse-ab.py $OUT $IMG off,on,off-prof,on-prof
python3 state/27bfuse/verdict.py $OUT > $OUT/verdict.txt 2>&1; gate=$?
cat $OUT/verdict.txt
if [ $gate -ne 0 ]; then
  if grep -q '^greedy on vs off: identical [0-2]/3' $OUT/verdict.txt; then
    echo "== bisect $(date -u +%FT%TZ)"
    timeout -k 30 900 python3 state/27bfuse/fuse-ab.py $OUT $IMG resid2,gated,gather,slot
    python3 state/27bfuse/verdict.py $OUT > $OUT/verdict-bisect.txt 2>&1; cat $OUT/verdict-bisect.txt
  fi
  echo "gate failed: no ABAB"; docker rm -f r3fuse-run >/dev/null 2>&1; exit 0
fi
echo "== ABAB @4K $(date -u +%FT%TZ)"
timeout -k 30 2100 python3 -m ae.cli iter-abab r3fuse-27b-off r3fuse-27b-on --step abab-r3fuse-27b-4k --metric tg_4k --run
docker rm -f ae-run >/dev/null 2>&1
python3 -c "
import json; d=json.load(open('$WT/state/iterations/abab-r3fuse-27b-4k/abab.json'))
for m in d['models']:
    print(m['model'], m['metric'], 'A', m['a'], 'B', m['b'], 'pairs', m['pair_diffs'], 'verdict', m['verdict'], m.get('reason',''), 'secondary', m.get('secondary_mean_diff'), 'regressions', m.get('regressions'), 'agree', m.get('pairs_agree'), 'noise_cores', m.get('noise_cores'))
    for r in m['runs']: print(' ', {k: r.get(k) for k in ('tag','tg','tg_4k','pp','smoke','load','c1')})
" 2>&1 | tee $OUT/abab-summary.txt
echo "== end $(date -u +%FT%TZ)"; uptime
