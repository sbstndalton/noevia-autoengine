#!/bin/bash
# Run ONLY through evalq (holds b50.lock). Builds llama.cpp from ~/noevia-work/llama-upstream/wt-up (upstream master
# + unmerged combo patches that applied cleanly), packages it as llama-sycl:<master sha>-b50, then checks it:
# llama-server smoke + 4K speed (speed4k.sh, conf nm-q36-layer) and llama-bench layer split on Qwen3.6-35B-A3B
# (same args as sweeps/combo-35b-layer.md). Writes the image to use into ~/noevia-work/newmodels/IMAGE:
# the new image unless it crashed or regressed >10% on pp1024/tg64 vs the combo image, else llama-sycl:459ab1cd-combo-b50.
set -uo pipefail
U=~/noevia-work/llama-upstream; NM=~/noevia-work/newmodels; SHA=$(git -C $U/wt-up rev-parse --short=8 origin/master); TAG=llama-sycl:$SHA-b50
COMBO=llama-sycl:459ab1cd-combo-b50; LOG=$NM/logs/image-check.txt; mkdir -p $NM/logs
echo "$(date -u +%FT%TZ) build $TAG from $(git -C $U/wt-up log --oneline -1)" | tee -a $LOG
if ! docker image inspect $TAG >/dev/null 2>&1; then
  docker rm -f llama-up-build >/dev/null 2>&1
  timeout -k 30 5400 docker run --rm --name llama-up-build --network none -v $U:/work --entrypoint bash dfd8e9bfdc67 /work/build.sh wt-up > $U/logs/build-$SHA-b50.out 2>&1
  rc=$?; tail -5 $U/logs/build-$SHA-b50.out
  [ $rc = 0 ] || { echo "BUILD FAILED rc=$rc -> $COMBO" | tee -a $LOG; echo $COMBO > $NM/IMAGE; exit 0; }
  timeout -k 30 900 bash $U/make-image.sh wt-up $TAG 2>&1 | tail -3 | tee -a $LOG
fi
docker image inspect $TAG >/dev/null 2>&1 && echo $TAG > $NM/IMAGE.new
docker image inspect $TAG >/dev/null 2>&1 || { echo "NO IMAGE -> $COMBO" | tee -a $LOG; echo $COMBO > $NM/IMAGE; exit 0; }
cd ~/noevia-work/evals
IMG=$TAG $NM/scripts/speed4k.sh nm-q36-layer > $NM/logs/image-check-server.txt 2>&1; src=$?
mkdir -p $NM/runs/image-check; cp -r $NM/runs/nm-q36-layer/. $NM/runs/image-check/ 2>/dev/null
grep SUMMARY $NM/logs/image-check-server.txt | tee -a $LOG
IMG=$TAG TMO=900 bash $U/bench.sh up-$SHA-35b-layer "" 01 qwen36/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf -ngl 99 -fa 1 -ub 1024 -p 1024 -n 64 -d 0,8192 -r 2 -sm layer > /dev/null 2>&1
cp $U/sweeps/up-$SHA-35b-layer.md $NM/runs/image-check/bench-35b-layer.md; cat $U/sweeps/up-$SHA-35b-layer.md >> $LOG
python3 - "$U/sweeps/up-$SHA-35b-layer.md" "$U/sweeps/combo-35b-layer.md" $src "$NM/runs/image-check/speed.json" <<'PY' | tee -a $LOG
import sys,re,json
def v(p):
    d={}
    for l in open(p):
        m=re.search(r"\|\s+(pp1024|tg64)( @ d8192)?\s+\|\s+([0-9.]+)",l)
        if m: d[m.group(1)+(m.group(2) or "").replace(" @ ","@")]=float(m.group(3))
    return d
new,combo=v(sys.argv[1]),v(sys.argv[2]); smoke=False
try: smoke=json.load(open(sys.argv[4])).get("smoke_ok",False)
except Exception: pass
print("new",new,"combo",combo,"speed4k rc",sys.argv[3],"smoke_ok",smoke)
ok= smoke and sys.argv[3]=="0" and all(k in new for k in combo) and all(new[k]>=0.9*combo[k] for k in combo)
print("DECISION", "new" if ok else "combo")
PY
if tail -1 $LOG | grep -q "DECISION new"; then echo $TAG > $NM/IMAGE; else echo $COMBO > $NM/IMAGE; fi
echo "IMAGE=$(cat $NM/IMAGE)" | tee -a $LOG
