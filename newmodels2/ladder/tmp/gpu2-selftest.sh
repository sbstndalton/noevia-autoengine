#!/bin/bash
# self-test of gpu2.sh decisions (no GPU, no docker): GPU2_MOCK=1
LAD=$(cd "$(dirname "$0")/.." && pwd); . "$LAD/gpu2.sh"; GPU2_MOCK=1; GPU2_TAG=selftest; fails=0
chk(){ if [ "$1" = "$2" ]; then echo "ok   $3"; else echo "FAIL $3 (got $1, want $2)"; fails=$((fails+1)); fi; }
IMG=x GGUF=x
DEV=1 EXTRA="--fit on"; gpu2_args; chk "$?|$DEVA|$X2" "0|--device /dev/dri/renderD129|" "DEV=1 gives renderD129 and no extra args"
DEV=01 EXTRA="--fit on"; gpu2_args >/dev/null; chk $? 92 "DEV=01 refused"
DEV=both SPLIT=layer EXTRA="-b 2048"; gpu2_args >/dev/null; chk $? 92 "DEV=both without --fit on refused"
DEV=both SPLIT=layer EXTRA="--fit on --fit-target 1024"; gpu2_args >/dev/null; chk $? 92 "DEV=both with its own --fit-target refused"
DEV=both SPLIT=none EXTRA="--fit on"; gpu2_args >/dev/null; chk $? 92 "DEV=both SPLIT=none refused"
GPU2_MOCK_FREE0=15840 DEV=both SPLIT=layer EXTRA="--fit on"; gpu2_args >/dev/null; chk "$?|$X2" "0|-sm layer --fit-target 11852,1024" "free 15840: research may plan 3988 MiB on GPU0"
GPU2_MOCK_FREE0=9000; gpu2_args >/dev/null; chk "$?|$X2" "0|-sm layer --fit-target 5012,1024" "production holding about 6.4 GB: target grows, research share stays 3988"
GPU2_MOCK_FREE0=4500; gpu2_args >/dev/null; chk $? 95 "GPU0 free 4500: refused"
GPU2_MOCK_FREE0=15840 GPU2_MOCK_PROD="true unhealthy 0 x"; gpu2_args >/dev/null; chk $? 95 "production unhealthy: refused"
unset GPU2_MOCK_PROD; GPU2_MOCK_FREE0=15840; gpu2_args >/dev/null
GPU2_POLL_S=1; S=$LAD/tmp/selftest.gpu2stop
GPU2_MOCK_MINE0=4400 timeout 5 bash -c ". $LAD/gpu2.sh; GPU2_MOCK=1 GPU2_PROD0=\"$GPU2_PROD0\" GPU2_POLL_S=1 GPU2_MOCK_MINE0=4400 gpu2_watch eval-srv-ladder-x $S $$"; chk $? 124 "watch: 4400 MiB on GPU0 is within the budget (runs until stopped)"
GPU2_MOCK_MINE0=4700 timeout 10 bash -c ". $LAD/gpu2.sh; GPU2_MOCK=1 GPU2_PROD0=\"$GPU2_PROD0\" GPU2_POLL_S=1 GPU2_MOCK_MINE0=4700 gpu2_watch eval-srv-ladder-x $S $$"; chk "$?|$(test -s $S && echo stopfile)" "1|stopfile" "watch: 4700 MiB on GPU0 trips the guard"; cat $S
timeout 10 bash -c ". $LAD/gpu2.sh; GPU2_MOCK=1 GPU2_PROD0=\"$GPU2_PROD0\" GPU2_POLL_S=1 GPU2_MOCK_PROD=\"true healthy 1 2026-11-18T12:00:00Z\" gpu2_watch eval-srv-ladder-x $S $$"; chk $? 1 "watch: production restart trips the guard"; cat $S
GPU2_FREE_EVERY_S=0 timeout 10 bash -c ". $LAD/gpu2.sh; GPU2_MOCK=1 GPU2_PROD0=\"$GPU2_PROD0\" GPU2_POLL_S=1 GPU2_FREE_EVERY_S=0 GPU2_MOCK_FREE0=500 gpu2_watch eval-srv-ladder-x $S $$"; chk $? 1 "watch: GPU0 free 500 MiB trips the guard"; cat $S
rm -f $S; echo "failures: $fails"; exit $fails
