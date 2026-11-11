#!/bin/bash
# front.sh NAME SCRIPT [timeout_s] [est_min] : put a short (<15 min) bigmodel job at the head of the evalq queue
N=$1; S=$2; T=${3:-900}; E=${4:-15}; Q=~/noevia-work/evals/queue
f=$Q/0001-x-bm-$N.job
{ echo "#!/bin/bash"; echo "# evalq: timeout=$T est=$E idle=600 lock=yes containers=bm-srv-$N,bm-srv-orn-q4-pf0,bm-srv-orn-q4-pf1,bm-build,bm-pkg"; echo "# enqueued $(date -u +%FT%TZ) by bigmodel (short probe, front)"; cat $S; } > $f.tmp && mv $f.tmp $f && echo queued $f
