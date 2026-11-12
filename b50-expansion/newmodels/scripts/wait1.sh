#!/bin/bash
# wait1.sh [SECS=580]: block until evalq logs a new DONE/FAILED (or SECS), print compact status. Agent poll helper.
EV=~/noevia-work/evals; S=${1:-580}; n0=$(grep -cE ' DONE | FAILED ' $EV/logs/evalq.log)
timeout $S bash -c "until [ \$(grep -cE ' DONE | FAILED ' $EV/logs/evalq.log) -gt $n0 ]; do sleep 20; done"; r=$?
[ $r = 0 ] && echo NEW || echo still
grep -E 'START|DONE|FAILED' $EV/logs/evalq.log | tail -2 | cut -c1-140
R=$(ls $EV/running/*.job 2>/dev/null | head -1); [ -n "$R" ] && tail -1 $EV/logs/$(basename $R .job).log | cut -c1-160
grep -vE '^WAIT' ~/noevia-work/newmodels/logs/dl.log | tail -1 | cut -c1-120; df -h --output=avail /srv/noevia-models | tail -1
