#!/bin/bash
# usage: poll.sh [SECS=570] -- wait until evalq logs a new DONE/FAILED line (or SECS pass), then print a short status
EV=~/noevia-work/evals; NM=~/noevia-work/newmodels; S=${1:-570}
n0=$(grep -cE 'DONE|FAILED' $EV/logs/evalq.log)
timeout $S bash -c "until [ \$(grep -cE 'DONE|FAILED' $EV/logs/evalq.log) -gt $n0 ]; do sleep 30; done"
date -u +%FT%TZ; grep -E 'START|DONE|FAILED|WATCHDOG' $EV/logs/evalq.log | tail -3
R=$(ls $EV/running/*.job 2>/dev/null | head -1); [ -n "$R" ] && { L=$EV/logs/$(basename $R .job).log; grep -E 'SUMMARY|rc=|task [a-z_]+:' $L | tail -2 | cut -c1-220; }
grep -vE '^WAIT' $NM/logs/dl.log | tail -1; grep -E '^WAIT-DISK' $NM/logs/dl.log | tail -1; df -h --output=avail /srv/noevia-models | tail -1
