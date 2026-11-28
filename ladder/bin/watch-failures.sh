#!/bin/bash
# Blocks (no tokens) until a NEW actionable failed eval job, idle queue, or time limit. Usage: watch-failures.sh [max_seconds=540]
# Failures matching a pattern in agents/newmodels2/watch-ignore.txt (one grep -E pattern per line) are skipped, and so are
# failures whose conf later had a DONE line. Only real new trouble is printed.
L=~/noevia-work/evals/logs/evalq.log; S=~/noevia-work/agents/newmodels2/.watch-seen; Q=~/noevia-work/evals; IG=~/noevia-work/agents/newmodels2/watch-ignore.txt
mkdir -p $(dirname $S); [ -f $S ] || wc -l < $L > $S; touch $IG
end=$(( $(date +%s) + ${1:-540} ))
while [ $(date +%s) -lt $end ]; do
  n=$(wc -l < $L); seen=$(cat $S)
  if [ "$n" -gt "$seen" ]; then
    new=$(tail -n +$((seen+1)) $L | grep -E "FAILED|DROPPED|ERROR"); echo $n > $S
    [ -s $IG ] && new=$(echo "$new" | grep -v -E -f $IG)
    out=""
    while IFS= read -r ln; do
      [ -z "$ln" ] && continue
      j=$(echo "$ln" | grep -o "[0-9]\{4\}[a-z]*-[a-z0-9._-]*" | head -1); conf=$(echo "$j" | sed -E 's/^[0-9]+[a-z]*-//; s/-(smoke|timing|p1|p1card.*|ctx-[0-9]+|mtptune.*|know100)$//')
      if grep -E "DONE [0-9]+[a-z]*-${conf}-" $L >/dev/null 2>&1 && ! echo "$ln" | grep -q "$conf.*smoke"; then continue; fi
      out="$out$ln"$'\n'
    done <<< "$new"
    if [ -n "$out" ]; then
      echo "NEW_FAILURES"; printf '%s' "$out" | cut -c1-200
      for j in $(printf '%s' "$out" | grep -o "[0-9]\{4\}[a-z]*-[a-z0-9._-]*" | sort -u | head -3); do echo "--- log tail $j"; tail -8 $Q/logs/$j.log 2>/dev/null | cut -c1-240; done
      exit 0
    fi
  fi
  r=$(ls $Q/running 2>/dev/null | grep -c job); q=$(ls $Q/queue 2>/dev/null | grep -c job)
  if [ "$r" = 0 ] && [ "$q" = 0 ]; then echo IDLE_QUEUE_EMPTY; exit 0; fi
  sleep 30
done
echo NO_CHANGE
