#!/usr/bin/env bash
# Release my held evalq jobs one at a time (lead 08:45Z: one queued job per engineer, shared counter numbering).
# usage: release-held.sh ORDER_FILE DEADLINE_S   (ORDER_FILE: one held job file name per line, in release order;
# optional "needs-image <tag>" after the name). Logs to state/release-held.log.
set -uo pipefail
EV=$HOME/noevia-work/evals; H=$EV/hold/autoengine; LOG=$HOME/noevia-work/autoengine/state/release-held.log
order=$1; deadline=$(( $(date +%s) + ${2:-21600} ))
mine() { ls $EV/queue $EV/running 2>/dev/null | grep -q -- '-autoengine-'; }
while read -r job needs tag; do
  [ -z "$job" ] && continue
  [ -f "$H/$job" ] || { echo "$(date -u +%FT%TZ) skip $job (not held)" >> $LOG; continue; }
  while mine; do [ $(date +%s) -gt $deadline ] && { echo "deadline" >> $LOG; exit 1; }; sleep 30; done
  if [ "${needs:-}" = needs-image ] && ! timeout 60 docker image inspect "$tag" >/dev/null 2>&1; then
    echo "$(date -u +%FT%TZ) stop: $job needs image $tag (missing; build failed?)" >> $LOG; exit 2
  fi
  hi=$(ls $EV/queue $EV/running $EV/done $EV/failed | grep -oE '^0042-[0-9]{4}' | cut -d- -f2 | sort -n | tail -1)
  n=$(printf "%04d" $((10#$hi+1))); name=$(echo "$job" | sed -E 's/^[0-9]+(-[0-9a-z]+)?-(ae|autoengine)-/autoengine-/')
  mv "$H/$job" "$EV/queue/0042-$n-$name"; echo "$(date -u +%FT%TZ) released $job as 0042-$n-$name" >> $LOG
  sleep 60
done < "$order"
