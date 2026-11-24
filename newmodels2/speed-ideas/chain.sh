#!/bin/bash
# Autonomous job chain runner for speed-ideas-5 (queues staged jobs in order, waits, logs 1-line summary).
set -euo pipefail
SD="$HOME/noevia-work/agents/newmodels2/speed-ideas"
QDIR="$HOME/noevia-work/evals/queue"
DDIR="$HOME/noevia-work/evals/done"
FDIR="$HOME/noevia-work/evals/failed"
LDIR="$HOME/noevia-work/evals/logs"
STATUS="$SD/chain.status"

if [ "$#" -lt 1 ]; then
  echo "usage: chain.sh <staged-job-path> [...]" >&2
  exit 2
fi

echo "START $(date -u +%FT%TZ) jobs=$#" > "$STATUS"
for JPATH in "$@"; do
  JBASE="$(basename "$JPATH")"
  JNAME="${JBASE%.job}"
  echo "QUEUE $(date -u +%FT%TZ) $JNAME" >> "$STATUS"
  # Copy into evals/queue only if not already queued/running/done/failed
  if [ ! -f "$QDIR/$JBASE" ] && [ ! -f "$HOME/noevia-work/evals/running/$JBASE" ] && [ ! -f "$DDIR/$JBASE" ] && [ ! -f "$FDIR/$JBASE" ]; then
    cp -p "$JPATH" "$QDIR/$JBASE"
    chmod +x "$QDIR/$JBASE"
  fi
  # Wait until done or failed
  while [ ! -f "$DDIR/$JBASE" ] && [ ! -f "$FDIR/$JBASE" ]; do
    sleep 15
  done
  STATE="DONE"
  [ -f "$FDIR/$JBASE" ] && STATE="FAILED"
  LOG="$LDIR/$JNAME.log"
  TS="$(date -u +%FT%TZ)"
  echo "$STATE $TS $JNAME" >> "$STATUS"
  # Append concise summary block to RESULT-neon.md
  {
    echo ""
    echo "### Chain $JNAME ($TS) — $STATE"
    grep -E "^\s*[a-z0-9-]+\s+\||^=== [a-z0-9-]+ ===|statistics        draft-mtp:|prompt eval time|eval time|end rc=" "$LOG" 2>/dev/null | tail -n 35 || true
  } >> "$SD/RESULT-neon.md"
done
echo "ALL_DONE $(date -u +%FT%TZ)" >> "$STATUS"
