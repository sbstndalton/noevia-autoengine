#!/usr/bin/env bash
# wait (bounded) until any of my evalq jobs 0110-0149 starts/finishes or the owner inbox changes
E=~/noevia-work/evals
snap(){ ls $E/running $E/done $E/failed 2>/dev/null | grep -E '^01[1-4][0-9]-' | sort | tr '\n' ' '; }
I=~/noevia-work/agents/autoengine.INBOX.md
s0=$(snap); m0=$(stat -c %Y $I)
timeout ${1:-7000} bash -c "while [ \"\$(ls $E/running $E/done $E/failed 2>/dev/null | grep -E '^01[1-4][0-9]-' | sort | tr '\n' ' ')\" = \"$s0\" ] && [ \$(stat -c %Y $I) = $m0 ]; do sleep 120; done"
[ "$(stat -c %Y $I)" != "$m0" ] && echo "INBOX CHANGED"
echo "mine: $(snap)"; echo "running: $(ls $E/running | grep job)"; echo "queued ahead: $(ls $E/queue | awk '$0 < "0110"' | wc -l)"
