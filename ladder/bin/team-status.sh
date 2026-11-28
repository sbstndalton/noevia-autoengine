#!/bin/bash
# Shared team status (owner 2026-11-20): each T3 thread writes one short status each check-in, reads the other's.
# Usage: team-status.sh set <b50|noevia> "what I am doing / will do next 2h / models + agents running / what I need from the other"
#        team-status.sh show
D=~/noevia-work/agents/status; mkdir -p $D
case "$1" in
  set) printf '%s | %s\n' "$(date -u +%FT%TZ)" "$3" > $D/$2.txt.new && mv $D/$2.txt.new $D/$2.txt; echo saved;;
  show) for t in b50 noevia; do f=$D/$t.txt; if [ -f $f ]; then age=$(( ($(date +%s)-$(stat -c %Y $f))/60 )); echo "STATUS $t (${age}min old): $(cut -c1-600 $f)"; else echo "STATUS $t: none yet"; fi; done;;
esac
