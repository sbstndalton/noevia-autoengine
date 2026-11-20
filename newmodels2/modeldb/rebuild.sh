#!/usr/bin/env bash
# Rebuild modeldb.sqlite and index.html from the finished results (read-only on all sources, no AI, no GPU).
# usage: bash rebuild.sh [--refresh]   --refresh first reruns evals/bin/report.py for the three ladder tags
#        (slower; it rewrites evals/results/leaderboard-*.json, so only use it when no eval is mid-report).
set -euo pipefail
cd "$(dirname "$0")"
if [ "${1:-}" = "--refresh" ]; then
  (cd "$HOME/noevia-work/evals" && for t in ladder-p1 ladder-p1card ladder-know100; do .venv/bin/python bin/report.py "$t" >/dev/null; done)
fi
python3 modeldb.py
