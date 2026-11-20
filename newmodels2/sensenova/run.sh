#!/bin/bash
A=~/noevia-work/agents; D=$A/newmodels2/sensenova
# 2026-11-19: do NOT write MS02 claude -p agents to b50-active.txt; the router counts them itself (double count, false OVER CAP 13:38Z).
cd $D && timeout 7200 claude -p "$(cat $D/prompt.md)" --model claude-opus-5-5 --effort medium --permission-mode bypassPermissions > $D/agent.log 2>&1
echo "rc=$? $(date -u +%FT%H:%MZ)" >> $D/agent.log
echo "opus=0 sonnet=0 haiku=0 idle (sensenova-port ended $(date -u +%FT%H:%MZ))" > $A/b50-active.txt
$A/bin/agent-router.py report b50 "opus=0 sonnet=0 haiku=0" >/dev/null 2>&1
