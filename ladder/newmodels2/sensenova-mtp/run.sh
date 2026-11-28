#!/bin/bash
A=~/noevia-work/agents; D=$A/newmodels2/sensenova-mtp
# Do NOT write MS02 claude -p agents to b50-active.txt; the router counts them itself.
cd $D && timeout 10800 claude -p "$(cat $D/prompt.md)" --model claude-opus-5-5 --effort medium --permission-mode bypassPermissions > $D/agent.log 2>&1
echo "rc=$? $(date -u +%FT%H:%MZ)" >> $D/agent.log
