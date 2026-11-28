#!/bin/bash
A=~/noevia-work/agents; D=$A/newmodels2/engine-view
# Do NOT write MS02 claude -p agents to b50-active.txt; the router counts them itself.
cd $D && timeout 7200 claude -p "$(cat $D/prompt.md)" --model claude-sonnet-5-5 --effort medium --permission-mode bypassPermissions > $D/agent.log 2>&1
echo "rc=$? $(date -u +%FT%H:%MZ)" >> $D/agent.log
