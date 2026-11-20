#!/bin/bash
set -euo pipefail
lad=$HOME/noevia-work/agents/newmodels2/ladder
evals=$HOME/noevia-work/evals
conf=ladder-gemma4-31b-qatud-q4-2gpu-tensor-kvq8-draftg1
cd "$evals"
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
trap 'log "FOLLOWER_END rc=$?"' EXIT

wait_job() {
    local job=$1 file="logs/$1.log"
    log "waiting for $job"
    until grep -q '^=== .* end rc=' "$file" 2>/dev/null; do
        if [ -e "dropped/$job.job" ]; then
            log "dropped: $job"
            return 1
        fi
        sleep 45
    done
    local end
    end=$(grep -E '^=== .* end rc=' "$file" | tail -1)
    log "$job $end"
    [[ $end == *' end rc=0 '* ]]
}

queue_and_wait() {
    local step=$1 plan job queue_minutes added_minutes
    plan=$(bash "$lad/queue-model.sh" "$conf" --steps "$step" --dry)
    if ! grep -Eq "would write .*/[0-9]+-$conf-$step[.]job$" <<< "$plan"; then
        log "planner did not produce the requested $step job"
        return 1
    fi
    queue_minutes=$(find queue -maxdepth 1 -name '*.job' -exec sed -n 's/^# evalq:.* est=\([0-9][0-9]*\).*/\1/p' {} + | awk '{sum += $1} END {print sum+0}')
    added_minutes=$(sed -n 's/^# evalq:.* est=\([0-9][0-9]*\).*/\1/p' <<< "$plan")
    if (( queue_minutes + added_minutes > 2880 )); then
        log "queue budget would exceed 48 hours"
        return 1
    fi
    job=$(bash "$lad/queue-model.sh" "$conf" --steps "$step" | sed -n "s#^queued .*/\([0-9]*-$conf-$step\)[.]job\$#\1#p")
    [ -n "$job" ] || { log "could not identify the queued $step job"; return 1; }
    wait_job "$job"
}

wait_job "0620-ladder-gemma4-31b-qatud-q4-2gpu-tensor-kvq8-draftg1-smoke"
smoke_log=$(find "results/runs/ladder-smoke/$conf" -name 'server-*.log' -print -quit)
[ -n "$smoke_log" ] && grep -Eq 'statistics +draft-mtp:.*#acc tokens *= *[1-9][0-9]*' "$smoke_log" || {
    log "smoke did not verify accepted assistant tokens"
    exit 1
}
queue_and_wait timing
queue_and_wait ctx-131072
ctx="$lad/results/ctx/$conf/131072"
jq -e '.status == "pass" and .ctx == 131072 and .kv_location == "gpu"' "$ctx/result.json" >/dev/null
grep -Eq 'statistics +draft-mtp:.*#acc tokens *= *[1-9][0-9]*' "$ctx/server-gpu.log"
queue_and_wait p1
