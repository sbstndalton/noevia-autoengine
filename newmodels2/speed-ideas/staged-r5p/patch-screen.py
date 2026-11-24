import sys
p = sys.argv[1]
s = open(p).read()
a = '''    IFS="|" read -r label extra_denv extra_args req_load req_rt <<< "$spec"
    run_id="${JOB_TAG}-${label}"'''
b = '''    IFS="|" read -r label extra_denv extra_args req_load req_rt ea_mode <<< "$spec"
    run_id="${JOB_TAG}-${label}"
    # owner rule 2026-11-24: early abort when an arm shows no gain (EARLY_ABORT=1; arm 0 is the full baseline)
    ea_pid=""
    arm_out="$DIR/results/$CONF/timing-$run_id"
    mkdir -p "$arm_out"
    : > "$arm_out/EARLY-ABORT.txt"
    if [[ ${EARLY_ABORT:-0} == 1 ]]; then
        [[ "$extra_denv" == *GGML_SCHED_TIMELINE* ]] || extra_denv="$extra_denv -e GGML_SCHED_TIMELINE=4"
        if [[ -n ${EA_BASE_LOG:-} && -s ${EA_BASE_LOG} && ${ea_mode:-decode} != off ]]; then
            python3 -B "$W/wt/speed-ideas-5/tools/speed5-early-abort.py" --name "eval-srv-$CONF" --base-log "$EA_BASE_LOG" \\
                --out "$arm_out" --mode "${ea_mode:-decode}" --margin "${EA_MARGIN:-0.02}" --not-before "$(date +%s)" &
            ea_pid=$!
        fi
    fi'''
assert s.count(a) == 1; s = s.replace(a, b)
a = '''    bash "$RUNNER" "$CONF" timing "$run_id" || arm_rc=$?

    if (( arm_rc != 0 )); then'''
b = '''    bash "$RUNNER" "$CONF" timing "$run_id" || arm_rc=$?
    if [[ -n $ea_pid ]]; then kill "$ea_pid" 2>/dev/null || true; wait "$ea_pid" 2>/dev/null || true; fi

    if [[ -s "$arm_out/EARLY-ABORT.txt" ]]; then
        printf "%-16s | DROPPED-EARLY %s\\n" "$label" "$(cat "$arm_out/EARLY-ABORT.txt")" | tee -a "$SUMMARY"
        continue
    fi
    if (( arm_rc != 0 )); then'''
assert s.count(a) == 1; s = s.replace(a, b)
a = '''    if [[ -z $BASE_JSON ]]; then
        BASE_JSON="$cur_json"'''
b = '''    if [[ -z $BASE_JSON ]]; then
        BASE_JSON="$cur_json"
        [[ -n ${EA_BASE_LOG:-} ]] || EA_BASE_LOG="$arm_out/server.log"'''
assert s.count(a) == 1; s = s.replace(a, b)
a = '# Remaining args: "arm_label|extra_denv|extra_args|require_load|require_runtime"'
assert s.count(a) == 1
s = s.replace(a, '# Remaining args: "arm_label|extra_denv|extra_args|require_load|require_runtime[|early_abort_mode]"\n'
              '# EARLY_ABORT=1 (owner rule 2026-11-24): arm 0 runs in full as the baseline; a later arm is removed as soon as its\n'
              '# first decode passes (mode decode, default) or prefill chunks (prefill) or either (both) show no gain > EA_MARGIN (0.02).')
open(p + ".new", "w").write(s)
