#!/bin/bash
# Multi-variant screening harness for speed-ideas-5.
# Runs all named variants back-to-back inside ONE evalq job (shared b50.lock),
# using one uncached 49152-token prompt per arm (or custom sizes/cases),
# and compares token-ID parity against arm 0 (baseline) and any reference JSON.
set -euo pipefail
W=$HOME/noevia-work
DIR=/srv/noevia-models/b50-scratch/speed5
RUNNER=$W/wt/speed-ideas-5/tools/speed5-run-arm.sh
CHECK=$W/wt/speed-ideas-5/tools/engine-token-check.py

CONF=${1:?conf}
JOB_TAG=${2:?job tag}
shift 2
# Remaining args: "arm_label|extra_denv|extra_args|require_load|require_runtime[|early_abort_mode]"
# EARLY_ABORT=1 (owner rule 2026-11-24): arm 0 runs in full as the baseline; a later arm is removed as soon as its
# first decode passes (mode decode, default) or prefill chunks (prefill) or either (both) show no gain > EA_MARGIN (0.02).
# Special token in extra_args: "__STRIP_SPEC__" strips --spec-* from conf EXTRA and disables REQUIRE_DRAFT for that arm.
[[ $# -ge 1 ]] || { echo "need at least one variant spec" >&2; exit 2; }

SUMMARY="$DIR/results/$CONF/screen-$JOB_TAG-summary.txt"
mkdir -p "$(dirname "$SUMMARY")"
: > "$SUMMARY"

BASE_JSON=""
REF_JSON="${SPEED5_REF_JSON:-}"
any_err=0

for spec in "$@"; do
    IFS="|" read -r label extra_denv extra_args req_load req_rt ea_mode <<< "$spec"
    run_id="${JOB_TAG}-${label}"
    # owner rule 2026-11-24: early abort when an arm shows no gain (EARLY_ABORT=1; arm 0 is the full baseline)
    ea_pid=""
    arm_out="$DIR/results/$CONF/timing-$run_id"
    mkdir -p "$arm_out"
    : > "$arm_out/EARLY-ABORT.txt"
    if [[ ${EARLY_ABORT:-0} == 1 ]]; then
        [[ "$extra_denv" == *GGML_SCHED_TIMELINE* ]] || extra_denv="$extra_denv -e GGML_SCHED_TIMELINE=4"
        if [[ -n ${EA_BASE_LOG:-} && -s ${EA_BASE_LOG} && ${ea_mode:-decode} != off ]]; then
            python3 -B "$W/wt/speed-ideas-5/tools/speed5-early-abort.py" --name "eval-srv-$CONF" --base-log "$EA_BASE_LOG" \
                --out "$arm_out" --mode "${ea_mode:-decode}" --margin "${EA_MARGIN:-0.02}" --not-before "$(date +%s)" &
            ea_pid=$!
        fi
    fi
    strip_spec="${SPEED5_STRIP_SPEC:-0}"
    arm_req_draft="${REQUIRE_DRAFT:-0}"
    if [[ "$extra_args" == *"__STRIP_SPEC__"* ]]; then
        strip_spec=1
        arm_req_draft=0
        extra_args="${extra_args//__STRIP_SPEC__/}"
    fi
    echo "=== VARIANT $label (denv=[$extra_denv] args=[$extra_args] strip_spec=$strip_spec) ==="
    arm_rc=0
    SPEED5_COMBINED=1 \
    SPEED5_STRIP_SPEC="$strip_spec" \
    REQUIRE_DRAFT="$arm_req_draft" \
    SPEED5_EXTRA_DENV="$extra_denv" \
    SPEED5_EXTRA_ARGS="$extra_args" \
    REQUIRE_LOAD_MARKER="$req_load" \
    REQUIRE_RUNTIME_MARKER="$req_rt" \
    # an early-aborted arm may still be tearing its container down: wait (max 120 s) so run-arm does not refuse to start
    for _w in $(seq 1 60); do [[ -z $(docker ps -aq --filter name=^eval-srv-) ]] && break; sleep 2; done
    bash "$RUNNER" "$CONF" timing "$run_id" || arm_rc=$?
    if [[ -n $ea_pid ]]; then kill "$ea_pid" 2>/dev/null || true; wait "$ea_pid" 2>/dev/null || true; fi

    if [[ -s "$arm_out/EARLY-ABORT.txt" ]]; then
        printf "%-16s | DROPPED-EARLY %s\n" "$label" "$(cat "$arm_out/EARLY-ABORT.txt")" | tee -a "$SUMMARY"
        continue
    fi
    if (( arm_rc != 0 )); then
        any_err=$arm_rc
        printf "%-16s | FAILED rc=%d\n" "$label" "$arm_rc" | tee -a "$SUMMARY"
        if [[ ${SPEED5_CONTINUE_ON_ERR:-0} == 1 ]]; then
            continue
        fi
        exit "$arm_rc"
    fi

    cur_json="$DIR/results/$CONF/timing-$run_id/tokens.json"
    if [[ -z $BASE_JSON ]]; then
        BASE_JSON="$cur_json"
        [[ -n ${EA_BASE_LOG:-} ]] || EA_BASE_LOG="$arm_out/server.log"
        cmp_base="BASELINE"
    else
        if python3 -B "$CHECK" compare "$BASE_JSON" "$cur_json" > "$DIR/results/$CONF/timing-$run_id/cmp-base.txt" 2>&1; then
            cmp_base="MATCH_BASE"
        else
            cmp_base="DIFF_BASE($(head -n 2 "$DIR/results/$CONF/timing-$run_id/cmp-base.txt" | tr "\n" " "))"
        fi
    fi

    cmp_ref="NO_REF"
    if [[ -n $REF_JSON && -f $REF_JSON ]]; then
        if python3 -B "$CHECK" compare "$REF_JSON" "$cur_json" > "$DIR/results/$CONF/timing-$run_id/cmp-ref.txt" 2>&1; then
            cmp_ref="MATCH_REF"
        else
            cmp_ref="DIFF_REF($(head -n 2 "$DIR/results/$CONF/timing-$run_id/cmp-ref.txt" | tr "\n" " "))"
        fi
    fi

    python3 - "$label" "$cur_json" "$cmp_base" "$cmp_ref" << "PY" | tee -a "$SUMMARY"
import json, sys
label, path, cmp_base, cmp_ref = sys.argv[1:5]
d = json.load(open(path))
parts = []
for r in d.get("rows", []):
    t = r.get("timings", {})
    pm = t.get("predicted_ms", 0.0)
    pn = t.get("predicted_n", 0)
    da = t.get("draft_n_accepted", 0)
    dn = t.get("draft_n", 0)
    passes = pn - da if dn > 0 else pn
    ms_pass = pm / passes if passes > 0 else 0.0
    cid = r["case"]
    pp = t.get("prompt_per_second", 0)
    tg = t.get("predicted_per_second", 0)
    sha = r["sha256"][:12]
    parts.append(f"{cid}: pp={pp:.2f} tg={tg:.2f} ms/pass={ms_pass:.2f} acc={da}/{dn} sha={sha}")
print(f"{label:16s} | " + " ; ".join(parts) + f" | {cmp_base} | {cmp_ref}")
PY
done

echo "=== SCREEN SUMMARY ($JOB_TAG) ==="
cat "$SUMMARY"
exit "$any_err"
