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
# Remaining args: "arm_label|extra_denv|extra_args|require_load|require_runtime"
# Special token in extra_args: "__STRIP_SPEC__" strips --spec-* from conf EXTRA and disables REQUIRE_DRAFT for that arm.
[[ $# -ge 1 ]] || { echo "need at least one variant spec" >&2; exit 2; }

SUMMARY="$DIR/results/$CONF/screen-$JOB_TAG-summary.txt"
mkdir -p "$(dirname "$SUMMARY")"
: > "$SUMMARY"

BASE_JSON=""
REF_JSON="${SPEED5_REF_JSON:-}"
any_err=0

for spec in "$@"; do
    IFS="|" read -r label extra_denv extra_args req_load req_rt <<< "$spec"
    run_id="${JOB_TAG}-${label}"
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
    bash "$RUNNER" "$CONF" timing "$run_id" || arm_rc=$?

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
