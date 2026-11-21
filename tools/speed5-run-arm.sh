#!/bin/bash
# Start one scratch llama-server arm through evalq for speed-ideas-5.
# Supports smoke, timing, and multi-variant screening inside one evalq job.
set -euo pipefail
W=$HOME/noevia-work
DIR=/srv/noevia-models/b50-scratch/speed5
LAD=$W/agents/newmodels2/ladder
CONF=${1:?conf}
STEP=${2:?smoke or timing}
RUN=${3:?run label}
[[ $CONF =~ ^ladder-speed5-[a-z0-9-]+$ && $RUN =~ ^[a-z0-9-]+$ ]]
case $STEP in smoke|timing) ;; *) exit 2;; esac
if [[ ${EVALQ_LOCK_HELD:-0} != 1 || ! /proc/$$/fd/9 -ef $W/b50.lock ]] ||
    ! awk '$1 == "lock:" && $3 == "FLOCK" && $5 == "WRITE" { held = 1 } END { exit !held }' "/proc/$$/fdinfo/9"; then
    echo "evalq's inherited exclusive b50.lock is required" >&2
    exit 1
fi
now=$((10#$(date -u +%H%M)))
if (( now >= 905 && now < 925 )); then exit 75; fi
mkdir -p "$DIR/results/$CONF"
OUT=$DIR/results/$CONF/$STEP-$RUN
mkdir -p "$OUT"
if [[ $STEP == timing && ${SPEED5_COMBINED:-0} != 1 && ! -s "$DIR/results/$CONF/smoke-passed" ]]; then
    echo "Smoke missing for $CONF" >&2
    exit 91
fi
. "$W/evals/models/$CONF.conf"
if [[ $STEP == timing ]]; then
    read -ra sizes <<< "${TIMING_SIZES:-49152}"
    [[ ${#sizes[@]} -gt 0 ]]
    for size in "${sizes[@]}"; do
        if [[ ! $size =~ ^[1-9][0-9]*$ ]] || (( size < 49152 || size + ${CAPTURE_TOKENS:-96} > CTX )); then
            echo "Measured prompt $size needs at least 49152 tokens and must fit context $CTX" >&2
            exit 2
        fi
    done
fi
test -f "/srv/noevia-models/$GGUF"
if docker ps --format "{{.Names}}" | grep -qx noevia-inference-llama-sycl-1; then
    echo "GPU1 is in use by production" >&2
    exit 90
fi
[[ -z $(docker ps -q --filter name=^eval-srv-) ]]
NAME=eval-srv-$CONF
PORT=18096
GPU2_TAG="$STEP $CONF/$RUN"
. "$LAD/gpu2.sh"
gpu2_args
G2STOP=$OUT/gpu2stop
R=$(getent group render | cut -d: -f3)
cleanup() {
    rc=$?
    touch "$G2STOP.done"
    if [[ -n $G2PID ]]; then wait "$G2PID" || true; fi
    docker logs "$NAME" > "$OUT/server.log" 2>&1 || true
    if (( rc != 0 )) && [[ -s "$OUT/server.log" ]]; then
        echo "=== server.log tail ($CONF/$RUN, rc=$rc) ===" >&2
        tail -n 25 "$OUT/server.log" >&2 || true
    fi
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    if [[ -s $G2STOP ]]; then
        cat "$G2STOP" >&2
        exit 96
    fi
    exit "$rc"
}
G2PID=
trap cleanup EXIT
gpu2_watch "$NAME" "$G2STOP" $$ & G2PID=$!
EXTRA_DENV="${SPEED5_EXTRA_DENV:-}"
EXTRA_ARGS="${SPEED5_EXTRA_ARGS:-}"
EFF_EXTRA="$EXTRA"
if [[ ${SPEED5_STRIP_SPEC:-0} == 1 ]]; then
    EFF_EXTRA=$(python3 -c '
import shlex, sys
toks = shlex.split(sys.argv[1])
out = []
i = 0
skip_val = {"--spec-type", "--spec-draft-n-max", "--spec-draft-n-min", "--spec-draft-p-min", "--model-draft", "--spec-draft-device", "--spec-draft-ngl", "--spec-draft-n-ubatch"}
while i < len(toks):
    if toks[i] in skip_val:
        i += 2
        continue
    out.append(toks[i])
    i += 1
print(" ".join(shlex.quote(x) for x in out))
' "$EFF_EXTRA")
fi
echo "img=$IMG gguf=$GGUF ctx=$CTX cap=$GPU2_GPU0_BUDGET_MIB env=[$DENV $EXTRA_DENV] extra=[$EFF_EXTRA $EXTRA_ARGS] split=[$X2]" | tee "$OUT/config"
cache_args=(--cache-ram 0)
if [[ ${SPEED5_ALLOW_CACHE:-0} == 1 ]]; then cache_args=(); fi
docker run -d --name "$NAME" $DENV $EXTRA_DENV $DEVA --group-add "$R" -p 127.0.0.1:$PORT:8080 \
    -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server "$IMG" \
    -m "/m/$GGUF" --alias "$CONF" --n-gpu-layers auto -fa on -np 1 -c "$CTX" --jinja --reasoning off \
    --metrics --no-webui --host 0.0.0.0 --port 8080 "${cache_args[@]}" $EFF_EXTRA $EXTRA_ARGS $X2 >/dev/null
ready=0
for ((i = 0; i < 150; i++)); do
    if curl -fsS --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok"'; then ready=1; break; fi
    if [[ -z $(docker ps -q --filter "name=^$NAME\$") ]]; then break; fi
    if (( i % 10 == 0 )); then echo "waiting for $CONF health"; fi
    sleep 2
done
if (( ready == 0 )); then
    docker logs --tail 40 "$NAME" >&2 || true
    exit 6
fi
if [[ -n ${REQUIRE_LOAD_MARKER:-} ]]; then
    if ! docker logs "$NAME" 2>&1 | awk -v marker="$REQUIRE_LOAD_MARKER" 'index($0, marker) { found=1; print } END { exit !found }'; then
        echo "candidate feature was not active: $REQUIRE_LOAD_MARKER" >&2
        exit 6
    fi
fi
echo "ready GPU0 VRAM $(gpu2_mine_gpu0_mib "$NAME") MiB"
curl -fsS --max-time 5 "http://127.0.0.1:$PORT/props" > "$OUT/props.json"
if [[ $STEP == timing ]]; then
    args=(--tokens "${CAPTURE_TOKENS:-96}")
    runs="${SPEED5_RUNS:-3}"
    if [[ -n ${SPEED5_CASES:-} ]]; then
        read -ra cases <<< "$SPEED5_CASES"
        for case_id in "${cases[@]}"; do
            if [[ $case_id =~ -([0-9]+)$ ]] && (( BASH_REMATCH[1] > runs )); then
                runs="${BASH_REMATCH[1]}"
            fi
        done
    fi
    args+=(--corpus "$LAD/ctx-corpus.txt" --idle 1 --sizes "${sizes[@]}" --runs "$runs" --timeout "${SPEED5_REQUEST_TIMEOUT:-1200}")
    if [[ -n ${SPEED5_CASES:-} ]]; then
        for case_id in "${cases[@]}"; do args+=(--case "$case_id"); done
    fi
    if [[ ${REQUIRE_DRAFT:-0} == 1 ]]; then args+=(--require-draft); fi
    CHECK=$W/wt/speed-ideas-5/tools/engine-token-check.py
    python3 -B "$CHECK" capture --port "$PORT" --label "$CONF/$RUN" \
        --out "$OUT/tokens.json" "${args[@]}"
    if [[ -n ${REQUIRE_RUNTIME_MARKER:-} ]]; then
        if ! docker logs "$NAME" 2>&1 | awk -v marker="$REQUIRE_RUNTIME_MARKER" 'index($0, marker) { found=1; print } END { exit !found }'; then
            echo "runtime feature marker missing: $REQUIRE_RUNTIME_MARKER" >&2
            exit 6
        fi
    fi
    if [[ ${SPEED5_REPEAT_CAPTURE:-0} == 1 ]]; then
        python3 -B "$CHECK" capture --port "$PORT" --label "$CONF/$RUN-repeat" \
            --out "$OUT/tokens-repeat.json" "${args[@]}"
        python3 -B "$CHECK" compare "$OUT/tokens.json" "$OUT/tokens-repeat.json"
    fi
fi
m=$(gpu2_mine_gpu0_mib "$NAME")
echo "final GPU0 VRAM $m MiB"
if (( m > GPU2_GPU0_BUDGET_MIB )) || [[ -s $G2STOP ]]; then exit 96; fi
if [[ $STEP == smoke ]]; then
    printf "%s\n" "$OUT" > "$OUT/smoke-passed"
    cp -f "$OUT/smoke-passed" "$DIR/results/$CONF/smoke-passed"
fi
