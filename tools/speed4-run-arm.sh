#!/bin/bash
# Start one scratch llama-server arm through evalq. Results stay with this experiment.
set -euo pipefail
W=$HOME/noevia-work
DIR=/srv/noevia-models/b50-scratch/speed4
LAD=$W/agents/newmodels2/ladder
CONF=${1:?conf}
STEP=${2:?smoke or timing}
RUN=${3:?run label}
[[ $CONF =~ ^ladder-speed4-[a-z0-9-]+$ && $RUN =~ ^[a-z0-9-]+$ ]]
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
mkdir "$OUT"
if [[ $STEP == timing && ${SPEED4_COMBINED:-0} != 1 && ! -s "$DIR/results/$CONF/smoke-passed" ]]; then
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
if docker ps --format '{{.Names}}' | grep -qx noevia-inference-llama-sycl-1; then
    echo "GPU1 is in use by production" >&2
    exit 90
fi
[[ -z $(docker ps -q --filter name=^eval-srv-) ]]
NAME=eval-srv-$CONF
PORT=18095
GPU2_TAG="$STEP $CONF"
. "$LAD/gpu2.sh"
gpu2_args
G2STOP=$OUT/gpu2stop
R=$(getent group render | cut -d: -f3)
cleanup() {
    rc=$?
    touch "$G2STOP.done"
    if [[ -n $G2PID ]]; then wait "$G2PID" || true; fi
    docker logs "$NAME" > "$OUT/server.log" 2>&1 || true
    if [[ -s $G2STOP ]]; then
        cat "$G2STOP" >&2
        exit 96
    fi
    exit "$rc"
}
G2PID=
trap cleanup EXIT
gpu2_watch "$NAME" "$G2STOP" $$ & G2PID=$!
echo "img=$IMG gguf=$GGUF ctx=$CTX cap=$GPU2_GPU0_BUDGET_MIB env=[$DENV] extra=[$EXTRA] split=[$X2]" | tee "$OUT/config"
cache_args=()
if [[ ${SPEED4_COMBINED:-0} == 1 ]]; then cache_args=(--cache-ram 0); fi
docker run -d --name "$NAME" $DENV $DEVA --group-add "$R" -p 127.0.0.1:$PORT:8080 \
    -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server "$IMG" \
    -m "/m/$GGUF" --alias "$CONF" --n-gpu-layers auto -fa on -np 1 -c "$CTX" --jinja --reasoning off \
    --metrics --no-webui --host 0.0.0.0 --port 8080 "${cache_args[@]}" $EXTRA $X2 >/dev/null
ready=0
for ((i = 0; i < 150; i++)); do
    if curl -fsS --max-time 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok"'; then ready=1; break; fi
    if [[ -z $(docker ps -q --filter "name=^$NAME\$") ]]; then break; fi
    if (( i % 10 == 0 )); then echo "waiting for $CONF health"; fi
    sleep 2
done
if (( ready == 0 )); then
    docker logs --tail 28 "$NAME" >&2 || true
    exit 6
fi
if [[ -n ${REQUIRE_LOAD_MARKER:-} ]]; then
    if ! docker logs "$NAME" 2>&1 | awk -v marker="$REQUIRE_LOAD_MARKER" 'index($0, marker) { found=1; print } END { exit !found }'; then
        echo "candidate feature was not active" >&2
        exit 6
    fi
fi
capture_memory() {
    docker exec "$NAME" sh -c 'if test -f /sys/fs/cgroup/memory.stat; then
        awk "/^(file|anon|pgmajfault|workingset_refault_file) /" /sys/fs/cgroup/memory.stat
    fi' > "$OUT/memory-$1.txt" 2>&1 || true
}
capture_memory before
echo "ready GPU0 VRAM $(gpu2_mine_gpu0_mib "$NAME") MiB"
curl -fsS --max-time 5 "http://127.0.0.1:$PORT/props" > "$OUT/props.json"
if [[ $STEP == timing ]]; then
    args=(--tokens "${CAPTURE_TOKENS:-96}")
    args+=(--corpus "$LAD/ctx-corpus.txt" --idle 1 --sizes "${sizes[@]}" --runs "${SPEED4_RUNS:-3}" --timeout "${SPEED4_REQUEST_TIMEOUT:-1200}")
    if [[ -n ${SPEED4_CASES:-} ]]; then
        read -ra cases <<< "$SPEED4_CASES"
        for case_id in "${cases[@]}"; do args+=(--case "$case_id"); done
    fi
    if [[ -n ${SPEED4_PROBS:-} ]]; then args+=(--n-probs "$SPEED4_PROBS"); fi
    if [[ ${REQUIRE_DRAFT:-0} == 1 ]]; then args+=(--require-draft); fi
    CHECK=$W/wt/speed-ideas-4/tools/engine-token-check.py
    python3 -B "$CHECK" capture --port "$PORT" --label "$CONF/$RUN" \
        --out "$OUT/tokens.json" "${args[@]}"
    if [[ ${SPEED4_COMBINED:-0} == 1 && ${SPEED4_REPEAT_CAPTURE:-1} == 1 ]]; then
        python3 -B "$CHECK" capture --port "$PORT" --label "$CONF/$RUN-repeat" \
            --out "$OUT/tokens-repeat.json" "${args[@]}"
        python3 -B "$CHECK" compare "$OUT/tokens.json" "$OUT/tokens-repeat.json"
    fi
fi
capture_memory after
m=$(gpu2_mine_gpu0_mib "$NAME")
echo "final GPU0 VRAM $m MiB"
if (( m > GPU2_GPU0_BUDGET_MIB )) || [[ -s $G2STOP ]]; then exit 96; fi
if [[ $STEP == smoke ]]; then
    printf '%s\n' "$OUT" > "$OUT/smoke-passed"
    cp --no-clobber "$OUT/smoke-passed" "$DIR/results/$CONF/smoke-passed"
fi
