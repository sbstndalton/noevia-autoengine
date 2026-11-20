#!/bin/bash
# ladder/mtp-tune.sh CONF [NGL]     the work behind:  run-step.sh mtptune CONF
# MTP draft-depth tuner for one model conf (idea from MTPLX "tune --retune", see MTPLX-NOTES.md).
# It measures real decoding with no drafting, then with the model's MTP head at each draft depth, and keeps a
# depth only if it is faster than no drafting AND gives the same text at temperature 0.
#
# Arms, one server start each, same prompts in every arm (mixed-text corpus, about 1K and 4K prompt tokens,
# 3 runs each, 384 generated tokens, cold, seed 42):
#   base        no drafting                                  temperature 0 and the sampling temperature
#   g1..g4      draft depth 1..4, greedy draft (the default)  temperature 0 and the sampling temperature
#   p1..p4      draft depth 1..4, --spec-draft-sampling probabilistic (rejection sampling). Only the sampling
#               temperature: at temperature 0 the engine runs this exactly like the greedy draft.
#   base2       no drafting again, last. Control: is the text repeatable, did the speed drift.
# Output: ladder/results/mtptune/CONF/{summary.md,verdict.txt,results.json,arms/*}
#
# GPU runs must come through run-step.sh (it holds the guards: GPU1 only, GPU1-busy stop, smoke passed) and
# through evalq (it holds the lock). Started by hand this script refuses, except in mock mode:
#   MTPTUNE_MOCK=1 bash mtp-tune.sh CONF      fake server (mock-mtp-server.py), no GPU, no docker,
#                                             results in ladder/results/mtptune-mock/CONF
# Settings (environment, or the same names in the model conf):
#   MTPTUNE_DEPTHS="1 2 3 4"   MTPTUNE_MODES="greedy probabilistic"   MTPTUNE_TEMP=0.7 (0 = skip the second temperature)
#   MTPTUNE_SIZES=1024,4096    MTPTUNE_RUNS=3    MTPTUNE_MAX_TOKENS=384    MTPTUNE_MIN_GAIN=3 (percent)
#   MTP_HEAD=path under /srv/noevia-models | builtin     (else ladder/mtp-heads.tsv, else the model file's own header)
set -uo pipefail
MODEL=${1:?usage: mtp-tune.sh CONF [NGL]}; NGL=${2:--ngl 99}
LAD=$(cd "$(dirname "$0")" && pwd); EV=$HOME/noevia-work/evals
MOCK=${MTPTUNE_MOCK:-0}
log(){ echo "$(date -u +%FT%TZ) [ladder mtptune $MODEL] $*"; }
if [ "$MOCK" != 1 ] && [ "${LADDER_RUN_STEP:-}" != 1 ]; then
  log "refusing: start GPU runs with queue-model.sh CONF --steps mtptune (evalq), not by hand"; exit 93
fi
CONF=$EV/models/$MODEL.conf; [ -f "$CONF" ] || { log "no $CONF"; exit 2; }
DEPTHS=${MTPTUNE_DEPTHS:-1 2 3 4}; MODES=${MTPTUNE_MODES:-greedy probabilistic}; TEMP2=${MTPTUNE_TEMP:-}
SIZES=${MTPTUNE_SIZES:-1024,4096}; RUNS=${MTPTUNE_RUNS:-3}; MAXTOK=${MTPTUNE_MAX_TOKENS:-384}; MINGAIN=${MTPTUNE_MIN_GAIN:-3}
GGUF= DEV= SPLIT=none DENV= CTX=32768 EXTRA= REASONING=off IMG= SAMPLE= MTP_HEAD=${MTP_HEAD:-}
MTPTUNE_DEPTHS= MTPTUNE_MODES= MTPTUNE_TEMP= MTPTUNE_SIZES= MTPTUNE_RUNS= MTPTUNE_MAX_TOKENS= MTPTUNE_MIN_GAIN=
# shellcheck disable=SC1090
. "$CONF"
DEPTHS=${MTPTUNE_DEPTHS:-$DEPTHS}; MODES=${MTPTUNE_MODES:-$MODES}; TEMP2=${MTPTUNE_TEMP:-$TEMP2}
SIZES=${MTPTUNE_SIZES:-$SIZES}; RUNS=${MTPTUNE_RUNS:-$RUNS}; MAXTOK=${MTPTUNE_MAX_TOKENS:-$MAXTOK}; MINGAIN=${MTPTUNE_MIN_GAIN:-$MINGAIN}
[ "$DEV" = 1 ] || [ "$DEV" = both ] || { log "conf DEV=$DEV; the ladder runs on GPU1 only (DEV=1) or on both cards (DEV=both). Refusing."; exit 92; }
# two-card mode (gpu2.sh): DEV=both only under run-step.sh's guard; fit/split args are measured again per server start
GPU2_CUSHION_MIB=${GPU2_CUSHION_MIB:-1536}; GPU2_TAG="mtptune $MODEL"; . "$LAD/gpu2.sh"; DEVA="--device /dev/dri/renderD129"; X2=""
if [ "$DEV" = both ] && [ "$MOCK" != 1 ] && [ "${GPU2_OK:-0}" != 1 ]; then log "DEV=both runs only under run-step.sh's two-card guard. Refusing."; exit 93; fi
case " $EXTRA " in *" --spec-type "*|*" --model-draft "*|*" -md "*) log "conf EXTRA already sets drafting; mtptune needs a conf without it"; exit 2;; esac
for d in $DEPTHS; do case $d in [1-9]|1[0-6]) ;; *) log "bad depth '$d'"; exit 2;; esac; done
# sampling temperature for the second measurement: the conf's own (SAMPLE="--temperature X"), else 0.7
if [ -z "$TEMP2" ]; then
  TEMP2=$(echo " $SAMPLE " | sed -n 's/.* --temp\(erature\)\{0,1\} \([0-9.]*\) .*/\2/p'); TEMP2=${TEMP2:-0.7}
fi
case $TEMP2 in 0|0.0|off|none) TEMP2=;; esac
QUESTION="Task: write a detailed report on the material above in plain prose, at least 500 words. Go through the material in order and describe each part."

# which MTP head: conf MTP_HEAD, else ladder/mtp-heads.tsv (first matching conf-name prefix), else a head inside the model file
HEAD=$MTP_HEAD
if [ -z "$HEAD" ] && [ -f "$LAD/mtp-heads.tsv" ]; then
  while IFS='|' read -r pre path _; do
    pre=$(echo $pre); path=$(echo $path); [ -z "$pre" ] && continue
    case $pre in \#*) continue;; esac
    case $MODEL in "$pre"*) HEAD=$path; break;; esac
  done < "$LAD/mtp-heads.tsv"
fi
if [ -z "$HEAD" ] && [ "$MOCK" != 1 ] && python3 "$LAD/mtp-tune-report.py" has-builtin "/srv/noevia-models/$GGUF"; then HEAD=builtin; fi
[ "$MOCK" = 1 ] && HEAD=${HEAD:-builtin}
[ -n "$HEAD" ] || { log "no MTP head known for $MODEL: set MTP_HEAD in the conf or add a row to ladder/mtp-heads.tsv"; exit 2; }
if [ "$HEAD" != builtin ] && [ "$MOCK" != 1 ]; then [ -f "/srv/noevia-models/$HEAD" ] || { log "MTP head file missing: $HEAD"; exit 2; }; fi

if [ "$MOCK" = 1 ]; then OUT=$LAD/results/mtptune-mock/$MODEL; PORT=${MTPTUNE_PORT:-18096}; else OUT=$LAD/results/mtptune/$MODEL; PORT=18095; fi
NAME=eval-srv-$MODEL; BASE=http://127.0.0.1:$PORT
if [ "$MOCK" = 1 ]; then
  # the fake server must never share a port with a real eval server (18095) or with anything else that listens
  [ "$PORT" != 18095 ] || { log "mock mode refuses port 18095 (the real eval server's port)"; exit 2; }
  if ss -ltn 2>/dev/null | grep -q ":$PORT "; then log "port $PORT is in use; mock mode refuses it"; exit 2; fi
  OKPAT='"mock"'
else OKPAT='"ok"'; fi
[ -f "$LAD/timing-corpus.txt" ] || python3 "$LAD/build-corpus.py" "$LAD/timing-corpus.txt" || exit 2
if [ "$MOCK" != 1 ]; then
  [ -n "$IMG" ] || { log "conf sets no IMG. Refusing."; exit 2; }
  if docker ps -q --filter name=^eval-srv- | grep -q .; then log "another eval-srv container is running"; exit 3; fi
  timeout 60 docker rm -f "$NAME" >/dev/null 2>&1
  R=$(getent group render | cut -d: -f3)
fi
# a re-run replaces the old arms; keep the previous run beside it once
if [ -d "$OUT/arms" ]; then rm -rf "$OUT/previous"; mkdir -p "$OUT/previous"; mv "$OUT"/arms "$OUT"/*.md "$OUT"/*.txt "$OUT"/*.json "$OUT/previous/" 2>/dev/null; fi
mkdir -p "$OUT/arms"
echo "$(date -u +%FT%TZ) img=$IMG gguf=$GGUF head=$HEAD dev=$DEV ctx=$CTX denv=[$DENV] reasoning=$REASONING ngl=[$NGL] extra=[$EXTRA] depths=[$DEPTHS] modes=[$MODES] temp2=[$TEMP2] sizes=$SIZES runs=$RUNS max_tokens=$MAXTOK mock=$MOCK" > "$OUT/run-config.txt"

CUR=; MOCKPID=
stop_server(){ # save the server log into the arm folder, then remove the server
  if [ "$MOCK" = 1 ]; then [ -n "$MOCKPID" ] && kill "$MOCKPID" 2>/dev/null; MOCKPID=; return 0; fi
  [ -n "$CUR" ] && timeout 60 docker logs "$NAME" > "$CUR/server.log" 2>&1
  timeout 60 docker rm -f "$NAME" >/dev/null 2>&1; return 0
}
trap 'stop_server' EXIT
start_server(){ # $1 depth, $2 mode, $3 draft flags
  local i
  if [ "$MOCK" = 1 ]; then
    python3 "$LAD/mock-mtp-server.py" "$PORT" "$1" "$2" & MOCKPID=$!
  else
    if [ "$DEV" = both ]; then gpu2_args || { log "two-card start check refused (see the line above)"; return 5; }; fi
    # same server flags as the timing step, plus the draft flags of this arm
    # shellcheck disable=SC2086
    docker run -d --name "$NAME" $DENV $DEVA --group-add "$R" -p 127.0.0.1:$PORT:8080 \
      -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server "$IMG" \
      -m "/m/$GGUF" --alias "$MODEL" $NGL -fa on -ub 1024 -np 1 -c "$CTX" --jinja --reasoning "$REASONING" \
      --metrics --no-webui --host 0.0.0.0 --port 8080 $EXTRA $3 $X2 >/dev/null || { log "docker run failed"; return 5; }
  fi
  for i in $(seq 1 200); do
    curl -s -m2 "$BASE/health" | grep -q "$OKPAT" && return 0
    if [ "$MOCK" = 1 ]; then kill -0 "$MOCKPID" 2>/dev/null || { log "mock server exited"; return 6; }; sleep 0.2
    else docker ps -q --filter "name=^${NAME}\$" | grep -q . || { log "server exited"; docker logs "$NAME" 2>&1 | tail -15; return 6; }; sleep 3; fi
  done
  log "server did not become healthy"; return 6
}
run_arm(){ # $1 arm name, $2 depth, $3 mode, $4.. temperatures
  local arm=$1 depth=$2 mode=$3; shift 3
  local A=$OUT/arms/$arm DR="" t rc st=ok
  mkdir -p "$A"; CUR=$A
  if [ "$depth" -gt 0 ]; then
    DR="--spec-type draft-mtp --spec-draft-n-max $depth"
    [ "$HEAD" != builtin ] && DR="$DR --model-draft /m/$HEAD"
    [ "$mode" = probabilistic ] && DR="$DR --spec-draft-sampling probabilistic"
  fi
  log "arm $arm: depth=$depth mode=$mode temps=[$*] draft flags=[$DR]"
  if start_server "$depth" "$mode" "$DR"; then
    # one short warm-up so the first timed request does not pay first-request start-up cost
    curl -s -m 300 "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
      -d '{"model":"'"$MODEL"'","temperature":0,"max_tokens":16,"cache_prompt":false,"messages":[{"role":"user","content":"Say hi."}]}' >/dev/null
    for t in "$@"; do
      curl -s -m 20 "$BASE/metrics" > "$A/metrics-before-t$t.txt"
      python3 "$LAD/stream-timing.py" --model "$MODEL" --out "$A/t$t" --base "$BASE" --sizes "$SIZES" --runs "$RUNS" \
        --max-tokens "$MAXTOK" --question "$QUESTION" --temperature "$t" --full-answers \
        --note "mtptune arm=$arm depth=$depth mode=$mode img=$IMG gguf=$GGUF head=$HEAD extra=[$EXTRA]" 2>&1 | grep -v -e '^|' -e '^#' -e '^Cold requests' -e '^$' | tee "$A/t$t.log"
      rc=${PIPESTATUS[0]}
      curl -s -m 20 "$BASE/metrics" > "$A/metrics-after-t$t.txt"
      [ "$rc" = 0 ] || st=request_errors
      log "arm $arm temp $t finished rc=$rc"
    done
  else
    st=start_failed
  fi
  stop_server; CUR=
  printf '{"arm":"%s","depth":%s,"mode":"%s","status":"%s","draft_flags":"%s"}\n' "$arm" "$depth" "$mode" "$st" "$DR" > "$A/arm.json"
  [ "$MOCK" = 1 ] || sleep 3
  [ "$st" = ok ]
}

run_arm base 0 none 0 $TEMP2 || { log "the no-drafting baseline failed; stopping"; python3 "$LAD/mtp-tune-report.py" report --out "$OUT" --model "$MODEL" --min-gain "$MINGAIN" >/dev/null 2>&1; exit 6; }
for mode in $MODES; do
  case $mode in
    greedy)        for d in $DEPTHS; do run_arm "g$d" "$d" greedy 0 $TEMP2 || log "arm g$d did not finish cleanly; it cannot win"; done;;
    probabilistic) [ -n "$TEMP2" ] || { log "no sampling temperature, so no probabilistic arms"; continue; }
                   for d in $DEPTHS; do run_arm "p$d" "$d" probabilistic "$TEMP2" || log "arm p$d did not finish cleanly"; done;;
    *) log "unknown mode '$mode' skipped";;
  esac
done
run_arm base2 0 none 0 $TEMP2 || log "the closing baseline did not finish cleanly; the control is missing"
python3 "$LAD/mtp-tune-report.py" report --out "$OUT" --model "$MODEL" --min-gain "$MINGAIN"; rc=$?
log "report rc=$rc; verdict: $(cat "$OUT/verdict.txt" 2>/dev/null)"
exit $rc
