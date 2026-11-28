#!/bin/bash
# ladder/queue-model.sh CONF [--steps smoke,p1,timing,ctx]   (default includes ctx: the 128K floor is always tested, owner 2026-11-17)
# was: [--steps smoke,p1,timing] [--front] [--force] [--dry]
# Queue the standard ladder set for one model conf through evalq: smoke, then P1 quality, then the streaming
# timing run (first reasoning token and first visible answer token, at about 1K, 4K and 14K prompt tokens).
#   CONF   name of ~/noevia-work/evals/models/CONF.conf; must start with "ladder-" and set DEV=1 (GPU1 only) or DEV=both
#          (both cards plus RAM, two-card guard in gpu2.sh; see TWO-GPU.md).
#   --steps  other step lists, e.g. --steps know100 (100-item knowledge extension, for a close quant decision)
#            or --steps p1 (re-run one step). P1, timing and know100 skip themselves unless the smoke passed.
#            --steps mtptune: MTP draft-depth tuner (needs an MTP head: ladder/mtp-heads.tsv, or one inside the model file).
#            --steps ctx: long-context filled needle test (ctx-run.sh), one job per size: 65536, 131072, then the native
#            maximum if it is larger. A size above the model's native maximum is never queued (no context extension);
#            a size is skipped when a smaller one failed. --steps ctx-131072: one size. --steps ctxwalk: the whole
#            walk as one job. Estimates come from the model's measured prompt speed (ctx-plan.py). No smoke gate.
#            --steps p1card: one P1 run with the model card's sampling and thinking on (CARD-SETTINGS.md, tag ladder-p1card).
#            --steps p1cardsplit: the same as nine jobs, one per P1 task (p1card-<task>), for slow models: shorter jobs fit
#            around the backup window and lose less on a restart. --est MIN sets the whole p1card estimate (minutes);
#            each split job gets its task's share of it. Timeout = twice the estimate.
#            --est also sets estimate and timeout (twice it) of the other non-ctx steps of the call (slow GPU1 + RAM models).
#   --force  ctx steps only: run the size even though a smaller size failed (to learn whether it loads).
#   --front  put the jobs ahead of the queued numbered jobs (named <N-1>aa, <N-1>ab, ... where N is the first
#            queued number). The running job is not touched.
# Jobs are named NNNN-ladder-<model>-<step>, NNNN from 0400 up, and run in that order, one at a time,
# under the b50 lock. Nothing is started here; evalq picks the jobs up.
set -euo pipefail
LAD=$(cd "$(dirname "$0")" && pwd); EV=$HOME/noevia-work/evals
MODEL=${1:?usage: queue-model.sh CONF [--steps a,b] [--dry]}; shift
STEPS=smoke,p1,timing,ctx-131072; DRY=0; FRONT=0; FORCE=0; CARDEST=
while [ $# -gt 0 ]; do case $1 in --steps) STEPS=$2; shift 2;; --dry) DRY=1; shift;; --front) FRONT=1; shift;; --force) FORCE=1; shift;; --est) CARDEST=$2; shift 2;; *) echo "unknown option $1"; exit 2;; esac; done
case $CARDEST in ''|*[!0-9]*) [ -z "$CARDEST" ] || { echo "--est takes whole minutes"; exit 2; };; esac
case $MODEL in ladder-*) ;; *) echo "conf name must start with ladder-"; exit 2;; esac
CONF=$EV/models/$MODEL.conf; [ -f "$CONF" ] || { echo "no $CONF"; exit 2; }
GGUF= DEV= IMG= EXTRA=
. "$CONF"
[ "$DEV" = 1 ] || [ "$DEV" = both ] || { echo "$MODEL: DEV=$DEV, the ladder takes DEV=1 (GPU1 only) or DEV=both (two cards)"; exit 2; }
[ -n "$IMG" ] || { echo "$MODEL: conf sets no IMG"; exit 2; }
[ -f "/srv/noevia-models/$GGUF" ] || { echo "$MODEL: model file not on disk yet: $GGUF"; exit 2; }
docker image inspect "$IMG" >/dev/null 2>&1 || { echo "$MODEL: image $IMG not present"; exit 2; }
SHORT=${MODEL#ladder-}
# budget per step: timeout s, estimate min (the estimate feeds evalq's backup-window guard), idle s.
# Models that spill into RAM (--fit) are several times slower, so they get the Flint budgets.
BIG=0; case " $EXTRA " in *" --fit on "*) BIG=1;; esac
budget(){ case $1:$BIG in
  smoke:0) echo "2400 15 900";;   smoke:1) echo "3600 35 900";;
  p1:0)    echo "7200 60 2400";;  p1:1)    echo "10800 170 2400";;
  timing:0) echo "1800 10 900";;  timing:1) echo "3600 30 1200";;
  know100:0) echo "16200 200 2400";; know100:1) echo "21600 300 2400";;
  know100g:0) echo "10800 140 2400";; know100g:1) echo "14400 220 2400";;
  mtptune:0) echo "4800 45 900";;  mtptune:1) echo "10800 150 1200";;
  # p1card: thinking on, answers up to 32K tokens. A single thinking sample can take an hour on a slow model, and
  # inspect writes nothing meanwhile, so the idle limit is long. Use --est with a figure from the model's decode speed.
  p1card:0) echo "28800 300 3600";;  p1card:1) echo "43200 600 7200";;
  ctx*) echo "plan";;              # ctx, ctx-SIZE, ctxwalk: timeout, estimate and idle come per size from ctx-plan.py
  *) echo "unknown step $1" >&2; return 1;; esac; }
next(){ local n; n=$(ls "$EV"/queue "$EV"/running "$EV"/done "$EV"/failed "$EV"/held "$EV"/cancelled 2>/dev/null | grep -E '^[0-9]{4}-ladder-' | cut -c1-4 | LC_ALL=C sort -n | tail -1); n=$(( 10#${n:-399} + 1 )); [ $n -lt 400 ] && n=400; printf '%04d' $n; }
# --front: ids <N-1>aa, <N-1>ab, ... sort ahead of the first queued numbered job N and after earlier --front jobs
FRONTBASE=; FI=0; ABC=abcdefghijklmnopqrstuvwxyz
if [ $FRONT = 1 ]; then
  first=$(ls "$EV"/queue 2>/dev/null | grep -E '^[0-9]{4}-.*\.job$' | LC_ALL=C sort | head -1 | cut -c1-4 || true)
  if [ -n "$first" ]; then
    FRONTBASE=$(printf '%04d' $(( 10#$first - 1 )))
    last=$(ls "$EV"/queue "$EV"/running "$EV"/done "$EV"/failed "$EV"/held "$EV"/cancelled 2>/dev/null | grep -E "^${FRONTBASE}[a-z]{2}-" | cut -c5-6 | LC_ALL=C sort | tail -1 || true)
    if [ -n "$last" ]; then a=${ABC%%"${last:0:1}"*}; b=${ABC%%"${last:1:1}"*}; FI=$(( ${#a} * 26 + ${#b} + 1 )); fi
  fi
fi
write_job(){ # name-suffix timeout est idle command...
  local sfx=$1 tmo=$2 est=$3 idle=$4 id f body; shift 4
  if [ -n "$FRONTBASE" ]; then id=$FRONTBASE${ABC:$(( FI / 26 )):1}${ABC:$(( FI % 26 )):1}; FI=$(( FI + 1 )); else id=$(next); fi
  f=$EV/queue/$id-ladder-$SHORT-$sfx.job
  body="#!/bin/bash
# evalq: timeout=$tmo est=$est idle=$idle lock=yes containers=eval-srv-$MODEL
# enqueued $(date -u +%FT%TZ) by ladder/queue-model.sh
$*"
  if [ $DRY = 1 ]; then echo "--- would write $f"; echo "$body"; return 0; fi
  mkdir -p "$LAD/tmp"
  printf '%s\n' "$body" > "$LAD/tmp/.job.$$" && mv "$LAD/tmp/.job.$$" "$f" || { echo "could not write $f"; exit 1; }
  echo "queued $f"
}
# share of a whole p1card run per P1 task, per mille (expected thinking tokens: 8-15 items each, answers up to 32K)
P1SHARE="mmlu_pro:60 gpqa:150 ifeval:40 svg_art:190 math:120 math_tools:120 humaneval:100 humaneval_tools:150 mbpp:70"
IFS=, read -ra LIST <<< "$STEPS"
for step in "${LIST[@]}"; do
  if [ "$step" = p1card ] || [ "$step" = p1cardsplit ]; then
    read -r tmo est idle <<< "$(budget p1card)"
    [ -n "$CARDEST" ] && { est=$CARDEST; tmo=$(( est * 120 )); [ "$idle" -lt 3600 ] && idle=3600; }
    if [ "$step" = p1card ]; then write_job p1card "$tmo" "$est" "$idle" "bash $LAD/run-step.sh p1card $MODEL"; continue; fi
    for ts in $P1SHARE; do
      t=${ts%%:*}; e=$(( est * ${ts#*:} / 1000 + 10 )); [ $e -lt 20 ] && e=20; to=$(( e * 120 )); [ $to -lt 3600 ] && to=3600
      write_job "p1card-$t" "$to" "$e" "$idle" "bash $LAD/run-step.sh p1card $MODEL $t"
    done
    continue
  fi
  b=$(budget "$step")
  if [ "$b" = plan ]; then
    pre=; [ $FORCE = 1 ] && pre="CTX_FORCE=1 "
    sizes=; case $step in ctx-*) sizes=${step#ctx-};; ctx|ctxwalk) ;; *) echo "unknown step $step" >&2; exit 1;; esac
    planout=$(bash "$LAD/ctx-run.sh" --plan "$MODEL" $sizes) || { echo "$planout"; echo "$MODEL: no context plan"; exit 1; }
    echo "$planout" | grep '^#' | sed "s/^# /$MODEL: /" || true
    rows=$(echo "$planout" | grep -v '^#' || true)
    [ -n "$rows" ] || { echo "$MODEL: no size to queue"; exit 1; }
    if [ "$step" = ctxwalk ]; then
      read -r tmo est <<< "$(echo "$rows" | awk -F'\t' '{t+=$3; e+=$2} END{print t, e}')"
      write_job ctxwalk "$tmo" "$est" 900 "bash $LAD/run-step.sh ctxwalk $MODEL"
    else
      while IFS=$'\t' read -r size est tmo idle note; do
        echo "$MODEL: size $size, estimate $est min ($note)"
        write_job "ctx-$size" "$tmo" "$est" "$idle" "${pre}bash $LAD/run-step.sh ctx $MODEL $size"
      done <<< "$rows"
    fi
    continue
  fi
  read -r tmo est idle <<< "$b"
  [ -n "$CARDEST" ] && { est=$CARDEST; tmo=$(( est * 120 )); [ "$idle" -lt 3600 ] && idle=3600; }
  write_job "$step" "$tmo" "$est" "$idle" "bash $LAD/run-step.sh $step $MODEL"
done
