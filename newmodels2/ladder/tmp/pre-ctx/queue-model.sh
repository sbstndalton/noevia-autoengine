#!/bin/bash
# ladder/queue-model.sh CONF [--steps smoke,p1,timing] [--dry]
# Queue the standard ladder set for one model conf through evalq: smoke, then P1 quality, then the streaming
# timing run (first reasoning token and first visible answer token, at about 1K, 4K and 14K prompt tokens).
#   CONF   name of ~/noevia-work/evals/models/CONF.conf; must start with "ladder-" and set DEV=1 (GPU1 only).
#   --steps  other step lists, e.g. --steps know100 (100-item knowledge extension, for a close quant decision)
#            or --steps p1 (re-run one step). P1, timing and know100 skip themselves unless the smoke passed.
#            --steps mtptune: MTP draft-depth tuner (needs an MTP head: ladder/mtp-heads.tsv, or one inside the model file).
# Jobs are named NNNN-ladder-<model>-<step>, NNNN from 0400 up, and run in that order, one at a time,
# under the b50 lock. Nothing is started here; evalq picks the jobs up.
set -euo pipefail
LAD=$(cd "$(dirname "$0")" && pwd); EV=$HOME/noevia-work/evals
MODEL=${1:?usage: queue-model.sh CONF [--steps a,b] [--dry]}; shift
STEPS=smoke,p1,timing; DRY=0
while [ $# -gt 0 ]; do case $1 in --steps) STEPS=$2; shift 2;; --dry) DRY=1; shift;; *) echo "unknown option $1"; exit 2;; esac; done
case $MODEL in ladder-*) ;; *) echo "conf name must start with ladder-"; exit 2;; esac
CONF=$EV/models/$MODEL.conf; [ -f "$CONF" ] || { echo "no $CONF"; exit 2; }
GGUF= DEV= IMG= EXTRA=
. "$CONF"
[ "$DEV" = 1 ] || { echo "$MODEL: DEV=$DEV, the ladder is GPU1 only (DEV=1)"; exit 2; }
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
  know100:0) echo "10800 120 2400";; know100:1) echo "14400 200 2400";;
  mtptune:0) echo "4800 45 900";;  mtptune:1) echo "10800 150 1200";;
  *) echo "unknown step $1" >&2; return 1;; esac; }
next(){ local n; n=$(ls "$EV"/queue "$EV"/running "$EV"/done "$EV"/failed "$EV"/held "$EV"/cancelled 2>/dev/null | grep -E '^[0-9]{4}-ladder-' | cut -c1-4 | LC_ALL=C sort -n | tail -1); n=$(( 10#${n:-399} + 1 )); [ $n -lt 400 ] && n=400; printf '%04d' $n; }
IFS=, read -ra LIST <<< "$STEPS"
for step in "${LIST[@]}"; do
  read -r tmo est idle <<< "$(budget "$step")"
  f=$EV/queue/$(next)-ladder-$SHORT-$step.job
  body="#!/bin/bash
# evalq: timeout=$tmo est=$est idle=$idle lock=yes containers=eval-srv-$MODEL
# enqueued $(date -u +%FT%TZ) by ladder/queue-model.sh
bash $LAD/run-step.sh $step $MODEL"
  if [ $DRY = 1 ]; then echo "--- would write $f"; echo "$body"; continue; fi
  mkdir -p "$LAD/tmp"
  printf '%s\n' "$body" > "$LAD/tmp/.job.$$" && mv "$LAD/tmp/.job.$$" "$f" || { echo "could not write $f"; exit 1; }
  echo "queued $f"
done
