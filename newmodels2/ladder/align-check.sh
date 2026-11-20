#!/usr/bin/env bash
# ladder/align-check.sh: zero-AI goal-alignment audit of queued + running evalq jobs (owner 2026-11-19).
# Prints one line per violation; "ALIGNED" if none. Rules: all cards for mid/flagship (DEV=both),
# dense models = tensor split, timing runs use MTP when the model has a head, no jobs for dropped models.
E=~/noevia-work/evals; LAD=~/noevia-work/agents/newmodels2/ladder; M=$E/models
SMALL='lfm3|gemma4-e4b|gemma4-e2b|qwen35-4b|qwen35-9b|kvhot|vkprod'
BIGMOE='flash|flashnext|fn-|bolt74b'
BELOWQ4='iq3|iq2|-q3|-q2|q3_|q2_'
DENSE='qwen38-27b|gemma4-31b|gemma4-12b'
DROPPED='dory|glm-4.7|lfm3-omni|gemma4-e2b|bolt-e4b|gemma4-12b'
n=0
for j in $E/running/*.job $E/queue/*.job; do
  [ -f "$j" ] || continue
  line=$(grep -m1 -oE 'run-step.sh [a-z0-9-]+ ladder-[A-Za-z0-9._-]+' "$j") || continue
  step=$(echo "$line" | awk '{print $2}'); conf=$(echo "$line" | awk '{print $3}')
  f=$M/$conf.conf; [ -f "$f" ] || { echo "NOCONF $(basename $j)"; n=$((n+1)); continue; }
  DEV=; SPLIT=; EXTRA=; GGUF=; . "$f" 2>/dev/null
  where=$([ "${j#$E/running}" != "$j" ] && echo running || echo queued)
  if ! echo "$conf" | grep -qiE "$BIGMOE" && echo "$conf" | grep -qiE "$BELOWQ4"; then echo "BELOW-Q4-FLOOR $where $(basename $j)"; n=$((n+1)); fi
  echo "$conf" | grep -qE "$DROPPED" && { echo "DROPPED-MODEL $where $(basename $j)"; n=$((n+1)); }
  if ! echo "$conf" | grep -qE "$SMALL"; then
    [ "$DEV" = both ] || { echo "ONE-CARD $where $(basename $j) (DEV=$DEV)"; n=$((n+1)); }
    if echo "$conf" | grep -qE "$DENSE" && [ "$SPLIT" != tensor ] && [ "$step" != p1 ] && [ "$step" != smoke ]; then
      echo "DENSE-NOT-TENSOR $where $(basename $j) (SPLIT=$SPLIT)"; n=$((n+1)); fi
  fi
  if [ "$step" = timing ]; then
    head=""; echo "$GGUF" | grep -qiE 'mtp|qwen3\.[68]' && head=builtin
    [ -z "$head" ] && head -c 16000000 "/srv/noevia-models/$GGUF" 2>/dev/null | grep -aq nextn_predict_layers && head=builtin
    while read -r p h; do [ -n "$p" ] && [ "${p#\#}" = "$p" ] && case "$conf" in $p*) head=$h;; esac; done < <(sed 's/|/ /' $LAD/mtp-heads.tsv 2>/dev/null)
    if [ -n "$head" ] && ! echo " $EXTRA " | grep -q -- "--spec-type"; then echo "NO-MTP $where $(basename $j) (head: $head)"; n=$((n+1)); fi
  fi
done
t=0; for f in $E/queue/*.job; do e=$(grep -o "est=[0-9]*" $f | cut -d= -f2); t=$((t+${e:-0})); done
[ $((t/60)) -gt 48 ] && { echo "OVER-BUDGET queue est $((t/60)) h > 48"; n=$((n+1)); }
[ $n = 0 ] && echo ALIGNED
