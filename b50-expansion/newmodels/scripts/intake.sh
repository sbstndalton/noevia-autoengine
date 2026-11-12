#!/bin/bash
# usage: intake.sh NAME REPO   -- run model-intake for a downloaded model (hooked into dl*.py after ALLDONE; never fails the caller).
# Writes newmodels/intake/NAME.intake.md; compares against evals/models/NAME.conf when it exists. Offline-safe: errors are logged only.
NM=~/noevia-work/newmodels; T=~/noevia-work/evals/tools/model-intake/target/release/model-intake; N=$1; R=$2
G=$(find /srv/noevia-models/candidates/hf-downloads/$N -name '*.gguf' 2>/dev/null | sort | head -1)
[ -x $T ] && [ -n "$G" ] || { echo "intake skipped for $N (no binary or gguf)"; exit 0; }
C=""; [ -f ~/noevia-work/evals/models/$N.conf ] && C="--conf $HOME/noevia-work/evals/models/$N.conf"
timeout 300 $T --name $N --gguf "$G" --repo "$R" $C --out $NM/intake >> $NM/logs/intake.log 2>&1 || echo "intake failed for $N" >> $NM/logs/intake.log
exit 0
