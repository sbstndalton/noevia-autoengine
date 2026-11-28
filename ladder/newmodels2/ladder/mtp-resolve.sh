# ladder/mtp-resolve.sh: find the MTP draft head for a conf, or fall back to no MTP. (2026-11-20 B50, owner order)
# Source after the conf is loaded; call:  mtp_resolve
# Only acts when EXTRA asks for "--spec-type draft-mtp". Order of candidates (first usable file wins):
#   1 --model-draft already in EXTRA (kept if the file exists)   2 conf MTP_HEAD   3 ladder/mtp-heads.tsv (first prefix)
#   4 head inside the model file (builtin: nothing to add)       5 auto-scan: /srv/noevia-models/candidates/hf-downloads
#   dirs of the same model family (name stripped one "-" token at a time, 2 tokens minimum) holding mtp-*.gguf, Q4 first
#   6 nothing found: drop "--spec-type draft-mtp --spec-draft-n-max N" so the model runs without MTP (never a load failure).
# Sets MTP_NOTE (one line, also printed to stderr) so logs show which head was used.
mtp_resolve() {
  case " $EXTRA " in *" --spec-type draft-mtp "*) ;; *) return 0;; esac
  local M=/srv/noevia-models LADD; LADD=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
  local head="" cur=""
  cur=$(echo " $EXTRA " | sed -n 's/.* --model-draft \/m\/\([^ ]*\) .*/\1/p')
  if [ -n "$cur" ]; then [ -s "$M/$cur" ] && return 0; MTP_NOTE="MTP head $cur missing, searching another"; fi
  EXTRA=$(echo " $EXTRA " | sed 's/ --model-draft [^ ]* / /; s/^ //; s/ $//')
  if [ -n "${MTP_HEAD:-}" ]; then head=$MTP_HEAD; fi
  if [ -z "$head" ] && python3 "$LADD/mtp-tune-report.py" has-builtin "$M/$GGUF" 2>/dev/null; then head=builtin; fi
  if [ -z "$head" ] && [ -f "$LADD/mtp-heads.tsv" ]; then
    while IFS='|' read -r pre path _; do
      pre=$(echo $pre); path=$(echo $path); [ -z "$pre" ] && continue
      case $pre in \#*) continue;; esac
      case ${MODEL:-} in "$pre"*) head=$path; break;; esac
    done < "$LADD/mtp-heads.tsv"
  fi
  if [ -n "$head" ] && [ "$head" != builtin ] && [ ! -s "$M/$head" ]; then MTP_NOTE="${MTP_NOTE:-} listed head $head missing;"; head=""; fi
  if [ -z "$head" ]; then
    local key d f best="" rel; rel=$(dirname "$GGUF"); key=$(echo "$rel" | sed -n 's|^candidates/hf-downloads/\([^/]*\).*|\1|p')
    while [ -z "$best" ] && [ -n "$key" ] && [ "$(echo "$key" | tr -cd - | wc -c)" -ge 1 ]; do
      for d in "$M/candidates/hf-downloads/$key" "$M"/candidates/hf-downloads/"$key"-*; do
        [ -d "$d" ] || continue
        for f in $(ls "$d"/MTP/mtp-*.gguf "$d"/mtp-*.gguf 2>/dev/null | sort); do
          [ -s "$f" ] || continue
          case $(basename "$f") in *Q4*) best=$f; break 2;; esac
          [ -n "$best" ] || best=$f
        done
      done
      [ -n "$best" ] || key=${key%-*}
      case "$key" in *-*) ;; *) break;; esac
    done
    [ -n "$best" ] && head=${best#$M/}
  fi
  if [ -z "$head" ]; then
    EXTRA=$(echo " $EXTRA " | sed 's/ --spec-type draft-mtp / /; s/ --spec-draft-n-max [0-9]* / /; s/^ //; s/ $//')
    MTP_NOTE="${MTP_NOTE:-} MTP-FALLBACK: no draft head found for ${MODEL:-?}, running without MTP"
  elif [ "$head" = builtin ]; then MTP_NOTE="${MTP_NOTE:-} MTP head: builtin"
  else EXTRA="$EXTRA --model-draft /m/$head"; MTP_NOTE="${MTP_NOTE:-} MTP head: $head"; fi
  echo "[mtp-resolve] ${MODEL:-?}: $MTP_NOTE" >&2
}
