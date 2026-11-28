# sourced by bench.sh / srv.sh / ctxrun.sh
# bw_overlaps EST_MIN: true if [now, now+EST_MIN] touches the backup window BW_START..BW_END (UTC HHMM,
# same defaults as evalq) today or tomorrow. A run that would still be going at BW_START is refused.
# NOW_EPOCH overrides the clock (tests).
bw_overlaps(){
  local est=$1 t s e ws we off
  t=$(date -u -d "@${NOW_EPOCH:-$(date +%s)}" +%H%M)
  s=$(( 10#${t:0:2} * 60 + 10#${t:2:2} )); e=$(( s + est ))
  ws=$(( 10#${BW_START:-0800} / 100 * 60 + 10#${BW_START:-0800} % 100 ))
  we=$(( 10#${BW_END:-0830} / 100 * 60 + 10#${BW_END:-0830} % 100 ))
  for off in 0 1440; do
    [ $s -lt $(( we + off )) ] && [ $e -gt $(( ws + off )) ] && return 0
  done
  return 1
}
# rm_wait NAME: force-remove a container by exact name, every docker call bounded, verify it is gone
rm_wait(){
  local n=$1 i
  for i in 1 2 3 4 5 6; do
    timeout 30 docker ps -a -q --filter "name=^${n}\$" 2>/dev/null | grep -q . || return 0
    timeout -k 10 60 docker rm -f "$n" >/dev/null 2>&1; sleep 2
  done
  echo "ERROR: container $n still present" >&2; return 1
}
running(){ timeout 30 docker ps -q --filter "name=^${1}\$" 2>/dev/null | grep -q .; }
