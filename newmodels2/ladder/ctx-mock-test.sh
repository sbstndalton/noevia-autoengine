#!/bin/bash
# ladder/ctx-mock-test.sh: every end state of the `ctx` step against the fake server (no GPU, free port, results/ctx-mock/).
# Prints one line per case: OK or WRONG, the exit code and the state file. Exit 0 only if every case is as expected.
cd "$(dirname "$0")" || exit 2
C=ladder-lfm3-1.7b-q8; O=ladder-lfm3-omni-2b-q8; R=results/ctx-mock; bad=0
rm -rf "$R"
t(){ # label expected_rc expected_state_regex conf size [env...]
  local label=$1 erc=$2 est=$3 conf=$4 size=$5; shift 5
  env CTX_MOCK=1 "$@" bash ctx-run.sh "$conf" "$size" > "tmp/ctx-mock-$$.log" 2>&1; local rc=$?
  local st; st=$(cat "$R/$conf/$size/state" 2>/dev/null || echo "(no state file)")
  if [ "$rc" = "$erc" ] && echo "$st" | grep -qE "$est"; then echo "OK    $label: rc=$rc state=[$st]"; else echo "WRONG $label: rc=$rc (want $erc) state=[$st] (want /$est/)"; sed 's/^/        /' "tmp/ctx-mock-$$.log" | tail -12; bad=1; fi
}
mkdir -p tmp
t "all needles"                 0  '^pass'                         $C 65536  CTX_FORCE=1
grep -q '"kv_location": "gpu"' $R/$C/65536/result.json && grep -q '"recalled": 10' $R/$C/65536/result.json && echo "OK    result.json: 10 recalled, KV on gpu" || { echo "WRONG result.json content"; bad=1; }
python3 - <<PY || bad=1
import json; r=json.load(open("$R/$C/65536/result.json")); f=r["prompt_tokens"]/r["ctx"]
print(("OK   " if 0.88<=f<=0.90 else "WRONG"), "prompt fill %.3f of the context (%d tokens), depths %s" % (f, r["prompt_tokens"], r["depths"])); raise SystemExit(0 if 0.88<=f<=0.90 else 1)
PY
t "three needles missed"        20 '^fail: needles missed \(7 of 10' $C 65536  CTX_FORCE=1 CTX_MOCK_MODE=miss
t "cut off at the cap"          21 '^fail: cut off'                $C 65536  CTX_FORCE=1 CTX_MOCK_MODE=capped
t "thinks, then answers"        0  '^pass'                         $C 65536  CTX_FORCE=1 CTX_MOCK_MODE=think
t "server does not start"       6  '^fail: did not load'           $C 65536  CTX_FORCE=1 CTX_MOCK_LOAD=fail
t "GPU out of memory, RAM ok"   0  '^pass'                         $C 65536  CTX_FORCE=1 CTX_MOCK_LOAD=oom-unless-ram
grep -q '"kv_location": "ram"' $R/$C/65536/result.json && grep -q 'retried once' $R/$C/65536/summary.md && echo "OK    RAM retry is recorded (KV in system RAM)" || { echo "WRONG RAM retry not recorded"; bad=1; }
t "out of memory both ways"     6  '^fail: out of memory'          $C 65536  CTX_FORCE=1 CTX_MOCK_LOAD=oom
t "dies mid-test, out of memory, RAM ok" 0 '^pass'                 $C 65536  CTX_FORCE=1 CTX_MOCK_MODE=die CTX_MOCK_LOAD=oom-on-die
t "dies mid-test, no memory error" 23 '^fail: request failed'      $C 65536  CTX_FORCE=1 CTX_MOCK_MODE=die
t "never answers (deadline 8 s)" 22 '^fail: timed out'             $C 65536  CTX_FORCE=1 CTX_MOCK_MODE=slow CTX_DEADLINE=8
t "server is not the mock"      25 '^fail: refused: mock test'     $C 65536  CTX_FORCE=1 CTX_MOCK_MODE=notmock
t "server reports another context" 27 '^fail: did not load at this size' $C 65536 CTX_FORCE=1 CTX_MOCK_MODE=wrongctx
t "too little free memory"      4  '^fail: refused: free system memory' $C 65536 CTX_FORCE=1 CTX_MIN_FREE_GB=500
t "size above the native maximum" 94 '^fail: refused: 131072 is above the native maximum 128000' $O 131072 CTX_FORCE=1
t "larger size after a failure is skipped" 91 '^skipped: the smaller size 65536 failed' $C 131072
env CTX_MOCK=1 CTX_MOCK_PORT=18095 bash ctx-run.sh $C 65536 2>&1 | grep -q "refuses port 18095" && echo "OK    port 18095 is refused" || { echo "WRONG port 18095 not refused"; bad=1; }
BUSY=$(ss -ltn | awk 'NR>1{n=split($4,p,":"); print p[n]}' | grep -E '^[0-9]+$' | grep -v '^18095$' | head -1)
env CTX_MOCK=1 CTX_MOCK_PORT=$BUSY bash ctx-run.sh $C 65536 2>&1 | grep -q "port $BUSY is in use" && echo "OK    a port in use ($BUSY) is refused" || { echo "WRONG busy port $BUSY not refused"; bad=1; }
bash ctx-run.sh $C 65536 2>&1 | grep -q "must come from an evalq job" && echo "OK    a real run by hand is refused" || { echo "WRONG real run by hand not refused"; bad=1; }
rm -rf "$R/$O"; env CTX_MOCK=1 bash ctx-run.sh $O walk > tmp/ctx-mock-$$.log 2>&1; rc=$?
[ $rc = 0 ] && grep -q '^pass' $R/$O/65536/state && grep -q '^pass' $R/$O/128000/state && [ ! -e $R/$O/131072 ] && echo "OK    walk (native 128000): 65536 and 128000 pass, 131072 never run" || { echo "WRONG walk rc=$rc"; tail -8 tmp/ctx-mock-$$.log; bad=1; }
rm -rf "$R/$C"; env CTX_MOCK=1 CTX_MOCK_MODE=miss bash ctx-run.sh $C walk > tmp/ctx-mock-$$.log 2>&1; rc=$?
[ $rc = 20 ] && grep -q '^fail' $R/$C/65536/state && [ ! -e $R/$C/131072 ] && echo "OK    walk stops at the first failure (rc 20, 131072 never run)" || { echo "WRONG walk-stop rc=$rc"; tail -8 tmp/ctx-mock-$$.log; bad=1; }
rm -f tmp/ctx-mock-$$.log; pgrep -f "[m]ock-ctx-server.py" >/dev/null && { echo "WRONG a mock server is still running"; bad=1; } || echo "OK    no mock server left running"
[ $bad = 0 ] && echo "ALL MOCK CASES AS EXPECTED" || echo "SOME MOCK CASES WRONG"
exit $bad
