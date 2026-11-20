#!/bin/bash
# ladder/p1card-mock-test.sh: the p1card step end to end with no GPU and no real container.
# A fake `docker` (written to tmp/p1card-mock/bin, first on PATH) starts mock-p1card-server.py on a free port instead of
# llama-server and records the server flags it was given. The real run-step.sh and bin/run-model.sh run unchanged, and
# real inspect tasks (mmlu_pro, gpqa, ifeval, math: the ones without a docker sandbox) talk to the fake server.
# State goes to results/p1card-mock/state, results to evals/results/runs/ladder-p1card-mock (removed at the end).
# Prints one line per check, OK or WRONG. Exit 0 only if every check is as expected.
cd "$(dirname "$0")" || exit 2
LAD=$PWD; EV=$HOME/noevia-work/evals; M=$LAD/tmp/p1card-mock; R=$LAD/results/p1card-mock; RUNS=$EV/results/runs/ladder-p1card-mock
bad=0; ok(){ echo "OK    $*"; }; wrong(){ echo "WRONG $*"; bad=1; }
rm -rf "$M" "$R" "$RUNS"; mkdir -p "$M/bin" "$R/state"
PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
[ "$PORT" != 18095 ] || { echo "picked 18095, refusing"; exit 2; }
ss -ltn | awk '{print $4}' | grep -qE "[:.]$PORT\$" && { echo "port $PORT in use, refusing"; exit 2; }
echo "mock port $PORT (never 18095)"
cat > "$M/bin/docker" <<'FAKE'
#!/bin/bash
# fake docker for p1card-mock-test.sh: never calls the real docker
D=$P1MOCK_DIR; alive(){ [ -f "$D/server.pid" ] && kill -0 "$(cat "$D/server.pid")" 2>/dev/null; }
case $1 in
  mock-ident) echo p1card-mock-docker;;
  run) shift; echo "$*" >> "$D/docker-run.txt"; port=; alias=; name=
       while [ $# -gt 0 ]; do case $1 in -p) port=${2#127.0.0.1:}; port=${port%%:*}; shift;; --alias) alias=$2; shift;; --name) name=$2; shift;; esac; shift; done
       [ "$port" != 18095 ] || { echo "fake docker refuses port 18095" >&2; exit 1; }
       python3 "$P1MOCK_LAD/mock-p1card-server.py" "$port" --alias "$alias" --log "$D/requests.jsonl" --mode "${P1MOCK_MODE:-ok}" > "$D/server.log" 2>&1 &
       echo $! > "$D/server.pid"; echo "$name" > "$D/name"; sleep 0.5; echo fakecontainerid;;
  ps) if alive; then case " $* " in *" --format "*) echo eval-srv-mock;; *) echo fakecontainerid;; esac; fi;;
  logs) cat "$D/server.log" 2>/dev/null;;
  rm) alive && { kill "$(cat "$D/server.pid")"; sleep 0.3; }; rm -f "$D/server.pid";;
  inspect) exit 1;;
  *) echo "fake docker: not supported: $*" >&2; exit 1;;
esac
FAKE
chmod +x "$M/bin/docker"
FP="$M/bin:$PATH"
run(){ # label conf tasks [env...] -> sets RC, writes the log to $M/<label>.log
  local label=$1 conf=$2 tasks=$3; shift 3; rm -f "$M/docker-run.txt" "$M/requests.jsonl"
  env PATH="$FP" P1MOCK_DIR="$M" P1MOCK_LAD="$LAD" P1CARD_MOCK=1 PORT=$PORT SIZE=smoke SMOKE_LIMIT=2 "$@" \
    timeout 900 bash run-step.sh p1card "$conf" $tasks > "$M/$label.log" 2>&1; RC=$?
}
for c in ladder-qwen35-9b-q4 ladder-qwen36-35b-q4 ladder-qwen38-27b-q4 ladder-gemma4-e4b-qat-q4 ladder-bolt-e4b-q8; do echo 0 > "$R/state/$c.smoke.rc"; done
before=$(ls "$LAD/state" | wc -l)

# 1. plain GPU1 conf, Qwen card, four tasks without a sandbox
C=ladder-qwen35-9b-q4; T=mmlu_pro,gpqa,ifeval,math; run qwen35 $C $T
[ $RC = 0 ] && ok "qwen35-9b-q4 run rc=0" || { wrong "qwen35-9b-q4 rc=$RC"; tail -15 "$M/qwen35.log"; }
A=$(cat "$M/docker-run.txt" 2>/dev/null)
for f in "-c 65536" "--reasoning on" "--top-k 20 --min-p 0 --repeat-penalty 1.0 --timeout 4200" "-ngl 99" "-p 127.0.0.1:$PORT:8080"; do
  case " $A " in *" $f "*) ok "server flag [$f]";; *) wrong "server flag [$f] missing: $A";; esac; done
case " $A " in *18095*) wrong "18095 appears in the server command";; *) ok "port 18095 not used";; esac
python3 - "$M/requests.jsonl" <<'PY' || bad=1
import json, sys
rq = [json.loads(l)["body"] for l in open(sys.argv[1])]
probe = [b for b in rq if "17*23" in json.dumps(b.get("messages"))]; task = [b for b in rq if b not in probe]
def chk(c, m): print(("OK   " if c else "WRONG"), m); return c
good = chk(len(probe) == 2 and all(b.get("temperature") == 0 for b in probe), "probe sent twice at temperature 0 (%d)" % len(probe))
mt = lambda b: b.get("max_tokens", b.get("max_completion_tokens"))
good &= chk(len(task) >= 8, "%d task requests reached the server" % len(task))
good &= chk(all(b.get("temperature") == 1.0 and b.get("top_p") == 0.95 and b.get("presence_penalty") == 1.5 for b in task), "every task request: temperature 1.0, top_p 0.95, presence_penalty 1.5")
good &= chk(all(mt(b) == 32768 for b in task), "every task request: max_tokens 32768 (task caps 2048-4096 overridden): %s" % sorted({mt(b) for b in task}))
good &= chk(not any("top_k" in b or "min_p" in b for b in task), "inspect sends no top_k/min_p (so they must be server flags)")
sys.exit(0 if good else 1)
PY
O=$RUNS/$C
grep -q '^card: --temperature 1.0 --top-p 0.95 --presence-penalty 1.5$' "$O/settings.txt" 2>/dev/null && ok "settings.txt records the card sampling" || wrong "settings.txt: $(cat "$O/settings.txt" 2>/dev/null)"
grep -q "ctx=65536 denv=\[\] reasoning=on" "$O/server-config.txt" && grep -q 'inspect_extra=\[--max-tokens 32768 --time-limit 3600\]' "$O/server-config.txt" && ok "server-config.txt: ctx 65536, thinking on, max-tokens 32768, time-limit 3600" || wrong "server-config.txt: $(tail -1 "$O/server-config.txt")"
grep -q "sel=$T sample=\[--temperature 1.0" "$O/card.txt" && ok "card.txt written" || wrong "card.txt missing"
for t in ${T//,/ }; do [ -f "$O/$t/run.json" ] && grep -q '"rc":0' "$O/$t/run.json" && ls "$O/$t"/*.eval >/dev/null 2>&1 && ok "task $t ran (rc 0, .eval log)" || wrong "task $t: $(cat "$O/$t/run.json" 2>/dev/null)"; done
( cd "$EV" && . .venv/bin/activate && python3 - "$O" <<'PY' ) || bad=1
import glob, sys
from inspect_ai.log import read_eval_log
good = True
for p in sorted(glob.glob(sys.argv[1] + "/*/*.eval")):
    l = read_eval_log(p, header_only=True); g = l.plan.config; e = l.eval.config
    c = g.temperature == 1.0 and g.max_tokens == 32768 and g.top_p == 0.95 and g.timeout == 3600 and e.time_limit == 3600 and l.status == "success"
    print(("OK   " if c else "WRONG"), "%s: eval log temperature %s, max_tokens %s, top_p %s, request timeout %s, sample time limit %s, status %s" % (l.eval.task, g.temperature, g.max_tokens, g.top_p, g.timeout, e.time_limit, l.status))
    good &= c
sys.exit(0 if good else 1)
PY
[ "$(cat "$R/state/$C.p1card-mmlu_pro+gpqa+ifeval+math.rc" 2>/dev/null)" = 0 ] && ok "mock state file rc 0 (results/p1card-mock/state)" || wrong "mock state file"
[ "$(ls "$LAD/state" | wc -l)" = "$before" ] && ! ls "$LAD/state" | grep -q p1card && ok "real state/ untouched" || wrong "real state/ changed"
[ -f "$M/server.pid" ] && kill -0 "$(cat "$M/server.pid")" 2>/dev/null && wrong "mock server still running after the run" || ok "mock server stopped after the run"

# 2. --fit conf (GPU1 + RAM): the runner copy must pass --n-gpu-layers auto, never -ngl 99
run fit ladder-qwen36-35b-q4 ifeval; A=$(cat "$M/docker-run.txt" 2>/dev/null)
[ $RC = 0 ] && case " $A " in *" --n-gpu-layers auto "*" --fit on --fit-target 1024 "*) case " $A " in *" -ngl 99 "*) wrong "fit conf still has -ngl 99";; *) ok "fit conf: --n-gpu-layers auto + --fit on, no -ngl 99, rc 0";; esac;; *) wrong "fit conf flags: $A";; esac || { wrong "fit conf rc=$RC"; tail -8 "$M/fit.log"; }
ls "$LAD/tmp" | grep -q "run-model-ladder-qwen36-35b-q4-p1card" && wrong "fit runner copy left in tmp/" || ok "fit runner copy removed"

# 3. slow conf: longer request, server and sample limits; Qwen3.8 card (presence 0)
run slow ladder-qwen38-27b-q4 ifeval; A=$(cat "$M/docker-run.txt" 2>/dev/null)
[ $RC = 0 ] && case " $A " in *" --timeout 7800 "*) ok "slow conf: server timeout 7800, rc 0";; *) wrong "slow conf server flags: $A";; esac || { wrong "slow rc=$RC"; tail -8 "$M/slow.log"; }
grep -q 'inspect_extra=\[--max-tokens 32768 --time-limit 10800\]' "$RUNS/ladder-qwen38-27b-q4/server-config.txt" && ok "slow conf: sample time limit 10800" || wrong "slow conf inspect args"
python3 -c "import json,sys; b=[json.loads(l)['body'] for l in open('$M/requests.jsonl')]; t=[x for x in b if '17*23' not in json.dumps(x.get('messages'))]; sys.exit(0 if t and all(x.get('presence_penalty')==0 and x.get('temperature')==1.0 for x in t) else 1)" && ok "Qwen3.8 card: presence_penalty 0" || wrong "Qwen3.8 card sampling"

# 4. Gemma card: top_k 64 as a server flag, no presence penalty sent
run gemma ladder-gemma4-e4b-qat-q4 ifeval; A=$(cat "$M/docker-run.txt" 2>/dev/null)
[ $RC = 0 ] && case " $A " in *" --top-k 64 --min-p 0 --timeout 4200 "*) ok "Gemma card: --top-k 64 --min-p 0, rc 0";; *) wrong "Gemma flags: $A";; esac || wrong "gemma rc=$RC"
python3 -c "import json,sys; b=[json.loads(l)['body'] for l in open('$M/requests.jsonl')]; t=[x for x in b if '17*23' not in json.dumps(x.get('messages'))]; sys.exit(0 if t and all(x.get('presence_penalty') in (None,0) and x.get('top_p')==0.95 for x in t) else 1)" && ok "Gemma card: no presence penalty, top_p 0.95" || wrong "Gemma sampling"

# 5. a model that does not think with thinking on: stop after the probe (rc 10), no task runs
rm -rf "$RUNS/ladder-qwen35-9b-q4"; run noreason ladder-qwen35-9b-q4 ifeval P1MOCK_MODE=noreason
[ $RC = 10 ] && grep -q no_reasoning "$RUNS/ladder-qwen35-9b-q4/server-status.json" && [ ! -d "$RUNS/ladder-qwen35-9b-q4/ifeval" ] && ok "no reasoning: rc 10, status no_reasoning, no task run" || { wrong "no reasoning: rc=$RC"; tail -5 "$M/noreason.log"; }

# 6-10. refusals
run norow ladder-bolt-e4b-q8 ifeval; [ $RC = 2 ] && grep -q "no row for ladder-bolt-e4b-q8" "$M/norow.log" && [ ! -f "$M/docker-run.txt" ] && ok "conf without a card row refused (rc 2, no server)" || wrong "no-row rc=$RC"
rm -f "$R/state/ladder-qwen36-35b-q4.smoke.rc"; run nosmoke ladder-qwen36-35b-q4 ifeval; [ $RC = 91 ] && [ ! -f "$M/docker-run.txt" ] && ok "smoke not passed: skipped (rc 91, no server)" || wrong "no-smoke rc=$RC"
rm -f "$M/docker-run.txt"; env PATH="$FP" P1MOCK_DIR="$M" P1MOCK_LAD="$LAD" P1CARD_MOCK=1 PORT=18095 bash run-step.sh p1card ladder-qwen35-9b-q4 ifeval > "$M/p18095.log" 2>&1; RC=$?
[ $RC = 2 ] && grep -q "refuses port 18095" "$M/p18095.log" && [ ! -f "$M/docker-run.txt" ] && ok "port 18095 refused" || wrong "18095 rc=$RC"
P1CARD_MOCK=1 PORT=$PORT bash run-step.sh p1card ladder-qwen35-9b-q4 ifeval > "$M/realdocker.log" 2>&1; RC=$?
[ $RC = 2 ] && grep -q "needs the fake docker" "$M/realdocker.log" && ok "mock without the fake docker refused (rc 2)" || wrong "mock with real docker rc=$RC"
rm -f "$M/docker-run.txt"; env PATH="$FP" P1MOCK_DIR="$M" P1MOCK_LAD="$LAD" PORT=$PORT bash run-step.sh p1card ladder-qwen35-9b-q4 ifeval > "$M/hand.log" 2>&1; RC=$?
[ $RC = 93 ] && [ ! -f "$M/docker-run.txt" ] && ok "a real run by hand (no evalq lock) refused (rc 93)" || wrong "hand run rc=$RC"
env P1CARD_MOCK=1 bash run-step.sh p1 ladder-qwen35-9b-q4 > "$M/otherstep.log" 2>&1; [ $? = 2 ] && ok "P1CARD_MOCK=1 refused for other steps" || wrong "mock other step"

pgrep -f "[m]ock-p1card-server.py" >/dev/null && { wrong "a mock server is still running"; pkill -f "[m]ock-p1card-server.py"; } || ok "no mock server left running"
rm -rf "$RUNS"
[ $bad = 0 ] && echo "ALL P1CARD MOCK CHECKS AS EXPECTED" || echo "SOME P1CARD MOCK CHECKS WRONG"
exit $bad
