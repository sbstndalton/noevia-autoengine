#!/bin/bash
# SenseNova Loop 9B: fast (stacked-delta) mHC Sinkhorn vs the fork's reference graph (LLAMA_SENSENOVA_MHC_REF=1).
# GPU1 only, greedy, same prompts; compares generated text and decode/prefill speed. Run through evalq (b50 lock).
set -uo pipefail
GGUF=${1:-candidates/hf-downloads/ladder-sensenova-loop-9b/SenseNova-Loop-9B-Q4_K_M.gguf}
OUT=~/noevia-work/agents/newmodels2/sensenova/mhc-ab; mkdir -p $OUT
NAME=eval-srv-sensenova-mhcab; PORT=18097; R=$(getent group render | cut -d: -f3)
D(){ timeout -k 10 60 docker "$@"; }
trap 'D rm -f $NAME >/dev/null 2>&1' EXIT
P1='Explain in three short paragraphs why the sky is blue, then give one sentence about sunsets.'
P2='Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.'
for arm in ref:autoengine-llama:5f60181-sensenova-b:1 fast:autoengine-llama:5f60181-sensenova-b:0 olda:autoengine-llama:5f60181-sensenova-a:0; do
  IFS=: read -r tag img1 img2 ref <<<"$arm"; img=$img1:$img2
  D rm -f $NAME >/dev/null 2>&1
  D run -d --name $NAME -e LLAMA_SENSENOVA_MHC_REF=$ref --device /dev/dri/renderD129 --group-add "$R" -p 127.0.0.1:$PORT:8080 \
    -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server "$img" -m "/m/$GGUF" -ngl 99 -fa on -ub 1024 -np 1 -c 8192 \
    --jinja --reasoning off --no-webui --host 0.0.0.0 --port 8080 -b 2048 -ctk f16 -ctv f16 >/dev/null || { echo "$tag: docker run failed"; continue; }
  ok=0; for i in $(seq 1 120); do curl -s -m2 localhost:$PORT/health | grep -q '"ok"' && ok=1 && break; sleep 2; done
  [ $ok = 1 ] || { echo "$tag: not healthy"; D logs $NAME 2>&1 | tail -5; continue; }
  n=0; for p in "$P1" "$P2"; do n=$((n+1))
    body=$(python3 -I -c 'import json,sys; print(json.dumps({"messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":160,"temperature":0,"top_k":1,"seed":1}))' "$p")
    curl -s -m 600 localhost:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d "$body" > $OUT/$tag-$n.json
    python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); t=d.get("timings",{}); print(sys.argv[2], "prompt", sys.argv[3], "decode_tps=%.2f prefill_tps=%.1f n=%s" % (t.get("predicted_per_second",0), t.get("prompt_per_second",0), t.get("predicted_n")))' $OUT/$tag-$n.json $tag $n
  done
  D logs $NAME > $OUT/$tag-server.log 2>&1; D rm -f $NAME >/dev/null 2>&1
done
for n in 1 2; do
  python3 -I -c 'import json,sys; c=[json.load(open(f))["choices"][0]["message"]["content"] for f in sys.argv[1:]]; print("prompt",sys.argv[1][-6], "ref==fast", c[0]==c[1], "ref==olda", c[0]==c[2]); print(repr(c[1][:300]))' $OUT/ref-$n.json $OUT/fast-$n.json $OUT/olda-$n.json 2>&1
done
