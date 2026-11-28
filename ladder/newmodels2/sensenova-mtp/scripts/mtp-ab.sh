#!/bin/bash
# SenseNova Loop 9B MTP A/B: MTP off vs draft-mtp n-max 1/2/3, greedy, same prompts, GPU1 only (renderD129).
# Usage: mtp-ab.sh OUTSUB IMAGE [IMAGE...]   (run through evalq; b50 lock). Per arm: decode tok/s, draft acceptance,
# generated token ids (via /tokenize) so compare.py can count the matching prefix against the MTP-off arm.
set -uo pipefail
SUB=$1; shift
GGUF=${GGUF:-candidates/hf-downloads/ladder-sensenova-loop-9b/SenseNova-Loop-9B-Q4_K_M.gguf}
NMAXES=${NMAXES:-"0 1 2 3"}
OUT=$HOME/noevia-work/agents/newmodels2/sensenova-mtp/$SUB; mkdir -p "$OUT"
NAME=eval-srv-sensenova-mtpab; PORT=18098; R=$(getent group render | cut -d: -f3)
D(){ timeout -k 10 90 docker "$@"; }
trap 'D rm -f $NAME >/dev/null 2>&1' EXIT
PROMPTS=(
  'Explain in three short paragraphs why the sky is blue, then give one sentence about sunsets.'
  'Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.'
  'List the planets of the solar system in order from the Sun, with one fact about each.'
)
for img in "$@"; do
  itag=${img##*-}
  for nmax in $NMAXES; do
    tag=$itag-n$nmax
    spec=(); [ "$nmax" != 0 ] && spec=(--spec-type draft-mtp --spec-draft-n-max "$nmax")
    D rm -f $NAME >/dev/null 2>&1
    D run -d --name $NAME --device /dev/dri/renderD129 --group-add "$R" -p 127.0.0.1:$PORT:8080 \
      -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server "$img" -m "/m/$GGUF" -ngl 99 -fa on -ub 1024 -np 1 -c 8192 \
      --jinja --reasoning off --no-webui --host 0.0.0.0 --port 8080 -b 2048 -ctk f16 -ctv f16 "${spec[@]}" >/dev/null \
      || { echo "$tag: docker run failed"; continue; }
    ok=0; for i in $(seq 1 120); do curl -s -m2 localhost:$PORT/health | grep -q '"ok"' && ok=1 && break; sleep 2; done
    [ $ok = 1 ] || { echo "$tag: not healthy"; D logs $NAME > "$OUT/$tag-server.log" 2>&1; tail -8 "$OUT/$tag-server.log"; continue; }
    n=0
    for p in "${PROMPTS[@]}"; do n=$((n+1))
      body=$(python3 -I -c 'import json,sys; print(json.dumps({"messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":256,"temperature":0,"top_k":1,"seed":1}))' "$p")
      curl -s -m 900 localhost:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d "$body" > "$OUT/$tag-$n.json"
      tb=$(python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); print(json.dumps({"content":d["choices"][0]["message"]["content"]}))' "$OUT/$tag-$n.json" 2>/dev/null) \
        && curl -s -m 60 localhost:$PORT/tokenize -H 'Content-Type: application/json' -d "$tb" > "$OUT/$tag-$n.tok"
      python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); t=d.get("timings",{}); dn=t.get("draft_n",0); da=t.get("draft_n_accepted",0); print(sys.argv[2], "p"+sys.argv[3], "decode_tps=%.2f prefill_tps=%.1f n=%s draft=%s acc=%s rate=%s" % (t.get("predicted_per_second",0), t.get("prompt_per_second",0), t.get("predicted_n"), dn, da, ("%.3f" % (da/dn)) if dn else "-"))' "$OUT/$tag-$n.json" "$tag" "$n" 2>&1
    done
    D logs $NAME > "$OUT/$tag-server.log" 2>&1; D rm -f $NAME >/dev/null 2>&1
    grep -E "n_rs_seq|draft acceptance|speculative checkpoint|error|failed|abort" "$OUT/$tag-server.log" | tail -4
  done
done
python3 -I "$(dirname "$0")/compare.py" "$OUT"
