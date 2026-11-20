#!/bin/bash
set -euo pipefail
cd "$HOME/noevia-work/evals"
. models/camp-flint-q8-gpu1ram.conf
mode=$1; out="$HOME/noevia-work/agents/newmodels2/flint-gpu1ram-$mode-q8"; mkdir -p "$out"
name=eval-srv-camp-flint-q8-gpu1ram
trap 'docker logs "$name" > "$out/server.log" 2>&1 || true; docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
if docker ps -q --filter name=^eval-srv- | grep -q .; then echo "other eval server active"; exit 3; fi
if [ "$mode" = kv ]; then CTX=65536; EXTRA="--fit on --fit-target 1024 --threads 8 --threads-batch 16 -ctk q8_0 -ctv q8_0"; fi
R=$(getent group render | cut -d: -f3)
docker run -d --name "$name" --device /dev/dri/renderD129 --group-add "$R" -p 127.0.0.1:18095:8080 -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server "$IMG" -m "/m/$GGUF" --alias camp-flint-q8-gpu1ram --n-gpu-layers auto -fa on -ub 1024 -np 1 -c "$CTX" --jinja --reasoning off --metrics --no-webui --host 0.0.0.0 --port 8080 $EXTRA -lv 4 >/dev/null
ok=0
for i in $(seq 1 200); do
  if curl -s -m2 localhost:18095/health | grep -q '"ok"'; then ok=1; break; fi
  if ! docker ps -q --filter "name=^${name}$" | grep -q .; then echo "server exited"; exit 6; fi
  sleep 3
done
[ "$ok" = 1 ] || { echo "server did not become healthy"; exit 6; }
python3 /tmp/flint-gpu1ram-stream.py "$mode" "$out/results.json"
