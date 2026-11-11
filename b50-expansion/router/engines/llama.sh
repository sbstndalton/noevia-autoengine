#!/usr/bin/env bash
# engines/llama.sh DEV GGUF CTX PORT [DOCKER_ENV...] -- [extra llama-server args]
#   DEV  0 = renderD128 (PCIe 5.0 x8, preferred for one-card models), 1 = renderD129 (PCIe 4.0 x4), 01 = both
#   GGUF path relative to /srv/noevia-models (mounted read-only)
# Runs llama-server (image dfd8e9bfdc67, SYCL) in the FOREGROUND in container nrouter-llama, published on
# 127.0.0.1:PORT only. The router owns this process; its stop is `docker stop nrouter-llama` + removal check.
# Flags follow ~/noevia-work/evals/bin/run-model.sh (the B50 eval settings): -ngl 99 -fa on -ub 1024 -np 1 --jinja.
set -euo pipefail
DEV=$1; GGUF=$2; CTX=$3; PORT=$4; shift 4
denv=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do denv+=(-e "$1"); shift; done; [ "${1:-}" = "--" ] && shift
case $DEV in
  0) da=(--device /dev/dri/renderD128); sm=();;
  1) da=(--device /dev/dri/renderD129); sm=();;
  01) da=(--device /dev/dri/renderD128 --device /dev/dri/renderD129); sm=(-sm "${SPLIT:-layer}");;
  *) echo "bad DEV $DEV" >&2; exit 2;;
esac
name=${LLAMA_NAME:-nrouter-llama}
docker rm -f "$name" >/dev/null 2>&1 || true
exec docker run --rm --name "$name" "${denv[@]}" "${da[@]}" --group-add "$(getent group render | cut -d: -f3)" \
  -p "127.0.0.1:$PORT:8080" -v /srv/noevia-models:/m:ro --entrypoint /app/llama-server "${IMG:-dfd8e9bfdc67}" \
  -m "/m/$GGUF" -ngl 99 "${sm[@]}" -fa on -ub 1024 -np 1 -c "$CTX" --jinja --metrics --no-webui \
  --host 0.0.0.0 --port 8080 "$@"
