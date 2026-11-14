#!/usr/bin/env bash
# Build the Strata path's q36 engine (SYCL, AOT bmg-g21) in image dfd8e9bfdc67 (oneAPI 2026.1 icpx), as strata-q36/build.sh
# did: engine/strata is mounted at /work/Strata so the copied build tree stays valid and only changed sources rebuild.
# Run through evalq (CPU-heavy). Container ae-build-strata-<checkout>, removed by exact name. No GPU is used.
set -uo pipefail
here=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
# Host etiquette (b50-lead 2026-11-14, as build-live-image.sh): one build at a time (flock on evals/build.lock,
# wait <= 2 h), E-cores only (P-cores 0-7 stay free for speed jobs and Kev/Laya), lowest CPU weight, and a
# per-checkout container name so parallel builds cannot remove each other's container.
NAME=${AE_BUILD_NAME:-ae-build-strata-$(basename "$(dirname "$here")")}
CPUSET=${AE_BUILD_CPUSET:-16-23}
exec 9>/home/sebastian/noevia-work/evals/build.lock
flock -w 7200 9 || { echo "build lock busy for 2 h"; exit 1; }
docker rm -f "$NAME" >/dev/null 2>&1
timeout ${TMO:-5400} nice -n 10 docker run --rm --name "$NAME" --network none -e HOME=/tmp --cpus 8 --cpuset-cpus "$CPUSET" --cpu-shares 2 \
  -u "$(id -u):$(id -g)" -v "$here/strata:/work/Strata" --entrypoint bash dfd8e9bfdc67 -c '
set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; set -u
cd /work/Strata; b=/work/Strata/build-sycl-aot
cmake --build $b -j 8 --target strata-q36 -- -k > $b/build-last.log 2>&1; rc=$?
echo "BUILD EXIT $rc"; grep -c "error:" $b/build-last.log | sed "s/^/errors: /"; grep -E "error:|undefined reference" $b/build-last.log | head -40
exit $rc'
rc=$?
docker rm -f "$NAME" >/dev/null 2>&1
bin=$here/strata/build-sycl-aot/strata-q36
ls -la "$bin"
if [ $rc = 0 ] && grep -aq 'LP %.6f' "$bin" && [ "$bin" -nt "$here/strata/sycl/src/qwen35/q36_engine.dp.cpp" ]; then
  echo "AE BUILD OK: logprobs patch present"
else
  echo "AE BUILD FAILED (rc $rc)"; exit 1
fi
