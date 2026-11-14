#!/bin/bash
# Runs INSIDE the oneAPI build image (dfd8e9bfdc67), engine/llama mounted at /src: CPU-only build (icx, native, as the
# live image's CPU backend) of the r4-cpumoe tests into /src/build-cpumoe, then the bitwise switch test.
# Host side: bash engine/build-cpumoe.sh --host <worktree> (build.lock, E-cores, own container name).
set -eo pipefail
if [ "$1" = "--host" ]; then
  WT=$(cd "${2:?worktree}" && pwd)
  NAME=ae-build-r4-cpumoe
  exec 9>/home/sebastian/noevia-work/evals/build.lock
  flock -w 7200 9 || { echo "build lock busy for 2 h"; exit 1; }
  docker rm -f $NAME >/dev/null 2>&1 || true
  timeout -k 30 3000 nice -n 10 docker run --rm --name $NAME --network none -e HOME=/tmp --cpus 8 --cpuset-cpus 16-23 \
    --cpu-shares 2 --memory 12g -u 1000:1000 -v "$WT/engine/llama:/src" -v "$WT/engine/build-cpumoe.sh:/build-cpumoe.sh:ro" \
    --entrypoint bash dfd8e9bfdc67 /build-cpumoe.sh
  exit $?
fi
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
cd /src
cmake -B build-cpumoe -DGGML_SYCL=OFF -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DGGML_NATIVE=ON \
  -DGGML_BACKEND_DL=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DCMAKE_BUILD_TYPE=Release > build-cpumoe-configure.log 2>&1 || { tail -60 build-cpumoe-configure.log; exit 1; }
cmake --build build-cpumoe --config Release -j 8 --target test-moe-cpu-mr test-moe-cpu-bench
echo "== test-moe-cpu-mr"
timeout 900 ./build-cpumoe/bin/test-moe-cpu-mr
