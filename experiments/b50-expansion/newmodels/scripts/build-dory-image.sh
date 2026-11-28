#!/bin/bash
# Run ONLY through evalq (holds b50.lock). Dory (arch "dory", NVIDIA looped nGPT) is not in upstream llama.cpp: PR
# ggml-org/llama.cpp#30306 is still open (2026-11-11). This is the one fix for nemotron-dory-4b: build the Dory-enabled
# revision that NVIDIA's model card pins (github.com/brianchmielNV/llama.cpp @ 98a74c97, fetched into
# ~/noevia-work/llama-upstream/wt-dory) with the same SYCL/B50 flags as build.sh, offline, package it as
# llama-sycl:dory-98a74c97-b50 and run nmjob.sh nemotron-dory-4b P1 with it.
set -uo pipefail
U=~/noevia-work/llama-upstream; NM=~/noevia-work/newmodels; TAG=llama-sycl:dory-98a74c97-b50; LOG=$NM/logs/dory-image.txt
echo "$(date -u +%FT%TZ) build $TAG from $(git -C $U/wt-dory rev-parse HEAD)" | tee -a $LOG
if ! docker image inspect $TAG >/dev/null 2>&1; then
  docker rm -f llama-dory-build >/dev/null 2>&1
  timeout -k 30 5400 docker run --rm --name llama-dory-build --network none -v $U:/work --entrypoint bash dfd8e9bfdc67 -c '
    set -eo pipefail; cd /work/wt-dory
    cmake -B build-b50 -DGGML_SYCL=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DGGML_SYCL_F16=ON -DGGML_SYCL_DEVICE_ARCH=bmg_g21 \
      -DGGML_NATIVE=ON -DGGML_BACKEND_DL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release | grep -E "SYCL|AOT|Error|error" || true
    cmake --build build-b50 --config Release -j 12 --target llama-server llama-bench; ls -la build-b50/bin' > $U/logs/build-dory-98a74c97.out 2>&1
  rc=$?; tail -5 $U/logs/build-dory-98a74c97.out | tee -a $LOG
  [ $rc = 0 ] || { echo "DORY BUILD FAILED rc=$rc" | tee -a $LOG; echo "FAILED: upstream+combo lack arch dory; fork build failed rc=$rc" > $NM/runs/nemotron-dory-4b/image.txt; exit 8; }
  timeout -k 30 900 bash $U/make-image.sh wt-dory $TAG 2>&1 | tail -3 | tee -a $LOG
fi
docker image inspect $TAG >/dev/null 2>&1 || { echo "NO DORY IMAGE" | tee -a $LOG; exit 8; }
docker run --rm --network none --entrypoint /app/llama-server $TAG --version 2>&1 | tail -2 | tee -a $LOG
IMG_FORCE=$TAG exec $NM/scripts/nmjob.sh nemotron-dory-4b P1
