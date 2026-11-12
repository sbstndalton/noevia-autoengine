#!/usr/bin/env bash
# MoE decode profile (owner 18:45Z): per model, llama-bench decode t/s, then VTune gpu-offload (Level Zero task timing;
# gpu-hotspots needs the Metrics Discovery library, absent from the image) over 32 decode tokens,
# per-kernel CSV. Run ONLY inside an evalq job (b50.lock). Container ae-prof (exact name), removed on exit.
set -uo pipefail
OUT=$HOME/noevia-work/autoengine/state/profile; IMG=llama-sycl:459ab1cd-combo-b50; R=$(getent group render | cut -d: -f3)
trap 'docker rm -f ae-prof >/dev/null 2>&1' EXIT
run(){ # label devices mem bench-args...
  local L=$1 DEV=$2 MEM=$3; shift 3
  local da=(); for d in $DEV; do da+=(--device /dev/dri/$d); done
  local mem=(); [ "$MEM" != none ] && mem=(--memory=$MEM --memory-swap=$MEM)
  echo "== $L $(date -u +%T)"
  docker rm -f ae-prof >/dev/null 2>&1
  timeout 1500 docker run --rm --name ae-prof -e SKIP_BENCH=${SKIP_BENCH:-0} --network none "${da[@]}" "${mem[@]}" --group-add $R -u $(id -u):$(id -g) -e HOME=/tmp \
    --cap-add SYS_PTRACE -v /srv/noevia-models:/m:ro -v $OUT:/work --entrypoint bash $IMG -c "
      source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
      [ \"\${SKIP_BENCH:-0}\" = 1 ] || { /app/llama-bench -m $1 ${*:2} -p 0 -n 64 -r 2 -o json > /work/$L.bench.json 2> /work/$L.bench.err; echo bench rc \$?; }
      rm -rf /work/vt-$L
      vtune -collect gpu-offload -r /work/vt-$L -- /app/llama-bench -m $1 ${*:2} -p 0 -n 32 -r 1 > /work/$L.vtune.log 2>&1; echo vtune rc \$?
      vtune -report hotspots -r /work/vt-$L -group-by computing-task -format csv -csv-delimiter comma > /work/$L.tasks.csv 2>>/work/$L.vtune.log
      vtune -report summary -r /work/vt-$L > /work/$L.summary.txt 2>>/work/$L.vtune.log
      echo report rc \$?"
  cat $OUT/$L.bench.json 2>/dev/null | grep -E '"avg_ts"|"n_gen"' | head -4
}
run gemma4-26b "renderD128" none /m/models/gemma4-26b-qat/gemma-4-26B_q4_0-it.gguf -ngl 99 -fa 1
run coder-next "renderD128 renderD129" 31g /m/candidates/hf-downloads/qwen3-coder-next/Qwen3-Coder-Next-UD-IQ4_XS.gguf -ngl 99 -fa 1 -sm layer -ts 59/39 -ncmoe 12 -ub 2048
run bolt-74b "renderD128 renderD129" 31g /m/candidates/hf-downloads/nemotron-bolt-74b/UD-Q4_K_XL/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-UD-Q4_K_XL-00001-of-00003.gguf -ngl 99 -fa 1 -sm layer -ts 135/43 -ncmoe 46 -ub 2048
echo done
