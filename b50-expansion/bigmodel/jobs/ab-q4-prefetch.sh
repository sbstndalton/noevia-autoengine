cd ~/noevia-work/bigmodel
docker image inspect llama-sycl:bigmodel-prefetch >/dev/null 2>&1 || { echo "patched image missing"; exit 3; }
A="-ngl 99 -sm layer -ts 39,10 -fa on -ub 2048 -b 2048 -c 40960 -ctk f16 -ctv f16 --n-cpu-moe 34 -t 16 --no-warmup -lv 4"
M=candidates/hf-downloads/ornith-1.5-122b/UD-Q4_K_XL/Ornith-1.5-122B-UD-Q4_K_XL-00001-of-00003.gguf
IMG=llama-sycl:bigmodel-prefetch FILLS=4096 timeout -k 30 400 bin/bm.sh orn-q4-pf0 31 01 $M $A
IMG=llama-sycl:bigmodel-prefetch DENV="-e GGML_CPU_MOE_PREFETCH=1" FILLS=4096 timeout -k 30 400 bin/bm.sh orn-q4-pf1 31 01 $M $A
