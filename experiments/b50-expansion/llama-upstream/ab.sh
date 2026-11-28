#!/bin/bash
# usage: ab.sh TAGLABEL IMAGE  -> 35B layer, 35B tensor(DEV2DEV=2), 27B tensor(DEV2DEV=2); same flags as baselines
T=$1; export IMG=$2; B=~/noevia-work/llama-upstream/bench.sh
A="-ngl 99 -fa 1 -ub 1024 -p 1024 -n 64 -d 0,8192 -r 2"
TMO=1500 $B $T-35b-layer "" 01 qwen36/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf $A -sm layer
TMO=1800 $B $T-35b-tensor "-e GGML_SYCL_DEV2DEV_MEMCPY=2" 01 qwen36/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf $A -sm tensor
TMO=3300 MNT=/srv/noevia-models/candidates $B $T-27b-tensor "-e GGML_SYCL_DEV2DEV_MEMCPY=2" 01 hf-downloads/qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf $A -sm tensor
