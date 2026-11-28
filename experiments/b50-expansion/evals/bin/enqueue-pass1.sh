#!/bin/bash
# Enqueue the first pass: every model x groups A, B, C (gated on the smoke test), the four speed jobs
# interleaved, and a final report job.
cd "$(dirname "$0")/.." || exit 1
g(){ m=$1; for grp in A B C; do bin/evalq add "$m-$grp" --timeout 10800 --est 150 --idle 3600 --containers eval-srv-$m -- "bin/gate-smoke.sh && bin/run-model.sh $m $grp pass1"; done; }
g q36-35b-a3b
bin/evalq add speed-m35-mtp3 --timeout 1800 --est 25 --idle 1500 --containers b50-srv-m35-mtp3 -- \
  'cd ~/noevia-work/b50-expansion && ./srv.sh m35-mtp3 "" 01 -m /m/candidates/qwen36-mtp/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf -ngl 99 -fa on -ub 1024 -c 8192 -np 1 -sm layer --spec-type draft-mtp --spec-draft-n-max 3'
g q35-9b
g gemma4-26b-a4b
bin/evalq add speed-fn-iq2xs-llama-cache22g --timeout 4500 --est 70 --idle 3600 --containers b50-ctx-fn-iq2xs-llama-cache22g -- \
  'cd ~/noevia-work/b50-expansion && ./ctxrun.sh fn-iq2xs-llama-cache22g "--memory=50g --memory-swap=50g" 01 candidates/strata-flash-next/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf 8192 4300 f16 f16 layer --cpu-moe --moe-cache-mib 22000'
g gemma4-12b
g q38-27b
bin/evalq add speed-fn-iq3s-llama-cache22g --timeout 4500 --est 70 --idle 3600 --containers b50-ctx-fn-iq3s-llama-cache22g -- \
  'cd ~/noevia-work/b50-expansion && ./ctxrun.sh fn-iq3s-llama-cache22g "--memory=50g --memory-swap=50g" 01 candidates/strata-flash-next/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf 8192 4300 f16 f16 layer --cpu-moe --moe-cache-mib 22000'
g heretic-9b
g flint
bin/evalq add speed-g12-1gpu-f16-128k --timeout 4500 --est 70 --idle 3600 --containers b50-ctx-g12-1gpu-f16-128k -- \
  'cd ~/noevia-work/b50-expansion && ./ctxrun.sh g12-1gpu-f16-128k "" 1 models/gemma-4-12b-it-qat-q4_0/gemma-4-12b-it-qat-q4_0.gguf 131072 115000 f16 f16 none'
bin/evalq add report-pass1 --timeout 1800 --est 5 --nolock -- '.venv/bin/python bin/report.py pass1 smoke > logs/report-pass1.out 2>&1; git add results/leaderboard* results/gallery 2>/dev/null; git commit -qm "results: pass1 leaderboard" || true'
