#!/bin/bash
# ladder/make-confs.sh: write evals/models/ladder-*.conf from the table below (re-run after editing it).
# All ladder confs: GPU1 only (DEV=1), image autoengine-llama:5f60181-master, 32K context, f16 KV, thinking off,
# greedy sampling (run-model.sh default), so a Q8 and its lower quants differ only in the model file.
# Columns: conf name | model file under /srv/noevia-models | what it is (from GGUF metadata and the model card) [| kind]
#   kind (tranche 3, 2026-11-18): empty = the plain GPU1 conf above.
#     fit      GPU1 + system RAM: --fit on --fit-target 1024 (run-step.sh swaps -ngl 99 for --n-gpu-layers auto; job 0300 method)
#     fitslow  fit, plus longer p1card request and sample limits for models under about 10 tok/s (dense 27B-31B, Bolt-74B)
#     both     both cards (DEV=01). queue-model.sh and run-step.sh refuse it (GPU1-only rule); written for later, not queued.
#     2gpu     two-card mode (DEV=both, SPLIT=layer, 2026-11-18): GPU0 + GPU1 + system RAM. --fit on with no --fit-target:
#              gpu2.sh adds -sm layer --fit-target T0,1024 so the fit leaves the production reserve on GPU0 free (TWO-GPU.md).
#     2gpuslow 2gpu plus the slow-model p1card limits of fitslow.
#   Two-card twins are named <original>-2gpu; the GPU1-only originals stay as they are (universal single-GPU data).
# A conf is written by a rename, and only when its content changes (running jobs may be reading it).
set -euo pipefail
OUT=${MAKECONFS_OUT:-$HOME/noevia-work/evals/models}; H=candidates/hf-downloads
FIT="-b 2048 --fit on --fit-target 1024 --threads 8 --threads-batch 16 -ctk f16 -ctv f16"
FIT2="-b 2048 --fit on --threads 8 --threads-batch 16 -ctk f16 -ctv f16"
SLOW='P1CARD_REQ_TIMEOUT=7200
P1CARD_TIME_LIMIT=10800
P1CARD_TASK_TIMEOUT=36000
# greedy p1 at about 6 tok/s: svg_art alone can pass the default 5400 s per-task cap (p1card passes its own)
TASK_TIMEOUT=${TASK_TIMEOUT:-14400}'
while IFS='|' read -r name gguf what kind; do
  name=$(echo $name); gguf=$(echo $gguf); kind=$(echo ${kind:-}); [ -z "$name" ] && continue; case $name in \#*) continue;; esac
  case $name in ladder-*) ;; *) echo "skip $name: not a ladder- name"; continue;; esac
  dev=1 split=none denv="" extra="-b 2048 -ctk f16 -ctv f16" where="GPU1 only" more=""
  case $kind in
    "") ;;
    fit) extra=$FIT; where="GPU1 + system RAM (--fit)";;
    fitslow) extra=$FIT; where="GPU1 + system RAM (--fit), slow-model p1card limits"; more=$SLOW;;
    2gpu) dev=both split=layer extra=$FIT2; where="TWO CARDS: GPU0 + GPU1 + system RAM (DEV=both, -sm layer, fit target set by gpu2.sh)";;
    2gpuslow) dev=both split=layer extra=$FIT2; where="TWO CARDS: GPU0 + GPU1 + system RAM (DEV=both, -sm layer, fit target set by gpu2.sh), slow-model p1card limits"; more=$SLOW;;
    both) dev=01 split=layer denv="--memory=31g --memory-swap=31g"
          extra="-ts 26,22 -b 1024 --n-cpu-moe 42 -t 16 --no-warmup -ctk f16 -ctv f16 -lm mmap"
          where="BOTH CARDS (DEV=01), placement from camp-flash-next-iq3xxs; not queueable on the GPU1-only ladder"; more=$SLOW;;
    *) echo "skip $name: unknown kind $kind"; continue;;
  esac
  tmp=$OUT/.$name.conf.$$
  cat > "$tmp" <<CONF
# $(echo $what). $where. Written by agents/newmodels2/ladder/make-confs.sh; edit the table there, not this file.
IMG=autoengine-llama:5f60181-master
GGUF=$gguf
DEV=$dev
SPLIT=$split
DENV="$denv"
CTX=32768
EXTRA="$extra"
VISION=no
CONF
  [ -n "$more" ] && printf '%s\n' "$more" >> "$tmp"
  if cmp -s "$tmp" "$OUT/$name.conf"; then rm -f "$tmp"; echo "same $name.conf"; continue; fi
  mv "$tmp" "$OUT/$name.conf"
  echo "wrote $name.conf $([ -f /srv/noevia-models/$gguf ] && echo '(file on disk)' || echo '(file NOT on disk yet)')"
done <<TABLE
ladder-lfm3-1.7b-q8    | $H/lfm3-1.7b/LFM3-1.7B-Q8_0.gguf | LiquidAI LFM3 1.7B (arch lfm3), official LiquidAI GGUF, Q8_0, 1.85 GB
ladder-lfm3-1.7b-q6    | $H/ladder-lfm3-1.7b/LFM3-1.7B-Q6_K.gguf | LiquidAI LFM3 1.7B, official GGUF, Q6_K, 1.43 GB
ladder-lfm3-1.7b-q5    | $H/ladder-lfm3-1.7b/LFM3-1.7B-Q5_K_M.gguf | LiquidAI LFM3 1.7B, official GGUF, Q5_K_M, 1.26 GB
ladder-lfm3-1.7b-q4    | $H/ladder-lfm3-1.7b/LFM3-1.7B-Q4_K_M.gguf | LiquidAI LFM3 1.7B, official GGUF, Q4_K_M, 1.10 GB
ladder-lfm3-omni-2b-q8 | $H/lfm3-omni-2b/LFM3-Omni-2B-Q8_0.gguf | LiquidAI LFM3 Omni 2B (arch lfm3, text path only here), official GGUF, Q8_0, 1.85 GB
ladder-lfm3-omni-2b-q4 | $H/ladder-lfm3-omni-2b/LFM3-Omni-2B-Q4_K_M.gguf | LiquidAI LFM3 Omni 2B, official GGUF, Q4_K_M, 1.10 GB (no Q6 or Q5 is published)
ladder-gemma4-e2b-q8   | $H/gemma4-e2b/gemma-4-E2B-it-UD-Q8_K_XL.gguf | Google Gemma 4 E2B it (arch gemma4, 4.6B stored / 2B effective), unsloth UD-Q8_K_XL, 5.28 GB
ladder-gemma4-e2b-q6   | $H/ladder-gemma4-e2b/gemma-4-E2B-it-UD-Q6_K_XL.gguf | Google Gemma 4 E2B it, unsloth UD-Q6_K_XL, 4.71 GB
ladder-gemma4-e2b-q5   | $H/ladder-gemma4-e2b/gemma-4-E2B-it-UD-Q5_K_XL.gguf | Google Gemma 4 E2B it, unsloth UD-Q5_K_XL, 4.29 GB
ladder-gemma4-e2b-q4   | $H/ladder-gemma4-e2b/gemma-4-E2B-it-UD-Q4_K_XL.gguf | Google Gemma 4 E2B it, unsloth UD-Q4_K_XL, 3.18 GB
ladder-qwen35-4b-q8    | models/Qwen3.5-4B-UD-Q8_K_XL/Qwen3.5-4B-UD-Q8_K_XL.gguf | Qwen3.5 4B (arch qwen35), unsloth UD-Q8_K_XL, 5.95 GB
ladder-qwen35-4b-q6    | $H/ladder-qwen35-4b/Qwen3.5-4B-UD-Q6_K_XL.gguf | Qwen3.5 4B, unsloth UD-Q6_K_XL, 4.15 GB
ladder-qwen35-4b-q5    | $H/ladder-qwen35-4b/Qwen3.5-4B-UD-Q5_K_XL.gguf | Qwen3.5 4B, unsloth UD-Q5_K_XL, 3.25 GB
ladder-qwen35-4b-q4    | $H/ladder-qwen35-4b/Qwen3.5-4B-UD-Q4_K_XL.gguf | Qwen3.5 4B, unsloth UD-Q4_K_XL, 2.91 GB
ladder-bolt-e4b-q8     | $H/nemotron-bolt-e4b/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q8_K_XL.gguf | NVIDIA Nemotron 3.5 Bolt E4B (Gemma 4 E4B finetune, arch gemma4, 7.5B stored), unsloth UD-Q8_K_XL, 8.19 GB
ladder-bolt-e4b-q6     | $H/ladder-bolt-e4b/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q6_K_XL.gguf | NVIDIA Nemotron 3.5 Bolt E4B, unsloth UD-Q6_K_XL, 7.26 GB
ladder-bolt-e4b-q5     | $H/ladder-bolt-e4b/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q5_K_XL.gguf | NVIDIA Nemotron 3.5 Bolt E4B, unsloth UD-Q5_K_XL, 5.83 GB
ladder-bolt-e4b-q4     | $H/ladder-bolt-e4b/NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf | NVIDIA Nemotron 3.5 Bolt E4B, unsloth UD-Q4_K_XL, 5.06 GB
ladder-gemma4-e4b-q8   | $H/gemma4-e4b/gemma-4-E4B-it-UD-Q8_K_XL.gguf | Google Gemma 4 E4B it (arch gemma4, 7.5B stored / 4B effective), unsloth UD-Q8_K_XL, 8.71 GB
ladder-gemma4-e4b-q6   | $H/ladder-gemma4-e4b/gemma-4-E4B-it-UD-Q6_K_XL.gguf | Google Gemma 4 E4B it, unsloth UD-Q6_K_XL, 7.46 GB
ladder-gemma4-e4b-q5   | $H/ladder-gemma4-e4b/gemma-4-E4B-it-UD-Q5_K_XL.gguf | Google Gemma 4 E4B it, unsloth UD-Q5_K_XL, 6.66 GB
ladder-gemma4-e4b-q4   | $H/ladder-gemma4-e4b/gemma-4-E4B-it-UD-Q4_K_XL.gguf | Google Gemma 4 E4B it, unsloth UD-Q4_K_XL, 5.13 GB
ladder-gemma4-e4b-qat-q4 | models/gemma-4-E4B-it-qat-UD-Q4_K_XL/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf | Google Gemma 4 E4B it QAT (separate QAT weights; production's file), unsloth qat-UD-Q4_K_XL, 4.22 GB
ladder-qwen35-9b-q8    | $H/ladder-qwen35-9b/Qwen3.5-9B-UD-Q8_K_XL.gguf | Qwen3.5 9B (arch qwen35), unsloth UD-Q8_K_XL, 12.97 GB
ladder-qwen35-9b-q6    | $H/ladder-qwen35-9b/Qwen3.5-9B-UD-Q6_K_XL.gguf | Qwen3.5 9B, unsloth UD-Q6_K_XL, 8.76 GB
ladder-qwen35-9b-q4    | models/Qwen3.5-9B-UD-Q4_K_XL/Qwen3.5-9B-UD-Q4_K_XL.gguf | Qwen3.5 9B, unsloth UD-Q4_K_XL, 5.97 GB
ladder-gemma4-12b-q8   | $H/ladder-gemma4-12b/gemma-4-12b-it-UD-Q8_K_XL.gguf | Google Gemma 4 12B it (arch gemma4), unsloth UD-Q8_K_XL, 13.64 GB
ladder-gemma4-12b-q6   | $H/ladder-gemma4-12b/gemma-4-12b-it-UD-Q6_K_XL.gguf | Google Gemma 4 12B it, unsloth UD-Q6_K_XL, 10.69 GB
ladder-gemma4-12b-q4   | $H/ladder-gemma4-12b/gemma-4-12b-it-UD-Q4_K_XL.gguf | Google Gemma 4 12B it, unsloth UD-Q4_K_XL, 7.37 GB
ladder-gemma4-12b-qat-q4 | models/gemma-4-12b-it-qat-q4_0/gemma-4-12b-it-qat-q4_0.gguf | Google Gemma 4 12B it QAT q4_0 (separate QAT weights), 7.0 GB
ladder-gemma4-26b-qat-q4 | models/gemma4-26b-qat/gemma-4-26B_q4_0-it.gguf | Google Gemma 4 26B A4B it QAT q4_0 (mixture of experts, 128 experts, 4B active), 14.4 GB. Owner asked 2026-11-17 why drop it: one fair check on the current engine before deciding
ladder-qwen35-4b-mtp-q4 | $H/ladder-qwen35-4b-mtp/Qwen3.5-4B-UD-Q4_K_XL.gguf | Qwen3.5 4B, unsloth MTP repo UD-Q4_K_XL (same quant, MTP layer kept), 2.99 GB
ladder-qwen35-4b-mtp-q6 | $H/ladder-qwen35-4b-mtp/Qwen3.5-4B-UD-Q6_K_XL.gguf | Qwen3.5 4B, unsloth MTP repo UD-Q6_K_XL, 4.26 GB
ladder-qwen35-9b-mtp-q8 | $H/ladder-qwen35-9b-mtp/Qwen3.5-9B-UD-Q8_K_XL.gguf | Qwen3.5 9B, unsloth MTP repo UD-Q8_K_XL, 13.25 GB
ladder-qwen35-9b-mtp-q6 | $H/ladder-qwen35-9b-mtp/Qwen3.5-9B-UD-Q6_K_XL.gguf | Qwen3.5 9B, unsloth MTP repo UD-Q6_K_XL, 8.99 GB
ladder-gemma4-12b-qatud-q4 | $H/ladder-gemma4-12b-qatud/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf | Google Gemma 4 12B it QAT weights, unsloth qat-UD-Q4_K_XL (KLD 0.133, top-1 88.8% vs Google q4_0 74%), 6.72 GB
ladder-gemma4-26b-qatud-q4 | $H/ladder-gemma4-26b-qatud/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf | Google Gemma 4 26B A4B it QAT weights, unsloth qat-UD-Q4_K_XL (KLD 0.098, top-1 85.6% vs Google q4_0 70%), 14.25 GB
ladder-lfm3-1.7b-qad-q4 | $H/ladder-lfm3-1.7b/LFM3-1.7B-QAD-Q4_0.gguf | LiquidAI LFM3 1.7B, official quantization-aware-distilled QAD-Q4_0, 1.05 GB
ladder-qwen36-35b-q4    | $H/ladder-qwen36-mtp/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf | Qwen3.6 35B A3B (arch qwen35moe, 3B active), unsloth MTP repo UD-Q4_K_XL (MTP layer in the file), 22.85 GB | fit
ladder-qwen36-35b-q8    | $H/ladder-qwen36-mtp/Qwen3.6-35B-A3B-Q8_0.gguf | Qwen3.6 35B A3B, unsloth MTP repo Q8_0 (MTP layer in the file), 37.80 GB | fit
ladder-flint-q4         | $H/flint/flint-UD-Q4_K_XL.gguf | Flint Preview (RecursiveSI, arch flint, 256 experts, always thinks), unsloth UD-Q4_K_XL, 25.05 GB. Same file as camp-flint-q4-gpu1ram (jobs 0300-0302) | fit
ladder-flint-q8         | $H/flint-q8/flint-Q8_0.gguf | Flint Preview, unsloth Q8_0, 42.30 GB. Same file as camp-flint-q8-gpu1ram (jobs 0303-0306) | fit
ladder-qwen38-27b-q4    | $H/qwen3.8-27b-v31/Qwen3.8-27B-UD-Q4_K_XL.gguf | Qwen3.8 27B (arch qwen35, dense), unsloth Dynamic v3.1 UD-Q4_K_XL, 17.66 GB | fitslow
ladder-qwen38-27b-iq3s  | $H/ladder-qwen38-27b-ista/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf | Qwen3.8 27B, ISTA-DASLab GSQ-RCO IQ3_S with the MTP layer in the file, 12.12 GB (ISTA: equal to BF16 on AIME25 and LCB v6). Fits GPU1 at 32K; --fit moves layers to RAM only when the context needs it | fitslow
ladder-gemma4-31b-qatud-q4 | $H/gemma4-31b/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf | Google Gemma 4 31B it QAT weights (dense), unsloth qat-UD-Q4_K_XL (KLD 0.014, top-1 96.7%), 17.29 GB | fitslow
ladder-bolt74b-q4       | $H/nemotron-bolt-74b/UD-Q4_K_XL/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-UD-Q4_K_XL-00001-of-00003.gguf | NVIDIA Nemotron 3.5 Bolt 74B A9B (arch nemotron_h_moe), unsloth UD-Q4_K_XL, 50.22 GB in 3 shards, about 35 GB of it in system RAM | fitslow
ladder-bolt74b-24gb     | $H/nemotron-bolt-74b-24gb/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf | NVIDIA Nemotron 3.5 Bolt 74B A9B, NVIDIA QAD 24GB build (IQ2_XXS experts, NVFP4 Mamba, Q8_0 attention), 22.02 GB | fit
ladder-flashnext-iq3xxs | $H/qwen3.8-flash-next-iq3xxs/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf | Qwen3.8 Flash-Next (arch qwen4exp, 512 experts), ISTA-DASLab GSQ-RCO IQ3_XXS, 75.84 GB in 2 shards. Needs the owner's yes for GPU0 | both
# two-card twins (2026-11-18): same files as the GPU1-only rows above
ladder-qwen36-35b-q8-2gpu | $H/ladder-qwen36-mtp/Qwen3.6-35B-A3B-Q8_0.gguf | Qwen3.6 35B A3B, unsloth MTP repo Q8_0 (MTP layer in the file), 37.80 GB | 2gpu
ladder-gemma4-26b-qatud-q4-2gpu | $H/ladder-gemma4-26b-qatud/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf | Google Gemma 4 26B A4B it QAT weights, unsloth qat-UD-Q4_K_XL (KLD 0.098, top-1 85.6% vs Google q4_0 70%), 14.25 GB | 2gpu
ladder-qwen36-35b-q4-2gpu | $H/ladder-qwen36-mtp/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf | Qwen3.6 35B A3B (arch qwen35moe, 3B active), unsloth MTP repo UD-Q4_K_XL (MTP layer in the file), 22.85 GB | 2gpu
ladder-flint-q4-2gpu | $H/flint/flint-UD-Q4_K_XL.gguf | Flint Preview (RecursiveSI, arch flint, 256 experts, always thinks), unsloth UD-Q4_K_XL, 25.05 GB | 2gpu
ladder-qwen38-27b-q4-2gpu | $H/qwen3.8-27b-v31/Qwen3.8-27B-UD-Q4_K_XL.gguf | Qwen3.8 27B (arch qwen35, dense), unsloth Dynamic v3.1 UD-Q4_K_XL, 17.66 GB | 2gpuslow
ladder-qwen38-27b-iq3s-2gpu | $H/ladder-qwen38-27b-ista/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf | Qwen3.8 27B, ISTA-DASLab GSQ-RCO IQ3_S with the MTP layer in the file, 12.12 GB | 2gpuslow
ladder-gemma4-31b-qatud-q4-2gpu | $H/gemma4-31b/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf | Google Gemma 4 31B it QAT weights (dense), unsloth qat-UD-Q4_K_XL (KLD 0.014, top-1 96.7%), 17.29 GB | 2gpuslow
ladder-bolt74b-q4-2gpu | $H/nemotron-bolt-74b/UD-Q4_K_XL/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-UD-Q4_K_XL-00001-of-00003.gguf | NVIDIA Nemotron 3.5 Bolt 74B A9B (arch nemotron_h_moe), unsloth UD-Q4_K_XL, 50.22 GB in 3 shards | 2gpuslow
TABLE
