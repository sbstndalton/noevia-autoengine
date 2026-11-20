# Model and quant ladder (MS02, GPU1 only)

Written 2026-11-17 02:25Z. Owner goal: pick the model and quant for every job, as fast as possible without losing quality. Start each model at Q8. Go lower only with evidence. Smallest model first, Flash-Next last. DeepSeek is skipped (needs more RAM).

Model identity below comes from each file's GGUF header (`ladder/ggufmeta.py`) and the Hugging Face repo, not the file name. Published quants and sizes come from the public Hugging Face API (`ladder/hf-list.py`, no token). Sizes are GB (10^9 bytes).

## Decision rule

1. Q8 is the reference for each model.
2. A lower quant replaces Q8 only if both hold:
   - Overall P1 quality is within noise of Q8. Same suite, same image, same settings, same card. Only the model file differs.
   - It is faster, or it frees memory that buys speed or context.
3. Noise: P1 has 8 to 15 items per task. Under about 2 points on the mean of the nine tasks is equal. One task moving by one or two items is noise.
4. Close call (2 to 5 points apart, or one task far apart): run the 100-item knowledge extension once on both quants (`--steps know100`: MMLU-Pro 100 and GPQA 100). Equal there means the lower quant passes.
5. More than 5 points worse on P1, or clearly worse on the 100-item run: the lower quant is rejected.
6. Requests cut off at the token cap are counted apart. A task where one quant has more capped requests is flagged, not read as a quality loss. (This is the suspected cause of the false Q8 drop on Flint.)
7. Order of tests: Q8, then Q4. If Q4 passes, use Q4. If not, test Q6. If Q6 passes, test Q5. Use the lowest quant that passes.
8. At most three passes per model and quant: smoke, P1, timing. The 100-item run is the one allowed extra, only for a close call.
9. Context goal (owner, `CONTEXT-GOAL.md`): each chosen model must hold at least 128K, better its native maximum. A quant is judged at the context it must serve. If Q8 cannot hold 128K with f16 KV on this machine and a lower quant can, that counts for the lower quant. After the quant is chosen, run a context ladder for it: 32K, 64K, 128K, native maximum, each a filled needle test. Stop at the first rung that fails.

## Standard set per model and quant

`ladder/queue-model.sh CONF` queues three evalq jobs:
- smoke: P1 tasks at 3 items each. Proves the model loads and answers.
- p1: the nine P1 tasks (knowledge, instructions, SVG, math, code, tools).
- timing: streaming, cold, at about 1K, 4K and 14K prompt tokens of real mixed text, 3 runs each. Records first reasoning token, first visible answer token, prefill speed, decode speed, reasoning tokens, and requests cut off at the cap.

All ladder confs use image `autoengine-llama:5f60181-master`, GPU1 only, 32K context, f16 KV, thinking off, greedy sampling.

## Engine image check

Checked by searching the image's binaries for each architecture name (no GPU used).
- `autoengine-llama:5f60181-master` knows: lfm3, gemma4, qwen35, qwen35moe, deepseek2, flint, qwen4exp, nemotron_h_moe.
- It does not know `dory`. Only `llama-sycl:dory-98a74c97-b50` does.
- A load on GPU1 with this image is proven so far for LFM3-1.7B (job 0400) and Flint (0300 to 0306). Each other model proves it in its own smoke job.

## Old evidence: is it valid for this comparison?

- Leaderboard pass1 (2026-11-11 to 11-13): older images, most small models on GPU0, large ones on both cards. Good as a first look. Not valid for a matched Q8-versus-lower comparison.
- Campaign 0043 (jobs 0150 to 0213): GPU0 or both cards, image 2dd4f55, 16K context. Same verdict.
- Flint 0300 to 0306: GPU1 + RAM, image 5f60181. Valid. Reused, not repeated.

## The ladder, smallest first

| # | Model (from metadata) | On disk | Missing quants needed (download GB) | Evidence so far | Planned runs | Candidate for | Verdict |
|---|---|---|---|---|---|---|---|
| 1 | LiquidAI LFM3 1.7B. arch lfm3. Native context 262K. | Q8_0 1.85 | Q4_K_M 1.10, Q6_K 1.43, Q5_K_M 1.26 (all downloaded 02:21Z) | pass1 `lfm3-1.7b` (GPU0, old image): knowledge 37.5, math 60, code 76.9, 91 t/s. Not valid here. | Q8 set queued (0400 to 0402). Then Q4. Q6 and Q5 only if Q4 fails. | Fast replies, routing. | Keep. Weak on knowledge and math, so a helper, not a chat model. |
| 2 | LiquidAI LFM3 Omni 2B. arch lfm3. Native context 128,000. Text path only so far. | Q8_0 1.85 | Q4_K_M 1.10 (downloaded). No Q6 or Q5 is published. Vision projector not on disk (Q8 0.51). | No P1 result found. | Q8 set queued (0403 to 0405). Then Q4. | Fast vision, if vision is tested. | Keep for now. Decide after its first P1. |
| 3 | NVIDIA Nemotron-Labs Dory 1.0 4B. arch dory (looped). Native context 262K. | Q5_K_M 3.67 | None exists. The repo publishes only Q5_K_M. No Q8, so no ladder is possible. | pass1 `nemotron-dory-4b` (GPU0, fork image): knowledge 31.2, instructions 76.4, 23.7 t/s. | None. | None. | DROP. Slower and weaker than Gemma E2B and Qwen3.5-4B, needs its own fork image, and has one quant only. Not worth more GPU time. |
| 4 | Google Gemma 4 E4B it, QAT weights. arch gemma4. Native context 131K. Production's file. | qat-UD-Q4_K_XL 4.22 | None. The QAT repo has only Q2 and Q4. No QAT Q8 exists. | None matched. | One standard set (`ladder-gemma4-e4b-qat-q4`), compared against row 10's Q8. | Fast replies (today's role). | Keep. It is a separate Q4 arm of row 10. |
| 5 | Google Gemma 4 E2B it. arch gemma4, 4.6B stored, 2B effective. Native context 131K. | UD-Q8_K_XL 5.28 | UD-Q4_K_XL 3.18, UD-Q6_K_XL 4.71, UD-Q5_K_XL 4.29 (downloading) | pass1 `gemma4-e2b` (GPU0, old image): knowledge 50, tools 61.3, 54 t/s. Not valid here. | Q8 set queued (0406 to 0408). Then Q4. | Fast replies. | Keep. |
| 6 | Qwen3.5 4B. arch qwen35. Native context 262K. | UD-Q8_K_XL 5.95 | UD-Q4_K_XL 2.91, UD-Q6_K_XL 4.15, UD-Q5_K_XL 3.25 (downloading) | No P1 result found. | Q8 set queued (0409 to 0411). Then Q4. | Fast replies, small tool use. | Keep. |
| 7 | Qwen3.5 9B. arch qwen35. Native context 262K. Vision projector on disk. | UD-Q4_K_XL 5.97 | UD-Q8_K_XL 12.97, UD-Q6_K_XL 8.76 (downloading) | pass1 `q35-9b` (GPU1, old image): math 100, code 91.4, tools 93.8, instructions 100, 29 t/s. Old image, so rerun. | Tranche 2: Q8 set, then Q4, then Q6 if needed. Q8 leaves about 3 GB for KV on one card, so 128K at Q8 is unlikely. | Main chat on one card, tool use, long context. | Keep. Strong for its size. |
| 8 | Google Gemma 4 12B it. arch gemma4. Native context 262K. Vision projector on disk. | QAT q4_0 7.0 (separate QAT weights) | UD-Q8_K_XL 13.64, UD-Q6_K_XL 10.69, UD-Q4_K_XL 7.37 (downloading). QAT repo has only Q4. | pass1 `gemma4-12b` (GPU1, old image): knowledge 70, code 93.6, instructions 100, 22.5 t/s. Old image, so rerun. | Tranche 2: Q8 set, then QAT q4_0 and UD-Q4. | Main chat on one card, vision. | Keep. |
| 9 | NVIDIA Nemotron 3.5 Bolt E4B. Gemma 4 E4B finetune, arch gemma4. Native context 131K. | UD-Q8_K_XL 8.19, BF16 15.05 | UD-Q4_K_XL 5.06, UD-Q6_K_XL 7.26, UD-Q5_K_XL 5.83 (downloading) | Campaign P1 0154 (Q8) and 0152 (BF16), stream 0177: 33 t/s. GPU0, 16K. Not valid here. BF16 was no better than Q8, so no more BF16 runs. | Q8 set queued (0412 to 0414). Then Q4. | Fast replies. | Keep. |
| 10 | Google Gemma 4 E4B it. arch gemma4, 7.5B stored, 4B effective. Native context 131K. | UD-Q8_K_XL 8.71 | UD-Q4_K_XL 5.13, UD-Q6_K_XL 7.46, UD-Q5_K_XL 6.66 (downloading) | Campaign P1 0156, stream 0179: 31 t/s. GPU0, 16K. Not valid here. | Q8 set queued (0415 to 0417). Then Q4 and the QAT Q4 of row 4. | Fast replies (today's role). | Keep. |
| 11 | Google Gemma 4 26B A4B it, QAT weights. Mixture of experts (128 experts). Native context 262K. Same model as row 12. | QAT q4_0 14.4 | Q8_0 26.86 (shared with row 12) | pass1 `gemma4-26b-a4b` (both cards): tools 52.5, math with tools 30. | One standard set only if row 12 is kept. | Unclear. | Low priority. See row 12. |
| 12 | Google Gemma 4 26B A4B it. Mixture of experts. Native context 262K. | UD-Q4_K_XL 17.0 | Q8_0 26.86, UD-Q6_K_XL 23.30, UD-Q5_K_XL 21.22 | pass1 `gemma4-26b-a4b-ud` (both cards): tools 45, math with tools 40, 39 t/s. | None yet. | None clear. | Recommend DROP. Tool use was far below every other candidate in both forms (3 and 4 of 10 against 8 to 10 of 10). That gap is larger than noise. Ask the owner before spending 27 GB and GPU time. |
| 13 | Google Gemma 4 31B it, QAT weights. Dense. Native context 262K. | qat-UD-Q4_K_XL 17.3 | Q8_0 32.64 (non-QAT), UD-Q6_K_XL 27.52 | pass1 `gemma4-31b` (both cards): best knowledge 88.8, but 10.5 t/s. | One standard set at Q4 on GPU1 + RAM as a quality reference. No Q8 run. | Quality reference only. | Too slow on one card. A dense 33 GB Q8 would put half its layers on the CPU. Not worth the GPU time. Useful only on both cards, which is the owner's call. |
| 14 | Z.ai GLM 4.7 Flash. arch deepseek2, mixture of experts (64). Native context 203K. | UD-Q4_K_XL 17.5 | Q8_0 31.84 | pass1 `glm47-flash` (both cards): knowledge 43.8, tools 67.5, 27.5 t/s. | None. | None. | DROP. Weaker than Qwen3.5-9B at three times the size. |
| 15 | Qwen3.8 27B V3.1. arch qwen35, dense. Native context 262K. | UD-Q4_K_XL 17.66, UD-Q6_K_XL 25.30, Q8_0 29.05 | None | Campaign P1 0164 (Q4) and 0166 (Q6). Q8 P1 failed to start (0181, 0182). Stream 0186: 24 t/s on both cards. 128K gate passed earlier. Not matched. | Tranche 3 on GPU1 + RAM with `--fit`: Q8, Q6, Q4 sets. Quality from these is valid anywhere. Speed is not: this model's real home is both cards. | Main chat (today's role), long context. | Keep. Speed must be re-measured on both cards later (owner decision). |
| 16 | NVIDIA Nemotron 3.5 Bolt 74B A9B. arch nemotron_h_moe (345 experts). Native context 262K. The "24GB" file is a packed 2-bit-class build (header says IQ2_XXS). | 24GB build 22.0, UD-Q4_K_XL 50.2 | Q8_0 78.9 and UD-Q6_K_XL 72.4 cannot fit (16 GB card + 61 GB RAM). UD-Q5_K_XL 58.9 would leave too little RAM. | pass1 `nemotron-bolt-74b` (UD-Q4, both cards): knowledge 37.5, 17.5 t/s. Campaign P1 0169 (24GB build). | Tranche 3: UD-Q4 as the reference (largest that can load), then the 24GB build. | Unclear. | Low priority. Its knowledge score was low for its size. Run only after rows 15 and 17. |
| 17 | Qwen3.6 35B A3B. arch qwen35moe, 3B active. Native context 262K. Vision projector on disk. | UD-Q4_K_XL 22.36 | Q8_0 36.90, UD-Q6_K_XL 31.84, UD-Q5_K_XL 26.59 (tranche 3 download) | pass1 `q36-35b-a3b` (both cards): code 93.6, tools 93.8, 46 t/s. Not matched. | Tranche 3 on GPU1 + RAM: Q8 set, then Q4, then Q6 if needed. | Coding, tool use. | Keep. Strong candidate. |
| 18 | Flint Preview (RecursiveSI). arch flint, 256 experts. Native context 262K. Always thinks; no off switch in its template. | UD-Q4_K_XL 25.05, Q8_0 42.30 | None | Measured on GPU1 + RAM: Q4 smoke 0300, P1 0301, timing 0302. Q8 smoke 0303, P1 0304, timing 0306. Mean of 9 tasks 0.718 (Q4) against 0.684 (Q8); without SVG 0.729 against 0.738. Decode 46/44/41 t/s (Q4) against 36/35/33 (Q8). | None. Not repeated. | Lighter chat. | DECIDED: Q4. Open gap: time to the first visible answer was never measured (old script). The new timing script measures it. |
| 19 | Qwen3.8 Flash-Next GSQ-RCO (ISTA-DASLab). arch qwen4exp, 512 experts. Native context 262K. | IQ3_XXS 75.8 (two shards) | Q8 is 228 GB and cannot fit this machine. UD-Q4 is 111 GB, also too large. IQ3_XXS is the largest quant that has loaded here, so it is the reference. | Stream 0190: 15 t/s. 196K context, 10 of 10 needles (0212). No P1 on this quant. All on both cards. | Blocked on GPU1 alone: 75.8 GB is more than GPU1 plus free RAM (about 15 + 46 GB). It needs both cards or the SSD tier. | Top chat, long context. | Keep, but it needs the owner's yes for GPU0 before any run. |
| - | DeepSeek | - | - | - | None. | - | Skipped by the owner (needs more RAM). |

## Tranches

1. Running now: Q8 sets for rows 1, 2, 5, 6, 9, 10 (jobs 0400 to 0417).
2. Next: lower quants of tranche 1 (Q4 first), row 4, and rows 7 and 8 (Q8, then lower). All fit GPU1 alone.
3. Then, on GPU1 + RAM with `--fit`: rows 17, 15, 13 (Q4 only), 16.
4. Then context ladders for each chosen quant (32K, 64K, 128K, native).
5. Last: Flash-Next, once the owner decides about GPU0.

## End product

One table: job (fast replies, main chat, coding, tool use, long context, vision) to model and quant, with P1 score, first-answer time at 1K, 4K and 14K, decode speed, and largest proven context. It is filled from `evals/results/runs/ladder-*` and `ladder/results/timing/*` as the tranches finish.

- 2026-11-17 LFM3-1.7B: Q4_K_M chosen over Q8_0 (provisional). Decode 125 against 90 tok/s; quality mean 71.9 against 65.7 on the small suite; instruction score fell 14 points (12 items). Jobs 0400-0402, 0418-0420.
