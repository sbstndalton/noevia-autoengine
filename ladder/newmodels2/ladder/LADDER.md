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
9. Context goal (owner, `CONTEXT-GOAL.md`): each chosen model must hold at least 128K, better its native maximum. A quant is judged at the context it must serve. If Q8 cannot hold 128K with f16 KV on this machine and a lower quant can, that counts for the lower quant. The `ctx` step measures it (`./queue-model.sh <conf> --steps ctx`): 65536, 131072, then the native maximum if larger, each a filled needle test, never above the native maximum. It stops at the first size that fails. It was run on the Q8 references first (2026-11-17); run it again on the chosen quant when that is not Q8. Results: section "Context floor" below and MODEL-SCORECARD.md.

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
4. Context runs (`ctx` step). Done 2026-11-17 for the Q8 references of rows 1, 2, 5, 6, 9, 10 and for row 4 (jobs 0421aa to 0421as), ahead of the Q4 runs. Still to do: each later model after its Q8 set, and each chosen quant that is not Q8.
5. Last: Flash-Next, once the owner decides about GPU0.

## Context floor (`ctx` step, first runs 2026-11-17)

Owner rule: at least 128K for every model, better the native maximum, no YaRN or other extension. Native maximum below is the GGUF key `<arch>.context_length`. All runs: GPU1 only, image 5f60181, KV f16 on the GPU, nothing spilled to system RAM. Full numbers: MODEL-SCORECARD.md, section "Context".

| Row | Model and quant | Native maximum | Can it meet 128K natively? | Measured |
|---|---|---|---|---|
| 1 | LFM3 1.7B Q8_0 | 262,144 | yes | 131,072 passes (9 of 10 needles). 262,144 loads but recalls 7 of 10: fail. |
| 2 | LFM3 Omni 2B Q8_0 | 128,000 | Only as 128,000 tokens. Native maximum is 128,000, cannot reach 131,072 without extension. Owner to decide whether 128,000 counts as the 128K floor. | 128,000 loads (3.9 GB) and takes a full prompt. Needle test failed at every size: 32K 7 of 10, 65K 6 of 10, 128,000 2 of 10 (answer cut off). |
| 4 | Gemma 4 E4B QAT Q4 (production's file) | 131,072 | yes, and 131,072 is its ceiling | 131,072 passes (10 of 10). |
| 5 | Gemma 4 E2B UD-Q8 | 131,072 | yes by metadata, and 131,072 is its ceiling | 131,072 loads (4.1 GB) and takes a full prompt. Needle test failed at every size: 32K 4 of 10, 65K 6 of 10, 131,072 3 of 10. |
| 6 | Qwen3.5 4B UD-Q8 | 262,144 | yes | 262,144 passes (10 of 10), using 14.7 GB of the 16 GB card. |
| 9 | Bolt E4B UD-Q8 | 131,072 | yes, and 131,072 is its ceiling | 131,072 passes (10 of 10). |
| 10 | Gemma 4 E4B UD-Q8 | 131,072 | yes, and 131,072 is its ceiling | 131,072 passes (9 of 10). |

No model in this group has a native maximum under 128,000, so the line "native maximum is N, cannot meet the 128K floor without extension" applies to none of them in full. LFM3 Omni 2B is the edge case above. None of these seven can reach the 500K ideal natively.

What the two failures mean: Gemma 4 E2B and LFM3 Omni 2B miss needles at 32K as well, and not fewer at 32K than at 65K. So the failure is not caused by the longer context. These two small models do not list every fact when asked for all of them in one answer. The test has one question that asks for all ten. A test with one question per needle would separate "cannot find a fact at depth" from "does not list everything"; it is not built.

## End product

One table: job (fast replies, main chat, coding, tool use, long context, vision) to model and quant, with P1 score, first-answer time at 1K, 4K and 14K, decode speed, and largest proven context. It is filled from `evals/results/runs/ladder-*` and `ladder/results/timing/*` as the tranches finish.

- 2026-11-17 LFM3-1.7B: Q4_K_M chosen over Q8_0 (provisional). Decode 125 against 90 tok/s; quality mean 71.9 against 65.7 on the small suite; instruction score fell 14 points (12 items). Jobs 0400-0402, 0418-0420.
- 2026-11-17 LFM3-Omni-2B: Q4_K_M over Q8_0 (decode 130 against 92 tok/s; quality mean 44.2 against 43.4). Weakest model tested; recommend dropping (tool math 0, fails needle recall). Jobs 0403-0405, 0421-0423.
- 2026-11-17 gemma-4-E2B: Q4 rejected (mean 64.1 against 73.9; coding with tools 0 against 62.5). Decode 79 against 55 tok/s. Q6 queued. Jobs 0406-0408, 0424-0426.
- 2026-11-17 Qwen3.5-4B: Q4 rejected (mean 74.7 against 82.4, drops on six of nine tasks). Decode 48 against 29 tok/s. Q6 queued. Jobs 0409-0411, 0427-0429.
- 2026-11-17 Bolt-E4B: Q4 chosen over Q8 (mean 83.6 against 79.1, equal or better on all nine tasks; decode 43 against 33 tok/s). Context test at Q4 queued. Jobs 0412-0414, 0430-0432.
- 2026-11-17 gemma-4-E4B: Q4 provisionally over Q8 (mean 85.6 against 82.6; decode 47 against 31 tok/s). Knowledge 70 against 90 on ten items: know100 queued for both. Jobs 0415-0417, 0433-0435.
- 2026-11-17 gemma-4-E4B QAT Q4 (production file): quality mean 82.7, equal to non-QAT Q4 (85.6) and Q8 (82.6) within noise; fastest of the three (decode 52 tok/s) and passed 131K. Pick for the fast role: the QAT file, on the SYCL engine. Jobs 0436-0438.

## Owner direction 2026-11-17 18:50Z (14:50 Eastern)

- The lead decides drops. Dropped: Dory 4B (row 3: one Q5 quant only, needs its own fork image, slower and weaker than Gemma E2B and Qwen3.5-4B); GLM 4.7 Flash (row 14: weaker than Qwen3.5-9B at three times the size); LFM3 Omni 2B (row 2: weakest model tested, tool math 0, fails needle recall at every size).
- Gemma 4 26B A4B: the drop advice came from an older pass on both cards with an older image (tool use 3 and 4 of 10). Not dropped yet. One fair set on the current engine: QAT q4_0 on GPU1 (ladder-gemma4-26b-qat-q4, jobs 0467-0469). Drop it only if tool use is still far below the rest.
- DeepSeek: not now.
- Size cap: no model over 80 GB for now. Small and medium models first. Flash-Next IQ3_XXS (75.8 GB) stays last; Bolt-74B UD-Q4 (50.2 GB) stays in tranche 3.
- Engine: the lead adopts any change that makes the engine faster or more efficient without losing quality, including code from newer upstream versions, after a GPU1 check.

## No repeats for failures (owner, 2026-11-17 19:10Z)

- A model or quant that failed the quality rule gets no more tests of any kind (no MTP, ctx, know100 or reruns).
- Gemma 4 E2B dropped: Q4 failed quality and the model fails the 128K floor (misses needles at 32K too). Removed jobs 0446-0448, 0470 to evals/dropped. 0445 (its Q8 MTP tune) was already running and is left to finish; its result is recorded only as an MTP data point.
- Qwen3.5-4B Q4 failed: its MTP-file jobs 0481-0482 removed. The MTP-file Q6 jobs (0483-0484) wait in ladder/pending/ and go back to the queue only if Q6 passes.
- Same for Qwen3.5-9B: the MTP-file Q8 is queued (the reference passed); the MTP-file Q6 only if Q6 is ever needed and passes.
- 2026-11-17 Qwen3.5-9B: Q4 wins provisionally over Q8 (mean 85.7 against 86.9, within noise; decode 30 against 16 tok/s; 6.0 against 13.0 GB). know100 queued for both; Q4 ctx queued. Jobs 0439-0444.
- 2026-11-17 MTP finding (job 0445, Gemma 4 E2B Q8): drafting at depth 3-4 is +71-73% decode, but at temperature 0 the text differs from no drafting (small wording). The engine's verify batch is not bit-exact with single-token decode. So "same text" cannot prove MTP is lossless here; MTP needs its own quality run with drafting on. Next (normal turn): an mtp quality step (p1 with the tuner's best depth) for each picked quant.

## The 128K floor is always tested (owner, 2026-11-17 20:00Z: "You should be testing the 128k floor. Engrain that.")

- queue-model.sh default set is now smoke, p1, timing, ctx. ctx walks 131072 first, then the native maximum. 65536 only on request.
- Every quant that is a candidate gets its own 128K test, not just the winner. A quant that fails 128K fails the campaign (no repeats).
- Queued 20:00Z: LFM3-1.7B Q4, Qwen3.5-9B Q8, Qwen3.5-4B Q6, Gemma 4 12B Q8/QAT Q4/Q4, Gemma 26B QAT (0488-0501). Already queued: Bolt-E4B Q4, Gemma 4 E4B Q4, Qwen3.5-9B Q4. Dropped their 65536 jobs.

## Production engine decision (2026-11-17 21:05Z)

- Decided: production image moves to autoengine-llama:5f60181-master (SYCL), args and models.ini unchanged. PRODCHECK.md: all checks pass; 49K prompt first token 18.6 s against 41.6 s (Vulkan b12429); b11610 fails 49K with device lost. Handed to the Noevia overseer to apply on GPU0 with a canary.
- 2026-11-17 Qwen3.5-4B: Q6 wins provisionally over Q8 (mean 81.8 against 82.4; decode 37 against 29 tok/s; 4.15 against 5.95 GB). Final after its 128K test (0492-0493). Jobs 0449-0451. MTP-file Q6 jobs moved back from pending/.
- 2026-11-17 Bolt-E4B: Q4 REJECTED on the 128K floor (job 0453: 8 of 10 needles, 9 needed). Earlier provisional Q4 win withdrawn. Pick: Q8 (passed 131072). Remaining queued Q4 jobs moved to evals/dropped (no repeats).
- 2026-11-17 know100 setup fix: job 0454 (gemma-4-E4B Q8) finished MMLU-Pro 100 but GPQA hit the 5400 s per-task cap at 75 of 100. know100 now uses TASK_TIMEOUT=9600 and a larger job budget; new step know100g (GPQA-100 only) queued for Q8 (0502) and Q4 (0503). Edit ladder scripts only by writing a new file and renaming it over the old one: bash reads a running script by byte offset.

## Speed-up pass (owner 2026-11-18 00:50Z: "any way you can speed up this testing? ... looping and repeating tests")

Picks made now instead of more tests:
- Fast role: gemma-4-E4B QAT Q4 (production file). It matches Q8 quality (82.7 against 82.6), is the fastest gemma-4-E4B file (52 tok/s) and passes 131072. Plain UD-Q4 and Q8 are no longer candidates; Bolt-E4B dropped (QAT file is better and faster).
- Qwen3.5-9B: Q4 (85.7 against 86.9, 1.8x faster, 7 GB smaller). The know100 runs are dropped.
- Qwen3.5-4B: Q6 provisional (81.8 against 82.4); its 128K test decides.
Dropped jobs (16): know100/know100g 0481, 0482, 0502, 0503; MTP tunes and MTP-file twins of non-picks 0471, 0472, 0474, 0476, 0486, 0487; Qwen3.5-9B Q8 ctx 0490, 0491; native-max 262144 tests of Gemma 4 12B and 26B quants 0495, 0497, 0499, 0501.
Rules from here:
- Every candidate quant still gets the 131072 floor test (default set now smoke,p1,timing,ctx-131072).
- The native-maximum test, the MTP tune and the MTP quality check run only on the picked quant of each model.
- know100 only when two quants are within 2 points AND the pick would change which file production uses.
- Smoke is now 1 sample per task (was 3): it only proves the model loads and answers.

## The lineup the owner wants (2026-11-18 02:00Z)

1. **Flagship:** the best this hardware can run, for the hardest code, design and other tasks. The aim is to rival ChatGPT 5 / GPT Sol 5.6 ("flagship enough for this hardware"). Quality first; speed second. Candidates: Qwen3.8 Flash-Next, Qwen3.8-27B, Gemma 4 31B, Bolt-74B, Flint, Qwen3.6-35B-A3B. Judged with thinking on and the card's settings, on harder and larger tests than the n=10 greedy suite.
2. **Mid tier (real-time, back to back):** at least 25-30 tok/s decode, about Sonnet 4.5-level ability. Candidates: Qwen3.6-35B-A3B (46 tok/s earlier), Flint Q4 (46 tok/s), Gemma 4 26B A4B, Qwen3.8-27B if fast enough.
3. **Small tiers, in steps:** Qwen3.5-9B Q4, Qwen3.5-4B Q6, gemma-4-E4B QAT (fast role), LFM3-1.7B (routing).
Every tier must do Noevia's tasks: tool calls, 128K context, its chat roles.

Research changes 2026-11-18 (QUANT-SOURCES.md, CARD-SETTINGS.md):
- Gemma 4 12B and 26B A4B: Google q4_0 files replaced by Unsloth's QAT UD-Q4_K_XL (top-1 88.8% / 85.6% against 74% / 70%). Dropped jobs 0461-0463, 0496, 0467-0469, 0478, 0500. New sets queued: ladder-gemma4-12b-qatud-q4, ladder-gemma4-26b-qatud-q4.
- Gemma 4 12B MTP head: Unsloth publishes it (mtp-gemma-4-12B-it.gguf). Downloaded and mapped; no conversion needed.
- LFM3-1.7B: the lab's QAD-Q4_0 queued against our Q4_K_M pick.
- Every quality run so far used greedy decoding with thinking off, not the card settings. A p1card step (card settings, thinking on) is next for every pick and flagship candidate.

## Queue trim (owner 2026-11-18 02:20Z: "how long are these jobs?")

The tranche 3 build had queued 111 jobs, about 146 GPU hours by estimate. Trimmed to 55 jobs, about 44 h:
- All 49 p1card jobs parked in ladder/pending/p1card/. They go back only for the leading candidate(s) of each tier after the greedy p1 results, and only the hard tasks: mmlu_pro, gpqa, math_tools, humaneval_tools, ifeval and svg_art (design). Plain mbpp, math and humaneval are dropped (the tools versions cover them). The parked tasks for the small picks also wait.
- Flint Q8 set dropped (Q4 was decided in jobs 0300-0306; a Q8 rerun was a repeat). Flint Q4 keeps timing (visible-answer latency was never measured) and the 128K test.
- Bolt-74B 24GB build dropped. The UD-Q4 is the only Bolt-74B arm.

## Goal alignment log

Every check-in compares the queue with the goal (the lineup the owner wants) and the speed rules, fixes what breaks them and writes one line per change here.

- 2026-11-18 02:35Z: set up. Queue trimmed from 111 jobs (~146 h) to 57 (~48 h). Budget cap is now 48 h.
- 2026-11-18 03:00Z: qwen35-4b-mtp-q6 smoke+mtptune (0483, 0484) were queued ahead of the Qwen3.5-4B Q6 128K decision (0492); moved back to pending/ until Q6 passes 128K.
- 2026-11-18 03:30Z: dropped lfm3-1.7b-q4 ctx-262144. LFM3-1.7B Q8 already failed 262144 (7 of 10), so its Q4 cannot pass the native max; 131072 stays.
- 2026-11-18 03:40Z: Gemma 4 QAT MTP heads. The E4B QAT pick was mapped to the non-QAT E4B drafter. Unsloth publishes a QAT drafter (mtp-gemma-4-E4B-it.gguf, Q4_0, in unsloth/gemma-4-E4B-it-qat-GGUF): downloaded and mapped for ladder-gemma4-e4b-qat-*, before queued mtptune 0473. 12B and 26B QAT already use the QAT drafters.
- 2026-11-18 Gemma 4 12B: UD-Q4 (non-QAT) REJECTED, mean 81.2 against Q8 87.9 (math with tools 20 against 80). Its queued 128K job was dropped. The Unsloth QAT Q4 decides; Q6 only if that fails too.
- 2026-11-18 04:30Z: gemma-4-E4B QAT MTP: depth 2-3 gives +60-64 0ecode, but texts are not identical. The MTP quality step for the production file is the next normal-turn item.
- 2026-11-18 05:00Z: 128K results. Qwen3.5-9B Q4 passes 131072 (10/10) and 262144 (9/10). Qwen3.5-4B Q6 passes both (10/10), so Q6 is final; its MTP-file jobs 0483-0484 are back in the queue. LFM3-1.7B Q4 passes 131072 (9/10). Qwen3.5-9B MTP depth 3: +61- 2026-11-18 05:00Z: 128K results. Qwen3.5-9B Q4 passes 131072 (10/10) and 262144 (9/10). Qwen3.5-4B Q6 passes both (10/10), so Q6 is final; its MTP-file jobs 0483-0484 are back in the queue. LFM3-1.7B Q4 passes 131072 (9/10). Qwen3.5-9B MTP depth 3 gives +61 percent; texts differ.
- 2026-11-18 05:30Z: Gemma 4 12B Q8 FAILED 131072 (6 of 10, KV in RAM). Q8 fails the floor, so no more Q8 tests. The QAT Q4 128K test (KV on GPU) decides whether Gemma 4 12B stays.
- 2026-11-18 11:30Z: two-card mode added (DEV=both, gpu2.sh, TWO-GPU.md). GPU0 reserve 11,803 MiB for production; research may hold 4,500 MiB on GPU0.
- 2026-11-18 11:30Z: queued at the front 0520aa-0520ac ladder-gemma4-26b-qatud-q4-2gpu smoke, timing, ctx-131072 (0520aa is the first real two-card smoke).
- 2026-11-18 11:30Z: queued at the front 0520ad-0520af ladder-qwen36-35b-q8-2gpu smoke, timing, ctx-131072 (p1 already measured on GPU1; not repeated).
- 2026-11-18 11:31Z: dropped to evals/dropped/ 0521-0522 qwen36-35b-q4 timing, ctx-131072 (GPU1-only; its p1 0520 was running and is kept).
- 2026-11-18 11:31Z: dropped 0532-0534 flint-q4 smoke, timing, ctx-131072 (GPU1-only).
- 2026-11-18 11:31Z: dropped 0547-0550 qwen38-27b-q4 smoke, p1, timing, ctx-131072 (GPU1-only).
- 2026-11-18 11:31Z: dropped 0551-0554 qwen38-27b-iq3s smoke, p1, timing, ctx-131072 (GPU1-only).
- 2026-11-18 11:31Z: dropped 0564-0567 gemma4-31b-qatud-q4 smoke, p1, timing, ctx-131072 (GPU1-only).
- 2026-11-18 11:31Z: dropped 0577-0580 bolt74b-q4 smoke, p1, timing, ctx-131072 (GPU1-only).
- 2026-11-18 11:31Z: queued 0580aa-0580ac qwen36-35b-q4-2gpu smoke, timing, ctx-131072 (smoke added: timing needs it).
- 2026-11-18 11:31Z: queued 0580ad-0580af flint-q4-2gpu smoke, timing, ctx-131072.
- 2026-11-18 11:31Z: queued 0580ag-0580aj qwen38-27b-q4-2gpu smoke, p1, timing, ctx-131072 (same estimates as the dropped jobs).
- 2026-11-18 11:31Z: queued 0580ak-0580an qwen38-27b-iq3s-2gpu smoke, p1, timing, ctx-131072.
- 2026-11-18 11:31Z: queued 0580ao-0580ar gemma4-31b-qatud-q4-2gpu smoke, p1, timing, ctx-131072.
- 2026-11-18 11:31Z: queued 0580as-0580av bolt74b-q4-2gpu smoke, p1, timing, ctx-131072.
- 2026-11-18 11:31Z: small models (0581-0586, lfm3 and gemma4-e4b p1card) stay GPU1-only, at the end. Queue est 2,143 min (35.7 h) plus the running 0520, under the 48 h cap.

## Engine plan additions from halogen-flash-server (2026-11-18)
Ideas only (closed EULA). Full notes: HALOGEN-NOTES.md.
1. Byte-identical MTP verify at temp 0, checked on every build. This unlocks the +60% MTP decode gain with no quality step.
2. Prompt-lookup (n-gram) drafting for code and tool turns. Check upstream llama.cpp ngram/lookup types first.
3. An agent-turn latency benchmark (client-side, 30-96K context, tool results) in the harness.
4. Prompt cache modes, disk KV cache and session fork. These belong with Noevia (the oMLX two-tier idea).
5. NPU (intel_vpu on MS02) for small routing models. Later; needs OpenVINO.
- 2026-11-18 07:02Z: goal order (e). Moved the small-tier jobs (LFM QAD set, LFM and E4B p1card; about 5 h) to the end of the queue, after the mid and flagship candidates. Gemma 12B QAT-UD p1 81.8 against Q8 86.5 (5 points short) and Q8 failed 128K, so Gemma 12B is out; row goes in after its running ctx job.
- 2026-11-18 07:35Z: Gemma 4 12B dropped (QAT-UD Q4 81.8 vs Q8 86.5, 128K 8/10; Q8 128K 6/10). No queued jobs left for it. 0503 rc=127 was a race with my 07:02 rename (file moved while evalq started it); the renamed copy 0583 is still queued, nothing to rerun.
- 2026-11-18 08:32Z: PICK Gemma 4 26B A4B = QAT UD-Q4_K_XL (mean 83.7, 29-32 tok/s, passes 128K). It meets the mid-tier speed line. Queued at the front for the pick only: ctx 262144 (native) and mtptune (about 1 h). p1card waits for the mid-tier comparison with Qwen3.6-35B.
- 2026-11-18 08:34Z: queue-model --steps ctx re-queued the passed 131072 (0515aa); moved it to dropped (no repeats).
- 2026-11-18 09:02Z: Gemma 26B QAT-UD ctx 262144 FAIL 8/10 (KV in RAM); 131072 passes, so it stays the pick with max ctx 131072. Known .rc added: gemma4-26b-qatud-q4 ctx-262144, gemma4-12b-qatud-q4 ctx-131072.
- 2026-11-18 10:03Z: Gemma 26B QAT-UD mtptune: depth 1 best, +27% (about 41 tok/s). The baseline is not deterministic at temp 0 (MoE), so the MTP quality step decides. Leading NUL char in some outputs noted for the engine.

## Owner 2026-11-18 11:05Z: a complementary mid-tier pair is fine
- A pair that covers each other's weak spots is fine, e.g. Gemma 4 26B (knowledge, instructions, fast prefill about 900 tok/s) plus Qwen3.6-35B-A3B (math, tools, agentic; prefill about 290 tok/s).
- The mid tier can therefore hold two models, routed by task (the model decider). Judge each on its strong side, not only on the mean.
- Qwen4 is expected in about a day. When it lands, check the reputable-lab quants (QUANT-SOURCES.md) and run the default set (smoke,p1,timing,ctx-131072) at the front of the queue. Download nothing before release.

## Owner 2026-11-18 11:20Z: two models at once, one per card
- One option is the mid-tier pair kept loaded side by side, one model per B50 (for example Gemma 26B on GPU0 and Qwen3.6-35B on GPU1, with experts or KV spilling to RAM), so there is no model swap.
- The GPU1-only ladder results are exactly the per-card data for this: Gemma 26B Q4 about 31 tok/s (41 with MTP) fully on the card; on GPU0 alone the planner gives n_cpu_moe 13 at 128K and about 27 tok/s.
- The open question is the cost of running both at once: they share RAM bandwidth (76.8 GB/s), CPU threads for spilled experts, and 61 GB of RAM.
- Test, after the two-card mode lands: both models loaded together, both decoding at once, plus one alone, at 128K. Compare with one model across both cards (about 47 tok/s predicted, but with swaps).
- The layout decision is per tier and per use case. Both setups are valid answers; production stays Noevia's switch.

## Two-GPU testing (2026-11-18)
- Owner: research tests may share GPU0. Mid-tier and flagship candidates now also run the way production could run
  them: GPU0 + GPU1 + system RAM. The GPU1-only rows stay; they are the universal single-GPU data.
- Confs: `<original>-2gpu` (DEV=both, SPLIT=layer, `--fit on`), written by make-confs.sh (kinds 2gpu, 2gpuslow).
  Twins: qwen36-35b-q8, gemma4-26b-qatud-q4, qwen36-35b-q4, flint-q4, qwen38-27b-q4, qwen38-27b-iq3s,
  gemma4-31b-qatud-q4, bolt74b-q4.
- GPU0 reserve: 11,803 MiB stays free for production (its largest preset, about 8.7 GB, plus its fit margin and the
  Vulkan/SYCL gap). Research may hold 4,500 MiB on GPU0. The fit gets `--fit-target T0,1024`, T0 measured at each start.
- Guard: production restart or unhealthy, two failed /health, our GPU0 share over 4,500 MiB, or GPU0 free under
  768 MiB removes our container and the step exits 96 (GPU2_GUARD_STOP). Details and numbers: TWO-GPU.md.
- Planner predictions for Gemma 26B: about 47 tok/s two-card (55 with MTP) against 31 measured on GPU1 alone.
- Scorecard GPU column for these rows: "GPU0+GPU1+RAM".
- 2026-11-18 12:32Z: first two-card results (layer split, 4.5 GB GPU0 cap). Gemma 26B: same speed as one card. Qwen3.6 Q8: prefill 290 to 400, decode unchanged. Layer split buys memory, not decode speed. Tensor split (planner about 47 tok/s for Gemma 26B) needs about 10 GB on GPU0, more than the production reserve allows.
- 2026-11-18 13:05Z: PICK Qwen3.6-35B-A3B = UD-Q4_K_XL on two cards (p1 88.2 vs Q8 85.1; 39-42 tok/s, prefill about 1000; 128K pass). Mid-tier leader. Queued at the front: ctx 262144, mtptune, p1card (6 tasks, from the parked Q8 jobs retargeted to q4-2gpu). Dropped the duplicate ctx-131072 that queue-model added.
- 2026-11-18 13:35Z: Flint Q4 2gpu ctx-131072 (job 0580af) was a SETUP error: cut off at the 1536-token cap while thinking (0 answers). Set REASONING=on in its conf (4096 cap) and requeued once. Not a needle verdict. Note for make-confs: add a reasoning column for always-thinking models.
- 2026-11-18 14:05Z: Qwen3.6 Q4 2gpu mtptune void (guard rc 96: the MTP head took GPU0 to 4576 MiB against the 4500 budget; --fit does not count the draft). mtp-tune.sh now uses a 1536 MiB cushion (was 512) on two cards; requeued once (0580af91). Production unaffected.
- 2026-11-18 14:40Z: owner cap (1 Opus + 1 Sonnet B50 agents max). Stopped the b50-monitor screen (it called Haiku on changes; its alerts were no longer read). No B50 claude -p sessions were running. GPU queue keeps going on evalq (script).

## LAST ITEM (owner 2026-11-18 ~14:55Z): SenseNova-Loop-9B, experimental
- 2026-11-21 08:20Z B50 Qwen3.8-27B host q8_0 KV (Candidate O `c4da80ed`, 6 host layers, ub=256, SYCL0 GPU-tiled prefill + VNNI single-pass decode): 241,664 ctx PASS 10/10 needles at 214,571 uncached prompt tokens (`1000-kvhost-34b`): **95.16 prefill / 9.87 decode tok/s** (4.27x pp / 2.47x tg vs J/h8; GPU0 peak 10,175 MiB, total GPU 26,441 MiB, min free RAM 43.6 GB); 48K screen (`33b`) **190.29 pp / 14.77 tg tok/s** with 64/64 exact greedy parity vs stock. See `agents/newmodels2/kvhost/RESULT.md`.
- 2026-11-20 23:20Z B50 speed round 4: aligned 27B MTP matches candidate plain 6/6 long prompts (576/576 output IDs); medians 20.25 tok/s at 48K and 18.39 at 64K, so the 23 tok/s gate remains open. Relay overlap preserves screen IDs and acceptance. Draft KV-only setup fix 23e10c2d passes two exact 48K repeats at 23.66/23.42 tok/s; full image-g suite24 remains queued. See agents/newmodels2/speed-ideas/RESULT.md.
- 2026-11-20 23:02Z B50 Qwen3.8-27B host q8_0 KV: I/four host layers passed 10/10 needles at 131,072 allocated and 116,878 uncached prompt tokens, 63.71 prefill / 10.16 decode tok/s, target and draft q8_0, MTP depth two. J/eight-host-layer 241,664 smoke queued. See agents/newmodels2/kvhost/RESULT.md.
- 2026-11-20 22:23Z B50 Qwen3.8-27B host q8_0 KV. Four host layers completed 49,152 prompt tokens at 142.20 prefill and 12.14 decode tok/s, with the first 36 of 64 greedy token IDs matching stock. Ten host layers loaded the native 262,144 context at 9,659 MiB on GPU0. Deeper recall in progress. See agents/newmodels2/kvhost/RESULT.md.
- 2026-11-20 14:58Z B50 engine speed round 2 (Codex). Flash-Next kept depth 2 and passed 128K 10/10. 27B widened prefill by about 16% and traced greedy token drift to the target before verification. One slot stays the recommendation for both models. See agents/newmodels2/speed-ideas/RESULT.md.
- 2026-11-20 10:45Z B50 speed-ideas (Sol). Flash-Next fixed expert split lost decode and 56% of prefill, with 1/6 exact outputs. 27B head-first results were mixed and failed parity. Existing GEMV paths measure 249/285 effective GB/s for Q4_K/Q8_0. The new token checker found 27B MTP 1.91–1.97× faster with 4/6 exact long outputs. See agents/newmodels2/speed-ideas/RESULT.md.
- Looped 9B (layers 4-27 run twice, shared weights), hybrid linear/full attention, 512K native context, Apache-2.0. Vendor claims put it level with Qwen3.8-27B on agent benchmarks.
- Needs the OpenSenseNova/llama.cpp fork (commit 24ea7bb, arch sensenova_loop).
- Unsloth-style source: sensenova/SenseNova-Loop-9B-GGUF (Q4_K_M 5.8 GB, Q8_0 9.8 GB).
- Do this only when everything else in the queue is done:
  1. One Opus agent, only after `agent-router.py may b50 opus` says YES.
  2. Port the arch into our engine tree, build on the N5, and smoke on GPU1.
  3. Queue the default set (smoke,p1,timing,ctx-131072) for Q8 and Q4. Also try loop counts 2 and 3 if the fork exposes them.
- 2026-11-18 20:15Z: owner: Qwen3.8-27B fits on both GPUs. The layer-split run with a 4.5 GB GPU0 cap spilled to RAM (8.5 tok/s), which is not representative. The autoengine measured_best is tensor split + MTP 2 at 26.2 tok/s. Added conf ladder-qwen38-27b-q4-2gpu-tensor (GPU0 budget 10240 for this dense model) and queued smoke, timing and ctx-131072 next. Dropped the layer-split Q4 timing and ctx. The running p1 stays (quality is placement-independent). Rule: dense-model speed counts only fully on the cards.
- 2026-11-19 15:10Z: SenseNova-Loop-9B (B50 Opus agent). BUILT: arch sensenova_loop ported into engine/llama (branch sensenova-loop 0452c3ce in ~/noevia-work/autoengine, local only, no remote; worktree wt/sensenova-loop), libllama g++-built on the N5, copy-only images autoengine-llama:5f60181-sensenova-a (fork graph) and -b (+ our stacked-delta mHC Sinkhorn, exact math, 1.8x: decode 11.6 vs 6.3 tok/s, prefill ~107 vs ~70, Q4 GPU1; LLAMA_SENSENOVA_MHC_REF=1 = fork graph). Also needed the fork's fused attn_qkv_gate/ssm_beta_alpha loading (first smoke 0587 failed on it). Files Q4_K_M + Q8_0 in candidates/hf-downloads/ladder-sensenova-loop-9b (sha256 ok, 127 GB free). Loop count is NOT exposed: loop.count=2 is baked into the GGUF (block_count 57, per-layer arrays, MTP index), so no loop-2/3 confs (loop 2 = the shipped files). QUEUED: GPU1 smokes 0590 (Q4), 0591 (Q8); two-card (DEV=both, -sm layer, --fit on) default sets Q8 0592-0595 and Q4 0596-0599 (smoke, p1, timing, ctx-131072), est set by hand. FAILED: 0589/0590 Q4 GPU1 smoke: mmlu_pro/gpqa/ifeval ok, svg_art never ended. Cause is the harness, not the model: inspect's openai-api client read timeout defaults to 600 s (run-model's --timeout 2400 does not reach it), so 8192-token greedy SVG answers under ~13.6 tok/s are cancelled at 600 s and retried until the job timeout. SenseNova confs now pass -M client_timeout=2400; a harness-wide fix in evals/run-model.sh is the evals owner's call. Details: agents/newmodels2/sensenova/RESULT.md.
- 2026-11-19 19:05Z: SenseNova-Loop-9B MTP (B50 Opus agent). MISSING: the fork's MTP code was already ported; the gap (in the fork too) was sensenova_loop absent from llm_arch_supports_rs_rollback, so draft-mtp clamped n_rs_seq to 0, checkpointed the recurrent state every step and restored + replayed it on every rejected draft. PORTED: one arch case (branch sensenova-loop 9062473e), libllama g++ on the N5, copy-only image autoengine-llama:5f60181-sensenova-c. A/B Q4 GPU1 greedy (evalq 0593a/b), decode tok/s and acceptance: no MTP 11.7; image b n-max 1/2/3 14.4 (0.79) / 15.0 (0.59) / 15.4 (0.50); image c 18.6 (0.78) / 22.0 (0.64) / 22.3 (0.49). Text: b == c token for token; vs MTP off 256/256, 60 and 22 tokens before coherent near-tie rewordings (same split for every n-max). CHOSEN: image c, n-max 2 (n-max 3 is within noise). Confs ladder-sensenova-loop-9b-{q8,q4}-2gpu-mtp now IMG=...-sensenova-c. 0594 had exited rc=91 (no smoke under the -mtp conf name); requeued as 0595a smoke + 0595b timing, and 0597a smoke before 0598. Q8 two-card -mtp (image c, n-max 2): smoke 0595a rc=0 in 676 s (no-MTP smoke 1384 s); timing 0595b decode mean 13.7 tok/s at 1K-14K (no-MTP probe 8.8-9.1), prefill ~450. Details: agents/newmodels2/sensenova-mtp/RESULT.md.

## Owner 2026-11-18 ~20:20Z: KV may spill to RAM, with hot/cold swapping
- When a model's KV does not fit on the cards at 128K, spilling it to RAM is allowed. Weights stay on the cards (dense models especially).
- Engine work: a hot/cold KV tier. Recent and active KV stays on the GPU; older context lives in RAM and is swapped in on demand. Design notes: autoengine/research/OMLX-SSD-KV.md. It builds on what is already measured: --cache-ram and slot save/restore, 31K restore 1.9 s against 67.7 s cold.
- Not built yet. It is the next engine item, before the runtime rebuild, and needs one Opus agent (router `may b50 opus`).
- Until then the ladder ctx tests use the existing fallback: KV fully in RAM (-nkvo), reported as kv=ram.

## Owner 2026-11-18 ~20:35Z: MoE spill order and hot experts
- Order: fill GPU0's research share and GPU1 first, then system RAM. This is the ladder's two-card mode: -sm layer + --fit across both cards, experts go to RAM last.
- When experts spill to RAM, the hot (most-used) experts stay on the GPU and cold ones go to RAM. Owner reference: "WiCi" (source link not given yet).
- What we have:
  - hotx, a hot-expert GPU pin in engine/llama (HOTX.md). Built and default off. Its +24% on Flash-Next was withdrawn on 2026-11-13: the gain was page-cache warmth.
  - The InferSSD SYCL expert tier: GPU0 refill cache + GPU1 pinned hot set.
- Next engine item, after the KV hot/cold agent (one Opus slot): retest hot-expert pinning on a model that really spills, Qwen3.6-35B Q8 two-card (about 19.5 GB on the cards, the rest in RAM). ABAB against plain --fit, cold page cache dropped on both arms (posix_fadvise DONTNEED). Adopt it if the gain is >= 3% with matching outputs.
- Also known: 27B Q4 at 128K fits on both cards with no KV offload (0513: 13.9/13.9 GiB, 13.1 tok/s decode at 128K). That needs most of GPU0, so it is only possible when GPU0 has room.
- Owner's tier order (2026-11-18 ~20:40Z): experts ranked by use. The hottest go on the main GPU, the next hottest on the second GPU, and the coldest that fit nowhere live in system RAM, with hot swapping as usage shifts.
  - "Main GPU" here means GPU0: Gen5 x8, the fastest link.
  - In production GPU0 also runs the production model, so the research share there is small (4.5 GB). Until production moves, the effective order is GPU0 share (hottest), then GPU1, then RAM.
  - The InferSSD tier design (GPU1 pinned hot set + GPU0 refill cache) gets reordered to match.
  - The retest measures: plain --fit, then hotx single-GPU pin, then the three-tier ranking.
  - Which GPU is "main" is measured, not assumed (owner ~20:45Z). The links are uneven: GPU0 Gen5 x8 at 26.6 GB/s measured host-to-device, GPU1 Gen4 x4 at 6.9 GB/s (ae-plan probe, pcie_meas_gbs).
    - Resident experts do not use the PCIe link. Refills from RAM and cross-GPU activations do.
    - So the fast-link GPU probably wants the swap/refill traffic, and the slow-link GPU the static pinned set. That is the InferSSD tier's original split.
  - The retest runs both orientations (hottest on GPU0 vs hottest on GPU1) as ABAB and keeps the faster. The planner (ae-plan) then picks orientation from probe bandwidths for any machine, so it generalises to other hardware (#3068).
- 2026-11-18 20:40Z: KV hot/cold step (a) built: LLAMA_KV_HOST_LAYERS=N keeps N layers of KV in RAM (their decode attention on the CPU), the rest on the GPU; default off. Image autoengine-llama:5f60181-kvhot-b (branch kv-hotcold, libllama g++-built on the N5). GPU1 bench queued as evalq 0580ah05 (Qwen3.5-9B, 64K, GPU / -nkvo / 2 and 4 layers in RAM); it appends its numbers here. Design and 27B plan: autoengine/research/KV-HOTCOLD.md.
  - Reference design: TokenWing (runmyai.org, MIT, llama.cpp fork). Experts are cached per layer in RAM with decayed-count eviction; VRAM holds the hottest experts, swapped every 8 tokens; routers for L+1/L+2 prefetch; GPU and CPU compute their expert shares in parallel. MIT, so its code can be ported to SYCL for our tier. It ignores uneven links, which we add.
- 2026-11-18 21:22Z: KV hot/cold step (a) (Qwen3.5-9B UD-Q4_K_XL, ctx 65536, 60K prompt, GPU1): decode tok/s GPU 23.4, -nkvo 2.7, 2 layers in RAM 7.9, 4 in RAM 4.6; prefill 1099 / 871 / 1047 / 1032. Details: autoengine/research/KV-HOTCOLD.md.
- 2026-11-18 21:34Z: KV hot/cold step (a) (Qwen3.5-9B UD-Q4_K_XL, ctx 65536, 60K prompt, --threads 16, GPU1): decode tok/s GPU 23.6, -nkvo -, 2 layers in RAM 11.1, 4 in RAM 7.1; prefill 1120 / - / 1049 / 1030. Details: autoengine/research/KV-HOTCOLD.md.
- 2026-11-19 04:25Z: expert tiers built (branch xtier 6324b872, image autoengine-llama:5f60181-xtier-a, AE_EXPERT_TIERS=1, default off): hotx extended to heat-ranked slots on the main GPU + second GPU, the rest on the CPU, re-ranked every 8 tokens with async uploads; AE_EXPERT_MAIN_GPU=0|1|auto. CPU tests bitwise. ABAB on Qwen3.6-35B Q8 two-card queued as evalq 0580ap1a-j (A fit / B hotx pin / C main GPU0 / D main GPU1, + O flag-off reference), after the running 0580ap; table in wt/xtier/engine/bench/xtier-results/SUMMARY.md. Details: autoengine research/EXPERT-TIERS.md (branch xtier).
- 2026-11-19 06:00Z: expert tiers ABAB pass 1 (Qwen3.6-35B Q8 two-card, cold cache; decode 1K/4K/14K, prefill): A plain fit 32.9/32.5/31.4, pp 461; B hotx pin GPU1 32.2/32.0/30.6, pp 257; C tiers main=GPU0 32.3/31.3/30.1, pp 191; D tiers main=GPU1 30.8/30.0/28.3, pp 236. NOT adopted (no arm >= +3%; prefill -45..-59% because --cpu-moe offloads all 40 layers). Hottest on the fast link (C) beats the slow link (D) by 4-6%. The first run found a SYCL issue (in-place Q8_0 MoE reorder vs later uploads), fixed. Pass 2 + layout-layer arm F queued; next idea: tier only the layers fit leaves in RAM. EXPERT-TIERS.md (branch xtier).

- Model database (2026-11-18): `bash ~/noevia-work/agents/newmodels2/modeldb/rebuild.sh` rebuilds modeldb.sqlite and index.html (quality, speed, context, MTP, verdicts per model) from the finished results; read-only on sources, no AI. Add `--refresh` to rerun evals/bin/report.py first.
- 2026-11-19 03:40Z: owner caught it: after the 27B Q4 fix, the IQ3_S and Gemma 31B dense runs still used layer split + 4.5 GB GPU0 cap + no MTP (IQ3_S 8-9 tok/s). Measured: 27B Q4 tensor+MTP2 = 26.4/25.3/22.3 tok/s at 1K/4K/14K (matches rules 26.2). Its 128K test was voided by the guard (GPU0 10.86 GB > 10.24 budget, KV). New confs: iq3s-2gpu-tensor (MTP builtin), gemma4-31b-qatud-q4-2gpu-tensor (MTP head file), q4-2gpu-tensor-kvh (kvhot image, LLAMA_KV_HOST_LAYERS=4, so KV spills to RAM instead of over budget). Queued next. Dropped the layer-split gemma31b timing/ctx. The running gemma31b p1 stays (quality is placement-independent).
- 2026-11-19 04:10Z: owner: Q4 is the floor for any model that fits in RAM. IQ3_S (Qwen3.8-27B) is out; dropped its queued jobs, and its earlier results stay as history only. Dense models are never paired or run side by side; only MoE models are (one per card). A dense model gets both cards to itself. align-check.sh now flags below-Q4 quants.
- 2026-11-19 04:15Z: owner refinement: the Q4 floor applies to small/medium models (27B: IQ3_S loses too much). Big MoE models (Flash-Next class) may use IQ3/Q3 where quality holds. align-check exempts BIGMOE from the floor.
- 2026-11-19 15:50Z goal alignment: owner asked where the MTP head was for SenseNova. The GGUF has a builtin MTP layer and our port builds its MTP graph, but timing 0594/0598 ran without --spec-type. New confs ladder-sensenova-loop-9b-{q8,q4}-2gpu-mtp (draft-mtp, n-max 2); jobs renamed to 0594/0598-...-mtp-timing. align-check.sh now also finds builtin heads from the GGUF header (nextn_predict_layers), not only from the file name.

## Engine view (2026-11-19)
- 2026-11-19: Basalt-style placement + live dashboard page in agents/newmodels2/engine-view/ (ssh -L 18771:127.0.0.1:18771 ms02, http://127.0.0.1:18771; ./start.sh). Read-only; ladder logs keep no buffer lines, so most placements are size-based estimates (labelled). See its README.md.
- 2026-11-19 engine view (Basalt-style placement + live dashboard) PARKED by the owner until after the Rust port; see agents/newmodels2/engine-view/PARKED.md. Restyle to the Noevia design language, not a straight copy.
- 2026-11-20 02:58Z: queued p1 for qwen38-27b-q4-2gpu-tensor-kvq8 (smoke+timing passed 0600/0601; 128K 0602 failed: guard GPU0 10581>10240 MiB + no usage record; gemma4-31b kvq8 0603-0605 rc=6/91 setup, not retested). Keeps GPUs busy.

## NEVER GIVE UP ON A TEST (owner 2026-11-20, binding for every agent and check-in)
A setup error is not a verdict. rc=96 (GPU0 guard stop), rc=6 (server did not load), rc=91 (smoke gate missing), "request failed / no usage record" and Level Zero / OOM crashes are problems to FIX and rerun, never reasons to drop or abandon a model or conf. Before concluding anything fails: try at least three distinct reasoned fixes (split ratio, batch/ubatch, context handling, KV types, an existing image variant), read the engine log for the exact failing allocation, write down what was tried, and only then record a verdict with evidence. Quality or 128K-recall failures with a clean run are real verdicts. A small Luna low watcher (agents/bin/watch-failures.sh, alerts to the B50 thread and agents/newmodels2/ALERTS.md) flags failures; a Sol 6.2 high (or Opus medium if Claude has headroom per usage-burn.py) fixer is then started through the router. Max 3 test passes per model still applies.
- 2026-11-20 04:05Z: B50 check: queue empty, GPUs idle; made ladder-flashnext-iq3xxs-2gpu (DEV=both, --fit on) and queued smoke,p1,timing,ctx-131072 (Flash-Next, flagship candidate, no scorecard row yet).
- 2026-11-20 04:30Z: Flash-Next IQ3_XXS 2gpu smoke 0609 rc=6: conf had MTP flags but the model has no MTP layers; removed them from the conf, requeued smoke,p1,timing,ctx.
- 2026-11-20 05:10Z: align-check NO-MTP on 0615 (flashnext-iq3xxs-2gpu) is a false positive: GGUF has no MTP layers (smoke 0609 rc=6 with MTP flags, fixed 04:30Z); timing runs without MTP.
- 2026-11-20 05:55Z: align fix: Flash-Next IQ3_XXS timing 0615 had no MTP; moved to dropped, queued smoke+timing on ladder-flashnext-iq3xxs-2gpu-mtp (builtin head, --spec-type draft-mtp n-max 2).
- 2026-11-20 07:45Z: FIX draft-head discovery (owner order): new ladder/mtp-resolve.sh, hooked after the conf load in run-step.sh, ctx-run.sh, evals/bin/run-model.sh, evals/run-model.sh. A conf asking for --spec-type draft-mtp now gets a head automatically: existing --model-draft, conf MTP_HEAD, builtin head in the GGUF (wins, so the 27B UD-Q4_K_XL config is unchanged), ladder/mtp-heads.tsv, then auto-scan of same-family hf-downloads dirs (MTP/mtp-*.gguf, Q4 first); if none is found it drops the MTP flags and runs without MTP instead of failing rc=6/rc=91. Log line [mtp-resolve]. Tested: Flash-Next -mtp conf now resolves to mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf. Failed 0618/0619 not requeued (same as mtphead set 0621-0623). Models kept: Flash-Next ISTA-DASLab GSQ-RCO IQ3_XXS (in use; card recommends IQ3_S 83.6 GB, Q2_0 is the speed build), 27B unsloth UD-Q4_K_XL (builtin MTP, plus unsloth MTP/mtp-Qwen3.8-27B-Q4_0.gguf on disk).

## NO SHORT-PROMPT TESTS (owner 2026-11-20, binding)
Nothing is tested with short prompts. Every speed/timing measurement, A/B arm, determinism check, concurrency test and MTP test uses a prompt of AT LEAST 48K tokens (49152). The timing step now defaults to --sizes 49152 with a 57344 server context (env TIMING_SIZES / TIMING_CTX override; stream-timing.py takes --sizes). Smoke tests may stay short (they only prove the server loads). Context tests (ctx-N) already fill the context. Report tok/s at 48K and deeper; old 1K/4K/14K numbers stay in the scorecard as history but are not used for decisions.
- 2026-11-20 17:05Z B50 p1 storage fix: 0900-speed3-01c-dense-p1 hit ENOSPC writing results on the root filesystem at 15:42Z, before 0628 started. Build caches and old worktrees accounted for about 39 GB of root pressure recovered by the separate owner cleanup. The transient writer at 15:42Z could not be identified. The same model and nine P1 tasks ran as 0900-speed3-11-b50-dense-p1-retry with results and state, temporary files, and warm dataset caches redirected to /srv/noevia-models/b50-scratch/0900-speed3-11-b50-dense-p1-retry. Evalq finished rc=0 in 3534s. All nine Inspect logs recorded success, with 91 samples and zero sample errors. Disk samples showed at least 56.4 GiB free on root and 126.4 GiB on the model volume throughout the retry.
