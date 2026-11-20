# Quant sources per model (research only, nothing downloaded)

Written 2026-11-18 01:45Z (20:45 Eastern, 17 Nov). Answers the owner's question: "did the chosen quants have a reason to choose them? Did you research them? Big labs? Benefits?"

Plain answer: before this file, no. We took Unsloth UD files by habit, plus LiquidAI's own GGUFs, Google's QAT q4_0 / Unsloth's QAT file, and ISTA-DASLab GSQ-RCO for Flash-Next. The ladder then tested them on our own suite. This file lists what else the big labs publish, what quality evidence each one has, and which few files could beat the current pick.

How it was made: Hugging Face Hub listings (file sizes from the Hub, GB = 10^9 bytes, shards added up) and the model cards, unsloth docs, bartowski cards, ISTA cards and the Google QAT blog. Checked 2026-11-17. Spot checks done by hand: LiquidAI QAD-Q4_0 file (1.05 GB), Google E4B QAT q4_0 (5.15 GB), ISTA Qwen3.8-27B IQ3_S-mtp (12.12 GB). Tensor types of our Flash-Next and Bolt-74B 24GB files were read from the GGUF headers on disk. Card text was treated as data. Publishers allowed: the model's own lab, Unsloth, bartowski, ggml-org, lmstudio-community, NVIDIA, ISTA-DASLab, Intel. Unknown uploaders are left out.

Disk now: /srv/noevia-models 209 GB free (df 2026-11-18). Floor 120 GB, so at most 89 GB of new files. The "worth testing" list at the end totals 70.2 GB, leaving about 139 GB free.

## Things that apply to every model

- **Qwen publishes no GGUF** for Qwen3.5-4B, 3.5-9B, 3.6-35B-A3B, 3.8-27B or Flash-Next (all `Qwen/<model>-GGUF` lookups are not-found).
- **Intel**: AutoRound files are safetensors (int4/int2/W4A16), not usable here. The only Intel GGUF in scope is `Intel/gemma-4-31B-it-gguf-q4-k-m-AutoRound` (Q4_K_M, 18.69 GB, no quality numbers).
- **NVIDIA**: NVFP4 safetensors for Qwen and Gemma (not usable). NVIDIA's own GGUFs exist only for Nemotron (Bolt-74B 24GB build and its LiLiCorr drafter).
- **lmstudio-community**: their cards say the LM Studio team made the files. For QAT and LiquidAI models they are the same bytes as the lab's file. Never a separate quant method, so no extra test.
- **bartowski**: imatrix quants with his own per-tensor layouts (the `_L` files keep embed/output at Q8_0). Since llama.cpp b9180 his Qwen files keep the MTP layers in the file. He publishes KLD tables for some models.
- **Unsloth**: UD (Dynamic 2.0, and "v3.1" for Qwen3.8 since 11-11 to 11-13), plus `-MTP-GGUF` repos (MTP layer inside the file) and `-qat-GGUF` repos for Gemma 4. KLD numbers are mostly published as chart images. The one hard table is the Gemma 4 QAT table (below).
- **SYCL**: our Flash-Next file already contains 38 `Q2_0` tensors and the Bolt 24GB file 80 `NVFP4` tensors. Both have run on our SYCL images, and the SYCL source in autoengine-live (51da5805) has Q2_0 and NVFP4 kernels. Load works. Speed of these types on SYCL has not been measured on its own. K-quants, Q4_0, Q4_1 and Q8_0 are the safest types. MLX, AWQ and GPTQ are left out.
- **128K fit**: not worked out per file here. The rule from CONTEXT-GOAL.md stands: each candidate gets its own ctx-131072 run.

## 1. LiquidAI LFM3-1.7B (pick: LiquidAI Q4_K_M 1.10)

| Source | Methods | Q4 / Q6 / Q8 (GB) | Evidence | MTP |
|---|---|---|---|---|
| [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) (on disk: Q4_K_M, Q5_K_M, Q6_K, Q8_0) | Q4_K_M, **QAD-Q4_0**, Q5_K_M, Q6_K, Q8_0, NVFP4, BF16 | Q4_K_M 1.10, QAD-Q4_0 1.05, NVFP4 1.28 / Q6_K 1.43 / Q8_0 1.85 | None for the quants. The QAD file is "the Quantization-Aware Distillation (QAD) checkpoint … trained to recover the accuracy lost to Q4_0 quantization", with no numbers. NVFP4 needs b12088+ ("Older builds load the file but produce incorrect output"). | none |
| [bartowski/LFM3-1.7B-GGUF](https://huggingface.co/bartowski/LFM3-1.7B-GGUF) | imatrix IQ2_M to Q8_0 | Q4_K_M 1.12, Q4_K_L 1.19, Q4_0 1.06 / Q6_K 1.52, Q6_K_L 1.58 / Q8_0 1.85 | none published | none |
| lmstudio-community/LFM3-1.7B-GGUF | Q4_K_M, Q6_K, Q8_0 | same bytes as LiquidAI | - | - |

No Unsloth, ggml-org, Intel or ISTA files exist for this model. Note: the `leap/` template JSON in LiquidAI's repo is an old LFM2-style template. The card says to use a GGUF with the current template or `--chat-template-file`.

## 2. Qwen3.5-4B (pick: Unsloth UD-Q6_K_XL 4.15, provisional)

| Source | Q4 / Q6 / Q8 (GB) | Evidence | MTP |
|---|---|---|---|
| [unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) (on disk: UD-Q4/Q5/Q6/Q8) | UD-Q4_K_XL 2.91, Q4_K_M 2.74 / UD-Q6_K_XL 4.15, Q6_K 3.53 / Q8_0 4.48, UD-Q8_K_XL 5.95 | No 4B numbers. [Qwen3.5 docs](https://unsloth.ai/docs/models/qwen3.5) have KLD charts for 35B/122B only. | no |
| [unsloth/Qwen3.5-4B-MTP-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF) (on disk: UD-Q4, UD-Q6) | UD-Q4_K_XL 2.99 / UD-Q6_K_XL 4.26 / Q8_0 4.61 | same | in file. Card: "`-np > 1` and `--mmproj` are not yet supported with MTP" |
| [bartowski/Qwen_Qwen3.5-4B-GGUF](https://huggingface.co/bartowski/Qwen_Qwen3.5-4B-GGUF) | Q4_K_M 3.01 / Q6_K 3.81, Q6_K_L 3.96 / Q8_0 4.62 | none for 4B | very likely in file (same series as 9B, which states it) |
| [ggml-org/Qwen3.5-4B-GGUF](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF) | Q4_K_M 3.03 / - / Q8_0 4.48 | plain conversion | separate mtp file, Q4_0 0.44 / Q8_0 0.81 |
| [ISTA-DASLab/Qwen3.5-4B-GGUF-GSQ](https://huggingface.co/ISTA-DASLab/Qwen3.5-4B-GGUF-GSQ) | GSQ Q2_K_XL 1.94 only | Beats UD-Q2_K_XL (AIME25 60.0 vs 26.67, MMLU-Pro 70.87 vs 66.78). Only relevant at 2 bit. | - |

## 3. Qwen3.5-9B (pick: Unsloth UD-Q4_K_XL 5.97)

| Source | Q4 / Q6 / Q8 (GB) | Evidence | MTP |
|---|---|---|---|
| [unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) (on disk: UD-Q4/Q6/Q8) | UD-Q4_K_XL 5.97, Q4_K_M 5.68, IQ4_XS 5.17 / UD-Q6_K_XL 8.76, Q6_K 7.46 / Q8_0 9.53, UD-Q8_K_XL 12.97 | none for 9B | no |
| [unsloth/Qwen3.5-9B-MTP-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF) (on disk: UD-Q6, UD-Q8) | **UD-Q4_K_XL 6.14** / UD-Q6_K_XL 8.99 / Q8_0 9.79 | same | in file |
| [bartowski/Qwen_Qwen3.5-9B-GGUF](https://huggingface.co/bartowski/Qwen_Qwen3.5-9B-GGUF) | Q4_K_M 6.17, IQ4_XS 5.50 / Q6_K 7.96, Q6_K_L 8.45 / Q8_0 9.80 | none | in file ("Adding MTP layers now that support has been added with release b9180") |
| lmstudio-community | 5.63 / 7.36 / 9.53 | - | no |

No published KLD from anyone for the 9B. Our UD-Q4 file is plain K-quants (Q4_K/Q5_K/Q6_K/Q8_0, read from the header).

## 4. Gemma 4 E4B it (pick: Unsloth QAT UD-Q4_K_XL 4.22, production file)

| Source | Q4 / Q6 / Q8 (GB) | Evidence | MTP |
|---|---|---|---|
| [google/gemma-4-E4B-it-qat-q4_0-gguf](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf) | QAT Q4_0 5.15 | Google: "similar quality to bfloat16". The [QAT blog](https://blog.google/innovation-and-ai/technology/developers-tools/quantization-aware-training-gemma-4/) gives no numbers. Unsloth measured it (table below): KLD 0.0378, top-1 90.9%. | separate (Google `-assistant` repos) |
| [unsloth/gemma-4-E4B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-E4B-it-qat-GGUF) (on disk) | QAT UD-Q4_K_XL 4.22, QAT UD-Q2_K_XL 3.22 | **KLD 0.00121, top-1 98.54%**, best measured E4B 4-bit | separate mtp file (0.06 GB "smart Q4_0"; Q8_0/BF16 in `MTP/`) |
| [unsloth/gemma-4-E4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF) (on disk: UD-Q4/5/6/8) | UD-Q4_K_XL 5.13, Q4_K_M 4.98 / UD-Q6_K_XL 7.46, Q6_K 7.07 / UD-Q8_K_XL 8.71, Q8_0 8.19 | no Gemma 4 non-QAT KLD published | separate |
| [bartowski/google_gemma-4-E4B-it-GGUF](https://huggingface.co/bartowski/google_gemma-4-E4B-it-GGUF) | Q4_K_M 5.41, Q4_K_L 6.25 / Q6_K 6.33, Q6_K_L 7.18 / Q8_0 8.03 | none | separate |
| [ggml-org/gemma-4-E4B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF) | Q4_0 4.59 / - / Q8_0 8.03 | plain | separate |

**Gemma 4 QAT quality table** ([unsloth QAT page](https://unsloth.ai/docs/models/gemma-4/qat)). KLD is against BF16. "Naive Q4_0" is a plain Q4_0 conversion of the QAT checkpoint, the same size as Google's own file. Unsloth's explanation: llama.cpp stores F16 scales where QAT trained BF16 scales. With their conversion, 99.96% of weights match the QAT weights exactly, against 24.77% for the naive one.

| Model | Unsloth QAT UD-Q4_K_XL (GB / KLD / top-1) | Naive or Google Q4_0 (GB / KLD / top-1) |
|---|---|---|
| E4B | 4.22 / 0.00121 / 98.54% | 5.15 / 0.03778 / 90.94% |
| 12B | 6.72 / 0.13288 / 88.76% | 6.98 / 0.50702 / 74.08% |
| 26B A4B | 14.25 / 0.09788 / 85.63% | 14.44 / 0.36094 / 70.20% |
| 31B | 17.29 / 0.01403 / 96.67% | 17.65 / 0.09349 / 87.91% |

MTP: the Google card says "when using … an assistant model alongside a QAT target model, the assistant model must also be a QAT checkpoint with the same precision." The Unsloth card warns that on CUDA the E4B draft aborts with flash attention on. That is a CUDA bug, but it is worth checking on SYCL in the mtptune step.

## 5. Gemma 4 12B it (in test: Unsloth UD-Q8/Q6/Q4 and Google QAT q4_0 on disk)

| Source | Q4 / Q6 / Q8 (GB) | Evidence | MTP |
|---|---|---|---|
| [google/gemma-4-12B-it-qat-q4_0-gguf](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf) (on disk, `ladder-gemma4-12b-qat-q4`) | QAT Q4_0 6.98 | **KLD 0.507, top-1 74.1%** (Unsloth table): the worst QAT conversion of the four sizes | separate ([gemma-4-12B-it-assistant](https://huggingface.co/google/gemma-4-12B-it-assistant): "up to 3x", "the exact same quality") |
| [unsloth/gemma-4-12B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF) | QAT UD-Q4_K_XL 6.72 | KLD 0.133, top-1 88.8% | separate 0.25 GB |
| [unsloth/gemma-4-12b-it-GGUF](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF) (on disk) | UD-Q4_K_XL 7.37, Q4_K_M 7.12 / UD-Q6_K_XL 10.69, Q6_K 9.79 / UD-Q8_K_XL 13.64, Q8_0 12.67 | none | separate 0.47 GB |
| [bartowski/gemma-4-12B-it-GGUF](https://huggingface.co/bartowski/gemma-4-12B-it-GGUF) | Q4_K_M 7.66, Q4_K_L 7.91 / Q6_K 10.24, Q6_K_L 10.48 / Q8_0 12.67 | none | separate Q4_0 0.32 / Q8_0 0.47 |
| [ggml-org/gemma-4-12B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-12B-it-GGUF) | Q4_0 7.22 / - / Q8_0 12.67 | plain | separate |

## 6. Gemma 4 26B A4B it (in test: Google QAT q4_0 14.44 on GPU1, Unsloth UD-Q4_K_XL 17.0 on disk)

| Source | Q4 / Q6 / Q8 (GB) | Evidence | MTP |
|---|---|---|---|
| [google/gemma-4-26B-A4B-it-qat-q4_0-gguf](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf), our `gemma-4-26B_q4_0-it.gguf` | QAT Q4_0 14.44 | **KLD 0.361, top-1 70.2%**. Unsloth: "Converting to Q4_0 from QAT naively gets only 70.2% top-1." | separate |
| [unsloth/gemma-4-26B-A4B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF) | QAT UD-Q4_K_XL 14.25 | KLD 0.098, top-1 85.6% | separate 0.25 GB, acceptance 0.73 (our `mtp-gemma-4-26B-A4B-it-Q4_0.gguf` is this file) |
| [unsloth/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) (on disk: UD-Q4) | UD-Q4_K_XL 17.01, UD-IQ4_XS 13.60, UD-IQ4_NL 13.61 / UD-Q6_K_XL 23.30 / Q8_0 26.86 | chart only | separate |
| [bartowski/google_gemma-4-26B-A4B-it-GGUF](https://huggingface.co/bartowski/google_gemma-4-26B-A4B-it-GGUF) | IQ4_XS 14.21, Q4_K_M 17.04 / Q6_K 22.86 / Q8_0 26.86 | none | separate |
| [ggml-org/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-26B-A4B-it-GGUF) | Q4_0 14.62 / - / Q8_0 26.86, plus DFlash drafter 0.47 | plain | separate |

Important: the "drop 26B A4B?" decision (jobs 0467-0469) is being made on the 4-bit file with the worst measured fidelity. The Unsloth QAT file is 0.2 GB smaller and has 3.7x lower KLD.

## 7. Qwen3.6-35B-A3B (pick: Unsloth UD-Q4_K_XL, MTP file 22.85)

| Source | Q4 / Q6 / Q8 (GB) | Evidence | MTP |
|---|---|---|---|
| [unsloth/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) (on disk: UD-Q4) | UD-Q4_K_XL 22.36, UD-IQ4_NL_XL 19.50, UD-IQ4_XS 17.73, MXFP4_MOE 21.71 / UD-Q6_K_XL 31.84 / Q8_0 36.90 | "top-performing in 21 of 22 sizes" ([docs](https://unsloth.ai/docs/models/qwen3.6)), KLD chart image only | no |
| [unsloth/Qwen3.6-35B-A3B-MTP-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF) (on disk: UD-Q4) | 22.85 / 32.61 / 37.80 | MTP speed-up "around 1.15 to 1.2x", keep drafts ≤2 (acceptance "from 83% to 50% with 4 draft tokens"). We measured +38-47% on XeMaya. | in file |
| [bartowski/Qwen_Qwen3.6-35B-A3B-GGUF](https://huggingface.co/bartowski/Qwen_Qwen3.6-35B-A3B-GGUF) | Q4_K_M 22.29, Q4_K_L 22.66, Q4_0 20.84, IQ4_XS 19.70 / Q6_K 30.95 / Q8_0 37.81 | none | in file, plus separate mtp files |
| [ggml-org/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF) and [-MTP-GGUF](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-MTP-GGUF) | Q4_K_M 20.54 / - / Q8_0 36.90 (MTP repo: Q8_0 37.80) | plain | separate mtp and dflash files / in file |

ISTA publishes only a vLLM 2-bit safetensors repo for this model, which is not usable here.

## 8. Qwen3.8-27B dense (pick open; on disk: Unsloth v3.1 UD-Q4_K_XL 17.66, UD-Q6_K_XL 25.30, Q8_0 29.05)

| Source | Q4 / Q6 / Q8 (GB) | Evidence | MTP |
|---|---|---|---|
| [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) (Dynamic v3.1, updated 2026-11-12; our files are dated 11-13 and 11-15, so they are current) | UD-Q4_K_XL 17.66, UD-IQ4_XS 14.35, Q4_0 16.06 / UD-Q6_K_XL 25.30 / Q8_0 29.05, UD-Q8_K_XL 31.46 | "5-10%" average accuracy gain claimed, charts only ([docs](https://unsloth.ai/docs/models/qwen3.8)) | separate `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` 1.37 (on disk) |
| [ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) | GSQ-RCO IQ2_XS 8.42, IQ2_S 9.26, IQ3_XXS 10.09, **IQ3_S 11.77**; each also as `-mtp` (+0.35, IQ3_S-mtp 12.12) | vs BF16 (AIME25 100 / GPQA-D 89.90 / LCB v6 85.71): **IQ3_S 100 / 89.39 / 85.71**; IQ3_XXS 100 / 88.89 / 84.57 | `-mtp` files |
| [bartowski/Qwen3.8-27B-GGUF](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF) | Q4_K_M 17.44, Q4_K_L 18.82, IQ4_XS 15.48 / Q6_K 23.86, Q6_K_L 24.96 / Q8_0 29.12 | **KLD vs BF16** (wiki, base PPL 6.744): Q8_0 0.0009 (top-1 98.7%), Q6_K_L 0.0024, Q6_K 0.0030 (97.4%), Q4_K_L 0.0106, Q4_K_M 0.0139 (95.0%), IQ4_XS 0.0188, Q4_0 0.0265 | in file (MTP stored at Q4_0 except in Q8_0) |
| [ggml-org/Qwen3.8-27B-GGUF](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF) | Q4_K_M 19.40 / - / Q8_0 28.60 | plain | separate mtp and dflash files |
| [bartowski/Qwen3.5-4B-Qwen3.8-27B-Draft-GGUF](https://huggingface.co/bartowski/Qwen3.5-4B-Qwen3.8-27B-Draft-GGUF) | draft model, from NVIDIA's draft: Q4_K_M 2.72, Q8_0 4.48 | none | - |

ISTA's NVFP4-prefiller variant needs Blackwell and a llama.cpp fork, so it is left out.

## 9. Gemma 4 31B it dense (reference only: Unsloth QAT UD-Q4_K_XL 17.29)

| Source | Q4 / Q6 / Q8 (GB) | Evidence |
|---|---|---|
| [google/gemma-4-31B-it-qat-q4_0-gguf](https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf) | QAT Q4_0 17.65 | KLD 0.093, top-1 87.9% |
| [unsloth/gemma-4-31B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-31B-it-qat-GGUF) (on disk) | QAT UD-Q4_K_XL 17.29 | **KLD 0.014, top-1 96.7%**; MTP separate (0.28 GB, acceptance 0.79, on disk) |
| [unsloth/gemma-4-31B-it-GGUF](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF) | UD-Q4_K_XL 18.82, IQ4_XS 16.37 / UD-Q6_K_XL 27.52, Q6_K 25.20 / UD-Q8_K_XL 35.02, Q8_0 32.64 | none |
| [bartowski/google_gemma-4-31B-it-GGUF](https://huggingface.co/bartowski/google_gemma-4-31B-it-GGUF) | IQ4_XS 17.16, Q4_K_M 19.60 / Q6_K 26.73 / Q8_0 32.64 | none |
| [ggml-org/gemma-4-31B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-31B-it-GGUF) | Q4_0 17.99 / - / Q8_0 32.64, DFlash drafter 1.65 | plain |
| [Intel/gemma-4-31B-it-gguf-q4-k-m-AutoRound](https://huggingface.co/Intel/gemma-4-31B-it-gguf-q4-k-m-AutoRound) | AutoRound exported as Q4_K_M, 18.69 | no numbers |

## 10. NVIDIA Nemotron 3.5 Bolt 74B A9B (undecided; on disk: NVIDIA 24GB build 22.02, Unsloth UD-Q4_K_XL 50.22)

| Source | Files (GB) | Evidence | MTP / draft |
|---|---|---|---|
| [nvidia/…-24GB-GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF) (on disk) | QAD build 22.02: "quantize all experts to IQ2-XXS … 2.0625 bits per element … using QAD", Mamba NVFP4, attention and embedding Q8_0 (header: 160 IQ2_XXS, 80 NVFP4, 114 Q8_0 tensors) | NVIDIA table, 24GB vs BF16 ([BF16 card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16)): GPQA 86.43 vs 88.83, SciCode 41.02 vs 44.49, HLE 25.30 vs 28.73, Terminal-Bench 2.1 50.98 vs 53.93, MCP-Atlas 52.20 vs 55.60, AA-LCR 64.06 vs 67.38. Typically 2.5 to 3.5 points lower. Tau3 equal, WebArena +0.6. | none |
| [nvidia/…-24GB-LiLiCorr-GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr-GGUF) | 1.00 GB DFlash draft model (NVFP4) | accepted length 4.30 at 7 drafts (coding 5.26), measured at temperature 1.0 | `--spec-type draft-dflash` |
| [unsloth/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-GGUF](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-GGUF) (on disk: UD-Q4) | UD-IQ2_XXS 22.02, UD-IQ3_XXS 31.56, UD-Q3_K_XL 39.03, UD-Q4_K_XL 50.22, UD-Q5_K_XL 58.91, UD-Q6_K_XL 72.39, Q8_0 78.85 | none (chart only) | none |
| lmstudio-community | NVIDIA's files renamed ("GGUF quantization: provided by NVIDIA") | - | - |

No bartowski, ggml-org, Intel or ISTA files for the 74B.

## 11. Flint Preview, RecursiveSI (pick: Unsloth UD-Q4_K_XL 25.05)

| Source | Q4 / Q6 / Q8 (GB) | Evidence | MTP |
|---|---|---|---|
| [RecursiveSI/flint](https://huggingface.co/RecursiveSI/flint) | BF16 only (39.8B total, about 2.5B active) | - | none in config |
| [RecursiveSI/flint-int4-gguf](https://huggingface.co/RecursiveSI/flint-int4-gguf) | **Q4_1 25.99**: "Q4_1 stores the MLX export's trained INT4 codes with FP16 scales and offsets" | no numbers for this file | - |
| [RecursiveSI/flint-nvfp4-gguf](https://huggingface.co/RecursiveSI/flint-nvfp4-gguf) | NVFP4 22.86 | blog: NVFP4 "within 0.7 points of the 16-bit model" | - |
| [unsloth/flint-GGUF](https://huggingface.co/unsloth/flint-GGUF) (on disk: UD-Q4, Q8_0) | UD-Q3_K_XL 18.49, UD-Q4_K_XL 25.05, UD-Q5_K_XL 29.92 / UD-Q6_K_XL 36.32 / Q8_0 42.30 | KLD chart (`assets/size_vs_kld.png`, values read off a log-scale chart): chat KLD UD-Q4 ≈0.019, UD-Q5 ≈0.011, UD-Q6 ≈0.008, Q8 ≈0.0075 | - |
| [bartowski/RecursiveSI_flint-GGUF](https://huggingface.co/bartowski/RecursiveSI_flint-GGUF) | Q4_K_M 25.35, Q4_K_L 27.29, Q4_0 22.83, IQ4_XS 22.45 / Q6_K 35.20, Q6_K_L 36.95 / Q8_0 42.35 | KLD: Q4_K_M with computed layout 0.1496 against 0.1919 with the standard layout (eval set not stated) | - |
| [ggml-org/Flint-GGUF](https://huggingface.co/ggml-org/Flint-GGUF) | Q4_K_M 23.39 (non-expert tensors Q8_0) / - / Q8_0 42.35 | "Text-only source: no mmproj, MTP or DFlash sidecars." | none |

## 12. Qwen3.8 Flash-Next (pick: ISTA-DASLab GSQ-RCO IQ3_XXS 75.84)

125B total, 6B active, 512 experts, plus a 51B n-gram ("engram"/PLE) table and a 4B MTP layer.

| Source | Files (GB, resident in brackets) | Evidence | MTP |
|---|---|---|---|
| [ISTA-DASLab/…-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) (on disk: IQ3_XXS) | Q2_0 66.42 [37.6], IQ2_XS 68.03 [39.2], **IQ3_XXS 75.84 [47.0]**, IQ3_S 83.62 [54.8]. The n-gram shard is a fixed 28.8 GB IQ4_NL table that "can stay on disk". | Task average over AIME25/GPQA-D/LCB v6: BF16 93.12, IQ3_S 93.26, **IQ3_XXS 92.57** (100 / 91.41 / 86.29), IQ2_XS 89.16, Q2_0 89.07. Q2_0 has "3.4x the prompt throughput" of IQ2_XS (prefill 367 vs 108, decode 94 vs 70 t/s) | none in these files (our XeMaya MTP run used our own Strata MTP files) |
| [ISTA-DASLab/…-GSQ-RCO-Coder-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF) | 256 of 512 experts kept, IQ1_M 58.41 [29.6] | SWE-bench Verified 79.20 vs 82.80 for BF16 | none |
| [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) (v3.1) | UD-IQ2_XS 75.83, UD-IQ3_XXS 83.63, UD-Q3_K_XL 89.46, UD-IQ4_XS 93.67, UD-Q4_K_XL 111.33, UD-Q6_K_XL 169.17, Q8_0 188.23; separate `engram/` tables (IQ4_NL 28.8, Q8_0 54.4) | KLD table: UD-IQ3_XXS 0.1651 (top-1 85.41), UD-Q4_K_XL 0.0469, Q8_0 0.0266. Claims to beat GSQ-RCO, with no shared benchmark. | separate `MTP/mtp-…-shared-Q8_0` (about 2.6 GB; on disk as Q4_K_M) |
| [bartowski/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/bartowski/Qwen3.8-Flash-Next-GGUF) | IQ3_XXS 88.02, Q2_K 80.93, IQ4_XS 97.68, Q4_K_M 119.6, Q8_0 188.26 | none | separate mtp files (b11564+) |
| [ggml-org/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/ggml-org/Qwen3.8-Flash-Next-GGUF) | Q2_K 83.13, IQ4_NL 102.05, Q8_0 162.62 | plain | separate files |

Our IQ3_XXS file header: 38 Q2_0, 58 IQ4_NL, 82 IQ3_S, 67 IQ4_XS, 20 IQ2_XS, 18 IQ2_XXS, 20 IQ2_S, 12 IQ3_XXS, 45 Q4_K, 71 Q6_K, 484 BF16 tensors. So Q2_0 already loads on our SYCL build. ISTA says lookup-table IQ formats cost decode time on this model, which probably also holds on SYCL. Licence: Qwen/Unsloth say qwen-community-1.0, ISTA's card says apache-2.0. The base model's licence governs.

## Worth testing (at most 2 per model; nothing downloaded)

Ordered by expected value. Every new file runs the standard set (smoke, p1, timing, ctx-131072) against the current pick, under the LADDER.md decision rule.

| # | Model | File (size) | Why it could beat the pick | Priority |
|---|---|---|---|---|
| 1 | Gemma 4 26B A4B | [unsloth/gemma-4-26B-A4B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF) QAT UD-Q4_K_XL (**14.25**) | Same QAT weights as our file, 0.2 GB smaller, KLD 0.098 vs 0.361 and top-1 85.6% vs 70.2%. The keep-or-drop decision should not rest on the worst 4-bit file. | high |
| 2 | Gemma 4 12B | [unsloth/gemma-4-12B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF) QAT UD-Q4_K_XL (**6.72**) | Google q4_0 measures KLD 0.507 and top-1 74%. Unsloth's is 0.133 and 88.8%, and smaller. Second option if the QAT path stays weak: our UD-Q6_K_XL 10.69 is already on disk. | high |
| 3 | Qwen3.8-27B | [ISTA IQ3_S-mtp](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) (**12.12**) | Equal to BF16 on ISTA's AIME25/LCB and -0.5 on GPQA-D. It is the only 27B file that fits one 16 GB card with KV room, and it has MTP in the file. Risk: IQ3 lookup-table decode speed on SYCL. | high |
| 4 | Flint | [RecursiveSI/flint-int4-gguf](https://huggingface.co/RecursiveSI/flint-int4-gguf) Q4_1 (**25.99**) | The authors' own trained INT4 codes, not a post-hoc quant. Q4_1 is a simple, well-supported type. No published numbers, so our P1 decides. | medium |
| 5 | LFM3-1.7B | [LiquidAI QAD-Q4_0](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) (**1.05**) | The lab's own quantization-aware-distilled Q4. Smaller than our Q4_K_M, and Q4_0 is the simplest SYCL kernel. Our Q4_K_M lost 14 points on IFEval. | medium |
| 6 | Qwen3.5-9B | [unsloth MTP UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.5-9B-MTP-GGUF) (**6.14**) | Same quant as the pick, with the MTP layer, for the mtp quality step. Only the Q6/Q8 MTP files are on disk. | medium |
| 7 | Qwen3.5-4B | [bartowski Q6_K_L](https://huggingface.co/bartowski/Qwen_Qwen3.5-4B-GGUF) (**3.96**) | Imatrix Q6 with Q8 embed/output, MTP very likely in the file, 0.2 GB smaller than UD-Q6. Only if the UD-Q6 128K test fails. | low |
| - | Gemma 4 E4B | none | The current pick is the best-measured E4B 4-bit (KLD 0.0012). | - |
| - | Qwen3.6-35B-A3B | none now | bartowski Q4_K_L 22.66 (MTP in file) is the only real alternative, with no KLD. It would take free space to 116 GB on top of rows 1-7, under the floor. | later |
| - | Gemma 4 31B | none | Reference only. Intel AutoRound Q4_K_M 18.69 has no numbers. | - |
| - | Bolt-74B | none | Both serious files are on disk: NVIDIA's 24GB build (the only one with published accuracy) and UD-Q4. | - |
| - | Flash-Next | none within the cap | ISTA IQ3_S (83.6, best published) and ggml Q2_K (83.1) are both over the 80 GB cap. ISTA Q2_0 (66.4, 3.4x prefill, -3.5 task average) is a speed option, but rows 1-7 plus it would leave about 72 GB free. It needs an N5-archive swap and the owner's yes to delete. | owner |

Total for rows 1-7: 14.25 + 6.72 + 12.12 + 25.99 + 1.05 + 6.14 + 3.96 = **70.2 GB**. 209 GB free now, about 139 GB after, which is above the 120 GB floor. Archive each file to the N5 after download (`./n5-archive.sh`).
