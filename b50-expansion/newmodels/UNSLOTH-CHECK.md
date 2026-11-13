# Unsloth check: models under /srv/noevia-models/candidates/hf-downloads

Checked 2026-11-13 ~01:30–01:45Z by b50-haiku-unsloth. Read-only: HF API and file trees, no downloads, no jobs, no deletions.

**Headline:** almost everything on disk is already the Unsloth build. Byte-exact size matches against `unsloth/*-GGUF` file trees show that. There is one real head-to-head: **Qwen3.8-27B UD-Q4_K_XL**. Our copy is the pre-V3.1 Unsloth build, and Unsloth has since published V3.1 at the same name. Nothing else on disk has a newer Unsloth build. LFM3 and Nemotron Dory have no Unsloth build.

Method: `size` in bytes from `https://huggingface.co/api/models/<repo>/tree/main?recursive=true`, compared with `stat` on the local file. Publisher and quant come from file names, `meta.tsv` and `logs/dl.log`. A byte-exact match means the same file. Where a file is missing from the repo tree, it is marked "none".

## Head-to-head candidates (first)

| model | current file (publisher, quant, GB) | unsloth build (repo, quant, GB) | evidence | recommendation |
|---|---|---|---|---|
| **Qwen3.8-27B (dense)** | Unsloth **UD-Q4_K_XL, pre-V3.1**, 17.56 GB (`qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf`, mtime 2026-11-11 01:52Z). Its size differs from the current repo file, so it is an older build. | `unsloth/Qwen3.8-27B-GGUF` **UD-Q4_K_XL, V3.1**, 17.66 GB. Commit acb953b, 2026-11-11 14:11Z. | Unsloth docs, 2026-11-11: V3.1 "improves average accuracy by 5–10% at comparable sizes", measured on Terminal Bench, DeepSWE and LiveCodeBench at 256K (self-reported). The V3.1 commits updated UD-IQ2_XXS, IQ2_S, IQ2_XS, IQ4_XS, Q2_K_XL, Q4_K_M, Q4_K_XL, Q5_K_M/S/XL, Q6_K, Q6_K_L and Q6_K_M. UD-Q6_K_XL, UD-Q3 and UD-Q8 were not changed. Our Q6_K_XL (25.30 GB) is byte-identical to the current repo file, so it is already the newest build. Our Q4 has P1 44.8 (incomplete) vs Q6 85.4 in REPORT.md, so that row is not a comparison. | **Head-to-head: V3.1 UD-Q4_K_XL vs our pre-V3.1 Q4_K_XL vs our Q6_K_XL reference (P1 85.4), with MTP on.** Needs a 17.66 GB download, which needs per-run owner approval. Keep the old Q4 until the test decides. |
| LFM2.5-24B-A2B (li24, owner's Unsloth preference) | Dropped and deleted per NOTES.md. The file was **Unsloth UD-Q6_K_XL**, 21.86 GB, per `dl.log` (the meta "LiquidAI" label is the lab, not the file). | `unsloth/LFM2.5-24B-A2B-GGUF` **UD-Q6_K_XL**, 21.86 GB. Repo last changed 2026-10-20 ("Upload better quants"). | Same name and size, so the same file. | Already Unsloth, so the preference is met. Nothing to compare. Head-to-head only if the owner re-adds li24 to the lineup, and then it is a re-download. |

## Already Unsloth (byte-exact match to the repo file)

| model | current file (publisher, quant, GB) | unsloth build (repo, quant, GB) | evidence | recommendation |
|---|---|---|---|---|
| Qwen3.8-27B | Unsloth UD-Q6_K_XL, 25.30 GB | `unsloth/Qwen3.8-27B-GGUF` UD-Q6_K_XL, 25.30 GB | exact; not changed by V3.1 | already unsloth, keep |
| Qwen3.8-27B MTP | Unsloth `MTP/mtp-Qwen3.8-27B-Q4_0.gguf`, 1.37 GB | same repo, same path | exact | already unsloth, keep |
| Qwen3.8-Flash-Next (Q4, 4 shards) | Unsloth UD-Q4_K_XL, ≈111.3 GB | `unsloth/Qwen3.8-Flash-Next-GGUF` UD-Q4_K_XL, 4 shards | exact on every shard | already unsloth, keep |
| Qwen3.8-Flash-Next MTP | Unsloth `mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf`, 2.79 GB | same repo | exact | already unsloth, keep |
| DeepSeek-V4-Flash (**0731** build) | Unsloth UD-IQ3_XXS, 4 shards, ≈104.2 GB | `unsloth/DeepSeek-V4-Flash-0731-GGUF` UD-IQ3_XXS, 4 shards, same sizes | exact on every shard. The non-0731 repo `DeepSeek-V4-Flash-GGUF` has different shard sizes, so ours is the 0731 build. | already unsloth, keep. The lineup's "download once disk is freed" is already satisfied by this file. |
| flint | Unsloth UD-Q4_K_XL, 25.05 GB (base RecursiveSI/flint) | `unsloth/flint-GGUF` UD-Q4_K_XL, 25.05 GB | exact | already unsloth, keep |
| GLM-4.7-Flash | Unsloth UD-Q4_K_XL, 17.52 GB | `unsloth/GLM-4.7-Flash-GGUF` UD-Q4_K_XL, 17.52 GB | exact | already unsloth, keep |
| Nemotron-Bolt 74B-A9B | Unsloth UD-Q4_K_XL, 3 shards, ≈50.2 GB | `unsloth/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-GGUF` UD-Q4_K_XL | exact on every shard | already unsloth, keep |
| Nemotron-Bolt E4B | Unsloth UD-Q8_K_XL, 8.19 GB | `unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF` UD-Q8_K_XL, 8.19 GB | exact | already unsloth, keep |
| Gemma-4-26B-A4B | Unsloth UD-Q4_K_XL, 17.01 GB; MTP 0.46 GB | `unsloth/gemma-4-26B-A4B-it-GGUF` UD-Q4_K_XL, 17.01 GB; `mtp-gemma-4-26B-A4B-it.gguf` 0.46 GB | exact (both) | already unsloth, keep |
| Gemma-4-31B QAT (baseline only) | Unsloth `gemma-4-31B-it-qat-UD-Q4_K_XL`, 17.29 GB; MTP 0.28 GB | `unsloth/gemma-4-31B-it-qat-GGUF` UD-Q4_K_XL; `mtp-gemma-4-31B-it.gguf` (0.28 GB, from the QAT repo) | exact (both). No plain QAT Q4_0 GGUF is on disk. | already unsloth. Baseline only, as the brief says. |
| Gemma-4-E4B | Unsloth UD-Q8_K_XL, 8.71 GB; MTP 0.10 GB | `unsloth/gemma-4-E4B-it-GGUF` UD-Q8_K_XL; `mtp-gemma-4-E4B-it.gguf` | exact (both) | already unsloth, keep |
| Gemma-4-E2B | Unsloth UD-Q8_K_XL, 5.28 GB; MTP 0.10 GB | `unsloth/gemma-4-E2B-it-GGUF` UD-Q8_K_XL; `mtp-gemma-4-E2B-it.gguf` | exact (both) | already unsloth, keep |

## No Unsloth build (keep)

| model | current file (publisher, quant, GB) | unsloth build | evidence | recommendation |
|---|---|---|---|---|
| LFM3-1.7B | LiquidAI Q8_0, 1.85 GB (`lfm3-1.7b/`) | none. `unsloth/LFM3*` search returns nothing. | Search "LFM3" on author=unsloth: none. The Liquid repo `LiquidAI/LFM3-1.7B-GGUF` exists, which matches our file's maker. | none available, keep |
| LFM3-Omni-2B | LiquidAI Q8_0, 1.85 GB (`lfm3-omni-2b/`) | none | Same search: none. | none available, keep |
| Nemotron-Dory 4B | NVIDIA Q5_K_M, 3.67 GB (`nemotron-dory-4b/`) | none. Search for "Dory" on author=unsloth returns nothing. | Maker repo `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF`. | none available, keep |

## Outside the brief's path (not checked per file)

The lead's note of 01:30Z says these are already deleted or dropped: nanbeige, granite, axion, mellum, phi4, glm53 and the heretic model. They are marked dropped with no re-download, and not checked.

Other lineup models are not under `hf-downloads/`, so I only checked name presence on Unsloth:

- **Unsloth GGUF repo exists** (file-level check not done): NVIDIA-Nemotron-3.5-Lightning-30B-A3B, Muse-Glimmer-30B, NVIDIA-Nemotron-3.5-Super-VL-120B-A12B, North-Mini-Code-1.0, Olmo-3.1-32B-Instruct, Qwen-AgentWorld-35B-A3B, Qwen3-Coder-Next, LFM2.5-8B-A1B, Mistral-Small-4-119B-2603, DeepSeek-V4.1-Flash-1017.
- **No Unsloth repo found:** none for Nemotron Dory, LFM3, Nanbeige4.3, granite-4.2, Axion, Mellum2.1 or Phi-4-reasoning-vision.

## Evidence on whether the Unsloth build is better

- **Unsloth docs** (`unsloth.ai/docs/models/qwen3.8`, fetched 2026-11-13): "Dynamic V3.1 improves average accuracy by 5–10% at comparable sizes," on agentic benchmarks at 256K. This is the vendor's own number. It compares against other quants, and does not directly isolate V3 against V3.1 for the same quant.
- **HF discussion #143** (`unsloth/Qwen3.8-27B-GGUF`, 2026-11-11): the maintainer announces V3.1, and says it is "best in class" on agentic benchmarks. A commenter asks whether IQ4_XS improved and the answer is "mostly the same, slight improvement". There is no independent V3 vs V3.1 A/B in the thread.
- **HF discussion #140** (community, RTX 4090, 240 auto-graded coding tasks, 2026-11-07): Q4_K_XL (135K ctx) beat IQ4_XS (229K ctx). The contexts differ, so this is not a clean quant comparison, and it is not V3 vs V3.1.
- **HF discussion #135** (open, 2026-10-06): title says uniform GGUF quants silently break Qwen3.8-27B's deep thinking, reproduced on llama.cpp and vLLM. I read only the title, not the thread. It supports the view that the quant scheme matters for thinking mode.
- **Reddit** is blocked. Not checked.

**Read:** the vendor claim is +5–10% for V3.1, but no independent V3 vs V3.1 test exists yet. Our own Q4 P1 score is incomplete, so the head-to-head is the only clean answer.

## Disk budget

- `/srv/noevia-models`: 228 GB free at 2026-11-13 01:28Z (of 916 GB).
- Head-to-head download (Qwen3.8-27B UD-Q4_K_XL V3.1): 17.66 GB, leaving about 210 GB. The 20 GB floor in NOTES.md is not threatened.
- Deleting the old pre-V3.1 Q4 (17.56 GB) would free that space back. Do not delete it until the head-to-head decides, and only with approval.

## Notes for the lead

- The lineup entry "test the unsloth UD-Q4_K_XL vs our Q6" should say which Q4. Ours is pre-V3.1, so compare against the V3.1 file.
- DeepSeek-V4-Flash UD-IQ3_XXS (0731) is already on disk and byte-exact, so no download is needed.
- li24 is already Unsloth's UD-Q6_K_XL, the same as the file deleted on 2026-11-11.
