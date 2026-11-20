# XeMaya and XeStrata notes (2026-11-17)

Sources: https://github.com/Jumbomuffin777/XeMaya and https://github.com/MistVVK/XeStrata, plus the owner's pasted announcement post. Read: both READMEs, XeMaya release page, INSTALL, DOCUMENTATION, STATUS, one benchmark README; XeStrata docs/XE.md. Not read: XeMaya docs/DETAILS.md and PLAN.md, XeStrata MULTIGPU/BENCH/BUILD docs, any source code.
Our own earlier evaluation of XeStrata: ms02:~/noevia-work/autoengine-live/research/xestrata.md (204 lines, read-only study, nothing built or run).

## The family
- Strata (Niko1221, MIT): an engine for huge MoE models that keeps hot experts on the GPU, all experts in RAM, and big tables on SSD. Written for NVIDIA.
- Project Maya (MIT): the models and quants (Maya-S, GSQ-RCO files) and the same tiering idea for DeepSeek and GLM.
- XeStrata (MistVVK, LGPL-3): a rewrite of Strata for Intel Arc (SYCL, Level Zero, XMX). Has an OpenAI-style server.
- XeMaya (Jumbomuffin777, LGPL-3): a fork of XeStrata adding DeepSeek-V4.1-Flash, its Coder variant and GLM-5.3-Flash. First alpha November 2026.
None of them is llama.cpp. llama.cpp is only their correctness reference.

## What we already have
- Our engine tree holds upstream Strata (MIT) with our own port for the two B50 cards. xestrata.md records it reaching 27 to 40 tokens/s decode at 8K on Flash-Next on the B50s, and 68 to 86 tokens/s with MTP on Qwen3.6-35B.
- The llama.cpp numbers for Flash-Next in the scorecard (15 tokens/s at 3.7K, 8.5 at 194K) are from the other engine path. The scorecard does not yet have a Strata row.
- xestrata.md recommended XeStrata as the base for one Arc-first engine, with a test gate first (build it, run three models on the two B50s, stop if Qwen3.6-35B is under about 46 tokens/s without MTP or answers are wrong). Estimated 3 to 5 days for the gate. No record that the gate was run.

## Their numbers (their hardware: Arc Pro B70 32 GB + B65 32 GB, sometimes + B60 24 GB)
| Model | Engine | Prompt processing tok/s | Decode tok/s |
|---|---|---|---|
| Qwen3.8 Flash-Next, GSQ-RCO IQ3_S 84 GB | upstream Strata 0.2.12 | 2,211 | 78 code / 59 prose (with MTP) |
| same | XeMaya | 1,842 to 1,940 | 77 to 79 code / 57 to 60 prose (with MTP) |
| GLM-5.3-Flash, Maya-S v2 IQ2_XXS 96.5 GB | XeMaya, 3 cards | 152 to 161 | 17.4, about 20 with MTP |
| DeepSeek-V4.1-Flash Coder, IQ2_XXS 72 GB + 110 GB table on SSD | XeMaya, 3 cards | 207 to 225 | 19.5 to 21.7 |
| DeepSeek-V4.1-Flash, IQ2_XXS 138 GB + table | XeMaya, 2 cards | 11.4 | 14.6 |
Caveats they state: development builds, prompts and files not always the same, the release build was not run on Qwen, Qwen and DeepSeek speed runs are not correctness-checked. Prompts were 26.8K tokens.
They have 64 to 88 GB of GPU memory. We have 32 GB. Their Flash-Next run found every needed expert on the GPU ("100% hits"); ours cannot, so our speed will be lower. Nobody has published a run on B50 cards or on two 16 GB cards.

## Ideas worth taking (algorithms; their files are LGPL, so copying code means publishing our changes to those files)
1. Adaptive expert cache: count which experts each prompt uses, with decay, and refill the GPU tier with the most used. Our port list ranks the same idea ("expert hotness histogram") second for Flash-Next.
2. Two cards faster than three: a card on a slow link cost more than its extra memory gained. Our GPU1 is on a slower link (Gen4 x4) than GPU0, so the split should be weighted by link speed. XeStrata's auto-split already measures this.
3. XMX prompt-processing path: their prompt processing uses the card's matrix units on FP16; the quantised expert path ran at 0.34 times that speed and the fused MoE path at 0.25. Useful as a "do not go there" note.
4. Chunked prompt processing in 8K pieces, and an 8-bit KV cache in their production profile.
5. Token-level checks against a llama.cpp reference (forced greedy tokens) as the correctness gate for a new engine path.
6. DeepSeek: the 110 GB "Engram" table is read from SSD, not loaded. The Coder backbone is 72 GB. Our machine has 32 GB GPU memory + 61 GB RAM = 93 GB, so the Coder variant might fit where the owner assumed DeepSeek cannot run. Unverified; decode would be far below their 20 tokens/s.

## Limits
LGPL-3 (fine to run as a separate engine behind our server; changes to its files must be published). XeStrata needs a specific Intel compiler built from source. XeMaya is an alpha by one person. Neither has been run on our cards.

## Verdict
This is the most relevant source so far for Flash-Next and for DeepSeek. Next step is the gate our own evaluation already defined, with XeMaya's newer tree considered alongside XeStrata. It needs both cards, so it needs the owner's yes for GPU0, and a build that cannot happen on MS02.
