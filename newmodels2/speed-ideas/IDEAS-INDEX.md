# B50 inference speed: every idea the owner gave, with status (2026-11-21)
GOAL (owner): speed up inference using EVERYTHING the owner has given. Rules: real engine code with a measured gain; every test prompt >= 48K tokens (49152); scope Qwen3.8-27B, Qwen3.8 Flash-Next IQ3_XXS, Flint; one uncached 49152-token request for screening; builds on N5; push branches often.

## Source 1: inferzero (Intel Arc engine, Apache 2.0, ideas only; full note at speed-ideas/IDEAS-inferzero.md)
1. Expert-parallel split of an MoE across two cards: TRIED round 1 on Flash-Next (ranked split): slower, tokens changed -> dropped. (Their 35B-A3B gain was a different setup; revisit only with dynamic residency.)
2. GEMV weight layout regroup + output head allocated first: head-first no repeatable gain; our GEMV defaults already 249 vs 148 GB/s Q4_K, 285 vs 70 Q8_0 -> dropped.
3. Layer-major prefill with decode-once (dequantize each matrix once per prompt, int8 requant of Q4_K/Q5_K): OPEN, not tried (prefill 285-326 tok/s on the 27B is the weak spot at 48K+).
4. Recorded command lists / batched submission (kernel launch overhead): measured ~2,093 launches and 5.5 ms launch-call time per token on the 27B; device exchange/waits dominate; event-ordered relay gave +2% (22.1 -> 22.8 tok/s). OPEN: more overlap.
5. Batched multi-slot decoding: TRIED round 2: 2 and 4 slots fit 128K but little cold-throughput gain and tokens changed -> keep one slot.
6. MTP/speculative verification exactness (bit-identical verify rows): IN PROGRESS (round-4 Sol agent, branch speed-ideas-4).
7. CPU computes RAM-resident weights/KV so only activations cross PCIe: IN PROGRESS for KV (kvhost-split agent).
8. XMX prompt GEMM with integer-sum self-check vs DP4a: OPEN, high effort.
Test habits to keep: logit/token hashes before and after every change, KL vs f32 reference, startup kernel self-check, speculative output equals plain greedy, alternated A/B runs.

## Source 2: Basalt (NVIDIA engine, MIT; ideas only; UI reference parked until after the Rust port; source at engine-view/reference/basalt-src, SPEC-ADOPT.md)
1. Expert cache in VRAM with resident-experts and prefetch (hit-rate and PCIe-share log fields): OPEN for Flash-Next (hot-expert table speed-ideas/flashnext-0300-hot.tsv; earlier XeMaya engine reached 27.3 tok/s at 14K with residency vs our 18.0). HIGH expected gain.
2. int8 KV cache: DONE (q8_0 KV; 4-bit rejected by owner).
3. MTP / DSpark / DFlash drafting: MTP done; DFlash files exist (candidates/hf-downloads/qwen3.8-27b-dflash2): OPEN, untested in our engine.
4. Prefix/checkpoint reuse (cache prompts across requests): OPEN; matters for Noevia agents reusing 48K+ prefixes (prefill is 285-326 tok/s, so reuse saves minutes).
5. Parallel slots: see inferzero 5.
6. Idle-sleep: OPEN (power/latency, low priority).

## Source 3: owner design rules
- Tiered spill: dense on cards + hot/cold KV; MoE experts GPU -> RAM (memory tiered_spill_policy).
- KV offload to CPU RAM rather than quantizing KV below 8 bit (kvhost-split agent, 262144 context).
- Dense models fully on the cards with tensor split; MTP on every timing run.

## Measured baselines at a 49152-token prompt (decode tok/s unless noted)
27B Q4 tensor split + MTP depth 2 + q8_0 KV: ~21.3 -> 22.83 (event-ordered relay), plain 10.8; prefill 285-326 tok/s. Flash-Next IQ3_XXS 2-card + external MTP head: 20.57/18.01 at 4K/14K (48K not yet measured). Flint 2-card: 45.7/43.9/40.6 at 1K/4K/14K, fails 128K.

## Working order for the goal owner (Neon agent), by expected gain / cost
A. (assigned first) shared long q8 KV reads across verify rows. B. Basalt expert residency + prefetch for Flash-Next. C. prefix/checkpoint reuse for repeated 48K+ prompts. D. layer-major decode-once prefill for the 27B. E. DFlash drafting test. F. more cross-GPU overlap (coordinate with the speed-ideas-4 Sol agent, it owns exactness and overlap).

## LINKS (all of them)
### Directly given for this goal
- inferzero repo https://github.com/rizagp/inferzero ; latest release https://github.com/rizagp/inferzero/releases/latest ; all results https://rizagp.github.io/inferzero/results.html ; how to help https://github.com/rizagp/inferzero/blob/main/CONTRIBUTING.md ; docs read: docs/architecture.md, docs/lessons-intel-arc-igpu.md, docs/before-after.md, docs/xe2-tuning.md, docs/multi-gpu.md (https://github.com/rizagp/inferzero/tree/main/docs); B50 tester issue #59 (https://github.com/rizagp/inferzero/issues/59)
- Basalt repo https://github.com/jesdga95/basalt ; Basalt site https://basalt.jgulfo.com/
### Inference-relevant links from the owner's master list (IDEA-SOURCES.md, 210 links total, full copy at speed-ideas/idea-sources/IDEA-SOURCES.md with notes/)
- XeMaya https://github.com/Jumbomuffin777/XeMaya ; XeStrata https://github.com/MistVVK/XeStrata ; Strata https://github.com/Niko1221/Strata ; strata performance setup https://github.com/bramvanoploo/strata-performance-setup ; OpenArc https://github.com/SearchSavior/OpenArc ; SenseNova-Loop https://github.com/OpenSenseNova/SenseNova-Loop
- MoE / sparsity / spill: MoE-Infinity https://github.com/EfficientMoE/MoE-Infinity ; PowerInfer https://github.com/Tiiny-AI/PowerInfer ; flash-moe https://github.com/danveloper/flash-moe ; momoe https://github.com/aflin/momoe ; TEAL https://github.com/FasterDecoding/TEAL ; CATS https://github.com/ScalingIntelligence/CATS ; R-Sparse https://github.com/VITA-Group/R-Sparse ; ShadowKV https://github.com/bytedance/ShadowKV ; MagicPIG https://github.com/Infini-AI-Lab/MagicPIG ; Sequoia https://github.com/Infini-AI-Lab/Sequoia ; adaptive KV streaming for llama.cpp https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming ; papers https://arxiv.org/pdf/2303.06865.pdf and https://arxiv.org/pdf/2406.06608
- Other engines: koboldcpp https://github.com/LostRuins/koboldcpp ; llamafile https://github.com/Mozilla-Ocho/llamafile ; DeepSeek deepinfer https://github.com/deepseek-ai/deepinfer ; GPU-direct / NCCL https://github.com/NVIDIA/nccl , https://developer.nvidia.com/gpudirect , https://docs.nvidia.com/cuda/gpudirect-rdma/index.html
### Everything else
See the full list below (all 210 unique links from IDEA-SOURCES.md), and read IDEA-SOURCES.md plus notes/ (XEMAYA-XESTRATA-NOTES.md, MTPLX-NOTES.md, OMLX-NOTES.md, OPENARC-NOTES.md, HALOGEN-NOTES.md, FLINT-SPEED-COUNCIL-CHECK.md) for what the owner said about each.
- https://aethercss.lovable.app
- https://agentclientprotocol.com/overview/introduction
- https://agentskills.io/
- https://arxiv.org/pdf/2303.06865.pdf
- https://arxiv.org/pdf/2406.06608
- https://build.nvidia.com/
- https://code.claude.com/docs/en/skills
- https://codepen.io/editor/jaredcwhite/pen/019f9caf-09be-707b-89f7-b1964b77a003
- https://developer.apple.com/design/human-interface-guidelines
- https://developer.nvidia.com/gpudirect
- https://developers.redhat.com/articles/2026/01/08/building-effective-ai-agents-mcp
- https://devops.stackexchange.com/questions/5940/should-developer-wait-for-ci-pipeline-to-complete-or-start-next-task-after-pushi
- https://docs.moodiary.net/guide/
- https://docs.nvidia.com/cuda/gpudirect-rdma/index.html
- https://docs.tavily.com/
- https://docs.tavily.com/documentation/agent-skills
- https://drive.google.com/file/d/1Zug4adZkacYwT-tu9Cqt7HmSYKJZNWst/view?usp=drivesdk
- https://freefrontend.com/css-liquid-glass/
- https://github.com/0xPlaygrounds/rig
- https://github.com/64bit/async-openai
- https://github.com/Appllama/appllama-skills
- https://github.com/Avinash64/local-llm-wikipedia
- https://github.com/CodebuffAI/freebuff
- https://github.com/CopilotKit
- https://github.com/CopilotKit/OpenDots
- https://github.com/CopilotKit/OpenDuet
- https://github.com/EfficientMoE/MoE-Infinity
- https://github.com/EvanZhouDev/openai-oauth
- https://github.com/FasterDecoding/TEAL
- https://github.com/HexRaysSA/ida-mcp
- https://github.com/Infini-AI-Lab/MagicPIG
- https://github.com/Infini-AI-Lab/Sequoia
- https://github.com/Jumbomuffin777/XeMaya
- https://github.com/LostRuins/koboldcpp
- https://github.com/MistVVK/XeStrata
- https://github.com/Mozilla-Ocho/llamafile
- https://github.com/NVIDIA/nccl
- https://github.com/Niko1221/Strata
- https://github.com/OpenSenseNova/SenseNova-Loop
- https://github.com/Orchestra-Research/AI-Research-SKILLs
- https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming
- https://github.com/Rello/nextcloud-dynamic-mcp-server
- https://github.com/SamboyCoding/Cpp2IL
- https://github.com/ScalingIntelligence/CATS
- https://github.com/SearchSavior/OpenArc
- https://github.com/TheoLeeCJ/SemIf
- https://github.com/Tiiny-AI/PowerInfer
- https://github.com/VITA-Group/R-Sparse
- https://github.com/aaif-goose/goose
- https://github.com/addyosmani/agent-skills
- https://github.com/aflin/momoe
- https://github.com/ag-ui-protocol/ag-ui
- https://github.com/agent0ai/dox
- https://github.com/agentclientprotocol/codex-acp
- https://github.com/aka-kika/akakika-skills
- https://github.com/alceal/reddit-cli
- https://github.com/anthropics/claude-code
- https://github.com/anthropics/skills
- https://github.com/apache/burr
- https://github.com/apache/opendal
- https://github.com/asg017/sqlite-vec
- https://github.com/ayghri/i-have-adhd
- https://github.com/benbrandt/text-splitter
- https://github.com/bespokelabsai/nimble
- https://github.com/bethington/ghidra-mcp
- https://github.com/boinkor-net/governor
- https://github.com/bramvanoploo/strata-performance-setup
- https://github.com/browser-use/browser-use
- https://github.com/bytedance/ShadowKV
- https://github.com/cbcoutinho/nextcloud-mcp-server
- https://github.com/crit-labs/crit
- https://github.com/danveloper/flash-moe
- https://github.com/deepseek-ai/deepinfer
- https://github.com/deepseek-ai/deepseek-harness
- https://github.com/dinglebear-ai/unraid
- https://github.com/dkyazzentwatwa/chatgpt-skills
- https://github.com/docling-project/docling
- https://github.com/earendil-works/pi
- https://github.com/emilkowalski/skills
- https://github.com/ezyang/codemcp
- https://github.com/fstandhartinger/jevbench
- https://github.com/getfounded/mcp-tool-kit
- https://github.com/ggml-org/llama.cpp
- https://github.com/ggml-org/llama.cpp/pull/29357
- https://github.com/huggingface/skills
- https://github.com/icsharpcode/ilspy
- https://github.com/jaredpalmer/kev
- https://github.com/johnfink8/sfnx
- https://github.com/jundot/omlx
- https://github.com/justinwetch/HIGAgentSkills
- https://github.com/kanidm/webauthn-rs
- https://github.com/lemonade-sdk/lemonade
- https://github.com/leonickson1/Swiftlet
- https://github.com/lfnovo/open-notebook
- https://github.com/logseq/logseq
- https://github.com/mattsse/chromiumoxide
- https://github.com/meirm/reverse-engineering-skill
- https://github.com/microsoft/playwright-mcp
- https://github.com/midudev/canirun.ai
- https://github.com/mit-han-lab/Quest
- https://github.com/mitsuhiko/minijinja
- https://github.com/mmastrac/djev-spark
- https://github.com/modelcontextprotocol/rust-sdk
- https://github.com/modelcontextprotocol/servers
- https://github.com/morluto/rea
- https://github.com/mostlygeek/llama-swap
- https://github.com/msitarzewski/agency-agents
- https://github.com/mufasadb/ai-lego-bricks
- https://github.com/nextcloud/all-in-one
- https://github.com/nextlevelbuilder/ui-ux-pro-max-skill
- https://github.com/nickclyde/duckduckgo-mcp-server
- https://github.com/nikdelvin/liquid-glass
- https://github.com/niklak/dom_smoothie
- https://github.com/odysseus-dev
- https://github.com/ollama/ollama
- https://github.com/omnigent-ai/omnigent
- https://github.com/oneapi-src/SYCLomatic
- https://github.com/openai/codex
- https://github.com/opencloud-eu/opencloud
- https://github.com/osaurus-ai/osaurus
- https://github.com/pbakaus/impeccable
- https://github.com/peonist-ai/halogen-flash-server
- https://github.com/pingdotgg
- https://github.com/pingdotgg/t3code
- https://github.com/pingdotgg/ts-rust
- https://github.com/plgonzalezrx8/openai-oauth
- https://github.com/ramosbugs/oauth2-rs
- https://github.com/ramosbugs/openidconnect-rs
- https://github.com/receptron/laya
- https://github.com/rehan-remade/universal-modder
- https://github.com/runmyai/tokenwing
- https://github.com/rusqlite/rusqlite
- https://github.com/scratchhax/model-loader
- https://github.com/sgl-project/sglang
- https://github.com/siddsachar/row-bot
- https://github.com/svkozak/pi-acp
- https://github.com/t3dotgg/tstack
- https://github.com/tower-rs/tower
- https://github.com/trycua/cua
- https://github.com/unslothai/llama.cpp
- https://github.com/unslothai/notebooks
- https://github.com/unslothai/unsloth
- https://github.com/uxlfoundation/oneCCL
- https://github.com/vllm-project/vllm
- https://github.com/wici-ai/inferssd
- https://github.com/youssofal/MTPLX
- https://github.com/zed-industries/claude-agent-acp
- https://github.com/zoxilsi/studio
- https://help.openai.com/en/articles/20001410-sign-in-with-chatgpt
- https://huggingface.co/AtomicChat/Ripple-65B-Preview-GGUF
- https://huggingface.co/ISTA-DASLab
- https://huggingface.co/LiquidAI/LFM3-Omni-2B
- https://huggingface.co/Qwen/Qwen3-Coder-Next
- https://huggingface.co/convaiinnovations/laya
- https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF
- https://huggingface.co/jinaai/jina-reranker-v3.5
- https://huggingface.co/lapadatbogdan/GLM-5.3-Flash-Coder-RCO-152E-GGUF
- https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF
- https://huggingface.co/openbmb/MiniCPM5-2B-GGUF
- https://huggingface.co/sensenova/SenseNova-Loop-9B-AWQ
- https://huggingface.co/sensenova/SenseNova-Loop-9B-GGUF
- https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-GGUF
- https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF
- https://huggingface.co/unsloth/Qwen3.8-27B
- https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF
- https://huggingface.co/unsloth/flint-GGUF
- https://huggingface.co/xtools-at/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic
- https://icon-sets.iconify.design/
- https://kiwix.org
- https://lemonade-server.ai/docs/
- https://llm-tracker.info/howto/AMD-GPUs
- https://lmsys.org/blog/2025-10-22-KTransformers
- https://lucide.dev
- https://m3.material.io
- https://mcpservers.org/agent-skills/emilkowalski/apple-design
- https://modelcontextprotocol.io
- https://mtplx.com/how-it-works/
- https://ocrmypdf.readthedocs.io/en/stable/cookbook.html
- https://opencode.ai
- https://proceedings.mlsys.org/paper_files/paper/2025/hash/66a026c0d17040889b50f0dfa650e5e0-Abstract-Conference.html
- https://research.nvidia.com/labs/nemotron/Nemotron-3.5-Bolt-24GB/
- https://runmyai.org/
- https://search.brave.com/search?q=ai+llm+tool+call+that+lists+all+tools&source=web
- https://search.brave.com/search?q=can+reverse+engineering+agent+reverse+engineer+a+website+for+animations%2C+and+how+it+makes+the+ui%3F&source=web
- https://search.brave.com/search?q=chatgpt+skills+library&source=web
- https://search.brave.com/search?q=conductor+ai+harness&source=desktop
- https://search.brave.com/search?q=how+to+set+up+a+proper+smb+server+on+unraid&source=desktop
- https://search.brave.com/search?q=skill+md+library&source=web
- https://search.brave.com/search?q=tool+interpreter+model+for+models+that+hallucinate+tool+calls&source=desktop
- https://stackoverflow.com/questions/38619762/how-to-prevent-ios-keyboard-from-pushing-the-view-off-screen-with-css-or-js
- https://studio.zoxilsi.cc/
- https://tech-insider.org/vllm-vs-ollama-2026/
- https://typesafe.ai/blog/introducing-system-one-models-and-jev
- https://unsloth.ai/blog/dynamic-v2
- https://unsloth.ai/docs/basics/dynamic-3.0-ggufs
- https://unsloth.ai/docs/models/qwen3.5/gguf-benchmarks
- https://unsloth.ai/docs/models/qwen3.8
- https://wici.ai/
- https://wici.ai/article/running-800b-models-with-inferssd
- https://wici.ai/wici-infer
- https://www.browseros.com/
- https://www.copilotkit.ai/blog/introducing-openduet
- https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/overview.html
- https://www.ramps.studio/
- https://www.reddit.com/r/AI_Agents/comments/1lwxh4r/what_is_the_maximum_number_of_tools_that_can_be/
- https://www.reddit.com/r/LocalLLaMA/comments/1lbj978/how_does_everyone_do_tool_calling/
- https://www.usenix.org/conference/osdi24/presentation/lee
- https://youtu.be/KyAhyos5Vd8
- https://youtu.be/cFdoXn6yvE4
- https://youtu.be/sf2xEo8DfOU

## ALREADY IMPLEMENTED / WHERE TO VERIFY (owner 2026-11-21: refresh your memory with ALL ideas, check what exists, double-check implementations, port what does not fit our hardware)
Read in this order, then write speed-ideas/IDEAS-MATRIX.md (one row per idea from EVERY engine/source in this index: source engine+link, idea, status = implemented(where, commit) / partly / dropped(why) / open, how it was verified at >= 48K, hardware fit on 2x Arc Pro B50 (SYCL, Level Zero, XMX) = native / needs port / not portable, next action):
1. ~/noevia-work/autoengine/PORT-CANDIDATES.md (ranked code worth porting + section 0 "already in our fork: verify, do not port": fused MoE mul_mat_vec_q, Q6_K MoE reorder, ngram lookup, trimmed MTP draft head etc.) and BACKLOG-ENGINE.md, BRANCHES.md, ITERATIONS.md, DESIGN.md, REPORT.md.
2. ~/noevia-work/autoengine/research/*.md (xestrata.md, STRATA-DENSE-MULTIGPU.md, intel-kernels.md, kernels-arch.md, measured.md, WICI-TRANSPORT*.md, WORK-SPLITS*.md, inferssd-vram-port.md, VERIFY-BATCH-PLAN.md, KV-HOTCOLD.md, OMLX-SSD-KV.md, sources.md).
3. speed-ideas/RESULT.md rounds 1-4 and kvhost/RESULT.md (what was implemented and measured this week) and idea-sources/IDEA-SOURCES.md + notes/ (XeMaya, XeStrata, MTPLX, oMLX, OpenArc, Halogen notes).
4. Engines/sources named by the owner: inferzero, Basalt, XeMaya, XeStrata, Strata, OpenArc, koboldcpp, llamafile, PowerInfer, MoE-Infinity, flash-moe, momoe, ShadowKV, MagicPIG, Sequoia, TEAL, CATS, R-Sparse, SenseNova-Loop, DeepSeek deepinfer, adaptive KV streaming for llama.cpp (links above).
RULES for this matrix: (a) for every item marked implemented, DOUBLE-CHECK it: find the code, confirm the code path is actually taken for Qwen3.8-27B / Flash-Next / Flint on our B50s (dispatch/trace log), re-measure at a 49152-token prompt and check token parity; record the result; (b) for every idea that does not fit our hardware (CUDA/Metal/Vulkan/NPU-specific, NVIDIA tensor cores, unified memory, etc.), design and implement a PORT that works on Intel Arc B50 (SYCL / oneDNN / ESIMD / Level Zero, XMX/DPAS, our PCIe Gen5 x8 + Gen4 x4 topology, 61 GB RAM), keeping the idea's intent; (c) rank open and port items by expected decode/prefill gain at 48K+ divided by effort, and work down the list with the fast keep/drop loop; (d) keep the matrix updated (new file + mv) and committed/pushed with your branch.

## Project Maya (mw00/project-maya, MIT) — owner-supplied 2026-11-21: NEWER than XeMaya (XeMaya is probably an older fork)
Link: https://github.com/mw00/project-maya  | releases (v1.1.68-73, 19-22 Nov) | docs/INTEL_ARC.md | bench/results/MAYA-*.md | CHANGELOG.md | docs/MEMORY.md, MODELS.md, SETTINGS.md
- Own engine on ggml/llama.cpp (also credits exllamav3, beellama.cpp). NO Intel/SYCL backend of its own (issue #37); Arc reports in docs/INTEL_ARC.md (issue #401) run stock llama.cpp SYCL.
- Techniques to ADOPT/PORT to our SYCL engine (check each against XeMaya source we already read + current Maya source): drafting auto-select (DSpark, MTP, DFly2 small drafter, `--drafting auto` times options once per PC); hot-expert pinning in VRAM (HY4_HOT) + RAM expert pool + layer-split search + CPU-computed experts; faster CPU expert kernels and 4-bit expert copies; `--kv-spill auto` (old KV positions to SSD/RAM, 1M ctx on 8-16 GB cards, v1.1.69); `--calibrate` and first-start measurement pass; Hy4-Flash CPU-expert speedup (+30% v1.1.71).
- Arc numbers reported there (not B50): Maya-XS IQ1_S DeepSeek 64K: 45.6 pp / 10.9 tg; Maya-S v2 IQ2_XXS GLM stock llama.cpp SYCL, 6 layers experts in RAM: 68.3 pp / 13.6 tg.
- TODO for engine agent: read Maya source (git clone to /srv/noevia-models/b50-scratch, read only), diff its expert placement/CPU expert kernels/drafting/KV spill against ours and XeMaya, port what explains a lead; log adopted/dropped in IDEAS-MATRIX.md.

## Weight-analysis track (owner idea 2026-11-22, NOT started; inference paused)
Have the engine agent write tools that analyze the actual weights of Qwen3.8-27B and Flash-Next: per-tensor quant sensitivity (imatrix-style) -> mixed-bit allocation; Flash-Next expert usage/overlap -> prune/merge cold experts or pin hot ones (raises expert-cache hit rate; cf. Maya HY4_HOT, Basalt); layer redundancy -> layer skip in draft passes / better MTP head acceptance; outlier channels -> special handling in quant kernels. Gates: >=48K prompts, token/quality parity, native max-ctx recall.

- STATUS 2026-11-22: weight-analysis track STARTED with a Sonnet agent (owner: log it, start with Sonnet; owner will upgrade plans before Neon returns). Branch weight-analysis, report RESULT-weights.md.

## Oceanus adaptive KV streaming (owner idea 2026-11-22)
https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming/tree/feature/adaptive-kv-stream-v3 (MIT, llama.cpp fork, CUDA only, no SYCL)
- Full KV history lives in system RAM; VRAM holds a resident KV pool plus a shared prefetch ring buffer, sized by a "max arena" finder (benchmarks/find-max-arena.py).
- V2: drafting (MTP, DFlash2 1-7 proposals) shares the same KV storage and arena. V3: parallel slots packed into one working set.
- Reported: Qwen3.8-27B UD-IQ4_XS on one 16 GB RTX 5070 Ti, 262K context, Q8V8/Q8V4/Q4V4 KV.
- Relevance to B50: compare with our kvhost-split host-KV layers (27B 241K: 26 tok/s at 214K). Idea to port: ring-buffer prefetch of per-layer KV from RAM overlapped with compute, instead of fixed host layers. Owner rule: no 4-bit KV, so only the q8_0 path counts.
STATUS: logged, not started (inference paused by owner). Read source + compare to kvhost-split when the engine agent restarts.

## arcint (owner idea 2026-11-22)
https://github.com/marfrit/arcint (Apache-2.0, C++, active 2026-11-22). Intel Arc Pro B70 (32 GB) / B60 (24 GB) inference server on llama.cpp + its own OpenCL kernels (published patch series contrib/llama.cpp/patches, XMX K-quant/i-quant matmuls, gated delta-net, decode+prompt attention, quantized KV, MoE expert cache in VRAM + host RAM), MTP speculation, context checkpoints.
- Qwen3.8-Flash-Next 512-expert at full 262,144 context on ONE B70: decode 53.8 / 34.9 / 24.6 / 15.9 tok/s at 4k / 65k / 131k / 261k (needle found at 104k). Compare ours: ~14-15 tok/s at 49K, 18.3 at 233K on 2x B50.
- Also serves dense Qwen3.8-27B and Inkling 2 Mini (since 1.8.0) on the B60; image gen, vision, speech.
- Follows Strata and FreeToken for MoE expert serving. Key docs: docs/concepts.md (engine ideas by mechanism with measured effect, code location, what was tried and rejected), docs/llama-engine.md, DESIGN.md, docs/campaigns/research-reference-audit.md.
- Relevance: same hardware family and same model as our Flash-Next work. OpenCL backend, not SYCL, but kernels/patches may port. Read concepts.md first.
STATUS: logged, not started (inference paused). HIGH PRIORITY read when engine restarts: Flash-Next 53.8 tok/s at 4k, 24.6 at 131k on one B70 vs our 14-15 at 49K.

## Strata-HotRod (owner idea 2026-11-24, code read)
https://github.com/sangharshadhyeta/Strata-HotRod (MIT, C++, fork of Strata by Niko1221, pushed 2026-11-23). CUDA/RTX 3060 12 GB, no SYCL.
- Qwen3.8-Flash-Next 125B IQ3_S (78 GB) on 12 GB VRAM + 30 GB RAM, experts streamed from SSD: claimed 50-70 tok/s at 131K ctx (short answers; README has long-prompt table), 262K fits. UD-Q4_K_XL 111 GB: 15-25 tok/s. Third-party benchmark: scorbo2/ai-playground benchmarking.
- Technique: three tiers hot (GPU) / warm (RAM) / cold (SSD); spreads experts over card, RAM and SSD and predicts ahead which to read (learners, "still cold" caveat); saved-state resume: 0.4 s to pick up a 45K-token conversation.
- Relevance: same model as our Flash-Next work. Expert placement + lookahead prefetch + saved-state resume are portable ideas (our cache already ~77-80% decode hit, nearly every layer has a CPU expert). Compare its tier policy and predictor to our LRU cache. Read README sections "How it works" and the speed table first. Claims unverified.

## Code/docs read 2026-11-24 (owner: "look at the code")
- It HAS a SYCL port (`sycl/`, engine 0.1.39-sycl) with Intel Arc results: bench/results/2026-10-04-community-2x-arc-pro-b60/ (2x B60 24 GB, Flash-Next IQ2_XS all experts resident: 55-72 tok/s decode, 425-445 pp tok/s at 2K, MTP --spec 4 --spec-min-p 0.5, accept 71-98%). Docs: docs/INTEL.md, INTEL_ARC.md, A770_SPEC.md, perf-ideas.md, PREDICTOR-EXPERIMENTS.md, DISJOINT_EXPERT_CACHE.md, KV_PREFETCH.md, EXCHANGE_ROTATION.md, VRAM_ELASTIC.md, SCHEDULER.md.
- DISJOINT EXPERT CACHE (STRATA_DISJOINT_ADAPT=1): with two GPUs the primary cache promotes experts the helper card already holds; ~1,900-2,000 duplicate slots. Guard = never promote an expert the other card holds (live holds() check). Measured +15.5% generation (81.5 -> 94.1 tok/s), exact. DIRECTLY relevant to our 2-card expert cache.
- Predictor (PREDICTOR-EXPERIMENTS.md): router reuse = 74% top-4 accuracy at 1 layer lead; published linear predictor 89%; but most live predictor/read-ahead arms were NEUTRAL or negative (late reads, floods). Only WINS: read-ahead gated by its own measured use-rate vs drive load; GPU look-ahead replaces CPU router recompute (48.1 -> 47.2 ms/window); masking resident experts before top-k (CPU-pick accuracy 51 -> 62-69%). Lesson: lead time, not recall, is the limit.
- KV prefetch on a separate stream overlapped with prefill: -4-5% prefill at 32K/64K, none at 8K, no decode gain.
- Host-GPU doorbell: "wait for rings" 186.8 ms/round; kSpinMax 2000 in sycl/include/strata/sycl_doorbell.hpp dropped it to 72.9 ms (11.9 -> 25.1 tok/s) because the GPU does not see host flag stores during the spin kernel (risky). Look at how our CPU-expert handoff waits.
- MTP drafts up to 3 tokens (2.4-3.2 tokens/pass); prompt-lookup drafting up to 5 tokens only where measured acceptance pays; GPU keeps router, shared experts, MTP layer, expert cache; CPU computes non-resident experts in place concurrently.

STATUS: read; engine agent to test DISJOINT expert cache first (exact, +15.5% claimed), then doorbell/CPU-handoff wait, then look-ahead gating.

## Qwen3.8 local benchmark + NInfer (owner idea 2026-11-24)
Report: https://adithyanraj03.github.io/Qwen-3.8-Local-Benchmark/  Repo: https://github.com/adithyanraj03/Qwen-3.8-Local-Benchmark (licence NOASSERTION; videos, checklists, session logs, hardware section incl. cold prefill tables)
- 7 Qwen3.8 builds x 54 real tasks (games, 3D, web apps, rust, papers), 378 runs, single RTX 5090 + 64 GB, fully autonomous via OpenCode CLI headless (45-90 min caps), scored on visual / prompt following / output / creativity / code; 160 runs hand-rated; 5 d 5 h total. KV int8 for all.
- Engines: NInfer (27B dense: MTP, "orca" checkpoint, DFlash2 later), Strata (Flash MoE builds), Basalt. M2 = 27B Orca with MTP; M6 = IQ3_XXS Flash-Next with a "speed-projection" control vector on layers 4-44 (only build using it; lossy).
- Findings: Flash MoE wins overall (not close on games/3D); 27B better for plain code/writing and long-horizon work (follows initial instruction after 20-30 context compactions at 262K). Top: M4 8.98 (GPTQ re-quant 63.3 GiB), M7 8.89 (longer context did not help), M6 IQ3_XXS 8.37 fastest ~104 tok/s on 5090 vs ~60 for 4-bit but fails hard sometimes (black screens, paper that does not compile).
- Relevance: (1) IQ3_XXS Flash-Next quality risk is real: we have NO quality benchmark beyond needle recall; these 54 tasks are a long-context agentic quality suite we could reuse. (2) Supports the owner's compaction approach (27B stays on instruction through 20-30 compactions at 262K). (3) NInfer (github.com/Neroued/ninfer) + its kvmem forks (ninfer-fusion-kvmem, ninfer-kvmem-actkv) + the speed-projection control vector (Strata-HotRod data/experimental-speed-projection) get a code-read (CODE-READ/ninfer.md).
STATUS: logged; Sonnet code-read E running on NInfer + kvmem forks + control vector -> CODE-READ/ninfer.md.
