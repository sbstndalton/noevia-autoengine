# XeStrata evaluation (read-only; nothing built or run)

Clone: ~/noevia-work/autoengine/vendor/XeStrata (full history, 7841 commits, 133 MB, first commit 2026-09-24).
HEAD 721afe51f223fe5e60470a06a22c9961c7625fa8, 2026-10-30 22:01 +0900 ("record merge of upstream Strata 0.2.8").
Version string xe0.2.8-1; CMakeLists.txt:7-8 STRATA_UPSTREAM_VERSION 0.2.8, upstream commit 870aedd.
Ours: strata/Strata main = dbb2d16 (2026-11-10, Niko1221/Strata), strata-q36/Strata q36-sycl = f114c85 on top of dbb2d16.

## 0. What it is
XeStrata = a SYCL/Level-Zero port of Niko1221's Strata (CUDA) that replaces upstream's own `sycl/` port with a
rewritten engine at repo root (src/, include/strata/, serve/). Claims 1.8-3.0x prefill and +25-65% decode vs upstream's
`sycl/` port on a B70 (docs/XE.md:48,78-80). Same upstream base as ours (Strata), but a different, much more
rewritten SYCL tree; ours is upstream `sycl/` unchanged plus a hand port of q36.

## 1. Licensing (exact)
- Top level: COPYING (GPL-3), COPYING.LESSER (LGPL-3), NOTICE, REUSE.toml, LICENSES/ (Apache-2.0, LGPL-3.0-or-later,
  LLVM-exception, PublicDomain, Qwen-Community-1.0, MIT, OFL-1.1, Unlicense).
- NOTICE: XeStrata's own code = LGPL-3.0-or-later, and the combined work is LGPL. Plus GPL s.7 additional permission to
  link vendor math/compute libs (oneMKL, cuBLAS, oneAPI runtime) and system C/C++ runtimes. Does NOT apply to
  bench/XeStrataBenchResults/ (LGPL alone).
- MIT parts: Strata (c) Niko1221 (unchanged upstream files stay MIT-only); ggml/llama.cpp (third_party/main/ggml/ggml-common.h
  unmodified, and code transcribed into src/); Project Maya loop guard (serve/loop_guard.py); stb_image (MIT/Unlicense);
  KaTeX; quantscope (MIT/Apache). Other: Apache-2.0 for oneMath fork + oneDNN; Apache-2.0 WITH LLVM-exception for the
  intel/llvm patches (third_party/main/intel-llvm/patches/); OFL-1.1 font; third_party/nonfree/ = Qwen Community
  License 1.0 (chat template, speed-projection vector; optional, packages omit it).
- SPDX header counts (tracked source, excl. third_party): 410 files "LGPL-3.0-or-later AND MIT" (Strata files XeStrata
  changed, plus ggml-transcribed), 243 "LGPL-3.0-or-later" (XeStrata-original), 66 "MIT" (untouched upstream Strata).
- Lines by directory (tracked files; LGPL-only / LGPL AND MIT / MIT-only):
  - src/kernels: 3,681 / 38,143 / 682 (xe/ SYCL kernels are largely "AND MIT" because they transcribe ggml/vecdotq)
  - src/core: 5,339 / 22,091 / 536   (plain_model.cpp, verify.cpp, expert_source.cpp, layer.cpp in the AND-MIT set)
  - src/program: 1,232 / 14,579 / 35 (generate.cpp 14,050 lines is AND-MIT)
  - src/prefill: 1,476 / 7,996 / 0   (gdn_tc.cpp, moe_mmq, gemm.cpp)
  - src/image: 26,539 / 0 / 0        (all XeStrata-original LGPL; image gen, irrelevant to us)
  - include/strata: 6,938 / 13,638 / 1,381
  - serve/*.py: 3,296 / 33,530 / 643 (server.py 9,111 lines is AND-MIT); serve/web 4,568 AND-MIT
  - src/spec: 0 / 387 / 521; src/ngram: 0 / 1,159 / 0; src/artifact: 231 / 131 / 194; src/plan: MIT 75
  - tools: 3,291 / 17,715 / 1,777; setup.py 7,394 AND-MIT; docs ~10k lines LGPL or AND-MIT
- Implication for us: our Strata trees are MIT. Anything we take from XeStrata is LGPL-3 (copyleft on modified
  XeStrata files, not on a separate program that calls it over stdin/HTTP). Using XeStrata as an unmodified or
  patched-and-published engine behind our own OpenAI/Noevia layer is fine; folding its files into a proprietary
  binary is not. Our own additions to its files must be published under LGPL. MIT-only files can be reused freely.

## 2a. Architecture / build
- CMake (>=3.24), C++20, targets Linux+Windows. Compiler: intel/llvm DPC++ >= 7 (libsycl 9) ONLY. CMakeLists.txt:36-43 and
  :251-253 hard-refuse Intel oneAPI icpx ("contrib-icpx mode removed 2026-10-15"). Distro dpclang 6.2 too old (no XMX on
  B70). Compiler is built from source by tools/intel_llvm_build.py (~13 min, validated v7.1.1/v7.2.0, with XeStrata
  patches). Our docker image (icpx 2026.1.1) is therefore NOT usable as-is.
- Two modes: `free` (intel/llvm + XeStrata kernels only) and `contrib` (default: + oneMKL via oneMath for prefill dense GEMM,
  cuBLAS for NVIDIA). oneMath is fetched by CMake from MistVVK/oneMath fork (network at configure; check before build).
  oneMKL needs oneAPI `intel-oneapi-mkl-devel` (MKL_ROOT or /opt/intel/oneapi/mkl/latest). oneDNN used only by the image
  engine (src/image/qi_sdpa_onednn.cpp). Also AMD (ROCm/hipBLASLt) and NVIDIA (CUDA) targets.
- Device code: SPIR-V JIT only. docs/BUILD.md:212-213: "No AOT code is built." No `bmg_g21` / `-fsycl-targets=intel_gpu_bmg_g21`
  anywhere (grep: spir64 for Intel, amd_gpu_*, nvptx64). First run of each kernel pays JIT (cache in ~/.cache/neo_compiler_cache);
  setup runs a warmup. Our builds are AOT bmg-g21 (strata/build-aot.sh), so AOT would be a small CMake addition
  (`-fsycl-targets=intel_gpu_bmg_g21`, needs ocloc/IGC compat with intel/llvm 7.x; unverified).
- Build cost: "one SYCL TU takes several GB"; setup uses 1 job per 12 GB RAM. Our devrun/dev.slice (9 GiB high / 11 max)
  would force -j1 or -j2; expect hours for ~150k lines of SYCL (generate.cpp alone 14k lines). Build would also need
  its own toolchain build (intel/llvm clone from GitHub, large).
- Binaries (CMakeLists.txt add_executable): `strata` (engine, src/program/generate.cpp + plain_generate.cpp; GEN/stdin
  protocol, --serve), strata-device, strata-load, strata-gguf (GGUF reader), strata-dequant, strata-plan, strata-image
  (+probes), plus ~30 test executables (92 CTest cases per community record). Python: setup.py (7.4k lines; does downloads,
  builds, config), serve/server.py (HTTP front end), chat.py, tools/*.py.
- Safety note for a later build: setup.py/update.sh download models, compilers, packages and call GitHub; do not run them.
  Drive cmake directly and the engine directly (as we do for strata).

## 2b. Model / arch / quant support
Arch gate: include/strata/artifact/model_spec.hpp:140-145 accepts exactly general.architecture in
{qwen4exp (Qwen3.8-Flash-Next 125B), qwen35moe, qwen35, qwen3moe, glm5-next}. Spec is read generically from GGUF keys
(n_layer, expert_count, expert_used_count, recurrent layers...), not hard-coded to a size.
Quant coverage in the GPU decode/prefill kernels (src/kernels/xe/iq_kernels.cpp:903-929 Fmt<>; iq_mmq.cpp Dec<>; 
native_mmvq.hpp; dequant_bf16.cpp): Q2_0(42), Q2_K, Q3_K, Q4_0/1, Q5_0/1, Q4_K, Q5_K, Q6_K, Q8_0, IQ1_S, IQ1_M, IQ2_XXS,
IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, BF16, F32/F16, plus Gyro trellis types (TQ2_T, TQK6/7, TQP5/6/7), TQ1_0/TQ2_0
named. MXFP4: only a name in gguf_reader.hpp, no kernel found. Q3_K expert GEMM on XMX grouped path is NOT taken
(iq_kernels.hpp:47, "Q3_K is not taken"), falls to other path. CPU (AVX2/AVX-512) expert kernels: iq_avx2_rows.inl/kq_avx2/q2_avx2
cover K-quants, Q8_0, IQ family (Q3_K at iq_avx2_rows.inl:368).
NOTE setup.py:3106 SUPPORTED_GGUFS gate (name-based, only for setup) says only listed sizes; unsloth UD-IQ3_XXS etc. refused
by setup. That is a setup.py check, not an engine limit, but untested files are "untested".

Our Phase B models:
- Qwen3.5-9B UD-Q4_K_XL (qwen35, dense): arch + dense path supported (plain_model.hpp: "qwen35 ... every weight in VRAM, no tiers").
  Types Q4_K/Q5_K/Q6_K/Q8_0/F32 all have native MMVQ kernels. XeStrata tests Unsloth Q4_K_M/Q6_K/Q8_0/BF16, not UD-Q4_K_XL.
  Verdict: runs as-is (likely), mark "needs one smoke test". MTP for dense 9B: code path exists (plain_model.cpp:444,624 q35 nextn);
  docs list MTP only for Ornith official, Qwen3.6, GLM (DETAILS.md:~410), so 9B MTP unconfirmed. 8 GB-VRAM-and-up; B50 16 GB fits.
- Qwen3.6-35B-A3B UD-Q4_K_XL (qwen35moe, 40 layers, 256x8, MTP): explicitly supported and listed (DETAILS.md:~351-358,
  Unsloth Qwen3.6-35B-A3B-MTP-GGUF UD-Q4_K_XL = same file family as ours). BF16 tensors: BF16 expert + BF16 router widened
  at load handled (plain_model.hpp:367). Verdict: runs as-is. MTP: draft up to 2 tokens, greedy requests only.
- Ornith-1.5-122B UD-Q3_K_XL (qwen35moe, 48 layers, 256 experts, 3 shards): XeStrata supports Ornith-1.5-35B-A3B only (docs).
  The 122B has the same arch string, so model_spec accepts it if keys are standard; 3-shard split GGUF supported
  (gguf_split.hpp, tests/core/gguf_split_test.cpp). Every listed type has a GPU kernel (IQ4_XS, IQ3_XXS, Q8_0, Q4_K, IQ2_S, Q3_K,
  IQ1_S, IQ2_XXS, IQ3_S, Q5_K, Q6_K) and a CPU kernel; but mixed-per-layer gate/up/down types need expert_layout
  (NativeExpertLayout has gu_type, up_type, d_type; "mixed layer" supported). Verdict: probably loads, needs small work
  (first-run debugging of expert layout/Q3_K grouped path, size-dependent defaults, RAM/page-cache planning for ~45-50 GB
  on this box). Not verified; no run done.

## 2c. Multi-GPU, tiering, MTP, KV, context, placement
- Layer split across N GPUs (docs/MULTIGPU.md): --layer-split auto|K[,K2..], --split-device, --split-order auto, --batch-groups.
  `auto` measures VRAM bandwidth, free VRAM, CPU RAM bandwidth and each GPU's host link, predicts window time per placement
  and picks the minimum (refuses stages with <3 layers). Handoff once per verify window through host memory (12,804 floats/token
  for Flash-Next); prefill hands rows in 8 pipelined pieces. Each GPU has its own expert cache; experts in VRAM = union of caches.
  For PlainModel (Ornith/Qwen3.x) split exists (plain_model.cpp:332-389, "rising blocks from 1 to nl-1"). Needs --serve and
  --expert-profile.
- "Second-GPU cache assist": docs says with two GPUs it picks automatically between (a) 2nd GPU takes a share of layers or
  (b) 2nd GPU "helps the first one's cache" (README:30-31) - this is Flash-Next-only wording; not verified for PlainModel.
- Expert tiering: VRAM slot cache (expert_cache.hpp, adaptive swap rule --adapt-every/--adapt-swaps/--adapt-min-gain,
  expert profiles data/expert-profile*.bin incl. qwen36 and ornith profiles), RAM copy of all experts (pinned; --resident-experts),
  CPU pool computes experts not in VRAM or PCIe-copies them (--prefill-cpu-share auto, --no-pcie-split), SSD tier read in place
  from GGUF via page cache / direct IO (FileExpertSource, expert_source.cpp 4.1k lines; --mmap-experts, --low-ram), opt-in
  rank-skip (STRATA_DISK_SKIP_FROM, changes output). RAM mirror covers experts for every stage (unlike ours: log says only stage 0
  has a host mirror, #1980 refusal) - the MULTIGPU doc implies later stages read from files if not in RAM copy; verify.
- MTP/speculative: MTP layer drafts up to 2 tokens verified in a window, greedy only; suffix/ngram drafter (src/ngram); draft vocab subset
  (--draft-vocab). --pipeline-windows / --batch N slots (BATCHING.md, opt-in "parallel": 2).
- KV: fp16 default, `--kv int8` (int8 + fp16 scale per 64), Flash-Next also q4/KVA (docs/KVA.md, changes answers). Not fp8.
  Context up to 256K for qwen3.x (setup suggests from VRAM); --max-context N.
- Placement: `setup` sizes everything from measured GPU/RAM/link (also `--calibrate` 15-30 min); engine-level
  --layer-split auto, expert-cache auto, prefill chunk auto (up to 32,768 tokens).

## 2d. Serving
- Python stdlib ThreadingHTTPServer, serve/server.py (9,111 lines) spawning the C++ `strata --serve` and talking GEN/BGEN line protocol over
  stdin/stdout (same style as ours). Endpoints (server.py:9-10, 4163): /v1/chat/completions (stream + non-stream SSE), /v1/messages
  (Anthropic), /v1/responses, /v1/models, /props, /slots, /health (+/api/health), /metrics (JSON, Monitor tab),
  /metrics/prometheus (vLLM-style names, serve/prometheus.py), /mcp, image endpoints, web chat app.
- Tool calls: yes, OpenAI function/custom tools, streamed, parallel_tool_calls, tool_choice, strict schemas, structured outputs
  (serve/structured.py, grammar.cpp), Harmony and GLM parsers, loop guard. Large test suite (serve/test_*.py).
- Logprobs: `logprobs:true, top_logprobs:K (0-20)` on chat completions, streamed too; engine emits LP lines (server.py:5573-5790,
  DETAILS.md:1260); `allowed_token_ids` filter; Responses API `include: message.output_text.logprobs`. Limits: with batch slots only
  max_tokens=1; NO prompt_logprobs / echo (no teacher-forced scoring of given text); no min-logit/perplexity endpoint. Our
  strata/Strata/sycl/serve/server_intel.py already patches in the same LP-line logprobs for Flash-Next (358 lines).
- Tokenization: GGUF-embedded tokenizer (byte-level BPE, 248,320 tokens/merges) extracted to a pack dir and run in Python
  (tools/strata_tokenizer.py, plain-span encode, HF tokenizer.json supported for image models); chat template = model Jinja
  rendered server-side (jinja2). Not HF `tokenizers` library for text.

## 2e. XMX use
- joint_matrix (sycl::ext::oneapi::experimental::matrix, Intel DPAS) in: src/kernels/xe/xmx_gemm.cpp (FP16/BF16 8x16x16 tiles,
  32x64 sub-group tile, strip-ordered WGs; ~140-150 TFLOP/s on B70 vs oneMKL 158), mma_gemm.cpp, iq_mmq.cpp (43 uses; quantised
  expert GEMMs dequantised in SLM then XMX: iq_gemm_grouped_f16 grouped over up to 32 experts, MoE prefill), iq_kernels.cpp (13),
  qsa_prompt_attn.cpp (41; Flash-Next prompt attention), prefill/gdn_tc.cpp (14; DeltaNet on matrix units, opt-in
  STRATA_GDN_TC, changes answers). Fallback dp4a_gemm.cpp (int8 DP4A) when no XMX; AMD WMMA in amd_wmma.hpp.
- oneMKL via oneMath (src/prefill/gemm.cpp) for dense prefill GEMM in contrib mode. oneDNN only image SDPA. No ESIMD in engine
  (grep -i esimd: none); ours uses ESIMD i8/attention kernels (STRATA_SYCL_I8_ESIMD).
- prompt_attn.cpp (qwen35 full-attention prompt path) has no joint_matrix: it uses plain SYCL. Decode attention: SYCL kernels
  (native_flash_attn.cpp, qsa_decode_attn.cpp), no XMX. Decode GEMV: native_mmvq/iq_kernels MMVQ (q8_1 activations, dp4a style).
- Runtime capability probe (matrix_report.cpp, tools/xmx_probe.cpp) decides XMX vs DP4A; README: without XMX prefill ~1.6x slower.

## 2f. Reported performance
- Dev GPU: Arc Pro B70 (Xe2, 32 GB). Others: RTX 4070, RTX 3070, RX 9060 XT. Arc A380 arithmetic only.
- docs/XE.md:48,78-80: B70 prompt 2.1-2.9x and decode 35-54% faster than upstream's sycl/ port; community 4x B70, UD-Q4_K_XL Flash-Next,
  131K ctx, MTP: PP 1,111/1,869/2,233 tok/s (4K/32K/127K), TG 78.5/72.0/72.5 (bench/XeStrataBenchResults/2026-10-12-community-4x-arc-pro-b70/README.md);
  one B70 20.8 tok/s TG for that file; B70+RTX4070 38-39. B70 IQ3_S 32K prefill 2,425 tok/s; Gyro-M decode 54 tok/s at 1K.
- No published numbers for Qwen3.6-35B, Qwen3.5-9B or Ornith on Intel; no B50/BMG-G21 mention anywhere in docs/bench (grep B50|G21|bmg:
  nothing). "Smaller cards are checked by limiting the B70" (README:64-66); 12 GB+ VRAM recommended. Two B50s (16 GiB, uneven
  PCIe 5.0x8 vs 4.0x4) are an untested shape for it; its auto-split does measure per-GPU link bandwidth, which suits that.
- Per-platform caveat: docs say serve answers one request at a time; parallel is opt-in.

## 2g. Capability diff vs ours
XeStrata has, ours lacks:
- Native SYCL qwen35/qwen35moe/qwen3moe "PlainModel" engine (Qwen3.5-9B, Qwen3.6, Ornith, llm-jp) with expert tiers, MTP, layer split,
  vision for 9B; ours had to hand-translate q36_engine.cu and has MoE 35B only (no 9B, no 122B path, no tiering for q36: all experts
  resident, 508 t/s prefill at 4.4K vs llama.cpp 619).
- XMX joint_matrix prefill GEMMs and XMX grouped quantised MoE GEMMs (ours: MMQ stubbed, prefill 18% behind llama.cpp for q36).
- Broader quant coverage incl. IQ1_S, IQ2_XXS, IQ4_XS, Q3_K, Q6_K experts on GPU; ours q36 reuses Q4_K/Q5_K/Q6_K grouped only.
- Auto split planner (--layer-split auto with link-aware costing), pinned RAM tier, SSD tier, adaptive profile learning, conversation
  cache/park, structured outputs, tool-call parsers, Anthropic + Responses APIs, Prometheus metrics, Windows/Podman packaging, tests (92 CTest).
- Much larger maintained surface; active (7.8k commits, merges upstream releases).
Ours has, XeStrata lacks (or unverified):
- Proven bring-up on 2x Arc Pro B50 (bmg-g21 AOT, ESIMD attention/i8 kernels, uneven PCIe handled), q36 MTP measured 68-86 t/s
  (mean 76.4, MTP acceptance 63-89%) with 3 drafts vs llama.cpp 44; parity runs vs llama.cpp refs (bench/par.py).
- Flash-Next IQ2_XS/IQ3_S 2-stage split with pinned RAM mirror on stage 0, MTP rt pack, 27-40 t/s decode at 8K on B50s.
- AOT build in our docker image with icpx 2026.1.1 (no toolchain build), ~13 min flow already scripted; fits dev.slice discipline.
- Already-patched logprobs in server_intel.py for Flash-Next; no network in engine (audited in LOG.md).
- MTP draft count 3 (XeStrata caps at 2, greedy only). 32K ctx validated in our runs (XeStrata supports to 256K but unverified on 16 GB cards).
Both: LP-line logprobs on Flash-Next; stdin GEN protocol; layer split with host handoff.

## 2h. Recommendation
Base for a single Arc-first engine: XeStrata. Rationale: it already covers all three Phase B architectures natively
(qwen35 dense, qwen35moe with MTP, tiered experts, multi-GPU), the broadest quant set on both GPU and CPU, XMX prefill kernels, and
a complete tested OpenAI/Anthropic server; our tree would otherwise need three divergent engines (Flash-Next `generate.cpp`, q36 port,
nothing for 9B/122B). Cost/risks: LGPL-3 copyleft on modified files (publish changes; keep our glue as a separate process), a
from-source intel/llvm toolchain (icpx refused), JIT not AOT (first-token latency, no G21 target), several-GB-per-TU builds on a
9-11 GiB budget, no B50 validation, Japanese-first docs, one maintainer who tracks upstream.
Keep our strata + strata-q36 trees as the fallback and as the B50 reference until XeStrata matches the numbers below.
Decision gate: do steps 1-3 before committing (about 3-5 days); abort if q36 UD-Q4_K_XL on 2x B50 < ~46 t/s no-MTP or correctness fails.

Minimal work to run the three models with OpenAI server + top-k logprobs (effort for one agent, wall time incl. waiting on builds):
1. Toolchain: build intel/llvm v7.2.0 via tools/intel_llvm_build.py inside devrun (reading it first; it clones GitHub). 0.5-1 d.
   Alternatively test whether our icpx 2026.1.1 (libsycl 9?) can drive the CMake by relaxing the IntelLLVM refusal (CMakeLists.txt:251) -
   unknown, 0.5 d spike, may fail on XeStrata's patches (third_party/main/intel-llvm/patches/).
2. Build `strata` engine in `free` and/or `contrib` mode with -DSTRATA_ONEMKL via oneAPI 2026.1; -j limited by dev.slice. 1-2 d (wall,
   mostly waiting). Optional: add `-fsycl-targets=intel_gpu_bmg_g21` AOT. 0.5-1 d.
3. Smoke each model through the engine directly (no setup.py): Qwen3.6 UD-Q4_K_XL (no code expected), Qwen3.5-9B UD-Q4_K_XL (smoke
   test, 0.5 d), Ornith-122B UD-Q3_K_XL (small-to-medium work: model_spec/expert-layout/Q3_K path, RAM planning, 1-3 d; a new expert
   profile data/expert-profile-ornith122.bin via --expert-profile-save, 0.5 d). Need to learn the engine CLI from setup.py's config writer
   (0.5 d) since we won't run setup.
4. 2x B50 validation: layer split auto on unequal PCIe, tune --vram-reserve; check whether later stages get a RAM mirror (ours cannot).
   1-2 d. Include correctness vs llama.cpp greedy refs (reuse strata-q36/bench/par.py + ref/*.json, GEN protocol compatible-ish).
5. Server: run serve/server.py as-is (OpenAI chat, SSE, tools, /health, /metrics/prometheus), pointing at the engine. Review the
   9k-line file for network behaviour (release_check.py, mcp.py, update check STRATA_UPDATE_CHECK) and disable. 0.5-1 d.
6. Quality gate needs per-position top-k logprobs of given text (teacher forcing: KL / top-k agreement vs reference). Server returns
   logprobs only for generated tokens (top_logprobs <= 20) and no prompt_logprobs/echo. Options: (a) cheap: score by greedy/forced decode
   with max_tokens=1 per position (slow, prefix cache helps); (b) proper: add a SCORE/prompt-logprobs op in the engine's prefill (compute
   head logits for every position of a chunk, emit top-k) plus `echo`/`prompt_logprobs` in server.py. Engine head currently targets last
   token/window; (b) is 2-4 d incl. tests, in LGPL files. Prefer (b) as a separate small tool using strata-load/plain model API if exposed.
7. Total to a working Arc-first engine for all three models with quality gate: roughly 8-14 working days, dominated by Ornith-122B
   enablement (uncertain), B50 validation and the logprob scoring op.
Alternative path if XeStrata fails the gate: extend our PlainModel-less q36 port (WRITEUP.md) with XMX MMQ prompt experts and logprobs
(LP lines), then add 9B and 122B; larger and open-ended (several weeks) since there is no tiering or planner.
