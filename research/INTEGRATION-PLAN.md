# Integration plan: every listed engine and idea in ONE engine build (owner li62 item 1)

Author: b50-fable-plan (Fable 5.2, read-only advisor), 2026-11-13. Opus (autoengine) implements in this order, Fable
evaluates, Opus verifies. Nothing here was built or run by me. Evidence tags: **[M]** measured on this box,
**[U]** measured upstream on other hardware, **[G]** guess or arithmetic. Sources: DESIGN.md, ITERATIONS.md,
PORT-CANDIDATES.md (li58-li62), YARDSTICK.md, engine/llama/HOTX.md, research/*.md, agents/b50-link.STATE.md and
agents/b50-link-runs/s0/probe.txt.

The one build stays `engine/llama` (llama.cpp combo + our ports) in one image. Every item below is a flag that is
off by default until its gate passes. New logic goes in Rust crates (`ae-plan`, `hot-experts`, `b50-link`,
`verify-batch`, new `cachectl`); C++ only for ports and thin wiring. Strata, sFNX, InferSSD and the others are
sources of algorithms for this tree, not second engines.

## 0. Test protocol C1 (applies to every run from now on; read first)

**Why.** The Flash-Next n-cpu-moe path reads its CPU experts through mmap from a 76 GB file on a 61 GB host. The
same config read 14.3 to 19.3 t/s @4K depending on what ran before it, a 35 % swing [M, ITERATIONS 20:40Z]. That
is larger than any gain we are testing, and it already produced one withdrawn claim (hotx +24 %).

Protocol C1 is ae-speed v1 (YARDSTICK.md, unchanged) plus these rules:

1. **Scope.** C1 is mandatory for any config whose weights are read from host RAM during decode (n-cpu-moe, the SSD
   sink, CPU layers). The 27B is fully in VRAM, so it needs rules 4-6 only.
2. **Fixed warm procedure.** After load: the existing 2 x 256-token tier warm-up, then the ranked expert pre-warm
   of step S0.3 once it exists. Until then, one extra throw-away 512-token decode.
3. **Record the cache state with every run** (run record, next to loadavg): MemAvailable and Cached at start and
   end; the resident fraction of the CPU-expert byte ranges before and after the measured window (mincore); major
   page faults during the measured window; swap-in. A run with major faults in the measured window is marked
   `cache-unstable` and cannot support a claim in either direction.
4. **Interleave: ABAB, same image, flag flips only.** Four runs minimum, back to back, nothing else on the GPUs in
   between. Never compare against a run that followed a different model. If A and B need different images, run
   ABAB anyway and note it.
5. **Verdict rule.** A gain is believed only if both B runs beat both A runs and the mean paired difference is
   above 3 % on the gate metric. Anything else is "neutral". `learn()` promotes a new measured_best only after two
   agreeing runs (the follow-up already noted at 20:40Z).
6. **Load and time.** Compare only at similar loadavg (record it); nothing between 09:00 and 09:30Z; one model on
   the GPUs at a time.
7. **Cold numbers are separate.** If a cold-start number is wanted, drop the file's pages on purpose
   (`posix_fadvise(DONTNEED)` on our own GGUF, no sudo needed) and report it as "cold", never mixed into a headline.
8. **Re-baseline under C1 before Stage 1:** our default (043a config) and the stock reference (040d was measured
   cold, so the "stock 13.2 @4K" figure is not comparable today).

Quality on every kept step: smoke (at most one item below the reference: Flash-Next 8/10, 27B 9/10) and G2 pass;
reduced P1 at each stage end.

## 1. Where we are (do not redo)

| Item | State | Evidence |
|---|---|---|
| 27B default: tensor split + MTP n=2, one build | done | 22.4 short / 21.6 @4K / 414 prefill, 1.7x stock [M 041a] |
| Flash-Next default: n-cpu-moe 42, -ts 26,22, MTP n=2 | done, numbers cache-dependent | 17.4 / 13.5 (043a), 18.0 / 19.3 warm (045d) [M] |
| InferSSD SSD sink + SYCL VRAM tier, verify batches, b50-link upload ring | in the build; not the IQ3_XXS default | wins only when the file exceeds RAM: 13.9 vs 7.5 on the 111 GB UD; loses on the 76 GB file (13.9 vs 17.4 short, prefill 50 vs 195) [M] |
| Hot-expert GPU pin (hotx) | built, default off again; ABAB 045f-i queued | +24 % withdrawn [M] |
| Trimmed MTP head (#31037), Q4_0/IQ3 MoE reorder, fused MoE mmvq, page-drop fix | done | [M] |
| Cache: `--cache-ram`, slot save/restore | measured, router advice written | TTFT 8.5 -> 0.24 s; 31K restore 1.9 s vs 67.7 s cold [M] |
| Rejected by measurement | closed | SYCL graph replay, `-bs`, unfused nextmix prefetch, CPU layers for dense (2.55 ms per layer), Unsloth `--moe-cache`, DFlash2 with today's drafter (-19 %, acceptance 0.24, breaks under tensor split), `--cache-reuse` (unsupported on hybrid models), `-nkvo` (0.41 t/s) |
| Rejected by reading | closed | crit Core port, XeStrata merge (LGPL), PowerInfer predictor and sparse kernels (need ReLU), TEAL now (row-major quants skip ~0 bytes), KTransformers AMX kernels (CPU is AVX2 only), CPU MoE token grouping (ggml-cpu already groups by expert) |

## 2. Two evaluation notes that change the order (my inference; each has one cheap run that settles it)

**Note A, 27B: "87 % of the pass is the allreduce" is where the time is observed, not what can be recovered.**
- The host waits in `ggml_sycl_comm_exchange` drain the queues, so they absorb the GPU compute queued before them.
- b50-link's own probe measures the legacy exchange alone at 25.8 us per 20 KB call [M, s0/probe.txt]. 134 calls
  are about 3.5 ms per pass, not 75 ms.
- Cross-check: layer split + MTP n=2 is 13.0 t/s (044d), about 158 ms per target pass; tensor split is 86 ms
  [M]. A perfect two-card split of the same kernels would be about 79 ms. Tensor split is already at ~92 % of that.
- Single-row passes (older build): 103 ms layer vs 65 ms tensor [M]; ideal 51.5. So the handshake and the launch
  latency that the waits serialise cost roughly 7-14 ms per pass [G]. Expect **+10 to +20 %** from a perfect
  exchange, not 2.6x.
- The bigger cost is rows: 1 row ~65 ms, 3 rows ~86-90 ms, 4 rows ~100 ms, about +12 ms per extra verify row [G
  from M]. On a bandwidth-bound card extra rows should be nearly free (Strata: +8 % per row [U]).
- Settling run: one 27B timing pass with the exchange replaced by a no-wait no-op (output is wrong, timing is
  valid). 86 ms minus that number is the ceiling for all exchange work.
- The same probe shows no peer access (`can_access=0`, `shared_cross=0x0`) and device-side spins on shared host
  memory at 69 us to 3.5 ms per hop with error flags and timeouts [M]. That is slower than the 26 us host path.
  So the design that fits this box is b50-link's earlier relay (host copy kept, queue drains removed, own-context
  host-signalled events; its self-test passed on hardware), not a device spin.

**Note B, Flash-Next: about 15 GiB of VRAM is idle in the default layout, and the pin keeps every CPU hop.**
- 043a uses 3.74 GiB on GPU0 and 11.95 GiB on GPU1 [M]; the pin found 11.2 + 5.9 GiB free [M 045b].
- CPU expert bytes are about 0.84 GB per token, 14 ms at 60 GB/s, in a step of ~57 ms per token [M/G]. The rest is
  GPU dense work plus 42 layers x 2 CPU-GPU hand-offs, each a queue drain.
- The two-pass pin moves 76 % of routes to the GPU, but a layer still needs its CPU pass unless all ~10 selected
  experts are hot (0.76^10 = 6 % of the time [G]). So it saves bytes, the cheap part, and adds a device pass.
- Whole layers of experts on GPU0's free memory remove bytes **and** hops for those layers. About 0.8 GiB per
  layer [G from the pin sizes], so roughly 10-13 more layers fit: n-cpu-moe 42 -> ~30.
- Settling run: step S1.1 below (flags only).

## 3. Stage 0: measurements we can trust, and the page-cache fix (Flash-Next)

**Gate G0:** four identical runs of the Flash-Next default under C1 (one of them right after a 27B run) agree
within 3 % on short and @4K, with zero major faults in the measured windows and MemAvailable >= 18 GB throughout.

| # | Item | Problem solved | Gain + evidence | Cost | Source, licence | Needs |
|---|---|---|---|---|---|---|
| S0.1 | `rust/cachectl` (lib + bin): mincore residency per tensor class, major-fault delta, `fadvise(DONTNEED)` on ranges, ranked pre-warm | We cannot see or set the cache state | Enables rule 3; no speed gain | S | ours; ideas from vmtouch (BSD) and the li62 moeio rows | - |
| S0.2 | Harness: `ae iter-abab` (4 runs, paired verdict) and `learn()` two-run confirmation | One-off runs get promoted | Stops false keeps | S | ours | - |
| S0.3 | Load hygiene (<= 40 lines of C++ calling cachectl): no `MAP_POPULATE` on expert maps (li62 moeio row 4); after a tensor is uploaded to a GPU, drop its file pages (dense weights, GPU experts, pinned hot experts) | ~16-28 GiB of dead page cache competes with the CPU experts | Frees RAM for the experts [G] | S | ours | S0.1 |
| S0.4 | **RAM expert cache**: lock the CPU experts in rank order (`MADV_POPULATE_READ` + `mlock` on their mmap ranges) up to budget = MemAvailable - 18 GB - 4 GB margin; the unlocked tail stays on plain mmap | The 35 % swing; evictions mid-run | Pins speed at the warm end (19.3 vs 14.3 @4K [M]); locked pages leave MemAvailable, so the 18 GB watchdog stays honest | S-M | ours (Rust policy, reuses the hot-experts ranking); needs `--ulimit memlock` on the container | S0.1, S0.5 |
| S0.5 | Sizing table from the GGUF header (no GPU): CPU-expert bytes, bytes per expert, route coverage vs bytes | Budget is a guess today | Tells us if GPU experts + locked RAM cover ~all routes | S | ours (`ae/model.py`, hot.tsv) | - |

If S0.4 misses G0, try in this order: (a) upstream `--mlock`/direct-I/O load flags if our fork has them (li62
moeio rows), (b) an explicit anonymous cache filled by O_DIRECT reads (the InferSSD reader, already in the tree;
this is S5.1 pulled forward). Do not use `--no-mmap` for the whole file: it copies every CPU expert into anonymous
memory and breaks the 18 GB rule.

## 4. Stage 1: Flash-Next, fewer CPU hops and fewer CPU bytes

**Gate G1:** >= +15 % @4K over the C1 re-baselined default, both ABAB pairs, short and prefill not worse than
-3 %, head on, smoke >= 8/10, G2 pass.

| # | Item | Problem solved | Gain + evidence | Cost | Source, licence | Needs |
|---|---|---|---|---|---|---|
| S1.1 | Whole-layer expert residency on the free VRAM (`-ot` patterns or a lower `--n-cpu-moe` with the expert layers placed on GPU0); reserve the MTP draft context first | Idle VRAM; 2 hops per CPU layer | +10-25 % [G, Note B] | flags | llama.cpp (MIT) | G0 |
| S1.2 | hotx verdict under C1 (045f-i, then repeat on top of S1.1's layout) | Is the pin real | unknown; 0 to +15 % [G] | 0 (built) | PowerInfer idea (MIT), ours | G0 |
| S1.3 | Per-layer time profile: GPU dense, hand-off, CPU experts, at 1 and 3 rows | We optimise bytes without knowing the hop cost | Decides S1.4-S1.7 | S | ours | - |
| S1.4 | One placement policy in Rust (extend `hot-experts`): per layer choose full-GPU / split (pin) / CPU, then the RAM lock order, then the tail; create the pin after the draft context (removes the 4.2 GiB margin) | Three hand-set budgets | Best of S1.1 + S1.2; frees ~2 GiB more [G] | M | PowerInfer `solver.py` formulation (MIT), deepinfer EPLB counts (Apache-2.0), ours | S1.1-S1.3 |
| S1.5 | Confidence-scheduled draft length (`--spec-draft-p-min`, 046b) | Wasted verify rows at acceptance 0.6; each row re-reads CPU experts | +3-8 % [G] | flags | deepinfer DSpark idea = existing llama.cpp flag | G0 |
| S1.6 | Overlap the GPU hot pass with the CPU cold pass of a layer (submit the device pass, compute the CPU pass, then join) | The two passes run in series | up to the smaller of the two per layer [G]; only if S1.3 shows they are comparable | M (sched wiring) | KTransformers Expert Deferral and NEO pipelining ideas (Apache-2.0); deepinfer minimax objective | S1.2 kept |
| S1.7 | Device-side MoE scheduler + grouped GEMM (#29245, #30156) | Blocking host wait inside `MUL_MAT_ID` for GPU experts | Prefill +23 % to 2x TTFT [U, B60]; decode flat until more experts sit on the GPU | M-L port | llama.cpp upstream (MIT) | S1.4 |
| S1.8 | Online windowed re-rank of the hot set | Static ranking from one trace | 0 to +5 % [G]; first a no-GPU drift test on two traces, plus a fresh IQ3_XXS QA trace | M | deepinfer EPLB signal (Apache-2.0) | S1.4 |

## 5. Stage 2: 27B, exchange without queue drains, then cheap verify rows

**Gate G2s:** >= 26 t/s @4K (+20 % over 21.6), head on, smoke >= 9/10, G2 pass; AB-BA is enough (no page cache).
Stretch after S2.4: 30 t/s. The 2.6x estimate should be treated as withdrawn until S2.0 says otherwise.

| # | Item | Problem solved | Gain + evidence | Cost | Source, licence | Needs |
|---|---|---|---|---|---|---|
| S2.0 | Ceiling run (null exchange, timing only) and the B50 row-cost curve (target pass ms at 1, 2, 3, 4, 6 rows) | We do not know how much the exchange or the rows can give | Decides S2.1 vs S2.3 effort | S | ours; Strata `batch_plan.hpp` idea (MIT) | - |
| S2.1 | Non-draining exchange (b50-link, in flight). Recommended shape: the step-2a relay with a decode-only slot arena at least as large as the exchanges per pass (~192 slots, ~170 MB pinned), and the legacy path for messages >= 1 MB (prefill) | Queue drains serialise launches behind each sum | +10-20 % [G, Note A] | in progress | Strata/sFNX ring3 and llama.cpp CUDA `allreduce.cu` (MIT), oneCCL Rt64 and vLLM/SGLang/TRT-LLM barrier shapes as references (Apache-2.0) | S2.0 |
| S2.2 | `blk.64` (MTP block) on GPU0 via `-ot`; 3-value fp16 words in the exchange | Draft-step sums; exchange bytes | <= 5 % each [G / U] | flags; S | llama.cpp; sFNX (MIT) | S2.1 |
| S2.3 | Wide mat-vec for verify windows (#31528 or its successor; read why it was closed first) | Each extra verify row costs ~18 % of a pass | n=2 1.58x, n=8 1.9x on the kernel [U, SYCL]; pass at 3 rows -10 to -15 % [G] | M port | llama.cpp PR (MIT) | S2.0 |
| S2.4 | Draft length policy after S2.1/S2.3: re-sweep n = 2/3/5 with p-min (046a), then the adaptive state machine (#27210) as Rust policy if p-min pays | Row costs changed, so n=2 may no longer be best | +5-10 % [G] | flags; S-M | deepinfer DSpark idea; llama.cpp PR (MIT) | S2.3 |
| S2.5 | Fewer launches: fused ADD + RMS_NORM + MUL (#31753); FA tile re-sweep (#31968); KV-only MTP catch-up graph (#31750); 1-D `block_load` check in mmvq | 4,556 launches per pass; catch-up work; narrow loads | +3 % [U], +5-10 % at depth [U, B70], -2 %, unknown | S-M each | llama.cpp PRs (MIT), llm-scaler (Apache-2.0), TRT-LLM "allreduce fusion" idea | S2.1 |

## 6. Stage 3: drafts that cost no weights (both models, repeats and edits)

**Gate G3:** on a new repeat/edit probe (reported beside ae-speed v1, never instead of it) >= +20 % decode with
the ae-speed v1 headline not worse than -3 %; smoke and G2 unchanged.

| # | Item | Gain + evidence | Cost | Source, licence |
|---|---|---|---|---|
| S3.1 | Measure the in-tree n-gram drafters (`ngram-mod`, `ngram-cache`) on a code-edit prompt; check the #31161 out-of-bounds guard first | Bounds what S3.2 can add | flags; S | llama.cpp (MIT) |
| S3.2 | Suffix-automaton drafter stacked with MTP (Rust policy) only if S3.1 acceptance is high | +30 % on repeats, 27B only [G]; on Flash-Next rows cost CPU experts | M | SuffixDecoding / vLLM `suffix` (Apache-2.0) |

## 7. Stage 4: TTFT, prefix reuse and context (KV offload before KV quantisation)

Not on the decode gate. **Gate G4:** warm TTFT targets per item; decode unchanged within 3 %.

| # | Item | State / gain | Cost | Source, licence |
|---|---|---|---|---|
| S4.1 | Router defaults: `--cache-ram` with a cap inside the 18 GB rule; slot save/restore for known long prompts | measured: 20-30x warm TTFT [M] | config | llama.cpp (MIT); oMLX options 1-2 |
| S4.2 | 27B context: all f16 KV on the cards up to ~200K. Beyond that move DeltaNet weight layers to RAM (`-ngl`) before any KV leaves the cards | 2.55 ms per CPU layer per pass [M]; no code | flags | WORK-SPLITS.md |
| S4.3 | GQA-aware CPU attention loop (~100 lines) + per-layer KV placement knob, only if > 200K is asked for | 21 -> ~4 ms per layer at 32K [G] | S-M | ours; NEO idea (Apache-2.0) |
| S4.4 | Flash-Next KV in RAM with a host-side sparse (QSA) gather | ~1.9 ms per row at any length; frees ~3 GiB VRAM at 128K for experts [G] | M-L, new code | ours |
| S4.5 | Block-hash SSD KV sidecar in Rust (256-token chain, LRU, signature) | only when several sessions share a prefix and diverge late; not needed now [M: S4.1 covers today's need] | L | oMLX, vLLM, LMCache designs (Apache-2.0) |
| S4.6 | Grouped XMX GEMM for prefill (arrives with S1.7); oneDNN / sycl-tla repack only if prefill becomes a goal | prefill only | M-L | llama.cpp (MIT), oneDNN (Apache-2.0), sycl-tla (BSD-3) |

## 8. Stage 5: one storage layer, and Qwen4 readiness

**Gate G5:** on a model larger than RAM + VRAM (Phase 2, owner's go), the n-cpu-moe compute path on the unified
expert store matches or beats the SSD sink under C1; then the sink's separate CPU compute path is removed.

| # | Item | Why | Cost | Source, licence |
|---|---|---|---|---|
| S5.1 | Expert store with three tiers behind one Rust policy: GPU (full layers + pin), locked RAM, NVMe tail via O_DIRECT reads (pread pool, 4.0-4.3 GB/s [M]) | Two compute paths exist today only because storage differs; one path keeps GPU-batched prefill (195 vs 50 t/s [M]) | M-L | InferSSD reader and expert pack (Apache-2.0), SmallThinker bundle layout (MIT) |
| S5.2 | Planner terms learned per box in `rules.json`: hop cost, per-row verify cost, cache residency, exchange cost | A new model (Qwen4) gets a plan from its header plus three calibration runs | S-M | crit method (Apache-2.0), ours |
| S5.3 | Pipeline windows for layer split (GPU0 starts the next verify window while GPU1 finishes) | +17-23 % on Flash-Next on Strata, 2x B65 [U]; small for us until the CPU share shrinks [G] | M | Strata `pipeline_auto.hpp` (MIT) |
| S5.4 | Zero-overhead scheduling (prepare step n+1 from draft tokens) | small at batch 1 [G]; after S2.1 | M | deepinfer `zos` (Apache-2.0) |
| S5.5 | TEAL probe (dump matmul input magnitudes, one ~2-min 27B run) | go only if 3-row union sparsity >= 35 %; then an input-major requant (a download decision) | S probe, L port | TEAL (MIT) |

## 9. Every listed source: what we take, and what we do not

| Source (licence) | Take | Do not take |
|---|---|---|
| deepinfer (Apache-2.0; li60/61) | confidence-scheduled drafts (S1.5, S2.4), windowed expert counts (S1.8), minimax idea (S1.6), zos (S5.4), seeded sampler only if sampling evals need it | FlashMLA, DeepGEMM, DeepEP, TileKernels (NVIDIA/Ascend only; no MLA in Qwen3.8); EPLB replicas (need EP >= 2); SWA replay (no SWA layers; Phase 2) |
| InferSSD (Apache-2.0) | reader, expert pack, RAM cache as the store's tail tier (S5.1); sink stays for > RAM models | its CPU compute path as the IQ3_XXS default (slower, [M]) |
| Strata / sFNX (MIT) | ring3 tagging, row-cost model, pipeline windows, doorbell atomics lesson | new GPU time on the Strata path; the sFNX 27B engine wholesale (CUDA, Q8 only); XeStrata code (LGPL) |
| llama.cpp upstream (MIT) | #31528, #29245 + #30156, #31750, #27210, #31161, direct-I/O and mlock flags | SYCL graph replay (no gain, crashes with MTP [M/U]); #32058 already covered by our exchange work |
| SGLang (Apache-2.0) | size-based exchange choice as policy; radix prefix tree only as a later design for S4.5 | the runtime (Python, CUDA) |
| vLLM + vllm-xpu-kernels (Apache-2.0) | barrier shapes (reference), `gdn_attn` only if DeltaNet shows in the S2.0 profile, grouped GEMM with S1.7 | custom_all_reduce IPC (no peer access [M]); paged attention (no gain at 1-3 sessions) |
| TensorRT-LLM (Apache-2.0) | ideas: allreduce + residual + norm fusion (S2.5), Lamport sentinel as reference | all code (NVLink) |
| IPEX-LLM, OpenVINO GenAI (Apache-2.0) | nothing now (see li62 intel rows) | IPEX-LLM is archived and its low-bit kernels are binary; OpenVINO would be a second runtime with OpenCL kernels |
| KTransformers (Apache-2.0) | per-expert placement and deferral ideas (S1.4, S1.6); fused-expert XMX kernel as a reference for a later GGUF kernel | AMX kernels (no AMX here); GPTQ-int4 format |
| PowerInfer, TEAL, CATS (MIT) | hot/cold merge pattern (hotx), solver formulation (S1.4), TEAL probe (S5.5) | predictor, sparse kernels; R-Sparse (no licence) |
| LMCache, Mooncake (Apache-2.0) | chunk-hash design for S4.5 | CacheBlend (approximate, changes output), RDMA pool (one host) |
| oMLX (Apache-2.0) | options 1-2 done; block-hash sidecar design (S4.5) | MLX paged blocks, Metal specifics |
| li62 Haiku findings | see section 10 | - |

## 10. li62 Haiku rows folded in (PORT-CANDIDATES.md, three li62 sections; all gains [U] or [G])

| Finding | Where it goes | Verdict |
|---|---|---|
| moeio 1: fadvise DONTNEED + fixed warm read + residency log (vmtouch idea, BSD-3) | S0.1, protocol C1 | take; same design, confirmed no sudo needed |
| moeio 4: `MAP_POPULATE` at load reads the whole 76 GB map (`llama-mmap.cpp:493`); upstream #28055, #24156 | **S0.3, do first**: no populate for expert maps, drop dormant source pages | take (S); likely a direct cause of the swing [G] |
| moeio 2-3: CPU experts from an anonymous RAM cache (InferSSD sink cache, or the victim cache of closed PR #31469 `--moe-direct-io`, MIT: 1.6 -> 16-22 t/s on a 12 GB card [U]) | S0.4 fallback (b), then S5.1 | take the victim-cache and drop logic as the design; not its CUDA parts. Our tree already has O_DIRECT and WILLNEED/RANDOM/DONTNEED helpers (`engine/inferssd/.../llama-mmap.cpp:193, 478-556`): reuse them |
| moeio 5, 7: `llama_moe_cache` without host syncs (#32076, ~10 % on CUDA [U]); `GGML_SYCL_MMID_SMALL_BATCH` for MTP verify (closed #31856, Panther Lake, 12 -> 27 t/s unsplit [U]) | S1.7 reading list; S1.3 decides | read both before porting #29245; the small-batch MMID path is the MoE twin of S2.3 |
| moeio 6: MoE-Infinity score with layer decay (Apache-2.0) | S1.8 | fold into the re-rank score if the drift test passes |
| moeio 8-13: #25294 SSD streaming (prefill), io_uring (+5 %, seccomp-blocked), ProMoE and AdapMoE (no licence), HOBBIT (no code; needs a second quant = download), Pre-gated MoE | - | not now |
| intel 3: fused ADD + RMS_NORM + MUL (#31753, 262 lines; +3.4 % on a Qwen3.8-27B quant [U]) | S2.5 (this is the concrete port for "fewer launches") | take (S-M) after S2.1 |
| intel 1: FP16 flash-attention tile table (#31968; +7.8 % at 16K depth on B70 [U]) | S2.5 | take as a re-sweep on G21 (S); helps @4K and deeper, not short |
| intel 4: IQ3 reorder for GPU-resident experts (IQ4 reorder is open #31998, 1.2-4.5x on the kernel [U]) | before S1.1 is judged | check first: REPORT lists the Q4_0/IQ3 MoE reorder as done; if IQ3 experts on the GPU run unreordered, S1.1 and the pin are undervalued |
| intel 5: OpenVINO multi-row paged attention reads KV once per verify window (Apache-2.0) | S2.0 profile | check whether `fattn-dpas` re-reads KV per row; port only if it does and context is long |
| intel 2: pinned-staging expert reads | S5.1 | same as moeio 2-3 |
| intel 6-10: large-GRF FA (prefill, global build flag), INT4 KV (quantisation: last by rule), SLM-free grouped GEMM #31428 (prefill, with S1.7) | S4.6 / - | prefill only or against the KV rule |
| engines 7: llamafile IQK AVX2 IQ3_XXS MoE kernel (Apache-2.0) vs our tiled path | S1.3 | CPU micro-benchmark at n = 1-4 columns (no GPU); port only if faster |
| engines 1: Sequoia tree planner | - | no: no licence, and it needs tree verify (blocked by DeltaNet state) |
| engines 2-6, 10-11: Quest, ShadowKV, SnapKV, InfiniGen, MagicPIG, H2O, StreamingLLM | after S4.4 at the earliest | no in Phase 1: they pay only above ~64K with KV in RAM, most are lossy (treat as quantisation), and the CPU is already busy |
| engines 8-9, 12-14: Hydra, ReDrafter (training), FlexGen (batch), FlashInfer, MLC-LLM (not portable) | - | no |

## 11. What NOT to do, and why

- **No device-side spin ring over shared host memory, no peer push, no IPC all-reduce** on this pair: no peer
  access, and the probe's spins are slower than the 26 us host path [M]. No cross-device event waits (driver abort
  [M]). No 15 GB pinned ring for prefill. Build one exchange protocol, not two.
- **No more Flash-Next claims from single runs**, and no comparison against a run that followed another model.
- **No KV quantisation, eviction or lossy KV compression** (H2O, SnapKV, StreamingLLM class) before every offload
  option is used; none is needed in Phase 1. No `-nkvo`.
- **No new drafter weights** now: DFlash2 failed here [M]; EAGLE-4 has a custom licence; Medusa and EAGLE need
  training runs; tree verification needs per-branch DeltaNet state.
- **No second runtime** (vLLM, SGLang, OpenVINO, Strata path) beside the one build; no Python in the hot path.
- **No kernel ports before a profile says the kernel is the cost** (gdn_attn, XMX expert GEMM: XeStrata measured
  it 11-15 % slower than dequant + oneMKL on BMG [U]).
- **No activation-sparsity port** until the S5.5 probe passes; no PowerInfer predictor.
- **No licence-unclear code**: XeStrata (LGPL), R-Sparse (none), EAGLE-4 weights (custom).
- **No downloads, no model swaps, nothing 09:00-09:30Z, one model on the GPUs.**

## 12. First 5 steps for Opus (in order, each with its exact gate)

1. **S0.1 + S0.2 + S0.5 (no GPU to build).** `rust/cachectl`, `ae iter-abab`, `learn()` two-run rule, sizing
   table. Gate: unit tests pass; a C1 run record of the current default shows residency, major faults and
   MemAvailable; the sizing table states how many CPU-expert bytes exist and what the lock budget covers.
2. **S0.3 + S0.4, then G0.** Gate G0 exactly: AAAA on the Flash-Next default, one run directly after a 27B run,
   all four within 3 % on short and @4K, zero major faults in the measured windows, MemAvailable >= 18 GB,
   smoke 8/10, G2 pass. Then re-baseline our default and stock under C1; those become the reference numbers.
3. **S1.1 with S1.2 (ABAB, flags only).** A = C1 default (n-cpu-moe 42); B = whole-layer experts in the free
   VRAM with the draft context reserved first; then B vs B + pin. Gate to keep: both pairs >= +10 % @4K, short
   and prefill >= -3 %, smoke >= 8/10, G2 pass, no allocation errors in the log. Stage gate G1 = +15 %.
4. **S2.0 (two short 27B runs; ask b50-link for the null-exchange one).** Gate is a decision, written to
   ITERATIONS: if 86 ms minus the null-exchange pass is >= 15 ms, S2.1 stays the top 27B item with target
   >= 26 t/s @4K; if it is < 8 ms, cap S2.1 at the simple decode-only relay and move effort to S2.3. Also record
   the row-cost curve (ms per extra row).
5. **S2.3 (wide verify rows), or S2.1's landing if step 4 says so.** Gate: 27B target pass at 3 rows <= 1.25x
   the 1-row pass, and @4K >= +8 % in AB-BA with the head on, smoke >= 9/10, G2 pass, MTP text identical with
   and without logprobs.

After each step I evaluate the run records against the gate before the next one starts.
