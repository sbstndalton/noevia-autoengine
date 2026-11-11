# Adapting Strata's tiered-expert technique to other MoE models on ms02

Status: feasibility study and design only. No GPU runs were made. Written 2026-11-10 against Strata `dbb2d168`
(read-only checkout at `~/noevia-work/strata/Strata`) and the llama.cpp builds on ms02. Every throughput figure
below is an **estimate** from a bandwidth model, not a measurement; section 5 lists what to measure first.

## 0. The finding that changes the question

The llama.cpp binary in the running `noevia-inference-llama-1` container (build 11610, commit `091b6a7fc`,
Vulkan) already has an adaptive expert cache:

```
--moe-cache-mib N   GPU cache size in MiB for the MoE experts kept in the CPU. with multiple GPUs,
                    it is split among them like the layers (--tensor-split) (default: 0, disabled)
```

Web reports (data, unverified against GitHub) say an earlier "hot experts" PR,
[#26563](https://github.com/ggml-org/llama.cpp/pull/26563), was CUDA-only and decode-only. They also say a later
PR, #29887, was merged with `--moe-cache-mib`, an LRU or heat-based VRAM store and a `--moe-cache-cpu-share`
miss split, plus `docs/moe-cache.md` and a tuning script
([release note b12191](https://newreleases.io/project/github/ggml-org/llama.cpp/release/b12191),
[DEV write-up](https://dev.to/breachprotocol/a-llamacpp-patch-learns-which-experts-to-keep-in-vram-while-you-type-374n),
[developersdigest](https://www.developersdigest.tech/blog/llama-cpp-moe-offload-n-cpu-moe-vs-moe-cache-2026)).
**I could not confirm whether the SYCL backend implements it.** One write-up reads it as generic scheduler code,
while #26563 was CUDA-only. That single question decides most of this document, so it is measurement M0.

## 1. How model-specific is Strata?

Short answer: **very.** Strata is one hand-fused engine for one architecture, and its "generic" parts sit
behind interfaces shaped by that architecture. It has no architecture-plugin boundary. The precedent for a
second family was a **second engine**.

### Evidence

| Area | Where | Generic? |
|---|---|---|
| Family registry | `include/strata/artifact/model_family.hpp:15-24` (enum: `Qwen4Exp`, `Qwen35Moe` only); `:52` `model_family_runs()` returns true **only for Qwen4Exp**; `:55-62` refusal text says the SYCL build runs nothing else | No |
| Geometry | `include/strata/core/geometry.hpp:22-62`: one struct holding GDN (`ssm_*`), QSA indexer (`idx_*`), hyper-connections (`hc`, `hc_lr`), MoE dims. Kernels fix these **at compile time** (`kCompiledGeometry`, picked with `-DSTRATA_GEOMETRY`, `geometries/{flash_next,q4_*}.hpp`). Only `n_expert`/top-k are runtime values (`family_layout.hpp` header comment) | Shape-parametric within the qwen4exp layer pattern only |
| Layer | `include/strata/core/layer.hpp:1-40`: "one GDN LAYER"; the order of operations is `ref/gdn.py` verbatim, with qwen4exp's sigmoid gate (qwen3.5 used SiLU); per-tensor activation formats (Q8_K vs BF16) fixed by contract | No |
| Router | `src/core/layer.cpp:418`: softmax over all experts, stable argsort, gather, renormalise. That is Qwen-style. gpt-oss (top-k then softmax, with biases), GLM/DeepSeek (sigmoid + bias-corrected group routing) and Mixtral differ | No (small to generalise) |
| Expert-source contract | `include/strata/core/expert_source.hpp:~18-24`, clause 3: "THE KERNEL'S GEOMETRY IS FIXED BY THE ARTIFACT (H = 2560, FF = 640, BLOB = 1,382,400)". A different width is refused | Interface generic in spirit, constants fixed |
| Expert cache | `include/strata/core/expert_cache.hpp:86-217` (`ExpertCache`: `open_sized`, `admit`, `fill_slot*`, `shrink/grow`, `(layer,expert)->slot`); profile I/O `:40-75` (`STRP` format, `tools/make_profile.py`) | **Yes**: keyed by (layer, expert, blob bytes) and nothing else. The most reusable part |
| Adaptive policy | `sycl/src/program/generate.cpp:673` (`adapt_decay=0.7`), `:1988-2092` (`--adapt-every`, `--adapt-swaps`, `--adapt-decay`) | Policy generic; it lives inside a 13.9k-line program file (`src/program/generate.cpp` has 21.6k) |
| CPU expert kernels | `src/kernels/cpu/{pool.cpp, iq_avx2.cpp, q2_avx2.cpp, nvfp4_*, tq_*}`, `include/strata/kernels/cpu/expert_layout.hpp:3-37` (fixed `BLOB` for Q2_0 packs; per-layer sizes for "native" packs) | Pool and threading generic; kernels assume SwiGLU, the 2560/640 shapes and Strata's blob layout. No MXFP4, no gated-SwiGLU-with-clamp (gpt-oss), no expert biases |
| Pack format | `tools/{iq_pack.py, strata_pack.py, pack_layer.py, make_profile.py}` | Generic idea (per-expert contiguous blobs), qwen4exp tensor names |
| Server | `serve/server.py` and friends (OpenAI and Anthropic compatible, MCP, telemetry) | Generic, but templates and tests are Qwen/DeepSeek-specific |
| Model-specific heavy parts | GDN kernels (`gdn_*`), QSA sparse attention (`qsa_*`), PLE n-gram table (`ple_*`, `src/ngram`), gated residual / hyper-connections (`gr_*`, `fused_gr`), MTP (`src/core/mtp.cpp`, 2k lines; **not built for SYCL**: `docs/INTEL_ARC.md` "The draft layer (MTP) is not built for Intel cards") | No |
| Other engines | `src/qwen35/` (Qwen3.6, own CUDA engine `q36_engine.cu`), `src/dsv41/` (DeepSeek V4.1, ~34k lines, own engine), `src/split/` (sFNX-derived). **None are in `sycl/`**. On Intel only Qwen3.8-Flash-Next runs | One engine per family |

### What adding one plain-transformer MoE (gpt-oss / GLM-Air / Mixtral) would take, on SYCL

Following the qwen35 precedent, you would write a new engine path, not a new plugin:

| Work item | Files | Person-days (one engineer who already knows the code base) |
|---|---|---|
| Family enum, arch guard, geometry reader, layout table | `model_family.hpp`, `family_layout.hpp`, `gguf_reader`, tests | 2-3 |
| New compile-time geometry header, or real runtime shapes (removing `static_assert`s) | `geometries/*.hpp`, every kernel that pins N/FF | 3-8 |
| Layer: GQA attention with RoPE variants, sliding window and attention sinks (gpt-oss), QK-norm/bias (GLM), plain pre-norm residual; KV cache for that layout | new `sycl/src/core/<arch>_layer.cpp`, `sycl/src/kernels/cuda/*.dp.cpp` | 8-15 |
| Router variants (top-k-then-softmax, sigmoid + e_score_correction_bias, group-limited routing) | `layer.cpp` router, `router_*` parity | 2-4 |
| Expert math: MXFP4 or Q4_K/Q3_K expert GEMV on GPU (SYCL) and CPU (AVX2), gpt-oss clamped SwiGLU with biases, shared expert (GLM) | `sycl/src/kernels`, `src/kernels/cpu/*_avx2.cpp`, `expert_layout.hpp` | 8-15 |
| Pack and profile tools for the new tensor names | `tools/iq_pack.py`, `make_profile.py` | 2-3 |
| Prefill path (the batched grouped expert kernels are qwen4exp-shaped) | `sycl/src/prefill/*` | 5-10 |
| Session, program and server wiring, chat template, tool-call parser | `generate.cpp`, `session.cpp`, `serve/` | 3-5 |
| Parity harness vs llama.cpp and a reference (logits, KL), soak | `tests/`, `ref/` | 4-6 |
| **Total for the first new arch** | | **~37-69 person-days (about 2-3 months)** |
| Each further arch that reuses the new plain-transformer path | | ~10-20 |

That is before speculation: no MTP for these models, so you would need n-gram or draft-model speculation. Upstream
churn also matters. The tree moves fast (21k-line program files, per-GPU defaults in `src/core/arch_defaults.cpp`),
and a private fork for new architectures would need ongoing rebasing.

**Honest verdict:** reusable pieces exist (ExpertCache, the profile format, the CPU pool, the adapt policy). But
Strata's speed comes from per-model fused kernels, and replicating those per model is exactly the work llama.cpp
already does for 100+ architectures.

## 2. Alternative: the generic technique inside llama.cpp

### What llama.cpp already has

- Static placement: `-ot/--override-tensor`
  ([PR #11397](https://github.com/ggml-org/llama.cpp/pull/11397)), `--cpu-moe` and `--n-cpu-moe N`
  ([PR #15077](https://github.com/ggml-org/llama.cpp/pull/15077)), and `--fit` and `llama-fit-params` (present in
  build 11610).
- The scheduler's op offload: with large batches (prefill), weights of CPU-placed `MUL_MAT_ID` are streamed to the
  GPU (`ggml_backend_sched` `offload_op`, `--no-op-offload`). This is the "stream next layer's experts during
  prefill" half of Strata.
- **The adaptive cache `--moe-cache-mib`** (section 0): a VRAM cache of CPU-resident experts with
  `--moe-cache-cpu-share` for the miss split. Backend coverage on SYCL is unknown.
- Related work elsewhere: [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) (fused MoE `-fmoe`, run-time
  repack, better CPU MoE kernels, mostly CUDA/CPU), and [KTransformers](https://github.com/kvcache-ai/ktransformers)
  (CPU experts with AMX/AVX-512, expert deferral, CUDA only). Neither targets SYCL. Research:
  [ProMoE](https://arxiv.org/abs/2410.22134) (proactive caching/prefetch).

### Where the hooks go (if SYCL lacks the cache, or to add Strata's extras)

1. **`ggml_mul_mat_id` split:** a graph-level rewrite in `src/llama-graph.cpp` (`build_moe_ffn`) or a scheduler pass
   that turns one `MUL_MAT_ID` over CPU-resident `ffn_{gate,up,down}_exps` into a GPU `MUL_MAT_ID` over the cache
   slots (ids remapped through a residency table) plus a CPU `MUL_MAT_ID` over the misses, followed by an add. This
   is the hit/miss split Strata does in its verify window. The SYCL backend needs `MUL_MAT_ID` with an id-remap or
   masked-ids variant (`ggml/src/ggml-sycl/ggml-sycl.cpp`, `ggml_sycl_mul_mat_id`).
2. **Concurrency:** today the scheduler runs CPU and GPU splits serially per layer. Strata's main win (CPU computing
   misses while the GPU computes hits) needs the two splits launched concurrently with a join. That is the hardest
   and most invasive upstream change, in `ggml/src/ggml-backend.cpp` (`ggml_backend_sched_compute_splits`).
3. **Adaptation:** routing counts read back from the router's top-k ids (a small device-to-host copy per layer, or
   a counter kernel), decayed, with N swaps every K tokens via async H2D copies on a second SYCL queue. This is the
   `--adapt-*` policy. It lives in `llama-context` or a backend-agnostic `moe-cache` module.
4. **Prefetch:** next-layer predicted experts (router of layer L+1 applied to layer L's hidden state, or the last
   token's set) copied during attention. This is optional; Strata's own data shows the cache hit rate matters more
   than prefetch at decode.

Licence: llama.cpp is MIT and Strata is MIT, so porting ideas or code is fine with attribution. Upstream-ability:
items 1 and 3 are clearly upstreamable (they mirror the merged cache design). Item 2 touches the scheduler core;
expect long review. Effort if SYCL support is missing: **10-20 person-days** for items 1 and 3 on SYCL (reusing the
existing cache's generic code), plus **15-30** for item 2. Risks: SYCL `MUL_MAT_ID` is reported slower than Vulkan
for MoE ([discussion #19674](https://github.com/ggml-org/llama.cpp/discussions/19674)); a Vulkan build may beat a
SYCL build outright on these cards, so measure both. Two-card layer split doubles the per-layer synchronisation.

## 3. Option 3: Strata + llama.cpp behind llama-swap

Strata ships its own guide (`docs/LLAMA_SWAP.md`). What it keeps: Strata's tuned speed for Qwen3.8-Flash-Next
(about 30-66 tok/s decode on Arc per `docs/INTEL.md:177-216` and the runs in `~/noevia-work/strata/runs`), at zero
engineering cost. What it loses compared with options 1 and 2:

- Every other MoE gets only llama.cpp's offload, static or `--moe-cache-mib` if it works.
- There are two engines to operate: different flags, metrics, failure modes, chat-template and tool-call
  behaviour, and a model switch costs a full reload. The inference budget allows one model at a time anyway, so
  that cost is small.
- On SYCL, Strata runs exactly one family. Qwen3.6 and DeepSeek V4.1 are CUDA/HIP only
  (`model_family.hpp:52-62`, `docs/INTEL.md:11`).

Nothing is lost for model quality. This is the cheapest option and it is reversible.

## 4. Expected payoff on ms02

### Assumptions (all to be measured)

- About 26 GB of the 32 GB VRAM usable for weights and caches after runtime, compute buffers and a modest KV
  (8-16K context). About 45 GB RAM usable.
- GPU effective GEMV bandwidth about 180 GB/s per B50 (80% of 224). The two cards work **serially** in a layer
  split, so per-token GPU time is total GPU bytes / 180 GB/s.
- CPU: Core Ultra 9 285HX, **AVX2 only (no AVX-512)**, dual-channel DDR5. Assume 45-55 GB/s effective for expert
  GEMV (to be measured, M1).
- Hit rate h at resident fraction f: Strata measured **h = 0.645 at f = 0.167** for 512-expert top-10 routing
  (`expert_cache.hpp:10-12`, held-out k-fold). Fine-grained 256-512-expert models are assumed similarly skewed. For
  128-expert models assume h ≈ 1.4-1.6 × f. For 8-expert Mixtral assume h ≈ f (near-uniform routing).
- Static `--n-cpu-moe` gives h = f by construction, with no CPU/GPU overlap. A cache with overlap costs about
  max(CPU miss time, GPU time) per layer. Without overlap (llama.cpp cache today, probably) it costs the sum.
- The theoretical figures exclude per-layer sync, kernel inefficiency and sampling. In practice expect about
  50-65% of the bandwidth bound. The "realistic" column applies 0.55.

| Model (quant, size) | Fits? | Experts resident f | h (assumed) | Static offload, realistic | Cache, no overlap | Cache + overlap (Strata-style) | Verdict |
|---|---|---|---|---|---|---|---|
| gemma-4 26B-A4B (Q4, ~16 GB) | In VRAM | 1.0 | 1.0 | already full-GPU | same | same | **No gain** |
| Qwen3.6-35B-A3B (Q4, ~21 GB) | In VRAM | 1.0 | 1.0 | full-GPU | same | same | **No gain** (Q8 ~37 GB would gain modestly) |
| Qwen3.8-Flash-Next (IQ2_XS-IQ3_S, 39-55 GB) | Strata native | ~0.3-0.45 | ~0.75-0.85 | n/a (no llama.cpp support assumed) | n/a | 30-66 tok/s **measured** (MTP off on Intel) | Use Strata |
| Qwen3.5-122B-A10B-class (256 exp top-8, IQ3 ~48 GB) | RAM+VRAM | ~0.45 | ~0.8 | ~12-16 | ~18-24 | ~25-35 | **Best target**, but SYCL Strata cannot run it (qwen35moe family); llama.cpp cache it is |
| gpt-oss-120b (MXFP4, ~61 GB; ~1.9 GB routed bytes/token) | Experts 58 GB > 45 GB RAM: needs a **disjoint** cache (VRAM holds what RAM does not, cf. `docs/DISJOINT_EXPERT_CACHE.md`) or mmap paging | ~0.37 | ~0.55 | ~14-18 | ~17-22 | ~25-32 | Good gain, but RAM-tight; Strata's "all experts in RAM" rule does not fit |
| GLM-4.5/4.6-Air (Q3_K_M ~53 GB; ~3 GB routed/token) | RAM+VRAM | ~0.42 | ~0.6 | ~8-11 | ~10-13 | ~14-18 | Moderate gain |
| Qwen3-235B-A22B (IQ2_XXS ~62 GB; ~4 GB routed/token) | Barely; KV-limited | ~0.3 | ~0.45 | ~4-6 | ~5-7 | ~7-10 | Quality at 2 bpw poor; not worth it |
| Mixtral 8x7B (Q4 ~26 GB) | ~In VRAM | ~0.95 | ~0.95 | full-GPU | same | same | No gain; obsolete |
| Mixtral 8x22B (Q3 ~60 GB) | RAM+VRAM | ~0.4 | ~0.4 | ~5-7 | ~5-7 | ~7-9 | Little gain (uniform routing); obsolete |
| Future >32 GB fine-grained MoE | | | | | | | Gains scale with routing skew and expert count; the cache helps most for 256+ experts top-8+ |

Takeaways: the cache alone, without overlap, buys about +20-40%. Strata-style overlap roughly doubles the static
figure for skewed models. PCIe is not the bottleneck at decode: adaptation swaps of a few hundred MB/min are
negligible against about 25 GB/s per x8 link. The CPU's AVX2 bandwidth is the limit; it is measurement M1.

## 5. Recommendation and plan

### Ranking

1. **Option 3 now, plus llama.cpp's own `--moe-cache-mib`.** Strata for Qwen3.8-Flash-Next and llama.cpp
   (SYCL **or Vulkan**, whichever measures faster) for everything else behind llama-swap. It costs nearly nothing,
   and if `--moe-cache-mib` works on Intel, most of option 2 already exists.
2. **Option 2, extended upstream in llama.cpp:** add SYCL support for the cache if it is missing, then Strata's
   extras (heat-decay adaptation if absent, concurrent CPU/GPU miss compute). This benefits every architecture.
3. **Option 1 (new architectures in Strata): not recommended.** It means 2-3 months per first architecture plus a
   permanent fork, for gains that option 2 delivers model-agnostically. The one exception would be porting Strata's
   existing qwen35moe path to SYCL if a Qwen3.5/3.6-family model above 32 GB becomes the daily model. Even then,
   compare first with llama.cpp + cache.

### Milestones

- **M0 (0.5 day):** on the SYCL build 11804 and on a Vulkan build, check `--help` for `--moe-cache-mib` and read
  `docs/moe-cache.md` and the PR for its backend gating. Then run one synthetic-prompt decode on gpt-oss-120b or
  GLM-Air with `--n-cpu-moe` against `--moe-cache-mib`, outside 04:05-04:25, one model at a time, with the owner's
  per-run approval.
- **M1 (0.5 day, CPU only):** measure the CPU's real expert-GEMV bandwidth (llama-bench `-ngl 0` on a MoE, or
  `mbw`/`stream`). Every estimate in section 4 scales with it.
- **M2 (1-2 days):** a routing-skew trace per candidate (log top-k ids from llama.cpp with `GGML_SCHED` debug or an
  eval-callback tool) and h(f) curves from them, à la `tools/routing_kfold.py`. This decides which models are worth
  anything.
- **M3 (1 day):** llama-swap with Strata plus llama.cpp, health checks, and a one-model-at-a-time budget.
- **M4 (10-20 days, only if M0 shows no SYCL support):** the SYCL cache backend in llama.cpp, kept upstreamable.
- **M5 (15-30 days, only if M2 shows high skew and M1 shows the CPU is the bottleneck):** concurrent CPU/GPU miss
  compute in the scheduler.

### Tests

- **Parity:** greedy decode of fixed prompts must give token-identical output with the cache on and off. The cache
  is exact arithmetic on the same weights, but different kernels (GPU vs CPU dot products) may legitimately drift
  in the last bits, so also run:
- **KL:** `llama-perplexity --kl-divergence` against a full-precision (or full-GPU-resident) baseline logits file.
  Accept a mean KL change within noise (< 0.001) and a top-1 agreement change < 0.5%.
- **Perplexity** on a fixed text (wikitext-2 subset) and a small task suite (code and tool calls), cache on and off.
- **Performance:** median of 3-5 interleaved runs at decode lengths of 256 and 1024, prompts of 512 and 8K, with
  hit rate, swaps per minute, PCIe traffic and CPU time logged.
- **Soak:** 2 h of mixed traffic to catch cache-thrash and VRAM fragmentation; check that `--moe-cache-mib` plus KV
  growth never OOMs.

### Measure first

M0, then M1, then M2. If `--moe-cache-mib` works on SYCL or Vulkan and M1 shows at least 45 GB/s, option 3 plus
the cache is the stack. The remaining engineering question is then only whether CPU/GPU overlap (M5) is worth
upstreaming.

## Uncertainty

- The details of `--moe-cache-mib` (policy, overlap, backends) come from web summaries and `--help`, not from
  reading the code.
- Model sizes and parameter counts are from memory of the public configs. Check them against the GGUF files.
- No Strata or llama.cpp run was made for this study. The Strata Intel numbers are its own docs and the other
  engineer's logs.
