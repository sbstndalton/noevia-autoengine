# Noevia engine fork: what is in this tree, and where it came from

This is a private fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT, the `LICENSE` file at the root is
unchanged). It carries the engine changes the Noevia project needs for its inference host: two Intel Arc Pro B50 cards
running SYCL, with Vulkan as the second backend. Only changes that are ours, or borrowed with a licence that allows it, go
in. Everything else stays an outside binary or a reference.

Written 2026-11-13. Update this file in the same commit that adds, removes or re-pins anything listed below.

## Branches

| Branch | What it is |
| --- | --- |
| `master` | Mirror of upstream `ggml-org/llama.cpp` master. No changes of ours. |
| `noevia/main` | The working branch: the combo base `59945a57` (see below) plus the AE ports commit. Default branch. |
| `noevia/b50-combo` | The B50 combo base on its own, before the AE ports. |
| `noevia/b50-up-cb44fdb1` | The same B50 patches re-applied over upstream `cb44fdb1`. |
| `archive/inference-experiments` | The full history of the retired `noevia-inference-experiments` repo, kept as an archive. It holds two synthetic Python studies (expert tiering across asymmetric transfer paths; a backend-adapter contract), the B50 expansion benchmark scripts and results, and the b50-review-work files. No licence was granted on those files. |

## Changes carried on `noevia/main`, and their authors

Every row below is in the tree now (`git diff master...noevia/main` is 20 files, under `ggml/src/ggml-sycl/`, `src/`, `examples/sycl/`, `docs/backend/` and
`AE-PORTS.md`). Authors are the people who wrote the upstream pull request or commit; the code stays under llama.cpp's MIT licence.

| Change | Source | Author | Upstream state |
| --- | --- | --- | --- |
| SYCL grouped XMX GEMM without SLM staging, and the ESIMD grouped MoE GEMM commits that follow it (8x8x16 sub-group-8 shape, canonical weights, dequantising straight into the dpas operands) | [#31428](https://github.com/ggml-org/llama.cpp/pull/31428) | cwriter | open |
| `comm_exchange_fast()` V2, Intel leak stopgap, Xe2/B70 fix, fusion | [#32058](https://github.com/ggml-org/llama.cpp/pull/32058) | 92es | open |
| SYCL AOT build produced garbage output on models over 4 GB (`--aot` flag in the build script) | [#31873](https://github.com/ggml-org/llama.cpp/pull/31873) | arthw | merged upstream |
| No-XMX build support (`no-ssl` rename) | commit by arthw on the combo branch | arthw | not tracked |
| `xve_engines_per_core` for `bmg_g21` | our own one-line change | Noevia (B50 team) | ours only |
| Trimmed MTP draft output head (`LLAMA_MTP_DRAFT_VOCAB`; the MoE extension is ours) | [#31037](https://github.com/ggml-org/llama.cpp/pull/31037) | budiony | open |
| MTP graph reallocation fix on switching inputs (qwen35 only) | [#31415](https://github.com/ggml-org/llama.cpp/pull/31415) | o7si | open |
| Q4_0 and IQ3_S / IQ3_XXS MoE reorder decode GEMV (`GGML_SYCL_MOE_Q4_0_REORDER`, `GGML_SYCL_MOE_IQ_REORDER`) | ours, extending the existing reorder kernel family | Noevia (autoengine) | ours only |

Switches added by us default off. [AE-PORTS.md](AE-PORTS.md) has the files, switches, and what to check on the GPU for each
AE port. The AE ports have been compile-checked only; they have not run on a GPU.

## Projects read, and what each was used for

None of this is copied into the tree unless a row in the table above says so. Licences come from each repo's root `LICENSE`
(the engine team's pinned list is in `autoengine/research/sources.md` on MS02). A line saying "ideas only" means the licence
does not allow copying and nothing was copied.

**Engines and forks of llama.cpp**

- [wici-ai/inferssd](https://github.com/wici-ai/inferssd) (Apache-2.0). Streams experts from SSD. Built here with SYCL; its
  CUDA and SSD tiers do not apply to Arc. Read for the machine-profile file, the launch-time fit check and the cache and
  prefetch policy. Any file copied would keep its NOTICE and headers.
- [unslothai/llama.cpp](https://github.com/unslothai/llama.cpp) (MIT). Has a GPU-resident expert cache
  (`src/llama-moe-cache.*`, `--moe-cache-mib`), `--n-cpu-moe` and `--fit`. The best code to lift next; it is to be compared
  against our own image through the eval queue before anything switches.
- [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT). A separate engine, built and measured by the engine team. It
  is not a patch to llama.cpp, so it is not imported into this repo.
- [Tiiny-AI/PowerInfer](https://github.com/Tiiny-AI/PowerInfer) (MIT). Hot and cold neuron placement. Only its `solver.py`
  formulation is of use, as an expert-to-GPU knapsack; its runtime does not fit modern GGUF models.
- XeStrata (LGPL-3). Its XMX expert GEMM measured 11 to 15 percent slower than dequantise plus oneMKL on Battlemage. Do not port.
- [ktransformers](https://github.com/kvcache-ai/ktransformers) (Apache-2.0). Its XMX MoE kernels (`kt-kernel/operators/sycl`)
  were read as a possible source of fused-expert code.
- Also read as design references only: [mistral.rs](https://github.com/EricLBuehler/mistral.rs) (MIT, MTP proposer),
  [candle](https://github.com/huggingface/candle) (Apache-2.0, CPU k-quant dot products), vLLM and SGLang (Apache-2.0,
  speculative-decoding proposers), vllm-xpu-kernels, and the other Intel XPU repos cloned for reading under the engine team's
  `vendor/` folder (ipex-llm, llm-scaler, sycl-tla, omni-xpu-kernel, exl3xpu, momoe, machx-inference-engine).
- [danveloper/flash-moe](https://github.com/danveloper/flash-moe) and
  [RaymondHuang210129/llama.cpp-adaptive-kv-streaming](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming):
  ideas for cheaper mixture-of-experts serving and KV streaming. Nothing measured or copied.

**Servers and tuners that shaped Noevia's own router and auto-tune (not engine code)**

- [mostlygeek/llama-swap](https://github.com/mostlygeek/llama-swap) (MIT): design reference for the native Rust router.
- [lemonade-sdk/lemonade](https://github.com/lemonade-sdk/lemonade): the old backend; its auto-tune informed ours.
- [crit-labs/crit](https://github.com/crit-labs/crit) (Apache-2.0): the toolkit the GPU engine work is built and measured
  with. Its kernels target another vendor's cards, so ours are written for SYCL. Nothing of it ships.
- llama-optimize (repository not pinned down): design-of-experiments reference for auto-tune.
- [unslothai/unsloth](https://github.com/unslothai/unsloth) (Apache-2.0 core; the Studio app is AGPL-3.0 and is ideas only):
  the UD dynamic GGUF quants are the files the model evaluations test.
- [ollama](https://github.com/ollama/ollama), [koboldcpp](https://github.com/LostRuins/koboldcpp),
  [vLLM](https://github.com/vllm-project/vllm): weighed when the owner chose to run llama.cpp directly. Not used.

**Upstream pull requests reviewed, not carried**

- [#31528](https://github.com/ggml-org/llama.cpp/pull/31528) wide mat-vec for verify windows (closed, not merged);
  [#27210](https://github.com/ggml-org/llama.cpp/pull/27210) adaptive MTP draft depth (open);
  [#31750](https://github.com/ggml-org/llama.cpp/pull/31750) KV-only MTP catch-up graph (open). These are the next
  candidates on the engine team's ranked list.
- [#29245](https://github.com/ggml-org/llama.cpp/pull/29245) and [#30156](https://github.com/ggml-org/llama.cpp/pull/30156)
  (device-side MoE scheduler and grouped XMX GEMM), [#21920](https://github.com/ggml-org/llama.cpp/pull/21920) (fused MoE
  mul_mat_vec_q) and [#24452](https://github.com/ggml-org/llama.cpp/pull/24452) (Q6_K MoE reorder): all merged upstream,
  so they arrive with the base; they are checked on the B50 hardware, not ported.
- ngram-cache fixes [#31161](https://github.com/ggml-org/llama.cpp/pull/31161), [#27866](https://github.com/ggml-org/llama.cpp/pull/27866)
  and [#29548](https://github.com/ggml-org/llama.cpp/pull/29548): correctness work to check against our copy.
- [#31278](https://github.com/ggml-org/llama.cpp/pull/31278) and [#31610](https://github.com/ggml-org/llama.cpp/pull/31610):
  MTP bug fixes to look at when the trimmed head is ported.
- Not worth carrying: `comm_exchange_fast` helps tensor split only, and we use layer split (it is in the tree anyway through #32058).

## Rules for this fork

- Push engine patches here. The retired experiments repo is gone; its history is in `archive/inference-experiments`.
- Every outside change gets a row in the table above with its source, author and licence before it merges. AGPL and GPL code
  is ideas only. LGPL code is not copied.
- New switches default off, and each gets a line in `AE-PORTS.md` (or its own file) saying how to verify it on the GPU.
- Noevia keeps llama.cpp as an external binary. This fork holds only our modifications; the engine is not being rewritten.
