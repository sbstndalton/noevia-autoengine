# Reference sources for the self-tuning inference backend (autoengine)

Date: 2026-11-12. Clones: `~/noevia-work/autoengine/vendor/ref/<name>` (shallow, depth 1, read-only, untrusted; nothing built or run).
Target: pick engine / placement / quant per GGUF on 2x Intel Arc 16 GB (SYCL/Vulkan, no CUDA), 61 GB RAM, NVMe.

## Licence table

| Repo | Pinned SHA | SPDX (root) | Adopt code? | Notes |
|---|---|---|---|---|
| wici-ai/inferssd | 03b8d20ac8b54fe4e38d993d02a77b4f12fd14b3 | Apache-2.0 | yes (keep NOTICE + headers) | engine/ is a llama.cpp fork, MIT parts inside |
| Tiiny-AI/PowerInfer | 8bd56d69906c9d2dba4d3bf6899763401e01a9a4 | MIT | yes | (c) Georgi Gerganov + SJTU-IPADS; smallthinker/ has own LICENSE (MIT-style; verify before copying) |
| unslothai/llama.cpp | 21f2f9a1082109957318a24cc0013a777a6e6d51 | MIT | yes | (c) ggml authors; vendored sub-licences in `licenses/`, `vendor/` |
| unslothai/unsloth | 2d3deb5f57dd3fbcf6f024148528e47b605842f1 | Apache-2.0 AND AGPL-3.0 (dual by dir) | core `unsloth/`: yes; `studio/`: NO (AGPL-3.0, `studio/LICENSE.AGPL-3.0`, `COPYING`) | `studio/backend/vendor/` has per-dir licences; `unsloth/kernels/moe` own LICENSE |
| unslothai/notebooks | c834e1741666c50e3b7a57f56e7f6855229ac2ac | LGPL-3.0 | no (ideas only; LGPL copyleft on modified files) | notebooks are mostly training recipes, irrelevant |
| deepseek-ai/deepseek-harness | e8f7b93a344964de3dca1ace9e72b6e4d6de87cb | MIT | yes | `packages/experimental/subagent-oar/LICENSE-OAR` is Apache-2.0; `vendor/*` MIT; Cordis vendored |
| apache/burr | 36e3ff3048c8cabd7aac6d5c373307934bf3c2df | Apache-2.0 | yes, or depend on it (zero deps) | incubating; LICENSE-sdist/-wheel variants exist |
| earendil-works/pi | 822b37a27580073ff3f5d2654df6126e8a6f4383 | MIT | yes | (c) Mario Zechner; `apps/p2/plugins/terminals/vendor/ghostty` own licence |
| odysseus-dev/odysseus | 0276e15f6e2e7a4a692d130243f2a02c3f57ffe0 | AGPL-3.0-or-later | NO (ideas only) | README states AGPL-3.0-or-later; per-asset provenance in THIRD_PARTY_PROVENANCE.json |
| CopilotKit/OpenDuet | edb912666beb113ebeba65b2884faa4af26da8c6 | MIT | yes (irrelevant) | |
| pingdotgg/t3code | 6a03ef6568da3f962714b1ea8f0de91a947c9014 | MIT | yes (irrelevant) | (c) T3 Tools Inc; `.repos/effect` etc. have own MIT licences |

All 11 clones succeeded. Clones used `--filter=blob:limit=2m`, so blobs > 2 MB are absent (not relevant here). Per-dir licences were found with `find -iname 'LICENSE*'` at depth >= 2 (not exhaustive for deeply vendored trees; re-check before copying any file).

## Top takeaways for autoengine

1. Best code to lift: **unsloth llama.cpp fork `src/llama-moe-cache.{h,cpp}`** (MIT) + `--moe-cache-mib` / `--n-cpu-moe` / `--fit`: GPU-resident SLRU expert cache over host-RAM experts, multi-GPU split via `--tensor-split`. Backend-generic (ggml buffers), so it should work on SYCL/Vulkan, unlike InferSSD's CUDA tier.
2. **`llama-fit-params`** (tools/fit-params) already computes a layer/device placement and prints CLI args: use it as the baseline planner and only tune on top.
3. **PowerInfer `solver.py`** is a tiny separable ILP (cvxopt/GLPK) that is the exact "pick neurons under a VRAM budget" shape; reuse the formulation for expert-to-GPU selection from measured routing frequency. Its runtime (ReLU-sparse FFN predictors) is NOT applicable to modern SwiGLU/MoE GGUFs.
4. **InferSSD machine profile + runtime-policy** pattern: measure machine once into a characteristics file, derive placement per launch from GGUF header + profile, reject non-fitting launches, record telemetry. Copy the design; its SSD/io_uring/CUDA code is Linux-CUDA-specific.
5. **Burr** is usable as a dependency (zero deps, Apache) for the tune loop state machine with tracking; or copy the idea (actions reading/writing immutable state, hooks, persister).
6. Unsloth UD recipe is NOT in these repos (it lives in their HF GGUF outputs); use `llama-quantize --tensor-type` + imatrix to reproduce.

## Per-repo notes

### inferssd (Apache-2.0)
Layout: `engine/` (llama.cpp fork + `ggml/src/ggml-ssd/`), `framework/src/inferssd/` (pure-stdlib Python launcher), `docs/architecture.md`, `docs/machine-profile.md`, `docs/configuration.md`, `docs/adr/0001..0005`.
- Backends: CPU (always), CUDA tier (Linux only, `ggml-cuda/ssd`), Vulkan/Metal "GPU lane" for iGPU/unified-memory only (`ggml-ssd/gpu/graph-lane.cpp`, prompt-pass heavy experts only; decode stays on CPU). Windows in progress. No SYCL. For discrete Arc over Vulkan the GPU lane assumption (shared host memory) does not hold, so expect CPU-expert + dense-on-GPU.
- SSD streaming: expert byte ranges indexed from GGUF header (no payload copy) or optional "expert pack" (4 KiB aligned by layer+expert, `ggml-ssd/store`); reads via one read ring per OS (io_uring on Linux, `ggml-ssd/io`, ADR 0005); RAM expert cache + page accounting under a host arbiter (`ggml-ssd/host`).
- Cache/prefetch policy: `ggml-ssd/place/runtime-policy.h` (placement + prefetch decisions, learning state) and `layer-plan.h`. Prefetch reads likely experts into the next layer's cache slots, "most likely first", sized to the measured drive gap; cache gives memory back on admission failure (reclaimer). Cost table is fitted online from measured passes; first graph of a new shape excluded from the fit. See `docs/configuration.md` lines ~60-130.
- Reusable ideas: (a) machine characteristics file measured once (`framework/src/inferssd/machine/{probes,profile,characteristics,store}.py`, `inferssd profile --json` gives per-model speed estimates); (b) launch-time fit check of weights+KV+working memory vs live RAM, reject on misfit (`launch/ram.py`, `launch/prepare.py`); (c) typed settings schema `configuration/schema.json`; (d) JSONL telemetry and "evidence" discipline (ADR 0004); (e) `vram.budget=0` as an explicit CPU-only mode.

### PowerInfer (MIT)
- Root = original 2023 PowerInfer (llama.cpp ~Dec 2023 base, ReLU-sparse models only, `*.powerinfer.gguf` with predictor weights). `smallthinker/` = newer llama.cpp-based engine for SmallThinker MoE (`smallthinker/powerinfer/`, own LICENSE).
- Hot/cold: per-layer FFN neuron activation frequency is profiled offline (external step, produces `activation_{i}.pt`); hot neurons go to GPU, cold are computed on CPU, with adaptive per-layer predictors deciding which neurons fire at runtime (README lines 44-63).
- Offload plan format ("GPU index"): GGUF with arch `generic.gpu_index`, per layer tensors `blk.N.gpu_idx` (I32 0/1 mask over neurons) and `blk.N.gpu_bucket` (sorted GPU-neuron -> original-neuron map). Written by `powerinfer-py/powerinfer/export_split.py` (`append_gpu_idx`, top-k of activation freq per layer). Consumed in `llama.cpp` (`gpu_idx`/`gpu_bucket` tensors ~line 1376, `llama_set_vram_budget` ~188, `check_vram_allocable` ~2816).
- Planner is separable: `powerinfer-py/powerinfer/solver.py` `solve_gpu_split(activation_path, neuron, capacity, layer, batch, threshold)`: 0/1-ish ILP via `cvxopt.glpk.ilp`, 30 s limit; maximise summed activation of chosen neuron batches, total <= capacity, per-layer minimum `threshold` if layer selected. Only deps: cvxopt, numpy, torch (torch only for loading .pt; trivially replaceable). ~90 lines, MIT: safe to port. Note a plain greedy top-k by frequency/bytes is nearly equivalent for a single knapsack; ILP matters only with per-layer constraints.
- Relevance: formulation + "plan as a sidecar GGUF of index tensors" idea; for MoE the unit becomes (layer, expert) with routing frequency from a profiling run (llama.cpp `imatrix`-style counters) and bytes per expert from GGUF tensor sizes. The sparse-predictor runtime is not portable to SwiGLU/MoE GGUFs.

### unslothai/llama.cpp (MIT)
- Depth-1 clone has a single commit (21f2f9a, "Merge PR #365 unslothai/pinset/b12293": a pin to upstream build b12293). Upstream diff not computable shallowly; to diff, `git fetch --unshallow` + add ggml-org remote (not done). Fork markers: `.github/workflows/unsloth-prebuilt-cpu.yml`, `.github/scripts/sign-windows-tree.ps1` (prebuilt binaries), conversion fixes in `conversion/{llama,llama4,mistral}.py`, and tree-wide additions below.
- Differences found relevant to us (by grep, may also be upstream by now):
  - `src/llama-moe-cache.{h,cpp}` (673 lines): SLRU (probation + protected segments, hits promote) cache of MoE experts on GPU buffers, keys `il*n_expert+expert`, per-layer slot maps; `--moe-cache-mib N` (`common/arg.cpp:2789`, env `LLAMA_ARG_MOE_CACHE_MIB`, split across GPUs like `--tensor-split`), with an "auto" mode reported as `moe cache auto: all routed experts in host RAM, cache N MiB` (parsed by unsloth studio `core/inference/llama_cpp.py:~1049`).
  - `--n-cpu-moe`, `-ncffn/--n-cpu-ffn` (dense FFN of first N layers on CPU), `--fit`/`--fit-target` (`tools/fit-params`, `llama_params_fit`), `docs/multi-gpu.md` (layer/row/tensor split modes; `--fit` unsupported in `tensor` mode).
  - Backends present: sycl, vulkan, cuda, hip, opencl, openvino, webgpu, rpc (`ggml/src/`). SYCL+Vulkan are both buildable for Arc.
  - `tools/tuning` (Metal-only kernel tuner: sweeps a config grid, emits table rows, min-max-regret choice): pattern for an offline per-device kernel-config tuner.
  - `tools/results`, `skills/` (agent skills for adding models).
- UD (dynamic) quant recipe: no recipe code in the fork or notebooks. Tooling to reproduce: `tools/quantize/README.md` flags `--imatrix`, `--include-weights`, `--tensor-type <regex>=<type>` (repeatable), `--output-tensor-type`, `--token-embedding-type`, `--prune-layers`, `--override-kv`. Known public approach (from Unsloth docs, not verified in this repo): keep embeddings, output head, attention (esp. attn_v/attn_k/attn_output), shared experts, router/gate and first/last layers at higher bit, push routed-expert ffn_up/gate/down to low bit, with importance-matrix calibration per layer. Treat as a hypothesis to test with our own perplexity/KLD harness.
- unsloth studio gguf variant selection: `studio/backend/hub/services/models/gguf_variants.py`, `utils/gguf_names.py` (AGPL: read for ideas only). Placement orchestration around llama-server in `studio/backend/core/inference/llama_cpp.py` and `llama_server_args.py` (retry with larger `--fit-target` after GPU OOM ~line 2342; `--fit` verdict parsed per device ~1035): good pattern for a tune loop that parses llama-server's own fit output (AGPL: reimplement, do not copy).

### unslothai/unsloth (Apache-2.0 core, AGPL-3.0 studio)
Fine-tuning library + "Studio" web app (`studio/`, AGPL). `unsloth/kernels/moe` has grouped GEMM kernels (own LICENSE; CUDA/Triton, not for Arc). Useful only as above; `unsloth start claude --model unsloth/...:UD-Q4_K_XL` CLI shows the model:quant-tag addressing scheme.

### unslothai/notebooks (LGPL-3.0)
Colab/Kaggle fine-tuning notebooks (`nb/`, `kaggle/`, `python_scripts/`). Nothing relevant for inference placement. Skip.

### deepseek-harness (MIT)
Agent harness `dsh`; "everything is a plugin" on **Cordis** (vendored in `vendor/`: `loader`, `logger-console`, `hmr`, `schemastery`). Docs: `docs/architecture.md`, `docs/capability-seams.md`, `docs/cordis-primer.md`.
- Plugins contribute services (`ctx.<name>`, declared by the owning package), typed events and reversible effects to a shared context; registrations unwind when the plugin unloads. Profiles (named compositions in Harness home) stack bundles (config rows + code) with user patch file `cordis.patch.yml`; HMR reloads. "Capability seams" = swappable service slots with provider registration (e.g. `ctx.browserUse`, `ctx.computerUse` each with several provider packages).
- Relevance: a backend registry with providers (llama.cpp-SYCL, llama.cpp-Vulkan, InferSSD-like, ik_llama, vLLM) registered behind one service seam, plus profile-layered config. TypeScript/Cordis; take the idea, not the framework (Node dependency heavy). Packages dir: `packages/`.

### burr (Apache-2.0)
Python state-machine library, zero runtime deps (`pyproject.toml`).
- Model: `@action(reads=[...], writes=[...])` functions (`burr/core/action.py`: `Function`/`Reducer`/`Action`, `FunctionBasedAction`, `StreamingAction`, `bind`), immutable `State` (`core/state.py`), `ApplicationBuilder` with transitions `(from, to, Condition)` (`core/application.py`, `core/graph.py`; safe expression conditions via `_SafeExprValidator` in action.py), lifecycle hooks (`burr/lifecycle`: pre/post run step), persistence (`core/persistence.py`: `BaseStateSaver/Loader/Persister`, `PersisterHook`, SQLite etc. impls), tracking (`burr/tracking/client.py`, `base.py`, local file tracker + optional UI server in `tracking/server`; logs every step's inputs, state, result, timing), `burr/testing`, parallelism (`core/parallelism.py`).
- Verdict for the tune loop (profile -> propose config -> launch -> benchmark -> accept/reject -> persist): a good fit and cheap to depend on (no deps), but the loop is small enough to write plainly. Recommend: adopt the ideas (immutable state snapshots per step, append-only step log, resumable persister, guard conditions) and optionally use Burr directly if we want its tracking UI. Don't block on it.

### pi (MIT)
Minimal extensible coding-agent harness by Mario Zechner (`@earendil-works/pi-coding-agent`): extensions, skills, prompt templates, interactive/print/JSON/RPC modes and a TS SDK. Monorepo `packages/{agent,ai,coding-agent,mcp,codemode,durable,evals,telemetry,tui,...}`. Of note: `packages/ai` (multi-provider LLM client: could front our OpenAI-compatible backend), `packages/evals`, `packages/durable`. Not part of inference placement.

### odysseus (AGPL-3.0-or-later; ideas only)
Self-hosted AI workspace (chat, agents, research, documents, email, notes, calendar, local-model workflows) in Python (`app.py`, `core/`, `mcp_servers/`, `docker-compose.gpu-{amd,nvidia}.yml`). Has `HARNESS_VERSION`, THREAT_MODEL.md, ROADMAP.md. Idea-level only: GPU compose variants and local-model management UX. Do not copy code.

### OpenDuet (MIT)
CopilotKit's open-source proactive agent built on OpenBot + CopilotKit (TypeScript; `openbot/`, `evals/`); early development. Not relevant.

### t3code (MIT)
T3 Tools' "agent harness control surface": desktop/mobile UI that drives Claude Code, Codex, Cursor, OpenCode etc. already on your machine (TypeScript, Effect). Not relevant beyond UI inspiration.

## Suggested next steps
1. Build the unsloth llama.cpp fork with SYCL and with Vulkan separately; verify `--moe-cache-mib`, `--n-cpu-moe`, `--fit`, `--tensor-split` on 2x Arc (needs devrun and model-load approval).
2. Port `solver.py` formulation to (layer, expert) knapsack with routing-frequency counts; compare against `llama-fit-params` and plain `--n-cpu-moe` sweeps.
3. Copy InferSSD's "machine profile + per-launch plan from GGUF header" structure for the tuner's cache keys (GGUF hash + machine fingerprint + build SHA).

> 2026-11-12T22:40Z: clones of t3code, notebooks, deepseek-harness, unsloth, OpenDuet, odysseus and pi were removed from vendor/ref to save boot-SSD space (owner 22:35Z). Their pinned SHAs above are enough to re-fetch them.
