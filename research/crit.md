# crit (crit-labs) research for autoengine

Read-only analysis. Nothing from the clones was run, installed or built. Paths below are relative to
`~/noevia-work/autoengine/vendor/crit` (C:) unless prefixed `crit-eval:` (`~/noevia-work/autoengine/vendor/crit-eval`).
crit-eval is a SEPARATE repo; crit only points to it (C:eval/README.md), so I cloned it too.

## 1. Pinned commit, licence, languages, build

- crit: `6a02d5be3869f8165d2d6cd3bc346fa45cbff7b1` (2026-11-11, "crit 0.18.0 (#33)"), depth-50 clone.
- crit-eval: `3b3a1a7ec2db302c15b16662fba0a2b9f68be564` (v0.6.1 per crit-eval:pyproject.toml).
- Licence: Apache-2.0 for both (C:LICENSE, crit-eval:LICENSE; C:docs/LICENSES.md: "bundles no third-party source files";
  crit-eval holds one MIT-licensed DeepSeek V4 chat template with NOTICE). Reuse/porting is permitted with notices kept.
- Languages (C: tracked files, 1124): ~566 .py, 142 .cpp, 115 .h, ~82 .cu/.cuh (24.8k lines incl. tests,
  20.7k non-test in 61 files), 2 .metal, 106 .json, 82 .md. crit-eval: ~28.7k lines Python plus 6 CUDA/HIP probe files.
- Build: Python >=3.11 packages via setuptools (C:pyproject.toml; deps only `tokenizers`, `jinja2`, `crit-core==0.18.0`,
  `crit-eval==0.6.1`; optional `reference` extra pulls torch + transformers>=5.20). Core C++ runtime: CMake >=3.28 + C++20,
  CUDA off by default (`CRIT_CORE_CUDA`, Toolkit 13.1+), `CRIT_CORE_HIP` for ROCm (C:core/README.md "Build and use",
  C:core/CMakeLists.txt). `crit core build` builds only `crit_core_steps`. Kernels are CUDA/Triton templates built on the
  user's machine on demand (C:kernels/README.md). Install: `pip install -e core/python -e ../crit-eval -e .`.
- The repo is an agent-driven workflow: AGENTS.md says "Build a bespoke engine with crit... recorded candidate
  comparisons and a working OpenAI-compatible API (crit serve)". Also CLAUDE.md, MCP server (C:mcp/), CLI (C:cli/).

## 2. Methodology (concrete meanings)

Sources: C:AGENTS.md (279 lines), C:docs/PLUGINS.md (843), C:docs/RUN_RECORDS.md, C:docs/BUILDING_ENGINES.md,
C:docs/CHARTER.md.

### Engine = Core + plugin selection
C:AGENTS.md section 2: "An engine is Core plus a plugin selection, and nothing else." Core knows no model and no device.
Every model/device-dependent part is a **plugin** in a **slot** (C:docs/PLUGINS.md lines 1-30, 108-165; slot list in
C:core/python/crit_plugins/manifest.py `SLOTS`): `model, placement, attention, kv_cache, projections, experts,
expert_residency, expert_source, router, recurrence, norms, drafter, verifier, sampler, graphs, embeddings`.
Required: `model, placement, projections, attention, kv_cache, sampler`.
A plugin is a folder `plugins/<id>/{plugin.json, plugin.py, tests/}`; manifest fields (C:docs/PLUGINS.md:60-100):
```
{"schema":"crit-plugin-v1","id":"eagle3-drafter","fills":["drafter"],"needs":["taps:hidden-states"],
 "provides":["draft:hidden-states"],"conflicts":["sampler:host"],"options":{"width":{"type":"int","default":6,...}},
 "entry":"plugin.py:create"}
```
plus `requires, devices (cuda|rocm|metal|vulkan|cpu|host), reference, test_with, sources, kernels[{name,fallback,backend}], tests`.
Library plugins live in C:inference/ (448 files; ~35 techniques e.g. token-sampling, draft-trees, mtp-decode,
device-expert-cache, quantized-projections, partitioned-attention) with plain "base" plugins in C:inference/base/
(torch-norms, softmax-attention, projections-dense, ...). A plugin without `devices` is a host reference oracle that never serves.
Each plugin is tested alone against its reference (`crit plugins test`); the selection is checked as a whole at load
(one plugin per slot, needs met, memory budget).

### Ablations (C:docs/PLUGINS.md "Ablation", lines 765-830)
`crit run ... ablate --candidate ID` serves a candidate once, rebuilds the engine in the same host per variant and
benches + runs crit smoke on each. Variants: `full`, `base` (all slots at base plugin), `without:ID`, `only:ID`,
`set:PLUGIN.OPTION=VALUE` (option A/B). `--data EVAL_DATA` adds crit-eval speed cases + held-out prompts. Report
`candidates/ID/logs/ablation-ATTEMPT.json`, per plugin row:
`in_engine` (rel. KPI change full vs without), `alone` (only vs base), `breaks` (smoke tests failing), `verdict`
in {`breaks`,`pays`,`slows`,`trades`,`neutral`,`unmeasured`}, `judged`. "pays" = better by >noise (3%) on some KPI and
worse on none. Per-variant per-case medians of decode/prefill tok/s, TTFT, tokens per round.

### Physics ceilings / roofline (C:AGENTS.md section 3 "The limit is the ceiling"; crit-eval:README.md; crit-eval:docs/MEASUREMENTS.md "Limits")
- crit-eval `probe` measures device copy bandwidth, cuBLASLt GEMM TFLOPS per weight format and raw tensor-core rates
  (crit-eval:crit_eval/probe/device_probe.cu, device_probe_hip.cpp; needs nvcc or hipcc). Each KPI is then reported as
  score vs limit: decode ceiling = tokens-per-round / (bytes read per pass / bandwidth) with KV and draft terms;
  prefill ceiling = FLOPs / GEMM rate per format plus attention; TTFT floor = max(compute floor, one weight read).
- C:docs/RUN_RECORDS.md "Computed limits" (l.373): pass floor = (bytes_per_pass + kv_bytes_per_token*(prompt+out/2))/bandwidth.
- `crit eval status` gives goals/priorities per KPI: decode / prefill "needed" while a lever can still gain more than
  noise; the needed KPI further from limit is p1 (table in RUN_RECORDS "Plan"). "Never weigh by end-to-end score."
- `headroom` also prices placement scenarios (device / host / link / CPU / disk tiers: `fits_device`, `sparse_device_host`,
  `dense_device_host`, `beyond_host`; AGENTS.md section 1).
All of this assumes NVIDIA (or ROCm) probes; nothing for Intel/SYCL.

### Candidates, the ladder, sealing (C:docs/RUN_RECORDS.md)
"Sealed candidate" = a candidate whose directory is closed by `crit run ... seal --candidate ID --lifecycle STATE`; a seal
binds the full file inventory (`outcome.json, seal.json`) and any later change needs a NEW candidate (RUN_RECORDS l.754, 770-782).
Lifecycles: `built, completed, build_failed, check_failed, benchmark_failed, cancelled, timed_out, interrupted`.
On-disk layout (RUN_RECORDS l.731-757):
```
run-ID/{run.json, inputs.json, state.json, segments/, events/, captured/, work/recon.{json,md}, plans/plan-NNNN/plan.json,
        candidates/candidate-NNNN/{candidate.json, source/, source.manifest.json, package/manifest.json,
          attempts/attempt-NNNN/{reservation,result}.json, checks/, benchmarks/, logs/, eval/ATTEMPT.json,
          telemetry.json, outcome.json, seal.json}, cost.json}
```
Candidate record (`candidate.json`) "Proposal" fields (RUN_RECORDS l.212): `label, rationale, strategy, configuration (object;
configuration.plugins.use fills every slot), store_decisions {technique:{status: implemented|inherited|rejected|untested, reason}},
plan_id, lever_fates {lever_id:{fate: built|pruned|deferred, detail}}, parent_candidate_id, origin_candidate_id,
weights (as_stored|transformed), lineage`. Package recipe: `build:{toolchain, dependencies[{name,version,path,sha256}], command}`.
Records are JSON, schema_version 1, UTC timestamps, SHA-256 of canonical JSON, <=1 MiB per record, <=512 candidates/run.

Candidate ladder (RUN_RECORDS l.146): cand 1 = proof of concept (builds + `serve --check`, no Eval); 2 = plugin round
(every fitting plugin, `ablate` decides, small Eval); 3-4 = crit rounds (medium Eval); 5 = full certified Eval; 6+ = critique
rounds (improve parent's two weakest terms). The LAST budgeted candidate always gets the full Eval; only a full Eval qualifies.

Plan (before any code; RUN_RECORDS l.315-372): `parent_candidate_id, supersedes, decision(build|stop), needed{decode,prefill},
gaps[{kpi,gap,answer(cause|rejected),detail}], strategy{current,alternative,choice,reason}, levers[{id,technique,description,
changes{KPI:{change,source: measured:PATH|eval-gap:NAME|estimate}},group,confidence,provider}], rejected[], forecast{KPI:{low,
expected,high}}, gates, review, weakest`. crit adds `inputs` (parent's Eval status extract: score, limit, fraction, noise,
gaps), `priorities {p1,p2,p3}`. After each Eval it writes `plans/PLAN/outcomes/ATTEMPT.json` (forecast vs measured, inside range?, error).

Acceptance/comparison (C:docs/RUN_RECORDS.md l.186-195, 468-490, 646; AGENTS.md section 3-5):
- Per rung: `serve --check --data` (plugin tests, serving checks, crit smoke at full and quarter context, Eval gate pre-check)
  -> `ablate` -> `eval --baseline <first Eval>` -> `check --from-eval` -> `measure` -> `seal completed`.
- A candidate "qualifies" = sealed `completed` on the full rung, certified Eval passed ALL gates, and checks + every case's
  benchmark recorded and passed. `select` takes only such a candidate; `stop` needs reason (`satisfied`, `search_exhausted`,
  `blocked`, `budget_exhausted`, ...) plus `headroom {kpis:[{kpi,start,reached,limit,built,cause}]}`.
- Rules: a drop in greedy equality or repeat difference is a bug until root-caused; never tune on Eval's own prompts; never
  train a drafter; sampling is the model's `generation_config.json`; `quality_budget` is "a budget to spend" (speed mode:
  PPL ratio 1.4, mean KLD 0.4, p99 KLD 4.0; preserve: 1.05 / 0.05 / 0.5, crit-eval:crit_eval/protocol.json).
- `candidate_budget` (default 5) counts candidates on the ladder, drafts (build/check failures) are free.

## 3. crit-eval

Docs read: crit-eval:README.md (173), docs/README.md (565), docs/MEASUREMENTS.md (891), docs/ADAPTER.md (79),
docs/CONTEXT.md (111); code: crit_eval/{run,quality,limits,reports,architectures}.

### Metrics
- Speed: decode_greedy, decode_sampled (+tokens/round), prefill tok/s, TTFT, long-context curve (to 200k), stalls, tool calls,
  held-out prompt speed, concurrency, prompt-cache follow-ups. Each vs a physical limit (headroom).
- Quality (crit-eval:crit_eval/reports/metrics.py `text_quality`): `perplexity`, `ppl_ratio` (engine ppl / reference ppl),
  `kld_mean`, `kld_p99`, `kld_max` (KL(reference||engine) from top-k lists, `partial_kl` is a lower bound), `top1_agreement`,
  `max_abs_target_logprob_diff`; plus `budget_spread` (block bootstrap). Texts: 6 conversations + long texts at 1K/4K/32K
  tokens (crit-eval:crit_eval/suite/quality.json, protocol.json `quality`; `top_k`=16, `continuation_tokens`=256).
- Gates: repeatable, request history, prompt cache, retrieval, exactness (speculative == plain greedy), sampling
  (randomized-PIT test of sampled tokens vs logprobs), quality budget, memory/capacity at required context.

### How it gets reference logits
`crit-eval reference --model M --data D` (crit-eval:crit_eval/quality/reference.py, 1482 lines): runs the checkpoint through
**transformers modeling code in FP32 with torch on a CUDA GPU** ("StreamingReference(model, device='cuda')", l.301/1411/1466),
teacher-forced over the prepared token ids, storing every position's target logprob and top-16 under D. Takes 5-25 min with
the GPU to itself. `fetch` can download pre-made "reference packages" from HF (`crit-labs/crit-eval-references`) but only 3
checkpoints exist (crit-eval:README.md Limitations). For GGUF, `reference` dequantizes the GGUF tensors with gguf-py
(bit-exact to ggml) and re-maps layouts per architecture (crit-eval:crit_eval/architectures/gguf_layout.py) for
llama, qwen2, qwen3, qwen3moe, qwen35, qwen35moe, deepseek4, qwen4exp only (docs/README.md "GGUF models" l.115-176).
So the reference = the GGUF as stored, dequantized to FP32 and run in torch; not llama.cpp.

### Can it evaluate a GGUF via llama.cpp / OpenAI server / llama-perplexity without CUDA?
- Server path, `run --url http://host:port/v1 --model MODEL_DIR --data D` (docs/README.md "Engines behind a server" l.249):
  needs streaming `/chat/completions` with `stream_options.include_usage`, `temperature`, `top_p/top_k/min_p/seed`,
  `logprobs` + `top_logprobs` (up to 16-20), and NO prompt caching on timed requests (a reply with
  `usage.prompt_tokens_details.cached_tokens` fails). `--model` must be a local dir/GGUF (its tokenizer encodes replies).
  Server must apply the same chat template as the data (thinking off). Speed KPIs, held-out speed, tool calls work this way.
- BUT quality needs `POST /v1/crit/score` (crit-eval:crit_eval/run/chat.py `score()` l.449-468; error text "serve the engine
  with crit serve and a package declaring chat-score-v1"): teacher-forced scoring of given token ids (all prompt positions
  from one prefill + forced continuation), returning packed base64 logprob/top-k rows. llama.cpp's llama-server has no such
  endpoint -> no quality figures ("A server without the score call gets no quality figures", docs/README.md l.307).
  Also the "honesty check" cross-compares served replies with score rows. A llama.cpp shim would have to implement
  /v1/crit/score (llama.cpp `/completion` with prompt token arrays and per-token probs, or a small custom llama.cpp/
  llama-cpp-python wrapper computing full-prompt logits). Feasible but custom work, and the crit packed format
  (chat.py l.185-196) must be matched.
- Adapter path (crit-eval:docs/ADAPTER.md): a Python module exporting `create_eval_engine(context)` with `info(), generate(prompt_ids,
  max_new_tokens,on_tokens), generate_sampled, score(prompt_ids, continuation_ids, top_k, prompt_rows), close()`. `score()` gives
  "development evidence" only (never a gate pass) but it works with `--only quality` without any server. A llama.cpp
  (llama-cpp-python / libllama via ctypes) adapter is ~200-400 lines of Python; example: crit-eval:crit_eval/examples/mock_adapter.py.
- llama-perplexity: NOT used or referenced anywhere in crit/crit-eval (grep for llama/n_probs finds nothing outside GGUF
  parsing). Its `--kl-divergence-base / --kl-divergence` mode computes the same family of numbers (mean KLD, PPL ratio, "same
  top p" = top-1 agreement) natively on CPU/SYCL builds of llama.cpp (my knowledge of llama.cpp, not from the crit repo).
  That is the lowest-effort route for quality on our box; crit-eval's contribution would be the suite design and thresholds.
- Physics-limit parts: `probe` needs nvcc (or hipcc); `--device device.json` is optional for `run`, so speed KPIs can be
  collected without limits, but then no ceilings/"headroom". `kernels` (CUPTI/rocprofiler) is CUDA/ROCm only.
  `status --device` can price from a hand-written device file (cli.py l.222) - plausible to fake a probe JSON for Intel
  from measured SYCL bandwidth/GEMM numbers; the schema is in crit-eval:crit_eval/limits/probe.py/devices.py.

### Deps and CPU-only viability
- `run`: Python stdlib + engine deps + crit-core (tokenizers, jinja2); pure Python, no CUDA. `prepare` (freezing token ids):
  tokenizers + jinja2 only; CPU fine. `status/compare/context`: pure Python.
- `reference`: torch + transformers>=5.20 + safetensors/gguf + a CUDA GPU by default. On CPU-only it would be extremely slow
  for 27B-class (FP32 weights, layer-streamed; the code does stream layers to the device) and `device="cuda"` is hardcoded
  as a default in `StreamingReference`; some paths test `str(self.device).startswith("cuda")` (l.742, 840, 923) so a CPU path
  is partly anticipated but untested/unsupported per docs ("needs a compatible CUDA GPU"). Intel XPU torch is untested.
- Verdict: crit-eval's speed half can run on a CPU-only Linux box against a llama.cpp server on Intel SYCL (with caveats:
  tokenizer/chat-template parity, logprobs support, no prompt cache, no limits without a probe file). Its quality half cannot
  run as shipped (needs CUDA reference + /v1/crit/score). Inputs it needs: a model dir/GGUF (for tokenizer + config derived
  from GGUF metadata, no llama.cpp needed), a prepared-data dir (token ids), a server URL (chat+logprobs), and for quality
  reference logprobs per position (top-16) + a score endpoint.

## 4. Core runtime: backend-agnostic vs CUDA-specific

C++ Core (C:core/src, C:core/include/crit; 17.1k lines total incl. headers; 57 src + 30 include files):
| Area | Lines | Backend-agnostic? |
| --- | --- | --- |
| runtime (requests, concurrent step scheduler, admission, async pipeline, cancellation, native/step engine ABI) core/src/runtime | 3605 | yes (host C++) |
| state cache (KV page and recurrent slot bookkeeping, "without touching state bytes") core/src/state | 1142 | yes |
| sampling (counter-based draws, penalties, logprobs, greedy acceptance) core/src/sampling | 626 | yes (host) |
| batch (row layout, speculative rows) core/src/batch | 175 | yes |
| text (stop strings, incremental decode), constraints (JSON/grammar masks) | 505 + 857 | yes |
| memory (budgets, host admission), io (JSON, sha256, mmap) | 491 + 1240 | yes |
| model (safetensors + config.json readers; GGUF is NOT in C++, read in Python crit_core.model) | 1225 | yes |
| backends: device_graph.cpp + device_memory.cpp (generic graph cache / leases) | 469 | yes |
| backends/cuda (cuda.cpp, cuda_graph, cuda_memory, cuda_launch, category_timer, device_set, driver_rounds) | ~1,113 (+225 README) | CUDA, but via C:core/include/crit/gpu_runtime.h a macro table maps cuda* -> hip* so one source builds as `crit::cuda` or `crit::hip` |

Python layer (C:core/python/crit_core 4.9k + crit_plugins ~4.2k lines): plugin loader/assembler (assemble.py 626, manifest.py,
slots.py, rounds.py 1449, prompt_graphs.py), engine.py (845; `DEVICE = "cuda"` default, `machine_facts` knows only CUDA sm facts),
native.py (1137; ctypes bridge to `crit_core_steps`), serving.py (1014), tokenizers/chat templates via HF `tokenizers` + `jinja2`
(C:core/python/crit_core/text, model/). Tokenizer, chat templates, GGUF metadata derivation and the OpenAI-style server
(C:api/crit_api) are all Python and device-independent.

Where the real compute lives: NOT in Core. Model forward is in a **model plugin** (Python, torch ops) calling slot plugins;
CUDA graphs capture decode rounds (`crit_plugins/rounds.py`) and prompt chunks (`prompt_graphs.py`). Kernels:
- CUDA sources: 82 .cu/.cuh files = 24,823 lines; excluding tests 61 files = 20,736 lines. 32 non-test files contain
  `__global__`, 192 `__global__` kernels in total. Biggest: inference/token-sampling/code/sampling.cu 2018, int-block-experts 1696,
  fp8-block-rows 1480, paged-kv-attention cuda_window.cu 1441, recurrent-scans (3 files) ~2.7k, grouped-experts 964, mma-rows 558+313,
  decode-gemv 541, inference/device-expert-cache 488+316, host-work-mailbox 404, draft-trees 346.
  C:kernels/core/include/crit_kcore/{mma.cuh 444, formats.cuh 400, load.cuh 324} are NVIDIA tensor-core (mma/wgmma/FP4/FP8)
  building blocks - the hardest part to port.
- Triton: ~81 `@triton.jit` kernels in 12 files (kernels/core/python/crit_kcore/{formats,attention_softmax,reduce,epilogue,load}.py,
  fused-norms/_triton.py, paged-kv-attention/_kernels.py + _flash.py, decode-gemv/triton_{gemv,any}.py, fixed-tile-gemm). Triton has an
  Intel XPU backend, so these are the cheapest to carry over, but untested by crit (grep "xpu": only a backend whitelist in
  C:core/python/crit_plugins/manifest.py:166; `DEVICES` there already lists metal/vulkan/cpu but no sycl/xpu).
- Metal: only 2 files (inference/device-expert-cache/code/device_cache.metal, host-expert-arithmetic/code/host_nvfp4_device.metal);
  CHANGELOG l.1096-1161 says HIP and Metal sources "are not run in the" CI. README l.606: "AMD and Apple GPUs: No bundled ROCm
  or Metal backend. The current GPU backend uses CUDA." docs/CHARTER.md l.245 lists "Backends beyond CUDA ... Vulkan and CPU" as future.
- Backend abstraction: there is NO general backend interface (no SYCL/Level Zero/Vulkan). Abstraction is (a) gpu_runtime.h macro
  hipification of CUDA runtime calls, (b) plugin `devices`/`kernels[].backend` fields, (c) slot interfaces "device form"
  (C:docs/PLUGINS.md l.165-238) that each plugin implements per device, (d) a plain-torch fallback per kernel (PLUGINS l.239-272).
  Base plugins (inference/base/*, ~800 lines of plugin.py) are torch-only and would run on any torch device (torch XPU) in
  principle; but CUDA graph capture (`CRIT_CORE_CUDA` graph harness, rounds.py) and Core's loader `plan_problems` memory checks
  are CUDA-gated.
- Effort estimate to run on Intel Arc / SYCL (judgement, not from the repo):
  (1) Torch-XPU route: keep crit Python + base torch plugins, add `xpu` device fact, replace CUDA graphs by eager/`eager-graphs`
      base plugin (exists: inference/base/eager-graphs), run Triton kernels via intel-xpu-backend. Perhaps 1-3 weeks to a working
      slow engine; needs the model plugin per architecture too (crit's library ships plugins for the models listed above).
      Performance would be far from physical limits and GGUF K-quant matmul is not covered (Triton kernels cover FP8/NVFP4/int4
      zero-point formats, not ggml block formats; GGUF tensors are read via crit_core.model offsets only).
  (2) Native SYCL/Level Zero port: ~20.7k CUDA lines/192 kernels, but a realistic MVP (decode GEMV for the few quant formats, one
      paged attention, fused norm, sampling) is ~10-15 kernels (~4-6k lines CUDA-equivalents) plus a SYCL replacement for
      ~1.1k lines of cuda backend and graph capture (SYCL graphs are experimental; Level Zero has command-list reuse).
      Several person-months for parity; NVIDIA mma/FP4 tricks (mma.cuh, formats.cuh) do not map to XMX without rewrites.
  (3) Competing option: llama.cpp already has SYCL/Vulkan kernels for GGUF quant formats; crit's value is the harness, not kernels.

## 5. Recommendation

1. REUSE THE METHODOLOGY (yes, highly): the plan -> candidate -> ablate -> Eval -> seal loop, the JSON record layouts (plan with
   levers/forecast/outcome, candidate.json with lever_fates and store_decisions, seal inventory hashes), the ladder (cheap
   proof-of-concept, then plugin round, then certified full eval for the last candidate), ablation verdict semantics
   (pays/slows/trades/neutral/breaks with 3% noise), the rule set (no tuning on eval prompts, bugs until root-caused,
   quality budget as spendable), and roofline-based "needed/p1/p2" prioritisation. All Apache-2.0, all text/JSON, hardware-neutral.
   Re-implement for llama.cpp-style knobs: a "plugin" becomes a build/runtime option set (flags, quant type, KV type, ubatch, spec
   decoding, SYCL env), "slots" become those option groups.
2. REUSE crit-eval PARTIALLY: speed suite (`run --url`) against our llama-server on Intel SYCL is usable now with modest care
   (chat template parity, logprobs support, `--cache-prompt` off or reuse disabled, prepared data from the GGUF itself; `probe`
   replaced by a hand-made device.json from measured SYCL bandwidth/XMX GEMM). For quality, do NOT depend on its CUDA/torch
   reference: instead either (a) llama-perplexity `--kl-divergence` against a high-precision GGUF (e.g. Q8_0/BF16) base on CPU
   or SYCL, reporting the same mean KLD / p99 / PPL ratio / top-1 agreement numbers and using crit's budgets (1.4/0.4/4.0 or
   1.05/0.05/0.5) as thresholds; or (b) write a small /v1/crit/score shim or eval-v1 adapter over libllama so crit-eval's own
   quality gate and honesty check run. Reference-vs-engine semantics differ (crit: checkpoint as stored in FP32 torch; llama.cpp: a
   chosen higher-precision GGUF), so label results.
3. DO NOT PORT THE BACKEND (not now): no backend interface to target, ~21k lines of NVIDIA-specific kernels plus CUDA-gated graph
   capture, Intel path would be a from-scratch project, and its GGUF quant coverage is thin versus llama.cpp's existing SYCL/Vulkan
   kernels. Revisit only if (a) the torch-XPU + Triton route proves fast enough on a base-plugin experiment, or (b) a specific
   missing capability (device expert cache, speculative drafters, round capture) is the bottleneck for a model llama.cpp serves badly.
   Cherry-pick instead: the Python-side ideas (token-sampling law, rejection-sampling speculative verification, draft-trees,
   Core's scheduler/admission/state bookkeeping in C++ which is portable host code) if we ever write our own runtime.

## 6. Caveats
- crit is fast-moving (0.18.0 at 2026-11-11; CHANGELOG shows frequent releases); pin commit `6a02d5b`.
- AGENTS.md assumes an agent with a CUDA GPU and long background Evals; heavy parts (reference 5-25 min GPU, full Eval hours)
  do not map to our CPU-share-limited ms02 host (see ~/.claude/CLAUDE.md devrun rules). Everything run through ~/bin/devrun if tried.
- Line counts: `wc -l` over `*.cu`/`*.cuh` (all and excluding /tests/ and *_tests), `*.cpp`/`*.h` under core/src and core/include.
