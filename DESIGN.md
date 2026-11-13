# autoengine: design

One self-tuning inference unit for Intel Arc (2x Arc Pro B50, Xe2 / BMG-G21, SYCL / Level Zero), behind the native
Rust router. It takes any GGUF, measures what the hardware allows, and runs the fastest configuration whose output
passes a quality gate. Quality gates speed: a faster configuration with clearly worse output is never picked.

Status: 2026-11-12. Phase A (control plane, Strata path wiring) built and tested on CPU; Phase B jobs queued behind
the model campaign (evalq slots 0110+). Research notes: `research/*.md` (every number below is cited there).

## 0. Re-scope (owner inbox 05:00Z-06:47Z)

- **Iterative engine improvement** is the core loop: one engine change per step on a fixed benchmark set
  (`bench/set.json`: Qwen3.5-9B; Gemma4-26B-A4B; Qwen3.8-Flash-Next SSD-tiered, DeepSeek-V4-Flash next), measured with
  one protocol (prompt and decode t/s, peak RAM from the container cgroup, VRAM from the server's buffers, G2 + smoke vs
  the last kept step), kept only if faster with the same quality or the same speed with a bigger model running;
  one line per step in `ITERATIONS.md` (`ae iter-plan`, `ae iter-run`; `ae/iterate.py`).
- **Bigger than memory first:** the engine change in progress is the SYCL port of InferSSD's VRAM expert tier
  (`engine/inferssd`, Apache-2.0 @ 03b8d20a). InferSSD's SSD reader is backend-agnostic and runs on SYCL already; only
  its VRAM tier is CUDA-only, so on Arc every routed expert runs on the CPU sink. Port plan:
  `research/inferssd-vram-port.md` (stage A decode on one card, B prefill, C GPU1 pinned-hot set + GPU0 refill cache,
  owner 06:05Z four-tier placement). Step 001 measures the stock reader against llama.cpp's `--n-cpu-moe` first.
- **Dropped:** Qwen3.6-35B and Ornith-122B (history only; jobs 0112/0113 cancelled by the manager, 0110 by me).
  The Strata path stays in the repo (it serves the qwen35moe / qwen4exp families) but gets no new GPU time now.

## 1. What the owner asked for, and how this design answers it

| Owner requirement (brief + inbox 01:00Z / 01:10Z / 01:25Z) | Answer here |
|---|---|
| One engine, one codebase, not an orchestrator picking separate engines | One repo (`engine/` + `ae/`), one image, one config schema, one launcher; the auto-tuning lives inside it. Two execution paths share it (section 3); merging them into one binary is the roadmap's last step, with evidence for why not first. |
| Strata as the preferred base, Arc first, XMX used | The Strata SYCL engine (MIT, our port) is the fast path and the default for every family it covers; the rest of the architectures run on the ggml SYCL path until a family is ported. |
| Every optimisation a switchable feature with an ablation, merged highest measured gain first, <=3 passes per feature per model | Features are planner levers (section 5); each sealed candidate pair that differs in one lever records a crit ablation verdict (pays / slows / trades / neutral / breaks) in `rules.json`. The store refuses a 4th pass per model. |
| crit for methodology | Physics ceilings, sealed candidates, ablation verdicts and the "preserve" quality budgets come from crit / crit-eval (section 2). |
| Reuse code that works; MIT / Apache / BSD only; LGPL only with care | Licence table (section 8). XeStrata (LGPL) is evaluated, not merged (section 4). |

## 2. crit: reuse vs port (decision with evidence)

crit `6a02d5be38` and crit-eval `3b3a1a7ec2` (both Apache-2.0), read in full in `research/crit.md`.

- **Reused (methodology, re-implemented in stdlib Python, no code copied):**
  - physics ceilings: `ae/ceilings.py` computes a roofline per placement (bytes per tier / bandwidth per tier for
    decode; compute + PCIe streaming per ubatch for prefill) and every prediction is ceiling x learned efficiency;
  - sealed candidates: `ae/store.py` (candidate.json + result.json bound by a sha256 inventory in seal.json; a sealed
    candidate is never rewritten; any change is a new candidate id);
  - ablations: one-lever pairs get crit's verdicts with crit's 3 % noise threshold (`ae/loop.py verdict`);
  - quality budgets: crit-eval `protocol.json` "preserve" tier (PPL ratio <= 1.05, mean KLD <= 0.05, p99 KLD <= 0.5),
    plus top-1 agreement >= 0.90 and the 10-item smoke (`ae/quality.py`).
- **crit-eval itself not run:** its quality path needs reference logits from a torch FP32 run on CUDA and a
  `/v1/crit/score` endpoint no Intel engine has; its speed half works against any OpenAI server, which is what
  `ae/bench.py measure_openai` does (same streaming + usage protocol).
- **crit Core backend not ported:** 61 CUDA files / ~20.7k lines / 192 kernels plus ~81 Triton kernels, built on NVIDIA
  tensor-core building blocks (`mma.cuh`, `formats.cuh`) with no backend interface; HIP/Metal exist but untested in
  their CI; nothing for SYCL. A native SYCL port is several person-months; llama.cpp and Strata already have working
  SYCL kernels for our formats. Decision: no port.

## 3. Architecture

```
            router (noevia-router, Rust)  --[[models]] entries from out/router/*.toml-->
                 |                                                       |
        bin/ae-launch CONFIG (ggml path)                Strata serve/server.py + run config (Strata path)
                 |                                                       |
   llama-server, image combo/prod (SYCL)          engine/launch/strata-engine.sh -> strata-q36 (SYCL, AOT bmg-g21)
                 \_____________________  one control plane (ae/)  _____________________/
     probe -> ceilings -> planner (rules.json priors) -> evalq job -> measure -> quality gate -> seal -> rules update
```

- **Control plane (`ae/`, stdlib Python, 24+ unit tests + fake-docker end-to-end tests):**
  - `gguf.py`, `model.py`: GGUF header + tensor table only (never weights); bytes per class (attention, dense FFN,
    shared expert, routed experts, MTP block), per-layer bytes, KV per layer from the actual `attn_k/attn_v` shapes
    (handles hybrid DeltaNet layers, SWA windows, shared-KV globals, MLA). Calibrated: for Ornith `-ts 36,13
    --n-cpu-moe 29` it reproduces the server log's SYCL0/SYCL1 buffers (12392 / 14294 MiB) to the MiB.
  - `probe.py`: cards (PCI id table, PCIe link of the root port, not the card's virtual 2.5 GT/s switch link), RAM,
    NVMe; measured values (H2D 26.6 / 6.9 GB/s, NVMe expert reads 1.1 GB/s, RAM via `tools/membw.c`) are merged from
    `state/hardware-measured.json`.
  - `planner.py`: enumerates engine path x image x placement x MTP x KV; fit check per card; tiered layout
    (GPU1 fully resident, it must not read host memory over PCIe4 x4; GPU0 takes as many expert layers as fit; the
    rest in RAM; NVMe only beyond the RAM budget); KV policy f16 on GPU -> RAM -> quantise last (owner rule);
    tensor split kept even (the larger share bounds the token), `-ts` biased to GPU0 only for layer split; picks
    reference + best-predicted + one ablation or the best of the other path (<=3).
  - `rules.py` + `rules.json`: facts (with sources), images, engines, observations, lever pairs. Efficiency priors are
    derived from observations on every load (same model geometry > class+image > class > engine > default), so each
    sealed run changes every later plan: the rules file updates itself.
  - `runner.py`, `loop.py`: the evalq job; gate -> seal -> best per model (a challenger must beat the reference by more
    than 3 %) -> observations, lever verdicts, compute-buffer sizes (parsed from logs, used for the next fit) -> router
    entry. Idempotent: an evalq re-queue after the backup-window kill spends no new pass.
  - Re-tune triggers: `ae status` compares the best entry's model fingerprint, image digest and hardware fingerprint
    with the current ones.
- **Strata path (`engine/strata`, MIT, upstream Niko1221/Strata dbb2d168 + our SYCL q36 port f114c85):** serve/server.py
  is a complete OpenAI + Anthropic server (streaming SSE, tool calls, /health, /metrics, logprobs). Our additions:
  `logprobs=K` in the q36 engine (an `LP` line after each `T`, from the logits before penalties; the request takes
  the one-token path, greedy text is unchanged), a tokenizer pack built from the GGUF vocabulary, and a launcher
  that pins the sealed engine flags (the server's drafting logic otherwise rewrites `--mtp` / `--layer-split`).
- **ggml path:** llama.cpp SYCL images (combo = upstream 459ab1cd + our b50 patches: +53 % prefill; prod = dfd8e9bf,
  the only image where tensor split works). Covers every architecture we have.

## 4. Base decision (engine), with evidence

Requirement: Arc first, Strata preferred unless it "can't reasonably cover the architectures we need", broad coverage.

Evidence 1, coverage (`ae` GGUF scan of /srv/noevia-models, 2026-11-12): ~35 GGUFs in ~20 architectures: qwen35 (6),
qwen35moe (5), gemma4 (5), qwen4exp (4), nemotron_h_moe (2), flint, deepseek2 (GLM-4.7), granite, mellum, muse-glimmer,
llama, dory, cohere2moe, olmo2, qwen3, eagle3, gemma4-assistant, embeddings (gemma-embedding2, nomic-bert).
Strata-family SYCL engines cover qwen35moe (our q36 port, all experts resident) and qwen4exp (Flash-Next, tiered); 15
of the ~35 files are in the Strata families, but Ornith (qwen35moe, 60 GB) needs tiering the q36 engine lacks and
qwen35 dense needs a dense path it lacks. momoe adds 11 families but on CUDA/Metal (porting one family's host logic to
the SYCL engine: 2-4 weeks; `research/kernels-arch.md`).

Evidence 2, speed (measured on our cards): Qwen3.6-35B: Strata SYCL MTP3 76.4 t/s decode vs llama.cpp 44-47; but
Strata prefill 487-509 t/s vs combo 1474. Flash-Next 125B: Strata 27-40 t/s vs llama.cpp `--moe-cache` 16-17.

Evidence 3, alternatives:
- **XeStrata** (MistVVK, `721afe51f2`): covers qwen35 / qwen35moe / qwen3moe / qwen4exp / glm5-next with XMX
  (joint_matrix) prefill, tiering, auto split, a 9.1k-line server. Against it today: LGPL-3.0-or-later core (our
  changes to it would be LGPL), refuses icpx (needs a from-source intel/llvm 7+ toolchain, not in our images), JIT
  SPIR-V only (no bmg_g21 AOT), every number from a B70, nothing on B50 / G21. Its per-file build needs several GB,
  beyond devrun's budget, so it must go through evalq. Decision: evaluate by measurement (roadmap R2) in a separate
  process (LGPL kept out of our MIT tree); adopt as the Strata-family path only if it beats our port on q36 / Ornith
  by > 3 % with the gate passing.
- **machx** (Apache-2.0, `d91c08e1e0`): broad arch coverage with XMX kernels, but monolithic per family, tuned for
  B70 (device-name gates, 32-Xe-core work-groups): a kernel source, not a base.
- **llama.cpp fork only**: broadest coverage, but measured 40 % slower decode on q36 than Strata.
- **crit Core**: CUDA only (section 2).

**Decision.** The unit's base is our Strata SYCL tree (MIT) for the families it covers, with the ggml SYCL path inside
the same unit for every other architecture. The planner chooses the path per model by measurement. Strata coverage
grows family by family (roadmap). One binary is a later step: it requires either Strata to load ggml-only families or
libllama to call Strata's MoE decode; both are larger than this run and are scheduled by measured gain.

Owner flag (LGPL): no LGPL code is in this repo. `vendor/` (git-ignored) holds read-only reference clones.

## 5. Features (levers) and the merge order

| Feature (switch) | Where | Measured gain so far | Next step |
|---|---|---|---|
| Strata MoE decode + MTP3 (`engine: strata-q36`, `spec`) | engine/strata | q36 decode 45.95 -> 76.4 t/s (x1.66) | Phase B gate (G2 + smoke + MTP text identity) |
| combo patches (#32058, #31428, BMG-G21 engine count) (`image: combo`) | image | q36 prefill 964 -> 1474 (+53 %) | merge the patches into the Strata prefill (it lacks XMX MMQ) |
| tensor split (`split_mode: tensor`, prod image only) | ggml path | 27B decode +57 %, 35B +6 % | ablated per model |
| llama.cpp MTP (`spec: draft-mtp`) | ggml path | dense 27B x2.4, q36 x1.04, tiered x0.94 (off) | measured on 9B in Phase B |
| tiered placement GPU0 > GPU1 > RAM > NVMe, `--no-warmup`, PCIe-aware `-ts` | planner | Ornith 15 t/s (hand), planner reproduces and packs one more expert layer | Phase B |
| KV spill before quantise | planner | q8 KV costs 8-45 % decode | policy only |
| InferSSD SSD streaming | - | unproven on SYCL (experts on CPU sink; jobs 0100/0101 pending) | read results, then port its expert-pack + prefetch policy to Strata's tier |
| PowerInfer hot/cold placement | - | (none) | knapsack of (layer, expert) by routing frequency for Strata's VRAM cache |
| unsloth MoE cache (`--moe-cache-mib`) | - | measured unusable at Q4 sizes (single-threaded pageable copies) | rejected |

XMX: the decode path is memory-bound (ceiling = bytes / 224 GB/s); prefill is where XMX matters. Strata's q36 SYCL
prefill uses native grouped kernels without XMX MMQ (18 % behind llama.cpp, 3x behind combo). Routes found
(`research/intel-kernels.md`): oneDNN weight-only u4/s8 matmul from a SYCL queue (in our oneAPI 2026.1 image),
sycl-tla BMG mixed-dtype GEMM (BSD-3), llm-scaler ESIMD MoE kernels (Apache-2.0), machx Q4_K XMX GEMM (Apache-2.0,
retune for 16 Xe cores). All need a load-time repack of K-quants. Measuring XMX use: achieved prefill TFLOPS vs the
85 TFLOPS fp16 peak is reported next to the ceiling (`ceiling.pp` vs measured).

## 6. Quality gate

- **G1** (ggml images with `llama perplexity`): `--kl-divergence` against base logits made in the reference's pass on
  the reference's own greedy text (natural, synthetic, deterministic); mean / p99 KLD, PPL ratio, top-1.
- **G2** (every path): 24 fixed synthetic prompts x 32 greedy tokens with top-8 logprobs through `/v1/chat/completions`,
  same template on both sides (prompt token counts compared), compared position by position up to the first
  divergence: top-1 agreement and a lower-bound partial KL. This is what makes Strata and llama.cpp comparable.
- **Smoke**: 10 exact-answer chat items (arithmetic, primes, string reversal, JSON, code output, instruction format,
  fact, syllogism, units). The evals suite's own smoke is Inspect-based (3 items x 11 tasks, sandboxes, ~30 min),
  too heavy for a 3-pass budget; these 10 cover the same categories. A candidate may lose at most 1 item.
- **MTP exactness** (Strata): the same prompts with and without logprobs (one-token path vs speculative path) must give
  identical text.
- Requests are greedy with neutral sampling sent explicitly (Strata's server otherwise applies the model card's
  presence penalty, which changes greedy output).

## 7. Router integration

Output per model: `out/configs/<model>.json` (ggml path, launched by `bin/ae-launch`, which execs exactly the measured
`docker run`) or `out/configs/<model>.strata.json` (Strata server run config), and `out/router/<model>.toml`, a
`[[models]]` entry in the router's existing schema (name, engine, devices, cmd, proxy, health, stop, containers).
Container names are the router's (`nrouter-llama`, `nrouter-strata`), so the router's one-model-at-a-time rule and
removal checks apply unchanged. Names end in `-auto`, so they sit beside the hand-written entries until the owner
switches.

## 8. Licences of every source

| Source | Pinned | Licence | Use here |
|---|---|---|---|
| Niko1221/Strata (+ our SYCL q36 port) | dbb2d168 + f114c85 | MIT | **code**: `engine/strata` (LICENSE kept) |
| crit-labs/crit, crit-eval | 6a02d5be38, 3b3a1a7ec2 | Apache-2.0 | methodology and budgets; no code |
| ggml-org/llama.cpp (+ our combo patches) | images 459ab1cd, dfd8e9bf | MIT | run as images |
| router/engines/strata/sycl/serve/strata-sycl.sh | (ours) | ours | adapted into `engine/launch/strata-engine.sh` |
| MistVVK/XeStrata | 721afe51f2 | LGPL-3.0-or-later AND MIT | evaluated; not merged |
| aflin/momoe | fbcfbe612a | MIT | ideas (expert-cache predictor, family logic) |
| wormley/machx-inference-engine | d91c08e1e0 | Apache-2.0 | kernel source candidate |
| alpha2beta/exl3xpu | 98ad9a80f7 | MIT | ideas (EXL3 format) |
| intel/llm-scaler | 01fbfd742b | Apache-2.0 | kernel source candidate (ESIMD MoE) |
| vllm-project/vllm-xpu-kernels | 1f31a8ecd5 | Apache-2.0 (+BSD-3 files) | kernel source candidate |
| intel/sycl-tla | 7b56b936b8 | BSD-3-Clause | XMX GEMM templates |
| JWLHS/omni-xpu-kernel | cb694edad3 | none | read only |
| intel/ipex-llm | de6bce2713 | Apache-2.0 | archived; historical |
| wici-ai/inferssd | 03b8d20ac8 | Apache-2.0 | ideas (machine profile, expert pack, prefetch) |
| Tiiny-AI/PowerInfer | 8bd56d6990 | MIT | ideas (placement solver) |
| unslothai/llama.cpp | 21f2f9a108 | MIT | measured feature (`--moe-cache-mib`), rejected |
| unslothai/unsloth | 2d3deb5f57 | Apache-2.0 / AGPL `studio/` | ideas only |
| unslothai/notebooks | c834e17416 | LGPL-3.0 | ideas only |
| deepseek-ai/deepseek-harness | e8f7b93a34 | MIT | idea: capability seams = the two paths |
| apache/burr | 36e3ff3048 | Apache-2.0 | idea: the tune loop as explicit state transitions |
| earendil-works/pi, OpenDuet, t3code | 822b37a275, edb912666b, 6a03ef6568 | MIT | irrelevant to the backend |
| odysseus-dev/odysseus | 0276e15f6e | AGPL-3.0-or-later | ideas only, nothing copied |

## 9. Roadmap (by expected measured gain)

1. **R1** Phase B (queued): the 3 models, auto vs hand-tuned, quality-gated.
2. **R2** XeStrata measured on q36 and Ornith (toolchain job via evalq; separate process).
3. **R3** Ornith on the Strata path: port the Flash-Next engine's VRAM expert cache + pinned RAM mirror to the q36
   engine. Flash-Next shows the tier is worth ~2x over llama.cpp's static `--n-cpu-moe`.
4. **R4** XMX prefill for the Strata path: oneDNN weight-only matmul on repacked experts (target: combo's 1474 t/s).
5. **R5** qwen35 dense on Strata (9B, 27B): measure vs ggml path + MTP.
6. **R6** family ports by usage: gemma4, nemotron_h_moe, deepseek2 (momoe host logic + machx kernels).
7. **R7** one binary: Strata server fronts the ggml path through a GEN-protocol engine on libllama (one server, one
   protocol), then link both paths into one executable.

## 10. SSD hot-expert cache (b50-cache, branch `cache`; details in `research/expert-cache.md`)

Scope: Qwen3.8-Flash-Next UD-Q4_K_XL on the InferSSD SYCL tier (015 config): GPU1 pinned hot set (PCIe 4.0 x4),
GPU0 refill cache (PCIe 5.0 x8), RAM cache, NVMe. All new code is Rust (`rust/expert-cache`: routing trace, ranking,
tier simulator, policy overrides, C ABI); C++ is wiring only (5 sink call sites, the SYCL tier's ranked-promotion hook,
the qwen4exp hint input, the RAM half-life), each inert unless its `AE_*` variable is set.

- **Measured first (step 1, 0300):** routing is flat and content-dependent (93.7 % of the 24,576 experts used in 3.6K
  tokens; the hottest 40 % take 84 % of selections; same-layer reuse 36 % from the previous token). Real tier shares:
  GPU0 47 %, GPU1 24 %, RAM (incl. prefetch) 22 %, NVMe ~5 %. At 4K context a decode token spends ~97 ms in the sink
  (CPU 30 / I/O wait 24 / other 43) and ~83 ms outside it (dense graph, 48 GPU<->CPU handoffs, GPU0 contention).
- **Ranking and pinning (step 2):** decided by replaying the real trace through the Rust tier simulator, which matches
  the real GPU0/GPU1 shares within 3 points. A PowerInfer-style knapsack pinned set and LFU/ARC/decay RAM policies all
  stay within ~1 point of NVMe share of today's adaptive policies on unseen prompts (the knapsack loses); the sink's
  existing backup-first rule already makes the RAM tier nearly exclusive. Capacity is the lever (GPU tiers to the
  1.5 GiB/card margin: NVMe 8.8 -> 7.5 %, step 0302).
- **Prefetch (step 3):** the qwen4exp next-layer hint is already wired; 51 % of its reads are used (rank 0 73 %, rank 9
  20 %). Reading the next layer's own hyper-connection FFN mix (`AE_PREFETCH_HINT=nextmix`) lifts that to 67 % (rank 0
  94 %, wasted reads -37 %) but not decode speed (two runs: +2.4 % / -0.9 % bench, 4K paired -1 % / -4 %): the hint's
  extra GPU kernels cost what the hidden I/O saves. Reverted; kept in the source behind its env var.

### Tier 4 (note, not built in Phase 1; measured 0306/0307: does not pay): an Engram-style routing lookup table
Measured on 2.2K bench tokens with token ids in the trace: a table keyed by the token id (or the previous + current id)
predicts a layer's experts with recall@10 of 22-24 %, below the previous token's set (38 %), co-activation (33-35 %)
and the router hint (70-94 % at its top ranks). At ~23 % precision a whole-token prefetch would waste ~3 of 4 reads on a
drive near its ceiling. Routing in Flash-Next depends on context, not on the token identity. The idea as written:
DeepSeek's Engram (the fork already implements its V4.1 tables, `dsv41_engram_prefetch_rows`) makes memory addresses a
function of the token ids alone (hashed n-gram rows), so a lookup is known before the forward pass and can be read
from host memory or SSD ahead of use. The cache analogue is a **routing memory**: a table keyed by
(layer, hash of the last n token ids) whose row holds the experts that context selected before (top-k with counts).
It gives a whole token of lookahead (~80-180 ms: the drive can start on layer 47's experts while layer 0 runs) where
the router hint gives one layer (~1-2 ms), and it costs no GPU work. Size: 48 layers x 2^16 buckets x 16 ids x 2 B =
~100 MB of RAM, learned online from the routing trace (no model change, no quality effect: it only moves reads).
When to build: only if NVMe I/O wait stays a large share after steps 2-3 (today 11-24 ms/token) and the measured
precision is high, because at ~4.45 GB/s every wasted read delays a demand read. First measurement: add the token id
to the trace (one call in the context's decode), then score recall@k and precision of the table against the hint
offline with `aec-analyze`. With a draft head (owner li40: heads on everywhere) the table gains value: the draft tokens
are known one step before their verify pass, so their rows can be read for every layer before the pass starts, where
the router hint sees one layer ahead.
