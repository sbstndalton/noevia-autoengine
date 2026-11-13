# WiCi transport ideas for GPU-CPU and card-to-card traffic (b50-haiku-wici)

Date: 2026-11-13. Scope: read-only research. No GPU jobs, no model downloads, no builds, no code changes.
Author: b50-haiku-wici (Haiku research worker). Every saving below is an estimate, not a measurement.
Ranking is by expected saving divided by effort.

## 0. Bottom line

- **No public wici-ai code implements the product's transport.** The Wi-Fi remoting protocol (delta sync,
  async pipelined commands) is not in any public repo. Nothing can be ported from WiCi itself.
- **The two ideas already exist in our stack, in part.** Experts already move as misses only (delta), and
  layer split already keeps intermediates resident. The real gap is the card-to-card allreduce path under
  tensor split: it is host-staged and it waits on the host. That gap is worth about the 27B's missing 14 ms
  per round to reach 27 t/s (section 3, item A).
- **Backend sampling is already in our llama fork and is switched off for the 27B** (`-bs`, blocked for
  tensor split). It is the cheapest test and it needs no new code for layer-split models. Expected saving is
  small (section 3, item B).
- Everything in section 3 needs a GPU A/B by the lead with the `rust/ae-quick` gate (G1/G2 + smoke).

## 1. wici-ai public repos (GitHub API, read-only, 2026-11-13)

| repo | licence (API SPDX) | language | fork of | transport / async / delta code? | verdict |
|---|---|---|---|---|---|
| inferssd | Apache-2.0 (LICENSE read) | C++ | own (built on llama.cpp, MIT) | Yes, but local only: SSD->RAM->VRAM expert tier, per-slot CUDA events, separate copy streams, deferred uploads, read ring. No Wi-Fi or network protocol. | **Ideas + licence-clean reference.** Own code is Apache-2.0; ggml parts keep MIT (THIRD_PARTY.md). |
| sglang | Apache-2.0 | Python | sgl-project/sglang | Only upstream code. `pipeline_parallelism.mdx` and `ssd_*` Triton kernels are upstream. The `ssd` name here is Mamba "state space duality", not storage. | Nothing to port. |
| vkd3d-proton | LGPL-2.1 | C | HansKristian-Work/vkd3d-proton | No. It is a D3D12-to-Vulkan layer. | Not relevant. LGPL: ideas only. |
| thinkless | **none (no licence)** | TypeScript | own | No. It is an agent supervisor (CLI, prompts, schemas), not GPU code. | Do not copy. No licence means all rights reserved. |
| spatial-album | NOASSERTION | Kotlin | own | No (photo to 3D scene app). | Not relevant. |
| spatial-album-backend | none | Python | own | No. | Not relevant. |

Inside inferssd, the closest code to the owner's idea:
- `engine/ggml/src/ggml-cuda/ssd/vram-tier.cpp`: upload on its own stream, a CUDA event per copy, and sync
  only at phase boundaries (around lines 598-626 and 1118-1120). Comments state that nothing syncs per expert
  (around line 1275).
- `engine/ggml/src/ggml-cuda/ssd/transport.cpp`: pinned staging slots, each with an event that marks its last copy.
- `docs/development/prefill-overhead.md`: GPU placement cost as `fixed_us + ntokens * row_us`, fitted by
  nonnegative least squares from observed timings. Useful as a method (see item G).
- `docs/adr/0005-one-read-ring.md`: one read ring per OS. Not a bottleneck for us (see section 4).
- `engine/ggml/src/ggml-rpc/` and `ggml-virtgpu/`: remoting code. Not checked in depth. It is the nearest thing
  to network GPU transport, but these are upstream llama.cpp-style RPC paths, not WiCi's protocol.

## 2. Our overheads (what the ideas must hit)

From `autoengine/ITERATIONS.md` (lines 28-107), `research/VERIFY-BATCH-PLAN.md`, `DRIVER-RESEARCH.md` and
`PORT-CANDIDATES.md`, plus the lead and b50-cache notes in `agents/`:

- **27B (Qwen3.8-27B UD-Q4_K_XL, 64 layers, tensor split + MTP n=3):** 23.1 t/s decode (017c), mean 2.32 tokens
  per round, so about 100 ms per round. Bandwidth ceiling about 50 t/s (37 ms per target pass at 224 GB/s).
  Reaching 27 t/s at the same acceptance needs <= 86 ms per round (2.32 / 0.086 = 27). **Gap: about 14 ms per round.**
  Tensor split runs with `SYCL_ENABLE_DEFAULT_CONTEXTS=0`, which selects the old host-staged allreduce
  (017b/017c note). The notes name the suspects: cross-card syncs, launches, CPU sampling over 248k logits,
  and verify-width kernels.
- **Flash-Next (SSD tier, head off):** about 83 ms per token outside the 97 ms sink (b50-cache, 06:14Z note;
  "dense graph + GPU<->CPU handoffs"). The sink itself is CPU 30 ms, I/O wait 24 ms, other 43 ms. Tier hits:
  GPU0 47%, GPU1 24%, RAM 22%, NVMe about 5%. The 83 ms figure is from the lead/b50-cache notes, not ITERATIONS.md.
- **Card switches:** layer split switches cards once per token. The KV-only placement switched about 64 times
  per token on the 9B hybrid, at about 0.6 ms each (ITERATIONS 004c). That placement is retired (004b).

Code facts (combo tree, `autoengine/engine/llama/ggml/src/ggml-sycl/ggml-sycl.cpp`):

- Cross-card copies: `memcpy_host_forward` (line 1020) does a blocking D2H copy, a host malloc-free step and a
  blocking H2D copy. `dev2dev_memcpy` (line 1032) picks the path by `GGML_SYCL_DEV2DEV_MEMCPY`.
- Full-queue waits before cross-card copies: `queues_wait_and_throw()` at lines 1098, 1106, 1131 and 1150,
  inside the buffer copy path. The DRIVER-RESEARCH trace (section 2 there) reads the same.
- Allreduce exchange: `ggml_sycl_comm_exchange_fast` (line 8112) and `ggml_sycl_comm_exchange` (line 8184).
  - The fast path needs one SYCL context. It does two host waits per exchange (`e_d2h_0.wait()`,
    `e_d2h_1.wait()`, lines 8151-8152). Its device-side barriers are disabled because of an L0 event leak
    (oneapi-src/level-zero #556).
  - The slow path (used by `SYCL_ENABLE_DEFAULT_CONTEXTS=0`) blocks on D2H and returns only H2D events.
- Graphs: `GGML_SYCL_ENABLE_GRAPH` defaults to 0 (line 456). `measured.md:129` confirms it is off by default.
- Backend sampling: `-bs/--backend-sampling` exists in `engine/llama/common/arg.cpp:2278`. The launcher
  (`ae/`, `rust/ae-plan`, `rust/ae-launch`, `bin/`) does not pass it (grep found no hits; only env-var
  plumbing for draft sampling). `engine/llama/src/llama-context.cpp:1730-1735` refuses backend sampling
  under `LLAMA_SPLIT_MODE_TENSOR` ("using CPU").
- SYCL has a TOP_K op (`ggml-sycl.cpp:1911`, `:2431`, `:3535`, `:7826`). Whether all sampler-chain ops run on
  split buffers is not verified.

## 3. Candidates, ranked by expected saving / effort

Arithmetic uses only numbers from section 2. Unmeasured parts are marked.

### A. Make the card-to-card allreduce cheap (fewer syncs, no blocking hops)

- **What it changes:** the tensor-split allreduce per layer. Replace the two host waits and the staged copies
  with device-ordered events and reusable pinned slots, so that only the activations (n_tokens rows) cross.
- **Where:** `ggml-sycl.cpp` `ggml_sycl_comm_exchange_fast` (8112) and `_exchange` (8184), and the copy path at
  1032 and 1098-1131. Upstream PR #30956 (in our base, commit 2c93f0b6) is the fast path. Upstream PR #32058
  (open, 2026-11-11) reports +6-7% TG for tensor split. DRIVER-RESEARCH rows 3 and 5 cover the same work.
- **Port source:** the upstream code is MIT (llama.cpp). InferSSD's event pattern (vram-tier.cpp) is an idea
  reference, Apache-2.0. **New C++ in ggml-sycl.** Owner approval needed for C++ (PORT-CANDIDATES rule, lead notes).
- **Expected saving (arithmetic):** the gap to 27 t/s is about 14 ms per round. A 64-layer tensor-split model has
  about 2 allreduces per layer (an assumption from the usual tensor-parallel layout; count it first), so about
  128 per target pass. The gap closes if each exchange costs about 0.11 ms or more (14 / 128). **Unmeasured**,
  so this is the test: time the exchange per round.
- **Risk:** the fast path aborts under a shared context (`cmdlist_hw.inl:3310`, 017 notes), and its
  device-side barriers leak L0 events (#556, using the v1 adapter). Gate on G1/G2 and the leak counter.
- **Measure:** step 1 (no code): `ae-quick` on the 017c config with a counter or profile around the exchange.
  Count exchanges per round and their time. If the total is under 5 ms per round, stop here.

### B. Backend (GPU-side) sampling

- **What it changes:** sampling moves onto the device. The benchmark samples greedily (`ae-quick`:
  temperature 0, top_k 1, top_p 1.0), so the device only has to return an argmax (one int per row) for the
  speed probe. Logits for G2 still come back in full.
- **Step 1, zero code:** for layer-split configs (9B, Flash-Next, Gemma), add `-bs` (or
  `LLAMA_ARG_BACKEND_SAMPLING=1`) and A/B with `ae-quick`. It is an "experimental" flag, so the identity
  gate must pass.
- **Step 2, code:** for tensor split, lift the early return at `llama-context.cpp:1730` only if the SYCL backend
  runs each sampler op correctly on split buffers. This is a correctness change.
- **Expected saving (arithmetic):** the copy part is small. Each row is 248k x 4 B = 0.99 MB. A round has n+1 = 4
  rows at n=3, so about 4 MB per round. At 12-14 GB/s that is about 0.3 ms per round; at the 6.8 GB/s GPU1 figure
  it is about 0.6 ms. This matches `research/WICI-TRANSPORT.md` (autoengine, 08:48Z), which puts it at 70-80 us
  per token and under 0.1% of Flash-Next's 83 ms. The CPU sampling work over 248k per row (softmax, top-k) is a
  separate cost that **neither note has measured**. My earlier guess of 3-4 ms per round is unsupported. The
  realistic saving is below 1% unless a timer shows the CPU sampling is much larger. Time the sampler before
  spending effort. The SYCL radix top-k in `ggml/src/ggml-sycl/topk-radix.cpp` (named by WICI-TRANSPORT.md) would
  be the device kernel.
- **Risk:** sampler-chain parity (greedy must match). Under `-bs`, G2's logprobs path must still return full
  top-k. Keep the CPU path behind the quality gate.
- **Effort:** S for step 1, M-L for step 2.

### C. Remove the per-copy full-queue wait (`queues_wait_and_throw` on cross-card copies)

- **What it changes:** each cross-card copy waits for the destination device's whole queue (lines 1098-1131).
  Order the copy with events instead.
- **Where:** `ggml-sycl.cpp` buffer copy path, 1098-1131 (and 1150). Same family as item A. DRIVER-RESEARCH row 3.
- **Expected saving:** zero for layer split (one switch per token). It matters only for tensor split and for any
  KV-split placement, which we have retired. The 9B KV-split case (about 64 switches at about 0.6 ms = about 41 ms
  per token) is the upper bound, and it no longer applies.
- **Risk:** ordering bugs show as wrong output. Gate on G1/G2 and smoke.
- **Effort:** M. Fold into A; do not run it alone.

### D. SYCL command-graph replay for the decode step

- **What it changes:** record one decode pass and replay it, to cut per-kernel launch cost.
- **Test first (env only, no code):** `GGML_SYCL_ENABLE_GRAPH=1` on a layer-split 9B or the 27B. Watch for
  aborts. The graph flag is default 0 and `PORT-CANDIDATES` records graph crashes 3 of 3 with the MTP trim
  upstream, so the MTP path needs a separate test.
- **Expected saving (arithmetic):** launch count is the unknown. Strata notes say about 600 eager launches per
  token on a different engine (`measured.md:131`). At 5-10 us per launch, that is 3-6 ms per token. A 64-layer
  dense model may be more. **Unmeasured**: count launches per pass in a profile first.
- **Risk:** graph bugs and rebuild cost. `mul_mat_id` takes a blocking host wait that disables graphs for MoE
  (`PORT-CANDIDATES` cites fork line 4594; recheck the combo line). Dense 27B is not blocked by that.
- **Effort:** S for the env test; L for real graph replay with updates per token.

### E. Async, out-of-order submission (overlap draft, logits copy and sampling)

- **What it changes:** overlap the MTP draft step with the previous round's logits copy and CPU sampling.
- **Expected saving:** capped by the draft step, which is about 3 ms per round (VERIFY-BATCH-PLAN and notes).
  So the upper bound is about 3 ms per round, about 3%. **Unmeasured.**
- **Risk:** the ggml backend assumes in-order queues. Out-of-order breaks same-queue ordering that the code
  relies on (the comment at line 8108 says in-order queues make the current ordering a no-op).
- **Effort:** M-L. Rank low.

### F. Coalesce small copies

- **What it changes:** merge small transfers into one copy.
- **Expected saving:** allreduce payloads are small (n_tokens x hidden x 4 B, tens to a few hundred KB), so they
  are latency-bound, not bandwidth-bound. Coalescing across layers is impossible because each allreduce depends
  on the previous layer. Within a round the verify rows are already one copy. **Estimated small.**
- **Effort:** M. Fold into A if the exchange count is high.

### G. Measure fixed versus per-row cost per round (method, from InferSSD)

- **What it changes:** fit `fixed_us + n * row_us` for a round, using verify widths n = 1..4 (ae-quick at
  different draft sizes). This tells us whether the 14 ms gap is fixed per-round cost (syncs, launches) or
  per-row (logits, verify kernels) before any code is written.
- **Where:** `ae-plan` (Rust), reusing the least-squares idea in InferSSD `docs/development/prefill-overhead.md`
  (Apache-2.0). No engine change.
- **Expected saving:** none directly. It is what makes A-E decidable. **Cheap, and I would do this first.**

### H. Delta-only transfers: already present

- **Experts:** the tier serves hits from VRAM and RAM and reads only misses from NVMe. Tier hit rates (GPU0 47%,
  GPU1 24%, RAM 22%, NVMe about 5%) mean most expert bytes are already not moved. This is the owner's "send only
  changed data" in effect. The miss-only behaviour is inferred from those hit rates, not read from the upload code.
- **KV and state:** under layer split, KV stays on its card, so there is nothing to delta. Under tensor split only
  activations cross. Nothing to add.
- **One open check:** whether MTP rejection copies state. If it does, that copy is a delta candidate. Not checked.

### I. Keep intermediates resident across layers on one card: already the default

- Layer split switches once per token (ITERATIONS 004b). The 27B tensor split (23.1 t/s) beats layer split
  (14.8 t/s, 013a) in exchange for allreduces, which is why item A matters. Nothing new to add.

## 4. Out of scope or not worth it

- **Host read ring (InferSSD ADR 0005):** the NVMe drive is the limit at about 4.45 GB/s (DRIVER/measured notes),
  not the reader. No gain.
- **Wi-Fi remoting itself:** not relevant to one box. We have no network GPU in the loop.
- **Licence-blocked:** vkd3d-proton (LGPL, irrelevant), thinkless (no licence), spatial-album (not relevant).

## 5. Suggested order for the lead (no GPU run by me)

1. **G** (fit fixed versus per-row cost with ae-quick at n = 1..4): cheap, decides the rest.
2. **B step 1** (`-bs` A/B on a layer-split model, gate G1/G2 + smoke): zero code.
3. **D env test** (`GGML_SYCL_ENABLE_GRAPH=1` on a layer-split model): zero code, watch for aborts.
4. **A step 1** (count and time exchanges per round on the 017c config): only if G says the fixed term dominates.
5. **A, C, F** together, only if step 4 shows the exchange is above about 5 ms per round, and with owner approval for C++.
6. **B step 2** and **E** last.

Each step needs a `rust/ae-quick` row (tg_server decode at 4K, prefill, smoke, identity), with host load noted.
The rule still holds: a decode win that costs prefill more than noise (5%) is reverted.

## 6. Open items

- Layer count and allreduces per layer for the 27B: assumed 64 layers, 2 allreduces per layer. Confirm from the
  GGUF and the graph before using the 128-per-pass figure.
- Exchange cost per allreduce: unmeasured. Item A's saving depends on it.
- Sampling cost on 248k rows: unmeasured. Item B's saving depends on it.
- Launches per pass on SYCL for the 27B: unmeasured. Item D's saving depends on it.
- Whether sampler-chain ops run on split buffers under SYCL: not checked.
- Whether `ggml-rpc` in inferssd is upstream code or changed: not checked.

## Sources

- wici-ai repos (GitHub API): inferssd (Apache-2.0), sglang (fork of sgl-project/sglang, Apache-2.0),
  vkd3d-proton (fork of HansKristian-Work/vkd3d-proton, LGPL-2.1), thinkless (no licence), spatial-album
  (NOASSERTION), spatial-album-backend (no licence).
- inferssd files read: LICENSE, docs/adr/0005-one-read-ring.md, docs/development/prefill-overhead.md,
  engine/ggml/src/ggml-cuda/ssd/{README.md,THIRD_PARTY.md,transport.cpp,vram-tier.cpp (parts)},
  engine/ggml/src/ggml-ssd/gpu/transport.h.
- Local: autoengine/ITERATIONS.md (lines 28-107), research/VERIFY-BATCH-PLAN.md, DRIVER-RESEARCH.md,
  PORT-CANDIDATES.md, research/measured.md (lines 107-131, 154), engine/llama/src/llama-context.cpp:1730,
  engine/llama/common/arg.cpp:2278, engine/llama/ggml/src/ggml-sycl/ggml-sycl.cpp (lines 456, 1020-1150,
  1911-2452, 3535, 7826, 8015-8200), agents/b50-lead.STATUS.md and b50-cache notes (83 ms figure, 27B round).
