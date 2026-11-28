# Council r1, member 4 (Opus): planner, defaults, startup and cold start

Read-only pass, 2026-11-14 ~10:00Z. No GPU, no jobs, no edits outside council/r1. There was no `council/r0/VERIFIED-PLAN.md`
on disk, so I worked from b50-lead.STATUS (last 60 lines), ITERATIONS.md, BACKLOG-ENGINE.md, INTEGRATION-PLAN.md,
the LIVE-TEST-RUNBOOK claim sheet, b50-opus-s0's G0 report (branch b50-opus-s0, research/S0-G0.md), the run
records in state/iterations, and the engine/cachectl/ae-plan source.

## What is already done or rejected (so I do not repeat it)

- S0.1 cachectl, S0.3 load hygiene (`AE_LOAD_HYGIENE`), S0.4 lock (`AE_RAM_EXPERTS`), the 50g cap, `--cache-ram`
  2048, and the CPU-expert prewarm all exist. G0 failed on faults, and locking did not beat plain prewarm.
- `--no-mmap` and dio of the **whole** 76 GB Flash-Next file are rejected (plan §3, S0-G0 fallback (a)), as is
  `--load-mode mmap+mlock`. PORT-CANDIDATES:562 judged direct I/O only as a *decode* fix. Load time and page-cache
  pollution were never measured.
- Two-SSD striping is dropped. io_uring gives +2.4 % raw and ~0 at saturation, so a plain pread pool is enough.
- PLE table (`per_layer_token_embd`, 28.8 GB, 320 M hashed n-gram rows of 90 B): upstream lazy mode already puts
  `MADV_RANDOM` on it (llama-mmap.cpp:756), and prewarm already skips it. Prefetching its rows works out to
  < 2 % of prefill and < 0.5 % of decode (16 lookups/token), so I am not proposing it.
- `--cache-ram` and slot save/restore have been measured, and the router advice is written.

## New evidence from existing logs (no new runs)

| what | 27B (048c, cold file) | Flash-Next (048b, experts 92 % warm) |
|---|---|---|
| `load_model` → `initializing` (server.log) | 0.90 → 18.51 s = **17.6 s** for 17.7 GB at 0.06 % resident = **~1.0 GB/s** | 0.86 → 19.31 s = **18.5 s**; its GPU-bound 10.1 GB (dense 3.8 + GPU experts 6.3) was 0 % resident = **~0.55 GB/s** |
| first request after `listening` | 58 tok in **1736 ms**, then 49 tok in 416 ms | 58 tok in **7784 ms**, then 1742, 1730, and only from task 51 on ~580 ms |
| first 3.6K prefill vs later | 8108 ms vs ~7530 ms (+0.58 s) | - |
| `cachectl prewarm` (34.6 GB CPU experts, runbook step) | - | **35.9-36.6 s cold = 0.95 GB/s** (19.5 s once, partly warm) |

The NVMe does 4.0-4.3 GB/s with a pread pool (plan S5.1 [M]). So every cold-start stage today runs at
**¼ or less of the disk**, and "healthy" comes ~6-8 s before Flash-Next actually answers at speed. Cold start for
Flash-Next today is about prewarm 36 s + load 18.5 s + ~8 s of first-request penalty, so **~60 s**. For the 27B it is
**~19 s**. None of this is on a yardstick: ae-speed adds warm-up decodes before it measures.

---

## 1. Parallel, file-ordered prewarm, overlapped with the container start

**What.** `cachectl prewarm` reads the CPU experts on one thread, expert by expert in rank order, using 4 MiB
`pread`s through the page cache. That gives queue depth 1 and jumps around the file, which is why it runs at
0.95 GB/s. Change it in two ways:

- **(a)** Sort the selected byte ranges by (shard, offset), merge adjacent ones, and split them across N threads
  (default 8). When the budget covers the whole class (true for the live config: 20 378 experts = all CPU experts),
  skip ranking and read the expert tensors whole, in file order.
- **(b)** In the runbook launch, start the prewarm and the container at the same time instead of one after the
  other. Both together read ~45 GB from one disk, so ~11 s is the floor at 4 GB/s.

**Expected gain.** Prewarm 36 s → **~9 s** (34.6 GB at the measured 4.0-4.3 GB/s pool rate). The Flash-Next
cold-start chain (prewarm + load) goes from ~55 s to **~15-20 s** with (b), or ~12 s together with idea 2.
Decode and quality are unchanged: the same bytes end up in the page cache.

**Effort.** S (Rust only, ~60 lines plus tests; one runbook/live_launch line).

**Risk.** Low. For ~10 s it competes for NVMe and CPU with Kev, Laya and embeddings, so run it under
`ionice -c3` and cap the threads. Peak page cache is unchanged.

**Files.**
- `rust/cachectl/src/bin/cachectl.rs`, the `"prewarm"` arm (lines 164-195): build the range list, sort, coalesce,
  `std::thread::scope` workers, add a `--threads` flag. Reuse `sys::read_through`.
- Move the coalescing into a `cachectl::prewarm_plan(...)` fn in `lib.rs` so it can be unit-tested.
- `tools/live_launch.py` / `tools/live_run.py`, the Flash-Next block: spawn the prewarm, then `docker run`, and join
  before the first request.

**Test that proves it.**
- Unit test: for random rank lists and budgets, `prewarm_plan` covers exactly the byte set of the old per-expert
  loop, with no overlap.
- Host-only timing, needing no GPU and one quiet I/O slot: `cachectl drop --class cpu_experts`, then old vs new
  prewarm, ABAB. Gate: secs ≤ 0.35× old, `resident_bytes` of cpu_experts ≥ old.
- A C1 run of the frozen Flash-Next config with the new prewarm: @4K and short within noise of the 0517 numbers
  (18.5).

## 2. Direct I/O for the weights that live on the GPU (27B whole model; Flash-Next hybrid)

**What.** Today GPU tensors are uploaded straight from the mmap (`ggml_backend_tensor_set(cur, data)` in
`load_all_data`, llama-model-loader.cpp ~1862). The driver's memcpy page-faults through the file at low queue
depth (~0.5-1 GB/s). It also leaves the whole file in the page cache: AE_LOAD_HYGIENE only drops those pages after
they have already evicted something.

- **27B:** add `--load-mode dio` to the plan. The fork has it, and the only host tensor is the 0.27 GB
  `token_embd`. The tensor-split meta buffer is not "the default buffer type", so the loader takes its sync
  O_DIRECT path (one aligned read per tensor, then `tensor_set`). That is fine: a large O_DIRECT read keeps many
  bios in flight.
- **Flash-Next:** whole-file dio is wrong, because it would copy the CPU experts and the 28.8 GB PLE table into RAM
  (llama-model.cpp:1709 turns lazy off without mmap). Add a hybrid behind `AE_LOAD_GPU_DIO=1`: keep the mmap for host
  tensors (CPU experts, lazy PLE), and open a second `llama_file(fname, "rb", /*use_direct_io*/ true)` per shard.
  In the `buf_mmap == nullptr` (non-host) branch, read through it into the existing `read_buf` instead of from the
  mapping.

**Expected gain.**
- 27B cold load **17.6 s → ~5-7 s** (17.7 GB at ~3.5-4 GB/s, plus upload at PCIe 5 x8).
- Flash-Next load **18.5 s → ~5-7 s** (10.1 GB).
- Bigger for the system: **no 17.7 GB page-cache sweep when the 27B loads.** Flash-Next straight after a 27B run
  measured 14.27 vs 19.33 @4K warm (045a vs 045d, −26 %). The live runbook and the router both switch 27B → Flash-Next.
  With dio the Flash-Next experts can survive a 27B session, so the next prewarm finds them resident and finishes in
  seconds.
- Output is bit-identical: same bytes, different read path.

**Effort.** 27B: XS (one planner flag). Hybrid: S (~30-40 lines of C++ wiring behind an env switch, matching the
S0.3 style).

**Risk.** Low to medium:
- dio with `-sm tensor`, the MTP head (`ae_mtp_keep_from` / `ae_mtp_ram`) and split shards is untested. The quality
  gate already has the right check (bit-identical tokens and logprobs).
- O_DIRECT needs a filesystem that supports it. `has_direct_io()` falls back, so the risk is only "no gain".

**Files.**
- `engine/llama/src/llama-model-loader.cpp`, `load_all_data` (mmap branch ~1843-1866): add the dio side-file per
  shard next to `files`.
- `rust/ae-plan/src/planner.rs`: add a `load_mode` field in `base_config` / `with(...)`. Set it to `"dio"` when the
  placement has no CPU-resident weight class above ~1 GB, and to `AE_LOAD_GPU_DIO` for n-cpu-moe layouts.
- `ae/launch.py`, `model_args` (emit `-lm dio`); `rules.json` (fact `load_mode_gpu_resident`); and the Python
  planner for parity.

**Test that proves it.**
- (i) Cold load A/B. Run `cachectl drop` on the file, then load mmap vs dio, ABAB. Gate: `load_model→initializing`
  ≤ 0.5× old.
- (ii) Page-cache footprint. Record `Cached_gb` and the Flash-Next `cpu_experts.resident_bytes` (cachectl) before
  and after a 27B load. Gate: the drop is ≤ 1 GB with dio (vs several GB with mmap).
- (iii) Quality: the b50-opus-q harness, 8 × 256 greedy tokens. Gate: identical tokens and logprobs, smoke 9/9.
- (iv) Flash-Next after 27B. ABAB with the 27B in mmap vs dio before it. Gate: Flash-Next prewarm secs and the
  first-window major faults go down.

## 3. "Ready means warm": routed warm-up plus persistent kernel caches

**What.** Flash-Next runs with `--no-warmup`, because the stock warm-up routes every token to every expert
(`cparams.warmup` → `n_expert_used = n_expert`, llama-graph.cpp:1570) and reads the whole file. So its first user
request pays for everything at once:
- kernel JIT (oneMKL GEMM kernels are built from OpenCL C at run time; job 0439 logged "Error during the build of
  OpenCL program");
- the first draft and verify graphs;
- first-touch faults on the 8 % of experts that were not resident;
- page-table population of the mmap.

The 27B has warm-up on, but it only runs a 2-token batch, so the first prefill-size GEMMs still JIT on the first
request (+1.3 s on 58 tokens, +0.58 s on the first 3.6K prefill).

Three changes:
- **(a) `AE_WARMUP_ROUTED=1`.** In `llama_context::set_warmup` (llama-context.cpp:2177), add `value = value &&
  !ae_env_on("AE_WARMUP_ROUTED")`. The InferSSD port already does the same thing for the sink, so warm-up becomes
  an ordinary routed pass. Then drop `--no-warmup` from the plan.
- **(b)** Extend the warm-up block (common/common.cpp ~1512) under the same switch. Run one full ubatch of
  prompt-like tokens (not zeros: zeros route to a few experts only), then one draft + verify step with
  n_max + 1 rows. Then `llama_memory_clear`, which the block already does. The PLE n-gram state lives in the KV
  cells, so the clear covers it.
- **(c)** Mount a host volume for the GPU kernel caches:
  `-v ae-kcache:/kcache -e NEO_CACHE_PERSISTENT=1 -e NEO_CACHE_DIR=/kcache/neo -e SYCL_CACHE_PERSISTENT=1
  -e SYCL_CACHE_DIR=/kcache/sycl`. Containers run `--rm`, so today every start recompiles. Both caches are keyed
  by driver and device, so a driver update only means a miss.

**Expected gain.**
- Removes **~6 s from the first Flash-Next answer**, plus ~1.1 s from each of the next two (7784 / 1742 / 1730 ms
  vs a steady ~580 ms for the same sizes), and **~1.3 s from the first 27B answer**. With (a) and (b) that cost moves
  before `/health`. With (c) the JIT share is removed for good on every later start.
- I cannot split JIT from faults out of the logs, and that is the first thing the test measures. If the JIT share
  is < 0.5 s, drop (c) and keep (a) and (b).
- No quality effect: the warm-up output is discarded and its state cleared.

**Effort.** S. That means a 1-line C++ guard plus ~25 lines in the warm-up block behind the env switch, and the
volume and env as `docker_args` / `env` in the plan. The volume is a docker option on our own container, not a
host change.

**Risk.** Low:
- The warm-up costs one ubatch of prefill at load (~4 s on Flash-Next at 229 t/s, ~2.5 s on the 27B). So time to
  `healthy` gets slightly longer, while time to first useful token gets shorter. Report both.
- A routed warm-up with the head on must not leave MTP state behind. The existing `res->reset_samplers()` plus the
  memory clear cover the main context. Clear the draft context too.

**Files.**
- `engine/llama/src/llama-context.cpp` (`set_warmup`) and `engine/llama/common/common.cpp` (the warm-up block).
- `rust/ae-plan/src/planner.rs:675, 797` (`no_warmup: true` for the tiered and n-cpu-moe variants → `false` plus
  `env.AE_WARMUP_ROUTED`, and the kcache mount in `docker_args`).
- `ae/launch.py` `docker_prefix` (mounts already flow through `cfg.mounts`).

**Test that proves it.**
- A new probe in the bench harness (the same as idea 5's yardstick). Fresh container, `/health`, then 5 identical
  58-token requests with cache-ram 0.
- Gate: request 1 TTFT ≤ 1.3× the median of requests 3-5, for both models. Report time-to-healthy and
  time-to-first-token.
- (c) alone: start twice with the volume; start 2's first-request TTFT must drop by the JIT share.
- Quality: smoke and G2 unchanged, and greedy tokens identical to the no-warm-up run on the 27B.

## 4. Planner memory model: derive the cap from the GGUF instead of the Ornith-era 31 GB

**What.** Flash-Next only runs well because `rules.measured_best` hard-codes `mem_limit_gb: 50`. The physics path,
which every new or unmeasured MoE model (Qwen4 included) would get, still emits **31 GB**:
- `mem_limit()` (planner.rs:634) is `min(ram_tier_cap_gb = 31, cpu_experts + host + 3)`;
- `ssd_tier_variants` sets `ram_tier_cap_gb` directly (planner.rs:675);
- `ram_budget()` (planner.rs:214) mixes the same cap with the 18 GB reserve.

S0 measured what 31g does to Flash-Next: **13.6 / 13.2 @4K vs 16.7-18.5 at 50g** (job 0503), because only ~65 % of
the CPU experts stay resident. The planner also never sets `--cache-ram`, and its 8 GiB default caused the 9-10 GB
MemAvailable drift that tripped the 18 GB watchdog in G0 try 1.

The root error is that the planner treats two different quantities as one:
- **anonymous memory** (KV and compute on the host, `--cache-ram`, locked experts) counts against the 18 GB rule;
- **cgroup page cache** (the mmap'd experts) is reclaimable, so it stays in MemAvailable.

Split them:
- `anon_gb = host_compute + host_kv + cache_ram + locked`, which must fit under MemAvailable − 18;
- `mem_limit_gb = ceil(cpu_experts + host_dense + lazy_margin + anon_gb + headroom)`, bounded by
  MemAvailable − 2 at plan time. Here `lazy_margin` is small: PLE pages are 4 KiB random, so no 28.8 GB.

Set `cache_ram_mib` explicitly from a rules fact (2048, as frozen). Emit the load mode (idea 2), the warm-up
(idea 3) and the prewarm class list in the plan. The launch config should come out of the planner, not out of
hand-edited frozen.json flags.

**Expected gain.** On models without a measured_best entry, about +30 % @4K (31g → 50g on Flash-Next: 13.2 → 16.7-18.5
cold, 0503). It also removes a class of watchdog trips (cache-ram drift). The frozen demo config is unchanged,
because the planner should reproduce it. This is "one build fits all" for the defaults as well as the binary.
Repeats like 4e237d0 (where the planner silently fell back to physics) would then cost little, because physics is
no longer far off.

**Effort.** S-M. Rust `planner.rs` plus `rules.json` facts and the Python mirror (`ae/planner.py`). BACKLOG U5 says
loop.py still calls the Python planner, so parity is required until that port is done.

**Risk.** Low. It only changes plans, and the measured_best override still wins for the two Phase 1 models. One
risk: a bigger cap on a small-RAM future host. The MemAvailable − 2 bound and the anonymous check against 18 GB
cover it.

**Files.**
- `rust/ae-plan/src/planner.rs`: `mem_limit`, `ram_budget`, `ssd_tier_variants` (:665-675), the n-cpu-moe variants
  in `enumerate_variants` (:797-818) and `base_config` (`cache_ram_mib`).
- `rust/ae-plan/src/model.rs` / `gguf.rs`: expose the S0.5 class bytes (experts / embed-lazy / dense host) the way
  `ae sizing` already computes them.
- `ae/launch.py` `model_args` (emit `--cache-ram`); `rules.json` (retire `ram_tier_cap_gb` or rename it
  `ssd_tier_cap_gb` for the sink only; add `cache_ram_mib`); `ae/planner.py` for parity.

**Test that proves it.**
- Rust unit tests on the real Flash-Next header, with no weights read. With `measured_best` removed, the physics
  plan for Flash-Next ncm 42 gives `mem_limit_gb` in [46, 54] and `cache_ram_mib` = 2048. The 27B gives `mem_limit_gb`
  = null, `load_mode` = dio. A synthetic model whose CPU experts exceed RAM still gets the SSD-tier variant with its
  own cap.
- Rust/Python parity suite green.
- One C1 run of the planner's own physics pick for Flash-Next (measured_best disabled). Gate: @4K within 5 % of
  the frozen config.

## 5. A cold-start yardstick (`ae-cold v1`) and a switch-cost term in the planner

**What.** No yardstick covers what the user feels after a model switch: ae-speed warms up first, and the claim
sheet's "Cold-start 16.7-18.5" is decode speed, not time. Add one probe. Start from a defined cache state: (A) right
after the other model ran, and (B) after `cachectl drop`. Record:
- t_container (start to process up);
- t_load (`load_model` → `initializing`);
- t_prewarm;
- t_healthy;
- TTFT and decode of request 1 vs the steady state.

All of these can be parsed from server.log lines that already exist, as above. Feed `switch_s` into `predict()` as
a secondary key: on a tie inside the noise on tg@4K, rank by pp and then by switch_s.

**Expected gain.** On its own there is no speed gain. But it is the gate for ideas 1-3, which are invisible on
ae-speed, and it turns one open S1 result into a decision. ncm34 vs ncm42 tied on decode (0522: the pairs
disagree) but gave **+15 % prefill in both pairs**. ncm34 also holds 26.6 vs ~34.6 GB of CPU experts, so it has 8 GB
less to prewarm and keep resident: about −2 s of prewarm after idea 1, more before it, and more headroom under the
50g cap. With a switch-cost term the planner can make that call from measurements instead of by hand.

**Effort.** S. `ae/bench.py` (new `cold` probe; `wait_healthy` already times health) and
`ae/c1.py` (cache state before load already exists) plus `rust/ae-plan/src/planner.rs` `predict` / candidate
ordering, and YARDSTICK.md.

**Risk.** Very low. It is measurement only, and the probe runs inside the existing evalq job budget.

**Test that proves it.**
- The probe's parser is unit-tested on the saved 048b and 048c server.logs. It must reproduce 17.6 s / 18.5 s load
  and 1736 / 7784 ms first requests.
- One AB job on the frozen config gives the baseline row that ideas 1-3 must beat.

---

## Suggested order

1. Idea 5's parser (no GPU) plus idea 1 (no GPU; a host I/O slot only).
2. Then one GPU job for 2 (27B `-lm dio` is a flag) and 3(a, c).
3. Then idea 4 in the planner, so the defaults carry all of it.

Combined target for a Flash-Next model switch: **~60 s → ~20 s to first useful token**, and 27B **~19 s → ~8 s**.
Steady-state speed and quality would be unchanged; every change above is bit-identical by construction.
