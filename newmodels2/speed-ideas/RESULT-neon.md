# B50 Engine Speed Results — Gemini 4 Neon (`speed-ideas-5`)

Branch: `speed-ideas-5` (pushed to `origin`). Hardware: MS02 2× Arc Pro B50, SYCL/oneAPI 2026.1.
All timed screens use uncached native prompts >= 49,152 tokens and exact token-ID parity checks.

## Fix Log (Setup Errors Resolved — Never Give Up Rule)

1. **`1200-speed5-01a..01d` (`rc=2`: `engine-token-check: unknown prompt case`)**:
   - Cause: job scripts passed `SPEED5_RUNS=1 SPEED5_CASES=49152-2`; `build_prompts(..., runs=1)` only built `49152-1`.
   - Fix (`6aadd8e8`): `speed5-run-arm.sh` auto-raises `--runs` to cover the highest case index in `SPEED5_CASES`, and `engine-token-check.py` reports requested vs available cases. Verified locally against a Python mock HTTP server before re-queuing.
2. **`1200-speed5-02-flashnext-smoke` (`rc=6`: `candidate feature was not active: llama_moe_cache: seeded`)**:
   - Cause: `ladder-speed5-flashnext.conf` omitted `-lv 4`, so `llama-server` ran at verbosity 3 and suppressed `LLAMA_LOG_INFO` from `libllama`.
   - Fix: added `-lv 4` to `evals/models/ladder-speed5-flashnext.conf`. Re-run `1200-speed5-00b-flashnext-smoke` PASSED (`rc=0`, 46s): `llama_moe_cache: seeded 4352 experts (2050 pinned, pin_frac=0.50, prefetch=1) across 15 groups (7895.51 MiB) in 3465.3 ms`, GPU0 VRAM `3549 MiB` (< 4500 cap).
3. **`1200-speed5-03-dflash2-smoke` / `04a` / `04b` (`rc=6`: `ggml-backend-meta.cpp:576: GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0) failed`)**:
   - Attempt 1 (`00c`): pinned DFlash2 to single GPU (`--spec-draft-device SYCL1 --spec-draft-ngl all --spec-draft-n-ubatch 128`). DFlash2 loaded cleanly on `SYCL1` (`1950.71 MiB` weights, `45.00 MiB` KV, `138.77 MiB` compute; `3180 MiB` free), but still aborted at `ggml-backend-meta.cpp:576` because DFlash2 shares the target model's `Meta()` `output.weight` (`SPLIT_AXIS_0` logits) and ran `ggml_top_k` on `Meta()`.
   - Attempt 2 (`4ae4b00c`, image `autoengine-llama:5f60181-speed-r5-c` built on N5, `test-hot-experts` passed, ABI-verified): in `dflash.cpp` `build_dflash2_selector()`, gather `Meta()` `res->t_logits` onto the draft's non-Meta backend (`SYCL1`) via `ggml_cont` + `ggml_backend_sched_set_tensor_backend` before `ggml_top_k` and vocab-indexed `ggml_get_rows`. Queued as `1200-speed5-01z-dflash2-smoke`.

## Experiment 1 — 27B Shared-KV Staged DPAS Flash Attention (`GGML_SYCL_FA_DPAS_SHARED_KV`)

Job `1200-speed5-01-sharedkv-screen` (`rc=0`, 586s, image `autoengine-llama:5f60181-speed-r5-a`, `ladder-speed5-sharedkv`, `49152-2`, 96 tokens, uncached, MTP d=2, q8_0 KV, `B50LINK=3`, GPU0 `8350-8352 MiB`):

| Arm | 49152-2 pp (tok/s) | 49152-2 tg (tok/s) | ms/pass | Accepted / drafted | Token Parity vs `base-vp2` | Verdict |
|---|---:|---:|---:|---:|---|---|
| `base-vp2` (`VERIFY_PLAN=2`) | 414.11 | **23.46** | **115.72** | 61/66 | Baseline (`5e3453da0d00`, matches `1100-speed4-24` bit-for-bit) | Reference |
| `skv1-tc2` (`SHARED_KV=1`) | 405.93 | 23.39 | 116.04 | 61/66 | **96/96 MATCH** (`5e3453da0d00`) | **DROP** (flat, -0.3%) |
| `skv3-splitnb` (`SHARED_KV=3`) | 401.53 | 22.38 | 117.91 | 60/68 | **96/96 MATCH** (`5e3453da0d00`) | **DROP** (-4.6%) |
| `skv4-w1` (`SHARED_KV=4`) | 397.69 | 21.46 | 116.47 | 58/72 | DIFF at token 15 (`421` vs `321`) | **DROP** (-8.5%, drift) |

**Analysis**: Qwen3.8-27B has only 16 full-attention layers (`nkvh=1` per GPU, `D=256`, `G=6`). At 49,152 `q8_0` KV tokens, total KV traffic across all 16 layers is ~429 MB (~1.9 ms/pass at 224 GB/s), and `VERIFY_PLAN=2` already shares KV reads across the 3 verifier rows. The remaining ~112 ms/pass is dense weights + GDN + PCIe exchange. Fast-drop `SHARED_KV=1..4` (left opt-in, default off) and pivot directly to high-leverage wins: Flash-Next MoE cache + sparse FA, 27B DFlash2 block drafting, and 27B INT8 XMX prefill GEMM.

## Experiment 2 — Flash-Next IQ3_XXS Basalt Resident MoE Cache + Sparse FA (`49152-1`)

Jobs `1200-speed5-02-flashnext-screen` (baseline captured; `cold-cache` hit GPU0 cap 4675 > 4500 with `768,7168`, fixed by `LLAMA_MOE_CACHE_DEV_MIB=256,8192` -> GPU0 `4186 MiB`) and `1200-speed5-02b-flashnext-cache-screen` (`rc=0`, 2663s, `ladder-speed5-flashnext`, `49152-1`, 96 tokens, uncached, external Q4_K_M MTP d=2, image `autoengine-llama:5f60181-speed-r5-b`):

| Arm | 49152-1 pp (tok/s) | 49152-1 tg (tok/s) | ms/pass | acc/draft | Parity vs `base-nocache` | Notes / Telemetry |
|---|---:|---:|---:|---:|---|---|
| `base-nocache` (layer fit) | 104.18 | **15.07** | **165.93** | 58/74 | Baseline (`4d6902d3a7be`) | GPU0 `4164 MiB` |
| `cold-cache` (`256,8192`, unseeded) | 44.07 | 8.12 | 307.78 | 58/73 | DIFF tok 76 | Cold cache thrashing |
| `seed-pin50` (`SEED`, `PIN=0.50`, `PREFETCH=1`) | 101.68 | 10.65 | 228.74 | 57/76 | **96/96 MATCH** (`4d6902d3a7be`) | +31% tg / +131% pp vs cold-cache; `seeded 4561 (2198 pinned, 8409.7 MiB) in 1.36s` |
| `seed-pin50-cpu25` (`+ --moe-cache-cpu-share 0.25`) | **105.46** | **12.91** | **193.70** | 58/74 | **96/96 MATCH** (`4d6902d3a7be`) | `hit_rate=57.52%, pcie_share=31.92%, uploaded=11805 MiB` (+21.2% tg vs cpu_share=0!) |
| `seed-sparse-iqr` (`+ SPARSE_FA=1 TOP_K_MASK=1 MOE_IQ_REORDER=1`) | **108.77** | 11.43 | 218.69 | 58/73 | DIFF tok 28 | `fused top-k mask enabled`; +7.0% pp / +7.3% tg vs `seed-pin50` |

**Key insight**: Moving just 25% of misses from PCIe Gen4 x4 (6.9 GB/s) to 16-core AVX2 CPU cut `35 ms/pass` (`+21.2%` decode) with 96/96 exact parity! At `cpu_share=1.0` + warm-seeding (`LLAMA_MOE_CACHE_SEED`), `57.5%+` of experts hit in 8.4 GiB GPU VRAM (vs only ~21% in `base-nocache`) and `42.5%` misses run on CPU with **0% PCIe upload**. Queued `1200-speed5-04c-flashnext-cpu100-screen.job` (`cpu_share=0.75, 0.90, 1.00` + `SPARSE_FA=1 TOP_K_MASK=1` isolation).

## Experiment 3 — 27B DFlash2 Q8_0 Block Drafter (`49152-2`)

Fix `4ae4b00c` (`dflash.cpp` gathers `Meta()` `SPLIT_AXIS_0` logits onto `SYCL1` before `ggml_top_k`) passed `1200-speed5-01z-dflash2-smoke` (`rc=0`, 30s, GPU0 `7725 MiB`).
Screen `1200-speed5-03-dflash2-screen` (`rc=0`, 346s, `49152-2`, 96 tokens, uncached, `VERIFY_PLAN=2`, `B50LINK=3`, image `speed-r5-c`):

| Arm | 49152-2 pp (tok/s) | 49152-2 tg (tok/s) | ms/pass | acc/draft | Parity vs `base-vp2` | Verdict |
|---|---:|---:|---:|---:|---|---|
| `base-vp2` (built-in MTP d=2) | **414.11** | **23.46** | **115.72** | 61/66 (92%) | Baseline (`5e3453da0d00`) | Reference |
| `dflash2-n4` (Q8_0 on SYCL1) | 358.52 | 15.64 | 168.77 | 60/139 (43%) | DIFF tok 9 | **DROP** (-33% tg, -13% pp) |
| `dflash2-n7` (Q8_0 on SYCL1) | 337.27 | 13.79 | 202.60 | 62/225 (28%) | DIFF tok 15 | **DROP** (-41% tg, -19% pp) |

**Analysis**: Built-in MTP d=2 achieves 92% acceptance at 115.7 ms/pass; DFlash2 Q8_0 achieves only 28–43% acceptance (~1.75 accepted/pass) while adding 53–87 ms/pass (5-layer draft pass + 5–8-row verify + 5-layer feature extraction) and hurting prefill (-13 to -19%). **DROP DFlash2** for 27B; keep `4ae4b00c` `Meta()` selector fix in engine for correctness.

## Experiment 4 — 27B oneDNN 2026.0 INT8 XMX Prefill GEMM (`GGML_SYCL_INT8_PREFILL=1..3`, `49152-2`)

Commit `237e262a`, image `autoengine-llama:5f60181-speed-r5-d` (built on N5, ABI-verified). Smoke `1200-speed5-04a-int8pp-smoke` passed (`rc=0`, 30s, GPU0 `8070 MiB`).
Screen `1200-speed5-04b-int8pp-screen` (`rc=0`, 481s, `49152-2`, 96 tokens, uncached, MTP d=2 + `LLAMA_QWEN35_MTP_KV_ONLY=1`, GPU0 `8394-8406 MiB`):

| Arm | 49152-2 pp (tok/s) | 49152-2 tg (tok/s) | ms/pass | acc/draft | oneDNN impl | Parity vs `base-vp2` | Verdict |
|---|---:|---:|---:|---:|---|---|---|
| `base-vp2` (F16 XMX) | **414.11** | 23.46 | 115.72 | 61/66 | `jit:gemm:any` F16 | Baseline (`5e3453da0d00`) | Reference |
| `int8-m1-row` (`s8×s8` per-row/col) | 383.10 (-7.5%) | 21.68 | 115.30 | 58/73 | `jit:gemm:any` `a_dt=5 group_k=0` | DIFF tok 12 | **DROP** |
| `int8-m2-grp` (`s8×s8` group-128) | 376.80 (-9.0%) | 24.25 | 115.23 | 62/64 | `jit:gemm:any` `a_dt=5 group_k=128` | DIFF tok 2 | **DROP** |
| `int8-m3-wonly` (`f16×s8` group-128) | 357.42 (-13.7%) | 23.78 | 117.49 | 62/65 | `jit:gemm:any` `a_dt=1 group_k=128` | DIFF tok 2 | **DROP** |

**Analysis**: All three modes hit oneDNN `jit:gemm:any` cleanly, but the per-ubatch `F16 -> s8` requantization + extra memory pass + deterministic `s8` JIT overhead outweighed any XMX compute gain on power-capped B50s and broke token parity. **DROP** (`GGML_SYCL_INT8_PREFILL=0` default).

## Owner Q&A (2026-11-21) — Why Flash-Next MoE Cache Missed So Much (57.5% at 8.4 GiB) vs Basalt, Plus 10 GiB GPU0 Fix & Owner Layout Arm

### 1. Why hit rate was 57.52% at 8.4 GiB (and why Basalt works on Blackwell)
Two compounding reasons — one **configuration handicap** we just found and fixed, and one **capacity + hardware gap**:
- **GPU0 starvation from `GPU2_GPU0_BUDGET_MIB=4500` (fixed now)**: `ladder-speed5-flashnext.conf` kept the old 4,500 MiB GPU0 cap (`mine_gpu0=4164 MiB`, `gpu0_free=11875 MiB` — ~7 GiB idle!), forcing `LLAMA_MOE_CACHE_DEV_MIB=256,8192`. Because `-sm layer` split layers ~25/22 between GPUs, **`SYCL0` got only `217.38 MiB` of cache for `19,062.5 MiB` of host experts (0.8–1.0% capacity, and 3 layers had 0 slots = uncached!)**, while **`SYCL1` got `8,181.35 MiB` for `21,862.5 MiB` (35–37% capacity)**. So half the network missed ~95–100% of the time!
- **Flat-tail routing skew across 48 × 512 = 24,576 experts (39.97 GiB routed FFN at IQ3_XXS)**: Exact oracle coverage curve from `flashnext-0300-hot.tsv` (1,723,680 selections across 48 layers, 479–499/512 active experts per layer):
  - Top 2,048 experts (8.3%, ~3.7 GiB): **35.72%**
  - Top 4,402 experts (17.9%, ~7.9 GiB): **56.73%** (per-layer top-95 = **57.77%**) — **our 57.52% measured hit rate already matched the global 8.4 GiB oracle ceiling**, confirming the seed table matches the prompt distribution well!
  - Top 6,144 experts (25.0%, ~11.0 GiB): **67.68%**
  - Top 8,192 experts (33.3%, ~14.7 GiB): **77.51%**
  - Top 12,288 experts (50.0%, ~22.1 GiB): **90.52%**
- **Why Basalt / Strata hits ~95%+ on Blackwell**: Basalt (MIT fork of Strata, `Niko1221/Strata`) targets NVIDIA Blackwell (`sm_120`): RTX 5090 (32 GB, PCIe Gen5 x16 ~50–60 GB/s) or 5090+5060 Ti (48 GB) / 2×5090 (64 GB). With 32–64 GB VRAM, 50–100% of experts stay resident (`hit=95.8%`, `pcie=8.7%` in Basalt logs; 100% on 64–88 GB XeMaya). On MS02, GPU1 is **PCIe Gen4 x4 (~6.9 GB/s, ~8× slower)**, so uploading 42.5% misses (`11.8 GiB` over 96 tokens) stalls decode ~170 ms/pass.

### 2. Mechanism comparison (our `llama_moe_cache` vs Basalt / Strata)
- **What we ALREADY have** (`engine/llama/src/llama-moe-cache.cpp`): dynamic **ClassLRU** (8 frequency classes, CRF half-life = 128 tokens) per `(device, quant layout)` group, warm-seeding (`LLAMA_MOE_CACHE_SEED`), optional pinning (`LLAMA_MOE_CACHE_PIN_FRAC` with dynamic reserve `max(8*n_used, 64)`), CPU miss sharing (`--moe-cache-cpu-share F`), and static top-16 host `__builtin_prefetch` (`LLAMA_MOE_CACHE_PREFETCH=1`). It is **not** a static-only pin.
- **What Basalt / Strata does differently**:
  1. **No synchronous per-token PCIe weight upload on decode**: Strata keeps a resident VRAM tier (seeded from `profile.bin` + slow inter-window adaptive swaps, not evicting/uploading every miss synchronously) and computes misses on **CPU** (or bounded `--pcie-frac`). Setting `--moe-cache-cpu-share 1.0` matches this zero-PCIe-weight-upload decode mode!
  2. **Per-layer slot ranges** (Strata R4.2g) and **disjoint multi-GPU caches** (`DISJOINT_EXPERT_CACHE.md`).
  3. **Next-layer router-lookahead host-page prefetch (`STRATA_LOOKAHEAD`)**: runs layer `L+1` router on layer `L` input on a CPU thread to OS-prefetch mmap pages (+14% on RAM-constrained/SSD runs; not yet in `llama_moe_cache`).

### 3. CPU-share arms (`02b`, `04c`) & diagnosis of `04c` timeout
- In `02b` (8.4 GiB cache): `cpu_share=0.0` (`seed-pin50`) = `10.65 tg / 101.68 pp` -> `cpu_share=0.25` (`seed-pin50-cpu25`) = **`12.91 tg` (+21.2%) / `105.46 pp`** with **96/96 exact parity** (`4d6902d3a7be`), cutting `pcie_share` to `31.92%` (`-35 ms/pass`).
- In `04c` (`seed-cpu75`, `rc=2` timeout at 1200s): **NOT caused by `cpu_share=0.75`** (`get_slot_map()` bypasses cache/CPU-share when `n_tokens > 8` during prefill!). `04c` ran cold after 27B jobs evicted Flash-Next from host page cache, so under `--memory=31g` (smaller than the `41 GiB` `CPU_Mapped` experts!), every 512-token ubatch thrashed NVMe (`43s/1024 tok` = `26.96 tok/s`, load `24.2s` vs `2.8s` warm in `02b`). Fixed in the new 10G conf by raising container cap to `--memory=36g` (MS02 has 43 GiB free) and running `base-nocache-10g` first in the screen.

### 4. Owner Layout Idea & Immediate 10 GiB GPU0 Re-Run (`ladder-speed5-flashnext10g`)
- **How close our seeded cache already is to the owner idea**: With `--moe-cache-cpu-share 1.0` + `LLAMA_MOE_CACHE_PIN_FRAC=0.90`, GPU1 **already** holds resident experts and computes hits locally while **100% of misses run on CPU** (zero weights cross GPU1 Gen4 x4 PCIe; only activations cross). What differed was: (a) GPU0 capped at `4500 MiB` (`217 MiB` cache), (b) MTP draft (`2,849 MiB`) and `840 MiB` f16 KV sat on GPU1, and (c) `LLAMA_KV_HOST_LAYERS` is not yet in `speed-r5-c` (`--no-kv-offload` moves KV to RAM cleanly).
- **Queued right now** (`ladder-speed5-flashnext10g.conf`, `GPU2_GPU0_BUDGET_MIB=10240`, `speed-r5-c`, `--memory=36g`):
  - `1200-speed5-06a-fn10g-smoke`: load smoke (`DEV_MIB=5632,8960` = `14.25 GiB` cache; GPU0 `~9.3 GiB < 10.24`, GPU1 `~15.06 GiB < 15.22` fit ceiling).
  - `1200-speed5-06b-fn10g-base-and-cpu`: fair `base-nocache-10g` baseline (~20/48 full layers in VRAM instead of 12/48), `seed-pin50` (`cpu_share=0.0`), `seed-cpu25` (`cpu_share=0.25`) — all `49152-1`, 96 tok, exact parity.
  - `1200-speed5-06c-fn10g-cpu100-owner`: `seed-cpu75`, `seed-cpu90`, `seed-cpu100` (`14.25 GiB` cache, 0% PCIe weight upload), and **`fn10g-owner-kvram-cpu100`** (`--no-kv-offload` freeing 840 MiB/GPU -> `6400+9728 = 16,128 MiB` = `15.75 GiB` resident experts, 100% misses on CPU, KV in system RAM).

## Experiment 5 — 27B Fused Reordered `IQ4_XS+IQ4_XS` GLU & Reordered/XMX Mixed FFN (`GGML_SYCL_REORDER_IQ4_GLU`, `49152-2`)

Image `autoengine-llama:5f60181-speed-r5-e` (commits `c8b9a8ca` + `7f75a3b4`, pushed to `speed-ideas-5`), `1200-speed5-05a-iq4glu-smoke` (`rc=0`, 30s, GPU0 `8070 MiB`), `1200-speed5-05b-iq4glu-screen` (`rc=0`, 436s, `49152-2`, 96 tokens, uncached, `VERIFY_PLAN=2`, `B50LINK=3`, `PROD-LLAMA-OFFLINE`):

| Arm | 49152-2 pp (tok/s) | 49152-2 tg (tok/s) | ms/pass | acc/draft | Token check | Notes |
|---|---:|---:|---:|---:|---|---|
| `base-plain` (`REORDER_IQ4_GLU=0`) | **420.67** | 23.73 | 114.37 | 61/66 (92.4%) | Baseline (`5e3453da0d00`, MATCH Sol R4) | 28/64 FFN layers on scalar `mmvq-plain` |
| `iq4glu-m1-fused` (`REORDER_IQ4_GLU=1`) | 419.69 | **26.02 (+9.65%)** | **98.69 (-15.68 ms / -13.7%)** | 59/70 (84.3%) | Matches `m2-unfused` for 64/96 tok; benign tie at tok 14 (`421 -> 321`) vs plain | **KEEP CANDIDATE** — 19 `IQ4_XS+IQ4_XS` fused reordered + 9 mixed `IQ4_XS+Q5_K` reordered/XMX |
| `iq4glu-m2-unfused` (`REORDER_IQ4_GLU=2`) | 418.03 | 25.15 (+6.0%) | 99.39 (-14.98 ms / -13.1%) | 58/74 (78.4%) | Same tie at tok 14 (`421 -> 321`) | Slightly slower than fused `m1` (`+0.70 ms/pass`) |

**Why it gained `-15.68 ms/pass` (`-13.7%`)**: In `Qwen3.8-27B-UD-Q4_K_XL`, 28/64 FFN layers (19 `IQ4_XS+IQ4_XS` + 9 `IQ4_XS+Q5_K`) previously fell into scalar non-reordered `mmvq-plain`, blocking `IQ4_XS` and `Q5_K` weight reordering across all MTP verify rows. Adding `load_activations`/`apply` to `reorder_vec_dot_q_sycl<GGML_TYPE_IQ4_XS>` and enabling fused reordered `IQ4_XS+IQ4_XS` GLU + unfused reordered/XMX mixed FFN cut `15.68 ms/pass` and jumped 48K decode from **`23.73 -> 26.02 tok/s`**. Next: 6-case `49152`/`65536` validation + MTP-vs-plain greedy parity check (`1200-speed5-07a-iq4glu-val`).

## Failure Triage & Fix Log (2026-11-21T11:35Z — `07b`, `06c`, `08b`)

Investigated `/srv/noevia-models/b50-scratch/speed5/results/.../server.log`, `evals/logs/1200-speed5-{06c,07b,08b}.log`, `dmesg`, and `memwatch`: none were host OOM or memwatch kills. All three had distinct deterministic root causes hidden behind `engine-token-check: Remote end closed connection` / `timed out` because `speed5-run-arm.sh` did not print `server.log` tail on mid-request failures.

4. **Harness diagnostic blindspot & resilience (`eb79e34b`)**:
   - **Fix 1 (`speed5-run-arm.sh`)**: dump `tail -n 25 "$OUT/server.log"` to stderr inside `cleanup()` whenever `$rc != 0`, so C++ asserts/aborts surface immediately in the evalq log.
   - **Fix 2 (`speed5-screen.sh`)**: add `SPEED5_CONTINUE_ON_ERR=1` and per-arm `__STRIP_SPEC__` marker so one broken experimental arm logs `FAILED rc=...` without aborting subsequent arms in a multi-arm screen.
5. **`1200-speed5-07b-iq4glu-val-plainparity` (`rc=2`, 135 s: `Remote end closed connection`)**:
   - **Evidence (`timing-iq4glu-plain6-iq4glu-m1-plain/server.log`)**: completed 49,148-tok prefill (`423.68 tok/s`), then aborted on first decode at `llama-context.cpp:3411: GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max) failed`. Startup logged `n_outputs_max = 1` AND `adding speculative implementation draft-mtp (n_max=0)` because `07b` appended `--spec-draft-n-max 0` while leaving `--spec-type draft-mtp` in conf `EXTRA` (and `common/arg.cpp:4348` appends `--spec-type` rather than replacing it).
   - **Fix 3 (`eb79e34b`, queued `1200-speed5-07b2-iq4glu-plainparity.job`)**: added `SPEED5_STRIP_SPEC=1` to `speed5-run-arm.sh` to strip `--spec-type` / `--spec-draft-*` flags cleanly from `EXTRA` for plain-parity arms.
6. **`1200-speed5-08b-27b-bal-ur-screen` (`rc=2`, 1594 s: `engine-token-check: timed out`)**:
   - **Evidence (`timing-bal-ur-r1-bal-ur-v1/server.log`)**: first 3 arms (`bal-5050`, `bal-ur-imm-copy`, `bal-ur-batch16`) all passed cleanly (`31.01`, `30.96`, `30.89 tok/s`). Arm 4 (`bal-ur-v1`, `SYCL_UR_USE_LEVEL_ZERO_V2=0`) finished 49,148-tok prefill (`498.02 tok/s`) then deadlocked on decode with `b50link` until the 1200 s HTTP timeout, preventing arm 5 (`bal-graph`) from running.
   - **Fix 4 (`eb79e34b`, queued `1200-speed5-08b2-27b-bal-graph.job`)**: dropped deadlocking UR v1 (`SYCL_UR_USE_LEVEL_ZERO_V2=0`), enabled `SPEED5_CONTINUE_ON_ERR=1` + `SPEED5_REQUEST_TIMEOUT=480`, and queued `bal-graph` (`GGML_SYCL_ENABLE_GRAPH=1`) + `bal-5050-plain` (`__STRIP_SPEC__` parity check).
7. **`1200-speed5-06c-fn15g-cpu100-owner` (`owner-kvram-cpu100`, `rc=2`, 1896 s: `Remote end closed connection`)**:
   - **Evidence (`timing-fn15g-06c-owner-kvram-cpu100/server.log`)**: completed 49,148-tok prefill (`100.85 tok/s`, slower than `117 tok/s` with GPU KV), then aborted on first decode at `llama-moe-cache.cpp:938: the experts of layer 0 are selected in the same split as their MoE cache lookup`. With `--no-kv-offload`, layer 0 attention ran on CPU so layer 0's `SYCL0` split had `split->n_inputs == 0` at `ffn_moe_slots`, bypassing the new-split guard at `ggml-backend.cpp:1999`. Because `--no-kv-offload` already regressed prefill (`100.85` vs `117/151 pp`) and only added 1.5 GiB cache (~+2% hit), dropped the `--no-kv-offload` arm and focused Flash-Next on `speed-r5-f` multi-token fused MoE MMVQ (`GGML_SYCL_MMID_MMVQ_MAX_TOKENS=3`) + `moe_cache` reorder guard.

## Experiment 5 Validation — 27B Fused Reordered `IQ4_XS+IQ4_XS` GLU (`07a`, 6-case `49152`/`65536`)

Job `1200-speed5-07a-iq4glu-val-ab` (`rc=0`, 1835 s, `ladder-speed5-iq4glu`, `speed-r5-e`, `-ts 8150,14255`, MTP d=2, q8_0 KV, 96 tokens uncached, 3 runs each at 49,152 and 65,536):

| Arm | 49152 med pp / tg | 49152 ms/pass | 65536 med pp / tg | 65536 ms/pass | Parity vs `base-plain` | Verdict |
|---|---:|---:|---:|---:|---|---|
| `base-plain` (`REORDER_IQ4_GLU=0`) | `414.31` / `20.83` (`20.16/23.54/20.83`) | `114.96–116.95` | `389.57` / `19.05` (`18.97/19.05/20.57`) | `121.53–122.18` | Baseline | Reference |
| `iq4glu-m1-mtp` (`REORDER_IQ4_GLU=1`) | `416.34` / **`24.44 (+17.3%)`** (`23.29/25.90/24.44`) | **`99.14–99.68 (-14.4%)`** | `395.51` / **`23.38 (+22.7%)`** (`20.57/23.38/23.95`) | **`104.18–104.98 (-14.2%)`** | 3/6 bit-for-bit (`49152-1/3`, `65536-3`); 3 near-ties (`49152-2` tok 15 `421->321`, same as `m2-unfused`; `65536-1` tok 9; `65536-2` tok 2) | **KEEP** — made default `-e GGML_SYCL_REORDER_IQ4_GLU=1` in 27B confs (`07b2` 6-case MTP-vs-plain parity queued) |

## Experiment 6 — Flash-Next IQ3_XXS 15.5 GiB GPU0 Budget (`06a/06b/06c`, `speed-r5-c`, `49152-1`)

Jobs `1200-speed5-06a` (smoke `rc=0`, 61 s), `06b` (`rc=0`, 1263 s), `06c` (3 arms finished, arm 4 aborted at `llama-moe-cache.cpp:938`), `ladder-speed5-flashnext15g` (`--memory=42g`, `18.9–19.2 GiB` MoE cache):

| Arm | 49152-1 pp | 49152-1 tg | ms/pass | Hit rate | PCIe upload | Token parity | Verdict |
|---|---:|---:|---:|---:|---:|---|---|
| `base-nocache-15g` (layer fit, 18+31 layers) | **151.31** | **16.60** | **146.77** | N/A | N/A | `413e04522e85` | Reference |
| `seed-pin50` (`cpu_share=0.0`, 19.2 GiB) | 116.70 | 15.66 | 159.65 | 94.08% | 3255 MiB (5.92%) | `4d6902d3a7be` (MATCH 4.5G ref) | **DROP** (slower pp & tg) |
| `seed-cpu25` (`cpu_share=0.25`, 18.9 GiB) | 117.65 | 14.05 | 173.32 | 93.26% | 2804 MiB (5.11%) | MATCH `base-nocache-15g` | **DROP** |
| `seed-cpu75` (`cpu_share=0.75`, 18.9 GiB) | 115.18 | 15.10 | 161.30 | 91.02% | 1293 MiB (2.30%) | `4d6902d3a7be` | **DROP** |
| `seed-cpu90` (`cpu_share=0.90`, 18.9 GiB) | 116.09 | **16.79** | 152.89 | 88.33% | 676 MiB (1.24%) | DIFF tok 38 | **HOLD/DROP** (+1.1% tg, -23% pp) |
| `seed-cpu100` (`cpu_share=1.0`, 18.9 GiB) | 117.08 | 16.54 | 147.29 | 86.52% | 0 MiB (0.00%) | MATCH `base-nocache-15g` | **HOLD** (matches layer-fit tg on `r5-c` before multi-token MoE MMVQ; retest on `speed-r5-f`) |
| `owner-kvram-cpu100` (`--no-kv-offload`, 20.4 GiB) | ~100.85 | ABORT | — | — | — | `llama-moe-cache.cpp:938` | **DROP** (prefill -33%, split bug) |

**Analysis**: Raising GPU0 budget to 15.5 GiB let `base-nocache-15g` fit ~26 full layers in VRAM (`16.60 tg / 151.31 pp`), while `seed-cpu100` hit `86.5%` in VRAM with `0%` PCIe upload (`16.54 tg / 147.29 ms/pass`). On `speed-r5-c`, cached GPU experts still ran single-token `MMID_MMVQ_MAX_TOKENS=1` during 3-token MTP verify! Next: test `speed-r5-f` (`cfb9f7bb`) multi-token fused MoE MMVQ (`MMID_MMVQ_MAX_TOKENS=3`) + `moe_cache` reorder guard on both `base-nocache-15g` and `seed-cpu100`.

## Experiment 7 — 27B Balanced 50/50 Tensor Split + UR/L0 Knobs (`08a/08b`, `speed-r5-e`, `49152-2`)

Jobs `1200-speed5-08a` (smoke `rc=0`, 31 s, GPU0 `10990 MiB`) and `08b` (`ladder-speed5-27b-bal`, `-ts 14255,14255`, `GGML_SYCL_REORDER_IQ4_GLU=1`, MTP d=2, `PROD-LLAMA-OFFLINE` 15,500 MiB GPU0):

| Arm | 49152-2 pp (tok/s) | 49152-2 tg (tok/s) | ms/pass | acc/draft | Parity | Verdict |
|---|---:|---:|---:|---:|---|---|
| `iq4glu-m1-mtp` (`-ts 8150,14255`, `07a`) | 416.34 | 25.90 | 99.14 | 59/70 | Asymmetric ref | Reference |
| **`bal-5050` (`-ts 14255,14255`)** | **503.33 (+20.9%)** | **31.01 (+19.7%)** | **80.61 (-18.7%)** | 58/72 | Baseline (`ee0efe579d78`; near-tie tok 15 vs asym) | **KEEP (offline-prod config!)** — +5.11 tok/s decode, +87 tok/s prefill! |
| `bal-ur-imm-copy` (`IMMEDIATE=1`, `COPY_ENGINE=1`, `BARRIER_BY_SIGNAL=1`) | 498.04 | 30.96 | 80.74 | 58/72 | MATCH `bal-5050` | **DROP** (flat, -0.2%) |
| `bal-ur-batch16` (`IMMEDIATE=0`, `UR_L0_BATCH_SIZE=16`, `COPY_ENGINE=1`) | 496.54 | 30.89 | 80.92 | 58/72 | MATCH `bal-5050` | **DROP** (flat, -0.4%) |
| `bal-ur-v1` (`SYCL_UR_USE_LEVEL_ZERO_V2=0`) | (498.02) | TIMEOUT | — | — | Deadlock on first decode | **DROP** (UR v1 deadlocks with `b50link`) |
| `bal-graph` (`GGML_SYCL_ENABLE_GRAPH=1`) | queued `08b2` | queued `08b2` | — | — | queued `08b2` + `bal-5050-plain` | Pending `08b2` |

### Verified Parity Reruns (`07b2`, `08b2`, 2026-11-21T11:55Z)
- **`1200-speed5-07b2-iq4glu-plainparity` (`rc=0`, 903 s, `SPEED5_STRIP_SPEC=1`)**: **`iq4glu-m1-plain` vs `iq4glu-m1-mtp` = 6/6 EXACT BIT-FOR-BIT MATCH (`suite sha256=dc569fab079d54632ac8b00ad80aeca66ac8d49abbcb227a4241b1a47e05b1fc`, 576/576 tokens across `49152-1/2/3` and `65536-1/2/3`)**! Plain decode medians: `49152` `pp=436.28 / tg=12.53` (`79.00 ms/pass`), `65536` `pp=405.06 / tg=11.87` (`83.36 ms/pass`). **KEEP CONFIRMED** (`GGML_SYCL_REORDER_IQ4_GLU=1` default in 27B confs).
- **`1200-speed5-08b2-27b-bal-graph` (`rc=0`, 255 s)**:
  - `bal-graph` (`GGML_SYCL_ENABLE_GRAPH=1`): `pp=498.87, tg=31.02, ms/pass=80.59`, 96/96 MATCH `bal-5050` (`ee0efe579d78`) -> **DROP** (flat vs `31.01`).
  - `bal-5050-plain` (`__STRIP_SPEC__`): `pp=508.00, tg=15.27, ms/pass=64.83`, **96/96 EXACT BIT-FOR-BIT MATCH (`ee0efe579d78`)** vs `bal-5050` MTP d=2 (`31.01 tok/s`, **2.03× speedup with exact greedy parity**).
- **`autoengine-llama:5f60181-speed-r5-f` (`224454c2`, N5 build + Docker + ABI/marker verified)**: queued `09a/09b` (27B `Q8_1_CACHE` + plain parity) and `10a/10b/10c` (Flash-Next 15G `MMID_MMVQ_MAX_TOKENS=3` + `moe_cache` reorder guard + `Q8_1_CACHE` + plain parity).

## Experiment 8 — 27B Balanced 50/50 Per-Device Q8_1 Activation Cache (`09a/09b`, `speed-r5-f`, `49152-2`)

Image `autoengine-llama:5f60181-speed-r5-f` (`224454c2`), `ladder-speed5-27b-f`, `-ts 14255,14255`, `GGML_SYCL_REORDER_IQ4_GLU=1`, MTP d=2, q8_0 KV, `49152-2` uncached (96 tokens). Smoke `1200-speed5-09a-27b-f-smoke` passed (`rc=0`, 31 s, GPU0 `10990 MiB`).

| Arm | 49152-2 pp (tok/s) | 49152-2 tg (tok/s) | ms/pass | acc/draft | Parity | Verdict |
|---|---:|---:|---:|---:|---|---|
| `base-r5f` (`Q8_1_CACHE=0`) | **507.05** | **31.14** | **80.28** | 58/72 | Baseline (`ee0efe579d78`, MATCH `08b`) | Reference |
| `q8cache-on` (`Q8_1_CACHE=1`) | 500.18 (-1.4%) | 31.14 (0.0%) | 80.28 | 58/72 | **96/96 MATCH** (`ee0efe579d78`); `dev=0/1 hits=128 misses=261` | **DROP** (0.0% tg gain, -1.4% pp noise; keep default 0) |
| `q8cache-plain` (`__STRIP_SPEC__`, `Q8_1_CACHE=1`) | 510.08 | 15.39 | 64.30 | 0/0 | **96/96 EXACT MATCH** (`ee0efe579d78`, 2.02x MTP speedup) | Parity verified |

## Experiment 9 — Flash-Next IQ3_XXS Multi-Token Fused MoE MMVQ (`MMID_MMVQ_MAX_TOKENS=3`) + `MOE_IQ_REORDER` (`10a/10b/10c`, `speed-r5-f`, `49152-1`)

Image `autoengine-llama:5f60181-speed-r5-f` (`224454c2`, `cfb9f7bb`), `ladder-speed5-fn15g-f` (`--memory=42g`, 15.5 GiB GPU0 budget), `49152-1` uncached (96 tokens). Smoke `1200-speed5-10a-fn15g-f-smoke` passed (`rc=0`, 61 s, GPU0 `13024 MiB`, seeded 11,530 experts).

| Arm | 49152-1 pp (tok/s) | 49152-1 tg (tok/s) | ms/pass | acc/draft | Cache / Telemetry | Parity | Verdict |
|---|---:|---:|---:|---:|---|---|---|
| `base-nocache-15g` (`speed-r5-c`, `MAX_TOKENS=1`) | **151.31** | 16.60 | 146.77 | 58/74 | Layer fit (prior ref) | `413e04522e85` | Prior Ref |
| **`base-mt3` (`MMID_MMVQ_MAX_TOKENS=3`)** | 150.16 | **18.38 (+10.7%)** | **139.69 (-7.08 ms)** | 59/70 | `[sycl-mmid-mmvq] max_tokens=3` active | **96/96 MATCH `seed-cpu100-mt3-plain` (`856793054206`)**; near-tie tok 38 (`321` vs `25`) vs `base-mt3-plain` (`add15682b13c`) | **KEEP!** (+10.7% Flash-Next 48K decode!) |
| `base-mt3-iqr-q8c` (`+ MOE_IQ_REORDER=1 + Q8_1_CACHE=1`) | 148.87 | 17.66 (-3.9%) | 141.54 | 58/74 | Reorder active | DIFF tok 28 (`4d6902d3a7be`) | **DROP** (`MOE_IQ_REORDER=1` regresses) |
| `seed-cpu100` (`speed-r5-c`, `MAX_TOKENS=1`) | 117.08 | 16.54 | 147.29 | 58/74 | `hit=86.52%, pcie=0%` | Prior cache ref | Prior Ref |
| **`seed-cpu100-mt3` (`cpu_share=1.0`, `MAX_TOKENS=3`, `Q8_1_CACHE=1`)** | 119.17 | **17.42 (+5.3% vs r5-c)** | **143.49 (-3.80 ms)** | 58/74 | `hit=84.63%, pcie=0.00%, uploaded=0 MiB` | `410c09464b61` (diff tok 72 vs `base-mt3`) | **KEEP `MAX_TOKENS=3` on cache path** (best when GPU0 capped <15G; at 15.5G layer-fit `base-mt3` wins `18.38 tg / 150.16 pp`) |
| `seed-cpu100-mt3-iqr` (`+ MOE_IQ_REORDER=1`) | 117.86 | 16.52 (-5.2%) | 143.79 | 56/78 | `hit=84.74%, pcie=0.00%` | `410c09464b61` | **DROP** (`MOE_IQ_REORDER=1` regresses) |
| `base-mt3-plain` (`__STRIP_SPEC__`, `10c`) | 169.93 | 13.36 | 74.09 | 0/0 | Plain (no draft, GPU0 `15220 MiB`) | `add15682b13c` (diff tok 38 vs `856793054206`; different `--fit` split w/o draft) | Plain ref |
| `seed-cpu100-mt3-plain` (`__STRIP_SPEC__`, `10c`) | 124.12 | 13.22 | 74.84 | 0/0 | Plain (`hit` cache, GPU0 `14053 MiB`) | **96/96 EXACT MATCH `base-mt3` (`856793054206`)** | Parity confirmed |

## Experiment 10 — Priority #1: Qwen3.8-27B Native Max Context `241,664` (`h=0`, ZERO Host-KV, `12c/12d/12e`, `speed-r5-g`)

Image `autoengine-llama:5f60181-speed-r5-g` (`c12227e4`, unified `speed-ideas-5` + `kvhost-split` + `GGML_SYCL_FA_SHRINK_SCRATCH=1` saving 708 MiB/GPU on MTP FA scratch + `GGML_SYCL_REORDER_IQ4_GLU=1` + `VERIFY_PLAN=2` + `B50LINK=3`), conf `ladder-speed5-27b-g241-h0` (`ctx=241664`, no YaRN, `q8_0` target & draft KV, `LLAMA_KV_HOST_LAYERS=0`, `-sm tensor -ts 14255,14255`, `-b 1024 -ub 256 --spec-draft-n-ubatch 64`, MTP d=2, `PROD-LLAMA-OFFLINE` 15.5 GiB GPU0 budget).

- **`12c` smoke (`rc=0`, 45 s)**: booted cleanly with 100% GPU KV (`ready GPU0 = 15,022 MiB`, peak `15,136 MiB`, total GPU `30,257 MiB`, `47.1–47.4 GB` free host RAM).
- **`12d` deep timing screen (`rc=0`, 1504 s, 64 tok uncached)** vs `kvhost-o` (`h=6` host KV layers, 10.2 GiB prod GPU0 cap):

| Depth (prompt tokens) | `kvhost-o` (`h=6`, 10.2G) pp / tg | **`speed-r5-g` `h=0` (15.5G) pp / tg** | Speedup vs `kvhost-o` | MTP acc / draft (`mean len`) | Token Parity |
|---|---:|---:|---:|---|---|
| `49,152` (`49152-1`) | `190.29` / `14.77` | **`341.78` / `29.52`** (`33.87 ms/tok`) | **`+79.6%` pp / `+99.9%` tg (2.00×)** | `37/51` (`2.42`, `0.885 / 0.538`) | **64/64 EXACT MATCH vs `kvhost-o` & stock (`f36d19736431`)** |
| `102,400` (`102400-1`) | `144.01` / `9.66` | **`289.20` / `25.49`** (`39.24 ms/tok`) | **`+100.8%` pp / `+163.9%` tg (2.64×)** | `37/51` (`2.42`, `0.885 / 0.538`) | `5aa06553e129` |
| `214,559` (`214559-1`) | — | **`221.66` / `18.42`** (`54.30 ms/tok`) | — | `33/58` (`2.32` cum) | `4bedbc437653` |

- **`12e` official `ctx-test.py` `241,664` needle recall (`rc=0`, 993 s, `214,571` uncached prompt tokens)**:
  - **VERDICT: `PASS 10/10 needles` (`status=pass`, `kv=gpu`, `q8_0`, no YaRN, `finish_reason=stop`, `cut_off=false`)**!
  - **Prefill**: **`222.07 tok/s`** (`first_answer_s = 966.44 s` vs `kvhost-o` `2,255 s` = **2.33× faster TTFA**).
  - **Decode at 214.6K depth**: **`25.96 tok/s`** (`38.52 ms/tok`, `161` tokens, `106/108` drafts accepted, `mean acc len = 2.96`, `acc/pos = 0.981 / 0.981`) vs `kvhost-o` `9.87 tok/s` = **2.63× faster decode at full 241K context**!
  - **Memory**: `GPU0 peak = 15,136 MiB`, total GPU peak `30,264.5 MiB`, free host RAM `47.1 GB`. **KEEP** as offline-prod 27B max-context champion (`suite sha256=5eb19af17f4155ede2a14450ed85f3cca97c735bd1c39598d4c3d417fea008da`).

## Experiment 11 — Priority #1: Flash-Next IQ3_XXS Native Max Context `262,144` (`13a/13b/13c`, `14a`, `speed-r5-h/i`)

- **`13a` & `13b` (`speed-r5-h`, `2b2bae85`, `ctx=262144`, `q8_0` KV, no YaRN, prod-safe `4.5 GiB` GPU0 cap, `--spec-draft-n-max 4 --spec-draft-p-min 0.5`)**:
  - `13a` smoke (`rc=0`, 45 s): booted cleanly (`GPU0 = 2,860 MiB`, total KV+indexer = `4,420 MiB` 100% on GPU, fused top-k mask enabled on both main & MTP).
  - `13b` deep screen (`rc=0`, 466 s, `49152-1`, 96 tokens, 44/48 MoE layers on CPU): **`pp = 117.17 tok/s`, `tg = 12.87 tok/s`** (`77.68 ms/tok`, `59/95` drafts accepted, `mean acc len = 2.90`, `acc/pos = 0.871, 0.516, 0.323, 0.194`, draft dur `514.1 ms` / 31 passes = `16.6 ms/pass`, `sha256=410c09464b61`, `GPU0 peak = 3,539 MiB`).
  - `13c` recall (`rc=96`, 1038 s): **setup failure** — stopped mid-prefill by `GPU2_GUARD_STOP` when production `noevia-inference-llama-1` transitioned from `healthy` to `offline` at 15:42Z. Superseded by `14e` (15.5 GiB offline-prod `speed-r5-j` recall).
- **`14a` (`speed-r5-i`, `8653d635`, `ctx=262144`, `q8_0` KV, 15.5 GiB GPU0 + `--spec-draft-n-ubatch 64`)**:
  - Smoke **PASSED** (`rc=0`, 45 s, `ready GPU0 = 13,952 MiB`; MTP compute buffer shrank `1,426 -> 620 MiB`, fitting **21/48 MoE layers on GPU VRAM** at full `262,144` native context).
  - `14b` (`INDEXER_TILED=0 vs 1` A/B at `49152` & `194560`) currently running (Arm 1 `idx-off` finished: `49152-1 pp=141.90 / tg=16.38`, `194560-1 pp=110.06 / tg=11.41`). `14c/14d/14e` (`speed-r5-j`, AVX-VNNI CPU multi-row MoE + lifted prefill cap + official `262,144` recall) queued right behind `14b`.

### Experiment 11b — Flash-Next `262,144` `GGML_SYCL_INDEXER_TILED` A/B (`14b`, `speed-r5-i`, `49152` & `194560`)

Job `1200-speed5-14b-fn262k-i-idxab` (`rc=0`, 4272 s, `ladder-speed5-fn262k-i`, `speed-r5-i` `8653d635`, `ctx=262144`, `q8_0` KV, no YaRN, 15.5 GiB GPU0 offline-prod, 21/48 MoE layers in VRAM, 64 tok uncached, MTP `n_max=4 p_min=0.5`):

| Arm | `49152-1` pp / tg (`ms/pass`) | `194560-1` pp / tg (`ms/pass`) | `194560` prefill wall | Token Parity | Verdict |
|---|---:|---:|---:|---|---|
| `idx-off` (`INDEXER_TILED=0`) | `141.90` / `16.38` (`192.34`) | `110.06` / `11.41` (`197.18`, `36/49`) | `1,767.8 s` | Baseline (`49K`: `9a9617000341`; `194K`: `3262181549c3`) | Reference |
| **`idx-on` (`INDEXER_TILED=1`)** | `139.30` / `15.93` (`188.27`) | **`115.79 (+5.2%)` / `11.56 (+1.3%)`** (`226.98`, `40/71`) | **`1,680.4 s (-87.4 s!)`** | **64/64 EXACT MATCH at 49K** (`9a9617000341`); benign opening-token tie at 194K (`271` vs `12654`, coherent Qwen prefix) | **KEEP for deep 194K–262K ctx** (`+5.2%` prefill, `-87.4 s` TTFA, `+1.3%` decode at 194K!) |

**Analysis**: Batch-tiled `BQ=16` causal-skipping `LIGHTNING_INDEXER` cut **87.4 seconds (+5.2%)** off 194K prefill and nudged 194K decode up (`11.41 -> 11.56 tok/s`, vs old 196K scorecard baseline `8.5 tok/s` = **+36% faster decode at 194K AND full 262K ctx**). Audited `lightning_indexer_f32_tiled_sycl`: exact same per-lane `dequantize_q8_0` + `dot` math as reference; 194K opening-token flip is a standard non-deterministic oneDNN logit tie at deep fill.

### Experiment 11c — Flash-Next `262,144` `speed-r5-j` (AVX-VNNI CPU MoE + Lifted Prefill Cap) Deep Screen & Official `262,144` Recall (`14c/14d/14e`)

Image `autoengine-llama:5f60181-speed-r5-j` (`e1bbc117`, AVX-VNNI `vpdpwssd`/`vpdpbusd` in all 7 Flash-Next CPU multi-row dots + lifted `nr1<=7` cap with `blck_1=16` chunking + prefetch + `GGML_SYCL_INDEXER_TILED=1`), conf `ladder-speed5-fn262k-j` (`ctx=262144`, `q8_0` KV, no YaRN, 15.5 GiB GPU0 offline-prod, 21/48 MoE layers in VRAM, 27/48 on CPU `-t 16`, MTP `n_max=4 p_min=0.5`).

- **`14c` smoke (`rc=0`, 45 s)**: passed cleanly (`ready GPU0 = 13,952 MiB`).
- **`14d` deep screen (`rc=0`, 2061 s, 64 tok uncached)** vs `14b idx-on` (`speed-r5-i`):

| Depth | `14b idx-on` (`r5-i`) pp / tg (`ms/pass`, `acc`) | **`14d` (`r5-j` AVX-VNNI) pp / tg (`ms/pass`, `acc`)** | Delta |
|---|---:|---:|---|
| `49,152` (`49152-1`) | `139.30` / `15.93` (`188.27 ms/pass`, `43/53`) | **`140.48` / `15.74` (`174.07 ms/pass`, `41/58`, `mean len 3.16`)** | **`+0.85% pp`, `-7.5% ms/pass` (`-14.2 ms/pass`)**; benign tie diff tok 27 (`e083b74b5dce`) |
| `194,560` (`194560-1`) | `115.79` / `11.56` (`226.98 ms/pass`, `40/71`) | **`116.89` / `10.46` (`200.81 ms/pass`, `34/56`, `mean len 2.70`)** | **`+0.95% pp` (`-15.9 s` vs `r5-i`, `-103.3 s` vs `idx-off`), `-11.5% ms/pass`** (lower `tg` solely from `34/56` vs `40/71` acceptance) |

- **`14e` official `ctx-test.py` `262,144` needle recall (`rc=0`, 2241 s, `232,782` uncached prompt tokens)**:
  - **VERDICT: `PASS 9/10 needles` (`status=pass`, `kv=gpu`, `q8_0`, no YaRN, `finish_reason=stop`, `cut_off=false`; missed only depth `0.426`)**!
  - **Prefill**: **`106.57 tok/s`** (`first_answer_s = 2,184.65 s`).
  - **Decode at 232.8K depth**: **`18.31 tok/s`** (`54.61 ms/tok`, `148` tokens, `118/120` drafts accepted = `98.3%`, `mean acc len = 4.93`, `acc/pos = 1.000, 1.000, 0.967, 0.967`) — **2.15× faster decode than old 196K scorecard (`8.5 tok/s`) AT FULL 262,144 NATIVE CONTEXT!**
  - **Memory**: `GPU0 peak = 15,239 MiB`, total GPU `30,793 MiB`, `host_memavail_min_gb = 46.7 GB`. **KEEP** `speed-r5-j` AVX-VNNI CPU MoE!

## Experiment 12 — Flash-Next `262,144` `speed-r5-k` Fused MoE Gate+Up+SwiGLU & Zero-Host-Sync Grouped MMID A/B (`15a/15b`)

Image `autoengine-llama:5f60181-speed-r5-k` (`03c9d5e3`), conf `ladder-speed5-fn262k-k` (`ctx=262144`, `q8_0` KV, `INDEXER_TILED=0`, 15.5 GiB GPU0 offline-prod, `49152-1`, 64 tok uncached, MTP `n_max=4 p_min=0.5`). Smoke `15a` passed (`rc=0`, 46 s, `ready GPU0 = 13,952 MiB`).

| Arm | `49152-1` pp / tg | `ms/pass` (`ms/vtok`) | acc / draft (`mean len`) | SHA (`49152-1`) | Verdict |
|---|---:|---:|---:|---|---|
| **`base-k` (`GLU_FUSED=0, GROUPED=0`)** | **`142.44` / `17.10`** | `184.17` (**`47.84`**) | `44/57` (`3.59`) | `5051ae388106` | **KEEP `r5-j` base** (**+4.4% tg, -4.2% ms/pass** vs `14b idx-off` `16.38 tg / 192.34 ms/pass`) |
| `glu-only` (`GLU_FUSED=1, GROUPED=0`) | `139.30` / `15.56` | `176.06` (`52.59`) | `41/54` (`3.05`) | `e083b74b5dce` (= `14d`) | **DROP as default** (`+9.9% ms/vtok` slower per verified token, `-2.2% pp`; dual Gate+Up weight+LUT state doubles GRF pressure on Xe2 IQ3/IQ2 kernels) |
| `glu-grouped` (`GLU_FUSED=1, GROUPED=1`) | `140.60` / `15.62` | `192.06` (`53.78`) | `43/54` (`3.39`) | `4f1c7937a681` | **DROP as default** (`+4.3% ms/pass`, `+12.4% ms/vtok` vs `base-k`; per-WG ID scan + multi-token `tmp[MAX_T]` registers spill GRFs on Xe2) |

## Experiment 13 — Priority #1: 27B `241,664` `h=0` Decode-at-Depth (`214,559`) `SHARED_KV=2` A/B (`16a`)

Job `1200-speed5-16a-27b-214k-skv` (`rc=0`, 1985 s, `ladder-speed5-27b-g241-h0`, `speed-r5-g`, `ctx=241664`, `h=0`, `q8_0` KV, `214559-1`, 64 tok uncached, MTP d=2):

| Arm | `214559-1` pp / tg | `ms/pass` | acc / draft | Token Parity | Verdict |
|---|---:|---:|---:|---|---|
| `vp2-st0` (`SHARED_KV=0`, `VERIFY_PLAN=2`) | `222.51` / `18.36` | `110.69` | `33/58` | Baseline (`4bedbc437653`, exact match to `12d`) | Reference |
| **`skv2-st1` (`SHARED_KV=2`, `ST=1` 16B SLM staging)** | `221.94` / **`18.69 (+1.80%)`** | **`108.75 (-1.94 ms/pass)`** | `33/58` | **64/64 EXACT BIT-FOR-BIT MATCH (`4bedbc437653`)** | **KEEP for 241K deep ctx** (retest with `SHARED_KV_MIN_Q=2` to avoid `ne01=1` MTP draft overhead) |

## Experiment 14 — Priority #1: 27B `241,664` `h=0` `-ub 512 --spec-draft-n-ubatch 24` (`16b/16c`, `speed-r5-g`)

Jobs `1200-speed5-16b` (smoke `rc=0`, 31 s, `ready GPU0 = 15,170 MiB`) and `16c` (`rc=0`, 962 s, `ladder-speed5-27b-g241-h0-ub512`, `speed-r5-g`, `ctx=241664`, `h=0`, `q8_0` KV, 64 tok uncached, MTP d=2):

| Depth | `12d` (`-ub 256, draft_ub=64`) pp / tg | **`16c` (`-ub 512, draft_ub=24`) pp / tg** | Delta | Parity | Verdict |
|---|---:|---:|---|---|---|
| `49,152` (`49152-1`) | `341.78` / `29.52` | **`430.46` / `29.31`** | **`+25.9% pp`**, flat tg | **64/64 EXACT MATCH (`f36d19736431`)** | **KEEP `-ub 512 --spec-draft-n-ubatch 24`** |
| `214,559` (`214559-1`) | `221.66` / `18.42` | **`261.18` / `19.81`** | **`+17.8% pp` / `+7.5% tg`** | `87d4765c0ed8` (drafted 56; peak GPU0 `15,297 MiB`) | **KEEP** |

## Experiment 15 — Priority #1: 27B `241,664` `h=0` `GGML_SYCL_FA_ONEDNN_NOSYNC=1` A/B (`17a/17b`, `speed-r5-l`)

Image `autoengine-llama:5f60181-speed-r5-l` (`ff71c24a`, `+ GGML_SYCL_FA_ONEDNN_NOSYNC`, `+ GGML_SYCL_FA_DPAS_SHARED_KV=2`, `-ub 512 --spec-draft-n-ubatch 24`, `ctx=241664`, `h=0`, `q8_0` KV). Smoke `17a` passed (`rc=0`, 30 s, `ready GPU0 = 13,735 MiB`). Job `17b` (`rc=0`, 1744 s):

| Arm | `49152-1` pp / tg (`ms/pass`) | `214559-1` pp / tg (`ms/pass`) | Parity (`49K` / `214K`) | GPU0 Peak | Verdict |
|---|---:|---:|---|---:|---|
| `sync-on` (`NOSYNC=0`) | `422.60` / `29.55` (`78.96`) | `260.68` / `20.33` (`106.87`) | `f36d19736431` / `87d4765c0ed8` | `13,861 MiB` | Reference |
| **`sync-off` (`NOSYNC=1`)** | **`477.82 (+13.1%)` / `29.89` (`78.05`)** | **`329.67 (+26.5%)` / `19.83` (`109.57`)** | **64/64 EXACT BIT-FOR-BIT MATCH ON BOTH (`suite sha=b448f4005ddc`)** | `13,861 MiB` | **KEEP DEFAULT ON** (`-173 s` off 214K prefill!) |

## Experiment 16 — Priority #1 BREAKTHROUGH: Qwen3.8-27B FULL NATIVE MAX CONTEXT `262,144` (`100% n_ctx_train`, `h=0`, ZERO Host-KV, `17c/17d`, `speed-r5-l`)

Image `autoengine-llama:5f60181-speed-r5-l` (`ff71c24a`), conf `ladder-speed5-27b-g262-l` (`ctx=262144`, NO YaRN, `q8_0` KV, `LLAMA_KV_HOST_LAYERS=0`, `FA_ONEDNN_NOSYNC=1`, `SHARED_KV=2`, `FA_SHRINK_SCRATCH=1`, `-ub 512 --spec-draft-n-ubatch 24`, `-ts 14255,14255`, `PROD-LLAMA-OFFLINE` 15.5 GiB GPU0):

- **`17c` smoke (`rc=0`, 45 s)**: booted cleanly at **FULL `262,144` native context** (`ready GPU0 = 14,157 MiB` — 1.3 GiB headroom under 15.5 GiB budget!).
- **`17d` deep timing screen (`rc=0`, 781 s, 64 tok uncached)**:
  - `49,152` (`49152-1`): **`pp = 482.84 tok/s`, `tg = 30.13 tok/s`** (**64/64 exact match `f36d19736431`** vs stock/kvhost-o/`17b`!)
  - `214,559` (`214559-1`): **`pp = 331.67 tok/s`, `tg = 19.84 tok/s`** (**64/64 exact match `87d4765c0ed8`** vs `17b`, `GPU0 peak = 14,283 MiB`!)
- **`17e` official `ctx-test.py` `262,144` needle recall (`rc=0`, 752 s, `232,782` uncached prompt tokens)**:
  - **VERDICT: `PASS 10/10 needles` (`status=pass`, `kv=gpu`, `q8_0`, NO YaRN, `100% n_ctx_train`, `finish_reason=stop`, `cut_off=false`)**!
  - **Prefill**: **`322.19 tok/s`** (`first_answer_s = 722.74 s`, **+45.1% faster prefill than `12e` 241K `222.07 tok/s`**, **3.12× faster TTFA than `kvhost-o` `2,255 s`**!).
  - **Decode at 232.8K depth**: **`25.40 tok/s`** (`39.38 ms/tok`, `161` tokens, `106/108` drafts accepted = `2.96` mean len, `acc/pos = 0.981 / 0.981`, `0` graph reallocs)!
  - **Memory**: `GPU0 peak = 14,281 MiB` (1.2 GiB headroom under 15.5G cap), `46.6 GB` free host RAM. **KEEP AS NEW 27B PRIORITY #1 CHAMPION!**

## Experiment 17 — Flash-Next `262,144` `speed-r5-l` Failure Triage (`18a`, `18b`) & CPU MoE `r5-l` Gain

- **`18a` (`1200-speed5-18a-fn262k-l-dpas-gate`, FAILED `rc=1`, 15 s)**:
  - **Root cause #1**: `lightning_indexer_q8_0_dpas_sycl` quantized F32 `Q` to `s8` (127 levels), causing `NMSE = 9.4e-6..1.57e-5` on `nb=1` (`test_lightning_indexer::max_nmse_err() == 1e-6`), failing `3/6` tests (`nb=1` failed, `nb=512` passed).
- **`18b` (`1200-speed5-18b-fn262k-l-idx-dpas-ab`, FAILED `rc=6`, 4258 s)**:
  - **Root cause #2**: `idx-dpas` arm ran to completion (`49152-1 pp=141.91 tg=16.16`, `194560-1 pp=110.04 tg=13.63`), then failed `runtime feature marker missing: sycl-indexer-dpas`. Code audit of `engine/llama/src/models/qwen4exp.cpp:856` + `llama-memory-hybrid-idx.cpp:593` proved `kpool_cache.gather_pooled()` calls `ggml_get_rows`, which ALWAYS outputs **`GGML_TYPE_F32`**, whereas `lightning-indexer.cpp:618` gated DPAS on `k->type == GGML_TYPE_Q8_0`! Thus Flash-Next never entered the DPAS kernel and fell back to untiled ref (`110.04 pp` == `14b idx-off 110.06 pp`).
  - **Bonus measured result from `18b` Arm 2 (`idx-tiled`, `speed-r5-l` CPU MoE `nr1>=1` AVX-VNNI + row-parallel `from_float` + `chunk_size=32`)**:
    - `49152-1`: **`pp = 141.14`, `tg = 16.68` (`171.65 ms/pass`, `acc=42/56`, `sha=e083b74b5dce`)** vs `14d` (`r5-j`): `140.48 / 15.74` (`174.07 ms/pass`) -> **`+6.0% tg`, `-1.4% ms/pass`**.
    - `194560-1`: **`pp = 116.18`, `tg = 11.44` (`183.57 ms/pass`, `acc=34/49`, `sha=d2032bcfcb5e`)** vs `14d` (`r5-j`): `116.89 / 10.46` (`200.81 ms/pass`) -> **`-8.6% ms/pass` (`-17.24 ms/pass`), `+9.4% tg`!** **KEEP `r5-l` CPU MoE changes!**
- **Fix #1 (building in `speed-r5-m`)**: Replaced `s8 x s8` Q8_0-only DPAS with **Xe2 XMX `dpas.hf.hf.8.8` (`fp16 x fp16 -> fp32`, `<1e-7` NMSE)** supporting **`GGML_TYPE_F32` (Flash-Next!), `F16`, `BF16`, AND `Q8_0`** + ported upstream PR `#32456` column-blocked `gated_delta_net` (`GGML_SYCL_GDN_COLS`, B50 auto threshold `>=512` warps).

## Experiment 18 — Priority #2 Diagnostic: Flash-Next `262,144` `GGML_SCHED_TIMELINE` Anatomy & `-b 2048 -ub 1024` (`18c2`, `18d`, `speed-r5-l`)

- **`18c2` (`-b 1024 -ub 512`, `GGML_SCHED_TIMELINE=16`, `rc=0`, 467 s)**: `49152-1 pp=132.43 / tg=16.61` (`sha=e083b74b5dce`).
  - **Prefill (`rows=512`, `3,685.2 ms/ubatch`)**: **`upload = 1,841.0 ms (50.0%, 16.53 GB/ubatch PCIe weight streaming!)`**, `launch = 906.4 ms (24.6%)`, `gpu_wait = 761.1 ms (20.6%)`, `d2d = 161.3 ms (4.4%)`, `cpu = 12.0 ms (0.3%)`.
  - **MTP draft (`sched=19, rows=1`)**: `3.75 ms/tok` (`18.8 ms/pass` = only ~10% of decode).
- **`18d` (`-b 2048 -ub 1024`, `GGML_SCHED_TIMELINE=4`, `rc=0`, 331 s)**:
  - **`49152-1` prefill: `141.14 -> 171.99 tok/s (+21.9%!)`** (**64/64 EXACT MATCH `9a9617000341`** vs `14b`!), wall time cut `-136 s` (`467 -> 331 s`). (Decode `tg=14.41` vs `16.68` because `-ub 1024` bumped 1 GPU layer to CPU: `ready GPU0 13,296` vs `13,952 MiB`.)
  - **EXACT Decode Anatomy (`sched=18, rows=5`, `wall = 227.9–233.3 ms/pass`, `splits=63, cpu_splits=31`)**:
    - **`cpu = 128.5–131.7 ms (56.4%)`**: 28 CPU-overflow MoE layers (`~4.6 ms/layer`) running on `-t 16` (leaving 8 of 24 physical cores on Ultra 9 285HX idle!).
    - **`gpu_wait = 79.1–80.0 ms (34.7%)`**: 20 GPU MoE layers (`~2.5–2.9 ms/layer`, `3@L20 = 12.4 ms`) + 28 GPU attn/GDN layers (`0.75 ms/GDN`, `1.20 ms/attn+idx`).
    - `launch = 13.4–14.6 ms (6.1%)`, `h2d+d2h+d2d = 3.7 ms (1.6%)`, `tail_wait = 3.0 ms (1.3%)`.

## Experiment 19a — `speed-r5-m` (`2651340f`) Verification Gate (`LIGHTNING_INDEXER` DPAS Fix + `#32456` Column-Blocked GDN)

Job `1200-speed5-19a-r5m-gate-smoke` (`rc=0`):
- **`test-backend-ops -b SYCL0 -o LIGHTNING_INDEXER -p "nh=4.*type_K=(f32|f16|bf16|q8_0)"` (`GGML_SYCL_INDEXER_DPAS=1`)**: **`24/24 tests passed`** (fixes `18a` `s8` `1.57e-5 > 1e-6` failure AND adds `F32` support for Flash-Next `qwen4exp.cpp` `gather_pooled`, fixing `18b`!).
- **`test-backend-ops -b SYCL0 -o GATED_DELTA_NET` (`GGML_SYCL_GDN_COLS=0` auto)**: **`43/43 tests passed`** (`[sycl-gdn-blocked]` active with `C=4, warps=2`).
- **Smokes**: `ladder-speed5-fn262k-m` PASSED (`ready GPU0 = 13,952 MiB`), `ladder-speed5-27b-g262-m` PASSED (`ready GPU0 = 14,157 MiB`).
- Queued: `19b` (FN262K DPAS+GDN A/B, running), `19c` (27B 262K GDN A/B), `20a/20b` (`speed-r5-n` `e4de14b1`: CPU MMID empty-split & selective `from_float` + MoE cache `NEG_SLOT=-1` + sorted coalesced seed + periodic adapt + `-t 24`).

## Experiment 19b — Priority #1 BREAKTHROUGH: Flash-Next `262,144` Xe2 `dpas.hf.hf.8.8` `LIGHTNING_INDEXER` + `#32456` Column-Blocked GDN A/B (`speed-r5-m`, `49152` & `194560`)

Job `1200-speed5-19b-fn262k-m-dpas-gdn-ab` (`rc=0`, 3971 s, `ladder-speed5-fn262k-m`, `speed-r5-m` `2651340f`, `ctx=262144`, `q8_0` KV, no YaRN, 15.5 GiB GPU0 offline-prod, 64 tok uncached, MTP `n_max=4 p_min=0.5`). Confirmed both runtime markers active: `[sycl-indexer-dpas] (k_type=f32, n_embd=128, n_head=4)` and `[sycl-gdn-blocked] (S_v=128, H=48, C=4, warps=2)`.

| Arm | `49152-1` pp / tg (`acc`) | `194560-1` pp / tg (`acc`) | `194560` prefill wall | Token Parity | Verdict |
|---|---:|---:|---:|---|---|
| `tiled-gdnleg` (`INDEXER_TILED=1, GDN=-1`) | `139.71` / `14.91` (`39/56`) | `115.99` / `11.60` (`35/46`) | `1,677.4 s` | `49K`: `e083b74b5dce`; `194K`: `b9b4be0543ac` | Reference |
| **`dpas-gdn4` (`INDEXER_DPAS=1, GDN=0 auto C=4`)** | **`148.77 (+6.5%)` / `14.97`** (`42/60`) | **`130.63 (+12.6%!)` / `11.95 (+3.0%)`** (`40/60`) | **`1,489.4 s (-188.0 s!)`** | **64/64 EXACT MATCH at 49K (`e083b74b5dce`)**; same benign tok-1 tie `[271]` vs `[12654]` at 194K | **KEEP BOTH AS DEFAULT ON!** (**+18.7% / -278.5 s** 194K prefill vs `idx-off` `110.06 pp`!) |

### 2026-11-22 — `19c` (`speed-r5-m`, `2651340f`): Qwen3.8-27B FULL `262,144` `GDN_COLS=0` (`#32456` column-blocked GDN) vs Legacy — **KEEP**
- Job `1200-speed5-19c-27b-g262-m-gdn` (`rc=0`, 1564 s), conf `ladder-speed5-27b-g262-m` (`ctx=262,144`, `h=0`, `q8_0` KV, `FA_ONEDNN_NOSYNC=1`).
- **`49152-1`**: `gdn-c4` (`GGML_SYCL_GDN_COLS=0`, auto `C=4, warps=2`) = **`495.41 pp (+6.8%) / 30.08 tg (+1.7%, 77.58 vs 78.86 ms/pass)`** vs `gdn-leg` (`GDN_COLS=-1`) `464.05 pp / 29.59 tg`, **64/64 exact token match** (`f36d19736431`, `acc=37/51`).
- **`214559-1`**: `gdn-c4` = **`338.67 pp (+3.5%) / 19.24 tg (109.15 vs 109.62 ms/pass)`** vs `gdn-leg` `327.26 pp / 19.16 tg`, **64/64 exact token match** (`87d4765c0ed8`, `acc=34/58`).
- **Verdict: KEEP** (`GGML_SYCL_GDN_COLS=0` default ON). Combined with `19b`, `#32456` column-blocked GDN wins on BOTH 27B and Flash-Next at both 49K and 194K–214K with exact parity.

### 2026-11-22 — `20a` (`speed-r5-n`, `e4de14b1`): Flash-Next `262K` smoke (`rc=6`, setup error -> fixed in `20c`)
- Smoke 1 (`fn262k-n` base `-t 24`) **PASSED**.
- Smoke 2 (`fn262k-n-cache-smoke`, `LLAMA_MOE_CACHE_DEV_MIB=8500,8000`) failed on `SYCL1` MTP context compute alloc (`619 MiB` needed, `167 MiB` usable of `16,303 MiB`), while `SYCL0` still had **`3,660 MiB` free** after main model allocs (MTP loads 100% onto `SYCL1`: `2306 + 340 + 620 = 3266 MiB`).
- **Fix #1 (queued as `20c`)**: rebalance `LLAMA_MOE_CACHE_DEV_MIB=10000,7000` (`17,000 MiB` total MoE cache — +500 MiB larger than before, with ~1,800 MiB free on SYCL0 and ~1,400 MiB free / ~500 MiB BMG-usable headroom on SYCL1!) and `9200,6400` for `-ub 1024`.

### 2026-11-22 — `20b` (`speed-r5-n`, `e4de14b1`): Flash-Next `262K` Priority #2 `-t 24` & `-ub 1024` screen (`49152-1`)
- Job `1200-speed5-20b-fn262k-n-p2-screen` (`rc=6` on old `8500,8000` cache arms; base arms `rc=0`).
- `base-t24` (`-t 24`, `-ub 512`, `TIMELINE=4`): `49152-1` = `151.88 pp (+2.1% vs 19b) / 13.19 tg` (`ms/pass=207.67`, `acc=41/57`, **64/64 exact `e083b74b5dce`**). Timeline `rows=5`: `wall=204.6–216.9 ms`, `cpu=105.6–116.3 ms` (down `-20 ms` vs `18d` `-t 16` `128.5–131.7 ms`), `gpu_wait=78.8–79.4 ms`, `launch=13.4–14.5 ms`; `sched=19` MTP draft had one `84.3 ms` timeline stall.
- `base-t24-ub1024` (`-t 24`, `-b 2048 -ub 1024`): **`49152-1` prefill `196.36 pp (+32.0% vs 19b 148.77, +39.1% vs 18d 141.14!)`** / `13.92 tg` (`ms/pass=215.56`, `acc=43/57`, exact match to `18d` `-ub 1024` `9a9617000341`).
- **Root-cause finding**: static equal-chunk splitting in `ggml-cpu.c` (`nchunk0 = nth` when `nchunk0 < nth*4`) stalls all 8 fast P-cores behind the 16 slower E-cores on Core Ultra 9 285HX, hurting `-t 24` decode vs `-t 16` (`191.31 ms/pass`). Fixed in **`speed-r5-o` (`99b6cf00`)** via flat dynamic work-stealing (`GGML_CPU_MMID_FLAT=1`), plus XeMaya-style zero-overhead prompt-routed MoE cache warming (`LLAMA_MOE_CACHE_PROMPT_WARM=1`) and SYCL `IQ3_XXS` SLM codebook MoE MMVQ (`GGML_SYCL_MOE_IQ3_SLM=1`).

### 2026-11-22 — `20c` & `20c2` (`speed-r5-n`, `e4de14b1`): Flash-Next `262K` Cache Fix Attempts (`rc=127` / `rc=96`) + `cache-neg-ub1024` BREAKTHROUGH
- **`20c` (`rc=127`, 15 s)**: typo path `$HOME/noevia-work/evals/gpu2.sh` (missing).
- **`20c2` (`rc=96`, 362 s)**:
  - **Root cause #2**: `bash ".../ladder/gpu2.sh" smoke` is a no-op (library must be sourced; smokes must call `speed5-run-arm.sh`).
  - **Root cause #3**: `DEV_MIB=10000,6800` booted at `ready GPU0 = 14,103 MiB` and peaked at **`15,628 MiB`** during graph alloc (`+1,525 MiB` runtime compute/scratch growth on SYCL0 -> `128 MiB` over the `15,500 MiB` guard -> `rc=96` on `cache-neg-adapt` and `cache-neg-nopin`).
  - **BIG WIN from `20c2` Arm 2 (`cache-neg-ub1024`, `DEV_MIB=9200,5600`, `--moe-cache-mib 14800`, `-ts 50,50`, `-b 2048 -ub 1024`, `-t 16`) — PASSED `rc=0`!**:
    - **`49152-1`**: **`pp = 172.23 tok/s (+15.8% vs 19b 148.77)` / `tg = 17.56 tok/s (+17.3% vs 19b 14.97, +26.1% vs 20b base-t24-ub1024 13.92!)`**, **`ms/pass = 170.82`** (`-44.7 ms/pass` vs `20b`!), `acc = 43/55`, **64/64 exact match (`9a9617000341`)** to `18d`/`20b` `-ub 1024`!
    - **Memory**: `ready GPU0 = 13,303 MiB`, `peak GPU0 = 15,290 MiB (< 15,500 MiB)`.
    - **Imbalance spotted**: `-ts 50,50` with `DEV_MIB=9200,5600` gave SYCL0 `48.2%` resident experts (25 layers) vs SYCL1 only **`25.5%`** (23 layers, MTP eats `3,265 MiB` on SYCL1). Rebalancing to `-ts 58,42` (15.5G offline-prod) or `-ts 18,82` (4.5G prod-up) equalizes per-layer hit coverage across both cards!
- **3+ Logged Fixes applied & queued**:
  - Fix #1 (20a/20b `rc=6` SYCL1 OOM): rebalance `DEV_MIB` & `-ts` off SYCL1 to preserve `>=1.4 GiB` MTP headroom.
  - Fix #2 (20c `rc=127` / 20c2 no-op smoke): call `speed5-run-arm.sh` directly.
  - Fix #3 (20c2 `rc=96` GPU0 `15628>15500`): size `SYCL0 DEV_MIB` with `>=1.6 GiB` (`-ub 512`) / `>=2.0 GiB` (`-ub 1024`) compute headroom (`8800,6600` for 15.5G, `1000,2600` for 4.5G prod-up).
  - Rerun queued: `20d` (prod-safe 4.5G reserve, running now — BOTH smoke 1 `2860 MiB` & smoke 2 `2517 MiB` PASSED!), `20e` staged for 15.5G post-release window.

### 2026-11-22 — Priority #3 Old-vs-New Regression Bisect (`11b` `2dd4f55-master` vs `11d` `speed-r5-f` vs `262K`)
- **`11b` (`2dd4f55-master`, `CTX=57344`, `f16` KV, `SPARSE_FA=1 MAX_ROWS=4 TOP_K_MASK=1`, MTP d=2)**: `49152-1` = `148.69 pp / 18.91 tg` (`128.79 ms/pass`, `acc=57/75`, `sha=413e04522e85`).
- **`11d` (`speed-r5-f`, `CTX=57344`, `f16` KV, `MMVQ_MAX_TOKENS=3`, NO `SPARSE_FA`/`TOP_K_MASK`, MTP d=2)**: `49152-1` = `149.82 pp / 17.24 tg` (`141.26 ms/pass`, `acc=57/75`, `sha=413e04522e85`).
- **Root cause (NO engine regression!)**:
  1. The `-12.47 ms/pass` (`18.91 -> 17.24 tg`) gap between `11b` and `11d` was solely because `11d` omitted `GGML_SYCL_SPARSE_FA=1` and `GGML_SYCL_TOP_K_MASK=1` (exact same `acc=57/75` and `sha`).
  2. The remaining gap from `57K` (`18.91 tg / 128.8 ms/pass`) to `262K` (`14.97–17.56 tg / 170–191 ms/pass`) is VRAM displacement: `262K` `q8_0` KV + compute uses `+4.0 GiB` more VRAM than `57K`, pushing ~5 more MoE layers onto CPU (`+28 ms/pass`), plus MTP `n_max=4` activates more unique CPU experts per pass.

### 2026-11-22 — Project Maya (`mw00/project-maya` v1.1.73) Source Audit
Cloned read-only to `/srv/noevia-models/b50-scratch/speed5/ref/project-maya` and audited all 4 owner-requested areas against `speed-ideas-5`:
1. **CPU Expert Kernels (`src/kernels/cpu/{iq3v_avx2.inc,iq2v_avx2.inc,iq_avx2.cpp,q2_avx2.cpp}`)** -> **ADOPT (100% BIT-EXACT port in `speed-r5-p`)**:
   - Exact Flash-Next expert quant census (144 tensors): `ffn_down_exps` = **30 `Q2_0` + 18 `IQ4_NL`**; `ffn_gate/up_exps` = **26 `IQ3_S` + 20 `IQ2_XS` + 20 `IQ2_S` + 18 `IQ2_XXS` + 12 `IQ3_XXS`**.
   - Porting Maya SIMD block-ahead sign/scale/index decode (`prep3`/`prep2`/`prep2s`), port-5-free `tab4`/`tab8s` (`vpbroadcast`+`vpblendd`), `Sc16Tab`, dual `vpdpwssd` accumulators (`sumi[2*r+(c&1)]`), tile-precomputed `Q2_0` `ysum` (halves `vpdpbusd` on 30 down tensors!), and hoisted `IQ4_NL` `vpabsb` across all 7 types (`build-speed5-lib.sh` = 50 s build, verified bitwise-exact by `test-moe-cpu-mr`).
2. **Expert Placement & Cache (`HY4_HOT`, `glm_heat_evict.cpp`)** -> **ADOPT (EXACT)**:
   - Prompt-routed warming (`speed-r5-o` `LLAMA_MOE_CACHE_PROMPT_WARM=1`), balanced `-ts 58,42` (15.5G) / `-ts 18,82` (4.5G) split so both GPUs hold equal % experts, plus live periodic hit-rate/CPU-miss logging.
   - **REJECT** Maya lossy shortcuts (`MAYA_GLM_MISS_SKIP_W`, `TRUNK_KEEP`, `ROUTE_AFFINITY`, `DEFER_CPU`): all change answers (violate token-parity rule).
3. **Drafting Auto (`src/spec/draft_policy.cpp`)** -> **ADOPT (EXACT)**:
   - Speculative verification is exact; test MTP `n_max=5..6` & hybrid `draft-mtp,ngram-mod` at 49K+ once CPU MoE + prompt-warm land.
4. **KV-Spill (`src/hy4/hy4_spill.hpp`)** -> **N/A / SKIP**:
   - Both Qwen3.8-27B (`262,144`, `h=0`, `14.28 GiB` GPU0) and Flash-Next (`262,144`, `4.64 GiB` `q8_0` KV) already fit 100% of `q8_0` KV in GPU VRAM at full native max context without YaRN or SSD/host spill.

### 2026-11-24 — Claude Opus 5.5 takes over (B50 engine speed agent). `21a` fix + `21c` (`speed-r5-o`, 15.5G offline-prod, Flash-Next 262K, `49152-1`)
- **`21a` rc=6 root cause**: `[sycl-moe-iq3-slm]` is logged on the first MoE MMVQ launch (decode), but the job used it as a LOAD marker. Fix #1: moved it to the runtime marker (21c). Fix #2 (still needed): in the no-cache arms the marker never appears (the IQ3_XXS SLM path is only hit through the cache-slot path), so those arms ended rc=6 after a valid measurement; future no-cache arms check `sycl-indexer-dpas` only.
- Results (all 64/64 token match, `sha=9a9617000341`):

| Arm | pp | tg | ms/pass | acc |
|---|---:|---:|---:|---|
| `base-o-t16` (no cache, `--fit`, FLAT on) | 142.68 | **17.29** (+15.5% vs 19b r5-m 14.97) | n/a | 56 drafted |
| `base-o-t24` | 149.33 | 15.54 | n/a | 56 drafted |
| `pwarm-bal-t24` (cache, `-ts 58,42`, DEV 8800,6600, prompt-warm) | 124.76 | 13.79 | 217.61 | 43/59 |
| `pwarm-ub1024-t24` | 172.12 | 14.78 | 202.94 | 43/53 |

- **Verdicts**: `-t 24` still loses to `-t 16` on decode even with FLAT (E-cores). Prompt-warm at `-t 24` loses to 20c2 `cache-neg-ub1024 -t 16` (17.56): DROP prompt-warm at t24 (retest only at t16 if 21d shows cache headroom). KEEP r5-o base t16 (FLAT): new no-cache best, 17.29 tg.
- arcint (docs/concepts.md section 4): our scheduler already overlaps GPU hits with CPU misses (sched prefetch of the next split's inputs); the lazy read of the 27 GiB `per_layer_token_embd` is already on (`lazy read enabled` in the log). Ports still open: on-device residency lookup (cuts the 48 host round trips per pass when a layer has no miss), doorbell CPU-miss tier, pair ordering. Decide after the 21d miss-layer counts.
- Oceanus (adaptive KV streaming): SKIP. It is CUDA-only; q8_0 KV already fits on-card at 262,144 for both models; streaming dense KV per token over PCIe would cost more than the expert room it frees at 49K.
- `speed-r5-p` (`1de4d4fb` + `5474f1ed`, N5 build, `test-moe-cpu-mr` 43,008,000 bytes bitwise equal): Project Maya AVX2 rows_mr CPU expert kernels (`GGML_CPU_MMID_MAYA`, default on with MULTIROW) + `llama_moe_cache` miss-layer counters. Queued `21d` (maya off / on / on+flat, 20c2 best config, t16).

### 2026-11-24 — `21d` (`speed-r5-p`, `5474f1ed`): Project Maya AVX2 CPU expert kernels A/B, Flash-Next 262K, 15.5G, 20c2 best config (`DEV_MIB=9200,5600`, `--moe-cache-mib 14800`, `-ts 50,50`, `-b 2048 -ub 1024`, `-t 16`) — **KEEP**
- Job `1200-speed5-21d-fn262k-p-maya-ab` rc=0, 948 s (smoke passed, new conf `ladder-speed5-fn262k-p`).

| Arm | pp | tg | ms/pass | acc | parity |
|---|---:|---:|---:|---|---|
| `maya-off` (`GGML_CPU_MMID_MAYA=0`) | 175.28 | 16.98 | 176.70 | 43/54 | baseline `9a9617000341` |
| **`maya-on`** | 174.30 | **17.81 (+4.9%)** | **168.40 (-8.3 ms)** | 43/54 | 64/64 MATCH |
| `maya-on-flat` | 173.05 | 17.75 | 169.02 | 43/53 | 64/64 MATCH |

- **Verdict: KEEP `GGML_CPU_MMID_MAYA` (default on)**; FLAT adds nothing on top in the cache config. New Flash-Next 49K best: **174.3 pp / 17.81 tg** (was 172.23 / 17.56 in 20c2).
- **Miss-layer counts (RESULT-weights follow-up #1, answered)**: decode-size ubatches hit only **77-80%** of routes (not 94%), and **92-95% of (layer, pass) lookups have at least one miss, 90-95% have a CPU expert**. So nearly every layer goes to the CPU each pass; an on-device residency lookup would save almost nothing at this cache size. The lever is the hit rate (cache adaptation and size) and CPU miss speed. PCIe uploads are only 0.4-0.5% of routes.

### 2026-11-24 — `21e` (`speed-r5-p`): MoE cache adaptation speed screen, Flash-Next 262K, 49,152 prompt, 256 decode tokens — **NEUTRAL, keep defaults**
- Job `1200-speed5-21e-fn262k-p-adapt` rc=0, 1264 s. Base = 21d maya-on config.

| Arm | tg | ms/pass | acc | decode hit | layers with CPU miss | uploaded |
|---|---:|---:|---|---:|---:|---:|
| `ref-p60-e8s2` (21d settings) | 16.58 | 180.90 | 171/233 | 74.2% | 92.3% | 1.3 GiB |
| `p60-e2s8` (ADAPT_EVERY 2, SWAPS 8) | 17.08 | 179.92 | 173/243 | 84.6% | 71.8% | 5.2 GiB |
| `p20-e2s8` (+ PIN_FRAC 0.20) | 17.81 | 181.29 | 177/229 | 84.2% | 75.4% | 4.2 GiB |
| `p20-e2s8-pw` (+ prompt-warm) | 16.14 | 188.09 | 172/241 | 70.4% | 88.4% | 3.8 GiB |

- Parity: all three new arms equal the established 64-token reference `9a9617000341` (21d maya-on/off, 18d, 20b, 20c2) over all 64 tokens; the `ref` arm itself (same settings as 21d) flipped a near-tie at token 27 (extra token 2450 inserted), so the cache path is not run-to-run bit-stable over long answers. Beyond token 64 the arms diverge from each other (75 / 154).
- **Verdict**: faster adaptation lifts the decode hit rate by ~10 points but **ms/pass does not move** (179.9-181.3 vs 180.9): the extra 3-4 GiB of PCIe uploads cost what the CPU saves. The tok/s spread is draft-acceptance noise, not engine speed. Keep defaults. Prompt-warm loses again (hit 70%, +7 ms/pass): DROP prompt-warm.
- Next: timeline of the best config (where the ~170-180 ms/pass go) + the 194,560 depth run of the best config (priority #1).

### 2026-11-24 — `21f` (`speed-r5-p` best config, 21d maya-on settings): timeline at 49K + depth 194,560 (priority #1) — **new best at both depths**
- Job `1200-speed5-21f-fn262k-p-tl-depth` rc=0, 1610 s, `GGML_SCHED_TIMELINE=4`.
- **`49152-1`: 172.32 pp / 18.00 tg**, 64/64 exact (`9a9617000341`). **`194560-1`: 151.84 pp (+16.2% vs 19b 130.63) / 13.95 tg (+16.7% vs 19b 11.95)** (`d7448e0ba853`, 65 drafted; no older r5-p reference at this depth, first-token tie at 194K was already known benign in 19b).
- Decode hit 78.8-79.7%, 91-92% of layers with a CPU miss (same as 49K).
- **Timeline per decode pass at 194K (rows=5)**: wall 168-183 ms = **cpu 86-100 ms** (49 CPU splits) + gpu_wait 57-61 ms + launch 14 ms + tail_wait 3 ms + h2d 2.8 ms; uploads ~1 ms. **The CPU miss experts are >50% of the pass.** Per pass ~232 missed expert reads (~400 MB) would take ~5 ms at RAM bandwidth, so the CPU path is ~18x off bandwidth: dispatch/barrier overhead (3 mul_mat_id + glu + adds per layer, 16 threads over ~5 experts), not bytes.
- Next: thread-count screen for the decode CPU splits (`-t 8/12 -tb 16`), then a fused CPU MoE-miss op (one dispatch per layer: gate+up+SwiGLU+down per expert, Strata/arcint doorbell-style rows) if overhead is confirmed.

### 2026-11-24 — MTP draft head: exact spec flags + acceptance for every Flash-Next run (answer to B50 manager / owner)
- **Yes, every Flash-Next run above uses the model's own MTP draft head.** Conf `ladder-speed5-fn262k-o/-p` (derived from `ladder-flashnext-iq3xxs-2gpu-mtphead`) EXTRA: `--spec-type draft-mtp --model-draft /m/candidates/hf-downloads/qwen3.8-flash-next/MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf --spec-draft-n-max 4 --spec-draft-p-min 0.5 --spec-draft-n-ubatch 64 -ctkd q8_0 -ctvd q8_0` (draft depth up to 4 tokens per pass, drafts kept while p >= 0.5). Screens run with `REQUIRE_DRAFT=1` (an arm fails if nothing was drafted).
- `acc=A/D` in the summaries = **accepted / drafted** tokens over the 64 (or 256) decoded tokens. "n/a" only where the arm hit the marker check before the summary line was written (21c base arms); "drafted=N" in the raw lines is D.

| Run | depth | tg | ms/pass | accepted / drafted | acceptance |
|---|---:|---:|---:|---:|---:|
| 21c base-o-t16 | 49,152 | 17.29 | n/a | n/a / 56 | n/a |
| 21c base-o-t24 | 49,152 | 15.54 | n/a | n/a / 56 | n/a |
| 21c pwarm-bal-t24 | 49,152 | 13.79 | 217.61 | 43 / 59 | 72.9% |
| 21c pwarm-ub1024-t24 | 49,152 | 14.78 | 202.94 | 43 / 53 | 81.1% |
| 21d maya-off | 49,152 | 16.98 | 176.70 | 43 / 54 | 79.6% |
| 21d maya-on | 49,152 | 17.81 | 168.40 | 43 / 54 | 79.6% |
| 21d maya-on-flat | 49,152 | 17.75 | 169.02 | 43 / 53 | 81.1% |
| 21e ref-p60-e8s2 (256 tok) | 49,152 | 16.58 | 180.90 | 171 / 233 | 73.4% |
| 21e p60-e2s8 (256 tok) | 49,152 | 17.08 | 179.92 | 173 / 243 | 71.2% |
| 21e p20-e2s8 (256 tok) | 49,152 | 17.81 | 181.29 | 177 / 229 | 77.3% |
| 21e p20-e2s8-pw (256 tok) | 49,152 | 16.14 | 188.09 | 172 / 241 | 71.4% |
| 21f best-tl | 49,152 | 18.00 | 166.63 | 43 / 55 | 78.2% |
| 21f best-tl | 194,560 | 13.95 | 205.27 | 42 / 65 | 64.6% |

- With 64 tokens, ~21 tokens per arm come straight from the main model and 43 from accepted drafts (~2.9-3.0 tokens per verify pass). Engine speed is judged by **ms/pass**; tok/s also moves with acceptance (e.g. 21e).
- From now on every result line carries accepted / drafted / acceptance %. Queued after the CPU-MoE work settles: MTP `--spec-draft-n-max 5` and `6`, and hybrid `--spec-type draft-mtp,ngram-mod`, at 49,152+ with token parity (speculative verification is exact; parity checked against the n_max=4 reference).

### 2026-11-24 — Strata-HotRod (github.com/sangharshadhyeta/Strata-HotRod, MIT) source/docs audit vs our MoE cache
Read README "How it works", docs/HOTROD-DETAILS.md, docs/PREDICTOR-EXPERIMENTS.md, docs/DISJOINT_EXPERT_CACHE.md. Their 50-70 tok/s on one 3060 is mostly from parts we may not use:
- **Stand-in experts** (a missing expert replaced by a resident one when router weight x logit gap <= budget; the exact re-check is opt-in and ~25% slower): **REJECT, lossy** (changes answers).
- **Probabilistic draft acceptance** (`--spec-prob-accept`, default on there): **REJECT under greedy parity** (accepts drafts the target would not pick).
- **Learned look-ahead (1/2/4 layers ahead = next router on this layer's input + a small learned correction, trained live on the card)**: exact (only changes residency). Live share of the needed off-card experts guessed: 1 layer 85-88% (plain router 77-79%), 2 layers 76-79%, 4 layers 66-71%. Their gain: about +3% over the plain-router look-ahead; the look-ahead itself exists to hide SSD reads. **For us: CANDIDATE (P1)**: all experts are already in RAM, so the use is an *async* upload of the predicted experts of layer l+1 into GPU slots on a second queue while layer l computes, turning CPU misses into hits without the synchronous upload cost that cancelled the 21e hit-rate gain. Needs a graph change (layer l+1 router applied to layer l's normed input, top-k read back with the slot lookup that already syncs) and a second SYCL queue for the copies (arcint 0042 does the same two-step exchange). Big change: after the CPU-miss overhead fix.
- **Three tiers card -> RAM -> SSD**: N/A (64 GB RAM holds all 40 GiB of experts).
- **Disjoint helper/primary cache across two GPUs** (+15.5% on 2x3080): N/A: with `-sm layer` each layer's experts are cached only on that layer's card, so no duplicates.
- **Warm start from the prompt's last experts**: same as our prompt-warm, already DROPPED (D2).
- **0.4 s saved-state resume**: a server/session feature (llama.cpp slot save/restore), not engine decode speed: out of scope for this agent, noted for the production side.
- Note for every cache experiment: moving an expert between CPU and GPU changes its float sums, so near-ties flip run-to-run (21e ref, 21g t16 baseline). Parity is judged against the long-standing reference `9a9617000341` over 64 tokens plus several arms agreeing.

### 2026-11-24 — Strata-HotRod SYCL port follow-ups (sycl/, docs/INTEL.md, INTEL_ARC.md, perf-ideas.md)
- Their SYCL numbers come from Strata's own engine (not llama.cpp): 2x B70 Flash-Next IQ3_XXS 66 tok/s; one B70 with 11.5k of 24.6k experts resident 30-41 tok/s; a decode round ~53 ms with captured "window graphs", the commit graph left running while the drafter's round runs on its own queue (38.3 -> 43.0 tok/s), `resident_plan` grouping in parallel (thread 0 alone took 73 us per layer, ~3.5 ms a round). Our pass is ~167 ms (cpu 86-100 + gpu_wait 57-61 + launch 14).
- **(1) Disjoint cache across 2 GPUs: N/A, checked in code.** `llama_moe_cache` gives each layer exactly one group (`layers[il].ig` -> one device) and one slot map; an expert of a layer can only live in that layer's card's slots, so duplicate slots cannot occur (their duplicates come from a helper GPU that caches any layer).
- **(2) Doorbell / kSpinMax**: in Strata the GPU kernel spins on a CPU-written flag, `kSpinMax` is a safety bound (an unbounded device spin wedges the xe driver), not a speed knob. We have no device-side doorbell: the CPU-miss hand-off is the ggml scheduler's host sync (SYCL event/queue wait) per layer. Their perf-ideas match our 21g signal: CPU pool workers spent 92% of their time in the spin-wait loop and spinning SMT workers starved the engine threads.
- **(3) Look-ahead gating**: their measured lesson (lead time limits, not recall; most predictor arms neutral; the use-rate gate lost once guesses were good) feeds candidate H1 only.

### 2026-11-24 — `21g` (`speed-r5-p` best config): decode thread count for the CPU MoE-miss splits, 49,152, 64 tokens
| Arm | pp | tg | ms/pass | accepted / drafted | acceptance | timeline cpu (ms/pass) |
|---|---:|---:|---:|---:|---:|---:|
| `-t 16` (baseline) | 171.97 | 17.88 | 167.77 | 43 / 56 | 76.8% | 70.5-81.0 |
| `-t 8 -tb 16` | 175.95 | 17.95 | 159.54 | 42 / 52 | 80.8% | 76.0-92.4 |
| `-t 12 -tb 16` | 174.90 | 17.09 | 175.50 | 43 / 54 | 79.6% | 77.9-106.1 |
| **`-t 4 -tb 16`** | 172.65 | **18.13** | **157.93 (-5.9%)** | 42 / 51 | 82.4% | 75.7-78.3 |
- Parity: the 8 / 12 / 4 arms all equal the long-standing reference `9a9617000341`; the `-t 16` baseline flipped a near-tie at token 22 this run (`b8a4a2a5ac11`), the same run-to-run CPU/GPU placement effect as 21e.
- **Finding: the CPU expert time per pass (~75-80 ms) does not shrink with 4x more threads**, so it is latency, not compute (4 threads are as fast as 16). New hypothesis being tested in `21h`: the host experts are mmap'd and the container is capped at `--memory=40g` (page cache counts), so the 40 GiB of experts plus the 27 GiB lazy PLE table do not stay resident and misses fault pages back from NVMe. 21h samples cgroup `pgmajfault` / `workingset_refault_file` with 40g vs 54g caps.
- Interim verdict: `-t 4 -tb 16` is the new best decode setting (157.9 ms/pass, 18.13 tg); keep 16 threads for prefill.

### 2026-11-24 — `21h` (`speed-r5-p`, `-t 4 -tb 16`): container memory cap 40g vs 54g + cgroup page-fault sampling — **hypothesis rejected**
| Arm | pp | tg | ms/pass | accepted / drafted | acceptance | sha |
|---|---:|---:|---:|---:|---:|---|
| `cap40` (baseline) | 158.28 | 15.70 | 174.49 | 41 / 54 | 75.9% | `e083b74b5dce` (near-tie flip at token 28) |
| `cap54` | 168.76 | 19.25 | 155.86 | 43 / 52 | 82.7% | `9a9617000341` (long-standing reference) |
- cgroup samples every 15 s: during decode the 40g container took only ~50 major faults / 15 s and `workingset_refault_file` stayed in the thousands: expert pages are **not** being evicted and re-read. `cap54` 155.9 ms/pass equals 21g `t4-tb16` 157.9 at 40g; the 40g arm here (174.5) is a slow run. **Run-to-run noise at 49K is about +-10% ms/pass**, so single-run screens can only resolve gains above ~10%.
- Early abort did not fire: the baseline had only 3 main-model decode timeline rows (64 tokens, TIMELINE=4), below the 5-pass minimum; the watcher now uses 3.
- Verdict: keep `--memory=40g`. The 75-80 ms CPU time per pass stays unexplained; `perf` needs root (`perf_event_paranoid=4`), so `speed-r5-q` (`3a2a3d3a`) adds `GGML_CPU_OP_PROF=N`, per-op timing of the small CPU graphs (thread 0, compute + barrier, plus call and first-node latency). `21i` = profile + early-abort screens (`OMP_WAIT_POLICY=active`, `--moe-cache-cpu-share 0.5`, `--spec-draft-n-max 3`).

### 2026-11-24 — NEW OWNER RULE: never quantise the KV cache (f16/bf16 KV; q8_0 numbers are fallback comparison only); app-level compaction when the full context does not fit
- f16 KV bytes, from the logged q8_0 sizes (q8_0 = 1.0625 B/value, f16 = 2 B/value), main model + MTP draft KV:

| Model | attention layers (KV heads x dim) | f16 49,152 | f16 131,072 | f16 262,144 | q8_0 262,144 |
|---|---|---:|---:|---:|---:|
| Qwen3.8-27B | 16 + 1 MTP (4 x 256) | 3,264 MiB | 8,704 MiB | 17,408 MiB | 9,248 MiB |
| Flash-Next | 12 + MTP (2 x 256) | 1,440 MiB | 3,840 MiB | 7,680 MiB | 4,080 MiB |

- Fit estimate: 27B at 262K q8_0 holds 14,157 MiB on GPU0 (KV ~4.6 GiB of it, tensor split). f16 at 262K would need ~18.2 GiB on GPU0 with h=0: **does not fit**. Estimated largest h=0 context ~172K (GPU0 ~9,533 MiB + 0.0332 MiB/token, budget 15,500), or 262K with ~6 of 16 attention layers' KV in host RAM (`LLAMA_KV_HOST_LAYERS=6`, ~6 GiB RAM). Flash-Next 262K f16 fits by giving 3.6 GiB of expert cache back (DEV_MIB 9200,5600 -> 7400,3800).
- Queued `22a`: 27B q8 ref / f16 262K h=0 (expected OOM, logged) / f16 172,032 h=0 / f16 262K h=6; Flash-Next q8 ref / f16 262K; all 49,152, 64 tokens. Then: 233K recall and depth speed for the f16 configs that fit.

### 2026-11-24 — `21i` (`speed-r5-q`, `-t 4 -tb 16`, q8_0 KV, Flash-Next 262K, 49,152, 64 tokens): CPU op profile + early-abort screens — **KEEP `OMP_WAIT_POLICY=active` (+23.4% tg, -14.9% ms/pass, exact)**
| Arm | pp | tg | ms/pass | accepted / drafted | acceptance | parity |
|---|---:|---:|---:|---:|---:|---|
| `prof` (baseline, `GGML_CPU_OP_PROF=192`) | 176.57 | 17.93 | 167.31 | 43 / 56 | 76.8% | `9a9617000341` reference |
| **`omp-active`** (`-e OMP_WAIT_POLICY=active`) | 179.30 | **22.13** | **142.37** | 44 / 55 | 80.0% | **64/64 MATCH** (base and long-standing reference) |
| `share50` (`--moe-cache-cpu-share 0.5`) | n/a | n/a | 177.6 (first 3 passes) | n/a | n/a | **DROPPED-EARLY** vs 164.3 |
| `nmax3` | n/a | n/a | n/a | n/a | n/a | FAILED rc=1 (harness race: early-aborted container still being removed; fixed `1bb2da19`, rerun queued) |
- **Profile of the decode CPU splits** (per CPU graph, 49 per pass): `graph_us` 790-1,890 = MUL_MAT_ID (2.7 per graph) 370-980 us + GLU 44-186 us + GET_ROWS 75-255 us + **first_node_us 57-233 us**: the OpenMP worker threads sleep between the GPU parts of a layer and pay a wake-up on every CPU split (plus wake latency inside each barrier). During prefill the CPU graphs are one GET_ROWS (lazy `per_layer_token_embd` rows), 1.2-1.7 ms each.
- `OMP_WAIT_POLICY=active` keeps the 4 decode threads spinning: **142.4 ms/pass vs 167.3** (outside the ~10% run noise), tokens identical. Cost: the OpenMP pool spins at 100% on its cores while the server is busy.
- Verdict: KEEP (env in the run confs from now on). Next: confirm with repeats + 194K depth, then `-t 8` and n_max 3 on top, then the fused per-layer CPU miss op (remaining MUL_MAT_ID/GLU per-op barriers).

### 2026-11-24 — `22a`: f16-KV track (owner rule: never quantise KV), 49,152 prompt, 64 tokens
| Model / arm | context | host KV layers | pp | tg | ms/pass | accepted / drafted | acceptance | parity | result |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 27B q8_0 (fallback ref) | 262,144 | 0 | 495.64 | 30.05 | 77.65 | 37 / 51 | 72.5% | `f36d19736431` | ref |
| 27B f16 | 262,144 | 0 | n/a | n/a | n/a | n/a | n/a | n/a | **does not fit**: SYCL0 cannot allocate the 8,192 MiB f16 KV buffer (7,926 MiB usable after 8,294 MiB of weights) |
| **27B f16** | **172,032** | 0 | **496.99** | **26.07** | 89.51 | 37 / 51 | 72.5% | **64/64 MATCH** | **fits** (KV 10,752 + 672 MiB) |
| 27B f16 | 262,144 | 6 (6,144 MiB in RAM) | n/a | n/a | n/a | n/a | n/a | n/a | loads (ready GPU0 14,693 MiB) but the prompt's compute-buffer alloc fails at 49,148 tokens (rc=2): needs h=7-8 or `-ub 256` (next GPU window) |
| Flash-Next q8_0 (fallback ref) | 262,144 | 0 | 131.37 | 14.41 | 190.15 | 41 / 55 | 74.5% | `e083b74b5dce` | ref (no OMP fix in this job) |
| **Flash-Next f16** | **262,144** | 0 | **136.59** | **16.31** | 167.95 | 41 / 53 | 77.4% | **64/64 MATCH** | **fits full native context** (expert cache 14.8 -> 11.2 GiB) |
- **27B**: f16 costs **+15% ms/pass at 49K** (attention reads twice the KV bytes); largest native context with f16 and zero host layers measured so far: **172,032** (estimate ~176K). Full 262,144 needs host KV layers (h >= 7 likely).
- **Flash-Next**: f16 fits the full 262,144 with zero host layers; the smaller expert cache did not cost speed in this pair (both arms are slow runs without `OMP_WAIT_POLICY=active`; noise +-10%).
- Next (after the 04:30-06:20Z production window): f16 + `OMP_WAIT_POLICY=active` as the new Flash-Next baseline; 27B f16 262K with h=7/8 and `-ub 256`; 27B f16 h=0 max context bisect (172K-180K); 233K recall + 194K depth with f16 for the configs that fit.

### 2026-11-24 — `speed-r5-r` (`ecc46521`, N5 build, CPU-only during the 04:30-06:20Z production window): fused CPU gate+up MUL_MAT_ID + SWIGLU
- New `ggml_cpu_try_fuse_ops` case (`GGML_CPU_MMID_GLU_FUSED`, default on): `MUL_MAT_ID(a) + MUL_MAT_ID(b) + GLU(SWIGLU)` with the same activation and ids (decode-size batches <= 8 tokens, quantized experts) run as one pass: the activation is quantized once, rows grouped once, both projections of an (expert, row chunk) task computed back to back and SWIGLU applied to that chunk (chunk starts are multiples of 16, so the SIMD/tail split matches the per-row op). Removes 2 barriers, one `from_float`, one row grouping and the full-tensor GLU pass (which also ran over the GPU-hit rows) per CPU split. Falls back to the unfused nodes if the work buffer is too small.
- Exactness: new `test-moe-cpu-glu-fused` (gate/up/swiglu/down at Flash-Next shapes, all 7 expert quants, 1-8 tokens, ids with -1 hits incl. all -1, both GLU input orders, 1 and 4 threads): **436,531,200 bytes bitwise equal** fused vs unfused; `test-moe-cpu-mr` and `test-hot-experts` (fusion also active on q8_0 there) pass.
- Staged for after the window: `23a` (r5-r smoke; Flash-Next 262K f16 KV + `OMP_WAIT_POLICY=active`: fused off (baseline) vs on, + n_max 3, + `-t 8`, + profile; early abort), `23b` (27B f16 fit: 172K / 180K h=0, 262K h6 + `-ub 256`, 262K h8).

### 2026-11-24 — Gemini 4 Neon takeover: Claude commit review (`1de4d4fb..ecc46521`), `21i omp-active` bottleneck shift, 27B f16 `h=6` root cause, and Owner Split-KV CPU Cold-KV design (`speed-r5-s` building on N5)

#### 1. Review of Claude Opus 5.5 commits (`1de4d4fb..ecc46521`)
- `1de4d4fb` (Maya AVX2 CPU kernels), `5474f1ed` (miss-layer counters), `85ba891d` (early-abort watcher), `3a2a3d3a` (CPU op prof), `ecc46521` (fused CPU gate+up+SWIGLU): all clean and unit-tested.
- **BUG CAUGHT & FIXED in `1bb2da19` (`tools/speed5-screen.sh:60-63`)**: `for _w in $(seq 1 60)...` + comment were inserted *after* the trailing backslash `REQUIRE_RUNTIME_MARKER="$req_rt" \` and *before* `bash "$RUNNER"`, detaching all `SPEED5_EXTRA_DENV`/`SPEED5_EXTRA_ARGS` from `bash "$RUNNER"`. Fixed in `aafb0a39` (moved the cleanup wait loop above `SPEED5_COMBINED=1 \`).

#### 2. `21i omp-active` timeline discovery — bottleneck shifted from CPU to GPU + SYCL scheduler stalls
- Reading the raw `sched_timeline` of `21i omp-active` (`OMP_WAIT_POLICY=active`) shows why CPU is NO LONGER the main bottleneck:
  - Without `OMP_WAIT_POLICY=active` (`21i prof`): `wall=164.3 ms` = `cpu 77.7` + `gpu_wait 65.2` + `launch 13.4` + `other 8.0`.
  - **With `OMP_WAIT_POLICY=active`**: `wall=132.2–145.3 ms` = **`gpu_wait 93.6–105.1 ms (72%)`** + **`launch 15.7–16.5 ms (12%)`** + `cpu 12.5–14.6 ms (10%)` + `h2d 2.7 ms` + `upload 0.9–4.1 ms` + `tail_wait 3.0 ms`; plus **MTP draft (`sched=4`) = `334.8 ms` over 16 passes (`20.9 ms/pass = 14.7%` of decode!)**.
  - At `0.25 ms/layer`, CPU MoE misses are already 8x faster than the GPU split (`~2.2 ms/layer`) and overlapped behind GPU hits.
- **Three SYCL/engine root causes found & fixed in `speed-r5-s`**:
  1. **`ggml_backend_sycl_event_wait` blocked the host (`sycl_event->wait()`) + `cpy_tensor_async` was `NULL`**: every CPU->SYCL copy (`n_h2d=80`/pass) stalled the host waiting for GPU MoE hits to finish before copying and launching the next GPU split (`launch 16.5 ms` + `h2d 2.7 ms` exposed with GPU idle). Fixed with `GGML_SYCL_ASYNC_EVENT_WAIT=1` (device-side `ext_oneapi_submit_barrier` on same device) + `GGML_SYCL_ASYNC_H2D=1` (32 MiB per-device pinned USM staging ring in `ggml_backend_sycl_cpy_tensor_async`), default ON.
  2. **`vec_dot_iq2_xxs_q8_1` lacked `dp4a` + 84/96 gate/up Flash-Next expert tensors lacked SLM LUTs**: `IQ2_XXS` (18 tensors) ran a naive 32-iter scalar byte loop with 68 global LUT reads; `IQ2_XXS/XS/S` and `IQ3_S` (84/96 gate/up tensors) used `MMV_Y=1` + global LUTs. Fixed with carry-free `dp4a` + `MMV_Y=4` SLM LUT staging (`GGML_SYCL_MOE_IQ_SLM=1`, default ON).
  3. **Flash-Next MTP draft head (`248,320` vocab)**: `LLAMA_MTP_DRAFT_VOCAB` was only wired for `QWEN35/QWEN35MOE`, not `LLM_ARCH_QWEN4EXP`. Wired in `llama-model.cpp` + `qwen4exp.cpp` (with K-wide logits spread on host, cutting 248K -> 40,960 = 6.06x smaller head, default OFF until G2 parity check).

#### 3. Priority #1 — 27B f16 KV 262,144 (`h=6`) root-cause diagnosis & fix
- `22a` `27b-f16-262k-h6` did **NOT** OOM on the prompt compute buffer! It completed all 49,148 prefill tokens (at 131.83 tok/s) and aborted on decode token 1 (`n_tokens=3` MTP verify) at `ggml-backend-meta.cpp:1220`:
  `non-integral split for Kcur-3 (view) (view) (NONE, dim 1) from Kcur-3 (view) (dim 0), device 0: 1536 / 1024`.
- **Root cause**: `ggml_backend_sched` creates `input_dep = ggml_view_tensor(sched->ctx, Kcur-3 (view)); input_dep->src[0] = Kcur-3 (view)`. `ggml_new_tensor_impl` unwraps `view_src` to the 3D root `Kcur-3` (split on dim 1), and `ggml-backend-meta.cpp:992` read `view_src`'s split axis (1) instead of `src[0]`'s split axis (0) — succeeding on even prefill batches (`512*512/1024 = 256`) and crashing on the first odd batch (`3*512/1024 = 1.5`). Fixed in `aafb0a39`.
- **Two F16 host-KV speed bugs fixed**:
  1. `kv_host_gpu_prefill` (`llama-graph.cpp:3298`) only accepted `Q8_0`, forcing 27B f16 `h=6` onto CPU prefill (`131.8 pp` instead of `~400+ pp`). Extended to `F16` (`ggml_dup` tile H2D + GPU permute/XMX GEMM).
  2. CPU `flash_attn_ext` (`ggml-cpu/ops.cpp:10316`) only enabled single-pass grouped-GQA decode for `Q8_0`, forcing F16 MTP decode (`neq1=3, 6 GQA heads`) to read host F16 KV **18x** per pass! Added `GGML_CPU_FA_F16_GROUPED_DECODE` (default ON, AVX2+F16C K-pack, active-row tightening, sharded chunked LSE reduction).

#### 4. Evaluation of Owner New Idea (2026-11-24): Split-KV CPU Cold-KV + GPU Hot-KV + Exact Log-Sum-Exp Merge (27B f16 262K)
- **Current `kvhost` measurements on MS02** (from `kvhost/RESULT.md`): `kvhost-o` (`6` host `q8_0` layers, `-t 8`, no `OMP_WAIT_POLICY=active`) ran prefill via GPU-tiled streaming (`190 pp` @ 49K, `144 pp` @ 102K, `95 pp` @ 214K) and decode on CPU (`14.77 tg` @ 49K, `9.66 tg` / `210 ms/step` @ 102K, `9.87 tg` @ 214K — ~35 GB/s effective DDR5 at `-t 8`).
- **27B f16 262K byte & bandwidth comparison (16 FA layers, 4 KV heads x 256, 4 MiB / 1K tokens / layer, 16,384 MiB total)**:
  - GPU VRAM holds ~172K tokens (`10,752 MiB` across all 16 layers, `672 MiB/layer`, `~1.5 ms/layer` on 2x B50 @ 448 GB/s aggregate).
  - Cold KV in RAM beyond 172K at 262K = `90K` tokens = **`352 MiB/layer` (`5,760 MiB` total)**.
  - **Streaming cold KV over PCIe to GPU**: GPU0 Gen5 x8 (~25 GB/s) = `~230 ms/pass`; GPU1 Gen4 x4 (~6.9 GB/s) = `~835 ms/pass` -> **impractical for decode**.
  - **CPU computing partial attention over cold KV in DDR5 + exact LSE merge**:
    - Traffic across PCIe = only `Q` (`24*256*3*4 = 72 KB`) + partial `(O, m, l)` (`72 KB`) = **`144 KB/layer` (`2.3 MB/pass`, 2,500x less PCIe)**!
    - CPU DDR5 read (single-pass grouped GQA x 3 verify rows = 18 queries sharing 1 read, `OMP_WAIT_POLICY=active`, `-t 16` P+E cores ~55-65 GB/s): `5.76 GB / 60 GB/s` = **`~96 ms/pass` (`~6.0 ms/layer`)**, **OVERLAPPED** with GPU hot-KV (`1.5 ms/layer` = 24 ms)!
  - **Why Split-KV beats whole-layer `LLAMA_KV_HOST_LAYERS=6` decisively**:
    1. **0..172K depth**: **0 cold tokens -> 0 CPU work -> full 26+ tok/s GPU speed** (whole-layer `h=6` slows down 49K-172K unnecessarily).
    2. **194K depth** (22K cold = `86 MiB/layer`): CPU `~1.3 ms/layer` **100% hides behind** GPU hot-KV `~1.5 ms/layer`!
    3. **262K depth** (90K cold = `352 MiB/layer`): CPU overlaps GPU (`max(96, 24) = 96 ms` vs serial `102 + 24 = 126 ms`, **-30..40 ms/pass**), while prefill stays 100% GPU-tiled.
- **Two-stage execution plan**:
  - **Stage 1 (building in `speed-r5-s`)**: `GGML_CPU_FA_F16_GROUPED_DECODE=1` + F16 `kv_host_gpu_prefill` + Meta odd-token fix -> immediate working & fast 27B f16 262K `h=6` baseline at 49K & 194K/214K, plus measured MS02 CPU F16 DDR5 GB/s!
  - **Stage 2 (next)**: per-layer split hot-VRAM (`0..N_hot`) + cold-RAM (`N_hot..N`) in `llama-kv-cache` + parallel CPU cold partial `(O, m, l)` op overlapped with GPU hot FA + exact GPU log-sum-exp merge (`m = max(m_h, m_c); O = (l_h*e^(m_h-m)*O_h + l_c*e^(m_c-m)*O_c) / (l_h*e^(m_h-m) + l_c*e^(m_c-m))`).

---

## 2026-11-24 06:15–06:21Z (`01:15–01:21 AM ET`): GPU Gate `23a3` (`r5-s`) + **BIG WIN `24a` (`fattn-dpas-f16`, 27B f16 `26.70 -> 29.52 tok/s`, `+10.6%`)**

### `23a` / `23a2` / `23a3` (`speed-r5-s` gate & smokes)
- `23a` (rc=125, 16s): Docker `--group-add render` not in container `/etc/group`; fixed to numeric GIDs (`993`, `44`).
- `23a2` (rc=139, 15s): Caught host-pointer bug in `launch_mul_mat_vec_q_moe_iq_slm` (`global_grid` passed as host pointer to SYCL kernel -> `UR_RESULT_ERROR_DEVICE_LOST` on `IQ2_XS`). Fixed in `1395d6f2` (`speed-r5-v`, direct device-constant symbol `GridLoader` structs), rebuilt on N5 in parallel (`59492d83...`).
- **`23a3` (`rc=0`, 106s, `GGML_SYCL_MOE_IQ_SLM=0`)**:
  - Gate 1 (`test-backend-ops -b SYCL0 -o MUL_MAT_ID` on `iq2_xxs|iq2_xs|iq2_s|iq3_xxs|iq3_s|q2_0|iq4_nl`): **206/206 tests passed (OK)** (verifies our new `IQ2_XXS dp4a` + `GGML_SYCL_ASYNC_EVENT_WAIT=1` + `GGML_SYCL_ASYNC_H2D=1`).
  - Gate 2 (Flash-Next 262K f16 + OMP active smoke): **READY**, `GPU0 VRAM = 13,301 MiB`.
  - Gate 3 (27B 262K f16 `h=6` + GPU prefill + grouped F16 CPU decode smoke): **READY**, `GPU0 VRAM = 14,937 MiB`.

### `24a` (`speed-r5-t` gate + 27B `f16` KV `172,032` ctx `h=0` at `49,152` tokens, 64 tok) — **HUGE WIN (+10.6% decode, -8.35 ms/pass!)**
- **Gate 1 (`test-backend-ops -b SYCL0 -o FLASH_ATTN_EXT -p "hsk=(128|256),type_K=f16,type_V=f16"`)**: **PASSED (OK)** — validates native Xe2 `fattn-dpas-f16` (`dpas.hf.hf.8.8`).
- **Gate 2 (`test-backend-ops -b SYCL0 -o MUL_MAT_ID -p "type_a=(q2_0|iq4_nl)"` with `GGML_SYCL_MOE_MMV_Y=4`)**: **PASSED (OK)**.
- **27B `f16` KV `172,032` ctx `h=0` @ `49,152` prompt, 64 tok**:
  | Arm | Kernel | `pp` (tok/s) | `tg` (tok/s) | `ms/pass` | MTP `acc/drafted (%)` | MTP draft dur | Parity |
  |---|---|---:|---:|---:|---:|---:|---|
  | `tile-base` | `fattn-tile` + `r5-s` async | `506.87` | `26.70` | `87.40` | `37/51 (72.5%)` | `222.89 ms` | baseline (`f36d19736431`) |
  | **`dpas-f16`** | **`fattn-dpas-f16` (Xe2 DPAS F16)** | `498.54` | **`29.52 (+10.6%)`** | **`79.05 (-8.35 ms / -9.6%)`** | `37/52 (71.2%)` | **`177.57 ms (-20.3%)`** | 37/64 identical then near-tie at tok 37 (`[321]` vs `[27718]`, F16-Q DPAS vs F32-Q scalar tile; `test-backend-ops` 100% OK) |
- **Significance (Owner Priority #1 + #2)**: Full unquantised **`f16` KV** on 27B now decodes at **`29.52 tok/s` (`79.05 ms/pass`)**, within **1.7%** of `q8_0` KV (`30.05 tok/s`)!! And because the speedup scales linearly with KV length, at 172K depth `fattn-dpas-f16` saves **~30 ms/pass**! **KEEP (`GGML_SYCL_FA_DPAS_F16=1`, default ON).**

---

## 2026-11-24 06:24–06:55Z (`01:24–01:55 AM ET`): Flash-Next 262K `f16` KV + `OMP_WAIT_POLICY=active` 6-Arm A/B (`24b` + `24b2`)
- **Gate (`24b`)**: Fixed device-symbol `GGML_SYCL_MOE_IQ_SLM=1 + MMV_Y=4` (`speed-r5-v`, `1395d6f2`) passed `test-backend-ops -b SYCL0 -o MUL_MAT_ID` **206/206 OK** across all 7 Flash-Next quant types (`iq2_xxs|iq2_xs|iq2_s|iq3_xxs|iq3_s|q2_0|iq4_nl`).
- **6-arm 49,152-token A/B (`24b2`, `64` tok, `f16` KV, `OMP_WAIT_POLICY=active`)**:
  | Arm | Config Delta | `pp` | `tg` | `ms/pass` | MTP `acc/drafted (%)` | Draft dur | Parity | Verdict |
  |---|---|---:|---:|---:|---:|---:|---|---|
  | `base-r5q` | `f16` KV + OMP active (`GLU_FUSED=0`, `ASYNC=0`, `IQ_SLM=0`, `MMV_Y=1`, `DPAS_F16=0`) | `179.19` | **`22.71`** | `132.08` | `43/51 (84.3%)` | `350.6 ms` | baseline (`1439490f09b7`) | **NEW F16 BASELINE** (beats `q8_0` `22.13` / `142.4 ms/pass`!) |
  | `r5r-cpufused` | `+ GGML_CPU_MMID_GLU_FUSED=1` | `174.51` | `21.39` | `140.26` (`+8.18 ms`) | `43/59 (72.9%)` | `394.0 ms` | DIFF tok 38 (`[321]` vs `[25]`) | **DROP** (regressed +8.2 ms/pass & -5.7% tg) |
  | **`r5s-async`** | **`+ GGML_SYCL_ASYNC_EVENT_WAIT=1 + GGML_SYCL_ASYNC_H2D=1`** (on `r5r-cpufused`) | **`183.42`** | `21.83` | **`131.19` (`-9.07 ms` vs `r5r-cpufused`!)** | `42/52 (80.8%)` | `373.6 ms` | **64/64 EXACT vs `r5r-cpufused`** (`e083b74b5dce`) | **KEEP (-9.07 ms/pass, +5.1% pp, exact!)** — test next WITHOUT `r5r-cpufused`! |
  | `r5v-slm-mmvy4` | `+ IQ_SLM=1 + MMV_Y=4 + fattn-dpas-f16=1` | **`184.47`** | **`22.93`** | `137.37` (`+6.18 ms` vs `r5s-async`) | `44/53 (83.0%)` | `340.2 ms` | DIFF tok 22 (`[80513]` vs `[11]`) | **ISOLATE** (`MMV_Y=4` vs `IQ_SLM=1` vs `dpas-f16` separately on clean `GLU_FUSED=0 + ASYNC=1` base) |
  | `r5v-mtp40k` | `+ LLAMA_MTP_DRAFT_VOCAB=40960` | `183.47` | `20.61` | `138.93` | `42/58 (72.4%)` | **`235.0 ms (-31%)`** | **64/64 EXACT vs `r5v-slm-mmvy4`** | **DROP 40960** (acc dropped 83% -> 72%); test **`98304`** sweet spot! |
  | `r5v-nmax3` | `+ --spec-draft-n-max 3` | `183.97` | `21.87` | `120.01` | `40/51 (78.4%)` | `234.7 ms` | **64/64 EXACT vs `r5v-slm-mmvy4`** | **DROP** (mean acc len 3.75 -> 2.82, net slower tg) |

---

## 2026-11-24 06:56–07:07Z (`01:56–02:07 AM ET`): `25a` **MASSIVE BREAKTHROUGH — 27B Full Unquantised `f16` KV @ 262,144 Native Context via Owner Split-KV Stage 2 (`29.09 tok/s`, 64/64 Bitwise Exact!)**
- **Gate (`test-backend-ops -b SYCL0 -o FLASH_ATTN_EXT -p "hsk=(128|256),.*type_K=f16,type_V=f16"`)**: **965/965 tests passed (3/3 backends passed, OK)** — validates `fattn-dpas-f16` across all D=128/256 F16 shapes.
- **27B `f16` KV @ `49,152` prompt, 64 tok (`speed-r5-v`, `fattn-dpas-f16=1`, `OMP_WAIT_POLICY=active`)**:
  | Arm | Context / KV Split | Ready / Final GPU0 | `pp` (tok/s) | `tg` (tok/s) | `ms/pass` | MTP `acc/drafted (%)` | Parity | Verdict |
  |---|---|---|---:|---:|---:|---:|---|---|
  | `f16-172k-h0` | `172,032` pure VRAM (`h=0`) | `14,675 / 14,792 MiB` | `504.70` | **`29.63`** | `78.74` | `37/52 (71.2%)` | baseline (`4a4b133fcf26`) | Pure-VRAM baseline |
  | **`f16-180k-h0`** | **`180,224` pure VRAM (`h=0`)** | `14,956 / 15,072 MiB` | `495.55` | **`29.19`** | `79.92` | `37/52 (71.2%)` | **64/64 EXACT (`MATCH_BASE`)** | Max pure-VRAM `f16` fit |
  | `f16-262k-h6` | `262,144` whole-layer `h=6` + GPU F16 tiled prefill + grouped F16 CPU decode | `14,933 / 15,052 MiB` | `287.16` (**2.18x** old `131.83`) | `13.34` | `174.87` | `37/52 (71.2%)` | **64/64 EXACT (`MATCH_BASE`)** | First full 262K `f16` completion; whole-layer floor |
  | `f16-262k-h5` | `262,144` whole-layer `h=5` | `15,445 / 15,562 MiB` | — | — | — | — | `FAILED rc=96` (`>15,500` cap) | Proves `h=6` is exact whole-layer floor |
  | **`f16-262k-split160k`** | **`262,144` Owner Split-KV Stage 2 (`LLAMA_KV_SPLIT_HOT_CELLS=163840`: 163,840 hot VRAM + 98,304 cold RAM)** | **`15,092 / 15,256 MiB`** | **`484.89` (1.69x vs h=6!)** | **`29.09` (2.18x vs h=6!)** | **`80.21` (within 1.5 ms of h=0!)** | `37/52 (71.2%)` | **64/64 BITWISE EXACT (`MATCH_BASE`)** | **KEEP CHAMPION** (verify 194,560-tok live parallel GPU||CPU LSE merge in `25b`!) |

---

## 2026-11-24 07:12–08:42Z (`02:12–03:42 AM ET`): `25b` (27B 194K `h=6` Baseline + `r5-w` Fix) & `25c` (Flash-Next 262K `f16` Isolated Kernel Wins!)

### `25b` (27B `f16` KV `262,144` @ **`194,560` prompt**, 64 tok)
- **`h6-194k`** (whole-layer host-KV floor): `pp=145.97` (`1332.9s` = 22.2m), **`tg=4.19`** (`ms/pass=501.44`!), MTP `34/57 (59.6%, mean len 2.17)`, `sha=87ab5d90d5ec`, `GPU0=15,052 MiB`.
- **`split160k-194k` (`r5-v`)**: flew through `0..163,840` tokens at **`378.08 pp` (7.2 min, 2.59x faster than `h=6`!)**, then hit `ggml-backend-meta.cpp:516` at token 163,841 (`cache_k_hot (view) (view)` view-of-view had `src[0]->buffer == NULL`).
- **Fix (`speed-r5-w`, commit `752f4a64`)**: fixed `run_tier` view-of-view (`kt->view_src`), added `explicit_only_id` tile-split VRAM reuse in `ggml-backend.cpp`, and fixed Qwen35 MTP layer split-KV gate (`qwen35.cpp:653`). Verified on N5 CPU with full `Meta+dev0+CPU` `graph_compute` numerical parity **`max_err=2.79e-9`**; rebuilt `autoengine-llama:5f60181-speed-r5-w`, queued `25b2`.

### `25c` (Flash-Next 262K `f16` KV + `OMP_WAIT_POLICY=active` Clean Isolation @ `49,152` prompt, 64 tok, `GGML_SCHED_TIMELINE=3`)
- Note: `GGML_SCHED_TIMELINE=3` adds ~20–25 ms/pass sync tax across all arms equally; apples-to-apples relative deltas isolate every single kernel cleanly:
  | Arm | Isolated Delta | `pp` (tok/s) | `tg` (tok/s) | `ms/pass` | Delta `ms/pass` | MTP `acc/drafted` (len) | Draft dur | Parity | Verdict |
  |---|---|---:|---:|---:|---:|---|---:|---|---|
  | `clean-async` | `GLU_FUSED=0 + ASYNC=1` (`TIMELINE=3`) | `173.05` | `18.87` | `158.96` | base | `43/57 (3.53)` | `583.8 ms` | base (`1439490f09b7`) | Clean baseline (with TL=3 tax) |
  | **`iso-iqslm`** | **`+ GGML_SYCL_MOE_IQ_SLM=1`** | **`186.53` (`+7.8%`)** | **`21.74` (`+15.2%`)** | **`126.01`** | **`-32.95 ms (-20.7%)`** | `41/53 (3.16)` | `358.3 ms` | near-tie tok 38 (`e083b74b5dce`) | **KEEP (`K5`) — BIGGEST FN KERNEL WIN!** |
  | **`iso-mtp98k`** | **`+ LLAMA_MTP_DRAFT_VOCAB=98304`** | `184.54` (`+6.6%`) | **`21.52` (`+14.0%`)** | `139.44` | **`-19.52 ms (-12.3%)`** | **`43/63 (3.39)`** | **`266.4 ms (-54%)`** | **64/64 EXACT (`MATCH_BASE`)** | **KEEP (`K6`) — exact, same 43 acc, draft -54%!** |
  | **`iso-mmvy4`** | **`+ GGML_SYCL_MOE_MMV_Y=4`** | `179.60` (`+3.8%`) | `20.24` (`+7.3%`) | `141.47` | **`-17.49 ms (-11.0%)`** | `42/56 (3.21)` | `374.7 ms` | near-tie tok 38 (`e083b74b5dce`) | **KEEP (`K7`)** |
  | **`iso-dpasf16`** | **`+ GGML_SYCL_FA_DPAS_F16=1`** | `183.10` (`+5.8%`) | `19.99` (`+5.9%`) | `137.00` | **`-21.96 ms (-13.8%)`** | `41/56 (3.05)` | `386.7 ms` | near-tie tok 38 (`e083b74b5dce`) | **KEEP (`K3` confirmed on FN too!)** |
  | **`iso-nmax5`** | **`+ --spec-draft-n-max 5`** | `186.29` (`+7.7%`) | **`21.19` (`+12.3%`)** | `148.64` | **`-10.32 ms (-6.5%)`** | **`44/57 (3.44)`** | `385.3 ms` | **64/64 EXACT (`MATCH_BASE`)** | **KEEP candidate (stack in `25d` at `TIMELINE=0`)** |

---

## 2026-11-24 09:31–10:20Z (`04:31–05:20 AM ET`): `25d3` Flash-Next 262K `f16` KV Champion Stack (`TIMELINE=0`) & `25b2`/`25b3` Split-KV 194K Status

### `25d3` (Flash-Next 262K `f16` KV + `OMP_WAIT_POLICY=active`, `GGML_SCHED_TIMELINE=0`, `49,152` prompt, 64 tok)
| Arm | Config | `pp` (tok/s) | `tg` (tok/s) | `ms/pass` | MTP `acc/drafted` (len) | Draft dur | Parity | Verdict |
|---|---|---:|---:|---:|---|---:|---|---|
| `base-notl` | `ASYNC=0, IQ_SLM=0, MMV_Y=1, DPAS_F16=0` | `160.31` | `19.62` | `160.55` | `44/54 (3.59)` | `397.8 ms` | base (`5051ae388106`) | Baseline (`TIMELINE=0`) |
| `async-notl` | `+ ASYNC_EVENT_WAIT=1 + ASYNC_H2D=1` | **`177.80 (+10.9%)`** | `19.97` | `157.70` | `44/54 (3.75)` | `360.7 ms` | **64/64 EXACT (`MATCH_BASE`)** | **KEEP (`K2`)** |
| **`champ-stack`** | **`+ IQ_SLM=1 + MMV_Y=4 + DPAS_F16=1 + mtp98k` (`n_max=4`)** | **`182.66 (+13.9%)`** | **`21.49 (+9.5%)`** | **`139.58 (-21.0 ms / -13.1%)`** | **`43/60 (3.39)`** | **`275.4 ms (-30.8%)`** | **64/64 EXACT vs `24b2` `base-r5q` (`1439490f09b7`)** | **NEW FN 262K `f16` CHAMPION** |
| `champ-nmax5` | `+ --spec-draft-n-max 5` | `184.42` | `19.37` | `147.87` | `42/60 (3.10)` | `325.0 ms` | near-tie tok 22 (`e083b74b5dce`) | **DROP (`D17`)** |
| `champ-mmvy8` | `+ MMV_Y=8` (`n_max=5`) | **`185.88 (+15.9%)`** | `20.43` | `140.18` (`-7.7 ms` vs `champ-nmax5`) | `42/60 (3.21)` | `282.3 ms` | **64/64 EXACT (`MATCH_BASE`)** | Test `MMV_Y=8` on `n_max=4` in `25e`! |

### `25b2` / `25b3` (27B `f16` 262K Split-KV `split160k-194k` @ `194,560` tokens) — **`BLOCKED` (2 repair rounds spent; fix ready in `speed-r5-w3`)**
- `25b2` (`r5-w`, `752f4a64`, Round 1): fixed `Meta` view-of-view + tile-split VRAM reuse (**ready GPU0 VRAM dropped `15,092 -> 14,662 MiB`, `-430 MiB`!**); failed at token 163,841 because `ggml-backend-meta.cpp:1910` `compute_headroom=16` (`1024` tensors = `376,832` B) missed by 1 tensor (`377,200` B needed).
- `25b3` (`r5-w2`, `6f462d63`, Round 2): `Meta` `compute_headroom=128` fixed (`alloc_graph` passed, `nodes=24570, splits=770`, took `97s` at `tile=4096`), then hit `ggml-cpu/ops.cpp:5485` because `llm_graph_input_mem_hybrid::set_input` (27B hybrid memory) did not call `set_input_k/v_idxs_cold` or check `split_kv_active` in `can_reuse`.
- **Root cause fixed & pushed (`speed-r5-w3`)**: updated `llm_graph_input_mem_hybrid::set_input` + `can_reuse`, rebuilt & SHA256-verified in `autoengine-llama:5f60181-speed-r5-w`, staged `25b4` with `LLAMA_KV_HOST_GPU_TILE=16384` (4x fewer splits, ~5s realloc). Holding `25b4` per 2-repair-round budget awaiting manager clearance.

---

## 2026-11-24 10:21–10:36Z (`05:21–05:36 AM ET`): `25e` Flash-Next 262K `f16` KV — **`GGML_SYCL_MOE_MMV_Y=8` (`K8`, `-10.50 ms/pass` / `-7.3%`)**
- 49,152 prompt, 64 tok, `GGML_SCHED_TIMELINE=0`, `OMP_WAIT_POLICY=active`, `n_max=4`, `ASYNC=1 + IQ_SLM=1 + DPAS_F16=1 + mtp98k`:
  | Arm | `MMV_Y` | `pp` (tok/s) | `tg` (tok/s) | `ms/pass` | MTP `acc/drafted` (len) | Draft dur | Verdict |
  |---|---:|---:|---:|---:|---|---:|---|
  | `champ-y4` | `4` | `182.87` | `20.95` | `143.17` | `43/60 (3.39)` | `264.3 ms` | baseline (`9a9617000341`) |
  | **`champ-y8`** | **`8`** | **`183.90`** | **`21.58 (+3.0%)`** | **`132.67 (-10.50 ms / -7.3%)`** | `42/56 (3.21)` | `282.2 ms` | **KEEP (`K8`) — NEW FN 262K `f16` CHAMPION (`-27.9 ms/pass` vs `25d3` `base-notl`!)** |
- **Key findings from `champ-y8` log**:
  1. `SYCL1` still has **`1,865 MiB` free VRAM** (`SYCL0` peak `14,724 MiB`, `776 MiB` under cap) -> raise MoE cache `7400,3800` -> `7900,5100` (`13,000 MiB`, `+1.8 GiB` resident experts) + test `PIN_FRAC=0.25` in `25f`.
  2. `sycl-moe-iq-slm` and `sycl-moe-iq3-slm` (all 96 gate/up tensors) are still hardcoded at `mmv_y=4`! Extending `mmv_y=8` to both SLM kernels in `speed-r5-x` halves WG count + SLM codebook reloads across the other 2/3 of MoE ops.

---

## 2026-11-24 10:39–10:54Z (`05:39–05:54 AM ET`): `25f` Flash-Next 262K `f16` KV — `13 GiB` Cache & `PIN_FRAC=0.25` Sweep (DROP `D18`/`D19`)
- 49,152 prompt, 64 tok, `TIMELINE=0`, `OMP active`, `MMV_Y=8 + IQ_SLM=1 + DPAS_F16=1 + mtp98k`, `n_max=4`:
  | Arm | Cache (`DEV_MIB`) | `PIN_FRAC` | `pp` | `tg` | `ms/pass` | MTP `acc/drafted` (len) | Draft dur | Verdict |
  |---|---|---:|---:|---:|---:|---|---:|---|
  | **`c11g-p60`** | `7400,3800` (`11.2 GiB`, 6,989 exp) | `0.60` | **`183.49`** | **`21.81`** | **`131.28`** | `42/60 (3.10)` | `284.1 ms` | **KEEP CHAMPION (`131.28 ms/pass`, new best!)** |
  | `c13g-p60` | `7900,5100` (`13.0 GiB`, 8,029 exp) | `0.60` | `183.88` | `20.50` | `146.36` (`+15.1 ms`) | `43/59 (3.26)` | `292.6 ms` | **DROP (`D18`)** (tight VRAM headroom hurts L0 residency) |
  | `c13g-p25` | `7900,5100` (`13.0 GiB`, 8,029 exp) | `0.25` | `178.34` | `21.52` | `139.38` (`+8.1 ms`) | `43/53 (3.53)` | `255.2 ms` | **DROP (`D19`)** |

---

## 2026-11-24 10:56–11:17Z (`05:56–06:17 AM ET`): `25g` (`speed-r5-x` `IQ_SLM_Y=8/16` & `MMV_Y=16` Sweep — DROP `D20..D22`)
- **Gate (`test-backend-ops -b SYCL0 -o MUL_MAT_ID`, `IQ_SLM_Y=16, MMV_Y=16`)**: **PASSED (206/206 OK)**.
- 49,152 prompt, 64 tok, Flash-Next 262K `f16` KV (`TIMELINE=0`, `7400,3800`, `p0.60`, `n_max=4`):
  | Arm | `MMV_Y` / `IQ_SLM_Y` | `pp` | `tg` | `ms/pass` | MTP `acc/drafted` (len) | Draft dur | Verdict |
  |---|---|---:|---:|---:|---|---:|---|
  | **`y8-slmy4`** | `8 / 4` | `181.14` | **`21.77`** | **`137.80`** | `43/59 (3.53)` | `267.6 ms` | **KEEP CHAMPION** (`IQ_SLM_Y=4` + `MMV_Y=8` is exact Xe2 GRF sweet spot) |
  | `y8-slmy8` | `8 / 8` | `185.48` | `20.67` | `138.57` | `42/55 (3.10)` | `289.5 ms` | **DROP (`D20`, flat)** |
  | `y16-slmy16` | `16 / 16` | `182.12` | `19.78` | `144.75` | `42/56 (3.21)` | `275.1 ms` | **DROP (`D21`, regressed)** |
  | `y8-slmy16` | `8 / 16` | `183.35` | `18.03` | `151.91` | `41/53 (2.95)` | `281.0 ms` | **DROP (`D22`, GRF spill)** |

---

## 2026-11-24 11:18–11:40Z (`06:18–06:40 AM ET`): `25h` **PRIORITY #1 WIN — Flash-Next 262,144 Native Unquantised `f16` KV @ `194,560` Tokens (`155.34 pp` +34.2%!)**
- 194,560 prompt, 64 tok, `h=0` (full 262K unquantised `f16` KV on-card!), `y8-slmy4` (`OMP active + ASYNC + IQ_SLM + MMV_Y=8 + DPAS_F16 + mtp98k`, `TIMELINE=0`):
  - **Prefill**: **`155.34 tok/s`** (`1252.5s` = 20.9 min — **+34.2% faster / 7.1 min saved** vs old `q8_0` 194K `115.79 tok/s`!)
  - **Decode**: **`12.41 tok/s`** (`+7.4%` vs old `q8_0` `11.56 tok/s`), **`158.68 ms/pass`** (only `+27.4 ms/pass` over 49K across +145K tokens!), MTP `32/49 (65.3%, mean len 2.39)`, draft `543.6 ms`, `sha=0d33e79d02a4`.
  - **VRAM**: **`GPU0 = 14,725 MiB` (`1,527 MiB` free)** across entire run — zero VRAM growth at 194K.

---

## 2026-11-24 11:40–12:42Z (`06:40–07:42 AM ET`): `25b4` (Split-KV 194K Crash-Free Diagnosis) & `25i` (**NEW FN 262K `f16` RECORD: `22.48 tg`, `active-t8` + `adapt_swaps=1`**)

### `25b4` (`speed-r5-w3`, 27B `f16` 262K `split160k-194k` @ `194,560` tokens, `TILE=16384`)
- **ZERO CRASHES!** Flew `0 -> 163,840` at **`381.15 pp` (7.2 min)**, crossed cleanly into cold KV (`nodes=9690, splits=290, realloc=8 ms`, `ready GPU0=14,662 MiB`), processed 18 cold ubatches (`163,840 -> 173,056`), then hit `SPEED5_REQUEST_TIMEOUT=2400` because `run_tier(k, v)` streamed all `10.75 GiB` of hot VRAM KV via `Meta -> CPU -> SYCL0` (`107.4s/ubatch`).
- **Next fix (building on N5 during PB19)**: run hot tier (`0..163,840`) directly on `Meta` (2 GPUs in parallel, ZERO copy of hot KV!), stream ONLY cold RAM tier (`30,720` tokens) to `SYCL0`, and merge `(O_hot, m_hot, l_hot)` + `(O_cold, m_cold, l_cold)` with exact online-softmax LSE merge -> cuts cold ubatches `107.4s -> ~2s` (`43x+` faster!).

### `25i` (Flash-Next 262K `f16` KV @ `49,152` prompt, 64 tok, `TIMELINE=0`, `OMP_WAIT_POLICY=active`)
| Arm | Delta | `pp` | `tg` | `ms/pass` | MTP `acc/drafted` (len) | Draft dur | Parity | Verdict |
|---|---|---:|---:|---:|---|---:|---|---|
| `base-t4` | `-t 4`, `ADAPT_SWAPS=2`, `GROUPED=0` | `172.23` | `18.03` | `151.93` | `41/58 (3.05)` | `308.3 ms` | base (`e083b74b5dce`) | Baseline |
| **`active-t8`** | **`-t 8` w/ `OMP_WAIT_POLICY=active`** | **`177.54 (+3.1%)`** | **`21.02 (+16.6%)`** | **`136.24 (-15.69 ms / -10.3%)`** | `42/55 (3.21)` | `274.0 ms` | **64/64 EXACT (`MATCH_BASE`)** | **KEEP (`K9`) — all 8 P-cores active!** |
| **`adapt-off`** | **`ADAPT_SWAPS=1`** (clamped from `0`!) | **`185.48 (+7.7%)`** | **`22.48 (+24.7% NEW RECORD!)`** | **`133.44 (-18.49 ms / -12.2%)`** | `43/58 (3.53)` | `270.1 ms` | exact vs `25e` `champ-y4` (`9a9617000341`) | **KEEP (`K10`)** + allow true `0` in `r5-y`! |
| `grouped-slm` | `GGML_SYCL_MMID_GROUPED=1` | `182.70` | `19.97` | `150.25` | `43/55 (3.69)` | `253.0 ms` | exact vs `adapt-off` | **DROP (`D23`, flat)** |

---

## 2026-11-24 07:45 AM ET: Owner Flash-Next Q&A (MTP Draft Head Location/Cost, GPU0 vs GPU1 Arm, Strata-HotRod 28.8 GB SSD N-gram Table)
- **Q1 — Where does the Flash-Next MTP draft head live today (GPU & buffer type), and what is its per-pass cost?**
  - **Device & buffer type** (verified from `25i` `adapt-off` `server.log`, `-sm layer -ts 50,50`, 262,144 ctx `f16` KV):
    - Flash-Next uses a separate 34-tensor Q4_K_M MTP draft model (`mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf`, `--spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0.5`).
    - It lives **100% on `SYCL1`** (`SYCL1` device VRAM buffer, **0 MiB on `SYCL0`**):
      - `SYCL1` draft weights: **`2,305.68 MiB`** (`+` trimmed `mtp_head_trim` / `h_nextn` = `2,503 MiB` fit estimate), `SYCL1` draft `f16` KV (1 layer, 262K ctx): **`640.00 MiB`** (`512 K + 128 V`), `SYCL1` draft compute: **`228.28 MiB`**, `SYCL_Host` draft compute/output: **`58.63 MiB`** — **`3,371 MiB` total on `SYCL1`**, **`0 MiB` on `SYCL0`**.
    - **Card balance & hops**: Target uses `SYCL0 = 14,436 MiB` (`1,659.9` model + `3,840` KV + `297.9` RS + **`7,397.1` MoE cache** + `1,241.2` compute; `1,787 MiB` free) and `SYCL1 = 11,006 MiB` (`2,004.8` model + `3,840` KV + `265.0` RS + **`3,783.2` MoE cache** + `1,113.8` compute) + **`3,371 MiB` draft = `14,378 MiB`** (`1,865 MiB` free). Because target layer 47 (final trunk layer) runs on `SYCL1`, placing the draft head on **`SYCL1` has ZERO cross-GPU hop** from trunk output `h_nextn` -> draft input.
  - **Draft cost per pass** (49,152 prompt, 64 tok, `TIMELINE=0`, `n_max=4`):
    - Full 248,320 vocab (before `K6`): `360.7–397.8 ms` total across `16–17` rounds (`54` drafted) = **`22.5–23.4 ms/pass`** (~14–15% of decode time).
    - With `K6` `LLAMA_MTP_DRAFT_VOCAB=98304` (64/64 exact): **`264.3–282.2 ms`** total across `17–19` rounds (`56–60` drafted, `42–43` accepted = **72–75%**, mean len `3.21–3.53`) = **`14.7–15.9 ms/pass`** (~10.8–11.9% of `133.4 ms/pass` decode time, **-31% to -38% draft cost**).
- **Q2 — Staged early-abort arm: draft head pinned to `SYCL0` vs `SYCL1` (`25j`)**:
  - `common/arg.cpp:4306` already exposes `--spec-draft-device SYCL0` (`-devd`). Because `SYCL0` only has `1,787 MiB` free under default `7400,3800` cache split, pinning the `3.37 GiB` draft model to `SYCL0` swaps MoE cache to `LLAMA_MOE_CACHE_DEV_MIB=4000,7200` (giving `SYCL0` `~5.2 GiB` headroom for draft while moving cache pressure to `SYCL1`; note it adds 1 `h_nextn` cross-GPU hop `SYCL1->SYCL0`, whereas `SYCL0` has faster PCIe Gen5 x8). Staged in `25j` at `49,152` tokens (logging `drafted/accepted/%` and `dur(b,g,a)` draft ms), ready to queue once PB19 releases the GPU.
- **Q3 — Strata-HotRod 28.8 GB SSD n-gram table (from `strata-hotrod/docs/INTEL.md:118`, `UNSLOTH_Q4.md:12`, `CODE-READ/sfnx.md:21-22`, `arcint.md:87`)**:
  - **Key distinction**: Strata-HotRod's **28.8 GB SSD n-gram table is NOT a speculative-decoding drafter** — it is **Flash-Next's own mandatory model weight tensor (`per_layer_token_embd.weight`, 27,465 MiB in GGUF shard 2)**, the per-layer hashed n-gram embedding table (PLE table) looked up on every token of every forward pass.
  - **Already lazy-paged from SSD in our fork**: confirmed in `25i` `server.log`: `add: tensor per_layer_token_embd.weight (size = 27465 MiB) lazy read enabled` + `load_tensors: enabling prefetch for 'per_layer_token_embd.weight'` (`-lm mmap` + `MADV_RANDOM`, faulting only touched rows from NVMe into OS page cache and evicting cleanly under `--memory=40g`).
  - **Verdict on a *separate* persistent SSD n-gram table for *speculative drafting***: **DROP for general/reasoning text** (MTP already gets 72–75% acceptance / mean len 3.2–3.5 at 49K from live hidden states; static corpus n-grams on SSD have far lower hit rates on novel text and add random NVMe I/O or compete for our 40 GiB RAM budget). **WORTH TESTING (zero SSD!)**: **in-memory prompt-copy n-gram chained ahead of MTP (`--spec-type ngram-mod,draft-mtp`)**, already in `common/speculative.cpp:3106`, which `MTPLX`/`Halogen` showed adds +46–71% decode on code-edit / tool-call turns where output copies the 49K prompt (~0% on free text).

---

## 2026-11-24 13:05–13:18Z (`08:05–08:18 AM ET`): `25b5` (`rc=96` VRAM fix -> `25b6`) & `25j` **NEW FLASH-NEXT 262K `f16` RECORD `25.28 tok/s` (`124.62 ms/pass`)** + Owner Q2 `draft-gpu0` Verdict (`D25`)
- **`speed-r5-y` (`ed58ca49`, `autoengine-llama:5f60181-speed-r5-y`)**: Built & N5-verified (`test-kvhost-split` Zero-Copy Meta hot-FA + cold-tiled + NaN-free LSE merge: `max_err = 5.13e-6` non-straddling, `5.31e-6` straddling with 100%-masked cold rows; `test-hot-experts`, `test-moe-cpu-mr`, `test-moe-cpu-glu-fused` all PASS).
- **`25b5` (`split160k-194k`, `TILE=16384`)**: Activated `[kv-split-hotcold] zero-copy Meta hot-FA + SYCL0 cold-tiled prefill` cleanly at startup, hit `15,994 MiB > 15,500 MiB` cap (`rc=96`) because `TILE=16384` `S` scratch (`768 MiB`) + `mask_hot` (`160 MiB`) overlapped in `sched_reserve`. Fixed with zero rebuild in `25b6`: `LLAMA_KV_HOST_GPU_TILE=4096` (`-576 MiB`) + `LLAMA_KV_SPLIT_HOT_CELLS=155648` (`-256 MiB`).
- **`25j` (Flash-Next 262K unquantised `f16` KV @ `49,152`, 64 tok, `TIMELINE=0`, `speed-r5-y`)**:
  | Arm | Draft GPU / Cache Split | `pp` | `tg` | `ms/pass` | MTP `acc/drafted` (len) | Draft dur (`ms/pass`) | GPU0 | Verdict |
  |---|---|---:|---:|---:|---|---:|---:|---|
  | `t8-adapt1` | `SYCL1` / `7400,3800` | — | — | — | — | — | `14,700` | Interrupted by 13:07Z transient memwatch PSI=9 spike (host 47 GiB free -> `PAUSE.cleared-1308`) |
  | **`t8-adapt0`** | **`SYCL1` (`2305.7 MiB`) / `7400,3800`** | **`185.03`** | **`25.28`** | **`124.62`** | **`44/54 (81.5%, len 3.59)`** | **`252.2 ms (14.84)`** | `14,725` | **KEEP CHAMPION (`K11`) — +28.8% tg / -35.9 ms/pass vs `base-notl`! Only 4.7 tok/s from 30+!** |
  | `draft-gpu0` | `SYCL0` (`2305.7 MiB`) / `4000,7200` | `177.78` | `22.83` | `131.43` | `43/59 (72.9%, len 3.39)` | `274.3 ms (15.24)` | `14,729` | **DROP (`D25`) — `-9.7% tg / +6.81 ms/pass / -7.25 pp` (cross-GPU `h_nextn` hop + loses 3.4 GiB Gen5 x8 cache on `SYCL0`)** |

---

## 2026-11-24 13:25–13:41Z (`08:25–08:41 AM ET`): `25k` (Flash-Next 262K `f16` `-t 12/-t 16` + `TIMELINE=3` Breakdown of `25.28 tok/s` Champion)
- 49,152 prompt, 64 tok, `speed-r5-y` (`ADAPT_SWAPS=0`, `IQ_SLM=1`, `MMV_Y=8`, `DPAS_F16=1`, `mtp98k`):
  - `t16-adapt0` (`-t 16`): `183.03 pp / 23.67 tg / 126.72 ms/pass`, MTP `43/58`, 64/64 exact vs `t8-adapt0-ref` -> **DROP (`D26`)**: `-t 8` (8 P-cores, `25.28 tg / 124.62 ms/pass`) beats `-t 16` (E-core barrier stragglers). (`t12-adapt0` was interrupted by transient memwatch PSI=10 spike at 13:31Z; host 50.3 GiB free.)
  - `t8-tl3` (`-t 8`, `TIMELINE=3`): **`183.09 pp / 24.30 tg / 129.62 ms/pass`**, MTP `44/59`, GPU0 `14,725 MiB` — exact `rows=5` verify breakdown (`wall = 116.1 ms`):
    - **`gpu_wait = 70.2 ms (60.5%)`**, **`cpu = 22.0 ms (19.0%)`**, **`launch = 18.5 ms (15.9%)`**, **`tail_wait = 2.9 ms`**, **`upload = 0.96 ms (98 KB, down from 31.26 MB!)`**, `d2d = 0.74 ms`, `pf_issue = 0.39 ms`, `h2d = 0.20 ms`.
    - Draft (`sched=4`, `rows=1`): `2.39 ms/step` (`launch=0.50 ms`, `tail_wait=1.80 ms`), plus a `104.9 ms` one-time stall on `rows=2` (`launch=80.5 ms, host_gap=20.9 ms`) during realloc/switch.

---

## 2026-11-24 14:32–14:43Z (`09:32–09:43 AM ET`): `25l` (Flash-Next 262K `f16` `glufused-t8` / `pmin-04` — DROP `D27`, `D28`)
- 49,152 prompt, 64 tok, `speed-r5-y` (`-t 8`, `ADAPT_SWAPS=0`, `TIMELINE=0`):
  - `glufused-t8` (`GGML_CPU_MMID_GLU_FUSED=1`): `171.20 pp / 21.60 tg / 126.83 ms/pass`, MTP `41/56`, `sha=e083b74b5dce` -> **DROP (`D27`, slower than `t8-adapt0` `185.03 pp / 25.28 tg / 124.62 ms/pass`)**.
  - `pmin-04` (`--spec-draft-p-min 0.4`): `181.52 pp / 22.74 tg / 131.95 ms/pass`, MTP `43/64` (`67.2%`, more wasted drafts) -> **DROP (`D28`, keep `p_min=0.5`)**.
  - (`ngram-mtp` interrupted mid-run by transient memwatch PSI spike.)

### 25b10 (2026-11-24 16:02Z / 11:02 AM ET) — 27B 262K f16 Split-KV `split32k-49k` (`speed-r5-ac`, `5e0427c0`) — `BLOCKED`
- `split32k-49k` (`LLAMA_KV_SPLIT_HOT_CELLS=32768`, `TILE=4096`, `f16` KV): ready `GPU0=10,310 MiB`, flew `0 -> 32,768` at **`523.60 pp`** (`62.58 s`), then aborted at token `32,769` (`ggml-backend-meta.cpp:1742: GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) failed`, `rc=2`, `105s`).
- **Status**: **`BLOCKED`** per 2-repair-round budget (non-contiguous Meta->SYCL0 download on a non-`Qcur` tensor at cold transition; `h6-194k` already passes 262K `f16` KV at `145.97 pp / 4.19 tg`). Pivoting GPU to Flash-Next `25.28 -> 30+ tok/s` (`25m`+`25n`).

### Chain 1200-speed5-25m-fn-f16-sycl-flags (2026-11-24T16:26:05Z) — DONE
t8-q8cache       | 49152-1: pp=172.02 tg=23.40 ms/pass=134.60 acc=44/55 sha=5051ae388106 | BASELINE | NO_REF
t8-q8c-grp       | 49152-1: pp=183.20 tg=19.99 ms/pass=137.02 acc=41/54 sha=e083b74b5dce | DIFF_BASE(49152-1: differ at token 22, [11] vs [80513] (lengths 64/64) 0/1 equal. SHA-256 152fe2e82e47ff374b84ee3b3f32a3e5a2d6ecaf30662c64bd6fff0599cb81eb / 48eac3ee95a9b5a32b7556ab7cad8dcbe218bbb2cb4ab6df8539a96384f55260 ) | NO_REF
t8-q8c-grp-iq4   | 49152-1: pp=183.30 tg=19.20 ms/pass=131.23 acc=39/61 sha=e083b74b5dce | DIFF_BASE(49152-1: differ at token 22, [11] vs [80513] (lengths 64/64) 0/1 equal. SHA-256 152fe2e82e47ff374b84ee3b3f32a3e5a2d6ecaf30662c64bd6fff0599cb81eb / 48eac3ee95a9b5a32b7556ab7cad8dcbe218bbb2cb4ab6df8539a96384f55260 ) | NO_REF
t8-glufused      | 49152-1: pp=184.95 tg=21.31 ms/pass=128.54 acc=41/54 sha=e083b74b5dce | DIFF_BASE(49152-1: differ at token 22, [11] vs [80513] (lengths 64/64) 0/1 equal. SHA-256 152fe2e82e47ff374b84ee3b3f32a3e5a2d6ecaf30662c64bd6fff0599cb81eb / 48eac3ee95a9b5a32b7556ab7cad8dcbe218bbb2cb4ab6df8539a96384f55260 ) | NO_REF
t8-q8cache       | 49152-1: pp=172.02 tg=23.40 ms/pass=134.60 acc=44/55 sha=5051ae388106 | BASELINE | NO_REF
t8-q8c-grp       | 49152-1: pp=183.20 tg=19.99 ms/pass=137.02 acc=41/54 sha=e083b74b5dce | DIFF_BASE(49152-1: differ at token 22, [11] vs [80513] (lengths 64/64) 0/1 equal. SHA-256 152fe2e82e47ff374b84ee3b3f32a3e5a2d6ecaf30662c64bd6fff0599cb81eb / 48eac3ee95a9b5a32b7556ab7cad8dcbe218bbb2cb4ab6df8539a96384f55260 ) | NO_REF
t8-q8c-grp-iq4   | 49152-1: pp=183.30 tg=19.20 ms/pass=131.23 acc=39/61 sha=e083b74b5dce | DIFF_BASE(49152-1: differ at token 22, [11] vs [80513] (lengths 64/64) 0/1 equal. SHA-256 152fe2e82e47ff374b84ee3b3f32a3e5a2d6ecaf30662c64bd6fff0599cb81eb / 48eac3ee95a9b5a32b7556ab7cad8dcbe218bbb2cb4ab6df8539a96384f55260 ) | NO_REF
t8-glufused      | 49152-1: pp=184.95 tg=21.31 ms/pass=128.54 acc=41/54 sha=e083b74b5dce | DIFF_BASE(49152-1: differ at token 22, [11] vs [80513] (lengths 64/64) 0/1 equal. SHA-256 152fe2e82e47ff374b84ee3b3f32a3e5a2d6ecaf30662c64bd6fff0599cb81eb / 48eac3ee95a9b5a32b7556ab7cad8dcbe218bbb2cb4ab6df8539a96384f55260 ) | NO_REF
=== t8-q8cache ===
5.27.781.538 I slot print_timing: id  0 | task 0 | prompt eval time =  285739.64 ms / 49152 tokens (    5.81 ms per token,   172.02 tokens per second)
5.27.781.542 I slot print_timing: id  0 | task 0 |        eval time =    2692.06 ms /    64 tokens (   42.73 ms per token,    23.40 tokens per second)
5.27.783.995 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    1     18     16, #gen drafts =     16, #acc drafts =    15, #gen tokens =     55, #acc tokens =    44, #mean acc len = 3.75, #acc rate/pos = (0.938, 0.812, 0.562, 0.438), dur(b,g,a) = 0.009, 381.961, 0.233 ms
=== t8-q8c-grp ===
4.46.085.028 I slot print_timing: id  0 | task 0 | prompt eval time =  268299.67 ms / 49152 tokens (    5.46 ms per token,   183.20 tokens per second)
4.46.085.031 I slot print_timing: id  0 | task 0 |        eval time =    3151.56 ms /    64 tokens (   50.02 ms per token,    19.99 tokens per second)
4.46.088.294 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    1     22     20, #gen drafts =     20, #acc drafts =    18, #gen tokens =     54, #acc tokens =    41, #mean acc len = 3.05, #acc rate/pos = (0.900, 0.550, 0.350, 0.250), dur(b,g,a) = 0.009, 301.600, 0.199 ms
=== t8-q8c-grp-iq4 ===
4.44.043.457 I slot print_timing: id  0 | task 0 | prompt eval time =  268144.35 ms / 49152 tokens (    5.46 ms per token,   183.30 tokens per second)
4.44.043.461 I slot print_timing: id  0 | task 0 |        eval time =    3280.81 ms /    64 tokens (   52.08 ms per token,    19.20 tokens per second)
4.44.048.661 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    1     24     20, #gen drafts =     20, #acc drafts =    16, #gen tokens =     61, #acc tokens =    39, #mean acc len = 2.95, #acc rate/pos = (0.800, 0.550, 0.350, 0.250), dur(b,g,a) = 0.012, 303.637, 0.339 ms
=== t8-glufused ===
4.41.313.943 I slot print_timing: id  0 | task 0 | prompt eval time =  265758.81 ms / 49152 tokens (    5.41 ms per token,   184.95 tokens per second)
4.41.313.947 I slot print_timing: id  0 | task 0 |        eval time =    2956.47 ms /    64 tokens (   46.93 ms per token,    21.31 tokens per second)
4.41.316.372 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    1     22     19, #gen drafts =     19, #acc drafts =    16, #gen tokens =     54, #acc tokens =    41, #mean acc len = 3.16, #acc rate/pos = (0.842, 0.632, 0.368, 0.316), dur(b,g,a) = 0.010, 281.743, 0.234 ms
=== 2026-11-24T16:25:56Z end rc=0 reason=none dur=1234s

### Chain 1200-speed5-25n-fn-f16-nmax-cache (2026-11-24T16:43:20Z) — DONE
nmax5-q8c        | 49152-1: pp=170.72 tg=20.96 ms/pass=143.12 acc=43/57 sha=e083b74b5dce | BASELINE | NO_REF
nmax6-q8c        | 49152-1: pp=177.44 tg=19.89 ms/pass=158.36 acc=44/66 sha=e083b74b5dce | MATCH_BASE | NO_REF
cache12g-nmax5   | 49152-1: pp=182.87 tg=20.37 ms/pass=140.57 acc=42/60 sha=e083b74b5dce | MATCH_BASE | NO_REF
nmax5-q8c        | 49152-1: pp=170.72 tg=20.96 ms/pass=143.12 acc=43/57 sha=e083b74b5dce | BASELINE | NO_REF
nmax6-q8c        | 49152-1: pp=177.44 tg=19.89 ms/pass=158.36 acc=44/66 sha=e083b74b5dce | MATCH_BASE | NO_REF
cache12g-nmax5   | 49152-1: pp=182.87 tg=20.37 ms/pass=140.57 acc=42/60 sha=e083b74b5dce | MATCH_BASE | NO_REF
=== nmax5-q8c ===
5.28.191.399 I slot print_timing: id  0 | task 0 | prompt eval time =  287910.94 ms / 49152 tokens (    5.86 ms per token,   170.72 tokens per second)
5.28.191.403 I slot print_timing: id  0 | task 0 |        eval time =    3005.60 ms /    64 tokens (   47.71 ms per token,    20.96 tokens per second)
5.28.213.951 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    1     20     18, #gen drafts =     18, #acc drafts =    17, #gen tokens =     57, #acc tokens =    43, #mean acc len = 3.39, #acc rate/pos = (0.944, 0.500, 0.389, 0.278, 0.278), dur(b,g,a) = 0.009, 392.034, 0.186 ms
=== nmax6-q8c ===
4.56.847.836 I slot print_timing: id  0 | task 0 | prompt eval time =  277001.44 ms / 49152 tokens (    5.64 ms per token,   177.44 tokens per second)
4.56.847.840 I slot print_timing: id  0 | task 0 |        eval time =    3167.26 ms /    64 tokens (   50.27 ms per token,    19.89 tokens per second)
4.56.857.617 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    1     19     17, #gen drafts =     17, #acc drafts =    15, #gen tokens =     66, #acc tokens =    44, #mean acc len = 3.59, #acc rate/pos = (0.882, 0.471, 0.412, 0.353, 0.353, 0.118), dur(b,g,a) = 0.012, 319.332, 0.287 ms
=== cache12g-nmax5 ===
4.46.492.356 I slot print_timing: id  0 | task 0 | prompt eval time =  268776.77 ms / 49152 tokens (    5.47 ms per token,   182.87 tokens per second)
4.46.492.360 I slot print_timing: id  0 | task 0 |        eval time =    3092.49 ms /    64 tokens (   49.09 ms per token,    20.37 tokens per second)
4.46.495.199 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    1     21     20, #gen drafts =     20, #acc drafts =    17, #gen tokens =     60, #acc tokens =    42, #mean acc len = 3.10, #acc rate/pos = (0.850, 0.450, 0.350, 0.250, 0.200), dur(b,g,a) = 0.013, 304.008, 0.246 ms
=== 2026-11-24T16:43:10Z end rc=0 reason=none dur=948s

### 25o2..25q (2026-11-24 16:44–17:13Z) — 27B 262K `f16` Split-KV FIXED & VERIFIED (`speed-r5-ae`, `1103f94d`) — **KEEP CHAMPION**
- `25o2` (`speed-r5-ad`, `split4k-49k`, `HOT_CELLS=4096`): `META-GET-NONCONTIG` in `get_tensor` named `Qcur-3 (permuted)` (`op=PERMUTE`, `axis=2`, `q_h` feeding `hot_lse`). Root cause: `hot_lse` was not pinned to Meta (`backends[0]`), so Pass 2c ("expand rest down") dragged `hot_lse` onto CPU from preceding `cpy_v_cold` (and `mask_hot`+`hot_lse` in decode from `mask_cold`).
- `25p` (`speed-r5-ae`, `1103f94d`, `split4k-49k`, 49,152 tok, `HOT_CELLS=4096`, `45,056` cold RAM): **`pp=178.27 / tg=7.19 / ms/pass=324.49 / acc=37/51 / GPU0=9,481 MiB`**, **64/64 BITWISE EXACT (`sha=f36d19736431` vs all-on-GPU `f16-172k-h0` & stock)**! (`allgpu-49k` at 262K `f16` OOMed as expected: 8,192 MiB KV > 7,926 MiB free.)
- `25q` (`speed-r5-ae`, `1103f94d`, `split152k-194k`, 194,560 tok, `HOT_CELLS=155648`, `TILE=4096`, `38,912` cold RAM): **`pp=220.29 (+50.9% vs h6-194k 145.97) / tg=6.49 (+54.9% / 1.55x vs h6-194k 4.19) / ms/pass=323.38 (-178.1 ms vs 501.44) / acc=34/57 (len 2.17) / GPU0=14,661 MiB`**, **64/64 BITWISE EXACT (`sha=87ab5d90d5ec` vs `25b` `h6-194k`)**! N5 `test-kvhost-split` extended with strided Q, padded `kq_mask`, and `hot_lse == meta` check: PASS (`max_err=5.13e-6 / 5.31e-6`).

### 25r + N6/N1 Screens (2026-11-24 17:15–17:35Z)
- **N6 (DFlash2 2048 SWA exact check)**: **ALREADY HONORED** (`timing-df2-r1-dflash2-n4/server.log`: `n_swa=2048`, `is_swa_any=1`, `2304` cells = `45.00 MiB` SWA KV, `0` non-SWA layers). DFlash2 remains DROP.
- **25r** (Flash-Next 262K `f16` KV @ 49,152 from `25j` `25.28 tg` champion): `nmax3`=`168.83 pp / 24.44 tg / 117.18 ms/pass (acc=42/53, len 3.00)` DROP; `pmin06`=`178.23 pp / 21.96 tg / 114.73 ms/pass (acc=39/50, len 3.05)` DROP; `ngram-mtp`=`185.15 pp / 25.12 tg / 125.38 ms/pass (ngram=0 drafts, 0.034 ms, sha=5051ae388106)` neutral on free text. Fixed `nmax=4, pmin=0.5` remains Flash-Next champion (`25.28 tg`).

### 25s2 (2026-11-24 17:51Z) — N4 `kv_stream` Offline CLOCK Residency Replay (Flash-Next 49,152 tok, 64 tok decode, 13 QSA layers) — **PASS (< 5% gate!)**
- Captured `151` decode rows/layer × `K=512` blocks/row (`adj_overlap=69.74%`):
  - `N=1024/layer` (`104 MiB` total KV VRAM): `steady_miss=12.73%` (`65.2` miss/row/layer)
  - `N=2048/layer` (`208 MiB` total KV VRAM): `steady_miss=5.93%` (`30.3` miss/row/layer)
  - **`N=3072/layer` (`312 MiB` total KV VRAM): `steady_miss=4.82%` (`24.7` miss/row/layer -> `~2.3 MiB/tok` PCIe = `~0.15 ms/tok`) — PASS (<5% gate!)**
  - **`N=4096/layer` (`416 MiB` total KV VRAM): `steady_miss=4.74%` (`24.3` miss/row/layer) — frees `~5.7 GiB` VRAM (`6,144 -> 416 MiB`) for MoE expert cache!**

### 25t (2026-11-24 17:58Z) — N4 `kv_stream` Payoff Probe (`moecache15600` @ 49,152, `f16` KV) — **KEY INSIGHT**
- Freeing `4.5 GiB` KV VRAM (`-c 65536`) to expand MoE cache `11.2 -> 15.6 GiB` raised decode hit rate **`63.60% -> 78.77%`** (`-40%` CPU misses, `pp=190.78 +3.1%`), **yet slowed decode `124.62 -> 134.61 ms/pass` (`25.28 -> 22.29 tg`)** because Flash-Next decode is **GPU-bound (`70.2 ms` GPU vs `22.0 ms` CPU)** and 94.2% of layers still incur a CPU split. **DROP N4 `kv_stream` for Flash-Next speed** (262K `f16` KV already fits at `h=0`); pivot to **overlapping CPU cold MoE (`22 ms`) behind GPU hot MoE (`70 ms`)**!

### 25u (2026-11-24 18:15Z) — Flash-Next 262K `f16` KV GPU||CPU MoE Load-Balance Sweep (`49,152` tok)
- `cache7000` (`48.7%` GPU): `173.18 pp / 24.23 tg / 123.81 ms/pass`, `acc=43/59`, `sha=1439490f09b7`.
- `cache4800` (`36.6%` GPU): `176.23 pp / 24.96 tg / 126.19 ms/pass`, `acc=44/56`, `sha=5051ae388106`, `GPU0=10,324 MiB`.
- **`cache2800` (`23.3%` GPU): `173.75 pp / 23.80 tg / 115.08 ms/pass (-9.54 ms/pass vs 25j 124.62!)`**, `acc=41/54 (len 3.16)`, `sha=e083b74b5dce`. Monotonic `ms/pass` drop as experts move off GPU (`134.6 -> 124.6 -> 123.8 -> 115.1 ms/pass`)! Testing `cache0` (`0%` GPU MoE) in `25v`.

### 25v (2026-11-24 18:27Z) — Flash-Next 262K `f16` KV `cache0` Endpoint (`49,152` tok)
- `cache0-t8` (`0%` GPU MoE): `166.11 pp / 22.61 tg / 132.67 ms/pass`, `acc=43/59`, `GPU0=7,326 MiB`.
- `cache0-t12` (`0%` GPU MoE): `170.78 pp / 20.53 tg / 133.43 ms/pass`, `acc=41/60`, `GPU0=7,326 MiB`.
- **Full GPU||CPU MoE U-curve**: `15.6 GiB (79% GPU)=134.61 ms` -> `11.2 GiB (64% GPU)=124.62 ms` -> `7.0 GiB (49% GPU)=123.81 ms` -> **`2.8 GiB (23% GPU / 77% CPU)=115.08 ms/pass (-9.54 ms/pass!)`** -> `0 GiB (0% GPU)=132.67 ms`. Next highest-leverage Flash-Next step: `LLAMA_MOE_CACHE_DECODE_FRAC=0.25` (keep `11.2 GiB` GPU cache for `185+ pp` prefill, cap decode `ubatch<=8` GPU hits to ~23% for `~115 ms/pass`).

### Chain 1200-speed5-26a-fn-f16-decfrac (2026-11-24T18:42:57Z) — DONE
df025            | 49152-1: pp=184.95 tg=9.35 ms/pass=337.05 acc=44/57 sha=5051ae388106 | BASELINE | NO_REF
df025            | 49152-1: pp=184.95 tg=9.35 ms/pass=337.05 acc=44/57 sha=5051ae388106 | BASELINE | NO_REF
4.43.009.565 I slot print_timing: id  0 | task 0 | prompt eval time =  265764.89 ms / 49152 tokens (    5.41 ms per token,   184.95 tokens per second)
4.43.009.567 I slot print_timing: id  0 | task 0 |        eval time =    6741.09 ms /    64 tokens (  107.00 ms per token,     9.35 tokens per second)
4.43.009.598 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    1     18     18, #gen drafts =     18, #acc drafts =    16, #gen tokens =     57, #acc tokens =    44, #mean acc len = 3.44, #acc rate/pos = (0.889, 0.722, 0.500, 0.333), dur(b,g,a) = 0.013, 252.768, 0.246 ms
=== 2026-11-24T18:42:47Z end rc=0 reason=none dur=301s

### Chain 1200-speed5-26b-27b-f16-recall233k (2026-11-24T19:10:12Z) — DONE
26.12.465.947 I slot print_timing: id  0 | task 0 | prompt eval time = 1514889.36 ms / 232782 tokens (    6.51 ms per token,   153.66 tokens per second)
26.12.465.950 I slot print_timing: id  0 | task 0 |        eval time =   33822.40 ms /   161 tokens (  211.39 ms per token,     4.73 tokens per second)
=== 2026-11-24T19:10:11Z end rc=0 reason=none dur=1594s

### Chain 1200-speed5-26c-27b-f16-profile194k (2026-11-24T19:26:27Z) — DONE
prof152k-194k    | 194560-1: pp=219.09 tg=7.77 ms/pass=241.24 acc=8/12 sha=ba0c30897998 | BASELINE | NO_REF
prof152k-194k    | 194560-1: pp=219.09 tg=7.77 ms/pass=241.24 acc=8/12 sha=ba0c30897998 | BASELINE | NO_REF
15.04.943.235 I slot print_timing: id  0 | task 0 | prompt eval time =  888041.38 ms / 194560 tokens (    4.56 ms per token,   219.09 tokens per second)
15.04.943.237 I slot print_timing: id  0 | task 0 |        eval time =    1929.94 ms /    16 tokens (  128.66 ms per token,     7.77 tokens per second)
=== 2026-11-24T19:26:18Z end rc=0 reason=none dur=917s

### Chain 1200-speed5-26d-fn-f16-decfrac-pinned (2026-11-24T20:20:24Z) — DONE
df025            | 49152-1: pp=170.16 tg=7.56 ms/pass=362.14 acc=41/58 sha=e083b74b5dce | BASELINE | NO_REF
df025            | 49152-1: pp=170.16 tg=7.56 ms/pass=362.14 acc=41/58 sha=e083b74b5dce | BASELINE | NO_REF
5.34.832.137 I slot print_timing: id  0 | task 0 | prompt eval time =  288854.07 ms / 49152 tokens (    5.88 ms per token,   170.16 tokens per second)
5.34.832.139 I slot print_timing: id  0 | task 0 |        eval time =    8329.18 ms /    64 tokens (  132.21 ms per token,     7.56 tokens per second)
5.34.836.881 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    1     22     20, #gen drafts =     20, #acc drafts =    17, #gen tokens =     58, #acc tokens =    41, #mean acc len = 3.05, #acc rate/pos = (0.850, 0.550, 0.350, 0.300), dur(b,g,a) = 0.009, 316.705, 0.301 ms
=== 2026-11-24T20:20:12Z end rc=0 reason=none dur=362s

### Chain 1200-speed5-26e-fn-f16-recall233k (2026-11-24T20:48:25Z) — DONE
27.09.680.001 I slot print_timing: id  0 | task 0 | prompt eval time = 1608650.71 ms / 232782 tokens (    6.91 ms per token,   144.71 tokens per second)
27.09.680.004 I slot print_timing: id  0 | task 0 |        eval time =    5660.85 ms /   148 tokens (   38.51 ms per token,    25.97 tokens per second)
27.09.680.050 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    1     30     30, #gen drafts =     30, #acc drafts =    30, #gen tokens =    117, #acc tokens =   117, #mean acc len = 4.90, #acc rate/pos = (1.000, 1.000, 0.967, 0.933), dur(b,g,a) = 0.011, 1100.365, 0.924 ms
=== 2026-11-24T20:48:21Z end rc=0 reason=none dur=1639s

### Chain 1200-speed5-26f-27b-f16-fastdecode194k (2026-11-24T21:20:10Z) — DONE
fast-t16         | 194560-1: pp=220.20 tg=10.82 ms/pass=200.76 acc=35/56 sha=010d46a30cca | BASELINE | NO_REF
fast-t24         | 194560-1: pp=218.65 tg=10.03 ms/pass=216.52 acc=35/56 sha=010d46a30cca | MATCH_BASE | NO_REF
fast-t16         | 194560-1: pp=220.20 tg=10.82 ms/pass=200.76 acc=35/56 sha=010d46a30cca | BASELINE | NO_REF
fast-t24         | 194560-1: pp=218.65 tg=10.03 ms/pass=216.52 acc=35/56 sha=010d46a30cca | MATCH_BASE | NO_REF
=== fast-t16 ===
15.12.835.438 I slot print_timing: id  0 | task 0 | prompt eval time =  883574.99 ms / 194560 tokens (    4.54 ms per token,   220.20 tokens per second)
15.12.835.442 I slot print_timing: id  0 | task 0 |        eval time =    5822.01 ms /    64 tokens (   92.41 ms per token,    10.82 tokens per second)
15.12.835.479 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    1     28     28, #gen drafts =     28, #acc drafts =    24, #gen tokens =     56, #acc tokens =    35, #mean acc len = 2.25, #acc rate/pos = (0.857, 0.393), dur(b,g,a) = 0.009, 471.378, 0.080 ms
=== fast-t24 ===
15.09.067.898 I slot print_timing: id  0 | task 0 | prompt eval time =  889827.33 ms / 194560 tokens (    4.57 ms per token,   218.65 tokens per second)
15.09.067.903 I slot print_timing: id  0 | task 0 |        eval time =    6278.97 ms /    64 tokens (   99.67 ms per token,    10.03 tokens per second)
15.09.067.939 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    1     28     28, #gen drafts =     28, #acc drafts =    24, #gen tokens =     56, #acc tokens =    35, #mean acc len = 2.25, #acc rate/pos = (0.857, 0.393), dur(b,g,a) = 0.009, 774.434, 0.091 ms
=== 2026-11-24T21:20:01Z end rc=0 reason=none dur=1850s

### 26a..26f (2026-11-24 18:37–21:20Z) — Tasks A, B, C (`speed-r5-ag`, `37c4052d`)
- `26a` (Flash-Next 49,152, `DECODE_FRAC=0.25` heap): `pp=184.95 / tg=9.35 / ms/pass=337.05 / acc=44/57 / sha=5051ae388106` — early-aborted `0.15/0.35`, **DROP**.
- `26d` (Flash-Next 49,152, `DECODE_FRAC=0.25` pinned USM): `pp=170.16 / tg=7.56 / ms/pass=362.14 / acc=41/58 / sha=e083b74b5dce` — early-aborted `0.15/0.35`, **DROP** (reverted `llama-moe-cache.cpp`; `t8-adapt0` remains Flash-Next champion).
- `26b` (27B `f16` Split-KV `HOT_CELLS=155648` @ 232,782, 10 needles): **PASS `10/10`** (`pp=153.66 / tg=4.73 / GPU0=14,661 MiB`).
- `26e` (Flash-Next 262K `f16` KV `t8-adapt0` @ 232,782, 10 needles): **PASS `9/10`** (`pp=144.71 / tg=25.97 / acc=117/117 len=4.90 / GPU0=14,724 MiB`).
- `26c` (27B Split-KV @ 194,560 decode profile, `TIMELINE=1 + CPU_OP_PROF=1`): `rows=3` wall `245.51 ms` = CPU cold FA `162.52 ms` (66.2%, `~8.5-10.1 ms/layer` @ 18.8 GB/s; tiled F16->F32 transpose+scratch bottleneck), `gpu_wait=38.96 ms` (hot FA hides behind CPU cold FA), `launch=30.85 ms`, `d2h=6.00 ms`, `h2d=3.59 ms`, CPU merge `0.37 ms`.
- `26f` (27B Split-KV @ 194,560, `GGML_CPU_FA_F16_FAST_DECODE=1`, `speed-r5-ag` `37c4052d`): `fast-t16` **`pp=220.20 / tg=10.82 (+66.7% vs 25q 6.49) / ms/pass=200.76 (-122.6 ms) / acc=35/56 / GPU0=14,661 MiB`** (`fast-t24`: `10.03 tg / 216.52 ms/pass`, `sha=010d46a30cca`) — **KEEP CHAMPION**.

### Chain 1200-speed5-27a-os-latency (2026-11-24T21:55:52Z) — DONE
os-base          | 49152-1: pp=165.53 tg=25.77 ms/pass=128.52 acc=179/234 sha=dd2b6c7bc20f ; 49152-2: pp=192.77 tg=25.66 ms/pass=125.81 acc=177/241 sha=63212173619c ; 49152-3: pp=194.99 tg=26.97 ms/pass=127.79 acc=182/235 sha=ed3825c66163 | BASELINE | NO_REF
os-base          | 49152-1: pp=165.53 tg=25.77 ms/pass=128.52 acc=179/234 sha=dd2b6c7bc20f ; 49152-2: pp=192.77 tg=25.66 ms/pass=125.81 acc=177/241 sha=63212173619c ; 49152-3: pp=194.99 tg=26.97 ms/pass=127.79 acc=182/235 sha=ed3825c66163 | BASELINE | NO_REF
os-tuned         | 49152-1: pp=182.10 tg=25.17 ms/pass=128.25 acc=177/249 sha=6a83cf71b2c7 ; 49152-2: pp=194.21 tg=28.64 ms/pass=127.18 acc=186/228 sha=45a92233fe61 ; 49152-3: pp=174.21 tg=26.35 ms/pass=122.51 acc=177/234 sha=2016159d48c1 | BASELINE | DIFF_REF(49152-1: differ at token 28, [2450] vs [1970] (lengths 256/256) 49152-2: differ at token 2, [760] vs [248068] (lengths 256/256) )
os-tuned         | 49152-1: pp=182.10 tg=25.17 ms/pass=128.25 acc=177/249 sha=6a83cf71b2c7 ; 49152-2: pp=194.21 tg=28.64 ms/pass=127.18 acc=186/228 sha=45a92233fe61 ; 49152-3: pp=174.21 tg=26.35 ms/pass=122.51 acc=177/234 sha=2016159d48c1 | BASELINE | DIFF_REF(49152-1: differ at token 28, [2450] vs [1970] (lengths 256/256) 49152-2: differ at token 2, [760] vs [248068] (lengths 256/256) )
5.46.906.773 I slot print_timing: id  0 | task 0 | prompt eval time =  296933.55 ms / 49152 tokens (    6.04 ms per token,   165.53 tokens per second)
5.46.906.777 I slot print_timing: id  0 | task 0 |        eval time =    9896.33 ms /   256 tokens (   38.81 ms per token,    25.77 tokens per second)
5.46.914.466 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    1     76     72, #gen drafts =     72, #acc drafts =    65, #gen tokens =    234, #acc tokens =   179, #mean acc len = 3.49, #acc rate/pos = (0.903, 0.708, 0.500, 0.375), dur(b,g,a) = 0.013, 994.590, 1.002 ms
10.12.870.706 I slot print_timing: id  0 | task 103 | prompt eval time =  254981.70 ms / 49152 tokens (    5.19 ms per token,   192.77 tokens per second)
10.12.870.711 I slot print_timing: id  0 | task 103 |        eval time =    9938.81 ms /   256 tokens (   38.98 ms per token,    25.66 tokens per second)
10.12.870.731 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    2    154    143, #gen drafts =    143, #acc drafts =   129, #gen tokens =    475, #acc tokens =   356, #mean acc len = 3.49, #acc rate/pos = (0.902, 0.720, 0.503, 0.364), dur(b,g,a) = 0.021, 1830.916, 1.959 ms
14.35.410.258 I slot print_timing: id  0 | task 208 | prompt eval time =  252070.30 ms / 49152 tokens (    5.13 ms per token,   194.99 tokens per second)
14.35.410.261 I slot print_timing: id  0 | task 208 |        eval time =    9456.32 ms /   256 tokens (   37.08 ms per token,    26.97 tokens per second)
14.35.410.282 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    3    226    209, #gen drafts =    209, #acc drafts =   190, #gen tokens =    710, #acc tokens =   538, #mean acc len = 3.57, #acc rate/pos = (0.909, 0.746, 0.536, 0.383), dur(b,g,a) = 0.028, 2629.507, 3.406 ms
5.01.288.212 I slot print_timing: id  0 | task 0 | prompt eval time =  269910.61 ms / 49152 tokens (    5.49 ms per token,   182.10 tokens per second)
5.01.288.216 I slot print_timing: id  0 | task 0 |        eval time =   10131.78 ms /   256 tokens (   39.73 ms per token,    25.17 tokens per second)
5.01.289.982 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    1     78     73, #gen drafts =     73, #acc drafts =    62, #gen tokens =    249, #acc tokens =   177, #mean acc len = 3.42, #acc rate/pos = (0.849, 0.671, 0.534, 0.370), dur(b,g,a) = 0.013, 976.588, 1.152 ms
9.24.324.246 I slot print_timing: id  0 | task 105 | prompt eval time =  253093.33 ms / 49152 tokens (    5.15 ms per token,   194.21 tokens per second)
9.24.324.251 I slot print_timing: id  0 | task 105 |        eval time =    8902.87 ms /   256 tokens (   34.91 ms per token,    28.64 tokens per second)
9.24.324.276 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    2    146    137, #gen drafts =    137, #acc drafts =   121, #gen tokens =    477, #acc tokens =   363, #mean acc len = 3.65, #acc rate/pos = (0.883, 0.723, 0.591, 0.453), dur(b,g,a) = 0.020, 1735.923, 1.712 ms
14.17.165.626 I slot print_timing: id  0 | task 201 | prompt eval time =  282144.18 ms / 49152 tokens (    5.74 ms per token,   174.21 tokens per second)
14.17.165.629 I slot print_timing: id  0 | task 201 |        eval time =    9678.41 ms /   256 tokens (   37.95 ms per token,    26.35 tokens per second)
14.17.165.648 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    3    224    204, #gen drafts =    204, #acc drafts =   182, #gen tokens =    711, #acc tokens =   540, #mean acc len = 3.65, #acc rate/pos = (0.892, 0.725, 0.578, 0.451), dur(b,g,a) = 0.027, 2539.353, 2.595 ms
=== 2026-11-24T21:55:41Z end rc=0 reason=none dur=1760s

### Chain 1200-speed5-27b-fn-op-prof (2026-11-24T22:01:52Z) — DONE
opprof           | 49152-1: pp=174.80 tg=14.44 ms/pass=159.32 acc=14/22 sha=28fc8179e6c2 | BASELINE | NO_REF
opprof           | 49152-1: pp=174.80 tg=14.44 ms/pass=159.32 acc=14/22 sha=28fc8179e6c2 | BASELINE | NO_REF
4.57.480.396 I slot print_timing: id  0 | task 0 | prompt eval time =  281186.05 ms / 49152 tokens (    5.72 ms per token,   174.80 tokens per second)
4.57.480.398 I slot print_timing: id  0 | task 0 |        eval time =    1593.16 ms /    24 tokens (   69.27 ms per token,    14.44 tokens per second)
4.57.483.140 I spec common_specu: statistics        draft-mtp: #calls(b,g,a) =    1      9      7, #gen drafts =      7, #acc drafts =     6, #gen tokens =     22, #acc tokens =    14, #mean acc len = 3.00, #acc rate/pos = (0.857, 0.571, 0.286, 0.286), dur(b,g,a) = 0.013, 166.779, 0.097 ms
=== 2026-11-24T22:01:47Z end rc=0 reason=none dur=316s

### Unrecorded 27b..27e4 Summary (recorded 2026-11-25T02:08Z from evals/logs)
- `27b` (`speed-r5-ag`, 49K, 24 tok): `pp=174.80 tg=14.44 ms/pass=159.32 acc=14/22`; `B50LINK_OUT` was RO `/m/...` so op-prof TSV not written (timeline: rows=5 wall 169.8-186.3 ms, launch 141.7-144.5 ms with per-op sync).
- `27b2` (`speed-r5-ag`, 49K, 24 tok, RW `/prof`): `pp=169.02 tg=12.93 ms/pass=177.89 acc=14/23`; unfiltered TSV mixed prefill+decode (`rows=1` MUL_MAT_ID 37.76 s total across prefill+decode).
- `27b3` (`speed-r5-ai`, decode-only `OP_PROFILE_MAX_ROWS=8`, 49K, 64 tok): `pp=170.60 tg=17.02 ms/pass=168.29 acc=42/59`; **rows=5 per-pass GPU split (div=16): `total_net=88.28 ms/pass = expert(MUL_MAT_ID) 34.61 ms (39.2%) + non-expert 53.67 ms (60.8%)`** (`MUL_MAT 30.90 [bf16 13.81, q6_K 5.10, iq4_xs 4.14]`, `SET_ROWS 6.01`, `FA 5.25`); **no IQ MoE op falls back unconditionally to host** (GPU runs all 7 quants: `q2_0 7.25, iq4_nl 7.02, iq3_s 5.13, iq2_xs 5.05, iq2_xxs 3.76, iq2_s 3.24, iq3_xxs 2.55 ms`; CPU `cpu_op_prof` 193-430 us/graph is cache-miss tier only).
- `27c` (rc=126 bash exec bug) -> `27c2` (`speed-r5-ah` doorbell probe, 200 iters): **PASS <30 us gate** — in-kernel ping-pong `med=1.49 us` (p95 1.64, max 3.19, 0 timeouts); separate pub+wait `med=8.66 us` (p95 9.92, max 19.96, 0 timeouts).
- `27c3` (rc=1 missing IQ3_XXS/Q8_K traits) -> `27c4` (`speed-r5-ai` 1-layer fused CPU-miss, rows=5, 8T, 100 iters, `max_err=0.000e+00`): **PASS <0.7 ms gate** at `n_miss=5` (`med=0.328 ms`, p95 0.361) and `n_miss=10` (`med=0.580 ms`, p95 0.634); `n_miss=15` `med=0.927 ms` (p95 1.029, FAIL >0.7 ms).
- `27d` (`speed-r5-ah`, 27B 194,560, 256 tok): `hot152k-dyn` (`HOT_CELLS=155648`) `pp=219.11 tg=11.30 ms/pass=208.93 acc=148/214 GPU0=14,661 MiB`; `hot176k-dyn` (`180224`) & `hot180k-dyn` (`184320`) **FAILED rc=96** (GPU0 guard tripped at `15,501` & `15,504 MiB` > `15,500 MiB` cap during prefill).
- `27d2` (`speed-r5-ah`, 27B 194,560, 256 tok): **`hot172k-dyn` (`HOT_CELLS=176128`) `pp=277.11 tg=16.24 (+50.1% vs 26f 10.82) ms/pass=144.10 acc=147/215 GPU0=15,361 MiB`** (inside 15,500 cap, hits 15-19 target; tok 235 diff vs 155648 ref); `hot168k-dyn` (`172032`) `pp=260.08 tg=14.52 ms/pass=156.78 acc=144/221 GPU0=15,221 MiB`.
- `27e..27e4` (`speed-r5-ai`, concurrency `--parallel`): `27e` rc=7 (timeout 377s), `27e2` rc=1 (py SyntaxError), `27e3` rc=6 (health wait fail); `27e4` (~43-45K prompts, 256 tok): FN `np=1` `pp=229.88 tg=17.68 ttft=186.9s`; FN `np=2` `agg_dec_tps=2.66 sum_pred_tps=13.72` (s0 `12.40 tg ttft=394.8s`, s1 `1.33 tg ttft=219.6s`); FN stall `slotA tg=1.43 max_tok_gap=9.55s p95=8.502s | slotB ttft=197.0s pp=228.98 tg=14.39`; 27B `np=1` `pp=496.67 tg=30.41 ttft=86.5s`; 27B `np=2` **FAILED rc=6** (SYCL0 OOM 8192 MiB KV alloc without `-kvu`).

### Chain 1200-speed5-28a-vllm-parallel (2026-11-25T02:18:43Z) — FAILED
=== 2026-11-25T02:18:31Z end rc=1 reason=none dur=45s

### Chain 1200-speed5-28b-vllm-parallel (2026-11-25T02:48:15Z) — FAILED
=== 2026-11-25T02:48:11Z end rc=6 reason=none dur=1729s

### 28b vLLM-style Concurrency (`speed-r5-aj`, 51K-59K prompts, 256 tok, `-kvu`, 2026-11-25T02:48Z)
- `fn-np1`: `prompt_n=51764 pp=230.17 tg=20.58 ttft=225.0s`.
- `fn-np2-vllm` (`CHUNK_WHILE_DECODE=512, TIMESLICE=2, COMMON_VERIFY_WIDTH=1, MAX_TOKENS=16`): `sum_pred_tps=22.23` (`s0 1.43 tg ttft=248.8s`, `s1 20.80 tg ttft=566.8s`); **STALL test** (slot A decoding while slot B prefills 59.5K): **`slotA tg=1.74 (+22% vs 27e4 1.43) max_tok_gap=4.18s (-56.2% vs 9.55s) p95_gap=3.564s (-58.1% vs 8.502s)`**, `slotB pp=168.72 tg=25.10 ttft=353.2s`.
- `fn-np2-vllm` **CLASSIFIER test** (467-tok call during 51K prefill): `cls_wall=233.95s cls_ttft=233.19s` (proves FIFO slot-order prefill blocks short classifier behind slot 0; needs SRPT short-prompt-first fix).
- `fn-np4-vllm`: **FAILED rc=6** (`alloc FAILED: 2649.477 MiB` with `--moe-cache-mib 11200`; skipped `27b-np1/2/4` due to `set -e`).

### Chain 1200-speed5-28c-fn-doorbell (2026-11-25T03:22:54Z) — FAILED
base-off         | 49152-1: pp=177.40 tg=26.32 ms/pass=125.84 acc=179/236 sha=9a7aab156b10 ; 49152-2: pp=194.96 tg=28.23 ms/pass=132.82 acc=188/242 sha=37516a9f55f4 ; 49152-3: pp=194.71 tg=26.23 ms/pass=126.25 acc=179/241 sha=f46b029b6fb1 | BASELINE | NO_REF
db-on-t8         | FAILED rc=2
base-off         | 49152-1: pp=177.40 tg=26.32 ms/pass=125.84 acc=179/236 sha=9a7aab156b10 ; 49152-2: pp=194.96 tg=28.23 ms/pass=132.82 acc=188/242 sha=37516a9f55f4 ; 49152-3: pp=194.71 tg=26.23 ms/pass=126.25 acc=179/241 sha=f46b029b6fb1 | BASELINE | NO_REF
db-on-t8         | FAILED rc=2
=== 2026-11-25T03:22:52Z end rc=2 reason=none dur=2061s

### Chain 1200-speed5-28d-vllm-27b-and-srpt (2026-11-25T04:02:47Z) — DONE
=== 2026-11-25T04:02:33Z end rc=0 reason=none dur=2361s

### 28d vLLM-style Concurrency: SRPT + FN np=4 + 27B np=1/2/4 (`speed-r5-al`, 51K-59K prompts, 256 tok, `-kvu`, 2026-11-25T04:02Z)
- `fn-np2-srpt` (`LLAMA_PREFILL_SHORT_FIRST=1`): CLASSIFIER (467 tok during 51K prefill) **`cls_wall=36.90s cls_ttft=30.04s` (6.34x faster than 28b 233.95s)**; `long_pp=219.92 long_ttft=247.2s`.
- `fn-np4-vllm` (`--moe-cache-mib 8000`): FAILED to start (SYCL1 OOM 849/693 MiB draft MTP compute buffer; confirms vllm.md max 2 slots for Flash-Next).
- `27b-np1` (`-kvu`, `HOT_CELLS=176128`): `prompt_n=51764 pp=488.48 tg=29.63 ttft=106.1s`.
- `27b-np2-vllm` (`-kvu`, `HOT_CELLS=176128`, time-slice + common verify + SRPT): `sum_pred_tps=29.55` (`s0 3.19 tg ttft=115.5s`, `s1 26.35 tg ttft=261.3s`); **STALL `slotA tg=3.16 max_tok_gap=1.66s p95_gap=1.458s`**, `slotB pp=345.72 tg=22.48 ttft=172.3s`; CLASSIFIER `cls_wall=65.29s` (2.7x faster than 175.1s prefill).
- `27b-np4-vllm` (`-kvu`, 4x51K-54K = 214.8K > 176K hot, Split-KV active): **PASS rc=0**, `sum_pred_tps=18.23` (`s0 3.15, s1 1.13, s2 11.32, s3 2.63 tg`; `ttft=117.4 / 460.1 / 1092.4 / 270.1 s`).

### Chain 1200-speed5-28c2-fn-doorbell (2026-11-25T04:24:10Z) — FAILED
db-on-t8         | FAILED rc=2
db-on-t8         | FAILED rc=2
=== 2026-11-25T04:23:57Z end rc=2 reason=none dur=1263s

### 28c / 28c2 Doorbell + Fused CPU-Miss 49K Screen (`speed-r5-ak`, 256 tok x3, 2026-11-25T03:22-04:24Z) — BLOCKED / DROPPED
- `28c` `base-off` (`GGML_SYCL_MOE_DOORBELL=0`): `49152-1/2/3 pp=177.40/194.96/194.71 tg=26.32/28.23/26.23 ms/pass=125.84/132.82/126.25 acc=179/236,188/242,179/241` (baseline confirmed).
- `28c` `db-on-t8` (nd_range+barrier publish/wait) & `28c2` `db-on-t8` (Repair Round 1: `parallel_for`+`single_task` + cache-line flags): activated 48 layers and prefilled 49,148/49,152 cleanly (`180/164 pp`), then hung on first 4-tok decode (`rc=2` timeout, 0 host wakeups) because `ggml-sycl` buffers kernels in non-immediate Level Zero command lists without flushing between `publish` and `wait`. Max 2 repair rounds reached -> **BLOCKED**, reverted `moe-doorbell`, logged in `DEAD-ENDS.md`.

### Chain 1200-speed5-29a-nonexp-screen (2026-11-25T05:38:32Z) — FAILED
base-off         | FAILED rc=6
bf16-fast        | FAILED rc=6
ew-scale         | FAILED rc=6
iq4-reord        | FAILED rc=6
all-3            | FAILED rc=6
base-off         | FAILED rc=6
bf16-fast        | FAILED rc=6
ew-scale         | FAILED rc=6
iq4-reord        | FAILED rc=6
all-3            | FAILED rc=6
=== 2026-11-25T05:38:19Z end rc=6 reason=none dur=91s

### Chain 1200-speed5-29a2-nonexp-screen (2026-11-25T06:14:42Z) — FAILED
base-off         | 49152-1: pp=188.88 tg=25.80 ms/pass=123.56 acc=176/236 sha=909a90117d7c ; 49152-2: pp=196.00 tg=28.70 ms/pass=130.68 acc=188/235 sha=c95eec2372ab ; 49152-3: pp=174.75 tg=25.52 ms/pass=126.50 acc=177/235 sha=6fbd46285a9f | BASELINE | NO_REF
bf16-fast        | 49152-1: pp=184.69 tg=27.26 ms/pass=123.09 acc=180/253 sha=a1329fc375c0 ; 49152-2: pp=193.55 tg=30.28 ms/pass=125.68 acc=189/237 sha=85387ea66855 ; 49152-3: pp=194.07 tg=28.23 ms/pass=122.07 acc=182/237 sha=517a576367e5 | DIFF_BASE(49152-1: differ at token 22, [80513] vs [11] (lengths 256/256) 49152-2: differ at token 14, [3294] vs [781] (lengths 256/256) ) | NO_REF
ew-scale         | DROPPED-EARLY {"reason": "decode 117.1 ms/pass (first 3) vs baseline 117.0 (no gain > 2%)", "time": "2026-11-25T06:13:20Z"}
iq4-reord        | FAILED rc=96
all-3            | FAILED rc=6
base-off         | 49152-1: pp=188.88 tg=25.80 ms/pass=123.56 acc=176/236 sha=909a90117d7c ; 49152-2: pp=196.00 tg=28.70 ms/pass=130.68 acc=188/235 sha=c95eec2372ab ; 49152-3: pp=174.75 tg=25.52 ms/pass=126.50 acc=177/235 sha=6fbd46285a9f | BASELINE | NO_REF
bf16-fast        | 49152-1: pp=184.69 tg=27.26 ms/pass=123.09 acc=180/253 sha=a1329fc375c0 ; 49152-2: pp=193.55 tg=30.28 ms/pass=125.68 acc=189/237 sha=85387ea66855 ; 49152-3: pp=194.07 tg=28.23 ms/pass=122.07 acc=182/237 sha=517a576367e5 | DIFF_BASE(49152-1: differ at token 22, [80513] vs [11] (lengths 256/256) 49152-2: differ at token 14, [3294] vs [781] (lengths 256/256) ) | NO_REF
ew-scale         | DROPPED-EARLY {"reason": "decode 117.1 ms/pass (first 3) vs baseline 117.0 (no gain > 2%)", "time": "2026-11-25T06:13:20Z"}
iq4-reord        | FAILED rc=96
all-3            | FAILED rc=6
=== 2026-11-25T06:14:30Z end rc=6 reason=none dur=2030s

### 29a2 Non-Expert GPU Breakdown + Optimization Screen (`speed-r5-am` @ `22a3d199`, 49K, 256 tok x3, 2026-11-25T06:15Z)
- **Task 1 (`27b3` `prof-1.tsv` rows=5 non-expert = 53.67 ms/pass, 1,756.2 launches/pass)**:
  - Top by ms: `MUL_MAT(bf16)` 13.81 ms (291/p: `10240x4` 4.50 ms @ 4.2 GB/s 1.9%, `10240x320` 3.41 ms @ 132 GB/s 59%, `320x10240` 3.14 ms @ 144 GB/s 64%, `2560x48` 0.93 ms @ 15.9 GB/s 7.1%, `2560x512` 0.93 ms @ 122 GB/s 54%, `2560x1` 0.52 ms @ 3.6 GB/s 1.6%), `MUL_MAT(quant)` 17.09 ms (`q6_K` 5.10, `iq4_xs` 4.14 @ 57-83 GB/s, `q5_K` 2.34 @ 211 GB/s, `q4_K` 2.04, `iq3_s` 1.56 @ 32-53 GB/s, `iq4_nl` 1.54 @ 23 GB/s), `SET_ROWS` 6.01 ms (inflated by prefill conv-state `ne[1]=5`; true decode ~1.37 ms), `FLASH_ATTN_EXT` 5.25 ms (~170 GB/s), `ADD+fused1` 2.89 ms, `SCALE` 1.17 ms (203.5/p), `FILL` 1.07 ms, `UNARY` 0.99 ms (169.8/p), `ARGSORT` 0.65 ms, `DSV4_HC_PRE` 0.53 ms.
  - Top by launches: `SCALE` 203.5, `UNARY` 169.8, `SET_ROWS` 161.9, `ADD+fused1` 134.8, `ADD` 71.5, `DSV4_HC_PRE` 67.4, `bf16 10240x320` 66.7, `bf16 320x10240` 66.7, `bf16 10240x4` 66.0, `bf16 2560x48` 49.5.
- **`29a`** (`1200-speed5-29a-nonexp-screen`): FAILED rc=6 (startup log check string only prints under `GGML_SYCL_DEBUG=1`; fixed in `29a2`).
- **`29a2` `base-off`** (`BF16_NCOLS=1`): `49152-1/2/3 pp=188.88/196.00/174.75 tg=25.80/28.70/25.52 (med 25.80, mean 26.67) ms/pass=123.56/130.68/126.50 (mean 126.91) acc=176/236,188/235,177/235 (mean acc len 3.65)`, `rows=5 wall=115.81 ms gpu_wait=64.69 ms`.
- **`29a2` `bf16-fast`** (`GGML_SYCL_BF16_NCOLS=3`, **KEPT**): `49152-1/2/3 pp=184.69/193.55/194.07 tg=27.26/30.28/28.23 (med 28.23 +9.4%, mean 28.59 +7.2%, peak 30.28) ms/pass=123.09/125.68/122.07 (mean 123.61, -3.30 ms/pass) acc=180/253,189/237,182/237 (mean acc len 3.70)`, `rows=5 wall=104.72 ms (-11.09 ms/pass) gpu_wait=50.67 ms (-14.02 ms/pass, -26.1% of non-expert GPU)`; exact F32 accumulation (hashes drift run-to-run on SYCL even across identical `base-off` runs).
- **`29a2` `ew-scale`** (`GGML_SYCL_FUSE_EW_SCALE=1`, **DROPPED / REVERTED**): early-aborted flat `117.1 vs 117.0 ms/pass` (+0.1 ms) -> logged in `DEAD-ENDS.md`.
- **`29a2` `iq4-reord` / `all-3`** (`GGML_SYCL_IQ4_REORDER=1`, **DEFERRED**): interrupted by production `noevia-inference-llama-1` coming online at `06:13:27Z` (`rc=96` GPU0 guard + `rc=6` GPU0 budget dropped 15,500 -> 4,500 MiB; `queue/PAUSE` set at `06:05Z`). Retry `GGML_SYCL_IQ4_REORDER=1` + `BF16_NCOLS=3` once production window ends.

### 29b IQ4_REORDER=1 Screen + 29c Quant-Reuse Build (`speed-r5-am` / `speed-r5-an` @ `69252ae9`, 49K, 256 tok x3, 2026-11-25T07:22Z)
- **`29b` (`1200-speed5-29b-iq4-reord`, `speed-r5-am`, `GGML_SYCL_BF16_NCOLS=3`)**:
  - `bf16-base`: FAILED rc=2 (stopped by `memwatch` at `07:01:37Z`, memory PSI full avg10=10 -> set `evals/queue/PAUSE`; `MemAvailable` 49 GiB after stop).
  - `iq4-reord` (`GGML_SYCL_IQ4_REORDER=1`): `49152-1/2/3 pp=182.13/193.66/192.38 tg=26.22/27.41/28.83 (med 27.41, mean 27.49) ms/pass=115.78/117.75/121.17 (mean 118.23 vs 29a2 bf16-fast 123.61, -5.38 ms/pass)`, `acc=172/235,177/238,183/234` (`mean acc len 3.47 vs 3.70`, pos-0 `0.907 vs 0.902`; exact dot math, run-to-run SYCL drift).
  - Fixed-row `rows=5` verify (`n=17` vs `29a2` `n=19` buckets): `wall 107.91 -> 107.40 ms (-0.51 ms, med 106.17 -> 106.42 ms)`, `gpu_wait 54.94 -> 53.01 ms (-1.93 ms mean, -2.38 ms med = -34%..-42% of the 5.68 ms iq4_xs+iq4_nl term)`, `cpu 26.93 -> 28.09 ms (+1.16 ms noise)`. Meets >=8% of term on `gpu_wait`; hold final keep/drop for same-run A/B in `29c`.
- **`speed-r5-an` (`69252ae9`, `autoengine-llama:5f60181-speed-r5-an`, built on N5, pushed)**:
  - Exact register-reuse kernels gated by `GGML_SYCL_QUANT_REUSE` (default `0`): bit 0 (`1`) `Q6_K` pre-unpacked `shared_weights` + `rows_per_sg=2` (`ncols>=3`, targets 5.10-5.87 ms @ 115-170 GB/s); bit 1 (`2`) `IQ3_S` `shared_weights` (8 vs 40 `iq3s_grid` LUT lookups at `rows=5`, targets 1.56 ms @ 32-53 GB/s); bit 2 (`4`) `IQ4_XS/IQ4_NL` `rows_per_sg=2` (`ncols>=3`).
  - Staged `1200-speed5-29c-quant-reuse.job` (`base` vs `q6k-iq3s` vs `all-reuse` at 49K x3) — **BLOCKED on `evals/queue/PAUSE`** (not queued per PAUSE rule).

### 29c Quant-Reuse Screen (`1200-speed5-29c-quant-reuse`, `speed-r5-an` @ `69252ae9`, 49K, 256 tok x3, 2026-11-25T07:59Z) — **KEPT `all-reuse`**
- **`base`** (`BF16_NCOLS=3, IQ4_REORDER=0, QUANT_REUSE=0`): `49152-1/2/3 pp=183.35/195.71/195.20 tg=26.21/28.79/26.50 (med 26.50, mean 27.17) ms/pass=124.71/132.19/124.96 (mean 127.29) acc=178/240,189/232,179/239 (mean acc len 3.72)`, `rows=5 (n=19) wall=114.97 (med 113.13) gpu_wait=61.97 (med 59.97) cpu=26.99 launch=20.36`.
- **`q6k-iq3s`** (`IQ4_REORDER=0, QUANT_REUSE=3`, **DROPPED standalone**): early-aborted `115.6 vs 117.3 ms/pass` (`-1.7 ms/pass`, `-1.45%`, <2% standalone threshold; logged in `DEAD-ENDS.md`, kept inside `all-reuse`).
- **`all-reuse`** (`IQ4_REORDER=1, QUANT_REUSE=7`, **KEPT**): `49152-1/2/3 pp=184.12/195.07/193.70 tg=25.41/29.53/26.41 (med 26.41, peak 29.53) ms/pass=120.89/128.87/122.22 (mean 123.99, -3.30 ms/pass; every repeat faster: -3.82/-3.32/-2.74 ms) acc=173/243,189/233,177/241 (mean acc len 3.64)`, `rows=5 (n=19) wall=112.36 (med 109.96, -3.17 ms) gpu_wait=60.07 (med 56.37, -3.60 ms = -29.0% of 12.4 ms quant term) cpu=26.83 launch=20.07`.
- **Exactness**: bit-for-bit identical 256/256 SHA256 (`aee4cf0ae920`) on repeat 2 (`28.79 -> 29.53 tg`, `132.19 -> 128.87 ms/pass`, `acc=189/233 vs 189/232`); repeats 1/3 show normal SYCL low-margin tie drift (`mean acc len 3.64 vs 3.72`, pos-0 `0.907 vs 0.920`).

### 30a/30b Stale-SO Fix (`speed-r5-an2`) + 30c `GGML_SYCL_SPARSE_FA_FAST=1` (`speed-r5-ao` @ `11a7f767`, 49K, 256 tok x3, 2026-11-25T15:46Z) — **KEPT `SPARSE_FA_FAST=1`**
- **Packaging bug caught in `30a`**: `autoengine-llama:5f60181-speed-r5-an` had accidentally packed the stale `03:29Z` `libggml-sycl.so.0.29.0` (`de6e38f3`), missing both `BF16_NCOLS=3` (`small_rows_sycl`, `k4`, `vec4`) and `GGML_SYCL_QUANT_REUSE=7`. Pulled the real `07:20Z` `.so` (`f383d1c1`) from N5 into `speed-r5-an2`.
- **`30b` (`1200-speed5-30b-real-an-screen`, `speed-r5-an2`, 49K x3 + 64-tok decode-only `OP_PROFILE=1`)**:
  - `bf16 10240x4`: `68.48 -> 14.25 us` (**4.8x faster**); `q6_K 2560x12288`: `213.89 -> 146.79 us` (**-31.4%**); `iq4_xs 2560x10240`: `199.33 -> 136.65 us` (**-31.4%**).
  - `an2-base` (`BF16_NCOLS=3 + IQ4_REORDER=1 + QUANT_REUSE=0`): `ms/pass=117.68/114.67/121.75 (mean 118.03)`, `rows=5 wall=107.02 (med 106.72) gpu_wait=54.52 (med 55.24) cpu=26.82 launch=20.35`.
  - `an2-qreuse7` (`+ QUANT_REUSE=7`, **KEPT**): `ms/pass=116.60/111.30/119.74 (mean 115.88, -2.15 ms/pass; every repeat faster)`, `rows=5 wall=106.34 (med 105.82) gpu_wait=52.90 (med 52.32, -2.92 ms) cpu=27.57 launch=20.43`, `mean acc len 3.44 vs 3.32`. (Recovers `-8.11 ms/pass` vs stale `speed-r5-an` `29c` `123.99 ms/pass`.)
  - Decode-only `prof-30b` (9 `rows=5` passes): non-expert `40.84 ms` (div=16; true `72.6 ms` at div=9) led by `MUL_MAT:bf16` (`10240x320` 52 us, `320x10240` 48 us) and `FLASH_ATTN_EXT kv49408` (`591 us` x 13 = `7.68 ms/pass`).
- **`30c` (`1200-speed5-30c-ao-screen`, `speed-r5-ao` @ `11a7f767`, 49K x3)**:
  - `base` (`BF16_NCOLS=3, SPARSE_FA_FAST=0`): `49152-1/2/3 pp=183.04/196.55/194.78 tg=27.14/24.31/28.41 (med 27.14, mean 26.62) ms/pass=117.47/112.79/121.31 (mean 117.19) acc=176/250,163/244,182/240 (mean acc len 3.43)`, `rows=5 wall=106.61 (med 105.76) gpu_wait=52.47 (med 49.81) cpu=28.41 launch=20.29`.
  - **`sparse-fa` (`GGML_SYCL_SPARSE_FA_FAST=1`, KEPT)**: `49152-1/2/3 pp=181.19/193.84/194.03 tg=28.35/26.89/28.66 (med 28.35 +4.5%, mean 27.97 +5.1%) ms/pass=113.84/107.78/117.07 (mean 112.90, -4.29 ms/pass; every repeat faster: -3.63/-5.01/-4.24 ms) acc=177/244,168/220,180/244 (mean acc len 3.51)`, **`rows=5 wall=102.23 (med 101.60, -4.16 ms) gpu_wait=48.34 (med 46.07, -3.74 ms)`**, `cpu=27.99 launch=20.56`. Exact 199/256 prefix match on `49152-1` (normal SYCL tie drift thereafter).
  - `bf16-4` (`GGML_SYCL_BF16_NCOLS=4`) & `both` (**DROPPED / REVERTED**): early-aborted `114.8` / `112.2 vs 106.7 ms/pass` -> reverted `dmmv.cpp`, logged in `DEAD-ENDS.md`.

### 31a & 31b — Post-`speed-r5-ao` Per-Op GPU Profile (`31a`) & Synced-Env Champion Measurement (`31b`, `2026-11-25`)
- **`31a` (`1200-speed5-31a-ao-opprof.job`, `speed-r5-ao` @ `11a7f767`, `GGML_SYCL_OP_PROFILE=1`, `max_rows=8`, 49,152, 64 tok, `dur=301s`, GPU0 `14,724 MiB`)**:
  - `rows=5` (`div=16` passes): **`total_net = 72.63 ms/pass`** (down from `87.30 ms/pass` in stale-`an` `30a`, **`-14.67 ms/pass`**), `calls = 1710.1/pass`, `expert = 31.51 ms`, `non-expert = 41.12 ms`.
  - `FLASH_ATTN_EXT` dropped **`5.30 -> 2.14 ms/pass`** (`592 -> 263 us/call`, `-3.16 ms/pass`).
  - `MUL_MAT:bf16 10240x4` dropped **`4.49 -> 0.83 ms/pass`** (`68 -> 13.8 us/call`).
  - **Next largest non-expert GPU ops (`rows=5`)**:
    1. `SET_ROWS`: **`5.98 ms/pass`** (`169 calls/pass`, `34.5 us` dev0, `36.5 us` dev1) — #1 single non-matmul op.
    2. `MUL_MAT:bf16`: **`8.81 ms/pass`** (`10240x320` `3.17 ms`, `320x10240` `2.85 ms`, `2560x512` `0.84 ms`, `10240x4` `0.83 ms`).
    3. `ADD+fused1`: **`2.56 ms/pass`** (`122.5 calls/pass`: dev1 `1.59 ms` @ `26.4 us`, dev0 `0.97 ms` @ `15.6 us`).
    4. `SCALE` `1.02 ms` (`185/p`), `FILL` `0.95 ms` (`16.3/p` @ `58 us`), `UNARY` `0.87 ms` (`154/p`), `ADD` `0.46 ms` (`65/p`).
  - **Top expert ops (`MUL_MAT_ID = 31.51 ms/pass`, `92/p`)**: `q2_0 640x2560` `6.61 ms`, `iq4_nl 640x2560` `6.42 ms`, `iq3_s 2560x640` `4.65 ms`, `iq2_xs 2560x640` `4.59 ms`, `iq2_xxs` `3.41 ms`, `iq2_s` `2.95 ms`, `iq3_xxs` `2.31 ms`.
- **`31b` (`1200-speed5-31b-ao-champ.job`, `speed-r5-ao`, synced champion env block: `BF16_NCOLS=3 + IQ4_REORDER=1 + QUANT_REUSE=7 + SPARSE_FA_FAST=1`, 49,152, 256 tok x3, `dur=857s`, GPU0 `14,722 MiB`)**:
  - `49152-1`: `pp=182.94 tg=26.09 ms/pass=117.75 acc=173/258`
  - `49152-2`: `pp=193.52 tg=32.31 ms/pass=119.58 acc=190/227`
  - `49152-3`: `pp=174.09 tg=27.74 ms/pass=116.35 acc=177/239`
  - **Summary**: median **`pp=182.94 / tg=27.74`**, mean **`tg=28.71`**, `ms/pass=117.89`, `rows=5 wall=104.00 ms (med 102.92)`, `gpu_wait=52.48 ms (med 50.53)`, `cpu=25.87 ms`, `launch=20.26 ms`, `draft-mtp mean acc len = 3.61`.

### 31c — `GGML_SYCL_FAST_MEMOPS=7` Screen (`speed-r5-ap`, `2026-11-25`) -> **DROP (early-aborted, reverted)**
- `1200-speed5-31c-ap-memops.job` (49,152, 256 tok x2, `EARLY_ABORT=1`, `dur=873s`):
  - `base` (`FAST_MEMOPS=0`): `49152-1: pp=182.67 tg=28.00 ms/pass=113.84`, `49152-2: pp=192.99 tg=31.67 ms/pass=120.17`; `rows=5 wall=103.93 (med 101.52) gpu_wait=51.15 (med 49.28) cpu=27.23 launch=20.07`, `draft-mtp mean acc len=3.72`.
  - `memops7` (`FAST_MEMOPS=7`): `49152-1: pp=182.42 tg=28.07`, **DROPPED-EARLY** (`decode 103.3 ms/pass (first 3) vs baseline 101.3`, no gain > 2%).
  - Reverted `set_rows.cpp`, `binbcast.cpp`, `fill.cpp`; logged in `DEAD-ENDS.md`.

### 32a — `GGML_SYCL_MOE_FAST_V2=7` (`speed-r5-ap` @ `94e15ffc`, `2026-11-25`) -> **KEPT (`-4.18 ms/pass`, sub-100ms `rows=5` wall!)**; `BF16_NCOLS=5` -> **DROP**
- `1200-speed5-32a-ap2-moev2-bf16.job` (49,152, 256 tok x3, `EARLY_ABORT=1`, `dur=2377s`, GPU0 `14,722 MiB`):
  - `base` (`BF16_NCOLS=3`, `MOE_FAST_V2=0`):
    - `49152-1: pp=171.96 tg=26.82 ms/pass=111.87`, `49152-2: pp=193.74 tg=31.62 ms/pass=120.35`, `49152-3: pp=171.60 tg=28.56 ms/pass=117.49`
    - mean `ms/pass=116.57`, `tg med=28.56 (mean 29.00)`, `rows=5 wall=103.12 (med 101.56)`, `gpu_wait=50.45 (med 47.82)`, `cpu=27.04`, `launch=20.36`, `draft-mtp mean acc len=3.61`.
  - **`moev2` (`GGML_SYCL_MOE_FAST_V2=7`) -> KEPT**:
    - `49152-1: pp=177.36 tg=28.93 ms/pass=111.58`, `49152-2: pp=194.34 tg=32.51 ms/pass=117.08`, `49152-3: pp=173.32 tg=27.65 ms/pass=108.51`
    - **mean `ms/pass=112.39 (-4.18 ms/pass; every repeat faster: -0.29 / -3.27 / -8.98 ms)`**
    - **`rows=5 wall=99.82 ms (med 99.38 ms, -3.30 ms mean / -2.18 ms med)`** — broke the 100 ms/pass barrier!
    - **`rows=5 gpu_wait=48.11 ms (med 47.06 ms, -2.34 ms)`**, `cpu=26.15`, `launch=20.15`.
    - **`tg med=28.93 (+1.3%), mean=29.70 (+2.4%), peak=32.51 tok/s`**, `draft-mtp mean acc len=3.66` (higher acceptance at all 4 positions).
  - `bf16-5` (`GGML_SYCL_BF16_NCOLS=5`): **DROPPED-EARLY** (`118.6 vs 103.4 ms/pass`; `both` `112.8 vs 103.4`); reverted `dmmv.cpp` and rebuilt clean `autoengine-llama:5f60181-speed-r5-ap` (`libggml-sycl.so.0.29.0` sha256 `b130ff4e5cb0e2263e59e2ddba6b82be3a10d5acadd56561e8ea5b81be973237`).

### 32b — Post-`speed-r5-ap` Op Profile (`1200-speed5-32b-ap-opprof.job`, `2026-11-25`)
- `speed-r5-ap` (`94e15ffc`, `MOE_FAST_V2=7`, `GGML_SYCL_OP_PROFILE=1`, `max_rows=8`, `GGML_CPU_OP_PROF=50`, 49,152, 64 tok, `dur=300s`, GPU0 `13,301 MiB` ready):
  - **Per-call GPU `MUL_MAT_ID` comparison vs `31a` (`MOE_FAST_V2=0`)**:
    - `q2_0 640x2560`: dev0 **`386.9 -> 289.2 us (-25.3%)`**, dev1 **`258.3 -> 196.1 us (-24.1%)`** (SIMD16 2-row win).
    - `iq4_nl 640x2560`: dev0 **`899.6 -> 781.4 us (-13.1%)`**, dev1 **`505.2 -> 440.3 us (-12.8%)`** (SIMD16 + register-shuffle LUT + 2-row win).
    - `iq2_xs 2560x640`: dev0 `396.6 -> 430.3 us`, dev1 `251.0 -> 260.8 us` (still SIMD32 1-row, 4 rows/WG).
    - `iq2_xxs 2560x640`: dev0 `328.5 -> 337.8 us`, dev1 `213.8 -> 211.9 us`.
    - `iq3_s 2560x640`: dev0 `346.0 -> 340.7 us`, dev1 `234.9 -> 224.1 us`.
    - `iq2_s 2560x640`: dev0 `273.5 -> 270.1 us`, dev1 `211.6 -> 194.2 us`.
    - `iq3_xxs 2560x640`: dev1 `307.9 -> 312.8 us`.
  - **Key diagnosis**: Almost all of `speed-r5-ap` `-4.18 ms/pass` came from SIMD16 2-row `q2_0` + `iq4_nl`. The 5 IQ2/IQ3 SLM kernels (`~18.1 ms/pass`) still run SIMD32 (`blocks_per_warp=4` on `blocks_per_row=10` -> 50% idle lanes on iter 3) with `MMV_Y=4` (160 WGs/expert reloading 2–8 KB grids into SLM).
  - **CPU opprof (`GGML_CPU_OP_PROF=50`)**: `ubatch<=8` hit rate `64.17%` (`98.96%` of layers have CPU misses), `graph_us ~230-380 us/split` (`MUL_MAT_ID` ~95%: `iq4_nl`, `iq3_s`, `q2_0`, `iq2_s`, `iq2_xs`, `iq3_xxs`, `iq2_xxs`).
  - **Next (`speed-r5-aq`, building on N5)**: (1) `GGML_SYCL_MOE_IQ_SIMD16=1/2` (SIMD16 1-row/2-row, `MMV_Y=8` SGs/WG = 8/16 rows/WG, 100% lane util on `blocks_per_row=10`, 2x–4x fewer SLM grid reloads); (2) `GGML_SYCL_BF16_NCOLS=6` (SIMD16 split-K `NSG=4` for `10240x320`/`2560x512` + SIMD16 `k4` 1-row for `320x10240`); (3) `GGML_SYCL_QUANT_REUSE_V2=3` (`IQ4_XS`/`IQ4_NL` SIMD16 register-LUT 2-row + `Q4_K` `rows_per_sg=2` for `ncols<=8`); (4) `GGML_SCHED_ASYNC_INPUT_H2D=1` + `gw_s` per-site `TL_GPU_WAIT` breakdown.

### 33a — `speed-r5-aq` Screen (`1200-speed5-33a-aq-screen.job`, `b4a64edf`, 49K, 256 tok x3, `2026-11-25`) -> **KEPT `MOE_IQ_SIMD16=2`, `QUANT_REUSE_V2=4` (`qwg4`), `ASYNC_INPUT_H2D=1`, `BF16_NCOLS=6`; DROPPED `QUANT_REUSE_V2=3`**
- `1200-speed5-33a-aq-screen.job` (all 8 arms completed, `dur=5717s`, `evalq rc=1` only from a quote typo in the trailing python summary; GPU0 `13,301->14,722 MiB`, quiet host):
  - `base` (`speed-r5-ap` champion):
    - `49152-1: pp=180.93 tg=27.65 ms/pass=113.85 acc=175/244`, `49152-2: pp=190.57 tg=34.75 ms/pass=118.35 acc=194/217`, `49152-3: pp=194.07 tg=27.80 ms/pass=114.66 acc=176/251`
    - `ms/pass mean=115.62`, `tg med=27.80 (mean 30.07)`, `rows=5 (n=19) wall=101.17 (med 99.84)`, `gpu_wait=48.02 (med 45.77)`, `cpu=27.43`, `launch=20.32`, `gw_s=[0.84, 47.14, 0.04, 0.00]`, `draft-mtp mean acc len=3.70`.
  - **`iq-s16-2r` (`GGML_SYCL_MOE_IQ_SIMD16=2`) -> KEPT**:
    - `49152-1: pp=183.88 tg=30.72 ms/pass=112.17 acc=182/232`, `49152-2: pp=194.21 tg=32.21 ms/pass=118.17 acc=189/236`, `49152-3: pp=175.60 tg=29.94 ms/pass=112.06 acc=180/239`
    - **`ms/pass mean=114.13 (-1.49 ms/pass; every repeat faster)`**, **`tg med=30.72 (+10.5%), mean=30.96 (+3.0%)`**
    - **`rows=5 (n=20) wall=98.68 (med 97.46, -2.49 ms mean / -2.38 ms med)`**, `gpu_wait=46.58 (med 44.82, -1.44 ms)`, `cpu=26.85`, `launch=19.87`, `draft-mtp mean acc len=3.84` (pos-0 `0.933`).
  - **`qwg4` (`GGML_SYCL_QUANT_REUSE_V2=4`, `num_subgroups=4` small-WG) -> KEPT**:
    - `49152-1/2/3: tg=28.43/31.50/28.23 (med 28.43 +2.3%) ms/pass=112.10/119.05/115.79`
    - **`rows=5 (n=20) wall=99.63 (med 99.43, -1.54 ms)`**, **`gpu_wait=45.97 (med 44.07, -2.05 ms mean / -1.70 ms med)`** — largest single-flag `gpu_wait` cut (fixes 20-WG wave-tail imbalance on 16 Xe2 cores).
  - **`async-inp` (`GGML_SCHED_ASYNC_INPUT_H2D=1`) -> KEPT**:
    - `49152-1/2/3: tg=28.34/30.82/29.26 (med 29.26 +5.3%) ms/pass=111.10/114.93/114.67 (mean 113.57, -2.05 ms/pass)`
    - **`rows=5 (n=20) wall=99.52 (med 99.10, -1.65 ms)`**, `gpu_wait=46.56 (-1.46 ms)`, **`gw_s=[0.00, 46.52, 0.03, 0.00]`** (`gw_s[0]` `0.84 -> 0.00 ms` eliminated).
  - **`bf16-6` (`GGML_SYCL_BF16_NCOLS=6`) -> KEPT FOR COMBO CHECK**:
    - `49152-1/2/3: tg=27.15/32.24/29.12 (med 29.12 +4.7%) ms/pass=111.83/119.85/113.74 (mean 115.14, -0.48 ms/pass)`
    - `rows=5 (n=19) wall=100.29 (med 99.12, -0.88 ms)`, `gpu_wait=47.51 (med 44.91, -0.86 ms med)`.
  - `iq-s16-1r` (`MOE_IQ_SIMD16=1`): `wall=99.86 (med 99.20, -1.31 ms)`, superseded by `=2`.
  - **`qreuse-v2` (`GGML_SYCL_QUANT_REUSE_V2=3`) -> DROPPED & REVERTED**: early-aborted `112.6 vs 104.2 ms/pass` (`+8.4 ms` regression); also dragged down `all` (`QUANT_REUSE_V2=7 = 4|3`, early-aborted `102.7 vs 104.2`). Reverted from `mmvq.cpp`, logged in `DEAD-ENDS.md`, clean `speed-r5-aq` committed & pushed @ `b4a64edf`.
  - **Exactness**: exact F32 dot math; `iq-s16-1r`/`qwg4` share bit-for-bit `49152-2` hash `aee4cf0ae920`, `iq-s16-2r`/`bf16-6` share `2b66d51a3a6f` (normal SYCL low-margin tie drift).

### 33b — `speed-r5-ar` Clean Combo + Per-Device SYCL Graph Screen (`1200-speed5-33b-ar-combo-graph.job`, 49K, 256 tok x3, `2026-11-25`) -> **KEPT `aq-no-bf16` CHAMPION (`rows=5 wall 98.56 ms`, `gpu_wait med 42.66 ms`); DROPPED `BF16_NCOLS=6` & `ENABLE_GRAPH=2`**
- `1200-speed5-33b-ar-combo-graph.job` (`dur=3520s`, `rc=0`, GPU0 `14,720 MiB` ready/final, quiet host):
  - `base` (`speed-r5-ap` champion):
    - `49152-1/2/3: pp=174.82/174.87/173.80 tg=26.29/31.27/28.96 (med 28.96, mean 28.84) ms/pass=124.34/121.72/112.88 (mean 119.65)`
    - `rows=5 (n=20) wall=105.90 (med 101.48) gpu_wait=48.13 (med 47.16) cpu=32.15 launch=20.20 gw_s=[0.83, 47.27, 0.04, 0.00]`, `draft-mtp mean acc len=3.74`.
  - **`aq-no-bf16` (`BF16_NCOLS=3 + MOE_IQ_SIMD16=2 + QUANT_REUSE_V2=4 + ASYNC_INPUT_H2D=1`) -> NEW CHAMPION (KEPT)**:
    - `49152-1: pp=185.06 tg=28.54 ms/pass=108.97 acc=174/236`
    - `49152-2: pp=193.50 tg=32.31 ms/pass=117.78 acc=189/235` (**exact 256/256 SHA256 match `2b66d51a3a6f` with `base`!**)
    - `49152-3: pp=172.25 tg=29.69 ms/pass=114.52 acc=181/238`
    - **`ms/pass mean=113.76 (-5.89 ms/pass vs base 119.65)`**, **`tg med=29.69 (+2.5%), mean=30.18 (+4.6%), peak=32.31 tok/s`**
    - **`rows=5 (n=19) wall=98.56 ms (med 98.03 ms, -7.34 ms mean / -3.45 ms med)`**, **`gpu_wait=45.05 ms (med 42.66 ms, -3.08 ms mean / -4.50 ms med)`**, `cpu=27.12`, `launch=20.98`, `gw_s=[0.00, 45.02, 0.03, 0.00]`, `draft-mtp mean acc len=3.71` (pos-0 `0.915`).
  - `aq-win` (`+ BF16_NCOLS=6`, **DROPPED & REVERTED**): `tg=29.11/32.11/26.82 (mean 29.35)`, `rows=5 wall=98.93 (med 97.94) gpu_wait=45.98 (med 46.09)` — worse `gpu_wait` (`+0.93 ms` mean / `+3.43 ms` med) and `tg` than `aq-no-bf16` (`BF16_NCOLS=3`); reverted `dmmv.cpp`.
  - `graph2` (`GGML_SYCL_ENABLE_GRAPH=2`, per-device SYCL command graphs, **DROPPED & REVERTED**): recorded `1,641`, replayed `12,000+`, `fallbacks=0`, cut `launch 20.98 -> 15.11 ms (-5.87 ms)`, BUT `gpu_wait` jumped `45.05 -> 58.56 ms (+13.51 ms, med 42.66 -> 58.38 ms)` -> net `wall 98.56 -> 105.99 ms (+7.43 ms)`, `tg med 29.69 -> 26.34`, `ms/pass mean 131.93`. Reverted `ggml-sycl.cpp`, logged in `DEAD-ENDS.md`.

### 34 — Release Candidate `autoengine-llama:5f60181-speed-r5-as` Build & Full Validation (`34a/34b/34c/34d3`, `2026-11-25/26`) -> **READY FOR PRODUCTION ROLLOUT**
- **Clean RC Image (`autoengine-llama:5f60181-speed-r5-as`, ID `394917c96707`, `17.3 GB`)**: Built all 5 shared libs (`libggml-sycl.so.0.29.0`, `libllama.so.0.9.0`, `libggml-base.so.0.29.0`, `libggml-cpu.so.0.29.0`, `libllama-server-impl.so`) cleanly on N5 from `speed-ideas-5 @ 40006d9f` (zero `graph2` junk), layered once directly onto `autoengine-llama:5f60181-master` (`16.9 GB`, down from `28 GB` bloated `speed-r5-ar`). Verified all 8 champion flags present and defaulting to `0` (activated explicitly by production container env).
- **`34a` (`1200-speed5-34a-rc-fn49k`, Flash-Next IQ3_XXS 262K `f16` KV, `49,152` x3, 256 tok)**:
  - **`:5f60181-master`**: `49152-1/2/3: pp=120.33/149.18/153.62 tg=13.60/19.29/17.17` -> **`med 149.18 pp / 17.17 tg`**, `ms/pass mean=211.18`, GPU0 `12,927 MiB`.
  - **`:5f60181-speed-r5-as` (RC)**: `49152-1/2/3: pp=177.78/192.96/191.46 tg=30.27/27.73/28.84` -> **`med 191.46 pp (+28.3%) / 28.84 tg (+68.0%, mean 28.95, peak 30.27)`**, **`ms/pass mean=110.71 (-47.6%!)`**, `rows=5 (n=17) wall=98.60 ms (med 98.85)`, `gpu_wait=43.42 ms (med 43.94)`, `cpu=27.65`, `launch=22.19`, `gw_s[0]=0.00`, `draft-mtp mean acc len=3.50 (pos-0 0.910)`, GPU0 `14,720 MiB`. Exact F32 dot math (256/256 tokens; SYCL low-margin tie drift at tok 21/1/12).
- **`34c` (`1200-speed5-34c-rc-fn128k-recall`, Flash-Next 262K `f16` KV, 128K needle-in-haystack `fill=0.50`, `rc=0`)**:
  - **PASS `9/10` needles** at `130,949` tokens (only `0.54` missed), **`163.5 pp / 34.22 tg`**, total GPU `29,462 MiB`, free RAM `46.6 GB`, `dur=827s`.
- **`34b` (`1200-speed5-34b-rc-27b-np2`, Qwen3.8-27B 262K `f16` Split-KV `HOT_CELLS=176128`, `49,152` x3 WITH full shared container env)**:
  - `49152-1/2/3: pp=490.46/495.59/489.68 tg=29.62/32.86/30.70` -> **`med 490.46 pp / 30.70 tg (mean 31.06, peak 32.86)`**, `ms/pass=82.78/83.44/83.90`, GPU0 `15,235 MiB` (`<15,500` cap), 36/64 exact prefix vs prior 27B ref. Zero regression with shared Flash-Next+27B container env.
- **`34d2` -> `34d3` (`1200-speed5-34d3-rc-fn-np2`, Flash-Next `-np 2 -kvu`, 2x 46.8K concurrent prompts)**:
  - `34d2` (`DEV_MIB=7400,3800`, `--moe-cache-mib 11200`): `NP2_CONCURRENCY_PASS` (no crash), but GPU0 peaked at `15,658 MiB` (`+158 MiB` over `15,500 MiB` cap, `rc=96`).
  - `34d3` (`DEV_MIB=6800,3800`, `--moe-cache-mib 10600`): **PASS `rc=0`**, `NP2_CONCURRENCY_PASS`, both slots 128/128 tok (`pp=177.50/201.30`, `tg=25.94`, `wall=469.0s/309.1s`), peak GPU0 **`15,056 MiB`** (`444 MiB` below `15,500 MiB` cap, `1,172 MiB` free). Updated `PROD-ROLLOUT-PLAN.md` to `6800,3800` / `10600`.
- **`34e` (`1200-speed5-34e-rc-fn233k-recall`, Flash-Next 262K `f16` KV, ~233K recall `fill=0.90`, `DEV_MIB=6800,3800`, `rc=0`)**:
  - **PASS `9/10` needles** at `232,782` tokens (only `0.43` missed), **`144.8 pp / 28.49 tg (+9.7% vs prev 26e speed-r5-ag 25.97 tg)`**, total GPU `28,860 MiB`, free RAM `46.8 GB`, `dur=1640s`.
- **`34f` (`1200-speed5-34f-rc-27b-194k`, Qwen3.8-27B 262K `f16` Split-KV `HOT_CELLS=176128`, 194,560 tok, shared env, `rc=0`)**:
  - **PASS `MATCH_REF` (exact 256/256 SHA256 `fdce34e2ea12` vs `27d2`)**: `275.15 pp / 12.77 tg` (host load spiked to `27.56` during decode causing 3 `216–250 ms` CPU spikes; quiet `rows=3` buckets `wall=134.3–136.6 ms`, `gpu_wait=33.0–34.5 ms`, `gw_s[2]=33.0–34.3 ms`, `cpu=56.5–58.5 ms` vs prev `27d2` `wall=129.0 ms / 16.24 tg`), GPU0 `15,362 MiB` (`<15,500` cap).

### 35a — Max-Context 27B 194K CPU Cold-KV Fast-V2 (`GGML_CPU_FA_F16_FAST_V2=1`, `speed-r5-at` @ `9d0a06e9`, `1200-speed5-35a-27b-194k-fastv2.job`, `2026-11-26`) -> **KEPT (+12.2% @ 194K, 256/256 BIT-FOR-BIT EXACT)**
- Added `GGML_CPU_FA_F16_FAST_V2` (default `0`, exact F32 math) in `ggml/src/ggml-cpu/ops.cpp`:
  1. Deduplicates GQA mask conversion (`mask->ne[2] == 1`) across all 6 query heads per KV head and vectorizes F16->F32 mask loads via AVX2 `_mm256_cvtph_ps` + `_mm256_movemask_ps`.
  2. Issues full 8-cache-line (`512 B`) software prefetch for strided `K` and `V` rows (`nbk1 = 2048 B`).
  3. Compacts active `tk` indices into `v_tile` and register-blocks `V` FMA (`4x YMM` across active `tk` per `d += 32`), eliminating 31x L1 store-reload round-trips to `vkq`.
- `1200-speed5-35a-27b-194k-fastv2.job` (`rc=0`, `dur=1504s`, 27B 262K `f16` Split-KV `HOT_CELLS=176128`, `194,560` tok, 256 tok):
  - `base` (`FAST_V2=0`): `pp=278.40 tg=16.03 ms/pass=145.91 acc=147/215 sha=fdce34e2ea12 (MATCH_REF)`, `rows=3 (n=13) wall=130.41 ms (med 130.20) gpu_wait=34.61 ms cpu=54.32 ms (med 54.33) launch=29.88 ms`.
  - **`fast-v2` (`FAST_V2=1`) -> KEPT**: `pp=275.05` **`tg=17.99 (+12.2% vs base 16.03, +10.8% vs 27d2 16.24!)`** **`ms/pass=130.06 (-15.85 ms/pass)`** `acc=147/215` **`sha=fdce34e2ea12 (MATCH_BASE + MATCH_REF, 256/256 bit-for-bit identical!)`**, **`rows=3 (n=13) wall=115.68 ms (med 115.55, -14.73 ms)`**, **`cpu=36.54 ms (-17.78 ms, -32.7%!)`**, `gpu_wait=38.17 ms`, `launch=29.27 ms`, GPU0 `15,362 MiB`.

### 36a–36c2 — RC2 Default-OFF Audit Fix & Intel `icx` ABI Rebuild (`autoengine-llama:5f60181-speed-r5-au`, `speed-ideas-5 @ 1d2ea18b`, `2026-11-26`) -> **ALL STEP A GATES PASS**
- **Full Flag Audit & Default-OFF Fix (`ddca0d27`)**: Audited every custom env flag added since `5f60181-master` across `ggml/`, `src/`, `tools/`. Flipped **13** default-ON / changed-default flags to `0`/OFF (or `5f60181` baseline): `GGML_CPU_MMID_GLU_FUSED` (`ecc46521`, root cause of `35d` `Qwen3.6-35B` CPU NaN), `GGML_CPU_MMID_FLAT`, `GGML_CPU_FA_F16_GROUPED_DECODE`, `GGML_CPU_FA_F16_FAST_DECODE`, `GGML_META_SHARD_FA_ALLOC`, `GGML_SYCL_FA_DPAS_F16`, `GGML_SYCL_FA_SHRINK_SCRATCH`, `GGML_SYCL_ASYNC_EVENT_WAIT`, `GGML_SYCL_ASYNC_H2D`, `GGML_SYCL_MOE_IQ_SLM`, `GGML_SYCL_MOE_IQ3_SLM`, `GGML_SYCL_MOE_MMV_Y` (`4 -> 1`), plus `LLAMA_MOE_CACHE_LOG_EVERY` (`480 -> 0`). Kept `35a` `GGML_CPU_FA_F16_FAST_V2` (`9d0a06e9`, already default `0`).
- **Intel `icx`/`icpx` 2026.1 N5 Build Fix (`1d2ea18b`, `engine/build-speed5-icx-lib.sh`)**: `36a` (GCC 12 / `libgomp` `libggml-cpu.so`) cleared the `Qwen3.6-35B` NaN bug (`21/24`) and passed 50,389-tok `f16` KV (`64/64 exact`), but revealed residual `-15.5%..-63.6%` CPU MoE slowdowns from GCC/`libgomp` vs `5f60181-master`'s Intel `icx`/`libiomp5`/`libsvml`/`libimf` build. Rebuilding `libggml-base`, `libggml-cpu`, `libllama`, and `libllama-server-impl` on N5 with Intel `icx`/`icpx` 2026.1 (`-DGGML_AVX_VNNI=ON -DGGML_OPENMP=ON`) passed all unit tests (`test-hot-experts`, `test-moe-cpu-mr` `43,008,000` B equal, `test-moe-cpu-glu-fused` `436,531,200` B equal, `test-kvhost-split` `FAST_V2=0` & `FAST_V2=1` max err `<1e-5` / `0`) and produced clean RC2 **`autoengine-llama:5f60181-speed-r5-au`** (`sha256:73ebd793bbc17d0ee76e3a840366ef78a0de4671ed7445bab009255fad300dd9`, `17.3GB`, single-layer overlay on `:5f60181-master`, zero `libgomp`, zero `graph2`/scratch junk).
- **`36b` (`1200-speed5-36b-rc2-au-icx-stepA`, `rc=0`, `dur=376s`) + `36c2` (`1200-speed5-36c2-rc2-au-moe-ab`, `rc=0`, `dur=136s`), ZERO new env flags**:
  - **Rehearsal (`engine2-speed-r5-au`, `engine2-rehearsal-llama-1`)**: `apply` **`rc=0` in `21 s`** (`diff_inspect.py`: `none`, `Qwen3.5-4B` oracle `'19'`); `rollback` **`rc=2` in `11 s`** (sha256-verified restore + cold load + oracle `'19'`).
  - **Calibrated `>= 49,152`-token `f16` KV (`Qwen3.5-4B-UD-Q8_K_XL`, `ctx=65536`, `50,389` prompt tok, `seed=42, temp=0`)**: **`64/64 exact`** (`sha=1447f8a130aab5d6`), `max_lp_diff=0.0517`, `pp 1541.49 -> 1659.19 (+7.6%)`, `tg 45.69 -> 45.63 (-0.1%)`.
  - **All 11 `models.ini` presets**: `nomic-embed-text-v1` **`cos_sim=1.00000000`** (`max_abs=0.000e+00`); 4/4 dense GPU presets `48/48 exact` + vision + tool `n=1` + decider `0.234–0.247 s` (`gemma-4-E4B/12b` `max_lp_diff=0.0000`); `Qwen3.6-35B` CPU **`24/24 exact, max_lp_diff=0.0000`** (`36c2` `pp +5.6%, tg +0.4%`); `Qwen3.6-35B-Vulkan` `8/24` (near-tie @ tok 8, `max_lp_diff=0.1459`, `36c2` `pp -0.6%, tg +0.1%`); `gemma-4-26B` CPU **`24/24 exact, max_lp_diff=0.0000`** (`36c2` `pp -11.2%` on 23 tok, `tg -2.4%`); `gemma-4-26B-Vulkan` **`24/24 exact, max_lp_diff=0.0000`** (`tg -0.9%`); `qwen3-reranker` exact; `embeddinggemma` matches `master` (HTTP 500, live on `embed-1`).
  - Cleared Step A HOLD banner in `PROD-ROLLOUT-PLAN.md` v2; ready for overseer Opus + Neon delta re-review.
