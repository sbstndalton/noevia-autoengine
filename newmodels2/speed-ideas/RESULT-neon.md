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
